"""Test existing native dV/dP schedules on captured first-step attention operands.

This does not qualify an integrated training owner. It diagnoses the arithmetic
contract independently, retaining both BF16 and FP32 native paths as controls.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
from safetensors import safe_open

from blackhole_training.compare_resident_forward_layers import tiled_pages
from blackhole_training.diagnose_attention_recomputation_scale import read_attention_checkpoint


def compare(actual, expected):
    actual, expected = actual.contiguous(), expected.contiguous()
    return {"exact": torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)),
            "different": int((actual != expected).sum()), "elements": actual.numel(),
            "max_difference": float((actual.float() - expected.float()).abs().max()),
            "finite": bool(actual.isfinite().all() and expected.isfinite().all())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--top-gradient", type=Path, required=True)
    parser.add_argument("--norm-reference", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--weight-key", required=True)
    parser.add_argument("--heads", type=int, required=True)
    parser.add_argument("--kv-heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projection-rank", type=int)
    parser.add_argument("--projection-stage", choices=("dv", "full"), default="dv")
    parser.add_argument("--lora-scale", type=float)
    args = parser.parse_args()
    forward = torch.load(args.forward, weights_only=False, map_location="cpu")
    top = torch.load(args.top_gradient, weights_only=False, map_location="cpu")
    norm = torch.load(args.norm_reference, weights_only=False, map_location="cpu")["isolated_native"]
    segment = forward["segments"][top["segment"]]
    layer = segment["layers"] - 1
    pages = tiled_pages(segment["arenas"][layer % 2])[
        (layer // 2) * segment["layer_allocated_pages"]:]
    rows = norm.shape[0]
    layout = segment["layout"]["attention"]
    q, k, v, head = [read_attention_checkpoint(
        pages, layout[name], tokens=rows, heads=heads, head_dim=args.head_dim)
        for name, heads in (("query", args.heads), ("key", args.kv_heads),
                            ("value", args.kv_heads), ("head_output", args.heads))]
    with safe_open(args.weights, framework="pt", device="cpu") as weights:
        o_weight = weights.get_tensor(args.weight_key).to(torch.bfloat16)
    # This diagnostic is explicitly for the initial zero-B step; base O dX
    # is the complete dHead only under that contract.
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_attention_resident_backward import build_tt_lang_attention_resident_backward
    install_native_semantic_identity()
    device = torch_xla.device()
    cpu = [q, k, v, norm, top["incoming_gradient"].reshape_as(norm), o_weight]
    qd, kd, vd, nd, td, wd = torch_xla._XLAC._xla_tensors_from_aten(cpu, [str(device)] * len(cpu))
    dout = ((nd + td) @ wd).reshape(1, rows, args.heads, args.head_dim).transpose(1, 2).contiguous()
    group = args.heads // args.kv_heads
    kf, vf = kd.repeat_interleave(group, dim=1).float(), vd.repeat_interleave(group, dim=1).float()
    scale = args.head_dim ** -0.5
    mask = torch.full((1, 1, rows, rows), -torch.inf, dtype=torch.float32).triu(1)
    mask[..., int(forward["logical_sequence_length"]):] = -torch.inf
    probability = torch.softmax((qd.float() * math.sqrt(scale)) @
                                (kf * math.sqrt(scale)).transpose(-1, -2) + mask.to(device), dim=-1)
    expected = probability.transpose(-1, -2) @ dout.float()
    expected_packed = expected.to(torch.bfloat16)
    replay_head = (probability @ vf).to(torch.bfloat16)
    torch_xla.sync(wait=True)
    expected_host = expected.cpu()
    expected_packed_host = expected_packed.cpu()
    valid = slice(0, int(forward["logical_sequence_length"]))
    report = {"diagnostic_only": True, "head_replay": compare(replay_head.cpu()[..., valid, :], head[..., valid, :]),
              "dv": {}}
    saved = {"reference_dv": expected_host, "reference_dv_bf16": expected_packed_host,
             "dout": dout.cpu(), "probability": probability.cpu()}
    for label, dtype_name, dtype, mixed in (
        ("bfloat16", "bfloat16", torch.bfloat16, False),
        ("float32", "float32", torch.float32, False),
        ("mixed_fp32_probability", "bfloat16", torch.bfloat16, True),
    ):
        owner = build_tt_lang_attention_resident_backward(
            sequence_length=rows, query_heads=args.heads, kv_heads=args.kv_heads,
            head_dim=args.head_dim, scale=scale, dtype_name=dtype_name, diagnostic_dv=True,
            diagnostic_fp32_probability_dv=mixed)
        output = torch.zeros(((args.heads + 2 * args.kv_heads) * rows, args.head_dim), dtype=dtype, device=device)
        result = owner(probability.reshape(-1, rows), dout.to(dtype).reshape(-1, args.head_dim),
                       qd.to(dtype).reshape(-1, args.head_dim), kd.to(dtype).reshape(-1, args.head_dim),
                       vd.to(dtype).reshape(-1, args.head_dim), output)
        torch_xla.sync(wait=True)
        actual = result.cpu()[:args.heads * rows].reshape_as(expected_host)
        # Compare the mandatory final BF16 edge as well as raw FP32 bits.
        packed_result = result.to(torch.bfloat16)
        torch_xla.sync(wait=True)
        actual_packed = packed_result.cpu()[:args.heads * rows].reshape_as(expected_packed_host)
        report["dv"][label] = compare(actual_packed, expected_packed_host)
        if dtype == torch.float32:
            report["dv"]["float32_raw"] = compare(actual, expected_host)
        saved[label] = actual
    if args.projection_rank:
        if args.lora_scale is None:
            parser.error("projection probe requires --lora-scale")
        from tt_finetune.kernels.tt_lang_output_attention_resident_backward import build_tt_lang_output_attention_resident_backward
        # Zero-B dHead is independent of A. Use zero adapters for this local
        # projection-only diagnostic; no adapter-gradient claim is made.
        rank, width = args.projection_rank, norm.shape[1]
        a = torch.zeros((rank, width), dtype=torch.bfloat16, device=device)
        head_matrix = head.transpose(1, 2).reshape(rows, width).contiguous().to(device)
        o_hidden = head_matrix @ a.transpose(0, 1)
        zero = lambda *shape: torch.zeros(shape, dtype=torch.bfloat16, device=device)
        b = zero(width, rank)
        kv_width = args.kv_heads * args.head_dim
        owner = build_tt_lang_output_attention_resident_backward(
            sequence_length=rows, hidden_features=width, query_heads=args.heads,
            kv_heads=args.kv_heads, head_dim=args.head_dim, physical_rank=rank,
            lora_scale=args.lora_scale, attention_scale=scale,
            diagnostic_write_dout=True,
            attention_diagnostic="dv" if args.projection_stage == "dv" else None,
            fp32_probability_dv=True)
        arena = zero(*owner.arena_shape)
        result = owner(nd + td, wd, b, o_hidden, a, head_matrix,
            probability.reshape(-1, rows), qd.reshape(-1, args.head_dim),
            kd.reshape(-1, args.head_dim), vd.reshape(-1, args.head_dim),
            torch.ones((rows, args.head_dim), dtype=torch.bfloat16, device=device),
            zero(rows, args.head_dim), zero(rows, width),
            wd, b, zero(rows, rank), a,
            zero(kv_width, width), zero(kv_width, rank), zero(rows, rank), a,
            zero(kv_width, width), zero(kv_width, rank), zero(rows, rank), a,
            zero(32, 32), arena)
        torch_xla.sync(wait=True)
        host_result = result.cpu()
        actual_dout = host_result[:rows, :width]
        reference_dout = dout.transpose(1, 2).reshape(rows, width).cpu()
        report["o_projection_dout"] = compare(actual_dout, reference_dout)
        core_start = rows + 32 + width
        if args.projection_stage == "dv":
            actual_dv = host_result[core_start:core_start + args.heads * rows, :args.head_dim]
            report["projection_attention_dv"] = compare(actual_dv.reshape_as(expected_packed_host), expected_packed_host)
        else:
            reduced_reference = expected_packed.reshape(
                1, args.kv_heads, group, rows, args.head_dim).sum(2)
            torch_xla.sync(wait=True)
            start = core_start + (args.heads + args.kv_heads) * rows
            actual_dv = host_result[start:start + args.kv_heads * rows, :args.head_dim]
            report["projection_attention_gqa_dv"] = compare(
                actual_dv.reshape(1, args.kv_heads, rows, args.head_dim), reduced_reference.cpu())
        saved["projection_arena"] = host_result
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"report": report, **saved}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    passed = (report["head_replay"]["exact"] and report["dv"]["float32_raw"]["exact"]
              and report["dv"]["mixed_fp32_probability"]["exact"])
    if args.projection_rank:
        passed = passed and report["o_projection_dout"]["exact"]
        key = "projection_attention_dv" if args.projection_stage == "dv" else "projection_attention_gqa_dv"
        passed = passed and report[key]["exact"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

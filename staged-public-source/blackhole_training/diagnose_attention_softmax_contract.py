"""Compare existing FP32 native attention-prefix stages on captured operands.

Publish all score columns explicitly; this is not full-owner qualification.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import tt_finetune  # noqa: F401
import torch

from blackhole_training.compare_resident_forward_layers import tiled_pages
from blackhole_training.diagnose_attention_recomputation_scale import read_attention_checkpoint
from blackhole_training.diagnose_native_attention_backward_contract import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--segment", type=int, required=True)
    parser.add_argument("--kv-heads", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-key-probe", action="store_true")
    parser.add_argument("--full-rounded-owner", action="store_true")
    args = parser.parse_args()
    if args.full_rounded_owner and not args.query_key_probe:
        parser.error("full rounded owner requires --query-key-probe")
    forward = torch.load(args.forward, weights_only=False, map_location="cpu")
    probe = torch.load(args.probe, weights_only=False, map_location="cpu")
    segment = forward["segments"][args.segment]
    layer = segment["layers"] - 1
    pages = tiled_pages(segment["arenas"][layer % 2])[(layer // 2) * segment["layer_allocated_pages"]:]
    probability, dout = probe["probability"], probe["dout"]
    _, heads, rows, dim = dout.shape
    if dim > rows:
        raise ValueError("legacy prefix diagnostic requires head_dim <= sequence length")
    q, k, v = [read_attention_checkpoint(pages, segment["layout"]["attention"][name],
        tokens=rows, heads=count, head_dim=dim) for name, count in
        (("query", heads), ("key", args.kv_heads), ("value", args.kv_heads))]
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_attention_resident_backward import build_tt_lang_attention_resident_backward
    install_native_semantic_identity()
    device = torch_xla.device()
    pd, dd, qd, kd, vd = torch_xla._XLAC._xla_tensors_from_aten(
        [t.float() for t in (probability, dout, q, k, v)], [str(device)] * 5)
    dp = dd @ vd.repeat_interleave(heads // args.kv_heads, dim=1).transpose(-1, -2)
    product = dp * pd
    rowsum = product.sum(-1, keepdim=True)
    centered = dp - rowsum
    ds = pd * centered
    references = {"dp": dp, "rowsum": rowsum,
                  "unscaled_ds": ds.to(torch.bfloat16)}
    query, key = qd, kd
    if args.query_key_probe:
        root_scale = math.sqrt(dim ** -0.5)
        query, key = qd * root_scale, kd * root_scale
        expanded_key = key.repeat_interleave(heads // args.kv_heads, dim=1)
        references["dq"] = ds @ expanded_key
        references["dk"] = (query.transpose(-1, -2) @ ds).transpose(-1, -2)
    torch_xla.sync(wait=True)
    report = {"diagnostic_only": True, "score_columns_checked": rows,
              "total_score_columns": rows, "dtype": "float32", "stages": {}}
    saved = {}
    for stage, expected in references.items():
        vector_stage = stage in {"dq", "dk"}
        owner = build_tt_lang_attention_resident_backward(
            sequence_length=rows, query_heads=heads, kv_heads=args.kv_heads,
            head_dim=dim, scale=1.0 if vector_stage else dim ** -0.5, dtype_name="float32",
            diagnostic_full_score_output=not vector_stage,
            **{f"diagnostic_{stage}": True})
        results = []
        expected_host = expected.cpu().contiguous()
        for repeat in range(3):
            output = torch.zeros((heads * rows, dim if vector_stage else rows), dtype=torch.float32, device=device)
            result = owner(pd.reshape(-1, rows), dd.reshape(-1, dim), query.reshape(-1, dim),
                           key.reshape(-1, dim), vd.reshape(-1, dim), output)
            torch_xla.sync(wait=True)
            actual = result.cpu().reshape(1, heads, rows, dim if vector_stage else rows).contiguous()
            if stage == "rowsum":
                # Each repeated reduction tile contains one valid column.
                actual = actual[..., :1].contiguous()
            elif stage == "unscaled_ds":
                # The diagnostic explicitly rounds before storing in its
                # FP32 output. Compare the BF16 edge without a cancellable
                # BF16 -> FP32 expression in the reference device graph.
                if not torch.equal(actual, actual.to(torch.bfloat16).float()):
                    raise ValueError("diagnostic output did not preserve the BF16 rounding edge")
                actual = actual.to(torch.bfloat16)
            results.append(compare(actual, expected_host))
            saved[f"{stage}_{repeat}"] = actual
        report["stages"][stage] = results
        saved[f"reference_{stage}"] = expected.cpu()
    if args.full_rounded_owner:
        # Round per-head K/V before GQA exactly as in the compiled reference.
        q_final = (references["dq"] * root_scale).to(torch.bfloat16)
        k_packed = (references["dk"] * root_scale).to(torch.bfloat16)
        dv_packed = (pd.transpose(-1, -2) @ dd).to(torch.bfloat16)
        group = heads // args.kv_heads
        k_final = k_packed.reshape(1, args.kv_heads, group, rows, dim).sum(2)
        v_final = dv_packed.reshape(1, args.kv_heads, group, rows, dim).sum(2)
        reference = torch.cat([x.reshape(-1, dim) for x in (q_final, k_final, v_final)])
        torch_xla.sync(wait=True)
        owner = build_tt_lang_attention_resident_backward(sequence_length=rows,
            query_heads=heads, kv_heads=args.kv_heads, head_dim=dim, scale=1.0,
            dtype_name="float32", prescaled_qk_root_scale=root_scale)
        results = []
        for repeat in range(3):
            output = torch.zeros(((heads + 2 * args.kv_heads) * rows, dim), dtype=torch.float32, device=device)
            result = owner(pd.reshape(-1, rows), dd.reshape(-1, dim), query.reshape(-1, dim),
                           key.reshape(-1, dim), vd.reshape(-1, dim), output)
            packed = result.to(torch.bfloat16)
            torch_xla.sync(wait=True)
            results.append(compare(packed.cpu(), reference.cpu()))
            saved[f"full_{repeat}"] = packed.cpu()
        report["stages"]["full_rounded_owner"] = results
        saved["reference_full"] = reference.cpu()
        mixed_owner = build_tt_lang_attention_resident_backward(sequence_length=rows,
            query_heads=heads, kv_heads=args.kv_heads, head_dim=dim, scale=dim ** -0.5,
            dtype_name="bfloat16", mixed_fp32_attention=True)
        mixed_inputs = [pd.reshape(-1, rows), dd.to(torch.bfloat16).reshape(-1, dim),
                        qd.to(torch.bfloat16).reshape(-1, dim), kd.to(torch.bfloat16).reshape(-1, dim),
                        vd.to(torch.bfloat16).reshape(-1, dim)]
        mixed_results = []
        for repeat in range(3):
            output = torch.zeros(((heads + 2 * args.kv_heads) * rows, dim), dtype=torch.bfloat16, device=device)
            result = mixed_owner(*mixed_inputs, output)
            torch_xla.sync(wait=True)
            mixed_results.append(compare(result.cpu(), reference.cpu()))
            saved[f"mixed_{repeat}"] = result.cpu()
        report["stages"]["mixed_owner"] = mixed_results
        for stage, expected in (("dv", dv_packed), ("dk", k_packed)):
            probe_owner = build_tt_lang_attention_resident_backward(sequence_length=rows,
                query_heads=heads, kv_heads=args.kv_heads, head_dim=dim, scale=1.0,
                dtype_name="float32", prescaled_qk_root_scale=root_scale,
                **{f"diagnostic_{stage}": True})
            output = torch.zeros((heads * rows, dim), dtype=torch.float32, device=device)
            result = probe_owner(pd.reshape(-1, rows), dd.reshape(-1, dim), query.reshape(-1, dim),
                                 key.reshape(-1, dim), vd.reshape(-1, dim), output)
            packed = result.to(torch.bfloat16)
            torch_xla.sync(wait=True)
            report["stages"][f"per_head_{stage}"] = [compare(packed.cpu().reshape_as(expected), expected.cpu())]
            saved[f"per_head_{stage}"] = packed.cpu().reshape_as(expected)
    torch.save({"report": report, **saved}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if all(r["exact"] for values in report["stages"].values() for r in values) else 1


if __name__ == "__main__":
    raise SystemExit(main())

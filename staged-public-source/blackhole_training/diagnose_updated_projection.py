"""Compare an updated adapter's captured projection with native schedules.

Diagnostic only: hooked forward boundaries are not an acceptance oracle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch

from blackhole_training.compare_resident_forward_layers import tiled_pages, decode_matrix


def comparison(actual, expected):
    return {"exact": torch.equal(actual, expected),
            "different_elements": int((actual != expected).sum()),
            "max_abs_difference": float((actual.float() - expected.float()).abs().max())}


def digest(value):
    return hashlib.sha256(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("safe", "native", "checkpoint", "reference", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    args = parser.parse_args()
    safe = torch.load(args.safe, weights_only=False, map_location="cpu")
    native = torch.load(args.native, weights_only=False, map_location="cpu")
    state = torch.load(args.checkpoint, weights_only=False, map_location="cpu")["model_state_dict"]
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    reference = json.loads(args.reference.read_text())["safe_evolving_audit"][0]
    expected = {k.removeprefix("_orig_mod."): v for k, v in reference["parameters"].items()}
    if set(state) != set(expected) or any(digest(v) != expected[k] for k, v in state.items()):
        raise ValueError("checkpoint is not the exact reference post-step-one state")
    captured_state = safe.get("trainable_parameters")
    if captured_state is not None:
        captured_state = {k.removeprefix("_orig_mod."): v for k, v in captured_state.items()}
        if set(captured_state) != set(expected) or any(digest(v) != expected[k] for k, v in captured_state.items()):
            raise ValueError("safe forward did not consume the expected updated adapter state")
    prefix = next(k[:-len("v_proj.lora_A.default.weight")] for k in state
                  if k.endswith(".layers.0.self_attn.v_proj.lora_A.default.weight"))
    a = state[prefix + "v_proj.lora_A.default.weight"]
    b = state[prefix + "v_proj.lora_B.default.weight"]
    x = safe["boundaries"]["v_projection_input"].squeeze(0)
    rows, width = x.shape
    rank, output_width = a.shape[0], b.shape[0]
    pages = tiled_pages(native["segments"][0]["arenas"][0])
    layout = native["checkpoint_layout"]["attention"]
    saved_h = decode_matrix(pages, offset=layout["v_rank_hidden"]["page_offset"],
                            rows=rows, columns=rank)
    saved_y = decode_matrix(pages, offset=layout["value"]["page_offset"],
                            rows=rows * output_width // args.head_dim, columns=args.head_dim)
    saved_y = saved_y.reshape(output_width // args.head_dim, rows, args.head_dim).transpose(0, 1).reshape(rows, output_width)
    expected_y = safe["boundaries"]["v_projection"].squeeze(0)
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_frozen_linear_lora import build_tt_lang_frozen_linear_lora_forward_prototype
    install_native_semantic_identity()
    device = torch_xla.device()
    weight = safe["parameters"]["v_projection.weight"]
    bias = safe["parameters"].get("v_projection.bias")
    # Native bias operands are full repeated-row tiles, not row broadcasts.
    values = [x, weight.T.contiguous(), a, b, bias.reshape(1, -1).repeat(32, 1) if bias is not None else torch.zeros(32,32,dtype=x.dtype)]
    xd, wd, ad, bd, biasd = torch_xla._XLAC._xla_tensors_from_aten(values, [str(device)] * len(values))
    combined = torch.cat([state[prefix + member + ".lora_A.default.weight"].T
                          for member in ("q_proj", "v_proj", "k_proj")], dim=1).to(device)
    grouped = (xd @ combined)[:, rank:2*rank]
    individual = xd @ ad.T
    torch_xla.sync(wait=True)
    gh, ih = grouped.cpu(), individual.cpu()
    report = {"diagnostic_only": True, "post_step_one_checkpoint_exact": len(state),
              "saved_v_output": comparison(saved_y, expected_y),
              "saved_h_vs_grouped": comparison(saved_h, gh),
              "saved_h_vs_individual": comparison(saved_h, ih), "schedules": {},
              "safe_consumed_state_verified": captured_state is not None}
    base = torch.nn.functional.linear(xd, wd.T, bias.to(device) if bias is not None else None)
    torch_xla.sync(wait=True)
    report["generic_composition"] = {}
    for label, h in (("grouped", gh), ("individual", ih)):
        hd = h.to(device)
        delta = hd @ bd.T
        torch_xla.sync(wait=True)
        scaled = delta * args.scale
        torch_xla.sync(wait=True)
        y = base + scaled
        torch_xla.sync(wait=True)
        host = y.cpu()
        report["generic_composition"][label] = {
            "vs_safe": comparison(host, expected_y), "vs_saved": comparison(host, saved_y)}
    for phase, base_phase in ((1, 1), (1, 2), (2, 1), (2, 2)):
        owner = build_tt_lang_frozen_linear_lora_forward_prototype(
            scale=args.scale, tokens=rows, input_features=width, output_features=output_width,
            physical_rank=rank, n_tiles_per_block=1, lora_k_tiles_per_phase=phase,
            base_k_tiles_per_phase=base_phase, exact_reduction=True,
            has_bias=bias is not None, bias_after_bf16_base=False)
        arena = torch.zeros((rows, output_width + rank), dtype=x.dtype, device=device)
        inputs = (xd, wd, biasd, ad, bd, arena) if bias is not None else (xd, wd, ad, bd, arena)
        result = owner(*inputs)
        torch_xla.sync(wait=True)
        result = result.cpu()
        schedule = f"rank{phase}_base{base_phase}"
        report["schedules"][schedule] = {
            "output_vs_safe": comparison(result[:, :output_width], expected_y),
            "output_vs_saved": comparison(result[:, :output_width], saved_y),
            "rank_vs_grouped": comparison(result[:, output_width:], gh),
            "rank_vs_saved": comparison(result[:, output_width:], saved_h)}
        print(json.dumps(report["schedules"][schedule]), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

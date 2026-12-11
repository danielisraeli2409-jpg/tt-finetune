"""Locate native base/bias rounding differences using captured real inputs.

Diagnostic only: this does not select a production schedule or qualify training.
The snapshot must come from the owned safe-forward boundary capture.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role", choices=("q_projection", "k_projection", "v_projection"), default="v_projection")
    args = parser.parse_args()
    snapshot = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    role = args.role
    x = snapshot["boundaries"][role + "_input"].reshape(-1, snapshot["boundaries"][role + "_input"].shape[-1])
    w = snapshot["parameters"][role + ".weight"]
    bias = snapshot["parameters"][role + ".bias"]
    expected = snapshot["boundaries"][role].reshape(x.shape[0], w.shape[0])

    import torch_xla
    import torch_xla.core.xla_model as xm
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_frozen_linear_lora import build_tt_lang_frozen_linear_lora_forward_prototype

    install_native_semantic_identity()
    device = xm.xla_device()
    # Match the production packed ABI: add_tiles consumes a complete bias
    # tile, not a one-row logical tensor whose remaining rows are padding.
    xd, wd, bd = x.to(device), w.T.contiguous().to(device), bias.reshape(1, -1).expand(32, -1).contiguous().to(device)
    ad = torch.zeros((32, x.shape[1]), dtype=x.dtype, device=device)
    b = torch.zeros((w.shape[0], 32), dtype=x.dtype, device=device)
    results = []
    for phase in (1, 2):
        for rounded_bias in (False, True):
            op = build_tt_lang_frozen_linear_lora_forward_prototype(
                scale=1.0, tokens=x.shape[0], input_features=x.shape[1],
                output_features=w.shape[0], physical_rank=32,
                n_tiles_per_block=1, base_k_tiles_per_phase=phase,
                base_partial_fp32=True, math_approx_mode=False,
                exact_reduction=True, has_bias=True,
                bias_after_bf16_base=rounded_bias,
            )
            out = op(xd, wd, bd, ad, b, torch.zeros(
                (x.shape[0], w.shape[0] + 32), dtype=x.dtype, device=device))
            torch_xla.sync(wait=True)
            actual = out.cpu()[:, :w.shape[0]]
            result = {
                "base_k_tiles": phase, "bias_after_bf16_base": rounded_bias,
                "exact": torch.equal(actual, expected),
                "mismatched_elements": int((actual != expected).sum()),
                "max_abs_diff": float((actual.float() - expected.float()).abs().max()),
                "finite": bool(actual.isfinite().all()),
            }
            results.append(result)
            print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"role": role, "diagnostic_only": True, "results": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

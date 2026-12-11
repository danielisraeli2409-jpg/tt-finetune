"""Replay a captured normalization edge in isolation, without optimizer work."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
from safetensors import safe_open


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residual", type=Path, required=True)
    parser.add_argument("--gradient", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--weight-key", required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    x = torch.load(args.residual, map_location="cpu", weights_only=False)["returned_gradient"]
    dy = torch.load(args.gradient, map_location="cpu", weights_only=False)["returned_gradient"]
    with safe_open(args.weights, framework="pt", device="cpu") as weights:
        gamma = weights.get_tensor(args.weight_key)
    assert x.shape == dy.shape and x.shape[-1] == gamma.numel()
    assert x.isfinite().all() and dy.isfinite().all() and gamma.isfinite().all()

    import torch_xla
    import torch_xla.core.xla_model as xm
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_rmsnorm_forward import build_tt_lang_rmsnorm_forward
    from tt_finetune.kernels.tt_lang_rmsnorm_backward import build_tt_lang_rmsnorm_backward
    install_native_semantic_identity()
    device = xm.xla_device()
    xd, dyd = x.to(device), dy.to(device)
    wd = gamma.reshape(1, -1).expand_as(x).contiguous().to(device)
    rstd_op = build_tt_lang_rmsnorm_forward(
        sequence_length=x.shape[0], hidden_size=x.shape[1],
        epsilon=args.epsilon, stage="rstd_expanded_fp32")
    rstd = rstd_op(xd, wd, torch.zeros_like(xd, dtype=torch.float32),
                  torch.ones_like(xd, dtype=torch.float32),
                  torch.full_like(xd, 2, dtype=torch.float32))
    torch_xla.sync(wait=True)
    rstd_host = rstd.cpu()
    backward = build_tt_lang_rmsnorm_backward(
        sequence_length=x.shape[0], hidden_size=x.shape[1], compact_l1=True)
    dx = backward(xd, dyd, wd, rstd, torch.zeros_like(xd), torch.ones_like(xd))
    torch_xla.sync(wait=True)
    dx_host = dx.cpu()
    result = {
        "diagnostic_only": True,
        "rstd_finite": bool(rstd_host.isfinite().all()),
        "rstd_abs_max": float(rstd_host.abs().max()),
        "dx_finite": bool(dx_host.isfinite().all()),
        "dx_abs_max": float(dx_host.abs().max()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"summary": result, "rstd": rstd_host, "dx": dx_host}, args.output)
    print(json.dumps(result), flush=True)
    return 0 if result["rstd_finite"] and result["dx_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

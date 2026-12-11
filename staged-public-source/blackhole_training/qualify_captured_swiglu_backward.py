"""Qualify native activation derivatives on real captured MLP operands."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture = torch.load(args.edges, weights_only=False, map_location="cpu")["tensors"]
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_backward

    install_native_semantic_identity()
    device = torch_xla.device()
    gate = capture["gate_proj.output"].flatten(0, -2).to(device)
    up = capture["up_proj.output"].flatten(0, -2).to(device)
    dy = capture["down_proj.output_gradient"].flatten(0, -2).to(device)
    weight = capture["down_proj.parameter.base_layer.weight"].to(device)
    dproduct = dy @ weight
    torch_xla.sync(wait=True)
    dproduct_host = dproduct.cpu()
    dproduct = dproduct_host.to(device)

    # The exact arithmetic/rounding sequence in the unhooked compiled MLP
    # derivative. Keep both consumers so sigmoid cannot fold into BF16 SiLU.
    full = gate.float()
    sigmoid = torch.sigmoid(full)
    pre = (dproduct * up).float()
    reference_gate = (pre * sigmoid + ((pre * full) * (1.0 - sigmoid)) * sigmoid).to(gate.dtype)
    reference_up = dproduct * (full * sigmoid).to(gate.dtype)
    torch_xla.sync(wait=True)
    gate_host, up_host = reference_gate.cpu(), reference_up.cpu()
    rows, columns = gate.shape
    operation = build_tt_lang_swiglu_backward(
        tokens=rows, intermediate_features=columns, math_approx_mode=False,
        preserve_fp32_unpack=True, exact_bf16_multiply=True,
    )
    native = operation(dproduct, gate, up, torch.zeros(
        (rows * 2, columns), dtype=gate.dtype, device=device,
    ))
    torch_xla.sync(wait=True)
    native_host = native.cpu()

    def compare(actual, expected):
        return {"exact": torch.equal(actual, expected),
                "different_elements": int((actual != expected).sum()),
                "max_difference": float((actual.float() - expected.float()).abs().max()),
                "finite": bool(torch.isfinite(actual).all())}

    report = {"diagnostic_only": True, "shape": [rows, columns],
              "dgate": compare(native_host[:rows], gate_host),
              "dup": compare(native_host[rows:], up_host)}
    torch.save({"report": report, "dproduct": dproduct_host,
                "reference_dgate": gate_host, "reference_dup": up_host,
                "native": native_host}, args.output)
    print(json.dumps(report, indent=2))
    return 0 if report["dgate"]["exact"] and report["dup"]["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

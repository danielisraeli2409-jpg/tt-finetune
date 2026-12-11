#!/usr/bin/env python3
"""Compare native SwiGLU backward with a captured whole-graph boundary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla

from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_backward


def compare(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    reference = reference.detach().cpu().reshape(candidate.shape)
    candidate = candidate.detach().cpu()
    difference = (reference.float() - candidate.float()).abs()
    return {
        "exact": torch.equal(reference.view(torch.int16), candidate.view(torch.int16)),
        "mismatches": int(torch.count_nonzero(reference != candidate).item()),
        "elements": reference.numel(),
        "max_abs": float(difference.max().item()),
        "mean_abs": float(difference.mean().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    capture = torch.load(args.capture, weights_only=True)
    gate = capture["children"]["gate_proj"].reshape(
        -1, capture["children"]["gate_proj"].shape[-1]
    )
    up = capture["children"]["up_proj"].reshape_as(gate)
    dproduct = capture["child_input_gradients"]["down_proj"].reshape_as(gate)
    expected_gate = capture["child_gradients"]["gate_proj"].reshape_as(gate)
    expected_up = capture["child_gradients"]["up_proj"].reshape_as(gate)

    device = torch_xla.device()
    gate_xla = gate.to(device)
    up_xla = up.to(device)
    dproduct_xla = dproduct.to(device)
    output = torch.zeros(
        (2 * gate.shape[0], gate.shape[1]),
        dtype=torch.bfloat16,
        device=device,
    )
    operation = build_tt_lang_swiglu_backward(
        tokens=gate.shape[0], intermediate_features=gate.shape[1]
    )
    actual = operation(dproduct_xla, gate_xla, up_xla, output)
    torch_xla.sync(wait=True)
    actual = actual.detach().cpu()

    comparisons = {
        "dgate": compare(expected_gate, actual[: gate.shape[0]]),
        "dup": compare(expected_up, actual[gate.shape[0] :]),
    }
    result = {
        "schema": "tt-finetune-compiled-graph-swiglu-backward-v1",
        "status": (
            "accepted"
            if all(value["exact"] for value in comparisons.values())
            else "mismatch"
        ),
        "capture": str(args.capture),
        "geometry": {
            "tokens": gate.shape[0],
            "intermediate_features": gate.shape[1],
        },
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())

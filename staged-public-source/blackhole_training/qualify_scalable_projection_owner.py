#!/usr/bin/env python3
"""Qualify the geometry-parametric full frozen-Linear + LoRA owner.

This is an owner-family gate, not public full-stack acceptance.  It compares
the complete projection output and dX/dA/dB against the ordinary PEFT
arithmetic order over evolving adapter state.  Checkpoint identity is absent;
the only inputs are physical geometry and the LoRA scaling contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.integration.scalable_projection import (
    _ScalableFrozenLoRAFunction,
)
from tt_finetune.runtime.peft_scaling import expected_lora_scale


def _digest(value: torch.Tensor) -> str:
    return hashlib.sha256(
        value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def _compare(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    reference = reference.detach().cpu()
    candidate = candidate.detach().cpu()
    exact = torch.equal(reference, candidate)
    difference = (reference.float() - candidate.float()).abs()
    return {
        "exact": bool(exact),
        "maximum_absolute_error": float(difference.max().item()),
        "reference_sha256": _digest(reference),
        "candidate_sha256": _digest(candidate),
    }


def _projection(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    fan_in_fan_out: bool,
) -> torch.Tensor:
    base = (
        torch.addmm(bias, x, weight)
        if fan_in_fan_out else F.linear(x, weight, bias)
    )
    hidden = F.linear(x, a)
    return base + F.linear(hidden, b) * float(scale)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--input-features", type=int, required=True)
    parser.add_argument("--output-features", type=int, required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument("--rslora", action="store_true")
    parser.add_argument("--fan-in-fan-out", action="store_true")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(
        value <= 0 or value % 32
        for value in (
            args.tokens, args.input_features, args.output_features,
        )
    ):
        parser.error("tokens and feature dimensions must be positive /32")

    generator = torch.Generator().manual_seed(673441)
    x_h = torch.randn(
        (args.tokens, args.input_features), generator=generator,
        dtype=torch.bfloat16,
    )
    weight_h = torch.randn(
        (
            (args.input_features, args.output_features)
            if args.fan_in_fan_out
            else (args.output_features, args.input_features)
        ), generator=generator,
        dtype=torch.bfloat16,
    )
    bias_h = torch.randn(
        (args.output_features,), generator=generator, dtype=torch.bfloat16,
    )
    a_h = torch.randn(
        (args.rank, args.input_features), generator=generator,
        dtype=torch.bfloat16,
    ) / 32
    b_h = torch.randn(
        (args.output_features, args.rank), generator=generator,
        dtype=torch.bfloat16,
    ) / 32
    dy_h = torch.randn(
        (args.tokens, args.output_features), generator=generator,
        dtype=torch.bfloat16,
    )
    scale = expected_lora_scale(
        alpha=args.alpha, rank=args.rank, use_rslora=args.rslora,
    )
    device = xm.xla_device()
    weight = weight_h.to(device)
    bias = bias_h.to(device)
    reference_a = a_h.to(device)
    reference_b = b_h.to(device)
    candidate_a = a_h.to(device)
    candidate_b = b_h.to(device)
    steps = []
    all_exact = True
    for step in range(args.steps):
        reference_x = x_h.to(device).detach().requires_grad_(True)
        candidate_x = x_h.to(device).detach().requires_grad_(True)
        reference_a = reference_a.detach().requires_grad_(True)
        reference_b = reference_b.detach().requires_grad_(True)
        candidate_a = candidate_a.detach().requires_grad_(True)
        candidate_b = candidate_b.detach().requires_grad_(True)
        dy = dy_h.to(device)
        reference_output = _projection(
            reference_x, weight, bias, reference_a, reference_b, scale,
            args.fan_in_fan_out,
        )
        candidate_output = _ScalableFrozenLoRAFunction.apply(
            candidate_x, weight, bias, candidate_a, candidate_b, scale,
            args.fan_in_fan_out,
        )
        reference_gradients = torch.autograd.grad(
            reference_output,
            (reference_x, reference_a, reference_b),
            grad_outputs=dy,
        )
        candidate_gradients = torch.autograd.grad(
            candidate_output,
            (candidate_x, candidate_a, candidate_b),
            grad_outputs=dy,
        )
        torch_xla.sync(wait=True)
        comparisons = {
            "output": _compare(reference_output, candidate_output),
            "dX": _compare(reference_gradients[0], candidate_gradients[0]),
            "dA": _compare(reference_gradients[1], candidate_gradients[1]),
            "dB": _compare(reference_gradients[2], candidate_gradients[2]),
        }
        step_exact = all(item["exact"] for item in comparisons.values())
        all_exact &= step_exact
        steps.append({
            "step": step + 1,
            "exact": step_exact,
            "comparisons": comparisons,
        })
        # Evolve the adapter with an exactly representable BF16 update.  This
        # is intentionally not an optimizer qualification; it catches owner
        # dependence on the initial parameter state without conflating the
        # projection boundary with clipping/AdamW.
        learning_rate = 2.0 ** -10
        reference_a = reference_a - learning_rate * reference_gradients[1]
        reference_b = reference_b - learning_rate * reference_gradients[2]
        candidate_a = candidate_a - learning_rate * candidate_gradients[1]
        candidate_b = candidate_b - learning_rate * candidate_gradients[2]

    artifact = {
        "schema": "tt-finetune-scalable-full-projection-owner-v1",
        "geometry": {
            "tokens": args.tokens,
            "input_features": args.input_features,
            "output_features": args.output_features,
            "rank": args.rank,
            "alpha": args.alpha,
            "use_rslora": args.rslora,
            "fan_in_fan_out": args.fan_in_fan_out,
            "scale": scale,
        },
        "steps": steps,
        "all_exact": all_exact,
        "status": "accepted" if all_exact else "mismatch",
        "claim_boundary": (
            "isolated reusable projection owner; not public full-stack acceptance"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps(artifact, indent=2))
    return 0 if all_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())

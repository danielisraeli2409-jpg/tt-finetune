#!/usr/bin/env python3
"""Qualify the geometry-parametric one-call MLP forward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.tt_lang_scalable_full_mlp_forward import (
    build_tt_lang_scalable_full_mlp_forward,
)
from tt_finetune.kernels.model_workloads import EXACT_BASE_K_PHASES
from tt_finetune.kernels.tt_lang_frozen_linear_lora import (
    build_tt_lang_frozen_linear_lora_forward_prototype,
)
from tt_finetune.kernels.tt_lang_lora import pad_lora_weights
from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_forward


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--intermediate", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument(
        "--debug-stage",
        choices=("gate_arena", "gate", "up", "product", "down"),
        default="down",
    )
    parser.add_argument(
        "--reference",
        choices=("generic", "qualified_children"),
        default="generic",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dump-tensors", type=Path)
    parser.add_argument("--zero-b", action="store_true")
    parser.add_argument("--seed-nonces", action="store_true")
    args = parser.parse_args()
    physical_rank = ((args.rank + 31) // 32) * 32
    generator = torch.Generator().manual_seed(20260832)

    def rand(*shape: int, factor: float = .02) -> torch.Tensor:
        return torch.randn(
            shape, generator=generator, dtype=torch.bfloat16
        ) * factor

    x = rand(args.tokens, args.hidden)
    gate_w = rand(args.intermediate, args.hidden)
    gate_a = rand(args.rank, args.hidden)
    gate_b = rand(args.intermediate, args.rank)
    up_w = rand(args.intermediate, args.hidden)
    up_a = rand(args.rank, args.hidden)
    up_b = rand(args.intermediate, args.rank)
    down_w = rand(args.hidden, args.intermediate)
    down_a = rand(args.rank, args.intermediate)
    down_b = rand(args.hidden, args.rank)
    if args.zero_b:
        gate_b.zero_()
        up_b.zero_()
        down_b.zero_()
    device = xm.xla_device()
    values = tuple(value.to(device) for value in (
        x, gate_w, gate_a, gate_b, up_w, up_a, up_b,
        down_w, down_a, down_b,
    ))
    (
        x_d, gate_w_d, gate_a_d, gate_b_d,
        up_w_d, up_a_d, up_b_d,
        down_w_d, down_a_d, down_b_d,
    ) = values
    def projection_cpu(x_value, weight, a, b, output_features):
        phase = EXACT_BASE_K_PHASES[(x_value.shape[1], output_features)]
        a_physical, b_physical = pad_lora_weights(a, b)
        owner = build_tt_lang_frozen_linear_lora_forward_prototype(
            scale=args.scale,
            tokens=args.tokens,
            input_features=x_value.shape[1],
            output_features=output_features,
            physical_rank=physical_rank,
            n_tiles_per_block=1,
            base_k_tiles_per_phase=phase,
            base_partial_fp32=True,
            math_approx_mode=False,
            exact_reduction=True,
        )
        arena = owner(
            x_value,
            weight.transpose(0, 1).contiguous(),
            a_physical,
            b_physical,
            torch.zeros(
                (args.tokens, output_features + physical_rank),
                dtype=torch.bfloat16, device=device,
            ),
        )
        torch_xla.sync(wait=True)
        return arena.cpu().clone()

    if args.reference == "qualified_children":
        # Each accepted projection uses an explicit output operand.  Materialize
        # every reference boundary before invoking the same operation again so
        # the qualification oracle cannot accidentally observe donated/reused
        # output storage from a later projection.
        gate_arena = projection_cpu(
            x_d, gate_w_d, gate_a_d, gate_b_d, args.intermediate,
        )
        gate = gate_arena[:, :args.intermediate].clone()
        up_arena = projection_cpu(
            x_d, up_w_d, up_a_d, up_b_d, args.intermediate
        )
        up = up_arena[:, :args.intermediate].clone()
        product_owner = build_tt_lang_swiglu_forward(
            tokens=args.tokens,
            intermediate_features=args.intermediate,
            diagnostic_stage="full",
        )
        gate_reference_d = gate.to(device)
        up_reference_d = up.to(device)
        product_d = product_owner(
            gate_reference_d,
            up_reference_d,
            torch.zeros_like(gate_reference_d),
        )
        torch_xla.sync(wait=True)
        product = product_d.cpu().clone()
        down_arena = projection_cpu(
            product.to(device), down_w_d, down_a_d, down_b_d, args.hidden
        )
        down = down_arena[:, :args.hidden].clone()
    else:
        gate_d = F.linear(x_d, gate_w_d) + F.linear(
            F.linear(x_d, gate_a_d), gate_b_d
        ) * float(args.scale)
        up_d = F.linear(x_d, up_w_d) + F.linear(
            F.linear(x_d, up_a_d), up_b_d
        ) * float(args.scale)
        product_d = F.silu(gate_d) * up_d
        down_d = F.linear(product_d, down_w_d) + F.linear(
            F.linear(product_d, down_a_d), down_b_d
        ) * float(args.scale)
        torch_xla.sync(wait=True)
        gate = gate_d.cpu().clone()
        up = up_d.cpu().clone()
        product = product_d.cpu().clone()
        down = down_d.cpu().clone()
        gate_arena = torch.cat(
            (gate, torch.zeros(args.tokens, physical_rank, dtype=torch.bfloat16)),
            dim=1,
        )
    expected_d = {
        "gate_arena": gate_arena,
        "gate": gate,
        "up": up,
        "product": product,
        "down": down,
    }[args.debug_stage]
    expected = expected_d.clone()

    operation = build_tt_lang_scalable_full_mlp_forward(
        tokens=args.tokens,
        hidden_features=args.hidden,
        intermediate_features=args.intermediate,
        logical_rank=args.rank,
        physical_rank=physical_rank,
        gate_up_scale=args.scale,
        down_scale=args.scale,
        debug_stage=args.debug_stage,
    )
    seed_fill = 3.0 if args.seed_nonces else 0.0
    seed = torch.full(
        (args.tokens, args.intermediate),
        seed_fill, dtype=torch.bfloat16, device=device,
    )
    gate_arena_seed = torch.full(
        (args.tokens, args.intermediate + physical_rank),
        1.0 if args.seed_nonces else 0.0,
        dtype=torch.bfloat16, device=device,
    )
    up_arena_seed = torch.full_like(
        gate_arena_seed, 2.0 if args.seed_nonces else 0.0
    )
    down_arena_seed = torch.full(
        (args.tokens, args.rank),
        6.0 if args.seed_nonces else 0.0,
        dtype=torch.bfloat16, device=device,
    )
    output_seed = torch.full(
        expected_d.shape, 7.0 if args.seed_nonces else 0.0,
        dtype=torch.bfloat16, device=device,
    )
    actual_outputs = operation(
        x_d,
        gate_w_d.transpose(0, 1).contiguous(), gate_a_d, gate_b_d,
        up_w_d.transpose(0, 1).contiguous(), up_a_d, up_b_d,
        down_w_d.transpose(0, 1).contiguous(), down_a_d, down_b_d,
        gate_arena_seed, up_arena_seed,
        seed.clone(),
        torch.full_like(seed, 4.0 if args.seed_nonces else 0.0),
        torch.full_like(seed, 5.0 if args.seed_nonces else 0.0),
        output_seed,
        down_arena_seed,
        torch.full_like(seed, 1.0), torch.full_like(seed, 2.0),
    )
    # The public projection result remains output zero; the exact down-rank
    # checkpoint is output one for the complete down stage.
    actual_d = actual_outputs[0]
    torch_xla.sync(wait=True)
    actual = actual_d.cpu().clone()
    checkpoint_gate = (
        actual_outputs[2].cpu().clone()
        if args.debug_stage == "down"
        else None
    )
    checkpoint_up = (
        actual_outputs[3].cpu().clone()
        if args.debug_stage == "down"
        else None
    )
    if args.dump_tensors is not None:
        args.dump_tensors.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "actual": actual,
            "expected": expected,
            "x": x,
            "gate_w": gate_w,
            "gate_a": gate_a,
            "gate_b": gate_b,
            "up_w": up_w,
            "up_a": up_a,
            "up_b": up_b,
        }, args.dump_tensors)
    difference = (actual.float() - expected.float()).abs()
    output_exact = torch.equal(
        actual.view(torch.int16), expected.view(torch.int16)
    )
    gate_checkpoint_exact = (
        torch.equal(checkpoint_gate.view(torch.int16), gate.view(torch.int16))
        if checkpoint_gate is not None
        else True
    )
    up_checkpoint_exact = (
        torch.equal(checkpoint_up.view(torch.int16), up.view(torch.int16))
        if checkpoint_up is not None
        else True
    )
    exact = output_exact and gate_checkpoint_exact and up_checkpoint_exact
    result = {
        "schema": "tt-finetune-scalable-full-mlp-forward-v1",
        "status": "accepted" if exact else "mismatch",
        "geometry": {
            "tokens": args.tokens,
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "logical_rank": args.rank,
            "physical_rank": physical_rank,
        },
        "debug_stage": args.debug_stage,
        "reference": args.reference,
        "comparison": {
            "exact": output_exact,
            "mismatches": int(torch.count_nonzero(actual != expected).item()),
            "elements": expected.numel(),
            "max_abs": float(difference.max().item()),
            "actual_min": float(actual.float().min().item()),
            "actual_max": float(actual.float().max().item()),
            "actual_mean": float(actual.float().mean().item()),
            "expected_min": float(expected.float().min().item()),
            "expected_max": float(expected.float().max().item()),
            "expected_mean": float(expected.float().mean().item()),
        },
        "checkpoint_comparison": (
            {
                "gate_exact": gate_checkpoint_exact,
                "up_exact": up_checkpoint_exact,
            }
            if checkpoint_gate is not None and checkpoint_up is not None
            else None
        ),
        "public_custom_calls": 1,
        "intermediate_pjrt_outputs": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if exact else 2


if __name__ == "__main__":
    raise SystemExit(main())

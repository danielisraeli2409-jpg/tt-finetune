#!/usr/bin/env python3
"""Qualify the geometry-parametric one-call MLP backward on Blackhole."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import tt_finetune  # noqa: F401 - bootstrap bundled TT runtime
import torch
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.tt_lang_scalable_full_mlp_backward import (
    build_tt_lang_scalable_full_mlp_backward,
)
from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import (
    build_tt_lang_native_frozen_lora_backward,
)
from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_forward


def _comparison(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, object]:
    difference = (actual.float() - expected.float()).abs()
    return {
        "exact": bool(torch.equal(actual.view(torch.int16), expected.view(torch.int16))),
        "mismatches": int(torch.count_nonzero(actual != expected).item()),
        "elements": expected.numel(),
        "max_abs": float(difference.max().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--intermediate", type=int, required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stablehlo-output", type=Path)
    args = parser.parse_args()
    if any(value <= 0 or value % 32 for value in (
        args.tokens, args.hidden, args.intermediate,
    )):
        parser.error("tokens/hidden/intermediate must be positive tile multiples")
    physical_rank = ((args.rank + 31) // 32) * 32
    generator = torch.Generator().manual_seed(20260831)
    bf16 = torch.bfloat16

    def rand(*shape: int, factor: float = 0.02) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=bf16) * factor

    x = rand(args.tokens, args.hidden)
    gate = rand(args.tokens, args.intermediate, factor=0.1)
    up = rand(args.tokens, args.intermediate, factor=0.1)
    dy = rand(args.tokens, args.hidden, factor=0.01)
    down_w = rand(args.hidden, args.intermediate)
    gate_w = rand(args.intermediate, args.hidden)
    up_w = rand(args.intermediate, args.hidden)

    def adapter(output_features: int, input_features: int):
        return (
            rand(args.rank, input_features),
            rand(output_features, args.rank),
        )

    down_a, down_b = adapter(args.hidden, args.intermediate)
    gate_a, gate_b = adapter(args.intermediate, args.hidden)
    up_a, up_b = adapter(args.intermediate, args.hidden)
    device = xm.xla_device()
    values = tuple(
        tensor.to(device) for tensor in (
            x, gate, up, dy, down_w, down_a, down_b,
            gate_w, gate_a, gate_b, up_w, up_a, up_b,
        )
    )
    (
        x_d, gate_d, up_d, dy_d, down_w_d, down_a_d, down_b_d,
        gate_w_d, gate_a_d, gate_b_d, up_w_d, up_a_d, up_b_d,
    ) = values

    # Use the accepted device SwiGLU producer as the numerical forward
    # contract, then let ordinary StableHLO autograd own the three linears.
    product_owner = build_tt_lang_swiglu_forward(
        tokens=args.tokens,
        intermediate_features=args.intermediate,
        diagnostic_stage="full_builtin",
    )
    product = product_owner(
        gate_d, up_d, torch.zeros_like(gate_d)
    ).detach().requires_grad_(True)
    x_reference = x_d.detach().requires_grad_(True)
    gate_a_reference = gate_a_d.detach().requires_grad_(True)
    gate_b_reference = gate_b_d.detach().requires_grad_(True)
    up_a_reference = up_a_d.detach().requires_grad_(True)
    up_b_reference = up_b_d.detach().requires_grad_(True)
    down_a_reference = down_a_d.detach().requires_grad_(True)
    down_b_reference = down_b_d.detach().requires_grad_(True)

    # Gate/up gradients are seeded by the exact down + activation path below;
    # reconstructing the full forward here would change the accepted saved
    # gate/up values.  Build the complete differentiable expression from
    # those saved tensors and the same LoRA reductions.
    down_hidden = F.linear(product, down_a_reference)
    down_output = F.linear(product, down_w_d)
    down_output = down_output + F.linear(
        down_hidden, down_b_reference
    ) * float(args.scale)
    torch.autograd.backward(down_output, dy_d)
    product_gradient = product.grad.detach()

    gate_saved = gate_d.detach().requires_grad_(True)
    up_saved = up_d.detach().requires_grad_(True)
    # Re-run the ordinary device activation solely to obtain its gradient
    # contract from the exact saved gate/up values.
    framework_product = F.silu(gate_saved) * up_saved
    torch.autograd.backward(framework_product, product_gradient)
    dgate, dup = gate_saved.grad.detach(), up_saved.grad.detach()

    gate_hidden = F.linear(x_reference, gate_a_reference)
    gate_output = F.linear(x_reference, gate_w_d) + F.linear(
        gate_hidden, gate_b_reference
    ) * float(args.scale)
    up_hidden = F.linear(x_reference, up_a_reference)
    up_output = F.linear(x_reference, up_w_d) + F.linear(
        up_hidden, up_b_reference
    ) * float(args.scale)
    torch.autograd.backward((gate_output, up_output), (dgate, dup))
    expected_device = (
        x_reference.grad,
        gate_a_reference.grad, gate_b_reference.grad,
        up_a_reference.grad, up_b_reference.grad,
        down_a_reference.grad, down_b_reference.grad,
    )
    if args.stablehlo_output is not None:
        args.stablehlo_output.parent.mkdir(parents=True, exist_ok=True)
        args.stablehlo_output.write_text(
            xm.get_stablehlo([x_reference.grad]), encoding="utf-8"
        )
    torch_xla.sync(wait=True)
    expected = tuple(value.cpu().clone() for value in expected_device)

    scale_bf16 = float(
        torch.tensor(args.scale, dtype=torch.bfloat16).float().item()
    )
    individual_terms_device = {
        "gate_base": dgate @ gate_w_d,
        "gate_lora": ((dgate * scale_bf16) @ gate_b_d) @ gate_a_d,
        "up_base": dup @ up_w_d,
        "up_lora": ((dup * scale_bf16) @ up_b_d) @ up_a_d,
    }
    torch_xla.sync(wait=True)
    individual_terms = {
        name: value.cpu().clone()
        for name, value in individual_terms_device.items()
    }
    exact_accumulation_orders = []
    for order in itertools.permutations(individual_terms):
        accumulated = individual_terms[order[0]]
        for name in order[1:]:
            accumulated = accumulated + individual_terms[name]
        if torch.equal(accumulated.view(torch.int16), expected[0].view(torch.int16)):
            exact_accumulation_orders.append(list(order))
        paired = (
            individual_terms[order[0]] + individual_terms[order[1]]
        ) + (
            individual_terms[order[2]] + individual_terms[order[3]]
        )
        if torch.equal(paired.view(torch.int16), expected[0].view(torch.int16)):
            exact_accumulation_orders.append([
                [order[0], order[1]], [order[2], order[3]],
            ])
    native_member = build_tt_lang_native_frozen_lora_backward(
        scale=args.scale,
        tokens=args.tokens,
        input_features=args.hidden,
        output_features=args.intermediate,
        logical_rank=args.rank,
        physical_rank=physical_rank,
        private_memory="clone",
    )
    gate_native = native_member(
        x_d, dgate, gate_w_d, gate_a_d, gate_b_d,
        torch.zeros_like(x_d), torch.zeros_like(gate_a_d),
        torch.zeros_like(gate_b_d),
    )[0]
    up_native = native_member(
        x_d, dup, up_w_d, up_a_d, up_b_d,
        torch.zeros_like(x_d), torch.zeros_like(up_a_d),
        torch.zeros_like(up_b_d),
    )[0]
    torch_xla.sync(wait=True)
    native_member_sums = {
        "gate_plus_up": _comparison(
            gate_native.cpu() + up_native.cpu(), expected[0]
        ),
        "up_plus_gate": _comparison(
            up_native.cpu() + gate_native.cpu(), expected[0]
        ),
    }

    operation = build_tt_lang_scalable_full_mlp_backward(
        tokens=args.tokens,
        hidden_features=args.hidden,
        intermediate_features=args.intermediate,
        logical_rank=args.rank,
        physical_rank=physical_rank,
        down_scale=args.scale,
        gate_up_scale=args.scale,
    )
    product_seed = torch.zeros_like(gate_d)
    activation_seed = torch.zeros(
        (2 * args.tokens, args.intermediate), dtype=bf16, device=device,
    )
    outputs = (
        torch.zeros_like(x_d),
        torch.zeros_like(gate_a_d), torch.zeros_like(gate_b_d),
        torch.zeros_like(up_a_d), torch.zeros_like(up_b_d),
        torch.zeros_like(down_a_d), torch.zeros_like(down_b_d),
    )
    actual_device = operation(
        *values, product_seed, activation_seed, *outputs,
    )
    torch_xla.sync(wait=True)
    actual = tuple(value.cpu().clone() for value in actual_device)
    names = (
        "input_gradient", "gate_a_gradient", "gate_b_gradient",
        "up_a_gradient", "up_b_gradient", "down_a_gradient",
        "down_b_gradient",
    )
    comparisons = {
        name: _comparison(got, want)
        for name, got, want in zip(names, actual, expected)
    }
    exact = all(item["exact"] for item in comparisons.values())
    result = {
        "schema": "tt-finetune-scalable-full-mlp-backward-v1",
        "status": "accepted" if exact else "mismatch",
        "geometry": {
            "tokens": args.tokens,
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "logical_rank": args.rank,
            "physical_rank": physical_rank,
        },
        "public_custom_calls": 1,
        "intermediate_pjrt_outputs": 0,
        "comparisons": comparisons,
        "exact_input_accumulation_orders": exact_accumulation_orders,
        "native_member_sums": native_member_sums,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if exact else 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compare the composed down+SwiGLU owner with its accepted child owners."""

from __future__ import annotations

import argparse
import json

import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.full_mlp_backward_planner import plan_full_mlp_backward
from tt_finetune.kernels.tt_lang_full_mlp_backward import (
    build_tt_lang_full_mlp_backward,
)
from tt_finetune.kernels.tt_lang_swiglu import (
    build_tt_lang_swiglu_backward,
)
from tt_finetune.kernels.tt_lang_lora_weight_backward import (
    build_tt_lang_lora_backward_db,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=11008)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=float, default=2.0)
    args = parser.parse_args()

    generator = torch.Generator().manual_seed(1559)
    bf16 = torch.bfloat16
    m, h, i = args.tokens, args.hidden, args.intermediate
    gate = torch.randn(m, i, generator=generator, dtype=bf16)
    up = torch.randn(m, i, generator=generator, dtype=bf16)
    # Exercise every intermediate column.  Earlier identity-only diagnosis
    # left most dProduct columns zero and could hide value-dependent composed
    # reduction faults.
    weight = torch.randn(h, i, generator=generator, dtype=bf16) * 0.02
    a = torch.zeros(32, i, dtype=bf16)
    b = torch.zeros(h, 32, dtype=bf16)
    # Zero LoRA keeps dProduct equal to the frozen identity result.
    dy = torch.randn(m, h, generator=generator, dtype=bf16)
    x = torch.randn(m, h, generator=generator, dtype=bf16)

    def grouped_projection():
        grouped_weight = (
            torch.randn(i, h, generator=generator, dtype=bf16) * 0.02
        )
        grouped_a = torch.zeros(32, h, dtype=bf16)
        grouped_b = torch.zeros(i, 32, dtype=bf16)
        grouped_a[: args.rank] = (
            torch.randn(args.rank, h, generator=generator, dtype=bf16) * 0.02
        )
        grouped_b[:, : args.rank] = (
            torch.randn(i, args.rank, generator=generator, dtype=bf16) * 0.02
        )
        grouped_h = x @ grouped_a.transpose(0, 1)
        return grouped_weight, grouped_b, grouped_h, grouped_a

    gate_weight, gate_b, gate_h, gate_a = grouped_projection()
    up_weight, up_b, up_h, up_a = grouped_projection()
    checkpoint = torch.zeros(m, 2 * i + 64 + h, dtype=bf16)
    checkpoint[:, :i] = gate
    checkpoint[:, i : 2 * i] = up
    checkpoint[:, 2 * i : 2 * i + 32] = gate_h
    checkpoint[:, 2 * i + 32 : 2 * i + 64] = up_h
    checkpoint[:, 2 * i + 64 :] = x

    device = xm.xla_device()
    (
        gate_d, up_d, weight_d, a_d, b_d, dy_d, checkpoint_d,
        gate_weight_d, gate_b_d, gate_a_d, up_weight_d, up_b_d, up_a_d,
    ) = (
        value.to(device)
        for value in (
            gate, up, weight, a, b, dy, checkpoint,
            gate_weight, gate_b, gate_a, up_weight, up_b, up_a,
        )
    )
    hidden = torch.zeros(m, h + 32, dtype=bf16, device=device)

    plan = plan_full_mlp_backward(
        tokens=m,
        hidden_features=h,
        intermediate_features=i,
        physical_rank=32,
        stream_grouped_dh=True,
    )
    activation = build_tt_lang_swiglu_backward(tokens=m, intermediate_features=i)
    activation_arena = torch.zeros(2 * m, i, dtype=bf16, device=device)
    dproduct = dy_d @ weight_d
    activation_result = activation(
        dproduct, gate_d, up_d, activation_arena
    )
    torch_xla.sync(wait=True)
    activation_host = activation_result.cpu().clone()

    # Qualify the exact dB microkernel independently at the same geometry.
    # This is the byte-identical compute source composed into the full owner;
    # comparing here tells us whether a mismatch belongs to arithmetic or to
    # composed CB lifecycle/reuse.
    standalone_db = build_tt_lang_lora_backward_db(
        scale=args.scale,
        tokens=m,
        output_features=i,
        physical_rank=32,
        exact_reduction=True,
    )
    standalone_gate_db = standalone_db(
        activation_result[:m],
        gate_h.to(device),
        torch.zeros(i, 32, dtype=bf16, device=device),
    )
    torch_xla.sync(wait=True)
    standalone_gate_db_host = standalone_gate_db.cpu().clone()

    scaled_gate = activation_result[:m] * float(args.scale)
    peft_gate_db = (gate_h.to(device).transpose(0, 1) @ scaled_gate).transpose(0, 1)
    direct_gate_db = scaled_gate.transpose(0, 1) @ gate_h.to(device)
    torch_xla.sync(wait=True)
    peft_gate_db_host = peft_gate_db.cpu().clone()
    direct_gate_db_host = direct_gate_db.cpu().clone()

    complete = build_tt_lang_full_mlp_backward(
        down_scale=args.scale,
        gate_up_scale=args.scale,
        tokens=m,
        hidden_features=h,
        intermediate_features=i,
        physical_rank=32,
        grouped_execution_stage=4,
        diagnostic_shared_output=True,
        stream_grouped_dh=True,
        diagnostic_publish_activation=True,
    )
    shared = torch.zeros(
        plan.output_tile_shape[0] * 32,
        plan.output_tile_shape[1] * 32,
        dtype=bf16,
        device=device,
    )
    outputs = (
        shared,
        torch.zeros(32, h, dtype=bf16, device=device),
        torch.zeros(i, 32, dtype=bf16, device=device),
        torch.zeros(32, h, dtype=bf16, device=device),
        torch.zeros(i, 32, dtype=bf16, device=device),
        torch.zeros(32, i, dtype=bf16, device=device),
        torch.zeros(h, 32, dtype=bf16, device=device),
    )
    complete_result = complete(
        dy_d, weight_d, b_d, hidden, a_d,
        checkpoint_d, checkpoint_d, checkpoint_d,
        gate_weight_d, gate_b_d, checkpoint_d, gate_a_d,
        up_weight_d, up_b_d, checkpoint_d, up_a_d, checkpoint_d,
        *outputs,
    )
    torch_xla.sync(wait=True)
    shared_host = complete_result[0].cpu().clone()

    expected = (
        activation_host[:m],
        activation_host[m : 2 * m],
    )
    actual = (
        shared_host[:m, :i],
        shared_host[m : 2 * m, :i],
    )
    names = ("dgate", "dup")
    sections = {}
    for name, got, want in zip(names, actual, expected):
        difference = (got.float() - want.float()).abs()
        sections[name] = {
            "bit_exact": torch.equal(got, want),
            "matching": int((got == want).sum().item()),
            "total": got.numel(),
            "maximum_absolute_error": float(difference.max().item()),
        }
    # The grouped reader publishes one saved-H rank tile per token tile after
    # the two complete activation-gradient regions. Reconstruct those tile
    # pages from the shared row-major diagnostic tensor.
    width_tiles = plan.output_tile_shape[1]
    first_h_page = 2 * (m // 32) * (i // 32)

    def diagnostic_page(page: int) -> torch.Tensor:
        tile_row, tile_col = divmod(page, width_tiles)
        return shared_host[
            tile_row * 32 : (tile_row + 1) * 32,
            tile_col * 32 : (tile_col + 1) * 32,
        ]

    for member, (name, want) in enumerate(
        (("gate_h", gate_h), ("up_h", up_h))
    ):
        got = torch.cat(
            [
                diagnostic_page(first_h_page + member * (m // 32) + row)
                for row in range(m // 32)
            ],
            dim=0,
        )
        difference = (got.float() - want.float()).abs()
        sections[name] = {
            "bit_exact": torch.equal(got, want),
            "matching": int((got == want).sum().item()),
            "total": got.numel(),
            "maximum_absolute_error": float(difference.max().item()),
        }
    for name, got, want in (
        ("standalone_db_vs_peft", standalone_gate_db_host, peft_gate_db_host),
        ("standalone_db_vs_direct", standalone_gate_db_host, direct_gate_db_host),
        ("peft_vs_direct", peft_gate_db_host, direct_gate_db_host),
    ):
        difference = (got.float() - want.float()).abs()
        sections[name] = {
            "bit_exact": torch.equal(got, want),
            "matching": int((got == want).sum().item()),
            "total": got.numel(),
            "maximum_absolute_error": float(difference.max().item()),
        }
    composed_gate_db = shared_host[
        plan.gate_db_row * 32 : (plan.gate_db_row + i // 32) * 32,
        :32,
    ]
    for name, got, want in (
        ("composed_db_vs_standalone", composed_gate_db, standalone_gate_db_host),
        ("composed_db_vs_peft", composed_gate_db, peft_gate_db_host),
        ("composed_db_vs_direct", composed_gate_db, direct_gate_db_host),
    ):
        difference = (got.float() - want.float()).abs()
        sections[name] = {
            "bit_exact": torch.equal(got, want),
            "matching": int((got == want).sum().item()),
            "total": got.numel(),
            "maximum_absolute_error": float(difference.max().item()),
        }
    report = {
        "status": (
            "accepted_exact"
            if all(section["bit_exact"] for section in sections.values())
            else "rejected_nonexact"
        ),
        "shape": vars(args),
        "sections": sections,
    }
    print(json.dumps(report, indent=2))
    if report["status"] != "accepted_exact":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

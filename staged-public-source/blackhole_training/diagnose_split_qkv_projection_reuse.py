#!/usr/bin/env python3
"""Audit every persistent edge of the wide split-native Q/K/V owner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from blackhole_training.qualify_native_qk_composed_attention_module import (
    _AttentionContainer,
    _attention,
    _comparison,
)
from tt_finetune.integration.resident_attention import _attention_adapter_parts
from tt_finetune.kernels.full_attention_exact_math import (
    frozen_lora_backward_exact,
)
from tt_finetune.kernels.native_full_attention_autograd import (
    _split_native_projection_backward,
    split_qkv_projection_buffer_shapes,
)
from tt_finetune.kernels.tt_lang_exact_residual_add import (
    build_tt_lang_exact_residual_add,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = xm.xla_device()
    model = _AttentionContainer(_attention()).to(torch.bfloat16).to(device)
    attention = model.attention
    generator = torch.Generator().manual_seed(90210)
    sequence = args.sequence_length
    hidden = torch.randn(
        (1, sequence, 2048), generator=generator, dtype=torch.bfloat16
    ).to(device).requires_grad_(True)
    output_gradient = torch.randn(
        (1, sequence, 2048), generator=generator, dtype=torch.bfloat16
    ).to(device)
    positions = torch.arange(sequence, dtype=torch.float32)
    frequencies = torch.arange(64, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(-frequencies[None, :] / 64)
    cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(
        torch.bfloat16
    ).reshape(1, sequence, 128).to(device)
    sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(
        torch.bfloat16
    ).reshape(1, sequence, 128).to(device)
    mask = torch.triu(
        torch.full(
            (1, 1, sequence, sequence),
            float("-inf"), dtype=torch.bfloat16,
        ),
        diagonal=1,
    ).to(device)
    captured: dict[str, torch.Tensor] = {}
    hooks = []
    for name in ("q", "k", "v"):
        hooks.append(getattr(attention, f"{name}_proj").register_forward_hook(
            lambda _module, _inputs, output, key=name:
            captured.__setitem__(key, output)
        ))
    output = attention(hidden, (cosine, sine), mask)[0]
    projection_gradients = torch.autograd.grad(
        output,
        tuple(captured[name] for name in ("q", "k", "v")),
        output_gradient,
        retain_graph=True,
    )
    for hook in hooks:
        hook.remove()

    flat = hidden.reshape(sequence, 2048)
    references = {}
    parts = {}
    for name, dy in zip(("q", "k", "v"), projection_gradients):
        part = _attention_adapter_parts(getattr(attention, f"{name}_proj"))
        parts[name] = part
        references[name] = frozen_lora_backward_exact(
            flat, dy.reshape(sequence, -1),
            part[0], part[1], part[2], part[3]
        )
    reference_edges = {}
    reference_edges["edge0"] = (
        references["v"].lora_input_gradient
        + references["v"].base_input_gradient
    )
    reference_edges["edge1"] = (
        reference_edges["edge0"] + references["k"].lora_input_gradient
    )
    reference_edges["edge2"] = (
        reference_edges["edge1"] + references["k"].base_input_gradient
    )
    reference_edges["edge3"] = (
        reference_edges["edge2"] + references["q"].lora_input_gradient
    )
    reference_edges["edge4"] = (
        reference_edges["edge3"] + references["q"].base_input_gradient
    )
    torch_xla.sync(wait=True)
    reference_cpu = {
        f"{name}_{field}": getattr(value, field).cpu().clone()
        for name, value in references.items()
        for field in (
            "base_input_gradient", "lora_input_gradient",
            "a_gradient", "b_gradient",
        )
    }
    reference_cpu.update({
        name: value.cpu().clone() for name, value in reference_edges.items()
    })

    shapes = split_qkv_projection_buffer_shapes(
        tokens=sequence, hidden_features=2048, kv_features=1024
    )
    buffers = tuple(
        torch.full(
            shape, -(index + 1) / 8.0,
            dtype=torch.bfloat16, device=device,
        )
        for index, shape in enumerate(shapes)
    )
    q_arena, k_arena, v_arena = buffers[:3]
    q_base_out, q_lora_out, k_base_out, k_lora_out = buffers[3:7]
    v_base_out, v_lora_out = buffers[7:9]
    add_outputs = buffers[9:]
    add = build_tt_lang_exact_residual_add(rows=sequence, columns=2048)
    rows = []
    for step in range(args.steps):
        owned = {}
        for name, dy, arena, base_out, lora_out in (
            ("q", projection_gradients[0], q_arena, q_base_out, q_lora_out),
            ("k", projection_gradients[1], k_arena, k_base_out, k_lora_out),
            ("v", projection_gradients[2], v_arena, v_base_out, v_lora_out),
        ):
            weight, a, b, scale = parts[name]
            base, lora, da, db = _split_native_projection_backward(
                inputs=flat,
                output_gradient=dy.reshape(sequence, -1).clone(),
                weight=weight,
                lora_a=a,
                lora_b=b,
                rank_hidden=flat @ a.transpose(0, 1),
                scale=scale,
                arena=arena,
                base_output=base_out,
                lora_output=lora_out,
            )
            owned[name] = (base, lora, da, db)
        edge0 = add(owned["v"][1], owned["v"][0], add_outputs[0])
        edge1 = add(edge0, owned["k"][1], add_outputs[1])
        edge2 = add(edge1, owned["k"][0], add_outputs[2])
        edge3 = add(edge2, owned["q"][1], add_outputs[3])
        edge4 = add(edge3, owned["q"][0], add_outputs[4])
        torch_xla.sync(wait=True)
        actual_cpu = {}
        for name, values in owned.items():
            for field, value in zip(
                ("base_input_gradient", "lora_input_gradient", "a_gradient", "b_gradient"),
                values,
            ):
                actual_cpu[f"{name}_{field}"] = value.cpu().clone()
        for name, value in zip(
            ("edge0", "edge1", "edge2", "edge3", "edge4"),
            (edge0, edge1, edge2, edge3, edge4),
        ):
            actual_cpu[name] = value.cpu().clone()
        comparisons = {
            name: _comparison(reference_cpu[name], actual)
            for name, actual in actual_cpu.items()
        }
        rows.append({"step": step, "comparisons": comparisons})
    accepted = all(
        comparison["exact"]
        for row in rows for comparison in row["comparisons"].values()
    )
    result = {
        "schema": "tt-finetune-split-qkv-projection-reuse-v1",
        "steps": rows,
        "status": "accepted" if accepted else "mismatch",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())

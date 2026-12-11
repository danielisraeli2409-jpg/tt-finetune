#!/usr/bin/env python3
"""Locate the first step-two boundary divergence in composed attention."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import argparse

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from blackhole_training.qualify_native_qk_composed_attention_module import (
    _AttentionContainer,
    _attention,
    _comparison,
)
from tt_finetune.integration import install_native_composed_attention
from tt_finetune.integration.resident_attention import _attention_adapter_parts
from tt_finetune.kernels.native_qk_rmsnorm_autograd import native_qk_rmsnorm
from tt_finetune.kernels.native_composed_attention_autograd import (
    NativeComposedAttentionArena,
    NativeComposedAttentionArenaGroup,
    native_composed_attention,
)
from tt_finetune.kernels.native_qkv_projection_autograd import (
    attach_native_qkv_projection_backward,
)


def _inputs(device, sequence_length: int):
    generator = torch.Generator().manual_seed(90210)
    hidden = torch.randn(
        (1, sequence_length, 2048), generator=generator, dtype=torch.bfloat16
    )
    dy = torch.randn(
        (1, sequence_length, 2048), generator=generator, dtype=torch.bfloat16
    ).to(device)
    positions = torch.arange(sequence_length, dtype=torch.float32)
    frequencies = torch.arange(64, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(-frequencies[None, :] / 64)
    cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(
        torch.bfloat16
    ).reshape(1, sequence_length, 128).to(device)
    sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(
        torch.bfloat16
    ).reshape(1, sequence_length, 128).to(device)
    mask = torch.triu(
        torch.full(
            (1, 1, sequence_length, sequence_length),
            float("-inf"), dtype=torch.bfloat16,
        ),
        diagonal=1,
    ).to(device)
    return hidden, dy, cosine, sine, mask


def _trainables(model):
    return [(name, value) for name, value in model.named_parameters()
            if value.requires_grad]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state-steps", type=int, choices=(0, 1), default=1)
    parser.add_argument("--restore-exact-state", action="store_true")
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument(
        "--hook-set",
        choices=(
            "none", "normalized", "projection", "q_projection",
            "k_projection", "v_projection", "qk_projection",
            "qv_projection", "kv_projection", "all",
        ),
        default="all",
    )
    parser.add_argument("--capture-native-buffers", action="store_true")
    parser.add_argument("--sequence-length", type=int, default=128)
    args = parser.parse_args()
    torch.manual_seed(args.model_seed)
    safe = _AttentionContainer(_attention()).to(torch.bfloat16)
    candidate = copy.deepcopy(safe)
    sequence = args.sequence_length
    report = install_native_composed_attention(
        candidate, sequence_length=sequence
    )
    if report.installed_paths != ("attention",):
        raise RuntimeError(report)
    device = xm.xla_device()
    safe, candidate = safe.to(device), candidate.to(device)
    hidden_cpu, output_gradient, cosine, sine, mask = _inputs(
        device, sequence
    )
    safe_trainables = _trainables(safe)
    candidate_trainables = dict(_trainables(candidate))
    safe_optimizer = torch.optim.AdamW(
        [value for _, value in safe_trainables], lr=1e-3,
        betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        [candidate_trainables[name] for name, _ in safe_trainables], lr=1e-3,
        betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False,
    )

    # Establish the evolving state used by the disputed boundary step.
    step0_gradients = []
    if args.state_steps:
        for model, trainables, optimizer in (
            (safe, safe_trainables, safe_optimizer),
            (candidate, list(candidate_trainables.items()), candidate_optimizer),
        ):
            hidden = hidden_cpu.to(device).requires_grad_(True)
            output = model.attention(hidden, (cosine, sine), mask)[0]
            gradients = torch.autograd.grad(
                output, [value for _, value in trainables], output_gradient
            )
            for (_, parameter), gradient in zip(trainables, gradients):
                parameter.grad = gradient
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step0_gradients.append(gradients)
        if args.restore_exact_state:
            with torch.no_grad():
                for name, parameter in safe_trainables:
                    candidate_trainables[name].copy_(parameter)
    torch_xla.sync(wait=True)
    step0_parameters = {
        name: _comparison(
            parameter.cpu(), candidate_trainables[name].cpu()
        )
        for name, parameter in safe_trainables
    }

    captures = ({}, {})
    hooks = []
    for capture, model in ((captures[0], safe),):
        attention = model.attention
        for name in ("q", "k", "v"):
            projection = getattr(attention, f"{name}_proj")
            hooks.append(projection.register_forward_hook(
                lambda _m, _i, out, key=name, target=capture:
                target.__setitem__(f"{key}_projection", out)
            ))
        for name in ("q", "k"):
            norm = getattr(attention, f"{name}_norm")
            hooks.append(norm.register_forward_pre_hook(
                lambda _m, inputs, key=name, target=capture:
                target.__setitem__(f"{key}_norm_input", inputs[0])
            ))
            hooks.append(norm.register_forward_hook(
                lambda _m, _i, out, key=name, target=capture:
                target.__setitem__(f"{key}_norm_output", out)
            ))

    safe_hidden = hidden_cpu.to(device).requires_grad_(True)
    safe_output = safe.attention(
        safe_hidden, (cosine, sine), mask
    )[0]
    attention = candidate.attention
    candidate_hidden = hidden_cpu.to(device).requires_grad_(True)
    q_projection = attention.q_proj(candidate_hidden)
    k_projection = attention.k_proj(candidate_hidden)
    v_projection = attention.v_proj(candidate_hidden)
    q_projection, k_projection, v_projection = (
        attach_native_qkv_projection_backward(
            q_projection,
            k_projection,
            v_projection,
            candidate_hidden,
            q_parts=_attention_adapter_parts(attention.q_proj),
            k_parts=_attention_adapter_parts(attention.k_proj),
            v_parts=_attention_adapter_parts(attention.v_proj),
            arena=getattr(attention, "_tt_composed_qkv_arena", None),
            split_buffers=tuple(
                getattr(attention, name)
                for name in attention._tt_composed_qkv_split_buffer_names
            ),
            qk_gradient_buffers=(
                attention._tt_composed_q_gradient_boundary,
                attention._tt_composed_k_gradient_boundary,
            ),
        )
    )
    q_norm_input = q_projection.reshape(1, sequence, 16, 128)
    k_norm_input = k_projection.reshape(1, sequence, 8, 128)
    q_norm_output = native_qk_rmsnorm(
        q_norm_input,
        attention.q_norm.weight,
        epsilon=attention._tt_composed_q_epsilon,
        bf16_seed=attention._tt_composed_bf16_seed,
        fp32_seed=attention._tt_composed_fp32_seed,
        token_major_heads=True,
        arena_nonce_base=1024,
        backward_output=attention._tt_composed_q_gradient_boundary,
    )
    k_norm_output = native_qk_rmsnorm(
        k_norm_input,
        attention.k_norm.weight,
        epsilon=attention._tt_composed_k_epsilon,
        bf16_seed=attention._tt_composed_bf16_seed,
        fp32_seed=attention._tt_composed_fp32_seed,
        token_major_heads=True,
        arena_nonce_base=2048,
        backward_output=attention._tt_composed_k_gradient_boundary,
    )
    v_heads = v_projection.reshape(1, sequence, 8, 128).transpose(
        1, 2
    ).contiguous()
    head = native_composed_attention(
        q_norm_output,
        k_norm_output,
        v_heads,
        cosine,
        sine,
        mask[..., :sequence, :sequence],
        scale=float(attention.scaling),
        arena=(
            NativeComposedAttentionArenaGroup(tuple(
                NativeComposedAttentionArena(**{
                    field: getattr(attention, name)
                    for field, name in chunk_names
                })
                for chunk_names in attention._tt_composed_arena_chunk_names
            ))
            if hasattr(attention, "_tt_composed_arena_chunk_names")
            else NativeComposedAttentionArena(
                prefix=attention._tt_composed_arena_prefix,
                head=attention._tt_composed_arena_head,
                probability=attention._tt_composed_arena_probability,
                gradients=attention._tt_composed_arena_gradients,
                inverse_rope=attention._tt_composed_arena_inverse_rope,
            )
        ),
    )
    candidate_output = attention.o_proj(
        head.transpose(1, 2).contiguous().reshape(1, sequence, 2048)
    )
    captures[1].update({
        "q_projection": q_projection,
        "k_projection": k_projection,
        "v_projection": v_projection,
        "q_norm_input": q_norm_input,
        "k_norm_input": k_norm_input,
        "q_norm_output": q_norm_output,
        "k_norm_output": k_norm_output,
    })
    outputs = (safe_output, candidate_output)
    boundary_gradients = ({}, {})
    hook_names = {
        "none": (),
        "normalized": ("q_norm_output", "k_norm_output", "v_projection"),
        "projection": ("q_norm_input", "k_norm_input", "v_projection"),
        "q_projection": ("q_norm_input",),
        "k_projection": ("k_norm_input",),
        "v_projection": ("v_projection",),
        "qk_projection": ("q_norm_input", "k_norm_input"),
        "qv_projection": ("q_norm_input", "v_projection"),
        "kv_projection": ("k_norm_input", "v_projection"),
        "all": (
            "q_norm_output", "k_norm_output", "q_norm_input",
            "k_norm_input", "v_projection",
        ),
    }[args.hook_set]
    for target, capture in zip(boundary_gradients, captures):
        for name in hook_names:
            capture[name].register_hook(
                lambda gradient, key=name, result=target:
                result.__setitem__(key, gradient)
            )
    if args.capture_native_buffers:
        for name in ("q_norm_input", "k_norm_input"):
            if name not in boundary_gradients[0]:
                captures[0][name].register_hook(
                    lambda gradient, key=name:
                    boundary_gradients[0].__setitem__(key, gradient)
                )
    final_gradients = []
    for output, hidden, trainables in (
        (safe_output, safe_hidden, [value for _, value in safe_trainables]),
        (
            candidate_output,
            candidate_hidden,
            [candidate_trainables[name] for name, _ in safe_trainables],
        ),
    ):
        final_gradients.append(torch.autograd.grad(
            output, [hidden] + trainables, output_gradient
        ))
    torch_xla.sync(wait=True)
    for hook in hooks:
        hook.remove()

    result = {
        "schema": "tt-finetune-evolving-composed-attention-boundaries-v1",
        "step0_parameters": step0_parameters,
        "step1_forward": {
            key: _comparison(captures[0][key].cpu(), captures[1][key].cpu())
            for key in captures[0]
        } | {"output": _comparison(outputs[0].cpu(), outputs[1].cpu())},
        "step1_normalized_output_gradients": {
            name: _comparison(
                boundary_gradients[0][key].cpu(),
                boundary_gradients[1][key].cpu(),
            )
            for name, key in (
                ("q", "q_norm_output"),
                ("k", "k_norm_output"),
                ("v", "v_projection"),
            )
            if key in boundary_gradients[0] and key in boundary_gradients[1]
        },
        "step1_projection_output_gradients": {
            name: _comparison(
                boundary_gradients[0][key].cpu(),
                boundary_gradients[1][key].cpu(),
            )
            for name, key in (
                ("q", "q_norm_input"),
                ("k", "k_norm_input"),
                ("v", "v_projection"),
            )
            if key in boundary_gradients[0] and key in boundary_gradients[1]
        },
        "step1_final_gradients": {
            name: _comparison(reference.cpu(), value.cpu())
            for name, reference, value in zip(
                ["input"] + [name for name, _ in safe_trainables],
                final_gradients[0], final_gradients[1],
            )
        },
    }
    if args.capture_native_buffers:
        result["step1_native_projection_gradient_buffers"] = {
            "q": _comparison(
                boundary_gradients[0]["q_norm_input"].reshape(
                    sequence, 2048
                ).cpu(),
                attention._tt_composed_q_gradient_boundary.cpu(),
            ),
            "k": _comparison(
                boundary_gradients[0]["k_norm_input"].reshape(
                    sequence, 1024
                ).cpu(),
                attention._tt_composed_k_gradient_boundary.cpu(),
            ),
        }
    result["status"] = "accepted" if all(
        item["exact"]
        for section in result.values() if isinstance(section, dict)
        for item in section.values() if isinstance(item, dict) and "exact" in item
    ) else "mismatch"
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())

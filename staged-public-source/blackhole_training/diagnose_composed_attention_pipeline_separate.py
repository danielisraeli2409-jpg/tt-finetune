#!/usr/bin/env python3
"""Fresh-process stage matrix for the composed Qwen3 attention pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm

from blackhole_training.qualify_native_qk_composed_attention_module import (
    _AttentionContainer,
    _attention,
)
from tt_finetune.integration import install_native_composed_attention
from tt_finetune.integration.resident_attention import _attention_adapter_parts
from tt_finetune.kernels.native_composed_attention_autograd import (
    NativeComposedAttentionArena,
    NativeComposedAttentionArenaGroup,
    native_composed_attention,
)
from tt_finetune.kernels.native_qk_rmsnorm_autograd import native_qk_rmsnorm
from tt_finetune.kernels.native_qkv_projection_autograd import (
    attach_native_qkv_projection_backward,
)


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    half = value.shape[-1] // 2
    return torch.cat((-value[..., half:], value[..., :half]), dim=-1)


def _fingerprint(value: torch.Tensor) -> dict:
    cpu = value.detach().cpu().contiguous()
    return {
        "shape": list(cpu.shape),
        "sha256": hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "finite": bool(torch.isfinite(cpu.float()).all().item()),
    }


def _arena(attention):
    if hasattr(attention, "_tt_composed_arena_chunk_names"):
        return NativeComposedAttentionArenaGroup(tuple(
            NativeComposedAttentionArena(**{
                field: getattr(attention, name)
                for field, name in chunk_names
            })
            for chunk_names in attention._tt_composed_arena_chunk_names
        ))
    return NativeComposedAttentionArena(
        prefix=attention._tt_composed_arena_prefix,
        head=attention._tt_composed_arena_head,
        probability=attention._tt_composed_arena_probability,
        gradients=attention._tt_composed_arena_gradients,
        inverse_rope=attention._tt_composed_arena_inverse_rope,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("reference", "candidate"), required=True)
    parser.add_argument("--native-stages", default="projection,norm,attention")
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--module-wrapper", action="store_true")
    parser.add_argument("--direct-wrapper", action="store_true")
    parser.add_argument("--wrapper-views", action="store_true")
    parser.add_argument("--capture-wrapper-boundaries", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stages = frozenset(filter(None, args.native_stages.split(",")))
    unknown = stages - {"projection", "norm", "attention"}
    if unknown:
        raise ValueError(f"unknown native stages: {sorted(unknown)}")
    if args.backend == "candidate" and args.reference is None:
        raise ValueError("candidate requires --reference")
    if args.backend == "reference":
        stages = frozenset()
    sequence = args.sequence_length
    torch.manual_seed(0)
    model = _AttentionContainer(_attention()).to(torch.bfloat16)
    if args.backend == "candidate":
        report = install_native_composed_attention(model, sequence_length=sequence)
        if report.installed_paths != ("attention",):
            raise RuntimeError(report)
    device = xm.xla_device()
    model = model.to(device)
    attention = model.attention
    generator = torch.Generator().manual_seed(90210)
    hidden = torch.randn(
        (1, sequence, 2048), generator=generator, dtype=torch.bfloat16
    ).to(device)
    positions = torch.arange(sequence, dtype=torch.float32)
    frequencies = torch.arange(64, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(-frequencies[None, :] / 64)
    cosine = torch.cat((angles.cos(), angles.cos()), -1).to(torch.bfloat16).to(device)
    sine = torch.cat((angles.sin(), angles.sin()), -1).to(torch.bfloat16).to(device)
    mask = torch.triu(
        torch.full((sequence, sequence), float("-inf"), dtype=torch.bfloat16),
        diagonal=1,
    ).to(device)
    if args.module_wrapper or args.direct_wrapper:
        if args.backend != "candidate" or stages != {
            "projection", "norm", "attention"
        }:
            raise ValueError(
                "module wrapper diagnoses the complete candidate only"
            )
        attention._tt_composed_debug_capture = bool(
            args.capture_wrapper_boundaries
        )
        call = attention.forward if args.direct_wrapper else attention
        output = call(
            hidden,
            (cosine.reshape(1, sequence, 128), sine.reshape(1, sequence, 128)),
            mask.reshape(1, 1, sequence, sequence),
        )[0]
        torch_xla.sync(wait=True)
        result = {
            "schema": "tt-finetune-composed-pipeline-separate-v1",
            "backend": args.backend,
            "native_stages": sorted(stages),
            "module_wrapper": bool(args.module_wrapper),
            "direct_wrapper": bool(args.direct_wrapper),
            "sequence_length": sequence,
            "output": _fingerprint(output),
            "status": "reference_recorded",
        }
        if args.capture_wrapper_boundaries:
            result["boundaries"] = {
                name: _fingerprint(value)
                for name, value in attention._tt_composed_debug_tensors.items()
            }
        reference = json.loads(args.reference.read_text())
        exact = result["output"]["sha256"] == reference["output"]["sha256"]
        result["exact"] = exact
        result["status"] = "accepted" if exact else "mismatch"
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0 if exact else 1

    query = attention.q_proj(hidden)
    key = attention.k_proj(hidden)
    value = attention.v_proj(hidden)
    if "projection" in stages:
        query, key, value = attach_native_qkv_projection_backward(
            query, key, value, hidden,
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
    query = query.reshape(1, sequence, 16, 128)
    key = key.reshape(1, sequence, 8, 128)
    value = value.reshape(1, sequence, 8, 128).transpose(1, 2).contiguous()
    if "norm" in stages:
        query = native_qk_rmsnorm(
            query, attention.q_norm.weight,
            epsilon=attention._tt_composed_q_epsilon,
            bf16_seed=attention._tt_composed_bf16_seed,
            fp32_seed=attention._tt_composed_fp32_seed,
            token_major_heads=True, arena_nonce_base=1024,
            backward_output=attention._tt_composed_q_gradient_boundary,
        )
        key = native_qk_rmsnorm(
            key, attention.k_norm.weight,
            epsilon=attention._tt_composed_k_epsilon,
            bf16_seed=attention._tt_composed_bf16_seed,
            fp32_seed=attention._tt_composed_fp32_seed,
            token_major_heads=True, arena_nonce_base=2048,
            backward_output=attention._tt_composed_k_gradient_boundary,
        )
    else:
        query = attention.q_norm(query)
        key = attention.k_norm(key)
    if "attention" in stages:
        attention_cosine = (
            cosine.reshape(1, sequence, 128)
            if args.wrapper_views else cosine
        )
        attention_sine = (
            sine.reshape(1, sequence, 128)
            if args.wrapper_views else sine
        )
        attention_mask = (
            mask.reshape(1, 1, sequence, sequence)[
                ..., :sequence, :sequence
            ]
            if args.wrapper_views else mask
        )
        head = native_composed_attention(
            query, key, value,
            attention_cosine, attention_sine, attention_mask,
            scale=float(attention.scaling), arena=_arena(attention),
        )
    else:
        cosine_view = cosine.reshape(1, sequence, 1, 128)
        sine_view = sine.reshape(1, sequence, 1, 128)
        query_h = (
            query * cosine_view + _rotate_half(query) * sine_view
        ).transpose(1, 2)
        key_h = (
            key * cosine_view + _rotate_half(key) * sine_view
        ).transpose(1, 2)
        key_h = key_h.repeat_interleave(2, dim=1)
        value_h = value.repeat_interleave(2, dim=1)
        score = query_h @ key_h.transpose(-2, -1)
        score = score * float(attention.scaling) + mask.reshape(
            1, 1, sequence, sequence
        )
        probability = F.softmax(score, dim=-1, dtype=torch.float32)
        head = probability.to(torch.bfloat16) @ value_h
    merged = head.transpose(1, 2).contiguous().reshape(1, sequence, 2048)
    output = attention.o_proj(merged)
    torch_xla.sync(wait=True)
    result = {
        "schema": "tt-finetune-composed-pipeline-separate-v1",
        "backend": args.backend,
        "native_stages": sorted(stages),
        "sequence_length": sequence,
        "wrapper_views": bool(args.wrapper_views),
        "output": _fingerprint(output),
        "status": "reference_recorded",
    }
    exit_code = 0
    if args.reference is not None:
        reference = json.loads(args.reference.read_text())
        exact = result["output"]["sha256"] == reference["output"]["sha256"]
        result["exact"] = exact
        result["status"] = "accepted" if exact else "mismatch"
        exit_code = 0 if exact else 1
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

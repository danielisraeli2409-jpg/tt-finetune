#!/usr/bin/env python3
"""Silicon parity qualification for the typed composed attention owner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401 - activates the bundled TT runtime
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.native_composed_attention_autograd import (
    make_native_composed_attention_arena,
    native_composed_attention,
)


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    half = value.shape[-1] // 2
    return torch.cat((-value[..., half:], value[..., :half]), dim=-1)


def _safe(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    cosine = cosine.reshape(1, query.shape[1], 1, query.shape[-1])
    sine = sine.reshape(1, query.shape[1], 1, query.shape[-1])
    query = query * cosine + _rotate_half(query) * sine
    key = key * cosine + _rotate_half(key) * sine
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    group = query.shape[1] // key.shape[1]
    expanded_key = key.repeat_interleave(group, dim=1)
    expanded_value = value.repeat_interleave(group, dim=1)
    score = torch.matmul(query, expanded_key.transpose(-2, -1)) * scale
    score = score + mask.reshape(1, 1, score.shape[-2], score.shape[-1])
    probability = torch.softmax(score, dim=-1, dtype=torch.float32)
    return probability.to(query.dtype) @ expanded_value


def _comparison(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    equal = reference == candidate
    difference = (reference.float() - candidate.float()).abs()
    return {
        "exact": bool(torch.equal(reference, candidate)),
        "mismatches": int((~equal).sum().item()),
        "elements": int(reference.numel()),
        "max_abs": float(difference.max().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--query-heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(71703)
    q_shape = (1, args.sequence_length, args.query_heads, args.head_dim)
    k_shape = (1, args.sequence_length, args.kv_heads, args.head_dim)
    v_shape = (1, args.kv_heads, args.sequence_length, args.head_dim)
    query = torch.randn(q_shape, generator=generator, dtype=torch.bfloat16)
    key = torch.randn(k_shape, generator=generator, dtype=torch.bfloat16)
    value = torch.randn(v_shape, generator=generator, dtype=torch.bfloat16)
    gradient = torch.randn(
        (1, args.query_heads, args.sequence_length, args.head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    )
    positions = torch.arange(args.sequence_length, dtype=torch.float32)
    frequencies = torch.arange(args.head_dim // 2, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(
        -frequencies[None, :] / max(1, args.head_dim // 2)
    )
    cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(torch.bfloat16)
    sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(torch.bfloat16)
    mask = torch.triu(
        torch.full(
            (args.sequence_length, args.sequence_length),
            float("-inf"),
            dtype=torch.bfloat16,
        ),
        diagonal=1,
    )
    scale = args.head_dim ** -0.5
    device = xm.xla_device()

    q_ref = query.to(device).requires_grad_(True)
    k_ref = key.to(device).requires_grad_(True)
    v_ref = value.to(device).requires_grad_(True)
    cos_d, sin_d, mask_d = cosine.to(device), sine.to(device), mask.to(device)
    grad_d = gradient.to(device)
    reference = _safe(q_ref, k_ref, v_ref, cos_d, sin_d, mask_d, scale)
    reference_gradients = torch.autograd.grad(
        reference, (q_ref, k_ref, v_ref), grad_d
    )
    print("qualify: reference", flush=True)
    torch_xla.sync(wait=True)
    reference_cpu = reference.cpu().clone()
    reference_gradients_cpu = tuple(
        tensor.cpu().clone() for tensor in reference_gradients
    )

    q_native = query.to(device).requires_grad_(True)
    k_native = key.to(device).requires_grad_(True)
    v_native = value.to(device).requires_grad_(True)
    arena = make_native_composed_attention_arena(
        q_native, k_native, v_native
    )
    candidate = native_composed_attention(
        q_native,
        k_native,
        v_native,
        cos_d,
        sin_d,
        mask_d,
        scale=scale,
        arena=arena,
    )
    # Observe forward before the reusable private arenas enter backward.
    print("qualify: candidate forward", flush=True)
    torch_xla.sync(wait=True)
    candidate_cpu = candidate.cpu().clone()
    candidate = native_composed_attention(
        q_native,
        k_native,
        v_native,
        cos_d,
        sin_d,
        mask_d,
        scale=scale,
        arena=arena,
    )
    candidate_gradients = torch.autograd.grad(
        candidate, (q_native, k_native, v_native), grad_d
    )
    print("qualify: candidate backward", flush=True)
    torch_xla.sync(wait=True)
    candidate_gradients_cpu = tuple(
        tensor.cpu().clone() for tensor in candidate_gradients
    )

    result = {
        "schema": "tt-finetune-native-composed-attention-v1",
        "geometry": {
            "sequence_length": args.sequence_length,
            "query_heads": args.query_heads,
            "kv_heads": args.kv_heads,
            "head_dim": args.head_dim,
        },
        "forward": _comparison(reference_cpu, candidate_cpu),
        "backward": {
            name: _comparison(reference_value, candidate_value)
            for name, reference_value, candidate_value in zip(
                ("query", "key", "value"),
                reference_gradients_cpu,
                candidate_gradients_cpu,
            )
        },
    }
    result["status"] = (
        "accepted"
        if result["forward"]["exact"]
        and all(item["exact"] for item in result["backward"].values())
        else "mismatch"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())

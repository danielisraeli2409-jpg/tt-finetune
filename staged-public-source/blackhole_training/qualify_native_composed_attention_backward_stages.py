#!/usr/bin/env python3
"""Silicon parity diagnosis for composed-attention backward boundaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401 - activates the bundled TT runtime
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.full_attention_exact_math import (
    inverse_rope_gradient_exact,
)
from tt_finetune.kernels.native_attention_core import (
    make_attention_gradient_arena,
    native_attention_core_backward,
)
from tt_finetune.kernels.tt_lang_inverse_rope_backward import (
    build_tt_lang_inverse_rope_backward,
    inverse_rope_arena_shape,
)


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    half = value.shape[-1] // 2
    return torch.cat((-value[..., half:], value[..., :half]), dim=-1)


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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", type=int, default=128)
    parser.add_argument("--query-heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    args = parser.parse_args()
    sequence = args.sequence
    query_heads = args.query_heads
    kv_heads = args.kv_heads
    head_dim = args.head_dim
    if sequence <= 0 or sequence % 32:
        parser.error("--sequence must be a positive multiple of 32")
    if head_dim <= 0 or head_dim % 32:
        parser.error("--head-dim must be a positive multiple of 32")
    if query_heads <= 0 or kv_heads <= 0 or query_heads % kv_heads:
        parser.error("query heads must be a positive multiple of KV heads")
    generator = torch.Generator().manual_seed(71703)
    device = xm.xla_device()

    query = torch.randn(
        (1, sequence, query_heads, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    ).to(device)
    key = torch.randn(
        (1, sequence, kv_heads, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    ).to(device)
    value = torch.randn(
        (1, kv_heads, sequence, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    ).to(device)
    output_gradient = torch.randn(
        (1, query_heads, sequence, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    ).to(device)
    positions = torch.arange(sequence, dtype=torch.float32)
    frequencies = torch.arange(head_dim // 2, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(
        -frequencies[None, :] / max(1, head_dim // 2)
    )
    cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(
        torch.bfloat16
    ).to(device)
    sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(
        torch.bfloat16
    ).to(device)
    scale = head_dim**-0.5

    cosine_token = cosine.reshape(1, sequence, 1, head_dim)
    sine_token = sine.reshape(1, sequence, 1, head_dim)
    rotated_query = (
        query * cosine_token + _rotate_half(query) * sine_token
    ).transpose(1, 2).contiguous().detach().requires_grad_(True)
    rotated_key = (
        key * cosine_token + _rotate_half(key) * sine_token
    ).transpose(1, 2).contiguous().detach().requires_grad_(True)
    value_reference = value.detach().requires_grad_(True)
    group = query_heads // kv_heads
    expanded_key = rotated_key.repeat_interleave(group, dim=1)
    expanded_value = value_reference.repeat_interleave(group, dim=1)
    score = (rotated_query @ expanded_key.transpose(-2, -1)) * scale
    mask = torch.triu(
        torch.full(
            (sequence, sequence), float("-inf"), dtype=torch.bfloat16
        ),
        diagonal=1,
    ).to(device)
    probability = torch.softmax(
        score + mask.reshape(1, 1, sequence, sequence),
        dim=-1,
        dtype=torch.float32,
    )
    head = probability.to(torch.bfloat16) @ expanded_value
    core_reference = torch.autograd.grad(
        head,
        (rotated_query, rotated_key, value_reference),
        output_gradient,
    )
    torch_xla.sync(wait=True)
    core_reference_cpu = tuple(item.cpu().clone() for item in core_reference)

    core_candidate = native_attention_core_backward(
        probability.detach(),
        output_gradient,
        rotated_query.detach(),
        rotated_key.detach(),
        value.detach(),
        scale=scale,
        arena=make_attention_gradient_arena(rotated_query, rotated_key),
        resident_owner=True,
    )
    torch_xla.sync(wait=True)
    core_candidate_cpu = tuple(item.cpu().clone() for item in core_candidate)

    inverse_reference = (
        inverse_rope_gradient_exact(
            core_reference[0].transpose(1, 2), cosine_token, sine_token
        ),
        inverse_rope_gradient_exact(
            core_reference[1].transpose(1, 2), cosine_token, sine_token
        ),
    )
    inverse_arena = torch.zeros(
        inverse_rope_arena_shape(
            sequence_length=sequence,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
        ),
        dtype=torch.bfloat16,
        device=device,
    )
    inverse_packed = build_tt_lang_inverse_rope_backward(
        sequence_length=sequence,
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
    )(
        core_reference[0].reshape(query_heads * sequence, head_dim),
        core_reference[1].reshape(kv_heads * sequence, head_dim),
        cosine,
        sine,
        inverse_arena,
    )
    q_rows = query_heads * sequence
    k_rows = kv_heads * sequence
    inverse_candidate = (
        inverse_packed[:q_rows]
        .reshape(1, query_heads, sequence, head_dim)
        .transpose(1, 2),
        inverse_packed[q_rows : q_rows + k_rows]
        .reshape(1, kv_heads, sequence, head_dim)
        .transpose(1, 2),
    )
    torch_xla.sync(wait=True)
    inverse_reference_cpu = tuple(
        item.cpu().clone() for item in inverse_reference
    )
    inverse_candidate_cpu = tuple(
        item.cpu().clone() for item in inverse_candidate
    )

    result = {
        "schema": "tt-finetune-native-composed-attention-backward-stages-v1",
        "geometry": {
            "sequence": sequence,
            "query_heads": query_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
        },
        "core": {
            name: _comparison(reference, candidate)
            for name, reference, candidate in zip(
                ("query", "key", "value"),
                core_reference_cpu,
                core_candidate_cpu,
            )
        },
        "inverse_rope": {
            name: _comparison(reference, candidate)
            for name, reference, candidate in zip(
                ("query", "key"),
                inverse_reference_cpu,
                inverse_candidate_cpu,
            )
        },
    }
    result["status"] = (
        "accepted"
        if all(item["exact"] for item in result["core"].values())
        and all(item["exact"] for item in result["inverse_rope"].values())
        else "mismatch"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())

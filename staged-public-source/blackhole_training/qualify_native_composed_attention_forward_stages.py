#!/usr/bin/env python3
"""Locate the first exactness divergence in the composed attention forward."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.tt_lang_attention_forward_core_outputs import (
    build_tt_lang_attention_forward_core_outputs,
)
from tt_finetune.kernels.tt_lang_attention_forward_prefix import (
    attention_forward_prefix_arena_shape,
    build_tt_lang_attention_forward_prefix,
)
from tt_finetune.kernels.native_composed_attention_autograd import (
    _page_rows_to_matrix,
)


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    half = value.shape[-1] // 2
    return torch.cat((-value[..., half:], value[..., :half]), dim=-1)


def _compare(left: torch.Tensor, right: torch.Tensor) -> dict:
    difference = (left.float() - right.float()).abs()
    return {
        "exact": bool(torch.equal(left, right)),
        "mismatches": int((left != right).sum().item()),
        "elements": int(left.numel()),
        "max_abs": float(difference.max().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--query-heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument(
        "--stop-after-prefix", action="store_true",
        help="qualify RoPE/QK only, without compiling the softmax/value tail",
    )
    parser.add_argument(
        "--candidate-only", action="store_true",
        help="run only the native stages to isolate device lifecycle failures",
    )
    args = parser.parse_args()
    sequence = args.sequence_length
    query_heads = args.query_heads
    kv_heads = args.kv_heads
    head_dim = args.head_dim
    if sequence <= 0 or sequence % 32:
        raise ValueError("sequence length must be positive and tile aligned")
    if head_dim <= 0 or head_dim % 64:
        raise ValueError("head dimension must contain two equal tile halves")
    if query_heads <= 0 or kv_heads <= 0 or query_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    if query_heads * (sequence // 32) > 110:
        raise ValueError("one diagnostic chunk exceeds the P150a worker grid")
    generator = torch.Generator().manual_seed(71703)
    query = torch.randn(
        (1, sequence, query_heads, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    )
    key = torch.randn(
        (1, sequence, kv_heads, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    )
    value = torch.randn(
        (1, kv_heads, sequence, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    )
    positions = torch.arange(sequence, dtype=torch.float32)
    frequencies = torch.arange(head_dim // 2, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(
        -frequencies[None, :] / (head_dim // 2)
    )
    cosine = torch.cat((angles.cos(), angles.cos()), -1).to(torch.bfloat16)
    sine = torch.cat((angles.sin(), angles.sin()), -1).to(torch.bfloat16)
    mask = torch.triu(
        torch.full((sequence, sequence), float("-inf"), dtype=torch.bfloat16),
        diagonal=1,
    )
    scale = head_dim**-0.5
    device = xm.xla_device()
    q, k, v = query.to(device), key.to(device), value.to(device)
    cos_d, sin_d, mask_d = cosine.to(device), sine.to(device), mask.to(device)
    group = query_heads // kv_heads
    if not args.candidate_only:
        cos_view = cos_d.reshape(1, sequence, 1, head_dim)
        sin_view = sin_d.reshape(1, sequence, 1, head_dim)
        q_safe = (q * cos_view + _rotate_half(q) * sin_view).transpose(1, 2)
        k_safe = (k * cos_view + _rotate_half(k) * sin_view).transpose(1, 2)
        score_safe = (
            torch.matmul(
                q_safe, k_safe.repeat_interleave(group, 1).transpose(-2, -1)
            )
            * scale
            + mask_d.reshape(1, 1, sequence, sequence)
        )
        if not args.stop_after_prefix:
            probability_safe = torch.softmax(score_safe, -1, dtype=torch.float32)
            head_safe = probability_safe.to(torch.bfloat16) @ v.repeat_interleave(
                group, 1
            )
        torch_xla.sync(wait=True)
        safe_tensors = (q_safe, k_safe, score_safe)
        if not args.stop_after_prefix:
            safe_tensors += (probability_safe, head_safe)
        safe_cpu = tuple(tensor.cpu().clone() for tensor in safe_tensors)

    arena = torch.zeros(
        attention_forward_prefix_arena_shape(
            sequence_length=sequence,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
        ),
        dtype=torch.bfloat16,
        device=device,
    )
    prefix = build_tt_lang_attention_forward_prefix(
        sequence_length=sequence,
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        scale=scale,
    )(
        q.reshape(sequence, query_heads * head_dim),
        k.reshape(sequence, kv_heads * head_dim),
        cos_d,
        sin_d,
        mask_d,
        arena,
    )
    seq_tiles, dim_tiles = sequence // 32, head_dim // 32
    q_rows = query_heads * seq_tiles * dim_tiles * 32
    k_rows = kv_heads * seq_tiles * dim_tiles * 32
    q_native = _page_rows_to_matrix(
        prefix[:q_rows],
        outer=query_heads,
        row_tiles=seq_tiles,
        column_tiles=dim_tiles,
    )
    k_native = _page_rows_to_matrix(
        prefix[q_rows : q_rows + k_rows],
        outer=kv_heads,
        row_tiles=seq_tiles,
        column_tiles=dim_tiles,
    )
    score_native = _page_rows_to_matrix(
        prefix[q_rows + k_rows :],
        outer=query_heads,
        row_tiles=seq_tiles,
        column_tiles=seq_tiles,
    )
    if not args.stop_after_prefix:
        head_output = torch.zeros(
            (query_heads * sequence, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        probability_output = torch.zeros(
            (query_heads * sequence, sequence),
            dtype=torch.float32,
            device=device,
        )
        head_native, probability_native = (
            build_tt_lang_attention_forward_core_outputs(
                sequence_length=sequence,
                query_heads=query_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
            )(
                score_native.reshape(query_heads * sequence, sequence),
                v.reshape(kv_heads * sequence, head_dim),
                head_output,
                probability_output,
            )
        )
    torch_xla.sync(wait=True)
    native_tensors = (q_native, k_native, score_native)
    names = ("q_rope", "k_rope", "score")
    if not args.stop_after_prefix:
        native_tensors += (
            probability_native.reshape(
                1, query_heads, sequence, sequence
            ),
            head_native.reshape(1, query_heads, sequence, head_dim),
        )
        names += ("probability", "head")
    native_cpu = tuple(
        tensor.cpu().clone() for tensor in native_tensors
    )
    result = {
        "schema": "tt-finetune-composed-attention-forward-stages-v1",
        "geometry": {
            "sequence_length": sequence,
            "query_heads": query_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
        },
    }
    if args.candidate_only:
        result["native"] = {
            name: {
                "shape": list(tensor.shape),
                "finite": bool(torch.isfinite(tensor.float()).all().item()),
                "sha256": hashlib.sha256(
                    tensor.contiguous().view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            }
            for name, tensor in zip(names, native_cpu)
        }
        result["status"] = "candidate_completed"
    else:
        result["comparisons"] = {
            name: _compare(safe, native)
            for name, safe, native in zip(names, safe_cpu, native_cpu)
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if args.candidate_only:
        return 0
    return 0 if all(
        item["exact"] for item in result["comparisons"].values()
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())

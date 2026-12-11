#!/usr/bin/env python3
"""Run one composed-attention forward stage to isolate device lifecycle bugs."""

from __future__ import annotations

import argparse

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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prefix", "core"), required=True)
    args = parser.parse_args()
    sequence, query_heads, kv_heads, head_dim = 128, 16, 8, 128
    generator = torch.Generator().manual_seed(71703)
    device = xm.xla_device()

    if args.stage == "prefix":
        query = torch.randn(
            (sequence, query_heads * head_dim),
            generator=generator,
            dtype=torch.bfloat16,
        ).to(device)
        key = torch.randn(
            (sequence, kv_heads * head_dim),
            generator=generator,
            dtype=torch.bfloat16,
        ).to(device)
        cosine = torch.randn(
            (sequence, head_dim), generator=generator, dtype=torch.bfloat16
        ).to(device)
        sine = torch.randn(
            (sequence, head_dim), generator=generator, dtype=torch.bfloat16
        ).to(device)
        mask = torch.triu(
            torch.full(
                (sequence, sequence), float("-inf"), dtype=torch.bfloat16
            ),
            diagonal=1,
        ).to(device)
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
        result = build_tt_lang_attention_forward_prefix(
            sequence_length=sequence,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            scale=head_dim**-0.5,
        )(query, key, cosine, sine, mask, arena)
    else:
        scores = torch.randn(
            (query_heads * sequence, sequence),
            generator=generator,
            dtype=torch.bfloat16,
        ).to(device)
        value = torch.randn(
            (kv_heads * sequence, head_dim),
            generator=generator,
            dtype=torch.bfloat16,
        ).to(device)
        head = torch.zeros(
            (query_heads * sequence, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        probability = torch.zeros(
            (query_heads * sequence, sequence),
            dtype=torch.float32,
            device=device,
        )
        result = build_tt_lang_attention_forward_core_outputs(
            sequence_length=sequence,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
        )(scores, value, head, probability)

    print(f"diagnose: execute {args.stage}", flush=True)
    torch_xla.sync(wait=True)
    tensors = result if isinstance(result, tuple) else (result,)
    for index, tensor in enumerate(tensors):
        value = tensor.cpu()
        print(
            f"diagnose: {args.stage} output[{index}] "
            f"shape={tuple(value.shape)} finite="
            f"{bool(torch.isfinite(value.float()).all())}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

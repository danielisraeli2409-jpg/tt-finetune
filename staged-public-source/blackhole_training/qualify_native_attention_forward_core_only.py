#!/usr/bin/env python3
"""Isolate the typed native softmax/value attention tail on Blackhole."""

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


def _fingerprint(tensor: torch.Tensor) -> dict[str, object]:
    cpu = tensor.detach().cpu().contiguous()
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "finite": bool(torch.isfinite(cpu.float()).all().item()),
        "sha256": hashlib.sha256(
            cpu.view(torch.uint8).numpy().tobytes()
        ).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-length", type=int, default=320)
    parser.add_argument("--query-heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--reference-only", action="store_true",
        help="run the matching framework softmax/BMM path without native code",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sequence = args.sequence_length
    qh, kvh, dim = args.query_heads, args.kv_heads, args.head_dim
    if sequence <= 0 or sequence % 32 or dim <= 0 or dim % 32:
        raise ValueError("S and D must be positive tile multiples")
    if qh <= 0 or kvh <= 0 or qh % kvh:
        raise ValueError("query heads must be divisible by KV heads")
    if qh * (sequence // 32) > 110:
        raise ValueError("attention rows exceed the P150a worker grid")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")

    generator = torch.Generator().manual_seed(91027)
    scores = torch.randn(
        (qh * sequence, sequence),
        generator=generator,
        dtype=torch.bfloat16,
    )
    causal = torch.triu(
        torch.full((sequence, sequence), float("-inf"), dtype=torch.bfloat16),
        diagonal=1,
    )
    scores = scores.reshape(qh, sequence, sequence) + causal
    value = torch.randn(
        (kvh * sequence, dim),
        generator=generator,
        dtype=torch.bfloat16,
    )
    device = xm.xla_device()
    scores_d = scores.reshape(qh * sequence, sequence).to(device)
    value_d = value.to(device)
    operation = None
    if not args.reference_only:
        operation = build_tt_lang_attention_forward_core_outputs(
            sequence_length=sequence,
            query_heads=qh,
            kv_heads=kvh,
            head_dim=dim,
        )
    invocations: list[dict[str, object]] = []
    for invocation in range(args.repeats):
        if args.reference_only:
            probability = torch.softmax(
                scores_d.reshape(1, qh, sequence, sequence),
                -1,
                dtype=torch.float32,
            )
            head = probability.to(torch.bfloat16) @ value_d.reshape(
                1, kvh, sequence, dim
            ).repeat_interleave(qh // kvh, 1)
            probability = probability.reshape(qh * sequence, sequence)
            head = head.reshape(qh * sequence, dim)
        else:
            head_output = torch.zeros(
                (qh * sequence, dim), dtype=torch.bfloat16, device=device
            )
            probability_output = torch.zeros(
                (qh * sequence, sequence), dtype=torch.float32, device=device
            )
            head, probability = operation(
                scores_d, value_d, head_output, probability_output
            )
        # Synchronize every invocation independently.  Building one lazy graph
        # containing N copies would not exercise executable/CB lifecycle reuse.
        torch_xla.sync(wait=True)
        invocations.append(
            {
                "invocation": invocation,
                "head": _fingerprint(head),
                "probability": _fingerprint(probability),
            }
        )
    first = invocations[0]
    repeated_exact = all(
        item["head"]["sha256"] == first["head"]["sha256"]
        and item["probability"]["sha256"]
        == first["probability"]["sha256"]
        for item in invocations[1:]
    )
    result = {
        "schema": "tt-finetune-native-attention-forward-core-only-v1",
        "path": "reference" if args.reference_only else "native_candidate",
        "geometry": {"S": sequence, "QH": qh, "KVH": kvh, "D": dim},
        "head": invocations[-1]["head"],
        "probability": invocations[-1]["probability"],
        "repeats": args.repeats,
        "repeated_exact": repeated_exact,
        "invocations": invocations,
        "status": "candidate_completed",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

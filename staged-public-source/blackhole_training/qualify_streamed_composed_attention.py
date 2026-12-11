#!/usr/bin/env python3
"""Bounded-memory silicon smoke for the reconciled composed attention owner.

This intentionally does not compare against the decomposed SxS graph.  The
frozen native streamed path has its own accepted numerical contract.  This
qualification proves shape admission, repeated execution, finite gradients,
and deterministic reuse without compiling an obsolete dense oracle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.attention_block_planner import (
    plan_streamed_attention_owner,
)
from tt_finetune.kernels.native_composed_attention_autograd import (
    NativeStreamedComposedAttentionArena,
    make_native_composed_attention_arena,
    native_composed_attention,
)


def _record(tensor: torch.Tensor) -> dict:
    value = tensor.detach().cpu().contiguous()
    raw = value.view(torch.uint8).numpy().tobytes()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "finite": bool(torch.isfinite(value.float()).all().item()),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", type=int, required=True)
    parser.add_argument("--query-heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = plan_streamed_attention_owner(
        batch_size=1,
        sequence_length=args.sequence,
        query_heads=args.query_heads,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
    )
    generator = torch.Generator().manual_seed(81273)
    query_cpu = torch.randn(
        (1, args.sequence, args.query_heads, args.head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    )
    key_cpu = torch.randn(
        (1, args.sequence, args.kv_heads, args.head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    )
    value_cpu = torch.randn(
        (1, args.kv_heads, args.sequence, args.head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    )
    gradient_cpu = torch.randn(
        (1, args.query_heads, args.sequence, args.head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    )
    positions = torch.arange(args.sequence, dtype=torch.float32)
    frequencies = torch.arange(args.head_dim // 2, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(
        -frequencies[None, :] / max(1, args.head_dim // 2)
    )
    cosine_cpu = torch.cat((angles.cos(), angles.cos()), dim=-1).to(
        torch.bfloat16
    )
    sine_cpu = torch.cat((angles.sin(), angles.sin()), dim=-1).to(
        torch.bfloat16
    )
    device = xm.xla_device()
    cosine = cosine_cpu.to(device)
    sine = sine_cpu.to(device)
    gradient = gradient_cpu.to(device)
    records = []
    for repetition in range(args.repetitions):
        query = query_cpu.to(device).requires_grad_(True)
        key = key_cpu.to(device).requires_grad_(True)
        value = value_cpu.to(device).requires_grad_(True)
        arena = make_native_composed_attention_arena(query, key, value)
        if not isinstance(arena, NativeStreamedComposedAttentionArena):
            raise RuntimeError("qualification did not select streamed owner")
        result = native_composed_attention(
            query,
            key,
            value,
            cosine,
            sine,
            torch.empty(0, dtype=torch.bfloat16, device=device),
            scale=args.head_dim ** -0.5,
            arena=arena,
        )
        gradients = torch.autograd.grad(
            result, (query, key, value), gradient
        )
        torch_xla.sync(wait=True)
        records.append({
            "repetition": repetition,
            "output": _record(result),
            "gradients": {
                name: _record(tensor)
                for name, tensor in zip(("query", "key", "value"), gradients)
            },
        })
    hashes = [
        (record["output"]["sha256"],) + tuple(
            record["gradients"][name]["sha256"]
            for name in ("query", "key", "value")
        )
        for record in records
    ]
    finite = all(
        record["output"]["finite"]
        and all(item["finite"] for item in record["gradients"].values())
        for record in records
    )
    deterministic = len(set(hashes)) == 1
    result = {
        "schema": "tt-finetune-streamed-composed-attention-v1",
        "geometry": {
            "sequence": args.sequence,
            "query_heads": args.query_heads,
            "kv_heads": args.kv_heads,
            "head_dim": args.head_dim,
        },
        "memory": {
            "peak_cb_bytes_per_core": plan.peak_cb_bytes_per_core,
            "sequence_dependent_cb": False,
            "full_sxs_dram": plan.full_sxs_dram,
            "inverse_rope_destination_elements": (
                (args.query_heads + args.kv_heads)
                * args.sequence
                * args.head_dim
            ),
        },
        "records": records,
        "deterministic_reuse": deterministic,
        "status": "accepted" if finite and deterministic else "failed",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())

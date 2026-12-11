#!/usr/bin/env python3
"""Fresh-process forward authority for the split Q/K/V autograd boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from blackhole_training.qualify_native_qk_composed_attention_module import (
    _AttentionContainer,
    _attention,
)
from tt_finetune.integration import install_native_composed_attention
from tt_finetune.integration.resident_attention import _attention_adapter_parts
from tt_finetune.kernels.native_qkv_projection_autograd import (
    attach_native_qkv_projection_backward,
)


def _fingerprint(value: torch.Tensor) -> dict:
    cpu = value.detach().cpu().contiguous()
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "sha256": hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("reference", "candidate"), required=True)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.backend == "candidate" and args.reference is None:
        raise ValueError("candidate requires --reference")
    torch.manual_seed(0)
    model = _AttentionContainer(_attention()).to(torch.bfloat16)
    if args.backend == "candidate":
        report = install_native_composed_attention(
            model, sequence_length=args.sequence_length
        )
        if report.installed_paths != ("attention",):
            raise RuntimeError(report)
    device = xm.xla_device()
    model = model.to(device)
    attention = model.attention
    generator = torch.Generator().manual_seed(90210)
    hidden = torch.randn(
        (1, args.sequence_length, 2048),
        generator=generator, dtype=torch.bfloat16,
    ).to(device)
    query = attention.q_proj(hidden)
    key = attention.k_proj(hidden)
    value = attention.v_proj(hidden)
    if args.backend == "candidate":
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
    torch_xla.sync(wait=True)
    result = {
        "schema": "tt-finetune-qkv-projection-forward-separate-v1",
        "backend": args.backend,
        "sequence_length": args.sequence_length,
        "outputs": {
            "q": _fingerprint(query),
            "k": _fingerprint(key),
            "v": _fingerprint(value),
        },
        "status": "reference_recorded",
    }
    exit_code = 0
    if args.reference is not None:
        reference = json.loads(args.reference.read_text())
        differences = [
            name for name in ("q", "k", "v")
            if result["outputs"][name]["sha256"]
            != reference["outputs"][name]["sha256"]
        ]
        result["differences"] = differences
        result["status"] = "accepted" if not differences else "mismatch"
        exit_code = 0 if not differences else 1
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

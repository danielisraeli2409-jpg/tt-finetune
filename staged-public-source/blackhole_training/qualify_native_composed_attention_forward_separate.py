#!/usr/bin/env python3
"""Fresh-process authority for the grouped composed-attention forward."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.native_composed_attention_autograd import (
    make_native_composed_attention_arena,
    native_composed_attention,
)
from tt_finetune.kernels.native_qk_rmsnorm_autograd import native_qk_rmsnorm


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    half = value.shape[-1] // 2
    return torch.cat((-value[..., half:], value[..., :half]), dim=-1)


def _fingerprint(value: torch.Tensor) -> dict:
    cpu = value.detach().cpu().contiguous()
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "finite": bool(torch.isfinite(cpu.float()).all().item()),
        "sha256": hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("reference", "candidate"), required=True)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--query-heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--qk-rmsnorm", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.backend == "candidate" and args.reference is None:
        raise ValueError("candidate requires --reference")
    sequence = args.sequence_length
    qh, kvh, head_dim = args.query_heads, args.kv_heads, args.head_dim
    generator = torch.Generator().manual_seed(71703)
    query = torch.randn(
        (1, sequence, qh, head_dim), generator=generator, dtype=torch.bfloat16
    )
    key = torch.randn(
        (1, sequence, kvh, head_dim), generator=generator, dtype=torch.bfloat16
    )
    value = torch.randn(
        (1, kvh, sequence, head_dim), generator=generator, dtype=torch.bfloat16
    )
    q_gamma = torch.randn(
        (head_dim,), generator=generator, dtype=torch.bfloat16
    )
    k_gamma = torch.randn(
        (head_dim,), generator=generator, dtype=torch.bfloat16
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
    device = xm.xla_device()
    q, k, v = query.to(device), key.to(device), value.to(device)
    q_gamma_d, k_gamma_d = q_gamma.to(device), k_gamma.to(device)
    cosine_d, sine_d, mask_d = cosine.to(device), sine.to(device), mask.to(device)
    scale = head_dim**-0.5
    if args.qk_rmsnorm:
        if args.backend == "reference":
            def safe_norm(values, gamma):
                source = values.float()
                variance = source.pow(2).mean(-1, keepdim=True)
                return gamma * (
                    source * torch.rsqrt(variance + 1.0e-6)
                ).to(values.dtype)

            q = safe_norm(q, q_gamma_d)
            k = safe_norm(k, k_gamma_d)
        else:
            bf16_seed = torch.zeros(
                (32, head_dim), dtype=torch.bfloat16, device=device
            )
            fp32_seed = torch.zeros(
                (32, head_dim), dtype=torch.float32, device=device
            )
            q = native_qk_rmsnorm(
                q, q_gamma_d, epsilon=1.0e-6,
                bf16_seed=bf16_seed, fp32_seed=fp32_seed,
                token_major_heads=True, arena_nonce_base=1024,
                backward_output=torch.full(
                    (sequence, qh * head_dim), -17.0,
                    dtype=torch.bfloat16, device=device,
                ),
            )
            k = native_qk_rmsnorm(
                k, k_gamma_d, epsilon=1.0e-6,
                bf16_seed=bf16_seed, fp32_seed=fp32_seed,
                token_major_heads=True, arena_nonce_base=2048,
                backward_output=torch.full(
                    (sequence, kvh * head_dim), -19.0,
                    dtype=torch.bfloat16, device=device,
                ),
            )
    if args.backend == "reference":
        cosine_view = cosine_d.reshape(1, sequence, 1, head_dim)
        sine_view = sine_d.reshape(1, sequence, 1, head_dim)
        q_rotated = (q * cosine_view + _rotate_half(q) * sine_view).transpose(1, 2)
        k_rotated = (k * cosine_view + _rotate_half(k) * sine_view).transpose(1, 2)
        group = qh // kvh
        score = (
            torch.matmul(
                q_rotated,
                k_rotated.repeat_interleave(group, 1).transpose(-2, -1),
            )
            * scale
            + mask_d.reshape(1, 1, sequence, sequence)
        )
        probability = torch.softmax(score, -1, dtype=torch.float32)
        output = probability.to(torch.bfloat16) @ v.repeat_interleave(group, 1)
    else:
        arena = make_native_composed_attention_arena(q, k, v)
        output = native_composed_attention(
            q, k, v, cosine_d, sine_d, mask_d,
            scale=scale, arena=arena,
        )
    torch_xla.sync(wait=True)
    result = {
        "schema": "tt-finetune-composed-attention-forward-separate-v1",
        "backend": args.backend,
        "geometry": {
            "S": sequence, "QH": qh, "KVH": kvh, "D": head_dim,
            "qk_rmsnorm": bool(args.qk_rmsnorm),
        },
        "output": _fingerprint(output),
        "status": "reference_recorded",
    }
    exit_code = 0
    if args.reference is not None:
        reference = json.loads(args.reference.read_text())
        exact = result["output"]["sha256"] == reference["output"]["sha256"]
        result["status"] = "accepted" if exact else "mismatch"
        result["exact"] = exact
        exit_code = 0 if exact else 1
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

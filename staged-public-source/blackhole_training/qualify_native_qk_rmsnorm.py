#!/usr/bin/env python3
"""Silicon qualification for the semantic Q/K per-head RMSNorm owner."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time

import tt_finetune  # Activates the bundled TT user-space runtime.
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from tt_finetune.kernels.native_qk_rmsnorm_autograd import native_qk_rmsnorm
from tt_finetune.kernels.tt_lang_rmsnorm_forward import (
    build_tt_lang_rmsnorm_forward,
)


def _summary(values: list[float], warmups: int) -> dict[str, float]:
    measured = sorted(values[warmups:])

    def percentile(fraction: float) -> float:
        position = fraction * (len(measured) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return measured[lower]
        return (
            measured[lower] * (upper - position)
            + measured[upper] * (position - lower)
        )

    return {
        "median_seconds": statistics.median(measured),
        "p10_seconds": percentile(0.1),
        "p90_seconds": percentile(0.9),
    }


def _safe(values: torch.Tensor, gamma: torch.Tensor, epsilon: float):
    source = values.float()
    variance = source.pow(2).mean(-1, keepdim=True)
    normalized = source * torch.rsqrt(variance + epsilon)
    return gamma * normalized.to(values.dtype)


def _safe_input_gradient(
    values: torch.Tensor,
    output_gradient: torch.Tensor,
    gamma: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Spell the accepted AOTAutograd BF16/FP32 edge order explicitly."""

    hidden = values.shape[-1]
    source = values.float()
    variance = source.pow(2.0).sum(dim=-1) * (1.0 / hidden)
    rstd = torch.rsqrt(variance.reshape(*values.shape[:-1], 1) + epsilon)
    weighted = (output_gradient * gamma).float()
    direct = weighted * rstd
    correlation = (weighted * source).sum(dim=-1, keepdim=True)
    coefficient = (-0.5 * correlation) * rstd.pow(3.0)
    scaled = coefficient.expand_as(source) / float(hidden)
    derivative = source.pow(1.0) * 2.0
    return (direct + scaled * derivative).to(torch.bfloat16)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--epsilon", type=float, default=1.0e-6)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--warmups", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export-path", type=Path)
    args = parser.parse_args()
    if args.steps <= args.warmups:
        parser.error("--steps must exceed --warmups")
    if args.export_path is not None:
        torch_xla.set_custom_compile_options(
            {
                "export_path": str(args.export_path),
                "export_model_name": "native_qk_rmsnorm_qualification",
            }
        )

    generator = torch.Generator().manual_seed(29081)
    values = torch.randn(
        1,
        args.heads,
        args.sequence_length,
        args.head_dim,
        generator=generator,
        dtype=torch.bfloat16,
    )
    gamma = torch.randn(
        args.head_dim, generator=generator, dtype=torch.bfloat16
    )
    output_gradient = torch.randn(
        values.shape, generator=generator, dtype=torch.bfloat16
    )
    device = xm.xla_device()
    values_d = values.to(device).requires_grad_(True)
    gamma_d = gamma.to(device)
    dy_d = output_gradient.to(device)
    bf16_seed = torch.zeros((32, args.head_dim), dtype=torch.bfloat16).to(device)
    fp32_seed = torch.zeros((32, args.head_dim), dtype=torch.float32).to(device)

    safe_output = _safe(values_d, gamma_d, args.epsilon)
    safe_gradient = _safe_input_gradient(
        values_d, dy_d, gamma_d, args.epsilon
    )
    torch_xla.sync(wait=True)
    safe_output_cpu = safe_output.cpu().clone()
    safe_gradient_cpu = safe_gradient.cpu().clone()

    flat_values = values_d.reshape(-1, args.head_dim)
    flat_gamma = gamma_d.reshape(1, args.head_dim)
    safe_rstd = torch.rsqrt(
        flat_values.float().pow(2.0).sum(dim=-1, keepdim=True)
        * (1.0 / args.head_dim)
        + args.epsilon
    ).expand_as(flat_values)
    rstd_operation = build_tt_lang_rmsnorm_forward(
        sequence_length=flat_values.shape[0],
        hidden_size=args.head_dim,
        epsilon=args.epsilon,
        stage="backward_rstd_expanded_fp32",
    )
    candidate_rstd = rstd_operation(
        flat_values,
        flat_gamma,
        fp32_seed,
        fp32_seed,
        torch.zeros_like(flat_values, dtype=torch.float32),
    )
    torch_xla.sync(wait=True)
    safe_rstd_cpu = safe_rstd.cpu().clone()
    candidate_rstd_cpu = candidate_rstd.cpu().clone()
    fused_rstd_operation = build_tt_lang_rmsnorm_forward(
        sequence_length=flat_values.shape[0],
        hidden_size=args.head_dim,
        epsilon=args.epsilon,
        stage="rstd_expanded_fp32",
    )
    fused_rstd = fused_rstd_operation(
        flat_values,
        flat_gamma,
        fp32_seed,
        fp32_seed,
        torch.zeros_like(flat_values, dtype=torch.float32),
    )
    torch_xla.sync(wait=True)
    fused_rstd_cpu = fused_rstd.cpu().clone()
    scalar_rstd_operation = build_tt_lang_rmsnorm_forward(
        sequence_length=flat_values.shape[0],
        hidden_size=args.head_dim,
        epsilon=args.epsilon,
        stage="rstd_fp32",
    )
    scalar_seed = torch.zeros(
        (flat_values.shape[0], 32), dtype=torch.float32, device=device
    )
    scalar_rstd = scalar_rstd_operation(
        flat_values, flat_gamma, fp32_seed, fp32_seed, scalar_seed
    )
    torch_xla.sync(wait=True)
    scalar_rstd_cpu = scalar_rstd.cpu().clone()[:, :1]
    safe_square = flat_values.float().pow(2.0)
    safe_mean = safe_square.mean(dim=-1, keepdim=True)
    square_operation = build_tt_lang_rmsnorm_forward(
        sequence_length=flat_values.shape[0],
        hidden_size=args.head_dim,
        epsilon=args.epsilon,
        stage="square_fp32",
    )
    candidate_square = square_operation(
        flat_values,
        flat_gamma,
        fp32_seed,
        fp32_seed,
        torch.zeros_like(flat_values, dtype=torch.float32),
    )
    mean_operation = build_tt_lang_rmsnorm_forward(
        sequence_length=flat_values.shape[0],
        hidden_size=args.head_dim,
        epsilon=args.epsilon,
        stage="mean_fp32",
    )
    mean_seed = torch.zeros(
        (flat_values.shape[0], 32), dtype=torch.float32, device=device
    )
    candidate_mean = mean_operation(
        flat_values, flat_gamma, fp32_seed, fp32_seed, mean_seed
    )
    torch_xla.sync(wait=True)
    safe_square_cpu = safe_square.cpu().clone()
    candidate_square_cpu = candidate_square.cpu().clone()
    safe_mean_cpu = safe_mean.cpu().clone()
    candidate_mean_cpu = candidate_mean.cpu().clone()[:, :1]
    variance_epsilon_operation = build_tt_lang_rmsnorm_forward(
        sequence_length=flat_values.shape[0],
        hidden_size=args.head_dim,
        epsilon=args.epsilon,
        stage="variance_epsilon_fp32",
    )
    candidate_variance_epsilon = variance_epsilon_operation(
        flat_values, flat_gamma, fp32_seed, fp32_seed, mean_seed
    )
    torch_xla.sync(wait=True)
    safe_variance_epsilon_cpu = (safe_mean + args.epsilon).cpu().clone()
    candidate_variance_epsilon_cpu = (
        candidate_variance_epsilon.cpu().clone()[:, :1]
    )

    candidate_output = native_qk_rmsnorm(
        values_d,
        gamma_d,
        epsilon=args.epsilon,
        bf16_seed=bf16_seed,
        fp32_seed=fp32_seed,
    )
    # Materialize the forward authority before compiling the backward graph.
    # The native program's output arena is intentionally reusable by its
    # backward child, so observing both through one lazy XLA graph can make
    # the post-backward host read diagnose legal buffer reuse rather than the
    # forward arithmetic.
    torch_xla.sync(wait=True)
    candidate_output_cpu = candidate_output.cpu().clone()
    candidate_output = native_qk_rmsnorm(
        values_d,
        gamma_d,
        epsilon=args.epsilon,
        bf16_seed=bf16_seed,
        fp32_seed=fp32_seed,
    )
    candidate_gradient = torch.autograd.grad(
        candidate_output, values_d, dy_d, retain_graph=False
    )[0]
    torch_xla.sync(wait=True)
    candidate_gradient_cpu = candidate_gradient.cpu().clone()

    samples = []
    for _ in range(args.steps):
        started = time.perf_counter()
        output = native_qk_rmsnorm(
            values_d,
            gamma_d,
            epsilon=args.epsilon,
            bf16_seed=bf16_seed,
            fp32_seed=fp32_seed,
        )
        gradient = torch.autograd.grad(
            output, values_d, dy_d, retain_graph=False
        )[0]
        torch_xla.sync(wait=True)
        samples.append(time.perf_counter() - started)
        # Keep both output paths live at the synchronization boundary.
        _ = gradient

    forward_exact = torch.equal(safe_output_cpu, candidate_output_cpu)
    backward_exact = torch.equal(safe_gradient_cpu, candidate_gradient_cpu)
    forward_difference = candidate_output_cpu.float() - safe_output_cpu.float()
    backward_difference = candidate_gradient_cpu.float() - safe_gradient_cpu.float()

    def mismatch_summary(reference: torch.Tensor, candidate: torch.Tensor):
        mask = reference != candidate
        flat = mask.reshape(-1)
        if not bool(flat.any()):
            return {"count": 0}
        first = int(flat.nonzero()[0])
        return {
            "count": int(flat.sum()),
            "first_flat_index": first,
            "reference": float(reference.reshape(-1)[first]),
            "candidate": float(candidate.reshape(-1)[first]),
            "reference_min": float(reference.float().min()),
            "reference_max": float(reference.float().max()),
            "candidate_min": float(candidate.float().min()),
            "candidate_max": float(candidate.float().max()),
        }
    report = {
        "format": "tt-finetune-native-qk-rmsnorm-qualification-v1",
        "status": (
            "accepted_exact" if forward_exact and backward_exact
            else "rejected_nonexact"
        ),
        "geometry": {
            "sequence_length": args.sequence_length,
            "heads": args.heads,
            "head_dim": args.head_dim,
            "flattened_rows": args.sequence_length * args.heads,
            "epsilon": args.epsilon,
        },
        "diagnostic_first_values": {
            "input": float(values.reshape(-1)[0]),
            "gamma": float(gamma[0]),
            "output_gradient": float(output_gradient.reshape(-1)[0]),
            "safe_output": float(safe_output_cpu.reshape(-1)[0]),
            "candidate_output": float(candidate_output_cpu.reshape(-1)[0]),
            "safe_gradient": float(safe_gradient_cpu.reshape(-1)[0]),
            "candidate_gradient": float(candidate_gradient_cpu.reshape(-1)[0]),
        },
        "forward_bit_exact": forward_exact,
        "backward_bit_exact": backward_exact,
        "rstd_bit_exact": torch.equal(safe_rstd_cpu, candidate_rstd_cpu),
        "rstd_max_absolute_error": float(
            (safe_rstd_cpu - candidate_rstd_cpu).abs().max()
        ),
        "rstd_fused_vs_backward_schedule_exact": torch.equal(
            fused_rstd_cpu, candidate_rstd_cpu
        ),
        "rstd_scalar_stage_exact": torch.equal(
            safe_rstd_cpu[:, :1], scalar_rstd_cpu
        ),
        "rstd_scalar_stage_max_absolute_error": float(
            (safe_rstd_cpu[:, :1] - scalar_rstd_cpu).abs().max()
        ),
        "square_stage_exact": torch.equal(
            safe_square_cpu, candidate_square_cpu
        ),
        "square_stage_max_absolute_error": float(
            (safe_square_cpu - candidate_square_cpu).abs().max()
        ),
        "mean_stage_exact": torch.equal(safe_mean_cpu, candidate_mean_cpu),
        "mean_stage_max_absolute_error": float(
            (safe_mean_cpu - candidate_mean_cpu).abs().max()
        ),
        "variance_epsilon_stage_exact": torch.equal(
            safe_variance_epsilon_cpu,
            candidate_variance_epsilon_cpu,
        ),
        "variance_epsilon_stage_max_absolute_error": float(
            (
                safe_variance_epsilon_cpu
                - candidate_variance_epsilon_cpu
            ).abs().max()
        ),
        "rstd_first_values": {
            "safe": float(safe_rstd_cpu.reshape(-1)[0]),
            "backward_schedule": float(candidate_rstd_cpu.reshape(-1)[0]),
            "fused": float(fused_rstd_cpu.reshape(-1)[0]),
            "scalar": float(scalar_rstd_cpu.reshape(-1)[0]),
            "mean": float(safe_mean_cpu.reshape(-1)[0]),
            "safe_variance_epsilon": float(
                safe_variance_epsilon_cpu.reshape(-1)[0]
            ),
            "candidate_variance_epsilon": float(
                candidate_variance_epsilon_cpu.reshape(-1)[0]
            ),
        },
        "forward_mismatch": mismatch_summary(
            safe_output_cpu, candidate_output_cpu
        ),
        "backward_mismatch": mismatch_summary(
            safe_gradient_cpu, candidate_gradient_cpu
        ),
        "forward_max_absolute_error": float(
            forward_difference.abs().max()
        ),
        "backward_max_absolute_error": float(
            backward_difference.abs().max()
        ),
        "synchronized_forward_backward": _summary(samples, args.warmups),
        "warmups": args.warmups,
        "measured_steps": args.steps - args.warmups,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if forward_exact and backward_exact else 2


if __name__ == "__main__":
    raise SystemExit(main())

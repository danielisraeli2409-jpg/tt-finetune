#!/usr/bin/env python3
"""Isolate token-major Q/K RMSNorm backward against Qwen3 eager edges."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.core.xla_model as xm

from blackhole_training.qualify_native_qk_composed_attention_module import (
    _AttentionContainer,
    _attention,
    _comparison,
)
from tt_finetune.integration.resident_attention import _normalization_epsilon
from tt_finetune.kernels.native_qk_rmsnorm_autograd import native_qk_rmsnorm


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    container = _AttentionContainer(_attention()).to(torch.bfloat16)
    device = xm.xla_device()
    container = container.to(device)
    attention = container.attention
    generator = torch.Generator().manual_seed(90210)
    hidden = torch.randn(
        (1, 128, 2048), generator=generator, dtype=torch.bfloat16
    ).to(device).requires_grad_(True)
    output_gradient = torch.randn(
        (1, 128, 2048), generator=generator, dtype=torch.bfloat16
    ).to(device)
    positions = torch.arange(128, dtype=torch.float32)
    frequencies = torch.arange(64, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(-frequencies[None, :] / 64)
    cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(
        torch.bfloat16
    ).reshape(1, 128, 128).to(device)
    sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(
        torch.bfloat16
    ).reshape(1, 128, 128).to(device)
    mask = torch.triu(
        torch.full((1, 1, 128, 128), float("-inf"), dtype=torch.bfloat16),
        diagonal=1,
    ).to(device)

    captured: dict[str, torch.Tensor] = {}
    hooks = []
    for name in ("q", "k"):
        hooks.append(getattr(attention, f"{name}_proj").register_forward_hook(
            lambda _module, _inputs, output, projection=name:
            captured.__setitem__(projection, output)
        ))
        hooks.append(getattr(attention, f"{name}_norm").register_forward_hook(
            lambda _module, _inputs, output, projection=name:
            captured.__setitem__(f"{projection}_norm", output)
        ))
    output = attention(hidden, (cosine, sine), mask)[0]
    safe_projection_gradients = torch.autograd.grad(
        output,
        (captured["q"], captured["k"]),
        output_gradient,
        retain_graph=True,
    )
    safe_norm_gradients = torch.autograd.grad(
        output,
        (captured["q_norm"], captured["k_norm"]),
        output_gradient,
    )
    torch_xla.sync(wait=True)
    references = {
        name: {
            "projection": captured[name].cpu().clone(),
            "norm": captured[f"{name}_norm"].cpu().clone(),
            "projection_gradient": gradient.cpu().clone(),
            "norm_gradient": norm_gradient.cpu().clone(),
        }
        for name, gradient, norm_gradient in zip(
            ("q", "k"), safe_projection_gradients, safe_norm_gradients
        )
    }
    for hook in hooks:
        hook.remove()

    results = {}
    bf16_seed = torch.zeros((32, 128), dtype=torch.bfloat16, device=device)
    fp32_seed = torch.zeros((32, 128), dtype=torch.float32, device=device)
    for index, name in enumerate(("q", "k")):
        heads = 16 if name == "q" else 8
        raw = captured[name].detach().reshape(1, 128, heads, 128)
        raw.requires_grad_(True)
        backward_output = torch.full(
            (128, heads * 128),
            -(4096 + index) / 128.0,
            dtype=torch.bfloat16,
            device=device,
        )
        candidate = native_qk_rmsnorm(
            raw,
            getattr(attention, f"{name}_norm").weight,
            epsilon=_normalization_epsilon(getattr(attention, f"{name}_norm")),
            bf16_seed=bf16_seed,
            fp32_seed=fp32_seed,
            token_major_heads=True,
            arena_nonce_base=4096 + index * 128,
            backward_output=backward_output,
        )
        gradient = torch.autograd.grad(
            candidate,
            raw,
            safe_norm_gradients[index],
        )[0]
        torch_xla.sync(wait=True)
        results[name] = {
            "forward": _comparison(
                references[name]["norm"], candidate.cpu().clone()
            ),
            "backward": _comparison(
                references[name]["projection_gradient"],
                gradient.reshape_as(captured[name]).cpu().clone(),
            ),
        }

    report = {
        "schema": "tt-finetune-token-major-qk-rmsnorm-diagnostic-v1",
        "results": results,
        "status": "accepted" if all(
            stage["exact"]
            for result in results.values()
            for stage in result.values()
        ) else "mismatch",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())

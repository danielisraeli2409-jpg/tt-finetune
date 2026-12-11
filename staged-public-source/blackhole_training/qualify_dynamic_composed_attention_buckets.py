#!/usr/bin/env python3
"""Qualify one composed Qwen3 owner across changing physical buckets."""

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
from tt_finetune.integration import (
    install_native_composed_attention,
    install_scalable_native_projection_backward,
)


def _digest(value: torch.Tensor) -> str:
    cpu = value.detach().cpu().contiguous()
    return hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()


def _inputs(sequence: int, device):
    generator = torch.Generator().manual_seed(90210 + sequence)
    hidden = torch.randn(
        (1, sequence, 2048), generator=generator, dtype=torch.bfloat16
    )
    gradient = torch.randn(
        (1, sequence, 2048), generator=generator, dtype=torch.bfloat16
    ).to(device)
    positions = torch.arange(sequence, dtype=torch.float32)
    frequencies = torch.arange(64, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(-frequencies[None, :] / 64)
    cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(
        torch.bfloat16
    ).reshape(1, sequence, 128).to(device)
    sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(
        torch.bfloat16
    ).reshape(1, sequence, 128).to(device)
    mask = torch.triu(
        torch.full(
            (1, 1, sequence, sequence),
            float("-inf"),
            dtype=torch.bfloat16,
        ),
        diagonal=1,
    ).to(device)
    return hidden, gradient, cosine, sine, mask


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", default="256,288,320,512")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sequences = tuple(int(value) for value in args.sequences.split(","))
    if not sequences or any(value <= 128 or value % 32 for value in sequences):
        raise ValueError("dynamic buckets must be tiled and greater than 128")

    model = _AttentionContainer(_attention()).to(torch.bfloat16)
    projection_report = install_scalable_native_projection_backward(
        model, own_frozen_base=True, strict_native=True
    )
    attention_report = install_native_composed_attention(
        model,
        sequence_length=max(sequences),
        dynamic_sequence=True,
    )
    if attention_report.installed_paths != ("attention",):
        raise RuntimeError(attention_report)
    device = xm.xla_device()
    model = model.to(device)
    trainables = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(trainables, lr=1.0e-3, foreach=False)
    records = []
    all_exact = True
    all_finite = True
    for sequence in sequences:
        hidden_cpu, output_gradient, cosine, sine, mask = _inputs(
            sequence, device
        )
        repetitions = []
        last_gradients = None
        for _ in range(2):
            hidden = hidden_cpu.to(device).requires_grad_(True)
            output = model.attention(hidden, (cosine, sine), mask)[0]
            gradients = torch.autograd.grad(
                output, [hidden] + trainables, output_gradient
            )
            torch_xla.sync(wait=True)
            repetitions.append({
                "output": _digest(output),
                "gradients": [_digest(value) for value in gradients],
                "finite": bool(torch.isfinite(output.float()).all().item())
                and all(bool(torch.isfinite(value.float()).all().item())
                        for value in gradients),
            })
            last_gradients = gradients[1:]
        exact = repetitions[0] == repetitions[1]
        finite = all(item["finite"] for item in repetitions)
        all_exact &= exact
        all_finite &= finite
        assert last_gradients is not None
        for parameter, gradient in zip(trainables, last_gradients):
            parameter.grad = gradient
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch_xla.sync(wait=True)
        records.append({
            "sequence": sequence,
            "repeated_exact": exact,
            "finite": finite,
            "resource_buckets": sorted(
                model.attention._tt_composed_dynamic_resources
            ),
        })

    projection_paths = {
        path: module._tt_scalable_projection_last_execution
        for path, module in model.named_modules()
        if hasattr(module, "_tt_scalable_projection_last_execution")
    }
    native_projection_paths = all(
        value == "native_full_frozen_linear_lora"
        for value in projection_paths.values()
    )
    report = {
        "schema": "tt-finetune-dynamic-composed-attention-buckets-v1",
        "sequences": list(sequences),
        "projection_install_count": projection_report.installed_count,
        "attention_paths": list(attention_report.installed_paths),
        "projection_execution_paths": projection_paths,
        "records": records,
        "status": (
            "accepted" if all_exact and all_finite and native_projection_paths
            else "failed"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())

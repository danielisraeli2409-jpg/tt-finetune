#!/usr/bin/env python3
"""Fresh-process evolving authority for QK-normalized native attention."""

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


def _fingerprint(tensor: torch.Tensor) -> dict:
    value = tensor.detach().cpu().contiguous()
    raw = value.view(torch.uint8).numpy().tobytes()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "finite": bool(torch.isfinite(value.float()).all().item()),
    }


def _flatten_hashes(value, prefix="") -> dict[str, str]:
    if isinstance(value, dict) and "sha256" in value:
        return {prefix: value["sha256"]}
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten_hashes(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            child = f"{prefix}[{index}]"
            result.update(_flatten_hashes(item, child))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("reference", "candidate"), required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--materialize-forward-before-backward", action="store_true")
    parser.add_argument("--capture-native-forward-boundaries", action="store_true")
    parser.add_argument(
        "--native-root-set",
        help="diagnostic comma-separated subset of composed forward tensors",
    )
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 2:
        raise ValueError("evolving qualification requires at least two steps")
    if args.backend == "candidate" and args.reference is None:
        raise ValueError("candidate qualification requires --reference")
    torch.manual_seed(args.model_seed)
    model = _AttentionContainer(_attention()).to(torch.bfloat16)
    installed = []
    if args.backend == "candidate":
        report = install_native_composed_attention(
            model, sequence_length=args.sequence_length
        )
        if report.installed_paths != ("attention",):
            raise RuntimeError(report)
        installed = list(report.installed_paths)
    device = xm.xla_device()
    model = model.to(device)
    if args.backend == "candidate" and (
        args.capture_native_forward_boundaries or args.native_root_set
    ):
        model.attention._tt_composed_debug_capture = True
    generator = torch.Generator().manual_seed(90210)
    hidden_cpu = torch.randn(
        (1, args.sequence_length, 2048),
        generator=generator, dtype=torch.bfloat16
    )
    output_gradient = torch.randn(
        (1, args.sequence_length, 2048),
        generator=generator, dtype=torch.bfloat16
    ).to(device)
    positions = torch.arange(args.sequence_length, dtype=torch.float32)
    frequencies = torch.arange(64, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(-frequencies[None, :] / 64)
    cosine = torch.cat((angles.cos(), angles.cos()), dim=-1).to(
        torch.bfloat16
    ).reshape(1, args.sequence_length, 128).to(device)
    sine = torch.cat((angles.sin(), angles.sin()), dim=-1).to(
        torch.bfloat16
    ).reshape(1, args.sequence_length, 128).to(device)
    mask = torch.triu(
        torch.full(
            (1, 1, args.sequence_length, args.sequence_length),
            float("-inf"), dtype=torch.bfloat16,
        ),
        diagonal=1,
    ).to(device)
    trainables = [
        (name, value) for name, value in model.named_parameters()
        if value.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [value for _, value in trainables], lr=1e-3,
        betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False,
    )
    records = []
    for step in range(args.steps):
        projection_gradients = {}
        hooks = []
        if args.backend == "reference":
            def capture_projection(role):
                def forward_hook(_module, _inputs, value):
                    value.register_hook(
                        lambda gradient: projection_gradients.__setitem__(
                            role, gradient
                        )
                    )
                return forward_hook

            for role in ("q", "k"):
                projection = getattr(model.attention, f"{role}_proj")
                hooks.append(projection.register_forward_hook(
                    capture_projection(role)
                ))
        hidden = hidden_cpu.to(device).requires_grad_(True)
        output = model.attention(hidden, (cosine, sine), mask)[0]
        if args.backend == "candidate" and args.native_root_set:
            keep = frozenset(filter(None, args.native_root_set.split(",")))
            captured = model.attention._tt_composed_debug_tensors
            unknown = keep - set(captured)
            if unknown:
                raise ValueError(f"unknown native roots: {sorted(unknown)}")
            model.attention._tt_composed_debug_tensors = {
                name: value for name, value in captured.items()
                if name in keep
            }
            del captured
        forward_only = None
        if args.materialize_forward_before_backward:
            torch_xla.sync(wait=True)
            forward_only = _fingerprint(output)
            # Compile backward from a fresh forward invocation.  Native DPS
            # output arenas are reusable after the first synchronized graph;
            # retaining the old tensor as an autograd root would test arena
            # lifetime rather than the arithmetic contract.
            hidden = hidden_cpu.to(device).requires_grad_(True)
            output = model.attention(hidden, (cosine, sine), mask)[0]
        gradients = torch.autograd.grad(
            output, [hidden] + [value for _, value in trainables],
            output_gradient,
        )
        torch_xla.sync(wait=True)
        for hook in hooks:
            hook.remove()
        record = {
            "step": step,
            "output": _fingerprint(output),
            "gradients": {
                name: _fingerprint(gradient)
                for name, gradient in zip(
                    ["input"] + [name for name, _ in trainables], gradients
                )
            },
        }
        if forward_only is not None:
            record["forward_only_output"] = forward_only
        if args.backend == "reference":
            record["projection_gradients"] = {
                "q": _fingerprint(projection_gradients["q"].reshape(
                    args.sequence_length, 2048
                )),
                "k": _fingerprint(projection_gradients["k"].reshape(
                    args.sequence_length, 1024
                )),
            }
        else:
            record["projection_gradients"] = {
                "q": _fingerprint(
                    model.attention._tt_composed_q_gradient_boundary
                ),
                "k": _fingerprint(
                    model.attention._tt_composed_k_gradient_boundary
                ),
            }
        for (_name, parameter), gradient in zip(trainables, gradients[1:]):
            parameter.grad = gradient
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch_xla.sync(wait=True)
        record["parameters"] = {
            name: _fingerprint(parameter) for name, parameter in trainables
        }
        record["optimizer"] = {
            name: {
                state_name: _fingerprint(optimizer.state[parameter][state_name])
                for state_name in ("exp_avg", "exp_avg_sq")
            }
            for name, parameter in trainables
        }
        records.append(record)
    result = {
        "schema": "tt-finetune-qk-composed-attention-separate-v1",
        "backend": args.backend,
        "model_seed": args.model_seed,
        "steps": records,
        "installed_paths": installed,
        "status": "reference_recorded",
    }
    exit_code = 0
    if args.reference is not None:
        reference = json.loads(args.reference.read_text())
        expected = _flatten_hashes(reference["steps"])
        actual = _flatten_hashes(records)
        differences = [
            key for key in sorted(set(expected) | set(actual))
            if expected.get(key) != actual.get(key)
        ]
        result["reference"] = str(args.reference)
        result["exact_hashes"] = len(expected) - len(differences)
        result["total_hashes"] = len(expected)
        result["differences"] = differences
        result["status"] = "accepted" if not differences else "mismatch"
        exit_code = 0 if not differences else 1
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

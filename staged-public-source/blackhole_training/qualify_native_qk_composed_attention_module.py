#!/usr/bin/env python3
"""Qualify the structural QK-normalized attention integration on silicon."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import tt_finetune  # noqa: F401 - activates bundled runtime
import torch
import torch_xla
import torch_xla.core.xla_model as xm
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from tt_finetune.integration import (
    install_native_composed_attention,
    install_scalable_native_projection_backward,
)
from tt_finetune.kernels.native_qk_rmsnorm_autograd import native_qk_rmsnorm


class _AttentionContainer(nn.Module):
    def __init__(self, attention: nn.Module):
        super().__init__()
        self.attention = attention


def _comparison(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    equal = reference == candidate
    difference = (reference.float() - candidate.float()).abs()
    return {
        "exact": bool(torch.equal(reference, candidate)),
        "mismatches": int((~equal).sum().item()),
        "elements": int(reference.numel()),
        "max_abs": float(difference.max().item()),
    }


def _attention() -> nn.Module:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
    )
    model = Qwen3ForCausalLM(config)
    # The native owner reproduces the accepted explicit BF16/FP32 eager
    # schedule.  SDPA is a different numerical contract and is not a valid
    # exactness authority for this qualification.
    model.config._attn_implementation = "eager"
    model = get_peft_model(
        model,
        LoraConfig(
            r=32,
            lora_alpha=32,
            use_rslora=True,
            lora_dropout=0.0,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        ),
    )
    attention = model.base_model.model.model.layers[0].self_attn
    generator = torch.Generator().manual_seed(7319)
    with torch.no_grad():
        for name, parameter in attention.named_parameters():
            if ".lora_" in name:
                parameter.copy_(
                    torch.randn(
                        parameter.shape,
                        generator=generator,
                        dtype=parameter.dtype,
                    ) * 0.01
                )
    return attention


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--ordinary-lora", action="store_true")
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--scalable-projections", action="store_true")
    parser.add_argument("--dynamic-sequence", action="store_true")
    parser.add_argument("--skip-stage", action="store_true")
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.model_seed)
    if args.steps < 2:
        raise ValueError("qualification requires repeated invocations")
    if args.sequence_length <= 0 or args.sequence_length % 32:
        raise ValueError("sequence length must be a positive tile multiple")
    sequence = args.sequence_length

    safe_attention = _attention()
    if args.ordinary_lora:
        for module in safe_attention.modules():
            if hasattr(module, "use_rslora") and "default" in module.use_rslora:
                module.use_rslora["default"] = False
                module.scaling["default"] = (
                    float(module.lora_alpha["default"])
                    / int(module.r["default"])
                )
    safe = _AttentionContainer(safe_attention).to(torch.bfloat16)
    candidate = copy.deepcopy(safe)
    scalable_report = None
    if args.scalable_projections:
        scalable_report = install_scalable_native_projection_backward(
            candidate, own_frozen_base=True, strict_native=True
        )
    report = install_native_composed_attention(
        candidate,
        sequence_length=sequence,
        dynamic_sequence=args.dynamic_sequence,
    )
    if report.installed_paths != ("attention",):
        raise RuntimeError(f"composed owner did not install: {report}")

    device = xm.xla_device()
    safe = safe.to(device)
    candidate = candidate.to(device)
    generator = torch.Generator().manual_seed(90210)
    hidden_cpu = torch.randn(
        (1, sequence, 2048), generator=generator, dtype=torch.bfloat16
    )
    output_gradient = torch.randn(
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
            float("-inf"), dtype=torch.bfloat16,
        ),
        diagonal=1,
    ).to(device)
    safe_trainables = [
        (name, value) for name, value in safe.named_parameters()
        if value.requires_grad
    ]
    candidate_trainables = dict(
        (name, value) for name, value in candidate.named_parameters()
        if value.requires_grad
    )
    safe_optimizer = torch.optim.AdamW(
        [value for _name, value in safe_trainables],
        lr=1.0e-3,
        betas=(0.9, 0.999),
        eps=1.0e-8,
        weight_decay=0.01,
        foreach=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        [candidate_trainables[name] for name, _value in safe_trainables],
        lr=1.0e-3,
        betas=(0.9, 0.999),
        eps=1.0e-8,
        weight_decay=0.01,
        foreach=False,
    )
    stage_results = {}
    if not args.skip_stage:
        stage_hidden = hidden_cpu.to(device)
        safe_query_projection = safe.attention.q_proj(stage_hidden).reshape(
            1, sequence, 16, 128
        )
        candidate_query_projection = candidate.attention.q_proj(stage_hidden).reshape(
            1, sequence, 16, 128
        )
        safe_query_norm = safe.attention.q_norm(safe_query_projection)
        candidate_query_norm = native_qk_rmsnorm(
            candidate_query_projection,
            candidate.attention.q_norm.weight,
            epsilon=candidate.attention._tt_composed_q_epsilon,
            bf16_seed=candidate.attention._tt_composed_bf16_seed,
            fp32_seed=candidate.attention._tt_composed_fp32_seed,
        )
        torch_xla.sync(wait=True)
        stage_results = {
            "query_projection": _comparison(
                safe_query_projection.cpu().clone(),
                candidate_query_projection.cpu().clone(),
            ),
            "query_norm": _comparison(
                safe_query_norm.cpu().clone(), candidate_query_norm.cpu().clone()
            ),
        }
    records = []
    for step in range(args.steps):
        hidden_safe = hidden_cpu.to(device).requires_grad_(True)
        safe_output = safe.attention(
            hidden_safe, (cosine, sine), mask
        )[0]
        safe_gradients = torch.autograd.grad(
            safe_output,
            [hidden_safe] + [value for _name, value in safe_trainables],
            output_gradient,
        )
        torch_xla.sync(wait=True)
        safe_output_cpu = safe_output.cpu().clone()
        safe_gradient_cpu = tuple(
            gradient.cpu().clone() for gradient in safe_gradients
        )

        # Candidate qualification is a separate execution authority.  Do not
        # combine the framework reference and TT-Lang DPS graph into one lazy
        # PJRT submission: same-shaped reference temporaries can otherwise be
        # coalesced with persistent native output arenas and create a false
        # K-gradient mismatch.
        hidden_candidate = hidden_cpu.to(device).requires_grad_(True)
        candidate_output = candidate.attention(
            hidden_candidate, (cosine, sine), mask
        )[0]
        candidate_gradients = torch.autograd.grad(
            candidate_output,
            [hidden_candidate] + [
                candidate_trainables[name] for name, _value in safe_trainables
            ],
            output_gradient,
        )
        torch_xla.sync(wait=True)
        output_result = _comparison(
            safe_output_cpu, candidate_output.cpu().clone()
        )
        gradient_results = {
            name: _comparison(
                reference, candidate_value.cpu().clone()
            )
            for name, reference, candidate_value in zip(
                ["input"] + [name for name, _value in safe_trainables],
                safe_gradient_cpu,
                candidate_gradients,
            )
        }
        for (_name, parameter), gradient in zip(
            safe_trainables, safe_gradients[1:]
        ):
            parameter.grad = gradient
        for (name, _parameter), gradient in zip(
            safe_trainables, candidate_gradients[1:]
        ):
            candidate_trainables[name].grad = gradient
        safe_optimizer.step()
        safe_optimizer.zero_grad(set_to_none=True)
        torch_xla.sync(wait=True)
        safe_parameter_cpu = {
            name: parameter.cpu().clone()
            for name, parameter in safe_trainables
        }
        safe_optimizer_cpu = {
            name: {
                state_name: safe_optimizer.state[parameter][state_name]
                .cpu().clone()
                for state_name in ("exp_avg", "exp_avg_sq")
            }
            for name, parameter in safe_trainables
        }

        candidate_optimizer.step()
        candidate_optimizer.zero_grad(set_to_none=True)
        torch_xla.sync(wait=True)
        parameter_results = {
            name: _comparison(
                safe_parameter_cpu[name],
                candidate_trainables[name].cpu().clone(),
            )
            for name, _parameter in safe_trainables
        }
        optimizer_results = {}
        for name, safe_parameter in safe_trainables:
            candidate_parameter = candidate_trainables[name]
            optimizer_results[name] = {
                state_name: _comparison(
                    safe_optimizer_cpu[name][state_name],
                    candidate_optimizer.state[candidate_parameter][state_name]
                    .cpu().clone(),
                )
                for state_name in ("exp_avg", "exp_avg_sq")
            }
        records.append({
            "step": step,
            "output": output_result,
            "gradients": gradient_results,
            "parameters": parameter_results,
            "optimizer": optimizer_results,
        })

    accepted = all(
        row["output"]["exact"]
        and all(value["exact"] for value in row["gradients"].values())
        and all(value["exact"] for value in row["parameters"].values())
        and all(
            state["exact"]
            for parameter_state in row["optimizer"].values()
            for state in parameter_state.values()
        )
        for row in records
    )
    result = {
        "schema": "tt-finetune-native-qk-composed-attention-module-v1",
        "geometry": {
            "hidden_size": 2048,
            "query_heads": 16,
            "kv_heads": 8,
            "head_dim": 128,
            "sequence_length": sequence,
            "rank": 32,
            "alpha": 32,
            "use_rslora": not args.ordinary_lora,
            "scalable_projections": bool(args.scalable_projections),
            "dynamic_sequence": bool(args.dynamic_sequence),
        },
        "installed_paths": list(report.installed_paths),
        "scalable_projection_paths": (
            list(scalable_report.installed_paths)
            if scalable_report is not None else []
        ),
        "skipped": report.skipped,
        "stages": stage_results,
        "steps": records,
        "status": "accepted" if accepted else "mismatch",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())

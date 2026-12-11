#!/usr/bin/env python3
"""Compare the native Q/K/V owner with real attention projection gradients."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm

from blackhole_training.qualify_native_qk_composed_attention_module import (
    _AttentionContainer,
    _attention,
    _comparison,
)
from tt_finetune.integration.resident_attention import (
    _attention_adapter_parts,
    _normalization_epsilon,
)
from tt_finetune.kernels.full_attention_exact_math import (
    accumulate_qkv_input_gradients_exact,
    frozen_lora_backward_exact,
)
from tt_finetune.kernels.native_composed_attention_autograd import (
    make_native_composed_attention_arena,
    native_composed_attention,
)
from tt_finetune.kernels.native_qk_rmsnorm_autograd import native_qk_rmsnorm
from tt_finetune.kernels.tt_lang_qkv_resident_backward import (
    build_tt_lang_qkv_resident_backward,
    qkv_resident_backward_arena_shape,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--owner-gradients", choices=("safe", "native"), default="safe"
    )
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
    for name in ("q", "k", "v"):
        module = getattr(attention, f"{name}_proj")
        hooks.append(module.register_forward_hook(
            lambda _module, _inputs, output, projection=name:
            captured.__setitem__(projection, output)
        ))
    for name in ("q", "k"):
        module = getattr(attention, f"{name}_norm")
        hooks.append(module.register_forward_hook(
            lambda _module, _inputs, output, projection=name:
            captured.__setitem__(f"{projection}_norm", output)
        ))
    output = attention(hidden, (cosine, sine), mask)[0]
    projection_gradients = torch.autograd.grad(
        output,
        tuple(captured[name] for name in ("q", "k", "v")),
        output_gradient,
        retain_graph=True,
    )
    safe_projection_input_gradient = torch.autograd.grad(
        tuple(captured[name] for name in ("q", "k", "v")),
        hidden,
        projection_gradients,
        retain_graph=True,
    )[0].reshape(128, 2048)
    safe_norm_gradients = torch.autograd.grad(
        output,
        (captured["q_norm"], captured["k_norm"]),
        output_gradient,
        retain_graph=True,
    )
    for hook in hooks:
        hook.remove()

    q_raw = captured["q"].detach().requires_grad_(True)
    k_raw = captured["k"].detach().requires_grad_(True)
    v_raw = captured["v"].detach().requires_grad_(True)
    q_seed = torch.zeros((32, 128), dtype=torch.bfloat16, device=device)
    q_fp32_seed = torch.zeros((32, 128), dtype=torch.float32, device=device)
    native_query = native_qk_rmsnorm(
        q_raw.reshape(1, 128, 16, 128),
        attention.q_norm.weight,
        epsilon=_normalization_epsilon(attention.q_norm),
        bf16_seed=q_seed,
        fp32_seed=q_fp32_seed,
    )
    native_key = native_qk_rmsnorm(
        k_raw.reshape(1, 128, 8, 128),
        attention.k_norm.weight,
        epsilon=_normalization_epsilon(attention.k_norm),
        bf16_seed=q_seed,
        fp32_seed=q_fp32_seed,
    )
    native_value = v_raw.reshape(1, 128, 8, 128).transpose(1, 2).contiguous()
    native_arena = make_native_composed_attention_arena(
        native_query, native_key, native_value
    )
    native_head = native_composed_attention(
        native_query,
        native_key,
        native_value,
        cosine,
        sine,
        mask,
        scale=float(attention.scaling),
        arena=native_arena,
    )
    native_output = attention.o_proj(
        native_head.transpose(1, 2).contiguous().reshape(1, 128, 2048)
    )
    native_all_gradients = torch.autograd.grad(
        native_output,
        (q_raw, k_raw, v_raw, native_query, native_key),
        output_gradient,
        retain_graph=True,
    )
    native_projection_gradients = native_all_gradients[:3]
    native_norm_gradients = native_all_gradients[3:]
    isolated_q_raw = captured["q"].detach().requires_grad_(True)
    isolated_q_norm = native_qk_rmsnorm(
        isolated_q_raw.reshape(1, 128, 16, 128),
        attention.q_norm.weight,
        epsilon=_normalization_epsilon(attention.q_norm),
        bf16_seed=q_seed,
        fp32_seed=q_fp32_seed,
    )
    isolated_q_gradient = torch.autograd.grad(
        isolated_q_norm,
        isolated_q_raw,
        safe_norm_gradients[0],
    )[0]

    flat = hidden.reshape(128, 2048)
    operands = [flat]
    references = {}
    parts_by_name = {}
    owner_gradients = (
        projection_gradients
        if args.owner_gradients == "safe"
        else native_projection_gradients
    )
    for name, dy in zip(("q", "k", "v"), owner_gradients):
        weight, a, b, scale = _attention_adapter_parts(
            getattr(attention, f"{name}_proj")
        )
        a32 = F.pad(a, (0, 0, 0, 32 - int(a.shape[0])))
        b32 = F.pad(b, (0, 32 - int(b.shape[1])))
        dy2 = dy.reshape(128, -1)
        h32 = flat @ a32.transpose(0, 1)
        operands.extend((dy2, weight, b32, h32, a32))
        references[name] = frozen_lora_backward_exact(
            flat, dy2, weight, a, b, scale
        )
        parts_by_name[name] = (a, b)

    arena = torch.zeros(
        qkv_resident_backward_arena_shape(
            tokens=128, hidden_features=2048, kv_features=1024
        ),
        dtype=torch.bfloat16,
        device=device,
    )
    operation = build_tt_lang_qkv_resident_backward(
        tokens=128,
        hidden_features=2048,
        kv_features=1024,
        physical_rank=32,
        scale=float(_attention_adapter_parts(attention.q_proj)[3]),
        schedule="serial_diagnostic",
    )
    actual = operation(*operands, arena)
    torch_xla.sync(wait=True)
    actual = actual.cpu()
    expected_dx = accumulate_qkv_input_gradients_exact(
        references["q"], references["k"], references["v"]
    ).cpu()
    rows = {
        "q": (128, 128 + 32, 128 + 96, 128 + 96 + 2048),
        "k": (
            128 + 32,
            128 + 64,
            128 + 96 + 2048,
            128 + 96 + 2048 + 1024,
        ),
        "v": (
            128 + 64,
            128 + 96,
            128 + 96 + 2048 + 1024,
            128 + 96 + 2048 + 2048,
        ),
    }
    comparisons = {"dHidden": _comparison(expected_dx, actual[:128, :2048])}
    comparisons["dHidden_safe_autograd"] = _comparison(
        safe_projection_input_gradient.cpu(), actual[:128, :2048]
    )
    for name in ("q", "k", "v"):
        da0, da1, db0, db1 = rows[name]
        rank = int(parts_by_name[name][0].shape[0])
        comparisons[f"{name}_dA"] = _comparison(
            references[name].a_gradient.cpu(),
            actual[da0:da1, :2048][:rank],
        )
        expected_db = (
            operands[("q", "k", "v").index(name) * 5 + 4][:, :rank]
            .transpose(0, 1)
            @ (owner_gradients[("q", "k", "v").index(name)].reshape(128, -1) * float(_attention_adapter_parts(getattr(attention, f"{name}_proj"))[3]))
        ).transpose(0, 1).cpu()
        comparisons[f"{name}_dB"] = _comparison(
            expected_db,
            actual[db0:db1, :32][:, :rank],
        )
    incoming = {
        name: _comparison(reference.cpu(), candidate.cpu())
        for name, reference, candidate in zip(
            ("q", "k", "v"),
            projection_gradients,
            native_projection_gradients,
        )
    }
    norm_incoming = {
        name: _comparison(reference.cpu(), candidate.cpu())
        for name, reference, candidate in zip(
            ("q", "k"), safe_norm_gradients, native_norm_gradients
        )
    }
    isolated_q = _comparison(
        projection_gradients[0].cpu(), isolated_q_gradient.cpu()
    )
    result = {
        "schema": "tt-finetune-qkv-real-attention-gradient-diagnostic-v1",
        "comparisons": comparisons,
        "incoming_projection_gradients": incoming,
        "incoming_normalized_gradients": norm_incoming,
        "isolated_q_rmsnorm_backward": isolated_q,
        "status": "accepted" if all(
            item["exact"] for item in comparisons.values()
        ) and all(item["exact"] for item in incoming.values()) and all(
            item["exact"] for item in norm_incoming.values()
        ) and isolated_q["exact"] else "mismatch",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())

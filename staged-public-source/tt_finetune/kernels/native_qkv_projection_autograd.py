"""Exact native backward owner for three separate PEFT Q/K/V projections."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .native_full_attention_autograd import (
    SPLIT_QKV_BUFFER_COUNT,
    _split_native_projection_backward,
    full_attention_qkv_projection_support_error,
    split_qkv_projection_support_error,
)
from .tt_lang_qkv_resident_backward import (
    build_tt_lang_qkv_resident_backward,
    qkv_resident_backward_arena_shape,
    select_qkv_resident_backward_schedule,
)
from .tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
from .tt_lang_arena_page_copy import build_tt_lang_arena_page_copy


def _pad_rank32(
    a: torch.Tensor, b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rank = int(a.shape[0])
    if not 0 < rank <= 32 or int(b.shape[1]) != rank:
        raise ValueError("native Q/K/V projection requires logical rank <= 32")
    return F.pad(a, (0, 0, 0, 32 - rank)), F.pad(b, (0, 32 - rank))


class _NativeQKVProjectionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, query, key, value, hidden_states,
        q_weight, q_a, q_b, k_weight, k_a, k_b,
        v_weight, v_a, v_b, scale, arena,
    ):
        ctx.hidden_shape = tuple(hidden_states.shape)
        ctx.scale = float(scale)
        ctx.save_for_backward(
            hidden_states.reshape(-1, hidden_states.shape[-1]),
            q_weight, q_a, q_b, k_weight, k_a, k_b,
            v_weight, v_a, v_b, arena,
        )
        return query, key, value

    @staticmethod
    def backward(ctx, dq, dk, dv):
        (
            hidden_states, q_weight, q_a, q_b, k_weight, k_a, k_b,
            v_weight, v_a, v_b, arena,
        ) = ctx.saved_tensors
        q_a32, q_b32 = _pad_rank32(q_a, q_b)
        k_a32, k_b32 = _pad_rank32(k_a, k_b)
        v_a32, v_b32 = _pad_rank32(v_a, v_b)
        tokens, hidden_features = hidden_states.shape
        kv_features = int(k_weight.shape[0])
        operation = build_tt_lang_qkv_resident_backward(
            tokens=tokens,
            hidden_features=hidden_features,
            kv_features=kv_features,
            physical_rank=32,
            scale=ctx.scale,
            schedule=select_qkv_resident_backward_schedule(
                tokens=tokens,
                hidden_features=hidden_features,
                kv_features=kv_features,
            ),
        )
        packed = operation(
            hidden_states,
            dq.reshape(tokens, -1).clone(), q_weight, q_b32,
            hidden_states @ q_a32.transpose(0, 1), q_a32,
            dk.reshape(tokens, -1).clone(), k_weight, k_b32,
            hidden_states @ k_a32.transpose(0, 1), k_a32,
            dv.reshape(tokens, -1).clone(), v_weight, v_b32,
            hidden_states @ v_a32.transpose(0, 1), v_a32,
            arena,
        )
        rank = int(q_a.shape[0])
        q_b_start = tokens + 96
        k_b_start = q_b_start + hidden_features
        return (
            None, None, None,
            packed[:tokens, :hidden_features].reshape(ctx.hidden_shape),
            None, packed[tokens:tokens + 32, :hidden_features][:rank],
            packed[q_b_start:k_b_start, :32][:, :rank],
            None, packed[tokens + 32:tokens + 64, :hidden_features][:rank],
            packed[k_b_start:k_b_start + kv_features, :32][:, :rank],
            None, packed[tokens + 64:tokens + 96, :hidden_features][:rank],
            packed[k_b_start + kv_features:k_b_start + 2 * kv_features, :32][
                :, :rank
            ],
            None, None,
        )


class _NativeSplitQKVProjectionFunction(torch.autograd.Function):
    """Exact wide-geometry Q/K/V owner using qualified native phases."""

    @staticmethod
    def forward(
        ctx, query, key, value, hidden_states,
        q_weight, q_a, q_b, k_weight, k_a, k_b,
        v_weight, v_a, v_b, scale, *buffers,
    ):
        if len(buffers) != SPLIT_QKV_BUFFER_COUNT:
            raise ValueError(
                f"split Q/K/V owner requires {SPLIT_QKV_BUFFER_COUNT} buffers"
            )
        ctx.hidden_shape = tuple(hidden_states.shape)
        ctx.scale = float(scale)
        ctx.save_for_backward(
            hidden_states.reshape(-1, hidden_states.shape[-1]),
            q_weight, q_a, q_b, k_weight, k_a, k_b,
            v_weight, v_a, v_b, *buffers,
        )
        ctx.output_widths = (
            int(query.shape[-1]), int(key.shape[-1]), int(value.shape[-1])
        )
        # A single packed autograd output gives AOTAutograd one unambiguous
        # gradient ABI.  Returning three input aliases lets the lazy backend
        # coalesce Q/K output-gradient views and, without Python tensor hooks,
        # occasionally feeds K's backward owner a non-canonical view.
        return torch.cat((query, key, value), dim=-1)

    @staticmethod
    def backward(ctx, packed_gradient):
        saved = ctx.saved_tensors
        (
            hidden_states, q_weight, q_a, q_b, k_weight, k_a, k_b,
            v_weight, v_a, v_b,
        ) = saved[:10]
        buffers = saved[10:]
        (
            q_arena, k_arena, v_arena,
            q_base_out, q_lora_out, k_base_out, k_lora_out,
            v_base_out, v_lora_out, add0, add1, add2, add3, add4,
        ) = buffers
        tokens = int(hidden_states.shape[0])
        dq, dk, dv = torch.split(
            packed_gradient, ctx.output_widths, dim=-1
        )
        gradients = (
            dq.reshape(tokens, -1).clone(),
            dk.reshape(tokens, -1).clone(),
            dv.reshape(tokens, -1).clone(),
        )
        projection_specs = (
            (gradients[0], q_weight, q_a, q_b, q_arena, q_base_out, q_lora_out),
            (gradients[1], k_weight, k_a, k_b, k_arena, k_base_out, k_lora_out),
            (gradients[2], v_weight, v_a, v_b, v_arena, v_base_out, v_lora_out),
        )
        owned = []
        for dy, weight, a, b, arena, base_out, lora_out in projection_specs:
            owned.append(_split_native_projection_backward(
                inputs=hidden_states,
                output_gradient=dy,
                weight=weight,
                lora_a=a,
                lora_b=b,
                rank_hidden=hidden_states @ a.transpose(0, 1),
                scale=ctx.scale,
                arena=arena,
                base_output=base_out,
                lora_output=lora_out,
            ))
        (q_base, q_lora, q_da, q_db), (
            k_base, k_lora, k_da, k_db
        ), (v_base, v_lora, v_da, v_db) = owned
        add = build_tt_lang_exact_residual_add(
            rows=tokens, columns=int(hidden_states.shape[1])
        )
        # Preserve the exact AOTAutograd five-edge tree.  Every DPS output has
        # a distinct persistent graph identity, so XLA cannot CSE same-shaped
        # buffers into one alias across evolving invocations.
        accumulated = add(v_lora, v_base, add0)
        accumulated = add(accumulated, k_lora, add1)
        accumulated = add(accumulated, k_base, add2)
        accumulated = add(accumulated, q_lora, add3)
        input_gradient = add(accumulated, q_base, add4).reshape(ctx.hidden_shape)
        return (
            None, None, None, input_gradient,
            None, q_da, q_db, None, k_da, k_db,
            None, v_da, v_db, None,
            *(None for _ in buffers),
        )


class _NativeQKGradientBoundaryFunction(torch.autograd.Function):
    """Materialize Q/K dY in canonical token-major page order."""

    @staticmethod
    def forward(ctx, query, key, value, query_output, key_output):
        ctx.query_shape = tuple(query.shape)
        ctx.key_shape = tuple(key.shape)
        ctx.save_for_backward(query_output, key_output)
        return query, key, value

    @staticmethod
    def backward(ctx, dq, dk, dv):
        query_output, key_output = ctx.saved_tensors
        query = dq.reshape(-1, dq.shape[-1])
        key = dk.reshape(-1, dk.shape[-1])
        query_copy = build_tt_lang_arena_page_copy(
            rows=int(query.shape[0]),
            columns=int(query.shape[1]),
            source_page_offset=0,
        )(query, query_output)
        key_copy = build_tt_lang_arena_page_copy(
            rows=int(key.shape[0]),
            columns=int(key.shape[1]),
            source_page_offset=0,
        )(key, key_output)
        return (
            query_copy.reshape(ctx.query_shape),
            key_copy.reshape(ctx.key_shape),
            dv,
            None,
            None,
        )


def attach_native_qkv_projection_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    hidden_states: torch.Tensor,
    *,
    q_parts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float],
    k_parts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float],
    v_parts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float],
    arena: torch.Tensor | None = None,
    split_buffers: tuple[torch.Tensor, ...] | None = None,
    qk_gradient_buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replace generic separate-QKV backward with one native exact owner."""

    scales = {float(parts[3]) for parts in (q_parts, k_parts, v_parts)}
    ranks = {int(parts[1].shape[0]) for parts in (q_parts, k_parts, v_parts)}
    if len(scales) != 1 or len(ranks) != 1:
        raise ValueError("native Q/K/V owner requires one scale and rank")
    tokens = hidden_states.numel() // hidden_states.shape[-1]
    hidden_features = int(hidden_states.shape[-1])
    kv_features = int(k_parts[0].shape[0])
    fused_error = full_attention_qkv_projection_support_error(
        tokens=tokens,
        hidden_features=hidden_features,
        kv_features=kv_features,
    )
    split_error = split_qkv_projection_support_error(
        tokens=tokens,
        hidden_features=hidden_features,
        kv_features=kv_features,
    )
    if fused_error is None:
        schedule = select_qkv_resident_backward_schedule(
            tokens=tokens,
            hidden_features=hidden_features,
            kv_features=kv_features,
        )
    elif split_error is None:
        schedule = "serial_diagnostic"
    else:
        raise ValueError(
            f"no native Q/K/V projection owner: fused={fused_error}; "
            f"split={split_error}"
        )
    if schedule == "serial_diagnostic":
        if split_buffers is None or len(split_buffers) != SPLIT_QKV_BUFFER_COUNT:
            raise ValueError(
                "wide native Q/K/V requires the qualified split buffer set"
            )
        packed = _NativeSplitQKVProjectionFunction.apply(
            query.detach(), key.detach(), value.detach(), hidden_states,
            q_parts[0], q_parts[1], q_parts[2],
            k_parts[0], k_parts[1], k_parts[2],
            v_parts[0], v_parts[1], v_parts[2],
            next(iter(scales)), *split_buffers,
        )
        return torch.split(
            packed,
            (int(query.shape[-1]), int(key.shape[-1]), int(value.shape[-1])),
            dim=-1,
        )
    expected = qkv_resident_backward_arena_shape(
        tokens=tokens,
        hidden_features=hidden_features,
        kv_features=kv_features,
    )
    if arena is None or tuple(arena.shape) != expected or arena.dtype != hidden_states.dtype:
        raise ValueError(
            f"native Q/K/V arena must be {hidden_states.dtype} {expected}"
        )
    return _NativeQKVProjectionFunction.apply(
        query.detach(), key.detach(), value.detach(), hidden_states,
        q_parts[0], q_parts[1], q_parts[2],
        k_parts[0], k_parts[1], k_parts[2],
        v_parts[0], v_parts[1], v_parts[2],
        next(iter(scales)), arena,
    )


__all__ = ["attach_native_qkv_projection_backward"]

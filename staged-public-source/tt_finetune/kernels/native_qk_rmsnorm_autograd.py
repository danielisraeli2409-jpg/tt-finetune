"""Native Q/K per-head RMSNorm owner used by QK-normalized attention.

Qwen3-style attention normalizes each projected query/key head independently
before RoPE.  The arithmetic is the same exact TTNN-compatible RMSNorm already
used by the resident layer owner; this module only supplies the semantic
head-row view, bounded Blackhole row partitioning, and autograd boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .tt_lang_rmsnorm_backward import build_tt_lang_rmsnorm_backward
from .tt_lang_rmsnorm_forward import build_tt_lang_rmsnorm_forward


TILE = 32
MAX_ROW_TILES_PER_PROGRAM = 110


@dataclass(frozen=True)
class QKRMSNormChunk:
    row_start: int
    row_stop: int

    @property
    def rows(self) -> int:
        return self.row_stop - self.row_start


def plan_qk_rmsnorm_chunks(*, rows: int, head_dim: int) -> tuple[QKRMSNormChunk, ...]:
    """Partition complete head rows without padding or semantic reordering."""

    if rows <= 0 or rows % TILE:
        raise ValueError("Q/K RMSNorm rows must be a positive tile multiple")
    if head_dim <= 0 or head_dim % TILE:
        raise ValueError("Q/K RMSNorm head dimension must be a positive tile multiple")
    maximum_rows = MAX_ROW_TILES_PER_PROGRAM * TILE
    chunks = []
    start = 0
    while start < rows:
        stop = min(rows, start + maximum_rows)
        # Both endpoints are tile aligned because rows and maximum_rows are.
        chunks.append(QKRMSNormChunk(start, stop))
        start = stop
    return tuple(chunks)


class _NativeQKRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, values, gamma, epsilon, bf16_seed, fp32_seed,
        token_major_heads, arena_nonce_base, backward_output,
    ):
        if values.dtype != torch.bfloat16 or gamma.dtype != torch.bfloat16:
            raise ValueError("native Q/K RMSNorm requires BF16 values and gamma")
        head_dim = int(values.shape[-1])
        ctx.token_major_heads = bool(token_major_heads)
        ctx.arena_nonce_base = int(arena_nonce_base)
        ctx.original_shape = tuple(values.shape)
        gamma_tiles = gamma.reshape(1, head_dim).contiguous()
        if ctx.token_major_heads:
            if values.ndim != 4 or int(values.shape[0]) != 1:
                raise ValueError(
                    "token-major Q/K RMSNorm requires [1,S,H,D]"
                )
            sequence = int(values.shape[1])
            head_count = int(values.shape[2])
            if sequence % TILE:
                raise ValueError("token-major Q/K sequence must be tile aligned")
            expected_backward_shape = (sequence, head_count * head_dim)
            if (
                backward_output is None
                or tuple(backward_output.shape) != expected_backward_shape
                or backward_output.dtype != values.dtype
                or backward_output.device != values.device
            ):
                raise ValueError(
                    "token-major Q/K RMSNorm requires a persistent backward "
                    f"output {expected_backward_shape}"
                )
            sources = tuple(
                values[0, :, head, :].contiguous()
                for head in range(head_count)
            )
            normalized_parts = []
            rstd_parts = []
            for head, source in enumerate(sources):
                nonce = -(ctx.arena_nonce_base + head + 1) / 128.0
                normalized_op = build_tt_lang_rmsnorm_forward(
                    sequence_length=sequence,
                    hidden_size=head_dim,
                    epsilon=float(epsilon),
                    stage="ttnn_fused_final",
                )
                rstd_op = build_tt_lang_rmsnorm_forward(
                    sequence_length=sequence,
                    hidden_size=head_dim,
                    epsilon=float(epsilon),
                    stage="backward_rstd_expanded_fp32",
                )
                normalized_parts.append(normalized_op(
                    source,
                    gamma_tiles,
                    bf16_seed,
                    fp32_seed,
                    torch.full_like(source, nonce),
                ))
                rstd_parts.append(rstd_op(
                    source,
                    gamma_tiles,
                    fp32_seed,
                    fp32_seed,
                    torch.full_like(source, nonce, dtype=torch.float32),
                ))
            ctx.head_dim = head_dim
            ctx.head_count = head_count
            ctx.sequence = sequence
            ctx.save_for_backward(
                gamma_tiles, bf16_seed, backward_output,
                *sources, *rstd_parts
            )
            return torch.stack(normalized_parts, dim=1).unsqueeze(0)

        flat = values.reshape(-1, head_dim)
        chunks = plan_qk_rmsnorm_chunks(rows=flat.shape[0], head_dim=head_dim)
        # A logical one-row tensor is tiled with the same zero-padded physical
        # representation consumed by TTNN RMSNorm.  Expanding this row to 32
        # logical copies changes the TensorAccessor page contract even though
        # the mathematical broadcast appears equivalent at the PyTorch level.
        normalized_parts = []
        rstd_parts = []
        for chunk in chunks:
            source = flat[chunk.row_start : chunk.row_stop]
            normalized_seed = torch.zeros_like(source)
            rstd_seed = torch.zeros_like(source, dtype=torch.float32)
            normalized_op = build_tt_lang_rmsnorm_forward(
                sequence_length=chunk.rows,
                hidden_size=head_dim,
                epsilon=float(epsilon),
                # Qwen's RMSNorm expression is lowered to TTNN's fused
                # RMSNorm schedule.  The legacy ``final`` diagnostic stage
                # exposes an extra BF16 boundary and is not that contract.
                stage="ttnn_fused_final",
            )
            rstd_op = build_tt_lang_rmsnorm_forward(
                sequence_length=chunk.rows,
                hidden_size=head_dim,
                epsilon=float(epsilon),
                # Backward follows AOTAutograd's explicit SUM -> 1/H ->
                # epsilon -> rsqrt schedule.  The fused-forward rstd is close
                # but differs in FP32 for short per-head reductions.
                stage="backward_rstd_expanded_fp32",
            )
            normalized_parts.append(normalized_op(
                source,
                gamma_tiles,
                bf16_seed,
                fp32_seed,
                normalized_seed,
            ))
            rstd_parts.append(rstd_op(
                source,
                gamma_tiles,
                fp32_seed,
                fp32_seed,
                rstd_seed,
            ))
        normalized = torch.cat(normalized_parts, dim=0)
        rstd = torch.cat(rstd_parts, dim=0)
        ctx.head_dim = head_dim
        ctx.chunks = chunks
        ctx.save_for_backward(flat, gamma_tiles, rstd, bf16_seed)
        return normalized.reshape(ctx.original_shape)

    @staticmethod
    def backward(ctx, output_gradient):
        if ctx.token_major_heads:
            saved = ctx.saved_tensors
            gamma_tiles, bf16_seed, backward_output = saved[:3]
            sources = saved[3 : 3 + ctx.head_count]
            rstd_parts = saved[3 + ctx.head_count :]
            dy = output_gradient.reshape(
                ctx.sequence, ctx.head_count, ctx.head_dim
            )
            materialized = backward_output
            for head, (source, rstd) in enumerate(
                zip(sources, rstd_parts)
            ):
                operation = build_tt_lang_rmsnorm_backward(
                    sequence_length=ctx.sequence,
                    hidden_size=ctx.head_dim,
                    stage="final",
                    compact_l1=True,
                    output_columns=ctx.head_count * ctx.head_dim,
                    output_column_offset=head * ctx.head_dim,
                )
                materialized = operation(
                    source,
                    dy[:, head, :].contiguous(),
                    gamma_tiles,
                    rstd,
                    bf16_seed,
                    materialized,
                )
            input_gradient = materialized.reshape(
                ctx.original_shape
            )
            return input_gradient, None, None, None, None, None, None, None

        flat, gamma_tiles, rstd, bf16_seed = ctx.saved_tensors
        dy = output_gradient.reshape(-1, ctx.head_dim)
        parts = []
        for chunk in ctx.chunks:
            operation = build_tt_lang_rmsnorm_backward(
                sequence_length=chunk.rows,
                hidden_size=ctx.head_dim,
                stage="final",
                compact_l1=True,
            )
            output = torch.zeros_like(
                flat[chunk.row_start : chunk.row_stop]
            )
            parts.append(operation(
                flat[chunk.row_start : chunk.row_stop],
                dy[chunk.row_start : chunk.row_stop],
                gamma_tiles,
                rstd[chunk.row_start : chunk.row_stop],
                bf16_seed,
                output,
            ))
        # The generic projection backward used to materialize this edge.  A
        # native projection owner consumes it directly, so retain an explicit
        # producer checkpoint and prevent its DPS arena from being recycled
        # before the next custom call has read every Q row.
        input_gradient = torch.cat(parts, dim=0).reshape(
            ctx.original_shape
        ).clone()
        return input_gradient, None, None, None, None, None, None, None


def native_qk_rmsnorm(
    values: torch.Tensor,
    gamma: torch.Tensor,
    *,
    epsilon: float,
    bf16_seed: torch.Tensor,
    fp32_seed: torch.Tensor,
    token_major_heads: bool = False,
    arena_nonce_base: int = 0,
    backward_output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize projected head rows with the native evolving contract."""

    if epsilon <= 0.0:
        raise ValueError("Q/K RMSNorm epsilon must be positive")
    return _NativeQKRMSNormFunction.apply(
        values, gamma, float(epsilon), bf16_seed, fp32_seed,
        bool(token_major_heads), int(arena_nonce_base), backward_output,
    )


__all__ = [
    "QKRMSNormChunk",
    "native_qk_rmsnorm",
    "plan_qk_rmsnorm_chunks",
]

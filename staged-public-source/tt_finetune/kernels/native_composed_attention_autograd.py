"""Composable exact native RoPE + causal GQA attention autograd owner.

This owner is the coverage-oriented sibling of the monolithic resident
attention program.  Projection and Q/K RMSNorm owners can feed it through
typed tensors; every arithmetic phase is still a tt-finetune TT-Metal owner,
while unsupported geometries remain outside its admission contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .full_attention_exact_math import inverse_rope_gradient_exact, rotate_half
from .native_attention_core import native_attention_core_backward
from .streamed_causal_attention import native_causal_attention_backward
from .tt_lang_attention_forward_core_outputs import (
    build_tt_lang_attention_forward_core_outputs,
)
from .tt_lang_attention_forward_prefix import (
    attention_forward_prefix_arena_shape,
    build_tt_lang_attention_forward_prefix,
)
from .tt_lang_inverse_rope_backward import (
    build_tt_lang_inverse_rope_backward,
    inverse_rope_arena_shape,
)


@dataclass
class NativeComposedAttentionArena:
    prefix: torch.Tensor
    head: torch.Tensor
    probability: torch.Tensor
    gradients: torch.Tensor
    inverse_rope: torch.Tensor


@dataclass
class NativeComposedAttentionArenaGroup:
    chunks: tuple[NativeComposedAttentionArena, ...]


@dataclass
class NativeStreamedComposedAttentionArena:
    """Linear-S destinations for the bounded streamed attention owner.

    The inverse-RoPE tensor is a final gradient destination, not resident
    scratch.  TT-Train owns the fixed-size SDPA CB working set internally and
    never publishes a score or probability matrix.
    """

    inverse_rope: torch.Tensor


def _head_chunks(
    *, sequence: int, query_heads: int, kv_heads: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """Partition complete GQA groups into <=110 query-row workers."""

    group = query_heads // kv_heads
    maximum_query_heads = (110 // (sequence // 32) // group) * group
    if maximum_query_heads < group:
        raise ValueError("one GQA group exceeds the P150a worker grid")
    chunks = []
    query_start = 0
    while query_start < query_heads:
        query_stop = min(query_heads, query_start + maximum_query_heads)
        kv_start = query_start // group
        kv_stop = query_stop // group
        chunks.append((query_start, query_stop, kv_start, kv_stop))
        query_start = query_stop
    return tuple(chunks)


def _page_rows_to_matrix(
    pages: torch.Tensor,
    *,
    outer: int,
    row_tiles: int,
    column_tiles: int,
) -> torch.Tensor:
    """Interpret the diagnostic ``[page*32,32]`` arena as a matrix.

    Arena pages are ordered ``outer,row_tile,column_tile``.  A plain reshape
    incorrectly places ``column_tile`` inside the logical row axis whenever
    the matrix is wider than one tile.  Reinsert the two tile coordinates
    explicitly before exposing the semantic tensor.
    """

    return (
        pages.reshape(outer, row_tiles, column_tiles, 32, 32)
        .permute(0, 1, 3, 2, 4)
        .reshape(1, outer, row_tiles * 32, column_tiles * 32)
    )


def _validate(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple[int, int, int, int]:
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            "composed attention requires token-major Q/K and head-major V"
        )
    batch, sequence, query_heads, head_dim = query.shape
    if batch != 1 or sequence <= 0 or sequence % 32:
        raise ValueError("composed exact attention requires B=1 and tiled S")
    if head_dim <= 0 or head_dim % 64:
        raise ValueError("head dimension must contain two equal tile halves")
    if key.shape[0] != batch or key.shape[1] != sequence:
        raise ValueError("K batch/sequence must match Q")
    kv_heads = int(key.shape[2])
    if key.shape[3] != head_dim or query_heads % kv_heads:
        raise ValueError("Q/K head geometry is incompatible")
    if tuple(value.shape) != (batch, kv_heads, sequence, head_dim):
        raise ValueError("V must be [B,KVH,S,D]")
    tensors = (query, key, value)
    if any(tensor.dtype != torch.bfloat16 for tensor in tensors):
        raise ValueError("composed exact attention requires BF16 Q/K/V")
    if any(tensor.device != query.device for tensor in tensors[1:]):
        raise ValueError("Q/K/V must share one device")
    return sequence, query_heads, kv_heads, head_dim


def _make_single_arena(
    *, sequence: int, query_heads: int, kv_heads: int, head_dim: int,
    device: torch.device, dtype: torch.dtype,
) -> NativeComposedAttentionArena:
    if query_heads * (sequence // 32) > 110:
        raise ValueError("one attention chunk exceeds the P150a worker grid")
    return NativeComposedAttentionArena(
        prefix=torch.zeros(
            attention_forward_prefix_arena_shape(
                sequence_length=sequence,
                query_heads=query_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
            ),
            dtype=dtype,
            device=device,
        ),
        head=torch.zeros(
            (query_heads * sequence, head_dim), dtype=dtype, device=device
        ),
        probability=torch.zeros(
            (query_heads * sequence, sequence),
            dtype=torch.float32,
            device=device,
        ),
        gradients=torch.zeros(
            ((query_heads + 2 * kv_heads) * sequence, head_dim),
            dtype=dtype,
            device=device,
        ),
        inverse_rope=torch.zeros(
            inverse_rope_arena_shape(
                sequence_length=sequence,
                query_heads=query_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
            ),
            dtype=dtype,
            device=device,
        ),
    )


def make_native_composed_attention_arena(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> (
    NativeComposedAttentionArena
    | NativeComposedAttentionArenaGroup
    | NativeStreamedComposedAttentionArena
):
    sequence, query_heads, kv_heads, head_dim = _validate(
        query, key, value
    )
    device = query.device
    dtype = query.dtype
    # The decomposed-exact resident schedule is the qualified S128 numerical
    # oracle.  Any longer geometry uses the later Level-5 streamed engine;
    # extending the row-resident arena would reintroduce O(S^2) checkpoints
    # and per-core CB capacity proportional to S.
    if sequence > 128:
        return NativeStreamedComposedAttentionArena(
            inverse_rope=torch.zeros(
                inverse_rope_arena_shape(
                    sequence_length=sequence,
                    query_heads=query_heads,
                    kv_heads=kv_heads,
                    head_dim=head_dim,
                ),
                dtype=dtype,
                device=device,
            )
        )
    chunks = _head_chunks(
        sequence=sequence, query_heads=query_heads, kv_heads=kv_heads
    )
    arenas = tuple(
        _make_single_arena(
            sequence=sequence,
            query_heads=query_stop - query_start,
            kv_heads=kv_stop - kv_start,
            head_dim=head_dim,
            device=device,
            dtype=dtype,
        )
        for query_start, query_stop, kv_start, kv_stop in chunks
    )
    if len(arenas) == 1:
        return arenas[0]
    return NativeComposedAttentionArenaGroup(arenas)


class NativeComposedAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        cosine,
        sine,
        mask,
        prefix_arena,
        head_output,
        probability_output,
        gradient_arena,
        inverse_arena,
        scale,
    ):
        sequence, query_heads, kv_heads, head_dim = _validate(
            query, key, value
        )
        if query_heads * (sequence // 32) > 110:
            raise ValueError("attention chunk exceeds the P150a worker grid")
        prefix = build_tt_lang_attention_forward_prefix(
            sequence_length=sequence,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            scale=float(scale),
        )(
            query.reshape(sequence, query_heads * head_dim),
            key.reshape(sequence, kv_heads * head_dim),
            cosine.reshape(sequence, head_dim),
            sine.reshape(sequence, head_dim),
            mask.reshape(sequence, sequence),
            prefix_arena,
        )
        seq_tiles = sequence // 32
        dim_tiles = head_dim // 32
        query_pages = query_heads * seq_tiles * dim_tiles
        key_pages = kv_heads * seq_tiles * dim_tiles
        query_rows = query_pages * 32
        key_rows = key_pages * 32
        rotated_query = _page_rows_to_matrix(
            prefix[:query_rows],
            outer=query_heads,
            row_tiles=seq_tiles,
            column_tiles=dim_tiles,
        )
        rotated_key = _page_rows_to_matrix(
            prefix[query_rows : query_rows + key_rows],
            outer=kv_heads,
            row_tiles=seq_tiles,
            column_tiles=dim_tiles,
        )
        score = _page_rows_to_matrix(
            prefix[query_rows + key_rows :],
            outer=query_heads,
            row_tiles=seq_tiles,
            column_tiles=seq_tiles,
        )
        head, probability = build_tt_lang_attention_forward_core_outputs(
            sequence_length=sequence,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
        )(
            score.reshape(query_heads * sequence, sequence),
            value.reshape(kv_heads * sequence, head_dim),
            head_output,
            probability_output,
        )
        head = head.reshape(1, query_heads, sequence, head_dim)
        probability = probability.reshape(
            1, query_heads, sequence, sequence
        )
        ctx.sequence = sequence
        ctx.query_heads = query_heads
        ctx.kv_heads = kv_heads
        ctx.head_dim = head_dim
        ctx.scale = float(scale)
        ctx.save_for_backward(
            probability,
            rotated_query,
            rotated_key,
            value,
            cosine,
            sine,
            gradient_arena,
            inverse_arena,
        )
        return head

    @staticmethod
    def backward(ctx, output_gradient):
        (
            probability,
            rotated_query,
            rotated_key,
            value,
            cosine,
            sine,
            gradient_arena,
            inverse_arena,
        ) = ctx.saved_tensors
        dq_rotated, dk_rotated, dv = native_attention_core_backward(
            probability,
            output_gradient,
            rotated_query,
            rotated_key,
            value,
            scale=ctx.scale,
            arena=gradient_arena,
            resident_owner=True,
        )
        inverse = build_tt_lang_inverse_rope_backward(
            sequence_length=ctx.sequence,
            query_heads=ctx.query_heads,
            kv_heads=ctx.kv_heads,
            head_dim=ctx.head_dim,
        )(
            dq_rotated.reshape(
                ctx.query_heads * ctx.sequence, ctx.head_dim
            ),
            dk_rotated.reshape(
                ctx.kv_heads * ctx.sequence, ctx.head_dim
            ),
            cosine.reshape(ctx.sequence, ctx.head_dim),
            sine.reshape(ctx.sequence, ctx.head_dim),
            inverse_arena,
        )
        query_rows = ctx.query_heads * ctx.sequence
        key_rows = ctx.kv_heads * ctx.sequence
        dq = inverse[:query_rows].reshape(
            1, ctx.query_heads, ctx.sequence, ctx.head_dim
        ).transpose(1, 2).contiguous()
        dk = inverse[query_rows : query_rows + key_rows].reshape(
            1, ctx.kv_heads, ctx.sequence, ctx.head_dim
        ).transpose(1, 2).contiguous()
        return (
            dq, dk, dv, None, None, None, None, None, None, None, None, None
        )


class NativeStreamedComposedAttentionFunction(torch.autograd.Function):
    """RoPE + frozen Level-5 FlashAttention with bounded resident scratch."""

    @staticmethod
    def forward(
        ctx, query, key, value, cosine, sine, inverse_arena, scale
    ):
        sequence, query_heads, kv_heads, head_dim = _validate(
            query, key, value
        )
        standard_scale = head_dim ** -0.5
        if float(scale) != standard_scale:
            raise ValueError(
                "native streamed attention requires 1/sqrt(head_dim) scale"
            )
        cosine = cosine.reshape(1, 1, sequence, head_dim)
        sine = sine.reshape(1, 1, sequence, head_dim)
        query_heads_major = query.transpose(1, 2)
        key_heads_major = key.transpose(1, 2)
        rotated_query = (
            query_heads_major * cosine
            + rotate_half(query_heads_major) * sine
        )
        rotated_key = (
            key_heads_major * cosine
            + rotate_half(key_heads_major) * sine
        )
        if query.device.type == "xla":
            import tt_torch.custom_ops  # noqa: F401

            head = torch.ops.tt.scaled_dot_product_attention(
                rotated_query, rotated_key, value, None, True, float(scale)
            )
        else:
            head = F.scaled_dot_product_attention(
                rotated_query,
                rotated_key,
                value,
                is_causal=True,
                scale=float(scale),
                enable_gqa=query_heads != kv_heads,
            )
        ctx.sequence = sequence
        ctx.query_heads = query_heads
        ctx.kv_heads = kv_heads
        ctx.head_dim = head_dim
        ctx.save_for_backward(
            rotated_query, rotated_key, value, cosine, sine, inverse_arena
        )
        return head

    @staticmethod
    def backward(ctx, output_gradient):
        (
            rotated_query,
            rotated_key,
            value,
            cosine,
            sine,
            inverse_arena,
        ) = ctx.saved_tensors
        dq_rotated, dk_rotated, dv = native_causal_attention_backward(
            output_gradient, rotated_query, rotated_key, value
        )
        if dq_rotated.device.type == "xla":
            inverse = build_tt_lang_inverse_rope_backward(
                sequence_length=ctx.sequence,
                query_heads=ctx.query_heads,
                kv_heads=ctx.kv_heads,
                head_dim=ctx.head_dim,
            )(
                dq_rotated.reshape(
                    ctx.query_heads * ctx.sequence, ctx.head_dim
                ),
                dk_rotated.reshape(
                    ctx.kv_heads * ctx.sequence, ctx.head_dim
                ),
                cosine.reshape(ctx.sequence, ctx.head_dim),
                sine.reshape(ctx.sequence, ctx.head_dim),
                inverse_arena,
            )
            query_rows = ctx.query_heads * ctx.sequence
            key_rows = ctx.kv_heads * ctx.sequence
            dq = inverse[:query_rows].reshape(
                1, ctx.query_heads, ctx.sequence, ctx.head_dim
            )
            dk = inverse[query_rows : query_rows + key_rows].reshape(
                1, ctx.kv_heads, ctx.sequence, ctx.head_dim
            )
        else:
            dq = inverse_rope_gradient_exact(dq_rotated, cosine, sine)
            dk = inverse_rope_gradient_exact(dk_rotated, cosine, sine)
        return (
            dq.transpose(1, 2).contiguous(),
            dk.transpose(1, 2).contiguous(),
            dv,
            None,
            None,
            None,
            None,
        )


def native_composed_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    mask: torch.Tensor,
    *,
    scale: float,
    arena: (
        NativeComposedAttentionArena
        | NativeComposedAttentionArenaGroup
        | NativeStreamedComposedAttentionArena
        | None
    ) = None,
) -> torch.Tensor:
    """Run the typed native attention owner.

    Q and K are token-major ``[1,S,H,D]`` so the preceding per-head Q/K
    RMSNorm can remain a direct edge. V and the result are head-major.
    """

    sequence, query_heads, kv_heads, _head_dim = _validate(query, key, value)
    if arena is None:
        arena = make_native_composed_attention_arena(query, key, value)
    if isinstance(arena, NativeStreamedComposedAttentionArena):
        # Causality is internal to FlashAttention.  Deliberately do not pass
        # the framework's dense mask into the custom owner; dead-mask
        # elimination can therefore remove it from StableHLO entirely.
        return NativeStreamedComposedAttentionFunction.apply(
            query,
            key,
            value,
            cosine,
            sine,
            arena.inverse_rope,
            float(scale),
        )
    chunks = _head_chunks(
        sequence=sequence, query_heads=query_heads, kv_heads=kv_heads
    )
    if len(chunks) > 1:
        if not isinstance(arena, NativeComposedAttentionArenaGroup):
            raise ValueError("chunked attention requires a grouped arena")
        if len(arena.chunks) != len(chunks):
            raise ValueError("chunked attention arena count changed")
        outputs = []
        for chunk, chunk_arena in zip(chunks, arena.chunks):
            q0, q1, k0, k1 = chunk
            outputs.append(native_composed_attention(
                query[:, :, q0:q1, :],
                key[:, :, k0:k1, :],
                value[:, k0:k1, :, :],
                cosine,
                sine,
                mask,
                scale=scale,
                arena=chunk_arena,
            ))
        return torch.cat(outputs, dim=1)
    if not isinstance(arena, NativeComposedAttentionArena):
        raise ValueError("single-chunk attention requires one arena")
    return NativeComposedAttentionFunction.apply(
        query,
        key,
        value,
        cosine,
        sine,
        mask,
        arena.prefix,
        arena.head,
        arena.probability,
        arena.gradients,
        arena.inverse_rope,
        float(scale),
    )


native_composed_attention.experimental_backend = (
    "native_composed_attention_v1_exact_opt_in"
)


__all__ = [
    "NativeComposedAttentionArena",
    "NativeComposedAttentionArenaGroup",
    "NativeStreamedComposedAttentionArena",
    "make_native_composed_attention_arena",
    "native_composed_attention",
]

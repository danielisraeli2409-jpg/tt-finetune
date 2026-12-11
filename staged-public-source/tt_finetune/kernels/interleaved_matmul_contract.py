"""Reduction phase used by the bundled all-DRAM interleaved TTNN selector.

Mirrors its narrow-shape/2D K-phase decision, not its entire resource planner.
Native owners still validate tile/block resources separately. The source
authority is matmul/device/config/matmul_program_config.cpp in the bundled
TT-Metal tree (is_narrow_shape/create_simple_matmul_program_config).
"""

import math


def shared_lhs_projection_widths(*, output_features: tuple[int, ...],
                                 logical_rank: int, scale: float,
                                 base_has_bias: bool = False,
                                 outer_result_reshape: bool = False,
                                 adapter_active: tuple[bool, ...] | None = None) -> tuple[tuple[int, int], ...]:
    """Effective (base, A-projection) widths of the compiled all-active group.

    TTIR MatmulWithBiasFusion recognizes base + scaled-adapter as a linear
    only when exactly one add operand is a matmul. At BF16 unity scale the
    multiply disappears: both operands are matmuls, so base and A projections
    remain eligible for SharedLHSMatmulFusion together. With non-unity scale,
    only A projections fuse (the dependent adapter bias prevents base-linear
    fusion). That pass requires >=3 candidates and caps width at 262144.

    A nontrivial outer result reshape before the adapter scale/add prevents
    that base-linear fusion. The original compiled batched caller then keeps
    all unbiased base/A matmuls eligible for the shared-input group, even at
    nonunity scale. Flat/legacy callers retain their historical default.

    This mirrors the current compiler arithmetic contract; it does not
    concatenate native weights, change scaling, or select by model identity.
    All members here must have an active adapter. Biased base linears form
    their own shared-LHS linear group, separate from the A matmul group,
    even at unity adapter scale. The emitted reference IR concatenates
    both frozen weights and biases before that linear operation.
    """
    if type(outer_result_reshape) is not bool:
        raise ValueError("outer linear-result reshape context must be boolean")
    if not output_features or min(output_features) <= 0 or logical_rank <= 0 or not math.isfinite(scale):
        raise ValueError("positive projection dimensions and a finite scale are required")
    if adapter_active is not None:
        if (not isinstance(adapter_active,tuple) or len(adapter_active)!=len(output_features)
                or any(type(value)is not bool for value in adapter_active)):
            raise ValueError("projection activity must match every actual group member")
        if not all(adapter_active):
            import torch
            unity=float(torch.tensor(scale,dtype=torch.bfloat16))==1.0
            active_count=sum(adapter_active)
            # Genuine frozen base matmuls remain in the source shared-LHS
            # candidate set. An absent LoRA branch contributes no A matmul.
            base_candidates=[not active or unity or outer_result_reshape for active in adapter_active]
            if base_has_bias:
                base_candidates=[False]*len(output_features)
            width=sum(size for size,enabled in zip(output_features,base_candidates,strict=True)if enabled)+active_count*logical_rank
            shared=sum(base_candidates)+active_count>=3 and width<=262144
            base_group=sum(output_features) if base_has_bias and len(output_features)>=3 and sum(output_features)<=262144 else None
            return tuple((base_group or (width if shared and base_candidates[index] else size),
                          width if shared and active else logical_rank)
                         for index,(size,active)in enumerate(zip(output_features,adapter_active,strict=True)))
    import torch
    unity = float(torch.tensor(scale, dtype=torch.bfloat16)) == 1.0
    count = len(output_features)
    width = sum(output_features) + count*logical_rank
    if (unity or outer_result_reshape) and not base_has_bias and 2*count >= 3 and width <= 262144:
        return tuple((width, width) for _ in output_features)
    rank_width = count*logical_rank if (not unity or base_has_bias) and count >= 3 and count*logical_rank <= 262144 else logical_rank
    if base_has_bias and count >= 3 and sum(output_features) <= 262144:
        return tuple((sum(output_features), rank_width) for _ in output_features)
    return tuple((width, rank_width) for width in output_features)


def interleaved_matmul_k_phase(*, rows: int, reduction: int, columns: int,
                              grid_columns: int = 11) -> int:
    if min(rows,reduction,columns,grid_columns) <= 0:
        raise ValueError("matmul dimensions and grid must be positive")
    if rows % 32 or reduction % 32:
        raise ValueError("matmul rows and reduction must be tile aligned")
    width = ((columns+31)//32)*32
    ratio = max(rows,width)//min(rows,width)
    reduction_tiles = reduction//32
    if ratio > 8 or min(rows,width) <= 32:
        return 2 if reduction_tiles % 2 == 0 else 1
    return reduction_tiles//grid_columns if reduction_tiles % grid_columns == 0 else 1

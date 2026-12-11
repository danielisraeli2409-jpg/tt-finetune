"""Explicit arithmetic order for the compiled frozen RMSNorm backward edge."""
from __future__ import annotations

import torch


def compiled_rmsnorm_backward(
    gradient: torch.Tensor, hidden: torch.Tensor, weight: torch.Tensor,
    epsilon: float, *, tensor_power: bool = True,
) -> torch.Tensor:
    """Preserve the compiled reference's reductions and BF16 rounding.

    The gamma/linear consumers are 2D while statistic reductions are 3D for
    batched token inputs. Replacing this schedule with local eager autograd
    can change a BF16 derivative despite bit-identical forward logits.
    Tensor-exponent power is intentional, even for exponent one: its TT
    implementation is numerically different from scalar power/identity.
    ``tensor_power=False`` is retained only for counterfactual diagnostics.
    """
    width = hidden.shape[-1]
    grad = (gradient.reshape(-1, width) * weight).float()
    value = hidden.float()
    inverse = torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + epsilon)
    first = grad * inverse.reshape(-1, 1)
    reduced = (grad.reshape_as(value) * value).sum(-1, keepdim=True)
    reduced = (reduced * -0.5).reshape(-1, 1)
    reduced = (reduced * inverse.reshape(-1, 1).pow(3)) / width
    if tensor_power:
        # Host-backed input prevents folding tensor power into identity.
        from .segmented_resident_engine import stream_initialized_input
        one = stream_initialized_input("rmsnorm_backward.exponent_one",
                                       torch.ones((1,) * hidden.ndim, dtype=torch.float32), hidden.device)
        powered = value.pow(one)
    else:
        powered = value.pow(1.0)
    second = reduced.expand_as(grad) * (powered * 2).reshape_as(grad)
    return (first + second).to(hidden.dtype).reshape_as(hidden)

"""Source-typed upstream loss scaling before differentiation.

The reported loss remains unscaled. Divisor one returns the original tensor
without introducing any arithmetic into previously accepted graphs.
"""
from __future__ import annotations


def require_loss_divisor(divisor):
    if type(divisor) is not int or divisor < 1:
        raise ValueError('Loss backward divisor must be a positive integer')
    return divisor


def loss_for_backward(loss, divisor=1):
    require_loss_divisor(divisor)
    return loss if divisor == 1 else loss / divisor


def loss_divisor_options(divisor):
    require_loss_divisor(divisor)
    return {} if divisor == 1 else dict(loss_divisor=divisor)


def scale_nll_upstream_seed(seed, loss, divisor=1):
    """Reproduce DivBackward's typed unit/G BEFORE NLL's seed/count VJP.

    Do not synthesize a Python float reciprocal, rescale dLogits/dHidden, or
    reassociate the two divisions. Those change BF16 rounding boundaries.
    """
    require_loss_divisor(divisor)
    if divisor == 1:
        return seed
    import torch
    upstream = torch.ones_like(loss) / divisor
    return seed * upstream

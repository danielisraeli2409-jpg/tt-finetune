"""Explicit frozen LayerNorm boundary for a future dense streamed owner.

This is a math/state component, NOT native execution admission. It mirrors
the existing stable LayerNorm contract but requests only dHidden: frozen
affine weights do not acquire gradients. Silicon lowering remains to be
qualified before a dense executor may consume it.
"""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class DenseLayerNormCheckpoint:
    normalized_fp32: torch.Tensor
    reciprocal_std_fp32: torch.Tensor
    weight: torch.Tensor
    source_dtype: torch.dtype

    def rebind(self, boundary):
        """Retire lazy forward graphs while retaining the exact saved values."""
        values = tuple(boundary((self.normalized_fp32, self.reciprocal_std_fp32, self.weight)))
        if len(values) != 3:
            raise RuntimeError('LayerNorm boundary returned the wrong tensor count')
        for original, rebound in zip((self.normalized_fp32, self.reciprocal_std_fp32, self.weight), values):
            if (original.shape != rebound.shape or original.dtype != rebound.dtype
                    or original.device != rebound.device):
                raise ValueError('LayerNorm boundary changed the saved tensor contract')
        return DenseLayerNormCheckpoint(*values, self.source_dtype)


@torch.no_grad()
def frozen_layer_norm_forward(value, weight, bias, *, epsilon):
    """Preserve FP32 moments, affine order and one final source-dtype cast."""
    if (not isinstance(epsilon, (float, int)) or isinstance(epsilon, bool)
            or not math.isfinite(epsilon) or epsilon <= 0):
        raise ValueError('LayerNorm epsilon must be positive and finite')
    if value.ndim < 2 or value.shape[-1] <= 0:
        raise ValueError('LayerNorm requires a nonempty trailing hidden axis')
    if value.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('LayerNorm component requires BF16 or FP32 input')
    if weight.shape != (value.shape[-1],) or bias.shape != weight.shape:
        raise ValueError('LayerNorm affine vectors must match the hidden axis')
    if weight.device != value.device or bias.device != value.device:
        raise ValueError('LayerNorm operands must share one device')
    if weight.dtype != value.dtype or bias.dtype != value.dtype:
        raise ValueError('LayerNorm input and frozen affine dtypes differ')
    if weight.requires_grad or bias.requires_grad:
        raise ValueError('This LayerNorm owner represents frozen affine parameters only')
    fp32 = value.float()
    mean = fp32.mean(dim=-1, keepdim=True)
    centered = fp32 - mean
    variance = (centered * centered).mean(dim=-1, keepdim=True)
    reciprocal_std = torch.rsqrt(variance + float(epsilon))
    normalized = centered * reciprocal_std
    output = (normalized * weight.float() + bias.float()).to(value.dtype)
    checkpoint = DenseLayerNormCheckpoint(normalized, reciprocal_std, weight, value.dtype)
    return output, checkpoint


@torch.no_grad()
def frozen_layer_norm_backward(checkpoint, output_gradient):
    """Canonical analytic dHidden; no outer Transformer autograd replay."""
    normalized = checkpoint.normalized_fp32
    if (output_gradient.shape != normalized.shape
            or output_gradient.dtype != checkpoint.source_dtype
            or output_gradient.device != normalized.device):
        raise ValueError('LayerNorm gradient does not match the saved forward')
    weighted = output_gradient.float() * checkpoint.weight.float()
    width = normalized.shape[-1]
    mean_weighted = weighted.sum(dim=-1, keepdim=True) / float(width)
    mean_projected = (weighted * normalized).sum(dim=-1, keepdim=True) / float(width)
    derivative = (weighted - mean_weighted - normalized * mean_projected) * checkpoint.reciprocal_std_fp32
    return derivative.to(checkpoint.source_dtype)

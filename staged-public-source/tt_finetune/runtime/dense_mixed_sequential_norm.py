"""Typed mixed-caller compiled affine normalization for sequential blocks.

Distinct from accepted BF16/FP32 owners: source and caller pack are explicit.
Retains the compiled centered-BF16 RMS/gamma forward and unrounded FP32
variance/mean adjoint. No decoder autograd or automatic model admission.
"""
from dataclasses import dataclass
import math
import torch

from .dense_state import DenseNormState


@dataclass(frozen=True)
class MixedAffineCheckpoint:
    centered: torch.Tensor
    rstd: torch.Tensor
    owner: object


class MixedSequentialAffineNorm:
    def __init__(self, norm, *, tokens, device, source_dtype, output_dtype,
                 centered_dtype, allow_cpu_diagnostic=False, batch_size=1):
        self.device = torch.device(device)
        if (not isinstance(norm, DenseNormState) or norm.kind != 'layer_norm'
                or norm.native_caller is not None or norm.weight is None or norm.bias is None
                or norm.weight.ndim != 1 or norm.bias.shape != norm.weight.shape
                or any(v.dtype != torch.bfloat16 or v.requires_grad for v in (norm.weight, norm.bias))
                or type(tokens) is not int or tokens <= 0 or tokens % 32 or norm.weight.numel() % 32
                or type(batch_size) is not int or batch_size <= 0
                or isinstance(norm.epsilon, bool) or not math.isfinite(norm.epsilon) or norm.epsilon <= 0
                or any(d not in (torch.bfloat16, torch.float32) for d in (source_dtype, output_dtype, centered_dtype))
                or type(allow_cpu_diagnostic) is not bool or self.device.type not in ('cpu', 'xla')
                or (self.device.type == 'cpu') != allow_cpu_diagnostic):
            raise ValueError('mixed affine norm requires explicit frozen affine, caller dtypes and native device')
        self.tokens, self.width, self.epsilon = tokens, norm.weight.numel(), norm.epsilon
        self.batch_size = batch_size
        self.source_dtype, self.output_dtype, self.centered_dtype = source_dtype, output_dtype, centered_dtype
        from .segmented_resident_engine import stream_initialized_input

        self.weight = stream_initialized_input('dense.mixed_norm.weight', norm.weight, self.device)
        self.bias = stream_initialized_input('dense.mixed_norm.bias', norm.bias, self.device)

    @torch.no_grad()
    def forward(self, source):
        if (source.shape != (self.batch_size, self.tokens, self.width) or source.dtype != self.source_dtype
                or source.device != self.device):
            raise ValueError('mixed norm source changed physical geometry, dtype or device')
        value = source.float()
        centered = value - value.mean(-1, keepdim=True)
        rstd = ((centered * centered).mean(-1, keepdim=True) + self.epsilon).rsqrt()
        if self.centered_dtype == torch.bfloat16:
            operand = centered.bfloat16()
            if self.device.type == 'xla':
                from tt_torch.composite_ops import composite_rms_norm
                normalized = composite_rms_norm(operand, [self.width], self.weight, self.epsilon)
            else:
                normalized = torch.nn.functional.rms_norm(operand, [self.width], self.weight, self.epsilon)
            output = normalized.float() + self.bias.float()
        else:
            output = (centered * rstd) * self.weight.float() + self.bias.float()
        return output.to(self.output_dtype), MixedAffineCheckpoint(centered, rstd, self)

    @torch.no_grad()
    def backward_parts(self, saved, gradient):
        if (not isinstance(saved, MixedAffineCheckpoint) or saved.owner is not self
                or gradient.shape != (self.batch_size, self.tokens, self.width) or gradient.dtype != self.output_dtype
                or gradient.device != self.device or saved.centered.shape != gradient.shape
                or saved.rstd.shape != (self.batch_size, self.tokens, 1)
                or any(v.dtype != torch.float32 or v.device != self.device for v in (saved.centered, saved.rstd))):
            raise ValueError('mixed norm adjoint requires its exact typed same-owner statistics')
        weighted = gradient.float() * self.weight.float()
        direct = weighted * saved.rstd
        variance = (weighted * saved.centered).sum(-1, keepdim=True) * -.5
        variance = variance * torch.pow(saved.rstd, 3.)
        correction = (variance / self.width).repeat(1, 1, self.width) * saved.centered
        centered = (direct + correction) + correction
        mean = (-centered).sum(-1, keepdim=True).repeat(1, 1, self.width) / self.width
        # Keep these separate so the actual block owns residual arrival order.
        # Different compiled execution families join on different sides of mean.
        return centered, mean

    def provenance(self):
        return dict(contract='mixed_sequential_affine_centered_RMS_forward_variance_mean_adjoint_v1',
            source_dtype=str(self.source_dtype), output_dtype=str(self.output_dtype),
            centered_dtype=str(self.centered_dtype), statistics_dtype='torch.float32',
            adjoint_arrivals='(direct+correction)+correction; residual_then_mean',
            CPU_diagnostic_NOT_native=self.device.type == 'cpu', model_accuracy_NOT_accepted=True)

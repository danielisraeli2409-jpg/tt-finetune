"""Explicit ordinary-MLP activation edges, not a Transformer autograd fallback.

GELU erf, fused tanh GELU, and the staged HF ``gelu_new`` expression are
different BF16 contracts. Never normalize those names into a single formula.
XLA lowering and complete dense-layer integration remain experimental.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DenseActivationCheckpoint:
    kind: str
    source: torch.Tensor
    tanh: torch.Tensor | None = None


@torch.no_grad()
def ordinary_activation_forward(value, *, kind):
    if value.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('ordinary activation requires BF16 or FP32')
    if kind == 'relu':
        output, tangent = F.relu(value), None
    elif kind in ('gelu','gelu_pytorch_tanh'):
        output = F.gelu(value, approximate='none' if kind == 'gelu' else 'tanh')
        tangent = None
    elif kind == 'gelu_new':
        tangent = torch.tanh(math.sqrt(2.0/math.pi)*(value+0.044715*torch.pow(value,3.0)))
        output = 0.5*value*(1.0+tangent)
    else:
        raise ValueError(f'unrepresented ordinary activation contract: {kind}')
    return output, DenseActivationCheckpoint(kind,value,tangent)


@torch.no_grad()
def ordinary_activation_backward(checkpoint, gradient):
    value, kind = checkpoint.source, checkpoint.kind
    if gradient.shape != value.shape or gradient.dtype != value.dtype or gradient.device != value.device:
        raise ValueError('activation gradient does not match its saved operand')
    if kind == 'relu':
        return torch.ops.aten.threshold_backward.default(gradient,value,0)
    if kind in ('gelu','gelu_pytorch_tanh'):
        return torch.ops.aten.gelu_backward.default(gradient,value,
            approximate='none' if kind == 'gelu' else 'tanh')
    if kind == 'gelu_new':
        tangent = checkpoint.tanh
        dt = torch.ops.aten.tanh_backward.default(gradient*(0.5*value),tangent)
        di = dt*math.sqrt(2.0/math.pi)
        dcubic = di*0.044715
        power = dcubic*(3.0*torch.pow(value,2.0))
        direct = (gradient*(1.0+tangent))*0.5
        return (di+power)+direct
    raise ValueError(f'unrepresented ordinary activation contract: {kind}')

"""Device-scalar causal-slice mask from the original word-checked FP32 path."""

import torch
import torch.nn.functional as F


class RuntimeMaskCausalSlice(torch.autograd.Function):
    @staticmethod
    def forward(ctx,value,truth):
        if value.ndim!=3 or value.shape[1]<2 or truth.shape!=torch.Size([]):
            raise ValueError('causal slice requires B/S/V and a scalar truth input')
        if truth.dtype!=torch.bool or truth.device!=value.device or truth.requires_grad:
            raise ValueError('causal mask truth must be an immutable same-device boolean')
        ctx.save_for_backward(truth)
        return value[:, :-1, :]

    @staticmethod
    def backward(ctx,upstream):
        truth,=ctx.saved_tensors
        padding=(0,0,0,1,0,0)
        mask=F.pad(truth.expand_as(upstream),padding,value=False)
        padded=F.pad(upstream,padding,value=0.0)
        return torch.where(mask,padded,torch.zeros_like(padded)),None


def causal_slice(value,truth):
    return RuntimeMaskCausalSlice.apply(value,truth)

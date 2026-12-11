"""Literal full split RoPE with actual B/H/S/D and shared physical-S tables.

The B1 compound owner remains unchanged. Raw row transport owns layout; this
module retains the recorded BF16 forward and SliceBackward adjoint grammar.
"""
import torch


class BatchedLiteralPosition(torch.nn.Module):
    def __init__(self, plan, *, adjoint=False):
        super().__init__()
        from ..kernels.tt_lang_dense_head_rows import DenseHeadRowsPlan
        if not isinstance(plan, DenseHeadRowsPlan) or plan.batch_size <= 1:
            raise ValueError('batched literal position needs its actual typed B>1 row plan')
        self.batch_size, self.heads = plan.batch_size, plan.heads
        self.tokens, self.dimension = plan.tokens, plan.dimension
        self.adjoint = adjoint

    def forward(self, value, cosine, sine):
        value = value.reshape(self.batch_size, self.heads, self.tokens, self.dimension)
        cosine = cosine[:self.tokens].reshape(1, 1, self.tokens, self.dimension)
        sine = sine[:self.tokens].reshape(1, 1, self.tokens, self.dimension)
        if self.adjoint:
            from .dense_bf16_split_position_observation import bf16_split_helper_adjoint
            result = bf16_split_helper_adjoint(value, cosine, sine)
        else:
            half = self.dimension // 2
            rotated = torch.cat((-value[..., half:], value[..., :half]), dim=-1)
            result = value * cosine + rotated * sine
        return result.reshape(self.batch_size * self.heads * self.tokens, self.dimension)

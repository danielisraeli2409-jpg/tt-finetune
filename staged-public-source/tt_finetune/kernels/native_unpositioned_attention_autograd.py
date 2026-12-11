"""NoPE consumer of the existing qualified streamed causal attention owners.

No new attention math. No synthetic identity RoPE tables or inverse-RoPE
rounding are inserted into an actual unpositioned Q/K edge.
"""
import torch
import torch.nn.functional as F

from .native_composed_attention_autograd import _validate
from .streamed_causal_attention import native_causal_attention_backward


class NativeStreamedUnpositionedAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, scale):
        sequence, query_heads, kv_heads, head_dim = _validate(query, key, value)
        if float(scale) != head_dim**-.5:
            raise ValueError('native unpositioned attention requires 1/sqrt(head_dim) scale')
        query_major, key_major = query.transpose(1, 2), key.transpose(1, 2)
        if query.device.type == 'xla':
            import tt_torch.custom_ops  # noqa: F401
            head = torch.ops.tt.scaled_dot_product_attention(
                query_major, key_major, value, None, True, float(scale))
        else:
            head = F.scaled_dot_product_attention(query_major, key_major, value,
                is_causal=True, scale=float(scale), enable_gqa=query_heads != kv_heads)
        ctx.save_for_backward(query_major, key_major, value)
        return head

    @staticmethod
    def backward(ctx, output_gradient):
        query_major, key_major, value = ctx.saved_tensors
        dq, dk, dv = native_causal_attention_backward(output_gradient, query_major, key_major, value)
        return dq.transpose(1, 2).contiguous(), dk.transpose(1, 2).contiguous(), dv, None

"""Partial split-half RoPE around the existing native causal Flash owners.

No new attention algorithm or long-sequence score tensor. The partial rotary
boundary is experimental and must be qualified separately; full-head Qwen
continues using its unchanged attention and inverse-RoPE implementations.
"""
import torch
import torch.nn.functional as F

from .native_composed_attention_autograd import _validate
from .streamed_causal_attention import native_causal_attention_backward
from tt_finetune.runtime.dense_position import (
    PartialRopeCheckpoint, partial_rope_forward, partial_rope_backward,
)


class NativePartialStreamedAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, cosine, sine, inverse_arena, scale, rope_owner=None):
        sequence, query_heads, kv_heads, head_dim = _validate(query, key, value)
        if float(scale) != head_dim**-0.5:
            raise ValueError('Partial native attention requires the logical head scale')
        rotary = cosine.shape[-1]
        cosine, sine = cosine.reshape(1, sequence, rotary), sine.reshape(1, sequence, rotary)
        if rope_owner is not None:
            if rope_owner.rotary_dimension != rotary or rope_owner.head_dimension != head_dim:
                raise ValueError('partial rotary owner differs from the logical attention geometry')
            rotated_query = rope_owner.forward(query.transpose(1,2),name='q')
            rotated_key = rope_owner.forward(key.transpose(1,2),name='k')
        else:
            rotated_query,_ = partial_rope_forward(query.transpose(1,2),cosine,sine)
            rotated_key,_ = partial_rope_forward(key.transpose(1,2),cosine,sine)
        if query.device.type == 'xla':
            import tt_torch.custom_ops  # noqa: F401
            result = torch.ops.tt.scaled_dot_product_attention(rotated_query,rotated_key,value,None,True,float(scale))
        else:
            result = F.scaled_dot_product_attention(rotated_query,rotated_key,value,is_causal=True,
                                                    scale=float(scale),enable_gqa=query_heads != kv_heads)
        ctx.rotary_dimension = rotary
        ctx.rope_owner = rope_owner
        ctx.input_count = len(getattr(ctx,'needs_input_grad',(None,)*7))
        ctx.save_for_backward(rotated_query,rotated_key,value,cosine,sine)
        return result

    @staticmethod
    def backward(ctx, output_gradient):
        query,key,value,cosine,sine = ctx.saved_tensors
        dq,dk,dv = native_causal_attention_backward(output_gradient,query,key,value)
        if ctx.rope_owner is None:
            dq = partial_rope_backward(PartialRopeCheckpoint(cosine,sine,ctx.rotary_dimension,tuple(query.shape)),dq)
            dk = partial_rope_backward(PartialRopeCheckpoint(cosine,sine,ctx.rotary_dimension,tuple(key.shape)),dk)
        else:
            dq = ctx.rope_owner.backward(dq,name='dq')
            dk = ctx.rope_owner.backward(dk,name='dk')
        return (dq.transpose(1,2).contiguous(),dk.transpose(1,2).contiguous(),dv)+(None,)*(ctx.input_count-3)

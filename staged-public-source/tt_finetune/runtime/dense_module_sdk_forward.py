"""Literal explicit-mask SDK loss forward for an observed module consumer.

This is not an adjoint qualification. Preserve actual explicit KV repetition,
mask dtype/words and SDK defaults, rather than equating causal value semantics
with the distinct implicit-causal program's numerical contract.
"""
import torch


def module_sdk_attention_inputs(query, key, value, mask, *, gqa_mode):
    if (gqa_mode not in ('mha', 'repeat_kv') or query.ndim != 4 or key.ndim != 4
            or query.shape[0] != 1 or key.shape[0] != 1 or value.shape != key.shape
            or query.shape[2:] != key.shape[2:] or query.shape[1] % key.shape[1]
            or query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype
            or key.device != query.device or value.device != query.device
            or mask.device != query.device or mask.shape != (1,1,query.shape[2],query.shape[2])
            or mask.dtype not in (torch.bfloat16,torch.float32)
            or gqa_mode == 'mha' and query.shape[1] != key.shape[1]):
        raise ValueError('module SDK forward requires actual full B1 BF16 heads and observed explicit-mask/GQA spelling')
    if gqa_mode == 'repeat_kv':
        group = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(group, dim=1)
        value = value.repeat_interleave(group, dim=1)
    return query,key,value,mask


@torch.no_grad()
def module_sdk_attention_forward(query, key, value, mask, *, gqa_mode, scale):
    operands = module_sdk_attention_inputs(query,key,value,mask,gqa_mode=gqa_mode)
    if query.device.type != 'xla':
        raise ValueError('SDK module loss forward is XLA-only; no CPU fallback')
    import tt_torch.custom_ops  # Existing native SDK custom call, not ATen autograd.
    return torch.ops.tt.scaled_dot_product_attention(*operands,False,scale)

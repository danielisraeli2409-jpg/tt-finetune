"""Literal explicit-mask SDK loss forward for an observed module consumer.

This is not an adjoint qualification. Preserve actual explicit KV repetition,
mask dtype/words and SDK defaults, rather than equating causal value semantics
with the distinct implicit-causal program's numerical contract.
"""
import torch


def module_sdk_attention_inputs(query, key, value, mask, *, gqa_mode):
    if (gqa_mode not in ('mha', 'repeat_kv') or query.ndim != 4 or key.ndim != 4
            or min(query.shape) <= 0 or key.shape[1] <= 0
            or query.shape[0] != key.shape[0] or value.shape != key.shape
            or query.shape[2:] != key.shape[2:] or query.shape[1] % key.shape[1]
            or query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype
            or key.device != query.device or value.device != query.device
            or mask.device != query.device or mask.ndim != 4 or mask.shape[0] != query.shape[0]
            or mask.shape[1] not in (1, query.shape[1]) or mask.shape[2:] != (query.shape[2], query.shape[2])
            or mask.dtype not in (torch.bfloat16,torch.float32)
            or mask.dtype == torch.float32 and (mask.shape[0] != 1 or mask.shape[1] != 1)
            or gqa_mode == 'mha' and query.shape[1] != key.shape[1]):
        raise ValueError('module SDK forward requires actual full B1 BF16 or batched BF16 heads and observed explicit-mask/GQA spelling')
    if gqa_mode == 'repeat_kv':
        group = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(group, dim=1)
        value = value.repeat_interleave(group, dim=1)
    return query,key,value,mask


@torch.no_grad()
def module_sdk_attention_forward(query, key, value, mask, *, gqa_mode, scale, loss_forward_contract="sdk_explicit_mask"):
    operands = module_sdk_attention_inputs(query,key,value,mask,gqa_mode=gqa_mode)
    if query.device.type != 'xla':
        raise ValueError('SDK module loss forward is XLA-only; no CPU fallback')
    if loss_forward_contract == "compiled_tt_split_root_scale":
        # Preserve the source expression. The pinned TT compiler owns the FP32
        # split-root fusion and the precise fully-masked-row result.
        query, key, value, mask = operands
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=scale)
    if loss_forward_contract != "sdk_explicit_mask":
        raise ValueError("unrepresented explicit-mask SDPA loss forward contract")
    import tt_torch.custom_ops  # Register the direct, already qualified SDK call.
    # The pinned Torch dispatcher accepts the default float only by omission.
    if scale is None:
        return torch.ops.tt.scaled_dot_product_attention(*operands,False)
    return torch.ops.tt.scaled_dot_product_attention(*operands,False,scale)

"""Bounded typed additive causal mask + actual maximum-floor derivative.

This is an arithmetic owner, not proof of a decoder's external mask producer.
No public admission is enabled merely by constructing this component. Adding
zero/finite-min then maximum is NOT replaced by Boolean overwrite. In particular
the maximum derivative is half at equality and preserves unmasked signed zeros
according to the actual addition, not the previous score's sign.
"""
import torch

from .dense_eager_mask import DenseEagerMaskContract


class DenseAdditiveMaskOwner:
    def __init__(self, contract, *, score_dtype):
        if (not isinstance(contract,DenseEagerMaskContract)
                or contract.score_mask_operation != 'additive_maximum'
                or contract.mask_dtype != score_dtype
                or score_dtype not in (torch.bfloat16,torch.float32)
                or contract.mask_fill != torch.finfo(score_dtype).min
                or contract.clamp_min != contract.mask_fill):
            raise ValueError('additive eager mask requires its actual typed finite-min addition/maximum contract')
        self.contract,self.score_dtype=contract,score_dtype

    def _add(self, scores, allowed, destinations):
        if (scores.ndim!=2 or scores.dtype!=self.score_dtype
                or allowed.dtype!=torch.bool or allowed.device.type!='cpu'
                or tuple(allowed.shape)!=tuple(scores.shape)):
            raise ValueError('additive mask differs from its bounded score geometry/dtype')
        # Only a frozen geometry constant is constructed on host. Evolving
        # scores/derivatives never move to host for this operation.
        mask=torch.zeros(tuple(scores.shape),dtype=self.score_dtype).masked_fill(
            ~allowed,self.contract.mask_fill).to(scores.device)
        if scores.device.type=='xla' and self.score_dtype==torch.bfloat16:
            if destinations is None or destinations.device!=scores.device:
                raise ValueError('native additive BF16 mask requires shared device destinations')
            from tt_finetune.kernels.tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
            return build_tt_lang_exact_residual_add(rows=scores.shape[0],columns=scores.shape[1])(
                scores,mask,destinations.buffer('eager.mask.add',tuple(scores.shape)))
        return scores+mask

    def forward(self,scores,allowed,*,destinations=None):
        masked=self._add(scores,allowed,destinations)
        floor=torch.tensor(self.contract.clamp_min,dtype=masked.dtype,device=masked.device)
        return torch.maximum(masked,floor)

    def backward(self,gradient,scores,allowed,*,destinations=None):
        if gradient.dtype!=scores.dtype or gradient.shape!=scores.shape:
            raise ValueError('additive mask backward must cross back to its score dtype first')
        masked=self._add(scores,allowed,destinations)
        floor=torch.tensor(self.contract.clamp_min,dtype=masked.dtype,device=masked.device)
        # This is maximum(x,floor), not clamp_min(x,floor): equality receives
        # grad/2. NaN comparison behavior follows ATen maximum backward.
        gradient=torch.where(masked==floor,gradient/2,gradient)
        return gradient.masked_fill(masked<floor,0)

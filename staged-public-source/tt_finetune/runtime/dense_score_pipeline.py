"""Explicit bounded post-QK score phases; construction is NOT admission proof.

An additive mask before division is not interchangeable with one after it.
Each scalar phase keeps its actual operation and dtype, including in backward.
This component starts AFTER the QK product: it does not represent baddbmm's
epilogue, ALiBi, rotary, probability rounding or an external mask producer.
The bounded eager owner uses it only for an independently observed additive-only
consumer with explicit phase placement. That integration is not, by itself,
silicon numerical or whole-model qualification. Frozen masks alone are built on
the host; existing Boolean and add/maximum owners keep their historical paths.
"""
from dataclasses import dataclass
import math

import torch

from .dense_additive_mask import DenseAdditiveMaskOwner
from .dense_eager_mask import DenseEagerMaskContract
from .dense_observed_additive_mask import DenseObservedAdditiveMaskContract


@dataclass(frozen=True)
class DenseScoreScalarPhase:
    operation: str
    scalar: float
    dtype: torch.dtype

    def __post_init__(self):
        if (self.operation not in ('mul','div') or isinstance(self.scalar,bool)
                or not isinstance(self.scalar,(int,float))
                or not math.isfinite(self.scalar) or self.scalar<=0
                or self.dtype not in (torch.bfloat16,torch.float32)):
            raise ValueError('score phase requires its actual typed positive mul/div scalar')

    def apply(self,value):
        if value.dtype!=self.dtype:
            raise ValueError('score scalar phase cannot silently change operand dtype')
        return (value*self.scalar if self.operation=='mul' else value/self.scalar).to(self.dtype)


class DenseOrderedScorePipeline:
    """One typed additive mask at an explicit scalar-phase boundary.

    The caller supplies already validated geometry and a static causal/local band.
    Construction/CPU bit controls are NOT proof of an actual decoder consumer or
    native numerical acceptance. Boolean-where and unknown arithmetic fail closed.
    """
    def __init__(self,mask_contract,*,score_dtype,scalar_phases,mask_after_phase):
        if (not isinstance(mask_contract,DenseEagerMaskContract)
                or mask_contract.score_mask_operation not in ('additive','additive_maximum')
                or mask_contract.mask_dtype not in (torch.bfloat16,torch.float32)
                or score_dtype not in (torch.bfloat16,torch.float32)
                or torch.promote_types(score_dtype,mask_contract.mask_dtype)!=score_dtype
                or (mask_contract.mask_fill!=torch.finfo(mask_contract.mask_dtype).min
                    and not isinstance(mask_contract,DenseObservedAdditiveMaskContract))
                or not isinstance(scalar_phases,tuple)
                or any(not isinstance(p,DenseScoreScalarPhase) or p.dtype!=score_dtype
                       for p in scalar_phases)
                or type(mask_after_phase) is not int
                or not 0<=mask_after_phase<=len(scalar_phases)):
            raise ValueError('ordered score pipeline requires typed mask, phases and explicit placement')
        if mask_contract.score_mask_operation=='additive':
            if mask_contract.clamp_min is not None:
                raise ValueError('ordinary additive mask must not acquire an invented maximum')
            self.maximum=None
        else:
            self.maximum=DenseAdditiveMaskOwner(mask_contract,score_dtype=score_dtype)
        self.mask,self.score_dtype=mask_contract,score_dtype
        self.phases,self.mask_after_phase=scalar_phases,mask_after_phase

    def _validate(self,value,allowed):
        if (value.ndim!=2 or value.dtype!=self.score_dtype
                or allowed.device.type!='cpu' or allowed.dtype!=torch.bool
                or value.shape!=allowed.shape):
            raise ValueError('score pipeline requires its bounded matrix and static host band')

    def _phases(self,value,phases,*,destinations=None,name):
        phases=tuple(phases)
        if phases and value.device.type=='xla' and value.dtype==torch.bfloat16:
            if destinations is None or destinations.device!=value.device:
                raise ValueError('BF16 score scalar phases need their native destination authority')
            # The existing proven integer IEEE/RNE owner keeps a BF16
            # boundary after EVERY phase. Ordinary lazy torch mul/div can
            # fuse/elide those boundaries (journal source016); do not reopen
            # that solved bug for a new score consumer or use query buffers.
            from tt_finetune.kernels.tt_lang_bf16_scalar_boundary import build_bf16_scalar_boundary
            owner=build_bf16_scalar_boundary(rows=value.shape[0],columns=value.shape[1],
                operations=tuple((phase.operation,phase.scalar) for phase in phases))
            # Establish the same device-data handoff as the proven query
            # caller before composing another DPS mask/scalar operation.
            return self._retire(owner(value,destinations.buffer('score_pipeline.'+name,tuple(value.shape))))
        for phase in phases:
            value=phase.apply(value)
        return value

    @staticmethod
    def _retire(value):
        if value.device.type=='xla':
            from .segmented_resident_engine import _device_data_leaves
            value,=_device_data_leaves((value,),allow_materialized_aliases=True)
        return value

    def _add(self,value,allowed,destinations):
        # Retain the actual mask dtype BEFORE mixed-dtype promotion. No
        # evolving value/gradient is copied to CPU or evaluated on the host.
        mask=torch.zeros(tuple(value.shape),dtype=self.mask.mask_dtype).masked_fill(
            ~allowed,self.mask.mask_fill).to(value.device)
        if value.device.type=='xla' and self.score_dtype==torch.bfloat16:
            if destinations is None or destinations.device!=value.device:
                raise ValueError('BF16 mask addition needs its shared native destinations')
            from tt_finetune.kernels.tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
            return build_tt_lang_exact_residual_add(rows=value.shape[0],columns=value.shape[1])(
                value,mask,destinations.buffer('score_pipeline.mask.add',tuple(value.shape)))
        return value+mask

    @torch.no_grad()
    def forward(self,value,allowed,*,destinations=None):
        self._validate(value,allowed)
        split=self.mask_after_phase
        value=self._phases(value,self.phases[:split],destinations=destinations,name='forward.before')
        value=(self._add(value,allowed,destinations) if self.maximum is None else
               self.maximum.forward(value,allowed,destinations=destinations))
        # Retire the COMPLETE result before a later backward recomputation
        # can reuse the bounded mask destination. No S*S history is retained.
        return self._retire(self._phases(value,self.phases[split:],destinations=destinations,name='forward.after'))

    @torch.no_grad()
    def backward(self,gradient,value,allowed,*,destinations=None):
        self._validate(value,allowed)
        if gradient.shape!=value.shape or gradient.dtype!=value.dtype or gradient.device!=value.device:
            raise ValueError('score derivative must return to the actual score dtype and geometry')
        split=self.mask_after_phase
        gradient=self._phases(gradient,reversed(self.phases[split:]),destinations=destinations,name='backward.after')
        if self.maximum is not None:
            gradient=self._retire(gradient)
            pre_mask=self._phases(value,self.phases[:split],destinations=destinations,name='forward.before')
            gradient=self.maximum.backward(gradient,pre_mask,allowed,destinations=destinations)
        # Addition has an identity score derivative, NOT a Boolean causal
        # overwrite derivative. Its masked softmax gradient is separate.
        return self._retire(self._phases(gradient,reversed(self.phases[:split]),destinations=destinations,name='backward.before'))

    def provenance(self):
        return dict(contract='ordered_post_qk_score_phases_v1',
            score_dtype=str(self.score_dtype),mask=self.mask.provenance(),
            scalar_phases=tuple((p.operation,p.scalar,str(p.dtype)) for p in self.phases),
            mask_after_phase=self.mask_after_phase,
            actual_consumer_observed=False,native_numerical_accepted=False)

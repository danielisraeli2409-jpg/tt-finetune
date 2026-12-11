"""Typed BF16 scalar/Boolean/softmax MHA and ordered grouped adjoints.

Separate actual stochastic and no-probability-site lifecycles; no invented
zero-probability RNG input. Existing compact flattened-MQA remains unchanged.
Unrouted component candidates: construction does not grant model acceptance.
"""
from dataclasses import replace

import torch

from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_eager_mask import DenseEagerMaskContract
from .dense_dropout import DenseDropoutController,DenseDropoutSite
from .dense_splitmix_dropout_tiles import SplitMixTileGeometry
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from .dense_two_axis_canonical_bf16_attention import CanonicalTwoAxisBF16EagerAttention
from .dense_two_axis_canonical_dropout_attention import CanonicalDropoutTwoAxisEagerAttention
from .dense_two_axis_canonical_grouped_attention import CanonicalGroupedTwoAxisEagerAttention
from ..kernels.tt_lang_two_axis_canonical_bf16 import CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan
from ..kernels.tt_lang_two_axis_canonical_dropout import CanonicalDropoutAttentionPlan
from ..kernels.tt_lang_two_axis_canonical_bf16_softmax import CanonicalBF16SoftmaxAttentionPlan
from ..kernels.tt_lang_two_axis_plain_bf16_softmax import PlainBF16SoftmaxAttentionPlan,build_plain_bf16_softmax


def _configure(owner,plan,contract,*,mask_contract,device,destinations,dropout_controller,stochastic):
    if not isinstance(plan,DenseEagerAttentionPlan) or not isinstance(contract,DenseAttentionExecutionContract):
        raise ValueError('BF16 softmax requires actual typed eager geometry/arithmetic')
    contract.requires_bounded_eager()
    if (plan.query_heads!=plan.kv_heads or plan.block_tokens!=32
            or any(dtype!=torch.bfloat16 for dtype in (contract.score_operand_dtype,contract.score_output_dtype,
                contract.probability_dtype,contract.softmax_input_dtype,contract.softmax_output_dtype))):
        raise NotImplementedError('BF16 softmax MHA requires actual equal heads and BF16 precision boundaries')
    if stochastic:
        if type(contract.probability_dropout) is not DenseDropoutSite or type(dropout_controller) is not DenseDropoutController:
            raise ValueError('BF16 stochastic attention requires its actual SplitMix site/controller')
    elif contract.probability_dropout is not None:
        raise ValueError('plain BF16 attention cannot erase a probability dropout site')
    if (not isinstance(mask_contract,DenseEagerMaskContract) or mask_contract.mask_after_phase is not None
            or mask_contract.mask_fill!=torch.finfo(torch.bfloat16).min or mask_contract.mask_fill!=plan.mask_fill
            or mask_contract.window!=plan.window or dict(contract.eager_mask_provenance)!=mask_contract.provenance()):
        raise NotImplementedError('BF16 softmax requires the observed finite-min score mask')
    if mask_contract.score_mask_operation=='where':
        if (mask_contract.mask_dtype not in (None,torch.bool,torch.uint8)
                or mask_contract.producer_sha256 is not None or mask_contract.clamp_min is not None):
            raise NotImplementedError('BF16 softmax requires its actual Boolean where contract')
    elif not (stochastic and mask_contract.score_mask_operation=='additive_maximum'
            and mask_contract.mask_dtype==torch.bfloat16 and mask_contract.clamp_min==mask_contract.mask_fill
            and mask_contract.table_tokens==plan.tokens
            and isinstance(mask_contract.producer_sha256,str) and len(mask_contract.producer_sha256)==64):
        raise NotImplementedError('BF16 softmax has no matching additive mask and adjoint contract')
    mask_contract.require_geometry(tokens=plan.tokens,expected_window=plan.window)
    owner.device=torch.device(device);owner.destinations=destinations
    if owner.device.type!='xla' or destinations.device!=owner.device:
        raise ValueError('BF16 softmax requires shared actual XLA destinations')
    owner.plan,owner.contract,owner.mask_contract=plan,contract,mask_contract
    owner.geometry=TwoAxisEagerPlan(1,plan.query_heads,plan.tokens,plan.dimension,
        window=plan.window,mask_fill=plan.mask_fill)
    def wrap(parent):
        return (CanonicalBF16SoftmaxAttentionPlan(CanonicalDropoutAttentionPlan(parent),contract.score_scale_operations,
                    mask_contract.score_mask_operation)
            if stochastic else PlainBF16SoftmaxAttentionPlan(parent,contract.score_scale_operations))
    owner.forward_plan=wrap(CanonicalBF16ForwardPlan(owner.geometry))
    owner.correction_plan=wrap(CanonicalBF16BackwardPlan(owner.geometry,'row_correction'))
    owner.backward_plans={phase:wrap(CanonicalBF16BackwardPlan(owner.geometry,phase)) for phase in ('dq','dkdv')}
    if stochastic:
        owner.dropout_controller=dropout_controller
        owner.splitmix_geometry=SplitMixTileGeometry((plan.query_heads*plan.tokens,plan.tokens))
    from .public_attention_memory_policy import public_attention_memory_report
    owner.public_scope_selected_at_construction=public_attention_memory_report() is not None
    owner.batch_attention_context=None
    owner.ordered_additive=False;owner.pending=None
    owner.forward_calls=owner.backward_calls=owner.rematerialization_calls=0;owner.operation_ids=set()


class _BF16SoftmaxProfile:
    def destination_specs(self):
        values=super().destination_specs();values['correction']=(self.forward_plan.statistics_shape,torch.bfloat16)
        return values

    def provenance(self):
        value=super().provenance()
        value.update(contract='canonical_BF16_scalar_where_BF16_softmax_MHA_'+('stochastic' if self.contract.probability_dropout else 'no_probability_site')+'_two_axis_v1',
            score_mask_profile='BF16_scalar_phases_Boolean_where_BF16_softmax',
            softmax_terminal='direct_BF16_PACK_NOT_FP32_softmax_plus_SFPU_cast',
            softmax_backward_probability='original_BF16_probability_NOT_unrounded_FP32',
            softmax_backward_stages='BF16_multiply_BF16_SUM_terminal_BF16_subtract_BF16_multiply_NOT_moreh_FP32',
            reverse_score_phases_after_Boolean_VJP=True,dK_dV_reduction='per_head_sequence_carry_NOT_flattened_H_times_S',
            public_scope_selected_at_construction=self.public_scope_selected_at_construction,
            public_selection_changed=self.public_scope_selected_at_construction,
            public_admission_UNCHANGED=not self.public_scope_selected_at_construction)
        return value


class CanonicalBF16SoftmaxDropoutTwoAxisAttention(_BF16SoftmaxProfile,CanonicalDropoutTwoAxisEagerAttention):
    def __init__(self,plan,contract,*,mask_contract,device,destinations,dropout_controller):
        _configure(self,plan,contract,mask_contract=mask_contract,device=device,destinations=destinations,
            dropout_controller=dropout_controller,stochastic=True)

    @property
    def correction_dtype(self):return torch.bfloat16

    def provenance(self):
        value=super().provenance()
        if self.mask_contract.score_mask_operation=='additive_maximum':
            value.pop('reverse_score_phases_after_Boolean_VJP')
            value.update(contract='canonical_BF16_scalar_finite_floor_BF16_softmax_MHA_stochastic_two_axis_v1',
                score_mask_profile='BF16_add_finite_floor_maximum_BF16_softmax',
                reverse_score_phases_after_finite_floor_VJP=True)
        return value


class CanonicalBF16SoftmaxPlainTwoAxisAttention(_BF16SoftmaxProfile,CanonicalTwoAxisBF16EagerAttention):
    def __init__(self,plan,contract,*,mask_contract,device,destinations,dropout_controller=None):
        _configure(self,plan,contract,mask_contract=mask_contract,device=device,destinations=destinations,
            dropout_controller=dropout_controller,stochastic=False)

    def _evaluate(self,q,k,v,*,prefix='',attention_context=None):
        p=self.forward_plan
        values=self._retire(q.reshape(p.vector_shape),k.reshape(p.vector_shape),v.reshape(p.vector_shape))
        if attention_context is None:
            operation=build_plain_bf16_softmax(p);extra=()
        else:
            from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
            operation=build_compact_attention_mask(CompactAttentionMaskPlan(p));extra=(attention_context,)
        targets=(self._buffer(prefix+'forward',p.vector_shape,torch.bfloat16),
            self._buffer(prefix+'maximum',p.statistics_shape,torch.float32),
            self._buffer(prefix+'inverse',p.statistics_shape,torch.float32))
        result=self._retire(*operation(*values,*targets,*extra));self._record(operation)
        return values,result

    @torch.no_grad()
    def backward(self,context,gradient):
        p=self.forward_plan
        if (self.pending is not context or len(context.saved_tensors)not in(5,6) or gradient.shape!=self.geometry.vector_shape
                or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('plain BF16 backward needs its unchanged compact checkpoint/top gradient')
        q,k,v,maximum,inverse=context.saved_tensors[:5];extra=context.saved_tensors[5:]
        if (any(t.shape!=p.vector_shape or t.dtype!=torch.bfloat16 or t.device!=self.device for t in (q,k,v))
                or any(t.shape!=p.statistics_shape or t.dtype!=torch.float32 or t.device!=self.device for t in (maximum,inverse))):
            raise ValueError('plain BF16 checkpoint changed precision/geometry')
        dy,=self._retire(gradient.reshape(p.vector_shape));common=(q,k,v,dy,maximum,inverse)
        from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
        build=lambda parent:build_compact_attention_mask(CompactAttentionMaskPlan(parent))if extra else build_plain_bf16_softmax(parent)
        operation=build(self.correction_plan)
        row,=self._retire(operation(*common,self._buffer('correction',p.statistics_shape,torch.bfloat16),*extra));self._record(operation)
        operation=build(self.backward_plans['dq'])
        dq,=self._retire(operation(*common,row,self._buffer('dq',p.vector_shape,torch.bfloat16),*extra));self._record(operation)
        operation=build(self.backward_plans['dkdv'])
        dk,dv=self._retire(*operation(*common,row,self._buffer('dk',p.vector_shape,torch.bfloat16),
            self._buffer('dv',p.vector_shape,torch.bfloat16),*extra));self._record(operation)
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return self._retire(*(t.reshape(self.geometry.vector_shape) for t in (dq,dk,dv)))


class CanonicalGroupedBF16SoftmaxTwoAxisAttention(CanonicalGroupedTwoAxisEagerAttention):
    def __init__(self,plan,contract,*,mask_contract,device,destinations,dropout_controller=None):
        if (not isinstance(plan,DenseEagerAttentionPlan) or plan.query_heads<=plan.kv_heads
                or plan.query_heads%plan.kv_heads or plan.block_tokens!=32):
            raise ValueError('BF16 softmax grouping requires actual integral query/KV heads and fixed32 tiles')
        inner=CanonicalBF16SoftmaxDropoutTwoAxisAttention if contract.probability_dropout is not None else CanonicalBF16SoftmaxPlainTwoAxisAttention
        self.inner=inner(replace(plan,kv_heads=plan.query_heads),contract,mask_contract=mask_contract,
            device=device,destinations=destinations,dropout_controller=dropout_controller)
        self.plan,self.contract,self.mask_contract=plan,contract,mask_contract
        self.device,self.destinations=self.inner.device,destinations;self.geometry=self.inner.geometry
        self.group=plan.query_heads//plan.kv_heads;self.group_reduction_calls=0

    def provenance(self):
        value=super().provenance()
        value.update(contract='canonical_grouped_BF16_scalar_where_BF16_softmax_two_axis_v1',
            dK_dV_reduction='per_head_sequence_carry_THEN_per_KV_ordered_member_sum_NOT_flattened_HS',
            repeat_and_group_reduction_unchanged=True)
        return value

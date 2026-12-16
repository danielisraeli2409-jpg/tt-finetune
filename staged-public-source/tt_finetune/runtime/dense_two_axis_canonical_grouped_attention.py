"""Canonical GQA/MQA composition with bounded score tiles and linear vectors.

Repeat K/V without rounding, then use the same typed MHA core. Reverse repeat
with the established per-KV stack(member heads).sum(0) grammar, not the SDK
raw-GQA root/one-pack contract. Expanded checkpoints are O(Hq*S*D), never
attention matrices. This is not a blanket model/physical-peak acceptance.
"""
from dataclasses import replace
import torch

from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_two_axis_canonical_eager_attention import CanonicalTwoAxisEagerAttention
from .dense_two_axis_canonical_bf16_attention import CanonicalTwoAxisBF16EagerAttention


class CanonicalGroupedTwoAxisEagerAttention(CanonicalTwoAxisEagerAttention):
    def __init__(self,plan,contract,*,mask_contract,device,destinations):
        if (not isinstance(plan,DenseEagerAttentionPlan) or plan.query_heads<=plan.kv_heads
                or plan.query_heads%plan.kv_heads or plan.block_tokens!=32):
            raise ValueError('canonical grouped core needs actual integral grouped heads and fixed32 tiles')
        inner_type=(CanonicalTwoAxisBF16EagerAttention if contract.score_operand_dtype==torch.bfloat16
            else CanonicalTwoAxisEagerAttention)
        # Same score precision/mask/phase validation as the represented MHA
        # owner. Neither the numerical family nor physical D is reinterpreted.
        self.inner=inner_type(replace(plan,kv_heads=plan.query_heads),contract,
            mask_contract=mask_contract,device=device,destinations=destinations)
        self.plan,self.contract,self.mask_contract=plan,contract,mask_contract
        self.device,self.destinations=self.inner.device,destinations
        self.geometry=self.inner.geometry
        self.group=plan.query_heads//plan.kv_heads
        self.group_reduction_calls=0

    @property
    def pending(self):return self.inner.pending

    @property
    def tensors(self):return self.inner.tensors

    @property
    def forward_calls(self):return self.inner.forward_calls

    @property
    def backward_calls(self):return self.inner.backward_calls

    @property
    def rematerialization_calls(self):return self.inner.rematerialization_calls

    @property
    def operation_ids(self):return self.inner.operation_ids

    def bind_attention_context(self,value):self.inner.bind_attention_context(value)
    def validate_attention_context(self,value):self.inner.validate_attention_context(value)

    def rebind(self,mapping):self.inner.rebind(mapping)
    def boundary_scratch_names(self):
        return (*self.inner.boundary_scratch_names(),'canonical_grouped.expanded.key','canonical_grouped.expanded.value')

    def destination_specs(self):
        p=self.plan;shape=self.geometry.vector_shape
        return dict(self.inner.destination_specs(),**{'expanded.key':(shape,self.contract.score_operand_dtype),
            'expanded.value':(shape,torch.bfloat16)})

    def _expand(self,value,role):
        from ..kernels.tt_lang_kv_repeat_words import KVRepeatWordsPlan,build_kv_repeat_words
        p=self.plan;plan=KVRepeatWordsPlan(self.geometry.batch_size,p.query_heads,p.kv_heads,p.tokens,p.dimension,str(value.dtype).split('.')[-1])
        operation=build_kv_repeat_words(plan)
        target=self.destinations.buffer('canonical_grouped.expanded.'+role,plan.output_shape,value.dtype)
        result,=self._retire(operation(value,target))
        self.inner._record(operation)
        return result

    @torch.no_grad()
    def forward(self,context,q,k,v,*,training=True):
        p=self.plan
        if self.pending is not None:raise RuntimeError('consume grouped checkpoint before reusing expansion destinations')
        if (q.shape!=self.geometry.vector_shape
                or k.shape!=(self.geometry.batch_size,p.kv_heads,p.tokens,p.dimension) or v.shape!=k.shape
                or any(t.device!=self.device for t in (q,k,v))
                or q.dtype!=self.contract.score_operand_dtype or k.dtype!=q.dtype or v.dtype!=torch.bfloat16):
            raise ValueError('canonical grouped inputs changed actual compact K/V or query ABI')
        # No multiply, cast, root-scale or CPU transport at this boundary.
        q,expanded_key,expanded_value=self._retire(q,self._expand(k,'key'),self._expand(v,'value'))
        return self.inner.forward(context,q,expanded_key,expanded_value,training=training)

    def rematerialize_output(self,context):return self.inner.rematerialize_output(context)

    def _reduce_members(self,value):
        p=self.plan
        batch=self.geometry.batch_size
        if (value.shape!=self.geometry.vector_shape or value.device!=self.device
                or value.dtype not in (torch.bfloat16,torch.float32)):
            raise ValueError('canonical grouped derivative lost actual member geometry/precision')
        if batch != 1:
            # The observed expand/reshape autograd reduces its BF16 member
            # axis over a full [B, Hkv, group, S, D] tensor. Do not split the
            # examples or widen members to the SDK promoted contract.
            members=value.reshape(batch,p.kv_heads,self.group,p.tokens,p.dimension)
            result,=self._retire(members.sum(dim=2,keepdim=True).reshape(batch,p.kv_heads,p.tokens,p.dimension))
            self.group_reduction_calls+=1
            return result
        groups=[]
        for kv in range(p.kv_heads):
            # Literal unchanged native eager reference reduction shape/order.
            # Do not flatten KV groups into the reduction or round members.
            members=[value[0,kv*self.group+head] for head in range(self.group)]
            reduced,=self._retire(torch.stack(members).sum(dim=0))
            groups.append(reduced)
        result,=self._retire(torch.stack(groups).unsqueeze(0))
        self.group_reduction_calls+=1
        return result

    @torch.no_grad()
    def backward(self,context,gradient):
        dq,dk,dv=self.inner.backward(context,gradient)
        dk=self._reduce_members(dk)
        dv=self._reduce_members(dv)
        return self._retire(dq,dk,dv)

    def workspace_provenance(self):
        from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
        p=self.plan;physical=lambda shape,dtype:tiled_interleaved_dram_bytes(shape,dtype,bank_count=8,alignment_bytes=64)
        qdtype=self.contract.score_operand_dtype
        batch=self.geometry.batch_size
        compact=(batch*p.kv_heads*p.tokens,p.dimension)
        group=(self.group*p.tokens,p.dimension)
        if batch != 1:group=(batch*p.query_heads*p.tokens,p.dimension)
        output=physical(compact,qdtype)+physical(compact,torch.bfloat16)
        # Expanded vectors are ALREADY in the inner core's checkpoint/cache
        # ledger. The additional caller-compact overlap and group/concat work
        # are linear. Serial group stacks are a MAX, not one stack per group.
        maximum_stack=max(physical(group,qdtype),physical(group,torch.bfloat16))
        value=self.inner.workspace_provenance()
        expanded=(batch*p.query_heads*p.tokens,p.dimension)
        repeats=physical(expanded,qdtype)+physical(expanded,torch.bfloat16)
        inner_phases=value['serial_cache_bytes_by_phase']
        phase_reserves=dict(forward=inner_phases['forward']+repeats+output,
            rematerialization=inner_phases['rematerialization'],
            backward=inner_phases['backward_with_possible_unreleased_explicit_replay']+max(output+maximum_stack,2*output))
        value.update(contract='canonical_grouped_two_axis_linear_composition_v1',
            query_heads=p.query_heads,kv_heads=p.kv_heads,group=self.group,
            expanded_checkpoint_already_accounted_by_inner=True,
            original_compact_KV_overlap_reserve_bytes=output,
            compact_gradient_output_bytes=output,serial_group_stack_MAX_bytes=maximum_stack,
            additional_group_work_phase_MAX_bytes=max(output+maximum_stack,2*output),
            raw_repeat_destination_reserve_bytes=repeats,repeat_checkpoint_alias_credit_bytes=0,
            group_serial_working_reserve_by_phase=phase_reserves,
            group_serial_working_reserve_MAX_bytes=max(phase_reserves.values()),
            group_and_repeat_compiler_private_peak='UNKNOWN',actual_complete_physical_peak='UNKNOWN')
        return value

    def provenance(self):
        value=self.inner.provenance()
        value.update(contract='canonical_grouped_two_axis_eager_candidate_v1',
            inner_contract=value['contract'],query_heads=self.plan.query_heads,kv_heads=self.plan.kv_heads,
            group=self.group,group_reduction=('per_KV_stack_original_member_order_sum_dim0_actual_dtype'
                if self.geometry.batch_size==1 else 'actual_batch_expand_adjoint_sum_dim2_in_original_dtype'),
            group_reduction_calls=self.group_reduction_calls,
            key_value_expansion='raw_NoC_word_repeat_before_inner_without_cast_or_scalar',
            expanded_checkpoint_shape=list(self.geometry.vector_shape),
            compact_KV_shape=[self.geometry.batch_size,self.plan.kv_heads,self.plan.tokens,self.plan.dimension],
            physical_core_workspace=self.workspace_provenance(),
            group_repeat_reduction_execution_proof_requires_separate_actual_TT_evidence=True)
        return value

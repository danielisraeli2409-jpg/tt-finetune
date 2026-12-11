"""Canonical compact MQA, fixed two-axis tiles and one H*S KV derivative.

Currently represents the independently testable BF16-score/additive,
FP32-softmax, canonical SplitMix profile ONLY. BF16 softmax, post-score scalar
and Boolean-where profiles are explicit capability gaps, not substituted.
Selected only for its observed public flattened-MQA precision/mask profile.
Component exactness is distinct from public model or lifecycle acceptance.
"""
from dataclasses import replace

import torch

from .dense_two_axis_canonical_dropout_attention import CanonicalDropoutTwoAxisEagerAttention
from ..kernels.tt_lang_two_axis_canonical_dropout import CanonicalDropoutAttentionPlan
from ..kernels.tt_lang_two_axis_canonical_flattened_mqa import CanonicalFlattenedMQAAttentionPlan
from ..kernels.tt_lang_two_axis_canonical_bf16 import CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan
from ..kernels.tt_lang_two_axis_flattened_mqa import FlattenedMQAGeometry


class CanonicalDropoutFlattenedMQATwoAxisAttention(CanonicalDropoutTwoAxisEagerAttention):
    def __init__(self,plan,contract,*,mask_contract,device,destinations,dropout_controller):
        if plan.kv_heads!=1 or contract.score_operand_dtype!=torch.bfloat16:
            raise ValueError('canonical compact flattened MQA requires one actual BF16 KV head')
        # Constructor validation only; no execution/repeated KV allocation.
        # The canonical parent must still reject unrepresented precision,
        # mask and scalar contracts. No model-name or geometry bypass.
        super().__init__(replace(plan,kv_heads=plan.query_heads),contract,mask_contract=mask_contract,
            device=device,destinations=destinations,dropout_controller=dropout_controller)
        self.plan=plan
        self.geometry=FlattenedMQAGeometry(1,plan.query_heads,plan.tokens,plan.dimension,
            window=plan.window,mask_fill=plan.mask_fill)
        wrap=lambda p:CanonicalFlattenedMQAAttentionPlan(CanonicalDropoutAttentionPlan(p))
        self.forward_plan=wrap(CanonicalBF16ForwardPlan(self.geometry))
        self.correction_plan=wrap(CanonicalBF16BackwardPlan(self.geometry,'row_correction'))
        self.backward_plans={phase:wrap(CanonicalBF16BackwardPlan(self.geometry,phase)) for phase in ('dq','dkdv')}

    @property
    def qkv_shapes(self):
        return (self.geometry.vector_shape,)+( (1,1,self.plan.tokens,self.plan.dimension),)*2

    @property
    def qkv_flat_shapes(self):return (self.forward_plan.vector_shape,)+(self.forward_plan.kv_shape,)*2

    def destination_specs(self):
        values=super().destination_specs()
        for role in ('dk','dv'):values[role]=(self.forward_plan.kv_shape,torch.bfloat16)
        return values

    def workspace_provenance(self):
        from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
        value=super().workspace_provenance();p=self.forward_plan
        physical=lambda shape,dtype:tiled_interleaved_dram_bytes(shape,dtype,bank_count=8,alignment_bytes=64)
        value.update(contract='canonical_compact_flattened_MQA_two_axis_workspace_v1',
            source_checkpoint_reserve_bytes=(physical(p.vector_shape,torch.bfloat16)+2*physical(p.kv_shape,torch.bfloat16)
                +2*physical(p.statistics_shape,torch.float32)+physical((32,32),torch.int32)),
            compact_KV_shape=list(p.kv_shape),KV_repeat_DRAM_bytes=0,
            dK_dV_reduction='ONE_head_major_H_times_S_carry_one_terminal_BF16_pack_NOT_group_sum')
        return value

    def provenance(self):
        value=super().provenance()
        value.update(contract='canonical_BF16_compact_flattened_MQA_two_axis_candidate_v1',
            compact_KV=True,KV_repeat=False,KV_group_member_sum=False,
            dK_dV_reduction='ONE_head_major_H_times_S_carry_one_terminal_BF16_pack')
        return value

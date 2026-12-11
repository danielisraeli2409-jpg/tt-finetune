"""Canonical grouped dropout via unchanged raw repeat/member-sum composition.

Component-qualified; public/model qualification remains separate. Never substitute SDK GQA's
different root/rounding adjoint. RNG indices use actual QUERY heads, not KV.
"""
from dataclasses import replace

from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_two_axis_canonical_grouped_attention import CanonicalGroupedTwoAxisEagerAttention
from .dense_two_axis_canonical_dropout_attention import CanonicalDropoutTwoAxisEagerAttention


class CanonicalGroupedDropoutTwoAxisEagerAttention(CanonicalGroupedTwoAxisEagerAttention):
    def __init__(self,plan,contract,*,mask_contract,device,destinations,dropout_controller):
        if (not isinstance(plan,DenseEagerAttentionPlan) or plan.query_heads<=plan.kv_heads
                or plan.query_heads%plan.kv_heads or plan.block_tokens!=32):
            raise ValueError('canonical grouped dropout requires actual integral heads and fixed32 tiles')
        self.inner=CanonicalDropoutTwoAxisEagerAttention(replace(plan,kv_heads=plan.query_heads),contract,
            mask_contract=mask_contract,device=device,destinations=destinations,dropout_controller=dropout_controller)
        self.plan,self.contract,self.mask_contract=plan,contract,mask_contract
        self.device,self.destinations=self.inner.device,destinations
        self.geometry=self.inner.geometry
        self.group=plan.query_heads//plan.kv_heads
        self.group_reduction_calls=0

    def provenance(self):
        value=super().provenance()
        value.update(contract='canonical_grouped_splitmix_BF16_probability_two_axis_candidate_v1',
            stochastic_consumer_shape=[self.plan.query_heads*self.plan.tokens,self.plan.tokens],
            repeat_and_group_reduction_unchanged=True,
            public_selection_changed=value['public_scope_selected_at_construction'])
        return value

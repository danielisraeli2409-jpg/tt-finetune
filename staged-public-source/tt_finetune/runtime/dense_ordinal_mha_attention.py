"""Original-TT FP32 MHA using independent one-head tiled reduction groups.

Flatten only independent (example, head) groups, never the reduction axis.
Each dK/dV reduces S queries and owns its own K/V. The ordinal input stream
still has actual [B,H,S,S] geometry and original site/microstep identity.
Existing MQA kernels and their H*S reduction contract remain unchanged.
"""
from dataclasses import dataclass

import torch

from .dense_ordinal_mqa_attention import OrdinalMQAPlan, DenseOrdinalMQAAttention
from ..kernels.tt_lang_two_axis_flattened_mqa import FlattenedMQAGeometry


@dataclass(frozen=True)
class OrdinalMHAPlan(OrdinalMQAPlan):
    def __post_init__(self):
        if any(type(n) is not int or n<=0 for n in
                (self.batch_size,self.heads,self.tokens,self.dimension)):
            raise ValueError('ordinal MHA requires actual positive integer B/H/S/D')
        super().__post_init__()

    @property
    def geometry(self):
        # MHA has B*H independent S-by-S products. One-head groups reuse the
        # exact MMA/carry/pack implementation without a cross-head K/V sum.
        return FlattenedMQAGeometry(self.batch_size*self.heads, 1,
            self.tokens, self.dimension, mask_fill=torch.finfo(torch.bfloat16).min)

    @property
    def kv_shape(self): return self.vector_shape
    @property
    def logical_shape(self):
        return self.batch_size, self.heads, self.tokens, self.dimension
    @property
    def logical_kv_shape(self): return self.logical_shape


class DenseOrdinalMHAAttention(DenseOrdinalMQAAttention):
    plan_type = OrdinalMHAPlan

    def workspace_provenance(self):
        value=super().workspace_provenance()
        value['contract']='original_ordinal_MHA_linear_state_fixed32_workspace_v1'
        return value

    def provenance(self):
        value=super().provenance()
        value.update(contract='original_ordinal_FP32_headwise_MHA_two_axis_v1',
            independent_example_head_groups=self.plan.batch_size*self.plan.heads,
            lowered_program_geometry=vars(self.plan.geometry),
            KV_reduction='one_S_reduction_per_example_per_head',
            KV_shared_between_heads=False)
        return value

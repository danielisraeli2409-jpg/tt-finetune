"""Distinct canonical compact MQA BF16 scalar/where/BF16-softmax lifecycle.

Actual semantic validation, no invented additive producer or F32 softmax.
Shared checkpoint/RNG/transport machinery does not grant model acceptance.
Selected only for the observed public flattened-MQA precision/mask profile.
Component exactness is distinct from public model or lifecycle acceptance.
"""
import torch

from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_eager_mask import DenseEagerMaskContract
from .dense_dropout import DenseDropoutController,DenseDropoutSite
from .dense_splitmix_dropout_tiles import SplitMixTileGeometry
from .dense_two_axis_canonical_flattened_mqa_attention import CanonicalDropoutFlattenedMQATwoAxisAttention
from ..kernels.tt_lang_two_axis_canonical_bf16 import CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan
from ..kernels.tt_lang_two_axis_canonical_dropout import CanonicalDropoutAttentionPlan
from ..kernels.tt_lang_two_axis_canonical_flattened_mqa import CanonicalFlattenedMQAAttentionPlan
from ..kernels.tt_lang_two_axis_canonical_bf16_softmax import CanonicalBF16SoftmaxAttentionPlan
from ..kernels.tt_lang_two_axis_flattened_mqa import FlattenedMQAGeometry


class CanonicalBF16SoftmaxFlattenedMQATwoAxisAttention(CanonicalDropoutFlattenedMQATwoAxisAttention):
    def __init__(self,plan,contract,*,mask_contract,device,destinations,dropout_controller):
        if not isinstance(plan,DenseEagerAttentionPlan) or not isinstance(contract,DenseAttentionExecutionContract):
            raise ValueError('BF16 softmax core needs actual typed eager geometry/arithmetic')
        contract.requires_bounded_eager()
        if (plan.kv_heads!=1 or plan.block_tokens!=32
                or any(value!=torch.bfloat16 for value in (contract.score_operand_dtype,
                    contract.score_output_dtype,contract.probability_dtype,contract.softmax_input_dtype,contract.softmax_output_dtype))
                or type(contract.probability_dropout) is not DenseDropoutSite
                or type(dropout_controller) is not DenseDropoutController):
            raise NotImplementedError('BF16 softmax compact core requires actual BF16 boundaries, one KV and canonical SplitMix authority')
        if (not isinstance(mask_contract,DenseEagerMaskContract)
                or mask_contract.score_mask_operation!='where' or mask_contract.mask_dtype not in (None,torch.bool,torch.uint8)
                or mask_contract.producer_sha256 is not None or mask_contract.mask_after_phase is not None
                or mask_contract.clamp_min is not None or mask_contract.mask_fill!=torch.finfo(torch.bfloat16).min
                or mask_contract.mask_fill!=plan.mask_fill or mask_contract.window!=plan.window
                or dict(contract.eager_mask_provenance)!=mask_contract.provenance()):
            raise NotImplementedError('BF16 softmax compact core requires actual Boolean finite-min mask, not an invented additive profile')
        mask_contract.require_geometry(tokens=plan.tokens,expected_window=plan.window)
        self.device=torch.device(device);self.destinations=destinations
        if self.device.type!='xla' or destinations.device!=self.device:
            raise ValueError('BF16 softmax core needs shared actual XLA destinations')
        self.plan,self.contract,self.mask_contract=plan,contract,mask_contract
        self.geometry=FlattenedMQAGeometry(1,plan.query_heads,plan.tokens,plan.dimension,
            window=plan.window,mask_fill=plan.mask_fill)
        wrap=lambda p:CanonicalBF16SoftmaxAttentionPlan(CanonicalFlattenedMQAAttentionPlan(
            CanonicalDropoutAttentionPlan(p)),contract.score_scale_operations)
        self.forward_plan=wrap(CanonicalBF16ForwardPlan(self.geometry))
        self.correction_plan=wrap(CanonicalBF16BackwardPlan(self.geometry,'row_correction'))
        self.backward_plans={phase:wrap(CanonicalBF16BackwardPlan(self.geometry,phase)) for phase in ('dq','dkdv')}
        self.dropout_controller=dropout_controller
        self.splitmix_geometry=SplitMixTileGeometry((plan.query_heads*plan.tokens,plan.tokens))
        self.ordered_additive=False
        from .public_attention_memory_policy import public_attention_memory_report
        self.public_scope_selected_at_construction=public_attention_memory_report() is not None
        self.pending=None;self.forward_calls=self.backward_calls=self.rematerialization_calls=0;self.operation_ids=set()

    @property
    def correction_dtype(self):return torch.bfloat16

    def destination_specs(self):
        values=super().destination_specs()
        values['correction']=(self.forward_plan.statistics_shape,self.correction_dtype)
        return values

    def provenance(self):
        value=super().provenance()
        value.update(contract='canonical_BF16_scalar_where_BF16_softmax_compact_MQA_two_axis_candidate_v1',
            score_mask_profile='BF16_scalar_phases_Boolean_where_BF16_softmax',
            softmax_terminal='direct_BF16_PACK_NOT_FP32_softmax_plus_SFPU_cast',
            softmax_backward_probability='original_BF16_probability_NOT_unrounded_FP32',
            softmax_backward_stages='BF16_multiply_BF16_SUM_terminal_BF16_subtract_BF16_multiply_NOT_moreh_FP32',
            reverse_score_phases_after_Boolean_VJP=True)
        return value

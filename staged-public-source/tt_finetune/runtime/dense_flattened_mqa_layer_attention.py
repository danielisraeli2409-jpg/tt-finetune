"""Distinct bridge for the ACTUALLY observed flattened-MQA consumer.

Not selected from a model name, MQA label or head count alone. Existing eager,
grouped/Flash/Qwen bridges remain unchanged. Numerical/public qualification is
pending even when construction and CPU diagnostics succeed.
"""
import torch

from .dense_eager_layer_attention import DenseEagerLayerAttention
from .dense_eager_attention import DenseEagerAttentionPlan, dense_eager_block_tokens
from .dense_eager_mask import DenseEagerMaskContract
from .dense_partial_qkv_observation import PartialQKVObservation


class DenseFlattenedMQALayerAttention(DenseEagerLayerAttention):
    def __init__(self, *, observation, tokens, contract, mask_contract, device, destinations,
                 dropout_controller=None):
        if (not isinstance(observation,PartialQKVObservation) or observation.layout is None
                or observation.consumer_kind!='eager' or observation.score_geometry!='flattened_mqa'
                or observation.layout.kv_heads!=1):
            raise ValueError('flattened MQA bridge requires the actual tagged Q/K/PV consumer proof')
        contract.requires_bounded_eager()
        layout=observation.layout
        self.device=torch.device(device)
        if (not isinstance(mask_contract,DenseEagerMaskContract) or layout.head_dimension%32
                or self.device.type not in ('cpu','xla') or destinations.device!=self.device
                or getattr(contract,'key_scale_operations',())
                or any(value!=torch.bfloat16 for value in (contract.score_operand_dtype,
                    contract.score_output_dtype,contract.probability_dtype))):
            raise ValueError('flattened MQA bridge requires represented BF16 unrotated mask/operand boundaries')
        mask_contract.require_geometry(tokens=tokens,expected_window=mask_contract.window)
        self.contract,self.mask_contract,self.observation=contract,mask_contract,observation
        self.destinations=destinations
        from .public_attention_memory_policy import public_attention_memory_report
        canonical_two_axis=self.device.type=='xla' and public_attention_memory_report() is not None
        plan_type=DenseEagerAttentionPlan
        if canonical_two_axis:
            from .dense_two_axis_canonical_eager_attention import CanonicalTwoAxisEagerPlan
            plan_type=CanonicalTwoAxisEagerPlan
        self.plan=plan_type(tokens,layout.query_heads,layout.kv_heads,layout.head_dimension,
            block_tokens=32 if canonical_two_axis else dense_eager_block_tokens(tokens),
            window=mask_contract.window,mask_fill=mask_contract.mask_fill)
        dropout={}
        if contract.probability_dropout is not None:
            from .dense_dropout import DenseDropoutOwner,DenseDropoutController
            if not isinstance(dropout_controller,DenseDropoutController):
                raise ValueError('flattened probability dropout requires its actual shared step authority')
            dropout=dict(dropout_owner=DenseDropoutOwner(contract.probability_dropout,device=device,destinations=destinations),
                         dropout_controller=dropout_controller)
        from .dense_flattened_mqa_attention import DenseBoundedFlattenedMQAAttention,DenseNativeBoundedFlattenedMQAAttention
        if canonical_two_axis:
            from .dense_two_axis_canonical_flattened_mqa_attention import CanonicalDropoutFlattenedMQATwoAxisAttention
            from .dense_two_axis_canonical_bf16_softmax_attention import CanonicalBF16SoftmaxFlattenedMQATwoAxisAttention
            owner=(CanonicalBF16SoftmaxFlattenedMQATwoAxisAttention
                if contract.softmax_output_dtype==torch.bfloat16 else CanonicalDropoutFlattenedMQATwoAxisAttention)
            # Each typed owner validates the actual scalar, mask, softmax
            # and immutable RNG contract. Unrepresented profiles fail closed;
            # never substitute grouped-head sums or a query-only owner.
            self.owner=owner(self.plan,contract,mask_contract=mask_contract,
                device=device,destinations=destinations,dropout_controller=dropout_controller)
        else:
            owner=DenseNativeBoundedFlattenedMQAAttention if self.device.type=='xla' else DenseBoundedFlattenedMQAAttention
            self.owner=owner(self.plan,contract,mask_contract=mask_contract,
                **(dict(device=device,destinations=destinations) if self.device.type=='xla' else {}),**dropout)
        self.native_qualified=False

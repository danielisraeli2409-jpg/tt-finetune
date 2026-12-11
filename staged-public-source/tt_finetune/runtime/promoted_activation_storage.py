"""Source-only checkpoints for the actual stateless FP32 activation program.

Recompute the existing forward verbatim before its existing adjoint. Do not
replace derivatives, operator order, constants, eager leaves or RNG owners.
The selected plan type captures storage policy before any forward execution.
"""
import os

from .public_training_memory_policy import selected_training_storage

import torch

from .dense_activation_expression import DenseActivationExpressionCheckpoint
from .dense_promoted_activation_expression import PromotedActivationExpression

ENV='TT_FINETUNE_PROMOTED_ACTIVATION_STORAGE'
SOURCE_REPLAY='recompute_from_source_v1'


def selected_source_replay():
    value=selected_training_storage(ENV,'').strip()
    if value in ('','legacy'):
        return False
    if value!=SOURCE_REPLAY:
        raise ValueError('unknown promoted activation checkpoint storage policy: '+value)
    return True


class SourceOnlyActivationCheckpoint(DenseActivationExpressionCheckpoint):
    """Same immutable source/plan authority; no retained forward intermediates."""


class SourceReplayPromotedActivation(PromotedActivationExpression):
    checkpoint_storage_contract=SOURCE_REPLAY

    def checkpoint_storage_provenance(self):
        return dict(contract=SOURCE_REPLAY,math_plan_sha256=self.sha256,
            actual_plan_class=type(self).__module__+'.'+type(self).__name__,
            retained_forward_tensor_indices=[0],
            backward_required_forward_indices=sorted(set(self.saved_indices)|{0}),
            original_forward_and_backward_methods_reused=True,
            original_per_node_dtype_and_materialized_leaf_boundaries_preserved=True,
            no_model_callable_autograd_or_RNG_replay=True,
            native_or_model_memory_or_numerical_accepted=False)

    @staticmethod
    def _require_literal_owner(destinations):
        if destinations is not None and getattr(destinations,'compiled_expression_profile',None) is not None:
            raise ValueError('source-only FP32 activation checkpoint needs its actual literal owner, not another compiled profile')

    @torch.no_grad()
    def forward(self,source,*,destinations=None):
        self._require_literal_owner(destinations)
        # Execute the SAME old forward, including every explicit device leaf.
        # Only its returned checkpoint lifetime changes; the output is untouched.
        output,full=super().forward(source,destinations=destinations)
        checkpoint=SourceOnlyActivationCheckpoint(full.plan_sha256,full.source,(),full.destinations)
        return output,checkpoint

    @torch.no_grad()
    def backward(self,checkpoint,gradient):
        if (type(checkpoint) is not SourceOnlyActivationCheckpoint
                or checkpoint.plan_sha256!=self.sha256 or checkpoint.saved!=()
                or not isinstance(checkpoint.source,torch.Tensor)
                or not isinstance(gradient,torch.Tensor)
                or checkpoint.source.dtype!=torch.float32 or checkpoint.source.ndim!=2
                or gradient.shape!=checkpoint.source.shape or gradient.dtype!=checkpoint.source.dtype
                or gradient.device!=checkpoint.source.device):
            raise ValueError('source-only activation derivative requires its unchanged FP32 checkpoint and gradient')
        self._require_literal_owner(checkpoint.destinations)
        output,full=super().forward(checkpoint.source,destinations=checkpoint.destinations)
        # The original forward output may not be a backward-saved value. Do not
        # retain an extra matrix solely because rematerialization returned it.
        del output
        return super().backward(full,gradient)


def bind_selected_activation_storage(plan):
    if not selected_source_replay():
        return plan
    if type(plan) is not PromotedActivationExpression:
        raise ValueError('source-only activation storage requires the actual observed literal FP32 plan')
    if any(node.dtype!=torch.float32 for node in (*plan.forward_nodes,*plan.backward_nodes)):
        raise ValueError('source-only activation storage cannot change an observed precision boundary')
    return SourceReplayPromotedActivation(plan.forward_nodes,plan.backward_nodes,
        plan.forward_output,plan.backward_output,plan.saved_indices,plan.sha256)


def activation_storage_provenance(plan):
    if type(plan) is SourceReplayPromotedActivation:
        return plan.checkpoint_storage_provenance()
    return None

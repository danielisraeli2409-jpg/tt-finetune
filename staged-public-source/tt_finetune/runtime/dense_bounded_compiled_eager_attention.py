"""Explicit bounded compiled-eager candidate; not blanket memory acceptance.

Preserve the established affine replay's owner ABI without invoking the legacy
constructor (which allocates a full square mask). The selector is temporary
qualification scope, not a silent alternative numerical implementation.
"""
import os

import torch

from .dense_batched_recompute_attention import (
    BatchedRecomputeAttentionPlan,BoundedBatchedEagerAttention)
from .dense_compiled_eager_attention import DenseCompiledEagerLayerAttention
from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_eager_mask import DenseEagerMaskContract


POLICY_ENV='TT_FINETUNE_COMPILED_EAGER_MEMORY_POLICY'
CANDIDATE_POLICY='bounded_recompute_candidate'
TWO_AXIS_CANDIDATE_POLICY='two_axis_recompute_candidate'
NATIVE_LOOP_CANDIDATE_POLICY='two_axis_native_loop_candidate'


def compiled_eager_attention_owner_class():
    """Fail closed on unknown requests; legacy behavior stays byte-unchanged."""
    requested=os.environ.get(POLICY_ENV,'legacy')
    if requested=='legacy':return DenseCompiledEagerLayerAttention
    if requested==CANDIDATE_POLICY:return DenseBoundedCompiledEagerAttention
    if requested==TWO_AXIS_CANDIDATE_POLICY:
        from .dense_two_axis_compiled_eager_attention import DenseTwoAxisCompiledEagerAttention
        return DenseTwoAxisCompiledEagerAttention
    if requested==NATIVE_LOOP_CANDIDATE_POLICY:
        from .dense_two_axis_native_loop_attention import DenseNativeLoopCompiledEagerAttention
        return DenseNativeLoopCompiledEagerAttention
    raise ValueError('unknown compiled-eager attention memory policy')


class DenseBoundedCompiledEagerAttention(DenseCompiledEagerLayerAttention):
    def __init__(self,*,query_heads,kv_heads,dimension,tokens,contract,mask_contract,
                 device,destinations,batch_size=1):
        # Deliberately do NOT call the quadratic legacy constructor.
        if (not isinstance(mask_contract,DenseEagerMaskContract)
                or mask_contract.score_mask_operation!='where'
                or mask_contract.producer_sha256 is not None
                or mask_contract.mask_after_phase is not None
                or mask_contract.mask_dtype not in (None,torch.bool,torch.uint8)
                or type(query_heads) is not int or query_heads!=kv_heads
                or type(dimension) is not int or dimension<=0 or dimension%32):
            raise NotImplementedError('bounded compiled eager needs observed Boolean causal/local MHA semantics')
        mask_contract.require_geometry(tokens=tokens,expected_window=mask_contract.window)
        contract.requires_bounded_eager()
        self.contract,self.mask_contract=contract,mask_contract
        self.device,self.destinations=torch.device(device),destinations
        self.batch_size=batch_size
        bounded=BatchedRecomputeAttentionPlan(batch_size,query_heads,tokens,dimension,
            window=mask_contract.window,mask_fill=mask_contract.mask_fill)
        self.plan=DenseEagerAttentionPlan(tokens,query_heads,kv_heads,dimension,
            block_tokens=bounded.query_rows,window=mask_contract.window,mask_fill=mask_contract.mask_fill)
        self.owner=BoundedBatchedEagerAttention(bounded,contract,device=device,destinations=destinations,
            mask_contract=mask_contract)

    @property
    def tensors(self):
        keys=self.owner.position_keys
        return () if keys is None else (keys,)

    def rebind(self,mapping):
        # DenseOrdinaryLayer.rebind retires saved_tensors on the SAME context
        # object separately. A live checkpoint is normal at this boundary;
        # retaining its identity is essential to the backward ownership check.
        if self.owner.position_keys is not None:
            self.owner.position_keys=mapping[id(self.owner.position_keys)]

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        return self.owner.forward(context,query,key,value,scale)

    @torch.no_grad()
    def backward(self,context,gradient):
        return self.owner.backward(context,gradient)

    def provenance(self):
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,
            execution_contract=self.contract.provenance(),physical_plan=vars(self.plan).copy(),
            observed_mask=self.mask_contract.provenance(),
            saved_forward_contract='compact_FP32_Q_K_BF16_V_recompute_no_probability_checkpoint',
            configured_memory_policy=CANDIDATE_POLICY,bounded_attention=self.owner.provenance(),
            scope='explicit_candidate_NOT_accepted_model_or_universal_memory_architecture')

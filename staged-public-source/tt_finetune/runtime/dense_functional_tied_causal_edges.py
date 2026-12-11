"""Actual functional tied output authority around unchanged native causal edges.

No fake head, copied parameters or new loss/norm arithmetic. Each ACTUAL physical
bucket has its own observed outer contract; different loss spelling fails closed.
"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .dense_functional_tied_output import DenseFunctionalTiedOutputContract


def validate_functional_output_contracts(canonical,contracts,*,ignored_index=-100,batch_size=None):
    values=(contracts,) if isinstance(contracts,DenseFunctionalTiedOutputContract) else contracts
    if (not isinstance(values,tuple) or not values
            or any(type(value) is not DenseFunctionalTiedOutputContract for value in values)
            or len({value.physical_tokens for value in values})!=len(values)
            or len({value.batch_size for value in values})!=1):
        raise ValueError('functional causal edges need distinct actual physical output contracts')
    head,embedding=canonical.lm_head_weight,canonical.embedding_weight
    if (canonical.mapping.functional_tied_head_source_sha256 is None or canonical.lm_head_bias is not None
            or canonical.mapping.lm_head_path!=canonical.mapping.embedding_path
            or head.dtype!=torch.bfloat16 or head.requires_grad or head.shape!=embedding.shape
            or head.untyped_storage()._cdata!=embedding.untyped_storage()._cdata
            or head.storage_offset()!=embedding.storage_offset() or head.stride()!=embedding.stride()):
        raise ValueError('functional output must bind the actual frozen zero-copy tied embedding operand')
    for value in values:
        if ((value.hidden_features,value.vocabulary_size)!=(canonical.architecture.hidden_size,head.shape[0])
                or value.embedding_path!=canonical.mapping.embedding_path
                or value.caller_sha256!=canonical.mapping.functional_tied_head_source_sha256
                or value.ignored_index!=ignored_index
                or batch_size is not None and value.batch_size!=batch_size):
            raise ValueError('functional output authority differs from the actual mapped caller/head/loss')
    return values


@dataclass(frozen=True)
class DenseFunctionalTiedHostEdges:
    base: object
    contracts: tuple

    def __getattr__(self,name):
        return getattr(self.base,name)

    def to(self,device):
        return DenseFunctionalTiedDeviceEdges(self.base.to(device),self.contracts)


@dataclass(frozen=True)
class DenseFunctionalTiedDeviceEdges:
    base: object
    contracts: tuple

    def __getattr__(self,name):
        return getattr(self.base,name)

    def _check(self,hidden):
        batch=getattr(self.contracts[0],'batch_size',1)
        if (hidden.ndim!=3 or hidden.shape[0]!=batch or hidden.dtype!=torch.bfloat16
                or hidden.device!=self.base.lm_head_weight.device
                or hidden.shape[-1]!=self.contracts[0].hidden_features
                or hidden.shape[1] not in {value.physical_tokens for value in self.contracts}):
            raise ValueError('functional output requires its observed actual B1 physical bucket' if batch==1
                             else 'functional output requires its observed actual batch/physical bucket')

    def project_logits(self,hidden):
        self._check(hidden)
        return F.linear(self.base.final_norm(hidden),self.base.lm_head_weight)

    def loss_and_top_gradient(self,final_hidden,labels,*,loss_contract='public_logits',
                             backward_hidden=None,compiled_backward_math=False, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        self._check(final_hidden)
        if backward_hidden is not None or compiled_backward_math:
            from .dense_module_compiled_replay import DenseModuleCompiledReplay
            owner=getattr(self.base,'compiled_replay_binding',{}).get('owner')
            if (loss_contract!='public_logits' or backward_hidden is None or not compiled_backward_math
                    or not isinstance(owner,DenseModuleCompiledReplay)):
                raise ValueError('functional replay requires its actual explicit compiled module engine')
            self._check(backward_hidden)
            return self.base.loss_and_top_gradient(final_hidden,labels,loss_contract=loss_contract,
                backward_hidden=backward_hidden,compiled_backward_math=True, **loss_divisor_options(loss_divisor))
        if loss_contract!='public_logits':
            raise ValueError('functional tied output only owns actual unrecomputed BF16 shifted public loss')
        return self.base.loss_and_top_gradient(final_hidden,labels,loss_contract=loss_contract, **loss_divisor_options(loss_divisor))

    def allocate_native_workspace(self,*args,**kwargs):
        raise NotImplementedError('functional tied output has no qualified bounded-logit/replay owner')

    native_bounded_loss_and_top_gradient=allocate_native_workspace
    streamed_loss_and_top_gradient=allocate_native_workspace

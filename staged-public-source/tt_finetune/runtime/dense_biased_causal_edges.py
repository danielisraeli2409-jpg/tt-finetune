"""Observed frozen biased vocabulary projection; separate from Qwen edges.

The actual standard Linear owns its bias epilogue before BF16 output rounding.
The outer causal caller may cast that result to FP32 before public CE. Neither
the bias nor this output cast can be discarded. Decoder/projection stubs only
observe frozen semantics; all evolving loss/top-gradient arithmetic is device
local. This is not bounded-logit, replay, lifecycle or numerical acceptance.
"""
from dataclasses import dataclass
import hashlib
import inspect

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules


def _sha(value):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class DenseBiasedOutputContract:
    hidden_features: int
    vocabulary_size: int
    output_dtype: torch.dtype
    bias_sha256: str
    caller_sha256: str

    def provenance(self):
        return dict(contract='observed_frozen_linear_bias_bf16_then_output_cast_v1',
            hidden_features=self.hidden_features,vocabulary_size=self.vocabulary_size,
            projection_dtype='torch.bfloat16',output_dtype=str(self.output_dtype),
            bias_sha256=self.bias_sha256,caller_sha256=self.caller_sha256,
            native_numerical_accepted=False,bounded_logits_accepted=False)


class _OutputFlow(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.values={}
        self.retained=[]

    def tag(self,value):
        self.values[id(value)]=value
        self.retained.append(value)
        return value

    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        tagged=[value for value in args if isinstance(value,torch.Tensor) and id(value) in self.values]
        if tagged and str(function) not in ('aten._to_copy.default','aten.clone.default','aten.alias.default','aten.detach.default'):
            raise ValueError('biased output caller contains unrepresented post-projection arithmetic')
        result=function(*args,**(kwargs or {}))
        if tagged:
            if (not isinstance(result,torch.Tensor) or result.shape!=tagged[0].shape
                    or result.dtype not in (torch.bfloat16,torch.float32)):
                raise ValueError('biased output caller changes projection geometry or dtype')
            self.tag(result)
        return result


class _Head(nn.Module):
    def __init__(self,flow,canonical):
        super().__init__()
        self.flow,self.canonical=flow,canonical
        self.called=False

    def forward(self,value):
        if self.called or value.shape!=(1,2,self.canonical.architecture.hidden_size) or value.dtype!=torch.bfloat16:
            raise ValueError('biased vocabulary head requires one actual B1 BF16 hidden caller')
        self.called=True
        result=torch.arange(self.canonical.lm_head_weight.shape[0],dtype=torch.float32).remainder(17).bfloat16()
        return self.flow.tag(result.reshape(1,1,-1).expand(1,2,-1).contiguous())


class _Block(nn.Module):
    def __init__(self,model,mapping,*,dropout_namespace=None):
        super().__init__()
        from .dense_block_observation import _build_dense_block_probe
        self.view,self.trace,self.dropout=_build_dense_block_probe(model,mapping,
            dropout_namespace=dropout_namespace)

    def forward(self,*args,**kwargs):
        values=inspect.signature(self.view.forward).bind_partial(*args,**kwargs).arguments
        source=values.get('hidden_states')
        if not isinstance(source,torch.Tensor) or source.shape[-2]!=2:
            raise ValueError('biased output structural block changed token geometry')
        self.trace.tags.clear()
        self.trace.retained.clear()
        self.trace.tagged(source,('input',))
        with self.trace,self.dropout:
            return self.view(*args,**kwargs)


def observe_dense_biased_output(model,canonical,*,dropout_namespace=None):
    """Actual outer caller, no full vocabulary GEMM or decoder computation.

    The public caller supplies a namespace only after owning actual training
    dropout. Structural stubs must observe those consumers too, rather than
    reject them or switch the model to evaluation. No masks/math/RNG contract
    are changed here; default observation remains closed to unowned dropout.
    """
    head=model.get_output_embeddings()
    bias=canonical.lm_head_bias
    if (bias is None or not isinstance(head,nn.Linear)
            or getattr(head.forward,'__func__',None) is not nn.Linear.forward
            or bias.device.type!='cpu' or bias.dtype!=torch.bfloat16 or bias.requires_grad
            or bias.shape!=(canonical.lm_head_weight.shape[0],)
            or head.weight.data_ptr()!=canonical.lm_head_weight.data_ptr()
            or head.bias is None or head.bias.data_ptr()!=bias.data_ptr()):
        raise ValueError('biased output requires the actual frozen standard Linear/bias geometry')
    view=_isolated_modules(model)
    view.train()
    for mapping in canonical.mapping.layers:
        parent,_,name=mapping.path.rpartition('.')
        namespace=None if dropout_namespace is None else f'{dropout_namespace}.output.layer.{mapping.index}'
        view.get_submodule(parent)._modules[name]=_Block(model,mapping,dropout_namespace=namespace)
    flow=_OutputFlow()
    stub=_Head(flow,canonical)
    parent,_,name=canonical.mapping.lm_head_path.rpartition('.')
    view.get_submodule(parent)._modules[name]=stub
    ids=torch.arange(2).reshape(1,2)%canonical.embedding_weight.shape[0]
    with torch.random.fork_rng(devices=[]),torch.no_grad(),flow:
        result=view(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
    logits=getattr(result,'logits',None)
    if (not stub.called or not isinstance(logits,torch.Tensor) or id(logits) not in flow.values
            or logits.shape!=(1,2,canonical.lm_head_weight.shape[0])):
        raise ValueError('actual biased output caller did not return the observed head lineage')
    function=inspect.unwrap(getattr(model.get_base_model().forward,'__func__',model.get_base_model().forward)
        if hasattr(model,'get_base_model') else getattr(model.forward,'__func__',model.forward))
    caller_sha=hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
    return DenseBiasedOutputContract(canonical.architecture.hidden_size,canonical.lm_head_weight.shape[0],
        logits.dtype,_sha(bias),caller_sha)


@dataclass(frozen=True)
class DenseBiasedHostEdges:
    base: object
    bias: torch.Tensor
    contract: DenseBiasedOutputContract

    def __getattr__(self,name):
        return getattr(self.base,name)

    def to(self,device):
        from .segmented_resident_engine import stream_initialized_input

        base = self.base.to(device)
        bias = stream_initialized_input("dense.causal_head_bias", self.bias, device)
        return DenseBiasedDeviceEdges(base,bias,self.contract)


@dataclass(frozen=True)
class DenseBiasedDeviceEdges:
    base: object
    bias: torch.Tensor
    contract: DenseBiasedOutputContract

    def __getattr__(self,name):
        return getattr(self.base,name)

    def project_logits(self,hidden):
        select=getattr(self.base,'_select_biased_head',None)
        if select is not None:
            coupled=select(hidden)
            if coupled is not None:
                return coupled(hidden).to(self.contract.output_dtype)
        return F.linear(self.base.final_norm(hidden),self.base.lm_head_weight,self.bias).to(self.contract.output_dtype)

    def loss_and_top_gradient(self,final_hidden,labels,*,loss_contract='hf_float32',
                              backward_hidden=None,compiled_backward_math=False, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        if loss_contract not in ('hf_float32','public_logits') or backward_hidden is not None or compiled_backward_math:
            raise ValueError('biased output does not own unknown loss or compiled/recomputed head replay')
        if (final_hidden.shape[-1]!=self.contract.hidden_features or labels.shape!=final_hidden.shape[:-1]
                or final_hidden.dtype!=torch.bfloat16 or self.bias.device!=final_hidden.device):
            raise ValueError('biased output hidden/label geometry differs from its actual frozen contract')
        hidden=final_hidden.detach().requires_grad_(True)
        # Standard Linear epilogue, NOT a rounded BF16 mm followed by bias add.
        logits=self.project_logits(hidden)
        if loss_contract=='public_logits':
            loss_logits=logits[...,:-1,:].contiguous().reshape(-1,self.vocabulary_size)
            shifted=labels[...,1:].contiguous().reshape(-1)
        else:
            loss_logits=logits.float().reshape(-1,self.vocabulary_size)
            shifted=F.pad(labels,(0,1),value=self.ignored_index)[...,1:].contiguous().reshape(-1)
        loss=F.cross_entropy(loss_logits,shifted,ignore_index=self.ignored_index,reduction='mean')
        gradient,=torch.autograd.grad(loss_for_backward(loss, loss_divisor),hidden)
        return loss,gradient

    def allocate_native_workspace(self,*args,**kwargs):
        raise ValueError('biased vocabulary head has no qualified bounded custom-logit owner')

    native_bounded_loss_and_top_gradient=allocate_native_workspace
    streamed_loss_and_top_gradient=allocate_native_workspace

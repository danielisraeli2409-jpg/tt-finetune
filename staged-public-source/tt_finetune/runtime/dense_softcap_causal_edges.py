"""Actual outer BF16 logit softcap and input-only adjoint (experimental).

The isolated decoder is a structural stub: this observes ONLY the actual outer
post-head caller, not decoder, norm, mask, loss or native numerical acceptance.
The existing causal loss spelling is retained behind a distinct opt-in edge.
No public admission, backend switch or bounded-logit/replay claim is made here.
"""
from dataclasses import dataclass, field
import hashlib
import inspect
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from transformers.modeling_outputs import BaseModelOutputWithPast

from .dense_activation_expression import DenseActivationExpression, observe_dense_activation_expression
from .dense_input_edges import _isolated_modules
from .dense_projection import DenseDestinations
from .dense_softcap_attention import _ScoreSteps, _require_steps


@dataclass(frozen=True)
class DenseSoftcapOutputContract:
    hidden_features: int
    vocabulary_size: int
    steps: tuple
    expression: DenseActivationExpression
    caller_sha256: str

    def __post_init__(self):
        _require_steps(self.steps)
        if (self.hidden_features<=0 or self.vocabulary_size<=0
                or len(self.steps)!=3 or self.steps[0][0]!='div'
                or not isinstance(self.expression,DenseActivationExpression)
                or self.expression!=observe_dense_activation_expression(_ScoreSteps(self.steps))
                or not isinstance(self.caller_sha256,str) or len(self.caller_sha256)!=64):
            raise ValueError('logit softcap needs its actual BF16 div/tanh/mul caller and operator adjoint')

    def provenance(self):
        return dict(contract='actual_outer_bf16_logit_softcap_v1',hidden_features=self.hidden_features,
            vocabulary_size=self.vocabulary_size,steps=tuple((op,value,str(dtype)) for op,value,dtype in self.steps),
            expression=self.expression.provenance(),caller_sha256=self.caller_sha256,
            decoder_execution_observed=False,outer_cpu_input_adjoint_observed=True,
            native_numerical_accepted=False,bounded_logits_accepted=False)


class _LogitPrefix(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.values,self.retained,self.steps=set(),[],[]

    def tag(self,value):
        self.values.add(id(value))
        self.retained.append(value)
        return value

    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        tagged=[value for value in args if isinstance(value,torch.Tensor) and id(value) in self.values]
        if not tagged:
            return function(*args,**kwargs)
        name=str(function)
        if (len(tagged)!=1 or not args or args[0] is not tagged[0]
                or tagged[0].dtype!=torch.bfloat16 or kwargs):
            raise ValueError('logit prefix consumes unrepresented operands/dtypes/options')
        if name in ('aten.detach.default','aten.alias.default') and len(args)==1:
            # Tanh autograd saves a detached output alias. This is not a
            # score phase; the independent actual outer adjoint below must
            # still prove that the returned logits remain connected.
            return self.tag(function(*args,**kwargs))
        if name=='aten.tanh.default' and len(args)==1:
            phase=('tanh',None,torch.bfloat16)
        elif name in ('aten.div.Tensor','aten.mul.Tensor') and len(args)==2:
            scalar=args[1]
            if type(scalar) not in (int,float) or not math.isfinite(scalar) or scalar<=0:
                raise ValueError('logit prefix requires actual positive wrapped scalars')
            phase=('div' if name=='aten.div.Tensor' else 'mul',scalar,torch.bfloat16)
        else:
            raise ValueError(f'unrepresented actual post-head logit operation: {name}')
        result=function(*args,**kwargs)
        if result.shape!=tagged[0].shape or result.dtype!=torch.bfloat16:
            raise ValueError('logit prefix changes actual geometry or BF16 boundary')
        self.steps.append(phase)
        return self.tag(result)


class _Decoder(nn.Module):
    def __init__(self,source):
        super().__init__()
        self.source,self.calls=source,0

    def forward(self,*,input_ids=None,inputs_embeds=None,**kwargs):
        if self.calls or inputs_embeds is not None or input_ids is None or input_ids.shape!=self.source.shape[:2]:
            raise ValueError('output probe requires one actual B1 token geometry and no evolving decoder')
        self.calls+=1
        return BaseModelOutputWithPast(last_hidden_state=self.source)


class _Head(nn.Module):
    def __init__(self,flow,hidden,source):
        super().__init__()
        self.flow,self.hidden,self.source,self.calls=flow,hidden,source,0

    def forward(self,hidden):
        if self.calls or hidden.shape!=self.hidden.shape or hidden.dtype!=torch.bfloat16:
            raise ValueError('output probe requires one unchanged full BF16 head geometry')
        self.calls+=1
        return self.flow.tag(self.source)


def observe_dense_softcap_output(model,canonical):
    """Observe the actual post-head outer caller, with no real projection GEMM.

    Standard frozen bias-free Linear is a separate required edge contract.
    Two full-vocabulary token geometries agree; no configuration attribute is
    used as a mathematical authority and the original model is never changed.
    """
    base=model.get_base_model() if hasattr(model,'get_base_model') else model
    prefix=getattr(base,'base_model_prefix',None)
    decoder=getattr(base,prefix,None) if isinstance(prefix,str) and prefix else None
    head=base.get_output_embeddings()
    if (not isinstance(decoder,nn.Module) or decoder is base or not isinstance(head,nn.Linear)
            or getattr(head.forward,'__func__',None) is not nn.Linear.forward or head.bias is not None
            or head.weight.requires_grad or head.weight.dtype!=torch.bfloat16
            or head.weight.shape!=canonical.lm_head_weight.shape
            or head.weight.untyped_storage()._cdata!=canonical.lm_head_weight.untyped_storage()._cdata
            or head.weight.storage_offset()!=canonical.lm_head_weight.storage_offset()
            or head.weight.stride()!=canonical.lm_head_weight.stride()
            or head.weight.shape[1]!=canonical.architecture.hidden_size or canonical.global_projections):
        raise ValueError('logit softcap requires actual decoder and frozen bias-free standard Linear head')
    head_paths=[path for path,module in base.named_modules() if module is head]
    if len(head_paths)!=1 or not head_paths[0]:
        raise ValueError('output probe requires one actual mapped head child')
    function=inspect.unwrap(getattr(base.forward,'__func__',base.forward))
    caller_sha=hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
    records=[]
    for tokens in (2,3):
        view=_isolated_modules(base)
        view.train()
        hidden=torch.zeros(1,tokens,head.weight.shape[1],dtype=torch.bfloat16)
        source=torch.linspace(-128,128,tokens*head.weight.shape[0]).reshape(1,tokens,-1).bfloat16()
        source.reshape(-1)[0]=-0.
        source.requires_grad_(True)
        flow=_LogitPrefix()
        decoder_stub=_Decoder(hidden)
        head_stub=_Head(flow,hidden,source)
        view._modules[prefix]=decoder_stub
        parent,_,name=head_paths[0].rpartition('.')
        (view.get_submodule(parent) if parent else view)._modules[name]=head_stub
        ids=torch.arange(tokens).reshape(1,tokens)%canonical.embedding_weight.shape[0]
        with torch.random.fork_rng(devices=[]),torch.enable_grad(),flow:
            output=view(input_ids=ids,use_cache=False,return_dict=True)
        logits=getattr(output,'logits',None)
        if (decoder_stub.calls!=1 or head_stub.calls!=1 or not isinstance(logits,torch.Tensor)
                or id(logits) not in flow.values or logits.shape!=source.shape or not logits.requires_grad
                or getattr(output,'loss',None) is not None):
            raise ValueError('actual outer caller did not return the observed full head lineage')
        steps=tuple(flow.steps)
        expression=observe_dense_activation_expression(_ScoreSteps(steps))
        contract=DenseSoftcapOutputContract(head.weight.shape[1],head.weight.shape[0],steps,expression,caller_sha)
        matrix=source.detach().reshape(-1,head.weight.shape[0])
        replay,checkpoint=expression.forward(matrix)
        if not torch.equal(replay.contiguous().view(torch.uint8),logits.reshape_as(replay).contiguous().view(torch.uint8)):
            raise ValueError('post-head expression differs from actual outer caller words')
        gradient=torch.linspace(1.125,-.875,source.numel()).reshape_as(source).bfloat16()
        with torch.enable_grad():
            actual_adjoint,=torch.autograd.grad(logits,source,gradient)
        adjoint=expression.backward(checkpoint,gradient.reshape_as(matrix))
        if not torch.equal(adjoint.contiguous().view(torch.uint8),actual_adjoint.reshape_as(adjoint).contiguous().view(torch.uint8)):
            raise ValueError('post-head expression differs from actual outer caller input adjoint')
        records.append(contract)
    if records[0]!=records[1]:
        raise ValueError('post-head prefix depends on unrepresented token geometry')
    return records[0]


class _LogitSoftcapFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,source,contract,destinations):
        ctx.shape,ctx.contract=tuple(source.shape),contract
        value,ctx.checkpoint=contract.expression.forward(source.reshape(-1,contract.vocabulary_size),
            destinations=destinations)
        return value.reshape(ctx.shape)

    @staticmethod
    def backward(ctx,gradient):
        value=ctx.contract.expression.backward(ctx.checkpoint,gradient.reshape(-1,ctx.contract.vocabulary_size))
        ctx.checkpoint=None
        return value.reshape(ctx.shape),None,None


@dataclass(frozen=True)
class DenseSoftcapHostEdges:
    base: object
    contract: DenseSoftcapOutputContract

    def __getattr__(self,name):
        return getattr(self.base,name)

    def to(self,device,*,output_upload_contract=None):
        options={} if output_upload_contract is None else dict(output_upload_contract=output_upload_contract)
        return DenseSoftcapDeviceEdges(self.base.to(device,**options),self.contract)


@dataclass(frozen=True)
class DenseSoftcapDeviceEdges:
    base: object
    contract: DenseSoftcapOutputContract
    destinations: dict=field(default_factory=dict,compare=False,repr=False)
    four_norm_binding: dict=field(default_factory=dict,compare=False,repr=False)

    def __getattr__(self,name):
        return getattr(self.base,name)

    def bind_four_norm_profile(self,profile):
        from .dense_four_norm_profile import DenseFourNormCompiledProfile
        from .dense_four_norm_compiled_math import classify_expression
        selected=classify_expression(self.contract.expression)
        if (not isinstance(profile,DenseFourNormCompiledProfile) or self.destinations or self.four_norm_binding
                or selected is None or selected[0]!='actual_output_softcap'):
            raise ValueError('compiled four-norm output needs its fresh actual softcap expression')
        self.base.bind_four_norm_profile(profile)
        self.four_norm_binding['profile']=profile

    def project_logits(self,hidden):
        logits=F.linear(self.base.final_norm(hidden),self.base.lm_head_weight)
        rows=math.prod(logits.shape[:-1])
        if logits.dtype!=torch.bfloat16 or logits.shape[-1]!=self.contract.vocabulary_size:
            raise ValueError('logit softcap projection differs from its actual BF16 head')
        destination=None
        if logits.device.type=='xla':
            if rows not in self.destinations:
                self.destinations[rows]=DenseDestinations(logits.device,namespace=(1<<45)+rows)
            destination=self.destinations[rows]
            if self.four_norm_binding:
                destination.compiled_expression_profile=self.four_norm_binding['profile']
        return _LogitSoftcapFunction.apply(logits,self.contract,destination)

    def loss_and_top_gradient(self,final_hidden,labels,*,loss_contract='hf_float32',
                              backward_hidden=None,compiled_backward_math=False, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        storage=self.four_norm_binding.get('output_storage')
        if storage is not None:
            return storage.loss_and_top_gradient(final_hidden,labels,loss_contract=loss_contract,
                backward_hidden=backward_hidden,compiled_backward_math=compiled_backward_math, **loss_divisor_options(loss_divisor))
        if (loss_contract not in ('hf_float32','public_logits') or backward_hidden is not None or compiled_backward_math
                or final_hidden.dtype!=torch.bfloat16 or final_hidden.shape[-1]!=self.contract.hidden_features
                or final_hidden.device!=self.base.lm_head_weight.device or labels.shape!=final_hidden.shape[:-1]):
            raise ValueError('softcap edge requires its actual hidden/labels and unrecomputed causal loss')
        hidden=final_hidden.detach().requires_grad_(True)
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
        raise ValueError('logit softcap has no qualified bounded vocabulary/replay owner')

    native_bounded_loss_and_top_gradient=allocate_native_workspace
    streamed_loss_and_top_gradient=allocate_native_workspace

"""Observe actual post-projection dropout inside attention/MLP modules.

Block stubs hide these consumers. This independent tiny training-call probe
replaces mapped projections only, retaining the actual module's callable.
It proves downstream typed sites, NOT attention/activation numerics, RNG or
native admission. Those are separate contracts. Unknown arithmetic rejects.
"""
from dataclasses import dataclass
import inspect

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_dropout import DenseDropoutSite
from .dense_input_edges import _isolated_modules


@dataclass(frozen=True)
class DenseOutputDropoutContract:
    output_role: str
    sites: tuple

    def __post_init__(self):
        from .dense_promoted_dropout import PromotedProbabilityDropoutSite

        if (self.output_role not in ('o','mlp_down','down') or not isinstance(self.sites,tuple)
                or any(not isinstance(site,(DenseDropoutSite,PromotedProbabilityDropoutSite)) for site in self.sites)
                or len({site.identity for site in self.sites})!=len(self.sites)):
            raise ValueError('output dropout needs unique typed sites on an actual output projection')


class _OutputTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.tags,self.retained={},[]

    def tag(self,value,tree):
        self.tags[id(value)]=tree
        self.retained.append(value)
        return value

    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        result=function(*args,**(kwargs or {}))
        source=self.tags.get(id(args[0])) if args and isinstance(args[0],torch.Tensor) else None
        name=str(function)
        if name=='aten._softmax.default':
            self.tag(result,('probability',))
        elif source is not None and isinstance(result,torch.Tensor):
            safe=name in ('aten.view.default','aten._unsafe_view.default','aten.clone.default',
                          'aten.alias.default','aten.detach.default')
            if source==('probability',):
                safe=safe or name in ('aten._to_copy.default','aten.unsqueeze.default','aten.squeeze.dim',
                    'aten.permute.default','aten.transpose.int','aten.expand.default')
            if safe:
                self.tag(result,source)
        return result


class _Projection(nn.Module):
    def __init__(self,width,role,output_role,trace,dtype=torch.bfloat16):
        super().__init__()
        self.width,self.role,self.output_role,self.trace=width,role,output_role,trace
        self.dtype=dtype

    def forward(self,hidden):
        result=torch.ones((*hidden.shape[:-1],self.width),dtype=self.dtype)
        if self.role==self.output_role:
            self.trace.tag(result,('projection_output',))
        return result


class _Dropouts(TorchFunctionMode):
    def __init__(self,trace,namespace,probability_site,expected_sites=None,site_factory=DenseDropoutSite):
        super().__init__()
        self.trace,self.namespace,self.probability_site=trace,namespace,probability_site
        self.sites=[]
        self.probability_calls=0
        self.expected_sites=expected_sites
        self.site_factory=site_factory

    def __torch_function__(self,function,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if function is torch.nn.functional.dropout:
            probability=kwargs.get('p',args[1] if len(args)>1 else .5)
            training=kwargs.get('training',args[2] if len(args)>2 else True)
            inplace=kwargs.get('inplace',args[3] if len(args)>3 else False)
            if training and probability != 0:
                source=kwargs.get('input',args[0] if args else None)
                tree=self.trace.tags.get(id(source))
                if inplace:
                    raise ValueError('output dropout does not own in-place state')
                if tree==('probability',):
                    expected=self.probability_site
                    if (expected is None or expected.probability!=probability
                            or getattr(expected,'torch_dtype',expected.dtype)!=source.dtype
                            or self.probability_calls):
                        raise ValueError('output probe probability dropout differs from actual attention contract')
                    self.probability_calls+=1
                    return self.trace.tag(source.clone(),tree)
                origin=tree
                while isinstance(origin,tuple) and origin[:1]==('dropout',):
                    origin=origin[2]
                if origin!=('projection_output',):
                    raise ValueError('dropout before output projection or after unknown arithmetic is not represented')
                identity=f'{self.namespace}.output.{len(self.sites)}'
                if self.expected_sites is None:
                    site=self.site_factory(identity,probability,source.dtype)
                else:
                    # Replay a PREVALIDATED typed site. Its static keep-scale
                    # check must not issue a helper scalar read inside the
                    # independent return observer's no-value-control guard.
                    if len(self.sites)>=len(self.expected_sites):
                        raise ValueError('output return has an additional unobserved dropout site')
                    site=self.expected_sites[len(self.sites)]
                    if site.identity!=identity or site.probability!=probability or site.dtype!=source.dtype:
                        raise ValueError('output return changed its observed dropout site')
                self.sites.append(site)
                return self.trace.tag(source.clone(),('dropout',site.identity,tree))
        return function(*args,**kwargs)


def observe_dense_output_dropout(module,*,projection_attributes,projection_widths,
                                 output_role,hidden_features,namespace,rotary_dimension=0,
                                 probability_site=None,batch_size=1,projection_dtype=torch.bfloat16):
    if (output_role not in projection_attributes or projection_attributes.keys()!=projection_widths.keys()
            or not isinstance(namespace,str) or not namespace or type(batch_size) is not int or batch_size<=0
            or projection_dtype not in (torch.bfloat16,torch.float32)
            or any(type(width) is not int or width<=0 for width in projection_widths.values())):
        raise ValueError('output observation requires actual mapped projection geometry and semantic identity')
    trace=_OutputTrace()
    view=_isolated_modules(module)
    view.train()
    for role,path in projection_attributes.items():
        components=path.split('.')
        owner=view
        for part in components[:-1]:
            owner=owner.get_submodule(part)
        if not path or components[-1] not in owner._modules:
            raise ValueError('output projection path is not an actual module')
        owner._modules[components[-1]]=_Projection(projection_widths[role],role,output_role,trace,projection_dtype)
    values=dict(hidden_states=torch.zeros(batch_size,2,hidden_features,dtype=torch.bfloat16),
        x=torch.zeros(batch_size,2,hidden_features,dtype=torch.bfloat16),
        attention_mask=None,head_mask=None,layer_head_mask=None,layer_past=None,past_key_value=None,
        past_key_values=None,output_attentions=False,use_cache=False,key_value_states=None,
        cache_position=torch.arange(2),position_ids=torch.arange(2).reshape(1,2).expand(batch_size,2),
        position_embeddings=(torch.ones(batch_size,2,rotary_dimension,dtype=torch.bfloat16),
                             torch.zeros(batch_size,2,rotary_dimension,dtype=torch.bfloat16)))
    signature=inspect.signature(view.forward)
    missing=[name for name,parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty and parameter.kind not in (parameter.VAR_KEYWORD,parameter.VAR_POSITIONAL)
        and name not in values]
    if missing:
        raise ValueError(f'unrepresented required output-probe inputs: {missing}')
    site_factory=DenseDropoutSite
    if projection_dtype==torch.float32:
        from .dense_promoted_dropout import PromotedProbabilityDropoutSite

        site_factory=PromotedProbabilityDropoutSite
    dropouts=_Dropouts(trace,namespace,probability_site,site_factory=site_factory)
    with torch.random.fork_rng(devices=[]),torch.no_grad(),trace,dropouts:
        output=view(**{name:values[name] for name in signature.parameters if name in values})
    output=output[0] if isinstance(output,tuple) else output
    tree=trace.tags.get(id(output))
    used=[]
    while isinstance(tree,tuple) and tree[:1]==('dropout',):
        used.append(tree[1])
        tree=tree[2]
    if (tree!=('projection_output',) or list(reversed(used))!=[site.identity for site in dropouts.sites]
            or output.dtype!=projection_dtype or tuple(output.shape)!=(batch_size,2,projection_widths[output_role])
            or dropouts.probability_calls!=int(probability_site is not None)):
        raise ValueError('actual output does not retain precisely its observed projection/dropout boundaries')
    return DenseOutputDropoutContract(output_role,tuple(dropouts.sites))

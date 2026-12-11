"""Actual first score primitive discovery ONLY, never numerical admission.

Structural two-token projection stubs stop before any real score. A selected
baddbmm path must separately observe full frozen producer, raw Q/K, mask,
activation and residual consumers. No model-name or config position decisions.
"""
import inspect

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules
from .dense_external_mask import _FrozenMaskFlow


class _ScoreReached(BaseException):
    def __init__(self,kind):
        self.kind=kind


class _ScoreDispatch(TorchDispatchMode):
    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        name=str(function)
        if name=='aten.baddbmm.default':
            raise _ScoreReached('baddbmm')
        if name in ('aten.bmm.default','aten.mm.default','aten.matmul.default') or name.startswith('aten._scaled_dot_product_'):
            raise _ScoreReached('other')
        return function(*args,**(kwargs or {}))


class _ScoreFunction(TorchFunctionMode):
    def __torch_function__(self,function,types,args=(),kwargs=None):
        if function is F.scaled_dot_product_attention:
            raise _ScoreReached('other')
        return function(*args,**(kwargs or {}))


class _ShapeProjection(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.width=width
    def forward(self,value):
        return torch.zeros((*value.shape[:-1],self.width),dtype=value.dtype,device=value.device)


def _first_score(model,mapping,descriptor):
    view=_isolated_modules(model.get_submodule(mapping.attention_path))
    view.train()
    for projection in mapping.projections:
        if projection.role not in ('q','k','v','qkv'):
            continue
        if not projection.path.startswith(mapping.attention_path+'.'):
            return 'unknown'
        relative=projection.path[len(mapping.attention_path)+1:]
        parent,_,name=relative.rpartition('.')
        owner=view.get_submodule(parent) if parent else view
        owner._modules[name]=_ShapeProjection(projection.output_features)
    hidden=torch.zeros(1,2,descriptor.hidden_size,dtype=torch.bfloat16)
    values=dict(hidden_states=hidden,residual=hidden,attention_mask=None,head_mask=None,
        layer_head_mask=None,layer_past=None,past_key_value=None,past_key_values=None,
        use_cache=False,output_attentions=False,key_value_states=None,
        alibi=torch.zeros(descriptor.attention_heads,1,2,dtype=torch.bfloat16),
        position_ids=torch.arange(2).reshape(1,2),cache_position=torch.arange(2),
        position_embeddings=(torch.ones(1,2,descriptor.rope.rotary_dimension,dtype=torch.bfloat16),
                             torch.zeros(1,2,descriptor.rope.rotary_dimension,dtype=torch.bfloat16)))
    signature=inspect.signature(view.forward)
    if any(name not in values and parameter.default is inspect.Parameter.empty
            and parameter.kind not in (parameter.VAR_KEYWORD,parameter.VAR_POSITIONAL)
            for name,parameter in signature.parameters.items()):
        return 'unknown'
    flow=_FrozenMaskFlow(view,torch.zeros(1,2,dtype=torch.long),torch.ones(1,2,dtype=torch.long))
    try:
        with torch.random.fork_rng(devices=[]),torch.no_grad(),flow,_ScoreDispatch(),_ScoreFunction():
            view(**{name:values[name] for name in signature.parameters if name in values})
    except _ScoreReached as found:
        return found.kind
    except (ValueError,TypeError,RuntimeError,NotImplementedError,AttributeError,KeyError):
        return 'unknown'
    return 'unknown'


def observes_frozen_baddbmm_stack(model,canonical):
    kinds=tuple(_first_score(model,mapping,canonical.architecture) for mapping in canonical.mapping.layers)
    if 'baddbmm' not in kinds:
        return False
    if any(kind!='baddbmm' for kind in kinds):
        raise ValueError('mixed or unknown actual frozen-baddbmm/other score stack is not represented')
    return True

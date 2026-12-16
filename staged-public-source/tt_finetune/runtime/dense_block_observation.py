"""Observe residual grouping and norm inputs in an isolated decoder block.

The descriptor alone cannot distinguish ``(M+A)+H`` from ``(H+A)+M``.
Tiny tagged stubs replace actual submodules; original weights/RNG are never
changed. This is a structural contract, NOT native admission/qualification.
Nested attention-residual owners and unknown arithmetic are rejected.
"""
from copy import copy
from dataclasses import dataclass
import inspect

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.overrides import TorchFunctionMode
import torch.nn.functional as F


@dataclass(frozen=True)
class DenseBlockContract:
    output_tree: tuple
    attention_norm: str
    mlp_norm: str
    mlp_source_tree: tuple
    dropout_sites: tuple = ()

    def __post_init__(self):
        from .dense_dropout import DenseDropoutSite
        if (not isinstance(self.dropout_sites,tuple)
                or any(not isinstance(site,DenseDropoutSite) for site in self.dropout_sites)
                or len({site.identity for site in self.dropout_sites})!=len(self.dropout_sites)):
            raise ValueError('dense residual dropout needs unique typed actual consumers')
        sites={site.identity for site in self.dropout_sites}
        used=set()
        def leaves(node):
            if not isinstance(node,tuple) or not node:
                raise ValueError('dense residual tree must contain explicit typed nodes')
            if node[0] == 'add' and len(node) == 3:
                return leaves(node[1])+leaves(node[2])
            if node[0] == 'dropout' and len(node) == 3 and node[1] in sites:
                used.add(node[1])
                return leaves(node[2])
            if len(node) == 1 and node[0] in ('input','attention','mlp'):
                return [node]
            raise ValueError('dense residual arithmetic is not represented')
        if (sorted(leaves(self.output_tree)) != [('attention',),('input',),('mlp',)]
                or self.attention_norm not in ('input','post') or self.mlp_norm not in ('input','post')
                or (self.mlp_source_tree != ('input',)
                    and sorted(leaves(self.mlp_source_tree)) != [('attention',),('input',)])
                or (not self.parallel and self.attention_norm == self.mlp_norm)):
            raise ValueError('dense residual/norm contract does not represent the complete block')
        if used != sites:
            raise ValueError('dense residual dropout sites differ from actual expression consumers')

    @property
    def parallel(self):
        return self.mlp_source_tree == ('input',)


class _TraceAdds(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.tags,self.retained = {},[]
        self.attention_norm = self.mlp_norm = self.mlp_source_tree = None

    def tagged(self,value,tag):
        self.tags[id(value)] = tag
        self.retained.append(value)
        return value

    def tag(self,value):
        return self.tags.get(id(value),('UNKNOWN',))

    def __torch_dispatch__(self,function,types,args=(),kwargs=None):
        result = function(*args,**(kwargs or {}))
        if str(function) == 'aten.add.Tensor':
            if (kwargs or {}).get('alpha',1) != 1:
                raise ValueError('scaled residual addition is not represented')
            self.tagged(result,('add',self.tag(args[0]),self.tag(args[1])))
        elif str(function) in ('aten.view.default','aten.reshape.default','aten._unsafe_view.default',
                              'aten.clone.default','aten.alias.default'):
            # Direct FC blocks flatten tokens and restore the original shape.
            # These operations neither change values nor residual grouping.
            # Do not propagate across arithmetic, casts or permutations.
            self.tagged(result,self.tag(args[0]))
        return result


class _RejectUnownedTrainingDropout(TorchFunctionMode):
    def __torch_function__(self,function,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if function is F.dropout:
            probability=kwargs.get('p',args[1] if len(args)>1 else .5)
            training=kwargs.get('training',args[2] if len(args)>2 else True)
            if training and probability != 0:
                raise ValueError('dense block does not own observed functional training dropout')
        return function(*args,**kwargs)


class _ObserveResidualDropout(TorchFunctionMode):
    """Record an actual F.dropout call; do NOT pretend this probe trains.

    Tagged clones keep the tiny structural probe deterministic without RNG
    drift. Numeric/derivative acceptance uses a separate common-mask control.
    Dropout before/inside normalization or an unknown activation is rejected.
    """
    def __init__(self,trace,namespace):
        super().__init__()
        if not isinstance(namespace,str) or not namespace:
            raise ValueError('dropout observation needs a semantic site namespace')
        self.trace,self.namespace=trace,namespace
        self.sites=[]
        self.counts={}
        self.operand_shapes={}
        self.suspended=False

    def __torch_function__(self,function,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if function is F.dropout and not self.suspended:
            probability=kwargs.get('p',args[1] if len(args)>1 else .5)
            training=kwargs.get('training',args[2] if len(args)>2 else True)
            inplace=kwargs.get('inplace',args[3] if len(args)>3 else False)
            if training and probability != 0:
                from .dense_dropout import DenseDropoutSite
                source=kwargs.get('input',args[0] if args else None)
                tag=self.trace.tag(source)
                origin=tag
                while origin[:1]==('dropout',):
                    origin=origin[2]
                if inplace or origin not in (('attention',),('mlp',)):
                    raise ValueError('residual dropout consumes unrepresented arithmetic or in-place state')
                role=origin[0]
                index=self.counts.get(role,0)
                self.counts[role]=index+1
                site=DenseDropoutSite(f'{self.namespace}.{role}.output.{index}',probability,source.dtype)
                self.sites.append(site)
                self.operand_shapes[site.identity]=tuple(source.shape)
                return self.trace.tagged(source.clone(),('dropout',site.identity,tag))
        return function(*args,**kwargs)


class _Norm(nn.Module):
    def __init__(self,trace,slot):
        super().__init__()
        self.trace,self.slot = trace,slot

    def forward(self,value):
        return self.trace.tagged(torch.zeros_like(value),('norm',self.slot,self.trace.tag(value)))


class _Attention(nn.Module):
    def __init__(self,trace,return_contract=None):
        super().__init__()
        self.trace = trace
        if return_contract is not None:
            from .dense_attention_return_observation import DenseAttentionReturnContract
            if not isinstance(return_contract,DenseAttentionReturnContract):
                raise ValueError('structural attention requires its actual typed return contract')
        self.return_contract=return_contract

    def forward(self,hidden_states,*args,**kwargs):
        if kwargs.get('residual') is not None or args:
            raise ValueError('nested attention residual/positional arguments require a separate contract')
        tag = self.trace.tag(hidden_states)
        if tag[:1] != ('norm',) or tag[2] != ('input',):
            raise ValueError('attention does not consume a represented input normalization')
        self.trace.attention_norm = tag[1]
        value=self.trace.tagged(torch.zeros_like(hidden_states),('attention',))
        return (value,None) if self.return_contract is None else self.return_contract.pack(value)


class _MLP(nn.Module):
    def __init__(self,trace):
        super().__init__()
        self.trace = trace

    def forward(self,value):
        tag = self.trace.tag(value)
        if tag[:1] != ('norm',):
            raise ValueError('ordinary MLP does not consume a represented normalization')
        self.trace.mlp_norm,self.trace.mlp_source_tree = tag[1:]
        return self.trace.tagged(torch.zeros_like(value),('mlp',))


class _MLPUp(nn.Module):
    def __init__(self,trace,intermediate):
        super().__init__()
        self.trace,self.intermediate = trace,intermediate

    def forward(self,value):
        tag = self.trace.tag(value)
        if tag[:1] != ('norm',):
            raise ValueError('ordinary direct MLP does not consume a represented normalization')
        self.trace.mlp_norm,self.trace.mlp_source_tree = tag[1:]
        return torch.zeros((*value.shape[:-1],self.intermediate),dtype=value.dtype,device=value.device)


class _MLPDown(nn.Module):
    def __init__(self,trace,hidden):
        super().__init__()
        self.trace,self.hidden = trace,hidden

    def forward(self,value):
        return self.trace.tagged(torch.zeros((*value.shape[:-1],self.hidden),dtype=value.dtype,
            device=value.device),('mlp',))


def _build_dense_block_probe(model,layer_map,*,dropout_namespace=None,attention_return_contract=None,
                             trace_factory=_TraceAdds):
    """Actual block callable with structural stubs, not a guessed return schema."""
    original = model.get_submodule(layer_map.path)
    from .dense_input_edges import _isolated_modules
    view = _isolated_modules(original)
    # from_pretrained leaves blocks in eval mode. Observe requested TRAINING
    # semantics without recursively mutating any original/shared child module.
    view.train()
    trace = trace_factory()

    def replace(path,module):
        if path is None:
            raise ValueError('ordinary block requires an actual MLP module path')
        attribute = path.removeprefix(layer_map.path+'.')
        owner = view
        components = attribute.split('.')
        for component in components[:-1]:
            original_child = owner._modules.get(component)
            if original_child is None:
                raise ValueError('block component is not an observed module path')
            child = copy(original_child)
            child._modules = dict(original_child._modules)
            owner._modules[component] = child
            owner = child
        if components[-1] not in owner._modules:
            raise ValueError('block component is not an observed module path')
        owner._modules[components[-1]] = module

    replace(layer_map.input_norm_path,_Norm(trace,'input'))
    if layer_map.post_attention_norm_path:
        replace(layer_map.post_attention_norm_path,_Norm(trace,'post'))
    replace(layer_map.attention_path,_Attention(trace,attention_return_contract))
    if layer_map.mlp_path and layer_map.mlp_path != layer_map.path:
        replace(layer_map.mlp_path,_MLP(trace))
    else:
        # Some blocks own their ordinary FC pair directly, not an MLP module.
        # Preserve their actual activation/dropout/reshape forward operations
        # while observing the up input and tagging the final down result.
        up,down = layer_map.projection('mlp_up'),layer_map.projection('mlp_down')
        replace(up.path,_MLPUp(trace,up.output_features))
        replace(down.path,_MLPDown(trace,down.output_features))
    dropout=(_RejectUnownedTrainingDropout() if dropout_namespace is None else
             _ObserveResidualDropout(trace,dropout_namespace))
    return view,trace,dropout


def observe_dense_block_contract(model,layer_map,*,hidden_features,dropout_namespace=None,
        attention_return_contract=None):
    view,trace,dropout=_build_dense_block_probe(model,layer_map,dropout_namespace=dropout_namespace,
        attention_return_contract=attention_return_contract)
    source = trace.tagged(torch.zeros(1,2,hidden_features,dtype=torch.bfloat16),('input',))
    values = dict(hidden_states=source,attention_mask=None,head_mask=None,layer_past=None,
        past_key_value=None,past_key_values=None,use_cache=False,output_attentions=False,
        position_ids=torch.arange(2).reshape(1,2),cache_position=torch.arange(2),
        position_embeddings=(torch.ones(1,2,hidden_features),torch.zeros(1,2,hidden_features)))
    signature = inspect.signature(view.forward)
    missing = [name for name,p in signature.parameters.items() if p.default is inspect.Parameter.empty
        and p.kind not in (p.VAR_KEYWORD,p.VAR_POSITIONAL) and name not in values]
    if missing:
        raise ValueError(f'unrepresented required block inputs: {missing}')
    with torch.random.fork_rng(devices=[]),torch.no_grad(),trace,dropout:
        output = view(**{name:values[name] for name in signature.parameters if name in values})
    output = output[0] if isinstance(output,tuple) else output
    tree = trace.tag(output)

    def leaves(node):
        if node[0]=='add':
            return leaves(node[1])+leaves(node[2])
        return leaves(node[2]) if node[0]=='dropout' else [node]
    if sorted(leaves(tree)) != [('attention',),('input',),('mlp',)]:
        raise ValueError(f'unrepresented decoder residual arithmetic: {tree}')
    if trace.mlp_source_tree != ('input',) and sorted(leaves(trace.mlp_source_tree)) != [('attention',),('input',)]:
        raise ValueError('MLP source is neither parallel input nor sequential attention residual')
    if trace.attention_norm is None or trace.mlp_norm is None:
        raise ValueError('block observation did not represent both normalization consumers')
    return DenseBlockContract(tree,trace.attention_norm,trace.mlp_norm,trace.mlp_source_tree,
                              tuple(getattr(dropout,'sites',())))

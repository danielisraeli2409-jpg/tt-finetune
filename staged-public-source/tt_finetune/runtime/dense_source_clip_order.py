"""Observe the actual clipping callable's scalar-norm stack order.

Mixed dtype grouping is an implementation detail: source parameter order or
first-seen dtype order does not prove the order used by clip_grad_norm_. A
HOST/meta observation grants structural evidence, never TT byte authority.
"""
import hashlib
import inspect

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def observe_source_clip_order(parameters,*,device='meta',clip_callable=None):
    order=tuple(parameters)
    if not order or len(order)!=len(set(order))or any(not isinstance(p,torch.Tensor)for p in parameters.values()):
        raise ValueError('Source clip observation needs original named parameter shapes and dtypes')
    if torch.device(device).type not in('cpu','meta'):
        raise ValueError('This structural observer is HOST-only; actual TT order requires independent Source capture')
    if clip_callable is None:
        def clip_callable(values):return torch.nn.utils.clip_grad_norm_(values,1.,foreach=False)
    clones={name:torch.nn.Parameter(torch.zeros(value.shape,dtype=value.dtype,device=device))
        for name,value in parameters.items()}
    for p in clones.values():p.grad=torch.zeros_like(p)
    gradients={id(p.grad):name for name,p in clones.items()};norms={};stacks=[]
    # The SDK may detach a gradient before its norm. Keep those actual
    # identities and every intermediate wrapper alive; id reuse cannot prove
    # lineage. These are metadata tensors, not source gradient values.
    retained=[p.grad for p in clones.values()]
    aliases={'aten.detach.default','aten.alias.default','aten.clone.default',
             'aten._to_copy.default','aten.view.default','aten.reshape.default',
             'aten._unsafe_view.default','aten.unsqueeze.default','aten.squeeze.dim',
             'aten.squeeze.default'}
    def tensors(value):
        if isinstance(value,torch.Tensor):yield value
        elif isinstance(value,(tuple,list)):
            for item in value:yield from tensors(item)
        elif isinstance(value,dict):
            for item in value.values():yield from tensors(item)
    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            result=func(*args,**(kwargs or {}))
            retained.extend(tensors(result))
            if str(func)in aliases and args and isinstance(args[0],torch.Tensor)and isinstance(result,torch.Tensor):
                parent=args[0]
                if parent.numel()==result.numel():
                    if id(parent)in gradients:gradients[id(result)]=gradients[id(parent)]
                    if id(parent)in norms and result.numel()==1:norms[id(result)]=norms[id(parent)]
            if func is torch.ops.aten.linalg_vector_norm.default and id(args[0])in gradients:
                if len(args)>1 and args[1]!=2.:
                    raise ValueError('Source clipping needs its actual L2 scalar norm contract')
                norms[id(result)]=gradients[id(args[0])]
            if func in(torch.ops.aten.stack.default,torch.ops.aten.cat.default):
                incoming=args[0]
                dimension=args[1]if len(args)>1 else(kwargs or {}).get('dim',0)
                if (dimension==0 and all(value.numel()==1 and id(value)in norms for value in incoming)
                        and tuple(result.shape)==(len(incoming),)):
                    stacks.append(tuple(norms[id(value)]for value in incoming))
            return result
    with Observe():clip_callable(list(clones.values()))
    candidates=[row for row in stacks if len(row)==len(order)and set(row)==set(order)]
    if len(candidates)!=1:
        raise ValueError('Source clip callable has no unique complete observed scalar-norm stack; do not invent reduction order')
    original=torch.nn.utils.clip_grad_norm_
    return dict(contract='ACTUAL_SOURCE_CLIP_SCALAR_NORM_ORDER_V1',
        source_parameter_order=order,source_norm_parameter_order=candidates[0],
        source_parameter_dtypes={name:str(value.dtype)for name,value in parameters.items()},
        observation_device=str(torch.device(device)),torch_version=torch.__version__,
        public_clip_callable_source_sha256=hashlib.sha256(inspect.getsource(original).encode()).hexdigest(),
        HOST_or_meta_is_NOT_independent_TT_numerical_authority=True,
        numerical_accepted=False,physical_accepted=False)

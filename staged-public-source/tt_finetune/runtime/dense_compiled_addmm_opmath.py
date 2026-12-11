"""Observed Original-TT addmm opmath in the existing typed projection owner.

The frozen parameter roots retain their original BF16 storage. This selector
represents the source frontend's explicit FP32 mm/bias and original result
cast, rather than changing a model parameter or repairing the reference.
The current evidence is a projection component, not full-engine acceptance.
"""
from dataclasses import replace
import hashlib
import json

import torch

from .dense_projection_expression import ProjectionNode


_SOURCE_OPMATH='ORIGINAL_TT_FROZEN_BF16_STORAGE_FP32_ADDMM_OPMATH_V1'


def compiled_tt_frozen_addmm_opmath(expression,*,source_storage_layout):
    """Select only an observed frozen BF16 base addmm with unit alpha/beta.

    Qualified scope: direct in/out-stored frozen BF16 base addmm, with
    BF16 or FP32 caller, as independently observed in source198 and 14156.
    Out/in-stored nn.Linear contracts remain byte-for-byte unchanged.
    Other projections remain unchanged. No backward, LoRA branch, source
    coefficient, reduction, parameter root, or output port is rewritten.
    An actual FP32-caller adjoint remains separately subject to qualification.
    """
    if source_storage_layout!='in_out':return expression
    if any(proof[-1]==_SOURCE_OPMATH for proof in expression.source_adjoint_contract):
        raise ValueError('The observed addmm source opmath is already selected')
    if not {'input','weight','bias'}<=set(expression.root_names):return expression
    root={name:expression.root_names.index(name)for name in ('input','weight','bias')}
    if (expression.root_dtypes[root['weight']]!=torch.bfloat16
            or expression.root_dtypes[root['bias']]!=torch.bfloat16
            or any(name=='weight'for name,_ in expression.gradient_indices)):
        return expression
    nodes={node.index:node for node in expression.forward_nodes}
    views={'aten.view.default','aten._unsafe_view.default','aten.reshape.default',
           'aten.alias.default','aten.detach.default','aten.t.default',
           'aten.transpose.int','aten.permute.default'}
    def origin(value):
        if value[0]!='tensor':return None
        index=value[1];seen=set()
        while index in nodes and nodes[index].operator in views:
            if index in seen:raise ValueError('Cyclic actual addmm ancestry')
            seen.add(index);value=nodes[index].args[0]
            if value[0]!='tensor':return None
            index=value[1]
        return index
    selected={};proofs=[]
    next_index=max((*nodes,*(n.index for n in expression.backward_nodes),len(expression.root_names)-1))+1
    def info(value):
        index=value[1]
        if index in nodes:return nodes[index].shape,nodes[index].dtype
        return expression.root_shapes[index],expression.root_dtypes[index]
    def fresh(operator,args,kwargs,shape,dtype):
        nonlocal next_index
        result=ProjectionNode(next_index,operator,args,kwargs,shape,dtype)
        next_index+=1
        return result
    for node in expression.forward_nodes:
        if node.operator!='aten.addmm.default'or len(node.args)!=3:continue
        if tuple(origin(v)for v in node.args)!=(root['bias'],root['input'],root['weight']):continue
        if node.args[2]!=('tensor',root['weight']):continue
        if expression.root_shapes[root['weight']]!=(expression.root_shapes[root['input']][-1],node.shape[-1]):
            raise ValueError('In/out addmm storage differs from its actual caller geometry')
        if any(key not in ('alpha','beta')or value!=('literal',1)for key,value in node.kwargs):
            raise ValueError('Original addmm opmath requires its observed unit alpha/beta')
        if node.dtype not in(torch.bfloat16,torch.float32):
            raise ValueError('Original addmm result precision is not represented')
        # Explicit nodes keep the existing physical node-lifetime accounting
        # aware of ALL promoted buffers. No hidden callback scratch/FP32 weight.
        additions=[];operands=[]
        for argument in node.args:
            shape,dtype=info(argument)
            if dtype==torch.float32:operands.append(argument)
            else:
                cast=fresh('aten._to_copy.default',(argument,),
                    (('dtype',('literal',torch.float32)),),shape,torch.float32)
                additions.append(cast);operands.append(('tensor',cast.index))
        bias,source,weight=operands
        dot=fresh('aten.mm.default',(source,weight),(),node.shape,torch.float32)
        add=fresh('aten.add.Tensor',(('tensor',dot.index),bias),(),node.shape,torch.float32)
        additions.extend((dot,add))
        output=replace(node,operator='aten._to_copy.default'if node.dtype==torch.bfloat16
            else'aten.alias.default',args=(('tensor',add.index),),
            kwargs=(('dtype',('literal',torch.bfloat16)),)if node.dtype==torch.bfloat16 else())
        selected[node.index]=(*additions,output)
        proofs.append(('base_addmm',node.index,root['weight'],root['bias'],
            _SOURCE_OPMATH))
    if not selected:return expression
    if len(selected)!=1:raise ValueError('Original base opmath needs one actual uniquely owned addmm')
    updated=replace(expression,forward_nodes=tuple(item for node in expression.forward_nodes
        for item in selected.get(node.index,(node,))),sha256='',
        source_adjoint_contract=(*expression.source_adjoint_contract,*proofs))
    return replace(updated,sha256=hashlib.sha256(json.dumps(updated.provenance(),
        sort_keys=True,default=str).encode()).hexdigest())

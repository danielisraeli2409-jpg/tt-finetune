"""Source-first Linear dW inside its original FP32→BF16 cast boundary.

The source parameter remains BF16. Its actual caller/adjoint and mathematical
matrix accumulation remain FP32. Only the already-qualified source-first mm
orientation is selected; every observed transpose and dtype cast stays put.
"""
from dataclasses import replace
import hashlib
import json

import torch

CONTRACT='SOURCE_FIRST_FP32_LINEAR_WEIGHT_VJP_TO_BF16_PARAMETER_V1'
OPERATOR='original_tt.source_first_linear_weight_gradient'


def select_source_first_mixed_linear_adjoint(expression,*,parameter_roles):
    roles=tuple(parameter_roles)
    if len(roles)!=len(set(roles))or any(role not in expression.root_names for role in roles):
        raise ValueError('Mixed Linear requires actual unique named parameter roots')
    nodes={node.index:node for node in(*expression.forward_nodes,*expression.backward_nodes)}
    forward={node.index:node for node in expression.forward_nodes}
    gradients=dict(expression.gradient_indices);selected={};proofs=[]
    def tensor(value):
        if not isinstance(value,tuple)or len(value)!=2 or value[0]!='tensor':
            raise ValueError('Mixed Linear source ancestry lost an actual tensor operand')
        return value[1]
    def transpose(index,dtype):
        node=nodes.get(index)
        if node is None or node.operator!='aten.t.default'or node.kwargs or node.dtype!=dtype or len(node.args)!=1:
            raise ValueError('Mixed Linear changed its literal transposed parameter-gradient arrival')
        return node,tensor(node.args[0])
    def metadata(index):
        if index<len(expression.root_names):return expression.root_shapes[index],expression.root_dtypes[index]
        node=nodes.get(index)
        if node is None:raise ValueError('Mixed Linear source operand metadata missing')
        return node.shape,node.dtype
    def origin(index):
        seen=set()
        while index in nodes and nodes[index].operator in('aten.view.default','aten._unsafe_view.default',
                'aten.reshape.default','aten.alias.default','aten.detach.default'):
            if index in seen:raise ValueError('Cyclic mixed Linear source view ancestry')
            seen.add(index);index=tensor(nodes[index].args[0])
        return index
    existing={proof[0]for proof in expression.source_adjoint_contract}
    for role in roles:
        root=expression.root_names.index(role)
        if expression.root_dtypes[root]!=torch.bfloat16 or len(expression.root_shapes[root])!=2 or role not in gradients:continue
        output=nodes.get(gradients[role])
        if output is None or output.operator!='aten.t.default':continue
        # Ordinary BF16 gradients and unrelated casts retain their old branch.
        if len(output.args)!=1 or output.args[0][0]!='tensor':continue
        cast=nodes.get(output.args[0][1])
        if cast is None or cast.operator!='aten._to_copy.default':continue
        if (cast.dtype!=torch.bfloat16 or cast.kwargs!=(('dtype',('literal',torch.bfloat16)),)
                or len(cast.args)!=1):
            raise ValueError('Mixed Linear parameter VJP must preserve its exact one BF16 cast')
        final,cast_index=transpose(output.index,torch.bfloat16)
        before_cast,mm_index=transpose(tensor(cast.args[0]),torch.float32)
        mm=nodes.get(mm_index)
        if mm is None or mm.operator!='aten.mm.default'or mm.dtype!=torch.float32:
            continue # a different arithmetic owner is not a Linear dW selector
        if (role in existing or mm.kwargs or len(mm.args)!=2 or mm.index in selected
                or tuple(mm.shape)!=tuple(expression.root_shapes[root])
                or tuple(final.shape)!=tuple(expression.root_shapes[root])
                or tuple(before_cast.shape)!=tuple(cast.shape)
                or tuple(cast.shape)!=tuple(reversed(expression.root_shapes[root]))):
            raise ValueError('Mixed Linear cast/transpose/root shape or existing source authority changed')
        incoming,adjoint_index=transpose(tensor(mm.args[0]),torch.float32)
        source_index=tensor(mm.args[1]);source_shape,source_dtype=metadata(source_index)
        adjoint_shape,adjoint_dtype=metadata(adjoint_index)
        outputs,inputs=expression.root_shapes[root]
        if (source_dtype!=torch.float32 or adjoint_dtype!=torch.float32 or len(source_shape)!=2
                or len(adjoint_shape)!=2 or source_shape[0]!=adjoint_shape[0]
                or source_shape[1]!=inputs or adjoint_shape[1]!=outputs
                or incoming.shape!=(outputs,source_shape[0])
                or origin(adjoint_index)!=expression.root_names.index('output_gradient')):
            raise ValueError('Mixed Linear dW changed actual FP32 source/adjoint matrix geometry')
        calls=[]
        for call in expression.forward_nodes:
            if call.operator!='aten.mm.default'or len(call.args)!=2 or call.kwargs or call.dtype!=torch.float32:continue
            weight=forward.get(tensor(call.args[1]))
            if (weight is not None and weight.operator=='aten.t.default'and weight.dtype==torch.bfloat16
                    and not weight.kwargs and len(weight.args)==1 and tensor(weight.args[0])==root
                    and origin(tensor(call.args[0]))==origin(source_index)
                    and call.shape==(source_shape[0],outputs)):
                calls.append(call.index)
        if len(calls)!=1:raise ValueError('Mixed Linear lacks one exact original forward/weight/source ancestry')
        selected[mm.index]=replace(mm,operator=OPERATOR)
        proofs.append((role,mm.index,calls[0],root,CONTRACT))
    if not proofs:return expression
    updated=replace(expression,backward_nodes=tuple(selected.get(node.index,node)for node in expression.backward_nodes),
        source_adjoint_contract=expression.source_adjoint_contract+tuple(proofs),sha256='')
    return replace(updated,sha256=hashlib.sha256(json.dumps(updated.provenance(),sort_keys=True,default=str).encode()).hexdigest())

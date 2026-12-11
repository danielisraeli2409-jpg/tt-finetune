"""Typed multi-input projection/adjoint replay, discovered without model data.

This is an isolated capability candidate. Metadata discovery uses the actual
PEFT callable and meta autograd; execution replays its literal operations on
the selected device without PEFT calls or device autograd. It is not native
admission, a numerical oracle, or permission to flatten an actual caller.
"""
from dataclasses import dataclass,replace
import hashlib
import json
import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode


_OPS={str(op):op for op in (
    torch.ops.aten.eye.default,torch.ops.aten.eye.m,torch.ops.aten.mm.default,
    torch.ops.aten.bmm.default,torch.ops.aten.addmm.default,torch.ops.aten.t.default,
    torch.ops.aten.transpose.int,torch.ops.aten.view.default,torch.ops.aten.reshape.default,
    torch.ops.aten.permute.default,
    torch.ops.aten._unsafe_view.default,torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,torch.ops.aten.expand.default,torch.ops.aten.sum.dim_IntList,
    torch.ops.aten.sum.default,torch.ops.aten.linalg_vector_norm.default,
    torch.ops.aten.add.Tensor,torch.ops.aten.sub.Tensor,torch.ops.aten.mul.Tensor,
    torch.ops.aten.div.Tensor,torch.ops.aten.neg.default,torch.ops.aten.detach.default,
    torch.ops.aten.alias.default,torch.ops.aten.clone.default,torch.ops.aten._to_copy.default,
)}


def _source_first_weight_gradient(left,right):
    # Original compiled-TT LinearBackward uses (source.T @ adjoint).T.
    # The meta derivative instead emits adjoint.T @ source. Same algebra,
    # different physical output geometry and BF16 matmul/reduction program.
    return torch.ops.aten.t.default(torch.ops.aten.mm.default(
        torch.ops.aten.t.default(right),torch.ops.aten.t.default(left)))


_SOURCE_FIRST='original_tt.source_first_linear_weight_gradient'
_OPS[_SOURCE_FIRST]=_source_first_weight_gradient
_SOURCE_BIAS_2D_DATA='SOURCE_FIRST_FP32_LINEAR_BIAS_REDUCTION_2D_DATA_V1'


def _encode_literal(value):
    if isinstance(value,torch.device):return ('device',None)
    if isinstance(value,(tuple,list)):
        return ('tuple'if isinstance(value,tuple)else'list',tuple(_encode_literal(v)for v in value))
    if value is None or isinstance(value,(torch.dtype,torch.layout,torch.memory_format,bool)):
        return ('literal',value)
    if isinstance(value,(int,float))and math.isfinite(value):return ('literal',value)
    raise ValueError('Projection expression consumes an unrepresented literal')


def _decode(value,bindings,device):
    kind,item=value
    if kind=='tensor':return bindings[item]
    if kind=='device':return device
    if kind in ('tuple','list'):
        values=[_decode(v,bindings,device)for v in item]
        return tuple(values)if kind=='tuple'else values
    return item


def _references(value):
    kind,item=value
    if kind=='tensor':return {item}
    if kind in ('tuple','list'):return set().union(*(_references(v)for v in item))
    return set()


@dataclass(frozen=True)
class ProjectionNode:
    index:int
    operator:str
    args:tuple
    kwargs:tuple
    shape:tuple
    dtype:torch.dtype

    @property
    def references(self):
        return set().union(*(_references(v)for v in self.args),
                           *(_references(v)for _,v in self.kwargs))


class _Record(TorchDispatchMode):
    def __init__(self,roots):
        super().__init__();self.tags={id(value):index for index,value in enumerate(roots)}
        self.retained=list(roots);self.nodes=[];self.next_index=len(roots)

    def encode(self,value):
        if isinstance(value,torch.Tensor):
            if id(value)not in self.tags:raise ValueError('Projection expression consumes unowned tensor state')
            return ('tensor',self.tags[id(value)])
        if isinstance(value,(tuple,list)):
            return ('tuple'if isinstance(value,tuple)else'list',tuple(self.encode(v)for v in value))
        return _encode_literal(value)

    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        name=str(op);kwargs=kwargs or{}
        if name not in _OPS or op._schema.is_mutable:
            raise ValueError('Projection expression needs an explicit owner for '+name)
        if name=='aten._to_copy.default':
            if (set(kwargs)-{'dtype','memory_format','device','layout'}
                    or kwargs.get('device',args[0].device)not in(None,args[0].device)
                    or kwargs.get('layout',args[0].layout)not in(None,args[0].layout)):
                raise ValueError('Projection casts cannot move data to a different device or layout')
        encoded_args=tuple(self.encode(v)for v in args)
        encoded_kwargs=tuple((key,self.encode(value))for key,value in kwargs.items())
        output=op(*args,**kwargs)
        if (not isinstance(output,torch.Tensor)or output.device.type!='meta'
                or output.dtype not in (torch.bfloat16,torch.float32)):
            raise ValueError('Projection discovery requires typed metadata tensors, not training bytes')
        self.nodes.append(ProjectionNode(self.next_index,name,encoded_args,encoded_kwargs,tuple(output.shape),output.dtype))
        self.tags[id(output)]=self.next_index;self.next_index+=1;self.retained.append(output)
        return output


@dataclass(frozen=True)
class ProjectionExpression:
    root_names:tuple
    root_shapes:tuple
    root_dtypes:tuple
    forward_nodes:tuple
    backward_nodes:tuple
    output_index:int
    gradient_indices:tuple
    saved_indices:tuple
    sha256:str
    source_adjoint_contract:tuple=()
    runtime_input_names:tuple=()

    def __post_init__(self):
        if (not isinstance(self.runtime_input_names,tuple)
                or len(set(self.runtime_input_names))!=len(self.runtime_input_names)
                or any(name not in self.root_names or name in ('input','output_gradient')
                       for name in self.runtime_input_names)):
            raise ValueError('Projection runtime inputs need unique non-state source roots')

    def provenance(self):
        result=dict(contract='ACTUAL_TYPED_MULTI_INPUT_PROJECTION_AND_ADJOINT_V1',
            roots=[dict(name=name,shape=shape,dtype=str(dtype))for name,shape,dtype in
                   zip(self.root_names,self.root_shapes,self.root_dtypes,strict=True)],
            forward=[vars(node)for node in self.forward_nodes],backward=[vars(node)for node in self.backward_nodes],
            output=self.output_index,gradients=self.gradient_indices,saved=self.saved_indices,
            source_adjoint_contract=self.source_adjoint_contract,
            runtime_PEFT_or_autograd=False,CPU_training_bytes_or_numerical_qualification=False)
        if self.runtime_input_names:result['runtime_input_names']=self.runtime_input_names
        return result


def projection_expression_memory(expression):
    """Conservative physical node lifetimes; no presumed view/alias credit."""
    from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
    def size(shape,dtype):
        shape=(1,)*(max(0,2-len(shape)))+tuple(shape)
        return tiled_interleaved_dram_bytes(shape,dtype,bank_count=8,alignment_bytes=64)
    nodes={node.index:node for node in (*expression.forward_nodes,*expression.backward_nodes)}
    roots=sum(size(shape,dtype)for shape,dtype in zip(expression.root_shapes,expression.root_dtypes,strict=True))
    runtime=sum(size(shape,dtype)for name,shape,dtype in zip(expression.root_names,expression.root_shapes,
        expression.root_dtypes,strict=True)if name in expression.runtime_input_names)
    saved=sum(size(nodes[i].shape,nodes[i].dtype)for i in expression.saved_indices if i in nodes)
    forward=sum(size(n.shape,n.dtype)for n in expression.forward_nodes)
    backward=sum(size(n.shape,n.dtype)for n in expression.backward_nodes)
    return dict(contract='TYPED_PROJECTION_NODE_LIFETIMES_CONSERVATIVE_V1',
        expression_sha256=expression.sha256,root_reserve_bytes=roots,
        runtime_input_root_bytes=runtime,
        retained_saved_node_bytes=saved,forward_all_node_upper_bound_bytes=forward,
        backward_all_node_upper_bound_bytes=backward,
        serial_private_upper_bound_bytes=roots+max(forward,backward),
        alias_or_layout_conversion_credit_bytes=0,estimate_NOT_measured_peak=True)


def dense_projection_expression_memory(canonical,*,sequences,batch_size):
    """All selected caller buckets, serial scratch and retained checkpoints."""
    rows=[];maximum=0
    for sequence in sequences:
        retained=private=runtime=0;selected=[]
        for projection in canonical.projections:
            shape=(batch_size,sequence,projection.weight_out_in.shape[1])
            if projection.dora_magnitude is not None:
                source=projection.dora_source_module
                if projection.lora_dropout_source_module is not None:
                    from .dense_lora_input_dropout import projection_source_for_geometry,select_compiled_tt_lora_dropout_contract
                    source=projection_source_for_geometry(source,shape)
                    expression=select_compiled_tt_lora_dropout_contract(observe_dora_projection(source,input_shape=shape),
                        adapter_dtype=projection.lora_a.dtype,source_storage_layout=projection.source_storage_layout)
                else:expression=compiled_tt_linear_weight_adjoint(observe_dora_projection(source,input_shape=shape))
            elif getattr(projection,'lora_dropout_source_module',None)is not None:
                from .dense_lora_input_dropout import projection_source_for_geometry
                expression=observe_lora_input_dropout_projection(projection_source_for_geometry(
                    projection.lora_dropout_source_module,shape),input_shape=shape)
            elif projection.ia3_scale is not None:
                expression=observe_ia3_projection(projection.ia3_source_module,input_shape=shape)
            elif projection.frozen_source_module is not None:
                expression=observe_frozen_projection(projection.frozen_source_module,input_shape=shape)
            else:continue
            memory=projection_expression_memory(expression)
            retained+=memory['retained_saved_node_bytes'];private=max(private,memory['serial_private_upper_bound_bytes'])
            runtime+=memory['runtime_input_root_bytes']
            selected.append(dict(path=projection.path,**memory))
        if selected:
            total=retained+private+runtime;maximum=max(maximum,total)
            rows.append(dict(batch=batch_size,sequence=sequence,projections=selected,
                all_layer_saved_reserve_bytes=retained,serial_private_MAX_not_SUM_bytes=private,
                all_layer_runtime_inputs_retained_bytes=runtime,
                additional_conservative_reserve_bytes=total))
    # Geometry chains are cached; their bound coefficient roots remain live
    # until the owning graph/frame releases them. Do not give unproven alias
    # or retirement credit for masks bound in previously selected buckets.
    cached_runtime=sum(row['all_layer_runtime_inputs_retained_bytes']for row in rows)
    if rows:maximum=max(row['additional_conservative_reserve_bytes']-
        row['all_layer_runtime_inputs_retained_bytes']+cached_runtime for row in rows)
    return None if not rows else dict(contract='DENSE_TYPED_PROJECTION_WORKSPACE_V1',buckets=rows,
        cached_bucket_runtime_inputs_upper_bound_bytes=cached_runtime,
        additional_conservative_reserve_bytes=maximum,existing_owner_reserves_not_subtracted=True,
        estimate_NOT_measured_peak=True)


def compiled_tt_linear_weight_adjoint(expression):
    """Preserve the existing accepted BF16-only source Linear selector."""
    return _compiled_tt_linear_weight_adjoint(expression,parameter_dtype=torch.bfloat16)


def compiled_tt_fp32_linear_weight_adjoint(expression):
    """FP32 source-first VJP candidate; separate Original-TT evidence required.

    Only actual A/B Linear weight gradients with unique forward/source ancestry
    are selected. Input derivatives, coefficient multiplication, source casts,
    scale rounding and all other reductions remain the literal recorded tape.
    This is NOT qualification inferred from the accepted BF16 contract.
    """
    return _compiled_tt_linear_weight_adjoint(expression,parameter_dtype=torch.float32)


def compiled_tt_observed_linear_weight_adjoint(expression, *, parameter_roles):
    """Select source-first VJPs for explicitly observed full Linear roots.

    This extends the existing A/B ancestry proof to module parameter ports and
    the actual bias-bearing addmm spelling. It never selects arbitrary matrix
    gradients or changes forward, input, or bias derivatives. Independent TT
    component evidence is required for each precision/execution contract.
    """
    roles=tuple(parameter_roles)
    if not roles or len(roles)!=len(set(roles)):
        raise ValueError('Observed Linear requires unique actual parameter roles')
    if any(role not in expression.root_names for role in roles):
        raise ValueError('Observed Linear role is absent from the actual source roots')
    dtypes={expression.root_dtypes[expression.root_names.index(role)]for role in roles}
    if len(dtypes)!=1:
        raise ValueError('Observe distinct Linear precision contracts separately')
    return _compiled_tt_linear_weight_adjoint(expression,parameter_dtype=dtypes.pop(),
        parameter_roles=roles,allow_addmm=True)


def compiled_tt_observed_linear_bias_adjoint(expression, *, parameter_roles):
    """Keep an actual FP32 Linear bias sum on the source's 2D input owner.

    Real14221 source TTIR/TTNN reduces [B*S,N] over dim0. The literal meta
    view->sum->view tape folds to a different [B,S,N] reduction in this SDK.
    An existing preparation DATA boundary retains the original physical
    reduction geometry. Arithmetic, sum dtype/order and BF16 paths are intact.
    """
    roles=tuple(parameter_roles)
    if not roles or len(roles)!=len(set(roles)):
        raise ValueError('Linear bias source proof needs unique actual parameter roles')
    if any(proof[-1]==_SOURCE_BIAS_2D_DATA for proof in expression.source_adjoint_contract):
        raise ValueError('Linear bias source boundary is already selected')
    nodes={node.index:node for node in (*expression.forward_nodes,*expression.backward_nodes)}
    views={'aten.view.default','aten._unsafe_view.default','aten.reshape.default',
           'aten.alias.default','aten.detach.default'}
    def tensor(value):
        if value[0]!='tensor':raise ValueError('Linear bias source proof lost tensor ancestry')
        return value[1]
    def origin(index):
        visited=set()
        while index in nodes and nodes[index].operator in views:
            if index in visited:raise ValueError('Cyclic Linear bias source ancestry')
            visited.add(index);index=tensor(nodes[index].args[0])
        return index
    gradients=dict(expression.gradient_indices)
    incoming=expression.root_names.index('output_gradient')
    incoming_shape=expression.root_shapes[incoming]
    proofs=[]
    for role in roles:
        if role not in expression.root_names or role not in gradients:
            raise ValueError('Linear bias source proof needs its actual trainable root and VJP')
        root=expression.root_names.index(role);shape=expression.root_shapes[root]
        if (len(shape)!=1 or expression.root_dtypes[root]!=torch.float32
                or expression.root_dtypes[incoming]!=torch.float32 or incoming_shape[-1]!=shape[0]):
            raise ValueError('Linear bias source boundary requires its actual Float32 vector contract')
        matches=[call for call in expression.forward_nodes
            if call.operator=='aten.addmm.default'and len(call.args)==3
            and call.args[0]==('tensor',root)
            and all(key in('alpha','beta')and value==('literal',1)for key,value in call.kwargs)]
        if len(matches)!=1 or origin(expression.output_index)!=matches[0].index:
            raise ValueError('Bias reduction lacks unique direct actual Linear forward ancestry')
        reduction=nodes.get(origin(gradients[role]))
        if (reduction is None or reduction.operator!='aten.sum.dim_IntList' or reduction.kwargs
                or len(reduction.args)!=3
                or reduction.args[1]not in(('list',(('literal',0),)),('tuple',(('literal',0),)))
                or reduction.args[2]!=('literal',True)or reduction.dtype!=torch.float32
                or reduction.shape!=(1,shape[0])):
            raise ValueError('Bias source boundary requires the literal flattened row sum/VJP')
        index=tensor(reduction.args[0])
        if index==incoming and len(incoming_shape)==2:
            continue  # Already the actual source 2D DATA owner, no new boundary.
        flat=nodes.get(index)
        if (flat is None or flat.operator not in views or flat.kwargs
                or flat.dtype!=torch.float32 or len(flat.shape)!=2
                or flat.shape[-1]!=shape[0]or origin(index)!=incoming):
            raise ValueError('Bias sum does not consume the original output-gradient flatten')
        import math
        if flat.shape[0]!=math.prod(incoming_shape[:-1]):
            raise ValueError('Bias source flatten changed original B/S reduction geometry')
        proofs.append((role,index,reduction.index,matches[0].index,_SOURCE_BIAS_2D_DATA))
    if not proofs:return expression
    updated=replace(expression,source_adjoint_contract=expression.source_adjoint_contract+tuple(proofs),sha256='')
    return replace(updated,sha256=hashlib.sha256(json.dumps(updated.provenance(),sort_keys=True,default=str).encode()).hexdigest())


def _compiled_tt_linear_weight_adjoint(expression,*,parameter_dtype,
                                       parameter_roles=('a','b'),allow_addmm=False):
    """Bind only literal A/B Linear ancestry to its actual TT adjoint order.

    This does not rewrite general matmuls, input adjoints or magnitude norms.
    A matched component is still required before native admission.
    """
    if parameter_dtype not in(torch.bfloat16,torch.float32):
        raise ValueError('Source Linear adjoint requires its actual BF16 or FP32 parameter dtype')
    if expression.source_adjoint_contract:raise ValueError('Projection already has a selected source adjoint contract')
    nodes={node.index:node for node in (*expression.forward_nodes,*expression.backward_nodes)}
    forward={node.index:node for node in expression.forward_nodes}
    views={'aten.view.default','aten._unsafe_view.default','aten.reshape.default',
           'aten.alias.default','aten.detach.default'}
    def tensor(value):
        if value[0]!='tensor':raise ValueError('Linear adjoint needs actual tensor ancestry')
        return value[1]
    def origin(index):
        while index in nodes and nodes[index].operator in views:index=tensor(nodes[index].args[0])
        return index
    selected={};proofs=[]
    for role in parameter_roles:
        root=expression.root_names.index(role);shape=expression.root_shapes[root]
        if expression.root_dtypes[root]!=parameter_dtype:
            raise ValueError('Source Linear weight adjoint differs from actual parameter-root precision')
        gradients=[index for name,index in expression.gradient_indices if name==role]
        if len(gradients)!=1:raise ValueError('Linear adjoint requires one actual parameter gradient')
        output=gradients[0]
        if nodes[output].shape!=shape:raise ValueError('Linear gradient differs from its original parameter')
        index=output;visited=set()
        while index in nodes and nodes[index].operator in views|{'aten.t.default'}:
            if index in visited:raise ValueError('Cyclic linear-gradient ancestry')
            visited.add(index);index=tensor(nodes[index].args[0])
        node=nodes.get(index)
        if (node is None or node.operator!='aten.mm.default'or node.kwargs or len(node.args)!=2
                or node.shape!=shape or node.dtype!=parameter_dtype):
            raise ValueError('Unmatched original typed Linear weight-adjoint topology')
        incoming=nodes.get(tensor(node.args[0]))
        if incoming is None or incoming.operator!='aten.t.default':
            raise ValueError('Linear weight adjoint must expose its original transposed arrival')
        source=origin(tensor(node.args[1]));matches=[]
        for call in expression.forward_nodes:
            if call.operator=='aten.mm.default'and len(call.args)==2:
                input_argument,weight_argument=call.args
            elif allow_addmm and call.operator=='aten.addmm.default'and len(call.args)==3:
                if any(key not in('alpha','beta')or value!=('literal',1)
                       for key,value in call.kwargs):
                    raise ValueError('Observed Linear addmm requires original unit alpha/beta')
                _,input_argument,weight_argument=call.args
            else:continue
            weight=forward.get(tensor(weight_argument))
            if (weight is not None and weight.operator=='aten.t.default'
                    and tensor(weight.args[0])==root and origin(tensor(input_argument))==source):
                matches.append(call.index)
        if len(matches)!=1 or index in selected:
            raise ValueError('Linear weight gradient lacks unique actual forward/source ancestry')
        selected[index]=replace(node,operator=_SOURCE_FIRST)
        proofs.append((role,index,matches[0],root,
            'SOURCE_FIRST_BF16_LINEAR_WEIGHT_VJP_V1'if parameter_dtype==torch.bfloat16
            else'SOURCE_FIRST_FP32_LINEAR_WEIGHT_VJP_CANDIDATE_V1'))
    updated=replace(expression,backward_nodes=tuple(selected.get(node.index,node)for node in expression.backward_nodes),
                    source_adjoint_contract=tuple(proofs),sha256='')
    return replace(updated,sha256=hashlib.sha256(json.dumps(updated.provenance(),sort_keys=True,default=str).encode()).hexdigest())


def observe_dora_projection(module,*,input_shape,input_dtype=torch.bfloat16):
    """Observe actual selected DoRA semantics; no checkpoint/model-name branch."""
    from .packed_state import _active_adapter
    adapter=_active_adapter(module)
    if (not getattr(module,'use_dora',{}).get(adapter,False)or getattr(module,'merged',False)
            or getattr(module,'disable_adapters',False)):
        raise ValueError('Projection discovery requires the actual active unmerged DoRA module')
    dropout=module.lora_dropout[adapter]
    from .training_dropout import ExplicitMaskDropout
    coefficient=type(dropout)is ExplicitMaskDropout
    if not isinstance(dropout,torch.nn.Identity)and not coefficient:
        raise ValueError('Stochastic projection discovery needs its source RNG owner')
    runtime=()
    if coefficient:
        if (dropout.mask.dtype!=torch.float32 or tuple(dropout.shape)!=tuple(input_shape)
                or dropout.mask.requires_grad):
            raise ValueError('DoRA dropout requires the actual original FP32 coefficient caller geometry')
        paths=[name for name,value in module.named_buffers()if value is dropout.mask]
        if len(paths)!=1:raise ValueError('DoRA coefficient needs a unique actual original source path')
        runtime=(('dropout_coefficient',paths[0],dropout.mask),)
    base=module.get_base_layer()
    selected=[('weight',base.weight),('a',module.lora_A[adapter].weight),
              ('b',module.lora_B[adapter].weight),('magnitude',module.lora_magnitude_vector[adapter].weight)]
    if base.bias is not None:selected.append(('bias',base.bias))
    if any(value.dtype not in((torch.bfloat16,torch.float32)if coefficient else(torch.bfloat16,))
            for _,value in selected):
        raise ValueError('Projection discovery requires its actual source-typed parameter contract')
    return _observe_projection(module,selected,input_shape=input_shape,input_dtype=input_dtype,runtime_buffers=runtime)


def observe_ia3_projection(module,*,input_shape,input_dtype=torch.bfloat16):
    """Record actual PEFT scaling with its original FP32 parameter shape."""
    from .packed_state import _active_adapter
    adapter=_active_adapter(module)
    if (not hasattr(module,'ia3_l')or adapter not in module.ia3_l
            or getattr(module,'merged',False)or getattr(module,'disable_adapters',False)):
        raise ValueError('Projection discovery requires its actual active unmerged IA3 module')
    base=module.get_base_layer();scale=module.ia3_l[adapter]
    expected=(1,module.in_features)if module.is_feedforward else(module.out_features,1)
    if tuple(scale.shape)!=expected or scale.dtype!=torch.float32 or not scale.requires_grad:
        raise ValueError('IA3 discovery requires its actual original FP32 scale geometry')
    selected=[('weight',base.weight),('ia3',scale)]
    if base.bias is not None:selected.append(('bias',base.bias))
    if any(value.dtype!=torch.bfloat16 or value.requires_grad for name,value in selected if name!='ia3'):
        raise ValueError('IA3 discovery requires its explicitly frozen BF16 base operands')
    return _observe_projection(module,selected,input_shape=input_shape,input_dtype=input_dtype)


def observe_frozen_projection(module,*,input_shape,input_dtype=torch.bfloat16):
    """Observe the actual frozen projection and ONLY its input derivative.

    Explicit Float32 input preserves the source's Float32 weight/bias and
    recorded forward/dX operations. This grants no full-model admission. The
    default BF16 callable and tape are unchanged; no parameter VJP is added.
    """
    if hasattr(module,'lora_A')or hasattr(module,'ia3_l'):
        raise ValueError('Frozen projection discovery cannot discard an adapter callable')
    base=module.get_base_layer()if hasattr(module,'get_base_layer')else module
    selected=[('weight',base.weight)]
    if getattr(base,'bias',None)is not None:selected.append(('bias',base.bias))
    if input_dtype not in (torch.bfloat16,torch.float32):
        raise ValueError('Frozen projection requires an actual BF16 or Float32 input contract')
    if any(value.requires_grad or value.dtype!=input_dtype for _,value in selected):
        raise ValueError('Frozen projection requires its actual explicitly frozen source-typed operands')
    return _observe_projection(module,selected,input_shape=input_shape,input_dtype=input_dtype)


def observe_lora_input_dropout_projection(module,*,input_shape,input_dtype=torch.bfloat16):
    """Actual PEFT LoRA callable with its explicit original FP32 input port.

    The existing original-ordinal controller supplies coefficient WORDS. This
    recorder neither draws RNG nor inserts a cast to make mixed dtype matmuls
    executable on a different backend. A/B precision and PEFT's final cast are
    recorded exactly; TT numerical qualification remains an independent gate.
    """
    from .packed_state import _active_adapter
    from .training_dropout import ExplicitMaskDropout
    adapter=_active_adapter(module)
    if (getattr(module,'merged',False)or getattr(module,'disable_adapters',False)
            or getattr(module,'use_dora',{}).get(adapter,False)
            or adapter in getattr(module,'lora_variant',{})):
        raise ValueError('LoRA input dropout requires its actual active unmerged ordinary/rsLoRA callable')
    dropout=module.lora_dropout[adapter]
    if (type(dropout)is not ExplicitMaskDropout or dropout.mask.dtype!=torch.float32
            or tuple(dropout.shape)!=tuple(input_shape)or dropout.mask.requires_grad):
        raise ValueError('LoRA input dropout needs the actual original FP32 coefficient buffer and caller geometry')
    base=module.get_base_layer()
    selected=[('weight',base.weight),('a',module.lora_A[adapter].weight),('b',module.lora_B[adapter].weight)]
    if base.bias is not None:selected.append(('bias',base.bias))
    if base.weight.requires_grad or any(value.dtype not in(torch.bfloat16,torch.float32)for _,value in selected):
        raise ValueError('LoRA input dropout needs frozen base and explicitly typed source parameter roots')
    if not all(value.requires_grad for role,value in selected if role in('a','b')):
        raise ValueError('LoRA input dropout requires both actual selected trainable linear operands')
    buffer_names=[name for name,value in module.named_buffers()if value is dropout.mask]
    if len(buffer_names)!=1:raise ValueError('LoRA coefficient buffer requires a unique actual source path')
    return _observe_projection(module,selected,input_shape=input_shape,input_dtype=input_dtype,
        runtime_buffers=(('dropout_coefficient',buffer_names[0],dropout.mask),))


def _observe_projection(module,selected,*,input_shape,input_dtype,runtime_buffers=()):
    """One metadata-only recorder; numerical policy belongs to the caller."""
    from .dense_input_edges import _isolated_modules
    if (not isinstance(input_shape,tuple)or len(input_shape)not in (2,3)
            or any(type(n)is not int or n<1 for n in input_shape)):
        raise ValueError('Projection discovery needs its actual caller shape, without flattening')
    actual=dict(module.named_parameters());names={id(value):name for name,value in actual.items()}
    # Isolate module flags/hooks/caches; original weights are never copied or
    # mutated, and are replaced by shape-only meta tensors during observation.
    view=_isolated_modules(module)
    for child in view.modules():
        if hasattr(child,'_dora_cache'):child._dora_cache={}
    view.train()
    x=torch.empty(input_shape,device='meta',dtype=input_dtype,requires_grad=True)
    root_values=[x];root_names=['input'];replacements={};gradient_names=['input'];gradient_values=[x]
    for role,value in selected:
        shadow=torch.empty(tuple(value.shape),device='meta',dtype=value.dtype,requires_grad=value.requires_grad)
        root_names.append(role);root_values.append(shadow);replacements[names[id(value)]]=shadow
        if value.requires_grad:gradient_names.append(role);gradient_values.append(shadow)
    # Inactive adapters are isolated too. They are not execution roots and may
    # not silently participate in the selected callable's observed operations.
    for name,value in actual.items():
        if name not in replacements:
            replacements[name]=torch.empty(tuple(value.shape),device='meta',dtype=value.dtype,requires_grad=False)
    names=set(root_names);runtime_names=[];buffer_values=dict(module.named_buffers())
    for role,name,value in runtime_buffers:
        if (not isinstance(role,str)or not role or role in names or role=='output_gradient'
                or name not in buffer_values or buffer_values[name]is not value
                or value.requires_grad or value.dtype not in(torch.bfloat16,torch.float32)):
            raise ValueError('Projection runtime input requires its unique actual typed buffer')
        shadow=torch.empty(tuple(value.shape),device='meta',dtype=value.dtype,requires_grad=False)
        root_names.append(role);root_values.append(shadow);replacements[name]=shadow
        runtime_names.append(role);names.add(role)
    for name,value in buffer_values.items():
        if name not in replacements:
            replacements[name]=torch.empty(tuple(value.shape),device='meta',dtype=value.dtype,requires_grad=False)
    dy=torch.empty((*input_shape[:-1],module.out_features),device='meta',dtype=input_dtype)
    root_names.append('output_gradient');root_values.append(dy)
    record=_Record(root_values)
    with torch.enable_grad(),record:
        output=torch.func.functional_call(view,replacements,(x,),strict=True)
        end=len(record.nodes);forward_output=record.tags[id(output)]
        gradients=torch.autograd.grad(output,tuple(gradient_values),dy)
        gradient_indices=tuple((name,record.tags[id(value)])for name,value in zip(gradient_names,gradients,strict=True))
    forward=tuple(record.nodes[:end]);backward=tuple(record.nodes[end:])
    produced={node.index for node in backward}
    needed=set().union(*(node.references for node in backward)) - produced - {len(root_values)-1}
    needed.update(index for _,index in gradient_indices if index not in produced and index!=len(root_values)-1)
    expression=ProjectionExpression(tuple(root_names),tuple(tuple(value.shape)for value in root_values),
        tuple(value.dtype for value in root_values),forward,backward,forward_output,gradient_indices,tuple(sorted(needed)),'',
        runtime_input_names=tuple(runtime_names))
    identity=hashlib.sha256(json.dumps(expression.provenance(),sort_keys=True,default=str).encode()).hexdigest()
    return replace(expression,sha256=identity)


@dataclass(frozen=True)
class ProjectionExpressionCheckpoint:
    expression_sha256:str
    generation:int
    bindings:tuple
    runtime_input_versions:tuple=()

    @property
    def tensors(self):return tuple(value for _,value in self.bindings)

    def rebind(self,boundary):
        self.require_unchanged_runtime_inputs()
        values=tuple(boundary(self.tensors))
        if len(values)!=len(self.bindings)or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
                for a,b in zip(self.tensors,values,strict=True)):
            raise ValueError('Projection checkpoint boundary changed actual saved tensor metadata')
        bindings=tuple((index,value)for (index,_),value in zip(self.bindings,values,strict=True))
        current=dict(bindings)
        versions=tuple((index,current[index]._version)for index,_ in self.runtime_input_versions)
        return replace(self,bindings=bindings,runtime_input_versions=versions)

    def require_unchanged_runtime_inputs(self):
        current=dict(self.bindings)
        if any(index not in current or current[index]._version!=version
               for index,version in self.runtime_input_versions):
            raise RuntimeError('Projection runtime coefficient changed before its saved adjoint completed')


class ProjectionExpressionOwner:
    """Literal device operation replay, with a single evolving state generation."""
    def __init__(self,expression,*,device,boundary=lambda values:values):
        self.expression=expression;self.device=torch.device(device);self.boundary=boundary
        self.generation=0;self.current=None;self.pending=None
        if self.device.type not in ('cpu','xla'):raise ValueError('Projection owner requires its actual CPU diagnostic or XLA device')
        self.initialized_literals={}
        if self.device.type=='xla':
            from .segmented_resident_engine import building_symbolic_streamed_graph,stream_initialized_input

            if building_symbolic_streamed_graph():
                cpu=torch.device('cpu')
                for node in (*expression.forward_nodes,*expression.backward_nodes):
                    if node.operator not in ('aten.eye.default','aten.eye.m') or node.references:
                        continue
                    args=tuple(_decode(value,{},cpu) for value in node.args)
                    kwargs={name:_decode(value,{},cpu) for name,value in node.kwargs}
                    # The observed identity contains only exact zero and one words.
                    # Bind the original operand before Resident command recording.
                    literal=_OPS[node.operator](*args,**dict(kwargs,device=cpu))
                    self.initialized_literals[node.index]=stream_initialized_input(
                        'dense.projection.identity',literal,self.device)
        self.source_boundary_nodes=frozenset(proof[1]for proof in expression.source_adjoint_contract
            if proof[-1]==_SOURCE_BIAS_2D_DATA)
        backward={node.index:node for node in expression.backward_nodes}
        if any(index not in backward or len(backward[index].shape)!=2
                or backward[index].dtype!=torch.float32 for index in self.source_boundary_nodes):
            raise ValueError('Linear bias DATA boundary lost its typed backward flatten')

    def refresh(self,values):
        if self.pending is not None:raise RuntimeError('Projection generation still has an unconsumed backward')
        expected=set(self.expression.root_names)-{'input','output_gradient',*self.expression.runtime_input_names}
        if set(values)!=expected:raise ValueError('Projection state must represent every typed source root')
        for name,value in values.items():self._check(name,value)
        self.current=dict(values);self.generation+=1

    def _check(self,name,value):
        index=self.expression.root_names.index(name)
        if (tuple(value.shape)!=self.expression.root_shapes[index]or value.dtype!=self.expression.root_dtypes[index]
                or value.device!=self.device):raise ValueError('Projection root changed its actual caller ABI: '+name)

    def _execute(self,nodes,bindings,*,input_arrival=None):
        for node in nodes:
            if node.index in self.initialized_literals:
                value=self.initialized_literals[node.index]
            elif input_arrival is not None and node.index==input_arrival[0]:
                previous,reverse=input_arrival[1:]
                first,second=(_decode(v,bindings,self.device)for v in node.args)
                if reverse:first,second=second,first
                value=(previous+first)+second
            else:
                value=_OPS[node.operator](*(_decode(v,bindings,self.device)for v in node.args),
                    **{name:_decode(v,bindings,self.device)for name,v in node.kwargs})
            if tuple(value.shape)!=node.shape or value.dtype!=node.dtype or value.device!=self.device:
                raise ValueError('Projection replay changed recorded shape, precision or device')
            if node.index in self.source_boundary_nodes:
                completed=tuple(self.boundary((value,)))
                if (len(completed)!=1 or completed[0].shape!=value.shape
                        or completed[0].dtype!=value.dtype or completed[0].device!=value.device
                        or completed[0].stride()!=value.stride()):
                    raise ValueError('Linear bias DATA boundary changed its original 2D operand')
                value=completed[0]
            bindings[node.index]=value

    @torch.no_grad()
    def forward(self,source,*,save_backward=True,runtime_inputs=None):
        if self.current is None or self.pending is not None:raise RuntimeError('Projection forward needs idle current state')
        self._check('input',source)
        supplied={}if runtime_inputs is None else runtime_inputs
        if not isinstance(supplied,dict)or set(supplied)!=set(self.expression.runtime_input_names):
            raise ValueError('Projection invocation needs every declared runtime input and no hidden state')
        for name,value in supplied.items():
            self._check(name,value)
            if value.requires_grad or not value.is_contiguous():
                raise ValueError('Projection runtime input must preserve its nontrainable contiguous source port')
        bindings={self.expression.root_names.index(name):value for name,value in self.current.items()}
        bindings.update((self.expression.root_names.index(name),value)for name,value in supplied.items())
        bindings[0]=source;self._execute(self.expression.forward_nodes,bindings)
        indices=self.expression.saved_indices
        values=tuple(self.boundary((bindings[self.expression.output_index],*(bindings[index]for index in indices))))
        expected=(bindings[self.expression.output_index],*(bindings[index]for index in indices))
        if len(values)!=len(expected)or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
                for a,b in zip(expected,values,strict=True)):
            raise ValueError('Projection forward boundary changed its completed tensor metadata')
        if save_backward:
            bindings=tuple(zip(indices,values[1:],strict=True))
            retained=dict(bindings)
            runtime_indices={self.expression.root_names.index(name)for name in self.expression.runtime_input_names}
            versions=tuple((index,retained[index]._version)for index in sorted(runtime_indices&retained.keys()))
            self.pending=ProjectionExpressionCheckpoint(self.expression.sha256,self.generation,bindings,versions)
        return values[0]

    @torch.no_grad()
    def backward(self,gradient,*,accumulated=None,reverse_input_arrivals=False):
        saved=self.pending
        if saved is None or saved.generation!=self.generation or saved.expression_sha256!=self.expression.sha256:
            raise RuntimeError('Projection adjoint requires its unchanged actual forward generation')
        saved.require_unchanged_runtime_inputs()
        self._check('output_gradient',gradient)
        arrival=None
        if type(reverse_input_arrivals)is not bool:
            raise ValueError('Input branch arrival order must be explicitly typed')
        if accumulated is not None:
            self._check('input',accumulated)
            nodes={node.index:node for node in self.expression.backward_nodes}
            index=dict(self.expression.gradient_indices)['input']
            while nodes[index].operator in ('aten.view.default','aten._unsafe_view.default','aten.reshape.default'):
                index=nodes[index].args[0][1]
            node=nodes[index]
            if (node.operator!='aten.add.Tensor'or len(node.args)!=2 or node.kwargs
                    or any(value[0]!='tensor'for value in node.args)):
                raise ValueError('Projection input accumulation lacks its actual terminal branch join')
            arrival=(index,accumulated.reshape(node.shape),reverse_input_arrivals)
        elif reverse_input_arrivals:
            raise ValueError('Standalone adjoint preserves its recorded branch order')
        bindings=dict(saved.bindings);bindings[len(self.expression.root_names)-1]=gradient
        self._execute(self.expression.backward_nodes,bindings,input_arrival=arrival)
        names=tuple(name for name,_ in self.expression.gradient_indices)
        expected=tuple(bindings[index]for _,index in self.expression.gradient_indices)
        values=tuple(self.boundary(expected))
        if len(values)!=len(expected)or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
                for a,b in zip(expected,values,strict=True)):
            raise ValueError('Projection backward boundary changed its completed tensor metadata')
        self.pending=None
        return dict(zip(names,values,strict=True))

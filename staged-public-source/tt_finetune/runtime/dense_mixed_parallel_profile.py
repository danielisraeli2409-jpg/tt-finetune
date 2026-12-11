"""Actual-consumer mixed BF16/FP32 parallel profile, never model-name routing.

Read-only semantic discovery and conservative resource admission. No CPU
decoder/training, reference artifacts or checkpoint support labels are used.
Selection is not whole-model numerical/lifecycle acceptance.
"""
from .physical_memory_policy import (
    PARALLEL_AFFINE_STORAGE,
    allocator_driven_public_training,
    estimated_memory_rejected,
    planning_capacity_bytes,
)
from dataclasses import dataclass
from contextlib import ExitStack
import hashlib
import inspect
import json
import math
import operator
from types import FunctionType, SimpleNamespace

import torch
import torch.nn.functional as F

from .dense_input_edges import _isolated_modules, observe_dense_input_edges
from .dense_promoted_observation import require_promoted_gelu_new, observe_promoted_plain_output
from .rotary_compiler_lowering import _literal_split_half

CONTRACT='original_tt_mixed_phase_parallel_shared_affine_v1'


def is_mixed_parallel_candidate(model,canonical):
    from .dense_batch_geometry import mixed_parallel_topology

    return (mixed_parallel_topology(canonical)
        and any(type(m) is torch.nn.Dropout and m.p>0 for m in model.modules()))


def _fx_signature(function):
    # The SDK's eager-only high-dimensional matmul override calls len(shape),
    # which is invalid on FX Proxy. Original compiled tracing bypasses that
    # override (is_compiling=True). Isolate only this known eager mode for this
    # read-only helper trace; restore the exact stack even on rejection. Never
    # change a live training/compilation mode or replace an unknown override.
    with ExitStack() as stack:
        modes=torch.overrides._get_current_function_mode_stack()
        for mode in reversed(modes):
            if (type(mode).__module__,type(mode).__name__)!=('tt_torch.torch_overrides','TorchFunctionOverride'):
                raise ValueError('mixed helper tracing does not own the active function mode')
            stack.enter_context(torch.overrides._pop_mode_temporarily())
        graph=torch.fx.symbolic_trace(function).graph
    inputs=[n for n in graph.nodes if n.op=='placeholder'];visited=set()
    allowed=(getattr,operator.getitem,operator.floordiv,operator.neg,operator.mul,operator.add,
        torch.cat,torch.matmul,F.softmax,F.dropout)
    def encode(value):
        if isinstance(value,torch.fx.Node):
            visited.add(value)
            if value in inputs:return ('input',inputs.index(value))
            if value.op=='call_function' and value.target in allowed:
                name=value.target.__module__+'.'+value.target.__qualname__
                return (name,encode(value.args),encode(dict(value.kwargs)))
            if value.op=='call_method' and value.target in ('unsqueeze','transpose','contiguous','to'):
                return (value.target,encode(value.args),encode(dict(value.kwargs)))
            raise ValueError('unrepresented mixed parallel helper operation')
        if isinstance(value,(list,tuple)):return tuple(encode(x) for x in value)
        if isinstance(value,dict):return tuple((k,encode(v)) for k,v in sorted(value.items()))
        if isinstance(value,slice):return ('slice',encode(value.start),encode(value.stop),encode(value.step))
        if value is Ellipsis:return ('ellipsis',)
        if isinstance(value,torch.dtype):return str(value)
        if value is None or type(value) in (int,float,str,bool):return value
        raise ValueError('unrepresented helper captured state')
    output,=[n for n in graph.nodes if n.op=='output']
    signature=encode(output.args)
    # repeat_kv(group=1) unpacks shape before returning the original tensor.
    # Those dead integer metadata reads are not numerical operations. Reject
    # every other unused operation rather than silently dropping arbitrary math.
    for node in set(graph.nodes)-{output}-visited:
        shape_read=(node.op=='call_function' and node.target is getattr and len(node.args)==2
            and node.args[0] in inputs and node.args[1]=='shape')
        shape_index=(node.op=='call_function' and node.target is operator.getitem and len(node.args)==2
            and type(node.args[1]) is int and isinstance(node.args[0],torch.fx.Node)
            and node.args[0].op=='call_function' and node.args[0].target is getattr
            and node.args[0].args[0] in inputs and node.args[0].args[1]=='shape')
        if not (shape_read or shape_index):raise ValueError('helper has unused/unowned graph operations')
    return signature


def _attention_helpers(attention,dimension):
    function=inspect.unwrap(getattr(attention.forward,'__func__',attention.forward))
    namespace=function.__globals__
    helper=namespace.get('apply_rotary_pos_emb');eager=namespace.get('eager_attention_forward')
    if not callable(helper) or not callable(eager) or getattr(attention,'num_key_value_groups',None)!=1:
        raise ValueError('mixed parallel requires actual observable split helper and MHA eager consumer')
    ns=dict(helper.__globals__)
    if 'rotate_half' not in ns:raise ValueError('split position helper has no actual permutation')
    ns['rotate_half']=inspect.unwrap(ns['rotate_half'])
    isolated=FunctionType(helper.__code__,ns,helper.__name__,helper.__defaults__,helper.__closure__)
    def actual(q,k,c,s):return isolated(q,k,c,s)
    def literal(q,k,c,s):
        c=c.unsqueeze(1);s=s.unsqueeze(1)
        return q*c+_literal_split_half(q)*s,k*c+_literal_split_half(k)*s
    position=_fx_signature(actual)
    if position!=_fx_signature(literal):raise ValueError('actual position helper is not literal split-half multiply/add')
    module=SimpleNamespace(num_key_value_groups=1,training=True)
    scale=dimension**-.5
    def score(q,k,v,mask):return eager(module,q,k,v,mask,scaling=scale,dropout=0.)
    def expected(q,k,v,mask):
        weights=torch.matmul(q,k.transpose(2,3))*scale
        weights=weights+mask[:,:,:,:k.shape[-2]]
        weights=F.softmax(weights,dim=-1,dtype=torch.float32).to(q.dtype)
        weights=F.dropout(weights,p=0.,training=True)
        out=torch.matmul(weights,v).transpose(1,2).contiguous()
        return out,weights
    arithmetic=_fx_signature(score)
    if arithmetic!=_fx_signature(expected):raise ValueError('actual eager helper differs from represented typed logical attention')
    return dict(position_graph_sha256=hashlib.sha256(repr(position).encode()).hexdigest(),
        attention_graph_sha256=hashlib.sha256(repr(arithmetic).encode()).hexdigest(),
        attention_caller_sha256=hashlib.sha256(inspect.getsource(function).encode()).hexdigest(),
        score_scale=scale,algorithm='typed_logical_eager_with_distinct_SDK_loss_forward',numerical_accepted=False)


def _observe_transport(attention,attributes,*,heads,dimension,hidden,batch_size=1):
    """Channel/head/token-distinct transport to actual score, no real GEMM."""
    from torch.overrides import TorchFunctionMode
    class Score(BaseException):pass
    captured=[]
    class Probe(TorchFunctionMode):
        def __torch_function__(self,function,types,args=(),kwargs=None):
            if function is torch.matmul:
                captured.append(args[:2])
                if batch_size==1 or len(captured)==2:
                    raise Score()
            return function(*args,**(kwargs or {}))
    class Projection(torch.nn.Module):
        def __init__(self,value):super().__init__();self.value=value
        def forward(self,x):return self.value
    for tokens in (2,3):
        captured.clear()
        view=_isolated_modules(attention);view.train();sources={}
        for index,(role,path) in enumerate(attributes.items()):
            value=((torch.arange(batch_size*tokens*heads*dimension).reshape(batch_size,tokens,-1)%23)-11+index).bfloat16()/8
            sources[role]=value.reshape(batch_size,tokens,heads,dimension).transpose(1,2)
            parent,_,slot=path.rpartition('.')
            (view.get_submodule(parent) if parent else view)._modules[slot]=Projection(value)
        phase=torch.arange(batch_size*tokens*32).reshape(batch_size,tokens,32).float()/17
        c,s=phase.cos().bfloat16(),phase.sin().bfloat16()
        mask=torch.zeros(batch_size,1,tokens,tokens,dtype=torch.bfloat16)
        if batch_size>1:
            for batch in range(batch_size):
                mask[batch,0,:,(batch+1)%tokens]=-1.-batch
        values=dict(hidden_states=torch.zeros(batch_size,tokens,hidden,dtype=torch.bfloat16),
            position_embeddings=(c,s),attention_mask=mask,
            cache_position=torch.arange(tokens),position_ids=torch.arange(tokens).expand(batch_size,tokens),
            past_key_value=None,past_key_values=None,output_attentions=False,use_cache=False)
        signature=inspect.signature(view.forward)
        try:
            with torch.no_grad(),torch.random.fork_rng(devices=[]),Probe():
                view(**{n:values[n] for n in signature.parameters if n in values})
        except Score:pass
        if len(captured)!=(1 if batch_size==1 else 2):
            raise ValueError('actual mixed consumer did not reach its eager score/value boundaries')
        def position(value):
            prefix=value[...,:32]
            return torch.cat((prefix*c.unsqueeze(1)+_literal_split_half(prefix)*s.unsqueeze(1),value[...,32:]),-1)
        q,k=captured[0];expected=(position(sources['q']),position(sources['k']).transpose(2,3))
        if not all(_same_tensor(a,b) for a,b in zip((q,k),expected,strict=True)):
            raise ValueError('actual mixed Q/K transport differs from separate heads/partial-split position')
        if batch_size>1:
            score=torch.matmul(*expected)*dimension**-.5
            weights=F.softmax(score+mask,dim=-1,dtype=torch.float32).to(q.dtype)
            if not all(_same_tensor(a,b) for a,b in zip(captured[1],(weights,sources['v']),strict=True)):
                raise ValueError('actual mixed batched mask/probability/value boundaries differ')
    return dict(distinct_transport_probes=[2,3],actual_separate_MHA_partial_prefix=True)


def _observe_execution(attention,attributes,descriptor,mask):
    from .dense_attention_semantics import _ExecutionObservation,observe_attention_execution_contract
    class MixedObserver(_ExecutionObservation):
        def __torch_dispatch__(self,function,types,args=(),kwargs=None):
            if str(function)=='aten.bmm.default' and self.first_score is None:
                q,k=args[:2]
                if (q.shape!=(descriptor.attention_heads,2,descriptor.head_dimension)
                        or k.shape!=(descriptor.attention_heads,descriptor.head_dimension,2)
                        or q.dtype!=torch.bfloat16 or k.dtype!=torch.bfloat16
                        or not torch.equal(q,torch.ones_like(q)) or not torch.equal(k,torch.ones_like(k))):
                    raise ValueError('mixed identity-position score changed actual phase/geometry/value')
                # Narrow opt-in only, AFTER distinct transport and literal
                # helper proof. Default eager observer is deliberately unchanged.
                self.tag(q,'q');self.tag(k,'k')
            return super().__torch_dispatch__(function,types,args,kwargs)
    return observe_attention_execution_contract(attention,projection_attributes=attributes,
        query_heads=descriptor.attention_heads,kv_heads=descriptor.kv_heads,head_dimension=descriptor.head_dimension,
        hidden_dimension=descriptor.hidden_size,rotary_dimension=32,probe_attention_mask=mask,
        _execution_observer=MixedObserver())


class _Reached(BaseException):pass


def _same_tensor(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(
        a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


@torch.no_grad()
def _bucket_inputs(model,canonical,tokens,batch_size=1):
    """Stop BEFORE first decoder block: real frozen mask/table producers only."""
    captured=[]
    class Stop(torch.nn.Module):
        def forward(self,*args,**kwargs):
            source=args[0] if args else kwargs.get('hidden_states')
            tables=kwargs.get('position_embeddings');mask=kwargs.get('attention_mask')
            if (not isinstance(source,torch.Tensor) or source.dtype!=torch.bfloat16
                    or source.shape!=(batch_size,tokens,canonical.architecture.hidden_size)):
                raise ValueError('mixed profile requires actual BF16 frozen initial hidden')
            if not isinstance(tables,tuple) or len(tables)!=2 or not isinstance(mask,torch.Tensor):
                raise ValueError('actual full bucket has no explicit shared position/mask inputs')
            captured.append((mask.detach().clone(),tuple(v.detach().clone() for v in tables)))
            raise _Reached()
    for offset in (0,1):
        view=_isolated_modules(model);view.eval()
        path=canonical.mapping.layers[0].path;parent,_,slot=path.rpartition('.')
        view.get_submodule(parent)._modules[slot]=Stop()
        ids=(torch.arange(batch_size*tokens).reshape(batch_size,tokens)+offset)%canonical.embedding_weight.shape[0]
        try:
            with torch.random.fork_rng(devices=[]):view(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
        except _Reached:pass
    if len(captured)!=2:raise ValueError('actual bucket never reached first block')
    mask,tables=captured[0]
    causal=torch.zeros(1,1,tokens,tokens,dtype=torch.bfloat16)
    causal.masked_fill_(torch.ones(tokens,tokens,dtype=torch.bool).triu(1),torch.finfo(torch.bfloat16).min)
    if (mask.shape[0] not in (1,batch_size) or not _same_tensor(mask,causal.expand(mask.shape[0],-1,-1,-1))
            or not _same_tensor(mask,captured[1][0])):
        raise ValueError('actual bucket is not the represented complete BF16 causal mask')
    if any(v.shape!=(1,tokens,32) or v.dtype!=torch.bfloat16 or not _same_tensor(v,b)
        for v,b in zip(tables,captured[1][1],strict=True)):
        raise ValueError('actual frozen shared position inputs changed with token content/geometry')
    from .execution_runtime import _rotary_owner
    from .dense_compiled_rotary import scalar_compiled_rotary_tables
    rotary=_rotary_owner(model,canonical.mapping.decoder_path)
    inv=rotary.inv_freq.detach().cpu()
    if inv.dtype!=torch.bfloat16 or inv.shape!=(16,) or getattr(rotary,'attention_scaling',None)!=1.:
        raise ValueError('mixed compiled position needs actual BF16 frequencies/unit amplitude')
    phase=torch.arange(tokens,dtype=torch.float32)[:,None]*inv.float()[None,:]
    embedding=torch.cat((phase,phase),-1).unsqueeze(0)
    if any(not _same_tensor(a,b.bfloat16()) for a,b in zip(tables,(embedding.cos(),embedding.sin()),strict=True)):
        raise ValueError('actual position producer differs from represented phase/cos/sin grammar')
    # The compiled shared producer has two consumer phases: its first BF16
    # block casts these constants, but later FP32 blocks consume unrounded
    # scalar-libm F32 outputs. Do not widen already rounded BF16 tables.
    compiled=scalar_compiled_rotary_tables(inv,tokens)
    # The SDK expects a mask plane per example even when the frozen
    # producer shares one identical causal plane.
    if mask.shape[0]!=batch_size:
        mask=mask.expand(batch_size,-1,-1,-1)
    return mask,compiled


@torch.no_grad()
def _shared_sites(model,canonical,tokens,mask,batch_size=1):
    """FakeTensor actual callsites, isolated flags/hooks; no CPU decoder GEMMs."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    view=_isolated_modules(model);view.eval()
    candidates=[(p,m) for p,m in view.named_modules() if type(m) is torch.nn.Dropout and m.p>0]
    if any(m.inplace or getattr(m.forward,'__func__',None) is not torch.nn.Dropout.forward for _,m in candidates):
        raise ValueError('mixed dropout requires actual non-inplace standard module callers')
    observed=[];counts={p:0 for p,_ in candidates};producers={};retained=[];handles=[]
    def produced(index,role):
        def hook(_module,_args,value):producers[id(value)]=(index,role);retained.append(value)
        return hook
    def consume(path,module):
        def hook(_module,args):
            value,=args;retained.append(value)
            observed.append((path,counts[path],float(module.p),tuple(value.shape),producers.get(id(value)),str(value.dtype)))
            counts[path]+=1
        return hook
    def promote(_module,_args,value):return value.float()  # Actual lifted FP32 coefficient-product phase, abstract values only.
    try:
        for index,layer in enumerate(canonical.mapping.layers):
            for role in ('o','mlp_down'):
                handles.append(view.get_submodule(layer.projection(role).path).register_forward_hook(produced(index,role)))
        for path,module in candidates:
            handles.append(module.register_forward_pre_hook(consume(path,module)))
            handles.append(module.register_forward_hook(promote))
        with torch.random.fork_rng(devices=[]),FakeTensorMode(allow_non_fake_inputs=True):
            ids=torch.zeros(batch_size,tokens,dtype=torch.long)
            view(input_ids=ids,attention_mask=mask,use_cache=False)
    finally:
        for handle in handles:handle.remove()
    if any(count!=2 for count in counts.values()):
        raise ValueError('mixed profile requires two actual shared residual-dropout invocations')
    expected_producers=[(layer,role) for layer in range(len(canonical.layers)) for role in ('o','mlp_down')]
    if [producer for _,_,_,_,producer,_ in observed]!=expected_producers:
        raise ValueError('mixed profile differs from the original attention-then-MLP stochastic stack order')
    rows=[];offset=0
    for path,ordinal,probability,shape,(layer,role),dtype in observed:
        if shape!=(batch_size,tokens,canonical.architecture.hidden_size):
            raise ValueError('actual shared residual dropout changed geometry')
        expected='torch.bfloat16' if layer==0 else 'torch.float32'
        if dtype!=expected:raise ValueError('actual shared consumer does not follow BF16-first/FP32-later phases')
        elements=math.prod(shape)
        rows.append(dict(path=f'{path}.calls.{ordinal}',shape=shape,probability=probability,
            layer=layer,role={'o':'attention_output','mlp_down':'mlp_output'}[role],original_consumer_dtype=dtype,
            coefficient_dtype='torch.float32',elements=elements,packed_start=offset))
        offset+=elements
    return tuple(rows)


def legacy_checkpoint_bytes(architecture, sequence, *, batch_size, intermediate_size):
    """The original mixed owner estimate before two-axis scratch selection."""
    rows = batch_size * sequence
    return architecture.layer_count * 4 * (
        12 * rows * architecture.hidden_size
        + 4 * architecture.attention_heads * rows * sequence
        + 4 * rows * intermediate_size
    )


def _legacy_memory(canonical,buckets,*,batch_size=1):
    tensors=[canonical.embedding_weight,canonical.lm_head_weight,canonical.lm_head_bias,canonical.final_norm.weight,canonical.final_norm.bias]
    for layer in canonical.layers:
        tensors.extend((layer.input_norm.weight,layer.input_norm.bias))
        for p in layer.projections:tensors.extend((p.weight_out_in,p.bias))
    seen=set();frozen=0
    for value in tensors:
        if value is None:continue
        key=(value.untyped_storage()._cdata,value.storage_offset(),value.numel(),value.dtype)
        if key not in seen:frozen+=value.numel()*value.element_size();seen.add(key)
    optimizer=sum(((p.logical_rank+31)//32*32)*(sum(p.weight_out_in.shape)) for p in canonical.projections)*16
    private={}
    for s in buckets:
        intermediate=max(p.weight_out_in.shape[0] for layer in canonical.layers for p in layer.projections if p.role=='mlp_up')
        rows=batch_size*s
        retained=legacy_checkpoint_bytes(canonical.architecture, s, batch_size=batch_size,
                                         intermediate_size=intermediate)
        workspace=4*(4*max(p.weight_out_in.numel() for p in canonical.projections)+12*rows*canonical.lm_head_weight.shape[0])
        private[s]=dict(retained_and_private_bytes=retained,workspace_bytes=workspace)
    total=frozen+optimizer+sum(x['retained_and_private_bytes'] for x in private.values())+max(x['workspace_bytes'] for x in private.values())
    return dict(estimated_device_bytes=math.ceil(total*1.25),frozen_bytes=frozen,optimizer_and_gradient_bytes=optimizer,
        per_bucket=private,safety_factor=1.25,includes_quadratic_FP32_attention=True,capacity_proven_by_estimate=False,
        **({'physical_batch_size':batch_size} if batch_size!=1 else {}))


def _memory(canonical,buckets,*,batch_size=1,budget_bytes=None):
    from .dense_two_axis_typed_logical_attention import POLICY_ENV, typed_attention_memory_owner_class
    from .dense_typed_logical_attention import DenseTypedLogicalAttention
    import os

    baseline=_legacy_memory(canonical,buckets,batch_size=batch_size)
    owner=typed_attention_memory_owner_class()
    if owner is DenseTypedLogicalAttention:
        if (batch_size==1 or not allocator_driven_public_training() or POLICY_ENV in os.environ
                or baseline['estimated_device_bytes']<=planning_capacity_bytes(
                    budget_bytes,planning_domain=PARALLEL_AFFINE_STORAGE)):
            return baseline
    from .dense_typed_attention_memory import compact_mixed_memory
    compact=compact_mixed_memory(canonical,buckets,baseline,batch_size=batch_size)
    if owner is DenseTypedLogicalAttention and compact['estimated_device_bytes']>=baseline['estimated_device_bytes']:
        return baseline
    if batch_size>1 and allocator_driven_public_training() and budget_bytes is not None:
        from .promoted_activation_storage import ENV, SOURCE_REPLAY, selected_source_replay

        target=planning_capacity_bytes(budget_bytes,planning_domain=PARALLEL_AFFINE_STORAGE)
        source_only=(selected_source_replay() if ENV in os.environ
                     else compact['estimated_device_bytes']>target)
        if source_only:
            # The whole-plan estimate includes broad private storage terms.
            # Keep that bound and report only the exact logical checkpoint
            # term removed by the original source-only activation policy.
            elements=sum(
                layer.projection('mlp_up').weight_out_in.shape[0]
                for layer in canonical.layers[1:])
            compact['selected_activation_storage']=SOURCE_REPLAY
            compact['fp32_tangent_checkpoint_bytes_per_bucket']={
                sequence:4*batch_size*sequence*elements for sequence in buckets}
    return compact


@dataclass(frozen=True)
class MixedParallelProfile:
    canonical:object
    input_plans:dict
    sites_by_sequence:dict
    layer_observations:tuple
    output_observation:dict
    memory:dict
    budget_bytes:int
    masks_by_sequence:dict
    tables_by_sequence:dict
    batch_size:int=1

    def provenance(self):
        return dict(contract=CONTRACT,physical_sequence_buckets=sorted(self.input_plans),
            **(dict(batch_size=self.batch_size) if self.batch_size>1 else {}),
            semantic_fingerprint=self.canonical.architecture.semantic_fingerprint,
            hidden_phases=['torch.bfloat16']+['torch.float32']*(len(self.canonical.layers)-1),
            parameter_and_moment_dtype='torch.bfloat16',actual_stochastic_consumers=self.sites_by_sequence,
            layers=self.layer_observations,actual_output=self.output_observation,memory=self.memory,budget_bytes=self.budget_bytes,
            attention_backward_owner='typed_logical_manual_with_distinct_SDK_loss_and_O_adapter_replay',
            rotary_constant_producer='validated_actual_BF16_invfreq_FP32_phase_scalar_libm',
            rotary_table_phases=['torch.bfloat16']+['torch.float32']*(len(self.canonical.layers)-1),
            initial_input_frozen_no_derivative=True,evaluation_NOT_qualified=True,numerical_accepted=False,lifecycle_accepted=False)


def observe_mixed_parallel_profile(model,canonical,*,sequence_buckets,budget_bytes=None,batch_size=1,
                                   layerwise_budget_bytes=None):
    from peft.tuners.lora.layer import Linear
    from tt_finetune.integration.stable_layer_norm import StableLayerNorm
    from .dense_block_observation import observe_dense_block_contract
    from .dense_mlp_activation_observation import observe_dense_mlp_activation
    from .execution_planner import HardwareCapabilities
    if not is_mixed_parallel_candidate(model,canonical):raise ValueError('actual model is not the mixed parallel candidate')
    if type(batch_size) is not int or batch_size<1:raise ValueError('mixed profile requires its actual positive batch size')
    buckets=tuple(sorted(set(sequence_buckets)))
    if not buckets or any(type(s) is not int or s<=0 or s%32 for s in buckets):raise ValueError('mixed profile needs actual tiled physical buckets')
    if layerwise_budget_bytes is not None:
        if type(layerwise_budget_bytes) is not int or layerwise_budget_bytes <= 0:
            raise ValueError('mixed Layerwise requires a positive planned DRAM target')
        budget_bytes = min(layerwise_budget_bytes, budget_bytes) if budget_bytes is not None else layerwise_budget_bytes
    budget=HardwareCapabilities().dram_bytes if budget_bytes is None else budget_bytes
    memory=_memory(canonical,buckets,batch_size=batch_size,budget_bytes=budget)
    if layerwise_budget_bytes is not None:
        from .module_cache_storage import COMPLETED, selected_module_cache_storage

        memory['layerwise_optimizer_plane_views'] = True
        memory['layerwise_parallel_attention_heads'] = 'selected_attention_memory_policy' in memory
        memory['layerwise_completed_layer_destinations'] = (
            'selected_attention_memory_policy' in memory and selected_module_cache_storage() == COMPLETED)
    if estimated_memory_rejected(memory['estimated_device_bytes'],budget):raise ValueError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: mixed explicit owner estimate exceeds device budget; not measured hardware capacity')
    for norm in [canonical.final_norm]+[l.input_norm for l in canonical.layers]:
        module=model.get_submodule(norm.path)
        if (type(module) not in (torch.nn.LayerNorm,StableLayerNorm) or norm.weight is None or norm.bias is None
                or norm.weight.requires_grad or norm.bias.requires_grad
                or getattr(module.forward,'__func__',None) not in (torch.nn.LayerNorm.forward,StableLayerNorm.forward)):
            raise ValueError('mixed profile requires actual frozen standard/safe affine norms')
    for p in canonical.projections:
        module=model.get_submodule(p.path)
        if (type(module) is not Linear or type(module.get_base_layer()) is not torch.nn.Linear
                or getattr(module.forward,'__func__',None) is not Linear.forward
                or getattr(module.get_base_layer().forward,'__func__',None) is not torch.nn.Linear.forward or module.fan_in_fan_out):
            raise ValueError('mixed profile requires actual standard Linear/PEFT callers')
    layers=[]
    for index,layer in enumerate(canonical.layers):
        mapping=canonical.mapping.layers[index];d=canonical.architecture.for_layer(index)
        contract=observe_dense_block_contract(model,mapping,hidden_features=d.hidden_size,dropout_namespace=f'mixed.layer.{index}')
        def strip(node):return ('add',strip(node[1]),strip(node[2])) if node[0]=='add' else strip(node[2]) if node[0]=='dropout' else node
        if (not contract.parallel or contract.attention_norm!='input' or contract.mlp_norm!='input'
                or strip(contract.output_tree)!=('add',('add',('attention',),('mlp',)),('input',))):
            raise ValueError('actual mixed parallel residual/shared norm differs')
        activation=observe_dense_mlp_activation(model,mapping)
        activation_sha=require_promoted_gelu_new(model.get_submodule(activation.activation_path))
        attention=model.get_submodule(mapping.attention_path)
        if getattr(attention.config,'_attn_implementation',None)!='eager':raise ValueError('mixed original-TT profile needs its explicitly selected eager consumer')
        helpers=_attention_helpers(attention,d.head_dimension)
        attributes={p.role:p.path.removeprefix(mapping.attention_path+'.') for p in mapping.projections if p.role in ('q','k','v')}
        helpers.update(_observe_transport(attention,attributes,heads=d.attention_heads,dimension=d.head_dimension,
            hidden=d.hidden_size,batch_size=batch_size))
        tiny=torch.zeros(1,1,2,2,dtype=torch.bfloat16);tiny[...,0,1]=torch.finfo(torch.bfloat16).min
        execution=_observe_execution(attention,attributes,d,tiny)
        if execution.algorithm!='eager' or execution.query_scale_operations or execution.probability_dropout is not None or execution.score_scale!=d.head_dimension**-.5:
            raise ValueError('actual mixed attention scale/algorithm/dropout differs')
        layers.append(dict(layer=index,attention=helpers,activation_caller_sha256=activation_sha,epsilon=layer.input_norm.epsilon,
            residual_tree=contract.output_tree,initial_phase='torch.bfloat16' if index==0 else 'torch.float32'))
    plans={};sites={};masks={};tables={}
    for s in buckets:
        plans[s]=observe_dense_input_edges(model,canonical,sequence_length=s,dropout_namespace='mixed.input',batch_size=batch_size)
        plan=plans[s]
        node=plan.tree
        while node[0]=='reshape':node=node[1]
        if node[0]!='lookup' or plan.norms or plan.dropout_sites:raise ValueError('mixed profile needs actual frozen single-lookup input without positive input dropout')
        masks[s],tables[s]=_bucket_inputs(model,canonical,s,batch_size)
        sites[s]=_shared_sites(model,canonical,s,masks[s],batch_size)
    output=dict(observe_promoted_plain_output(model,canonical,allow_bias=True),actual_final_norm_epsilon=canonical.final_norm.epsilon)
    return MixedParallelProfile(canonical,plans,sites,tuple(layers),output,memory,budget,masks,tables,batch_size)

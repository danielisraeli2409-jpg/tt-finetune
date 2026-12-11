"""Explicit shared scaled-RMS replay and residual/Query adjoint boundaries.

One optimizer, one checkpoint generation; no class-global numerical hooks.
"""
import math
import torch
from .dense_compiled_replay import DenseCompiledReplay
from .dense_native_rms_norm import _node_references
from .dense_scaled_rms_norm import CONTRACT, require_branch_rounded_rms, MatrixRMSCheckpoint
from .dense_scaled_rms_position import query_inverse_fp32

def realized_residual_tree(tree):
    """Realize only observed residual MUL literals in BF16, retaining the DAG."""
    if tree is None:
        return None
    if tree[0] == 'add':
        return ('add', realized_residual_tree(tree[1]), realized_residual_tree(tree[2]))
    if tree[0] == 'scalar':
        if tree[1] != 'mul' or type(tree[2]) not in (int, float) or not math.isfinite(tree[2]) or tree[2] <= 0:
            raise ValueError('this residual numerical context represents positive MUL only')
        scalar = torch.tensor(tree[2], dtype=torch.bfloat16).item()
        if not math.isfinite(scalar) or scalar <= 0:
            raise ValueError('BF16 residual coefficient is not representable')
        return ('scalar', 'mul', scalar, realized_residual_tree(tree[3]))
    if len(tree) != 1 or tree[0] not in ('input', 'attention', 'mlp'):
        raise ValueError('unrepresented residual DAG node')
    return tree


def require_geometry(*, tokens, dimension, query_heads, kv_heads):
    if (any(type(v) is not int for v in (tokens, dimension, query_heads, kv_heads))
            or tokens != 128 or dimension != 64 or kv_heads <= 0
            or query_heads <= kv_heads or query_heads % kv_heads):
        raise ValueError('scaled RMS replay currently represents S128/D64/complete GQA only')
    from tt_finetune.kernels.native_composed_attention_autograd import _head_chunks
    chunks = _head_chunks(sequence=tokens, query_heads=query_heads, kv_heads=kv_heads)
    if len(chunks) != 1:
        raise ValueError('scaled RMS replay needs one complete GQA scheduling wave')
    return chunks


class PromotedSDKCompiledGQA:
    """Reuse actual promoted position and existing compiled probability/core."""
    def __init__(self, original, profile):
        self.original, self.profile = original, profile
        q, k = original.query_geometry, original.kv_geometry
        self.chunks = require_geometry(tokens=original.tokens, dimension=q.logical_dimension,
            query_heads=q.heads, kv_heads=k.heads)
        allowed = torch.arange(original.tokens)[:, None] >= torch.arange(original.tokens)[None, :]
        mask = torch.where(allowed, 0., -float('inf')).reshape(1, 1, original.tokens, original.tokens)
        self.sdk_mask, self.probability_mask = profile.boundary((mask.bfloat16().to(original.device), mask.to(original.device)))

    def __getattr__(self, name):
        return getattr(self.original, name)

    @property
    def tensors(self):
        return (*self.original.tensors, self.sdk_mask, self.probability_mask)

    def rebind(self, mapping):
        self.original.rebind(mapping)
        self.sdk_mask, self.probability_mask = mapping[id(self.sdk_mask)], mapping[id(self.probability_mask)]

    @torch.no_grad()
    def forward(self, context, query, key, value, scale):
        qg, kg, t = self.query_geometry, self.kv_geometry, self.tokens
        d, hq, hk = qg.logical_dimension, qg.heads, kg.heads
        if (self.device.type != 'xla' or scale != self.scale or scale != d**-.5
                or query.shape != (1,t,hq,d) or key.shape != (1,t,hk,d) or value.shape != (1,hk,t,d)
                or any(x.device != self.device or x.dtype != torch.bfloat16 for x in (query,key,value))
                or hasattr(context, 'scaled_profile_owner')):
            raise ValueError('compiled promoted GQA changed actual positioned BF16 projection ABI')
        q = self.query_position.forward(query.reshape(t, hq*d), name='q').reshape(1,hq,t,d)
        k = self.key_position.forward(key.reshape(t, hk*d), name='k').reshape(1,hk,t,d)
        v = self.value_transport.pack(value.transpose(1,2).reshape(t,hk*d), name='v').reshape(1,hk,t,d)
        q,k,v = self.profile.boundary((q,k,v))
        expanded_k, expanded_v = self.profile.boundary((k.repeat_interleave(hq//hk,dim=1),
                                                       v.repeat_interleave(hq//hk,dim=1)))
        import tt_torch.custom_ops  # noqa: F401
        result = torch.ops.tt.scaled_dot_product_attention(q,expanded_k,expanded_v,self.sdk_mask,False,self.scale)
        if self.profile.phase == 'joint':
            from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_probability
            root = math.sqrt(self.scale)
            qs,ks,expanded = self.profile.boundary((q.float()*root,k.float()*root,expanded_k.float()*root))
            p = build_compiled_probability(heads=hq,tokens=t,head_dimension=d)(qs,expanded,self.probability_mask,
                self.destinations.buffer('scaled_profile.probability',(1,hq,t,t),torch.float32))
            qs,ks,v,p = self.profile.boundary((qs,ks,v,p))
            arenas = tuple(self.destinations.buffer(f'scaled_profile.adjoint.{i}',
                ((q1-q0+2*(k1-k0))*t,d),torch.float32) for i,(q0,q1,k0,k1) in enumerate(self.chunks))
            context.module_chunks,context.module_root = self.chunks,root
            context.scaled_profile_owner,context.scaled_profile_consumed = self,False
            context.save_for_backward(qs,ks,v,p,*arenas)
        matrix = self.query_position.unpack(result.reshape(hq*t,d),name='scaled_profile.output')
        self.profile.record('attention_forward', phase=self.profile.phase, SDK_returned=True,
            BF16_K_repeat_before_FP32_root=True)
        return matrix.reshape(1,t,hq,d).transpose(1,2)

    @torch.no_grad()
    def backward(self,context,gradient):
        from tt_finetune.runtime.dense_module_compiled_replay import module_compiled_backward
        hq,hk,t,d=self.query_geometry.heads,self.kv_geometry.heads,self.tokens,self.query_geometry.logical_dimension
        if (getattr(context,'scaled_profile_owner',None) is not self
                or getattr(context,'scaled_profile_consumed',True) or len(context.saved_tensors)!=5
                or gradient.shape!=(1,hq,t,d) or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise RuntimeError('promoted Query inverse lost actual same-self pending adjoint')
        query,key,value=module_compiled_backward(self,context,gradient)
        if query.dtype!=torch.float32:raise ValueError('original Query adjoint was rounded before inverse')
        qm=query_inverse_fp32(self.query_position,query,name='scaled_profile.fp32_query')
        km=self.key_position.backward(key.bfloat16(),name='scaled_profile.dk')
        vm=self.value_transport.unpack(value.bfloat16(),name='scaled_profile.dv')
        context.scaled_profile_consumed=True
        self.profile.fp32_query_inverse_calls+=1
        self.profile.record('attention_backward',compiled_probability_core=True,
            query_inverse_input_dtype='torch.float32',key_inverse_input_dtype='torch.bfloat16',
            query_first_BF16_cast_after_inverse=True,existing_KV_GQA_contract_unchanged=True)
        return qm.reshape(1,t,hq,d),km.reshape(1,t,hk,d),vm.reshape(1,t,hk,d).transpose(1,2)
    
    
    

def residual_branch_indices(caller):
    power=require_branch_rounded_rms(caller)
    nodes={node.output:node for node in caller.backward_nodes}
    def depends(index):
        if index==power.output:return True
        return index in nodes and any(depends(parent) for parent in _node_references(nodes[index]))
    first,second=(arg[1] for arg in caller.backward_nodes[-1].args)
    if depends(first) or not depends(second):
        raise ValueError('residual arrival requires recorded direct then variance BF16 branches')
    return first,second


def norm_backward_edges(owner,saved,gradient):
    if (not isinstance(saved,MatrixRMSCheckpoint) or saved.owner is not owner
            or saved.generation!=owner.generation or saved.generation<=owner.consumed):
        raise RuntimeError('RMS edges require the same-owner unconsumed checkpoint')
    owner._check(gradient)
    if (saved.original.caller_sha256!=owner.caller.sha256
            or saved.original.physical_shape!=(owner.rows,owner.width)
            or tuple(i for i,_ in saved.original.bindings)!=owner.saved_indices):
        raise ValueError('RMS edges changed actual caller/shape/saved bindings')
    first,second=residual_branch_indices(owner.caller)
    values={**dict(saved.original.bindings),2:gradient}
    owner._literal_replay(owner.caller.backward_nodes[:-1],values)
    result=owner._boundary((values[first],values[second]))
    if any(value.dtype!=torch.bfloat16 or value.shape!=gradient.shape for value in result):
        raise ValueError('residual arrival cannot bypass either BF16 branch cast')
    owner.consumed=saved.generation
    owner.profile.record('norm_backward',prefix=owner.prefix,final=owner.final,
        matrix_tensor_power=True,two_BF16_branches=True,
        residual_arrives_between_direct_and_variance=True)
    return result


def join_residual(layer,residual,direct,variance,name):
    # The established whole-program contract is (residual + direct) + variance,
    # NOT residual + (direct + variance). Keep BOTH BF16 addition boundaries.
    first=layer._add(residual,direct,name+'.direct')
    return layer._add(first,variance,name+'.variance')


def backward_scaled_layer(layer,saved,gradient):
    if saved is not layer.pending or layer.gated_mlp is None or layer.contract.parallel:
        raise RuntimeError('interleaved RMS requires actual sequential pending layer state')
    profile=layer.compiled_replay_owner.profile
    edges=layer._expression_adjoint(layer.contract.output_tree,gradient,None,
        stop=layer.contract.mlp_source_tree,name='output_adjoint')
    if edges.keys()!={'mlp','mlp_source'}:
        raise ValueError('scaled output lost its shared actual residual source')
    post,named=layer.gated_mlp.backward(edges['mlp'])
    direct,variance=norm_backward_edges(layer.native_norms[layer.contract.mlp_norm],
        saved['norms'][layer.contract.mlp_norm],post)
    joined=join_residual(layer,edges['mlp_source'],direct,variance,'original_scaled.post')
    arrivals=layer._expression_adjoint(layer.contract.mlp_source_tree,joined,None,name='source_adjoint')
    if arrivals.keys()!={'input','attention'}:
        raise ValueError('scaled source lost residual/attention derivative ownership')
    residual,attention_gradient=arrivals['input'],arrivals['attention']
    head,values=layer.projections['o'].backward(attention_gradient)
    named.update(values)
    dq,dk,dv=layer.logical_head_attention.backward(saved['attention'],
        head.reshape(getattr(layer,'batch_size',1),getattr(layer,'sequence_length',layer.tokens),
            layer.query_heads,layer.head_dimension).transpose(1,2))
    accumulated=None
    for role,value in (('v',dv.transpose(1,2)),('k',dk),('q',dq)):
        accumulated,values=layer.projections[role].backward(
            value.reshape(layer.tokens,-1),accumulated=accumulated)
        if named.keys()&values.keys():raise ValueError('duplicate scaled parameter gradient')
        named.update(values)
    direct,variance=norm_backward_edges(layer.native_norms[layer.contract.attention_norm],
        saved['norms'][layer.contract.attention_norm],accumulated)
    output=join_residual(layer,residual,direct,variance,'original_scaled.input')
    layer.pending=None
    profile.interleaved_residual_layers+=1
    return output,named


class ScaledRMSReplay(DenseCompiledReplay):
    """One native decoder/checkpoint/optimizer generation, no dummy F32 edge."""
    def __init__(self, engine, profile):
        self.engine,self.profile = engine,profile
        self.input_hidden=self.parameters=self.replay_hidden=self.float_top=None
        self.ready=False
        self.replay_calls=0
        self.head_ready=False
        self.adjacent_norm_handoffs,self.branch_arrivals=[],[]
        for layer in engine.chain.layers:
            layer.compiled_replay_owner=self
        self.joint_checkpoint_lifetime=None
        memory=getattr(getattr(profile,'selection',None),'physical_memory',None)
        if memory is not None and memory.get('replay_checkpoint_schedule') is not None:
            from .dense_joint_checkpoint_lifetime import DenseJointCheckpointLifetime,JOINT_INPUT_REPLAY_SCHEDULE
            if memory['replay_checkpoint_schedule']!=JOINT_INPUT_REPLAY_SCHEDULE:
                raise ValueError('unknown admitted joint replay checkpoint lifetime')
            self.joint_checkpoint_lifetime=DenseJointCheckpointLifetime(self)

    def forward_hidden(self, hidden):
        if self.head_ready or self.profile.phase != 'reported':
            raise RuntimeError('scaled replay cannot replace its pending final-head authority')
        return super().forward_hidden(hidden)

    def recompute_hidden(self, hidden):
        if self.profile.phase != 'reported':
            raise RuntimeError('scaled replay phase already active')
        self.profile.phase='joint'
        try:
            lifetime=getattr(self,'joint_checkpoint_lifetime',None)
            if lifetime is not None:
                lifetime.begin(hidden)
            result=super().recompute_hidden(hidden)
            if lifetime is not None:
                lifetime.finish(result)
            return result
        finally:
            self.profile.phase='reported'

    @torch.no_grad()
    def backward_layer(self, owner, gradient):
        lifetime=getattr(self,'joint_checkpoint_lifetime',None)
        if lifetime is not None:
            lifetime.materialize(owner)
        saved=owner.pending
        if (not self.ready or not self.head_ready or self.engine.optimizer_state is not self.parameters
                or saved is None or saved['generation'] != owner.generation
                or gradient.shape != (owner.tokens,owner.descriptor.hidden_size)
                or gradient.dtype != torch.bfloat16 or gradient.device != owner.device):
            raise RuntimeError('scaled replay lost its actual head/layer/optimizer generation')
        # This existing scaled-DAG adjoint traverses shared nodes once, applies
        # branch multipliers BEFORE projection adjoints and joins after norms.
        value=backward_scaled_layer(owner,saved,gradient)
        self.branch_arrivals.append(dict(layer=owner.layer.index, scaled_DAG_preserved=True,
            projection_adapter_first=True, raw_FP32_final_handoff=False))
        if owner is self.engine.chain.layers[0]:
            self.ready=self.head_ready=False
            self.input_hidden=self.parameters=self.replay_hidden=None
        return value

    def provenance(self):
        result=dict(contract=CONTRACT,replay_calls=self.replay_calls,
            one_optimizer_authority=True, reported_SDK_joint_SDK_plus_compiled_probability=True,
            no_raw_FP32_final_handoff=True, branch_backward_calls=self.branch_arrivals,
            numerical_accepted=False,full_lifecycle_accepted=False,per_engine_instance_strategies_no_class_global_patches=True)
        lifetime=getattr(self,'joint_checkpoint_lifetime',None)
        if lifetime is not None:
            result['joint_checkpoint_lifetime']=lifetime.provenance()
        return result




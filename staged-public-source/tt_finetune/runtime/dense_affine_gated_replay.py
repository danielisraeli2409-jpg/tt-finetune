"""Distinct instance-owned affine/SwiGLU/sub-tile replay profile, NOT acceptance.

Compose existing compiled-affine norms, compiled probability/whole-head adjoint,
SiLU replay/adjoint, projection arrivals and ONE packed AdamW authority.
The aligned D64 attention constructor and all numerical kernels stay unchanged;
a distinct padded owner is selected only through represented actual geometry.
"""
from dataclasses import fields
import math

import torch

from .dense_head_attention import DenseLogicalHeadAttention
from .dense_compiled_attention import DenseCompiledAttention,build_compiled_mha_backward
from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_probability
from .dense_compiled_replay import DenseCompiledReplay
from .dense_compiled_pre_norm_replay import DenseCompiledPreNormReplay
from .dense_compiled_affine_norm import DenseCompiledAffineNorm
from .dense_compiled_affine_causal_edges import DenseCompiledAffineDeviceEdges

from .dense_affine_gated_profile import CONTRACT


class DenseAffineGatedAttention(DenseLogicalHeadAttention):
    """New BF16 partial-position contract; do not impersonate full-F32 RoPE."""
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        qg,kg=self.query_geometry,self.kv_geometry
        from .dense_position import FullWidthPartialRope
        if (self.device.type!='xla' or self.tokens!=128 or qg.heads!=kg.heads
                or qg.logical_dimension!=qg.physical_dimension or qg.logical_dimension!=64
                or kg.logical_dimension!=64 or self.query_scale_operations
                or self.scale!=64**-.5 or self.query_position is None or self.key_position is None
                or any(type(p.rope) is not FullWidthPartialRope or not 0<p.rope.rotary_dimension<32
                    for p in (self.query_position,self.key_position))):
            raise ValueError('subtile replay requires actual BF16 partial-position aligned D64 causal MHA')
        self.root_scale=math.sqrt(self.scale)
        self.loss_forward_scale=self.scale
        self.loss_forward_contract='distinct_sdk_BF16_subtile_causal_forward'
        self.replay_position_contract='distinct_BF16_subtile_heads_before_FP32_SDPA'
        self.descriptor_changes=[]
        self.probability_owner=build_compiled_probability(heads=qg.heads,tokens=self.tokens,head_dimension=64)
        self.backward_owner=build_compiled_mha_backward(heads=qg.heads,tokens=self.tokens,dimension=64,
            destinations=self.destinations,prefix='affine_gated_subtile.adjoint_wave',root_scale=self.root_scale)
        allowed=torch.arange(self.tokens)[:,None]>=torch.arange(self.tokens)[None,:]
        self.causal_mask=torch.where(allowed,torch.tensor(0.),torch.tensor(float('-inf'))).reshape(1,1,128,128).to(self.device)
        self.forward_calls=self.backward_calls=0

    def provenance(self):
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,
            query_heads=self.query_geometry.heads,kv_heads=self.kv_geometry.heads,
            physical_plan=vars(self.plan).copy(),logical_head_dimension=64,
            rotary_dimension=self.query_position.rope.rotary_dimension,
            reported_forward_contract=self.loss_forward_contract,
            replay_position_contract=self.replay_position_contract,
            replay_projection_input_contract='actual_SDK_BF16_output_NOT_reconstructed_PV',
            saved_forward_contract='FP32_root_scaled_QK_BF16_V_FP32_probability',
            backward_owner_class=type(self.backward_owner).__module__+'.'+type(self.backward_owner).__qualname__,
            backward_head_waves=getattr(self.backward_owner,'head_waves',None),
            statistics_precision='compiled_FP32_probability_adjoint_NOT_streamed_LSE',
            forward_calls=self.forward_calls,backward_calls=self.backward_calls,
            construction_NOT_accuracy_or_executed_binary_proof=True)

    @property
    def tensors(self):return (*super().tensors,self.causal_mask)

    def rebind(self,mapping):
        super().rebind(mapping);self.causal_mask=mapping[id(self.causal_mask)]

    # The established SDK-forward/compiled-adjoint methods accept this exact
    # saved ABI. Geometry/position selection belongs to this DISTINCT class.
    forward=DenseCompiledAttention.forward
    backward=DenseCompiledAttention.backward

    @torch.no_grad()
    def forward_replay(self,context,query,key,value,scale):
        qg,kg=self.query_geometry,self.kv_geometry
        if (query.shape!=(1,128,qg.heads,64) or key.shape!=(1,128,kg.heads,64)
                or value.shape!=(1,kg.heads,128,64) or scale!=self.scale
                or any(t.dtype!=torch.bfloat16 or t.device!=self.device for t in (query,key,value))):
            raise ValueError('subtile replay changed the actual BF16 QKV ABI')
        q=self.query_position.forward(query.reshape(128,qg.logical_columns),name='q')
        k=self.key_position.forward(key.reshape(128,kg.logical_columns),name='k')
        v=self._heads(value.transpose(1,2).reshape(128,kg.logical_columns),self.kv_transport,'v')
        qs,ks=q.float()*self.root_scale,k.float()*self.root_scale
        import tt_torch.custom_ops
        # Actual qualified whole TT backward retains SDK output for projection
        # inputs. FP32 P is the separate adjoint checkpoint, not a substitute
        # decoder forward. Older full-PV replay contracts remain unchanged.
        result=torch.ops.tt.scaled_dot_product_attention(q,k,v,None,True,self.loss_forward_scale)
        probability=self.probability_owner(qs,ks,self.causal_mask,
            self.destinations.buffer('original_contract.probability',(1,qg.heads,128,128),torch.float32))
        context.save_for_backward(qs,ks,v,probability)
        self.forward_calls+=1
        logical=self._matrix(result,self.query_transport,'replay_output')
        return logical.reshape(1,128,qg.heads,64).transpose(1,2)


class DenseAffineGatedReplay(DenseCompiledReplay):
    norm_execution_contract='distinct_recorded_sequential_affine_swiglu_subtile'

    def __init__(self,engine):
        layers=engine.chain.layers
        if (engine.device.type!='xla' or engine.global_edges is not None or engine.dropout_controller is not None
                or not layers or engine._pending_shape is not None or engine._pending_gradients is not None
                or engine.chain._failed or engine.chain._pending):
            raise ValueError('affine gated replay requires its healthy idle native engine')
        for layer in layers:
            if (not isinstance(layer.logical_head_attention,DenseAffineGatedAttention)
                    or layer.contract.parallel or layer.post_norm or layer.gated_mlp is None
                    or layer.gated_mlp.activation_contract is not None
                    or set(layer.native_norms)!={'input','post'} or layer.pending is not None
                    or layer.gated_mlp.pending is not None
                    or any(not isinstance(n,DenseCompiledAffineNorm) or n.adjoint_boundary!='caller'
                        for n in layer.native_norms.values())):
                raise ValueError('affine gated replay requires its actual distinct norm/position/attention owners')
        self.engine=engine
        self.input_hidden=self.parameters=self.replay_hidden=self.float_top=None
        self.ready=False;self.replay_calls=0
        self.adjacent_norm_handoffs,self.branch_arrivals=[],[]
        for layer in layers:layer.compiled_replay_owner=self

    # This method's operations are generic sequential SwiGLU arrivals; its
    # non-affine CONSTRUCTOR guard stays untouched and is NOT bypassed/relabelled.
    backward_layer=DenseCompiledPreNormReplay.backward_layer

    def metrics_publisher(self,publish,packing_audit):
        if packing_audit.get('dense_affine_gated_profile',{}).get('contract')!=CONTRACT:
            raise ValueError('affine gated metrics require the actual selected profile')
        def publish_profile_metrics():
            if self.engine.compiled_replay_owner is not self:
                raise RuntimeError('affine gated metrics cannot follow a replaced replay owner')
            packing_audit['dense_affine_gated_runtime']=dict(replay=self.provenance(),
                attention=[dict(layer_index=layer.layer.index,**layer.logical_head_attention.provenance())
                    for layer in self.engine.chain.layers])
            return publish()
        return publish_profile_metrics

    def provenance(self):
        return dict(super().provenance(),contract=CONTRACT,
            actual_block_semantic='sequential_affine_SwiGLU_subtile_BF16_position',
            norm_execution_contract=self.norm_execution_contract,
            adjacent_final_to_branch_norm_FP32_adjoint=False,
            final_norm_BF16_residual_boundary_preserved=True)


class DenseAffineGatedDeviceEdges(DenseCompiledAffineDeviceEdges):
    """Same proven affine head owner, DISTINCT replay binding and signature."""


def affine_gated_provenance(engine):
    from .dense_affine_gated_padded_attention import DenseAffineGatedPaddedAttention
    from .dense_two_axis_affine_gated_attention import DenseTwoAxisAffineGatedAttention
    from .dense_batched_affine_gated_attention import DenseBatchedTwoAxisAffineGatedAttention
    replay=getattr(engine,'compiled_replay_owner',None)
    if type(replay) is not DenseAffineGatedReplay:
        raise ValueError('affine gated provenance requires its actual typed replay')
    layers=engine.chain.layers
    if not layers or any(type(layer.logical_head_attention) not in (
            DenseAffineGatedAttention,DenseAffineGatedPaddedAttention,DenseTwoAxisAffineGatedAttention,
            DenseBatchedTwoAxisAffineGatedAttention)
            or layer.eager_attention is not None or layer.compiled_replay_owner is not replay
            or set(layer.native_norms)!={'input','post'}
            or any(type(n) is not DenseCompiledAffineNorm for n in layer.native_norms.values())
            for layer in layers):
        raise ValueError('distinct affine gated provenance requires every actual same-replay typed owner')
    return dict(backward_owner=CONTRACT,
        configured_original_contract_attention=[dict(layer_index=i,**layer.logical_head_attention.provenance())
            for i,layer in enumerate(layers)],
        configured_distinct_affine_gated_replay=replay.provenance(),
        owner_provenance_scope='initial_constructed_chain_only_not_executed_binary_proof',
        selection_NOT_accuracy_acceptance=True,numerical_accepted=False)


def prepare_affine_gated_layer(owner, *, selection, cosine, sine):
    """Explicit construction seam, before normal layer tensor retirement."""
    from .dense_affine_gated_profile import AffineGatedSelection
    if not isinstance(selection,AffineGatedSelection):
        raise ValueError('affine gated layer requires its actual selected profile')
    batch,sequence=getattr(owner,'batch_size',1),getattr(owner,'sequence_length',owner.tokens)
    selection.validate(selection.canonical,sequence,batch_size=batch)
    if owner.layer is not selection.canonical.layers[owner.layer.index]:
        raise ValueError('affine gated layer changed canonical layer identity')
    from .dense_batched_affine_gated_attention import DenseBatchedTwoAxisAffineGatedAttention
    expected_type=DenseLogicalHeadAttention if batch==1 else DenseBatchedTwoAxisAffineGatedAttention
    if (owner.numerical_contract is not None or owner.eager_attention is not None
            or type(owner.logical_head_attention) is not expected_type):
        raise ValueError('affine gated layer cannot replace another numerical owner')
    d=owner.descriptor
    from .dense_affine_gated_padded_attention import affine_gated_attention_owner_class
    if selection.attention_memory_policy is None:
        attention_class=affine_gated_attention_owner_class(d.head_dimension)
    else:
        from .dense_two_axis_affine_gated_attention import CANDIDATE_POLICY,DenseTwoAxisAffineGatedAttention
        if selection.attention_memory_policy!=CANDIDATE_POLICY:
            raise ValueError('affine gated layer cannot substitute another attention memory policy')
        attention_class=DenseTwoAxisAffineGatedAttention
    if batch==1:
        owner.logical_head_attention=attention_class(query_heads=d.attention_heads,kv_heads=d.kv_heads,
            logical_dimension=d.head_dimension,tokens=owner.tokens,scale=owner.scale,
            cosine=cosine,sine=sine,device=owner.device,destinations=owner.destinations,
            statistics_precision='fp32-scratch-adjoint-v2',execution_contract=owner.attention_execution_contract)
    elif selection.attention_memory_policy is None:
        raise ValueError('true affine gated batch requires its compact owner')
    if selection.attention_memory_policy is not None:
        if selection.physical_memory is None:
            raise ValueError('compact affine gated construction requires preupload physical packing admission')
        expected=selection.physical_memory['physical_bucket_engine_ledgers'][sequence]['attention_workspaces'][owner.layer.index]
        if owner.logical_head_attention.provenance()['owned_workspace']!=expected:
            raise ValueError('compact affine gated constructed owner differs from admitted physical workspace')
        # Every live projection/norm/MLP/checkpoint tensor joins the existing
        # enclosing boundary. Saved aliases own their lifetimes; cache-only
        # roots must not retain an all-layer, all-step destination bank.
        owner.checkpoint_bound_destination_lifetime=True
    owner.native_norms={slot:DenseCompiledAffineNorm(norm,rows=owner.tokens,device=owner.device,
        destinations=owner.destinations,prefix='affine_gated_subtile.'+slot,adjoint_boundary='caller')
        for slot,norm in (('input',owner.layer.input_norm),('post',owner.layer.post_norm))}


def bind_affine_gated_output(edges, replay):
    """Reuse the actual uploaded frozen head, not a second model or optimizer."""
    from .causal_lm import CausalLMDeviceEdges
    if (type(edges) is not CausalLMDeviceEdges or not isinstance(replay,DenseAffineGatedReplay)
            or edges.final_norm_kind!='layer_norm' or edges.final_norm_weight is None
            or edges.final_norm_bias is None or edges.lm_head_weight.device!=replay.engine.device):
        raise ValueError('affine gated output requires its actual same-engine affine state')
    result=DenseAffineGatedDeviceEdges(**{f.name:getattr(edges,f.name) for f in fields(CausalLMDeviceEdges)})
    result.bind_compiled_replay(replay)
    return result


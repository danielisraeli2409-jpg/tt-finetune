"""Bounded centered/shared-norm Original-TT attention candidate.

Preserve the distinct reported SDK versus joint FP32 P@V paths. Reuse the
existing32x32 probability/adjoint programs, live FP32 interleaved Query,
separate compact dQ key and per-member BF16-before-GQA reduction. Never call
the legacy constructor that allocates full masks/probabilities/adjoint arenas.
Selection is not numerical or physical acceptance; actual STRICT5 is required.
"""
import math
import os

import torch

from .dense_centered_compiled_replay import (
    CenteredCompiledAttention,interleaved_query_replay,interleaved_query_inverse,_retire_bf16)
from .dense_two_axis_promoted_gqa_attention import require_bounded_geometry
from ..kernels.tt_lang_two_axis_fp32_probability import build_fp32_probability_forward,build_fp32_probability_backward
from ..kernels.tt_lang_separate_key_adjoint import SeparateKeyDQPlan,build_separate_key_dq
from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan,build_bounded_gqa_reduce

POLICY_ENV='TT_FINETUNE_CENTERED_REPLAY_ATTENTION_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'
CONTRACT='two_axis_centered_reported_split_root_SDK_joint_FP32_PV_interleaved_NoPE_v1'


def configured_memory_policy():
    value=os.environ.get(POLICY_ENV,'legacy')
    if value not in ('legacy',CANDIDATE_POLICY):
        raise ValueError('unknown centered replay attention memory policy')
    return value


def centered_attention_owner_class(legacy):
    if legacy is not CenteredCompiledAttention:
        raise ValueError('bounded centered replay cannot replace another numerical attention family')
    return DenseTwoAxisCenteredAttention if configured_memory_policy()==CANDIDATE_POLICY else legacy


class DenseTwoAxisCenteredAttention(CenteredCompiledAttention):
    fixed_attention_tile_tokens=32
    checkpoint_bound_destination_lifetime=True

    def __init__(self,original,profile):
        from .dense_promoted_interleaved_head_attention import DensePromotedInterleavedHeadAttention
        if type(original) is not DensePromotedInterleavedHeadAttention:
            raise ValueError('bounded centered replay requires its actual interleaved/NoPE transport owner')
        self.original,self.profile=original,profile
        q,k=original.query_geometry,original.kv_geometry
        if original.device.type!='xla' or q.logical_dimension!=k.logical_dimension:
            raise ValueError('bounded centered replay requires actual native full-width head geometry')
        self.batch_size=getattr(original,'batch_size',1)
        self.sequence_length=getattr(original,'sequence_length',original.tokens)
        if original.tokens!=self.batch_size*self.sequence_length:
            raise ValueError('bounded centered attention lost actual flat projection rows')
        self.geometry,self.native_forward_plan,self.native_backward_plans=require_bounded_geometry(
            tokens=self.sequence_length,dimension=q.logical_dimension,query_heads=q.heads,kv_heads=k.heads,
            batch_size=self.batch_size)
        self.separate_key_plan=SeparateKeyDQPlan(self.native_backward_plans['dq'],k.heads)
        self.group_plan=BoundedGQAReducePlan(self.batch_size,q.heads,k.heads,self.sequence_length,q.logical_dimension)
        self.pending=None;self.generation=0
        self.reported_forward_calls=self.joint_forward_calls=self.backward_calls=0
        self.discarded_checkpoint_calls=0
        # No sdk_mask, probability_mask, P or resident multi-head adjoint arena.

    @property
    def tensors(self):return self.original.tensors

    def rebind(self,mapping):self.original.rebind(mapping)

    def _retire(self,*values):return self.profile.boundary(values)

    def destination_specs(self):
        p=self.native_forward_plan
        result={name:(p.vector_shape,torch.float32) for name in ('joint.pv','dq.raw','dk.raw','dv.raw')}
        result.update({name:(p.statistics_shape,torch.float32) for name in ('maximum','inverse','row_correction')})
        result.update({name:(self.group_plan.output_shape,torch.bfloat16) for name in ('dk.group','dv.group')})
        return result

    def _buffer(self,name,shape,dtype=torch.float32):
        if self.destination_specs().get(name)!=(tuple(shape),dtype):
            raise ValueError('centered replay changed its admitted linear workspace ABI')
        return self.destinations.buffer('two_axis_centered.'+name,shape,dtype)

    def boundary_scratch_names(self):
        return tuple('two_axis_centered.'+name for name in self.destination_specs())

    def _score_operands(self,qs,key,value):
        g=self.geometry;group=g.heads//self.group_plan.kv_heads
        # Preserve the legacy centered spelling: expand BF16 K/V first, then
        # widen/root K. dQ separately consumes the original compact FP32 root K.
        expanded_key,expanded_value=self._retire(key.repeat_interleave(group,dim=1),
            value.repeat_interleave(group,dim=1))
        expanded_key,=self._retire(expanded_key.float()*math.sqrt(self.scale))
        rows=self.batch_size*g.heads*g.tokens
        return self._retire(qs.reshape(rows,g.dimension),
            expanded_key.reshape(rows,g.dimension),
            expanded_value.float().reshape(rows,g.dimension))

    def _sdk_forward(self,q,k,v):
        import tt_torch.custom_ops  # noqa: F401
        from .dense_compiled_attention import compiled_sdpa_loss_scale
        return torch.ops.tt.scaled_dot_product_attention(q,k,v,None,True,
            compiled_sdpa_loss_scale(self.scale,contract='compiled_tt_split_root_scale'))

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        g=self.geometry;hq,hk,t,d=g.heads,self.group_plan.kv_heads,g.tokens,g.dimension
        b=self.batch_size;rows=b*t
        if (self.pending is not None or self.profile.phase not in ('reported','joint')
                or scale!=self.scale or scale!=d**-.5
                or query.shape!=(b,t,hq,d) or key.shape!=(b,t,hk,d) or value.shape!=(b,hk,t,d)
                or any(v.dtype!=torch.bfloat16 or v.device!=self.device for v in (query,key,value))):
            raise ValueError('bounded centered forward changed actual projected inputs or checkpoint ownership')
        joint=self.profile.phase=='joint';rotary=self.bucket_contract.position is not None
        q=(interleaved_query_replay(self.query_position,query.reshape(rows,hq*d),name='q')
            if joint and rotary else self.query_position.forward(query.reshape(rows,hq*d),name='q'))
        k=self.key_position.forward(key.reshape(rows,hk*d),name='k')
        v=self.value_transport.pack(value.transpose(1,2).reshape(rows,hk*d),name='v')
        q,k,v=self._retire(q.reshape(b,hq,t,d),k.reshape(b,hk,t,d),v.reshape(b,hk,t,d))
        if not joint:
            result=self._sdk_forward(q,k,v)
            context.saved_tensors=()
            self.reported_forward_calls+=1
        else:
            root=math.sqrt(self.scale)
            qs,ks=self._retire(q.float()*root,k.float()*root)
            operands=self._score_operands(qs,k,v);p=self.native_forward_plan
            out,maximum,inverse=self._retire(*build_fp32_probability_forward(p)(*operands,
                self._buffer('joint.pv',p.vector_shape),self._buffer('maximum',p.statistics_shape),
                self._buffer('inverse',p.statistics_shape)))
            self.generation+=1
            context.centered_owner,context.centered_consumed=self,False
            context.centered_generation=self.generation
            context.save_for_backward(qs,ks,k,v,maximum,inverse)
            self.pending=context;self.joint_forward_calls+=1
            # Unlike scaled-RMS/module-QK replay, centered joint returns the
            # actual FP32 P@V result, NOT another SDK output.
            result=_retire_bf16(self.query_position,out,name='attention_output').reshape(b,hq,t,d)
        matrix=self.query_position.unpack(result.reshape(b*hq*t,d),name='centered.output')
        self.profile.attention_calls.append(dict(layer=self.profile.layer_indices[id(self.original)],
            phase=self.profile.phase,position='interleaved' if rotary else 'NoPE',
            reported_SDK=not joint,replay_FP32_PV=joint,attention_tile=[32,32],full_probability=False))
        return matrix.reshape(b,t,hq,d).transpose(1,2)

    @torch.no_grad()
    def discard_completed_checkpoint(self,context,*,completed_boundary=False):
        """Retire a completed JOINT checkpoint, without claiming backward ran."""
        if (completed_boundary is not True or self.pending is not context
                or getattr(context,'centered_owner',None) is not self
                or getattr(context,'centered_consumed',True)
                or getattr(context,'centered_discarded',False)
                or getattr(context,'centered_generation',None)!=self.generation
                or len(context.saved_tensors)!=6):
            raise RuntimeError('cannot discard an unowned/uncompleted centered checkpoint')
        g=self.geometry;hq,hk,t,d=g.heads,self.group_plan.kv_heads,g.tokens,g.dimension
        b=self.batch_size
        shapes=((b,hq,t,d),(b,hk,t,d),(b,hk,t,d),(b,hk,t,d),
            self.native_forward_plan.statistics_shape,self.native_forward_plan.statistics_shape)
        types=(torch.float32,torch.float32,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32)
        if any(tuple(value.shape)!=shape or value.dtype!=dtype or value.device!=self.device
                for value,shape,dtype in zip(context.saved_tensors,shapes,types,strict=True)):
            raise ValueError('centered discard changed checkpoint precision or physical geometry')
        context.saved_tensors=()
        context.centered_discarded=True
        self.pending=None
        self.discarded_checkpoint_calls+=1

    def checkpoint_replay_consumed(self,context):
        return (self.pending is None and getattr(context,'centered_owner',None) is self
            and getattr(context,'centered_generation',None)==self.generation
            and getattr(context,'centered_consumed',False) is True
            and not getattr(context,'centered_discarded',False) and context.saved_tensors==())

    @torch.no_grad()
    def backward(self,context,gradient):
        g=self.geometry;hq,hk,t,d=g.heads,self.group_plan.kv_heads,g.tokens,g.dimension;p=self.native_forward_plan
        b=self.batch_size;rows=b*t
        if (self.pending is not context or getattr(context,'centered_owner',None) is not self
                or getattr(context,'centered_consumed',True) or getattr(context,'centered_generation',None)!=self.generation
                or len(context.saved_tensors)!=6 or gradient.shape!=(b,hq,t,d)
                or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise RuntimeError('bounded centered adjoint lost its unconsumed same-owner compact generation')
        qs,ks,key,v,maximum,inverse=context.saved_tensors
        shapes=((b,hq,t,d),(b,hk,t,d),(b,hk,t,d),(b,hk,t,d),p.statistics_shape,p.statistics_shape)
        types=(torch.float32,torch.float32,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32)
        if any(tuple(v.shape)!=s or v.dtype!=dt or v.device!=self.device
                for v,s,dt in zip(context.saved_tensors,shapes,types,strict=True)):
            raise ValueError('bounded centered checkpoint changed precision or physical geometry')
        dy=self.query_position.pack(gradient.transpose(1,2).reshape(rows,hq*d),name='centered.dy')
        operands=self._score_operands(qs,key,v)
        dy,=self._retire(dy.float().reshape(p.vector_shape));common=(*operands,dy,maximum,inverse)
        correction,=self._retire(build_fp32_probability_backward(self.native_backward_plans['row_correction'])(
            *common,self._buffer('row_correction',p.statistics_shape)))
        dq,=self._retire(build_separate_key_dq(self.separate_key_plan)(*common,correction,
            ks.reshape(b*hk*t,d),self._buffer('dq.raw',p.vector_shape)))
        dk,dv=self._retire(*build_fp32_probability_backward(self.native_backward_plans['dkdv'])(*common,correction,
            self._buffer('dk.raw',p.vector_shape),self._buffer('dv.raw',p.vector_shape)))
        root=math.sqrt(self.scale)
        dq,dk,dv=self._retire(dq*root,(dk*root).bfloat16(),dv.bfloat16())
        reduce=build_bounded_gqa_reduce(self.group_plan)
        dk,dv=self._retire(*(reduce(x,self._buffer(role,self.group_plan.output_shape,torch.bfloat16))
            for x,role in ((dk,'dk.group'),(dv,'dv.group'))))
        qm=(interleaved_query_inverse(self.query_position,dq,name='centered.dq')
            if self.bucket_contract.position is not None else
            self.query_position.unpack(_retire_bf16(self.query_position,dq,name='NoPE.dq'),name='centered.dq'))
        km=self.key_position.backward(dk,name='centered.dk')
        vm=self.value_transport.unpack(dv,name='centered.dv')
        context.centered_consumed=True;context.saved_tensors=();self.pending=None;self.backward_calls+=1
        return qm.reshape(b,t,hq,d),km.reshape(b,t,hk,d),vm.reshape(b,t,hk,d).transpose(1,2)

    def provenance(self):
        return dict(contract=CONTRACT,owner_class=type(self).__module__+'.'+type(self).__qualname__,
            attention_tile=[32,32],physical_sequence=self.sequence_length,query_heads=self.geometry.heads,
            physical_batch_size=self.batch_size,projection_and_position_rows=self.tokens,
            kv_heads=self.group_plan.kv_heads,head_dimension=self.geometry.dimension,
            reported='SDK_causal_compiled_FP32_split_root_product_scale',joint='actual_FP32_probability_value_then_signed_BF16',
            score_key='BF16_repeat_BEFORE_FP32_root',dQ_key='original_compact_FP32_root_K',
            Query='live_FP32_interleaved_or_actual_BF16_NoPE_before_root',
            dQ_boundary='FP32_through_interleaved_inverse_or_NoPE_terminal_BF16',
            dKdV_group='BF16_per_member_BEFORE_ordered_one_pack_GQA',
            checkpoint='six_linear_FP32_qs_ks_BF16_K_V_FP32_max_inverse',
            full_mask_bytes=0,full_probability_bytes=0,full_resident_adjoint_arena_bytes=0,
            checkpoint_bound_destination_lifetime=True,reported_forward_calls=self.reported_forward_calls,
            joint_forward_calls=self.joint_forward_calls,backward_calls=self.backward_calls,
            discarded_completed_checkpoints=self.discarded_checkpoint_calls,
            numerical_accepted=False,lifecycle_accepted=False,physical_peak='UNKNOWN')

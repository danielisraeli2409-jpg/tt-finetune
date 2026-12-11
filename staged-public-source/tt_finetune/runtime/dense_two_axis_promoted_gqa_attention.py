"""Bounded SDK primal/compiled-TT GQA adjoint with FP32 query inverse.

The scaled sequential RMS contract is NOT RAW's BF16-before-inverse contract.
Reuse existing two-axis numerical kernels, but preserve the observed promoted
position, original compact dQ key, BF16 expand-before-root score key, and ordered
BF16 K/V reduction. No legacy full-mask/probability/arena constructor is called.
"""
import math
import os

import torch

from .dense_scaled_rms_replay import PromotedSDKCompiledGQA
from .dense_scaled_rms_position import query_inverse_fp32,CompiledPromotedForwardContext
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_fp32_probability import (
    FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,PHASES,
    build_fp32_probability_forward,build_fp32_probability_backward)
from ..kernels.tt_lang_two_axis_head_parallel_fp32 import HeadParallelFP32ForwardPlan,HeadParallelFP32BackwardPlan
from ..kernels.tt_lang_separate_key_adjoint import SeparateKeyDQPlan,build_separate_key_dq
from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan,build_bounded_gqa_reduce

POLICY_ENV='TT_FINETUNE_SCALED_RMS_ATTENTION_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'
CONTRACT='two_axis_promoted_SDK_GQA_live_FP32_query_primal_and_inverse_v2'


def configured_memory_policy():
    value=os.environ.get(POLICY_ENV,'legacy')
    if value not in ('legacy',CANDIDATE_POLICY):
        raise ValueError('unknown scaled RMS attention memory policy')
    return value


def require_bounded_geometry(*,tokens,dimension,query_heads,kv_heads,batch_size=1):
    if (any(type(v) is not int for v in (tokens,dimension,query_heads,kv_heads,batch_size))
            or batch_size<=0
            or kv_heads<=0 or query_heads<=kv_heads or query_heads%kv_heads):
        raise ValueError('bounded promoted GQA requires actual tiled complete grouped-head geometry')
    geometry=TwoAxisEagerPlan(batch_size,query_heads,tokens,dimension)
    forward=HeadParallelFP32ForwardPlan(geometry,'additive')
    backward={phase:HeadParallelFP32BackwardPlan(geometry,phase,'additive') for phase in PHASES}
    SeparateKeyDQPlan(backward['dq'],kv_heads)
    BoundedGQAReducePlan(batch_size,query_heads,kv_heads,tokens,dimension)
    return geometry,forward,backward


class DenseTwoAxisPromotedSDKGQA(PromotedSDKCompiledGQA):
    fixed_attention_tile_tokens=32
    checkpoint_bound_destination_lifetime=True

    def __init__(self,original,profile):
        self.original,self.profile=original,profile
        q,k=original.query_geometry,original.kv_geometry
        if original.device.type!='xla' or q.logical_dimension!=k.logical_dimension:
            raise ValueError('bounded promoted attention requires its actual native full-width position owners')
        self.batch_size=getattr(original,'batch_size',1)
        self.sequence_length=getattr(original,'sequence_length',original.tokens)
        if original.tokens!=self.batch_size*self.sequence_length:
            raise ValueError('bounded promoted attention lost actual flat projection row count')
        self.geometry,self.native_forward_plan,self.native_backward_plans=require_bounded_geometry(
            tokens=self.sequence_length,dimension=q.logical_dimension,query_heads=q.heads,kv_heads=k.heads,
            batch_size=self.batch_size)
        self.separate_key_plan=SeparateKeyDQPlan(self.native_backward_plans['dq'],k.heads)
        self.group_plan=BoundedGQAReducePlan(self.batch_size,q.heads,k.heads,self.sequence_length,q.logical_dimension)
        self.pending=None;self.generation=0
        self.forward_calls=self.joint_forward_calls=self.backward_calls=0
        self.discarded_checkpoint_calls=0
        # Intentionally no sdk_mask, probability_mask or full-P arena.

    @property
    def tensors(self):return self.original.tensors

    def rebind(self,mapping):self.original.rebind(mapping)

    def _retire(self,*values):return self.profile.boundary(values)

    def _position_heads(self,rows,heads):
        """Flat position H*(B*S) rows -> actual independent [B,H,S,D]."""
        if self.batch_size==1:
            return rows.reshape(1,heads,self.sequence_length,self.geometry.dimension)
        return rows.reshape(heads,self.batch_size,self.sequence_length,self.geometry.dimension).transpose(0,1)

    def _position_rows(self,heads,head_count):
        """Exact reverse layout, including FP32 dQ before the existing inverse."""
        if self.batch_size==1:return heads.reshape(head_count*self.sequence_length,self.geometry.dimension)
        return heads.reshape(self.batch_size,head_count,self.sequence_length,self.geometry.dimension).transpose(0,1).reshape(
            head_count*self.tokens,self.geometry.dimension)

    def _sdk_forward(self,q,k,v):
        import tt_torch.custom_ops  # noqa: F401
        return torch.ops.tt.scaled_dot_product_attention(q,k,v,None,True,self.scale)

    def destination_specs(self):
        p=self.native_forward_plan
        result={name:(p.vector_shape,torch.float32) for name in ('statistics.pv','dq.raw','dk.raw','dv.raw')}
        result.update({name:(p.statistics_shape,torch.float32) for name in ('maximum','inverse','row_correction')})
        result.update({name:(self.group_plan.output_shape,torch.bfloat16) for name in ('dk.group','dv.group')})
        return result

    def _buffer(self,name,shape,dtype=torch.float32):
        if self.destination_specs().get(name)!=(tuple(shape),dtype):
            raise ValueError('promoted GQA changed its admitted linear workspace ABI')
        return self.destinations.buffer('two_axis_promoted_gqa.'+name,shape,dtype)

    def _score_operands(self,qs,key,value):
        g=self.geometry;hk=self.group_plan.kv_heads
        # The scaled-RMS caller expands BF16 K BEFORE promotion/root, unlike
        # module-QK's distinct repeat-after-root grammar. Do not reassociate.
        expanded_bf16,=self._retire(key.repeat_interleave(g.heads//hk,dim=1))
        expanded,=self._retire(expanded_bf16.float()*math.sqrt(self.scale))
        repeated_value,=self._retire(value.float().repeat_interleave(g.heads//hk,dim=1))
        rows=self.batch_size*g.heads*g.tokens
        return self._retire(qs.reshape(rows,g.dimension),
            expanded.reshape(rows,g.dimension),repeated_value.reshape(rows,g.dimension))

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        g=self.geometry;hq,hk,t,d=g.heads,self.group_plan.kv_heads,g.tokens,g.dimension;b=self.batch_size;rows=b*t
        if (self.pending is not None or hasattr(context,'scaled_profile_owner') or self.profile.phase not in ('reported','joint')
                or scale!=self.scale or scale!=d**-.5
                or query.shape!=(b,t,hq,d) or key.shape!=(b,t,hk,d) or value.shape!=(b,hk,t,d)
                or any(v.device!=self.device or v.dtype!=torch.bfloat16 for v in (query,key,value))):
            raise ValueError('bounded promoted GQA changed actual reported/joint projected input state')
        joint_q=None
        if self.profile.phase=='joint':
            producer=getattr(self.query_position,'_original_tt_promoted_forward_context',None)
            if type(producer) is not CompiledPromotedForwardContext or producer.owner is not self.query_position:
                raise RuntimeError('bounded joint Query requires its actual live FP32 promoted producer')
            q,joint_q=producer.forward_with_fp32_checkpoint(query.reshape(rows,hq*d),name='q')
            q=self._position_heads(q,hq);joint_q=self._position_heads(joint_q,hq)
        else:
            q=self._position_heads(self.query_position.forward(query.reshape(rows,hq*d),name='q'),hq)
        k=self._position_heads(self.key_position.forward(key.reshape(rows,hk*d),name='k'),hk)
        v=self._position_heads(self.value_transport.pack(value.transpose(1,2).reshape(rows,hk*d),name='v'),hk)
        q,k,v=self._retire(q,k,v)
        result=self._sdk_forward(q,k,v)
        context.saved_tensors=()
        if self.profile.phase=='joint':
            root=math.sqrt(self.scale)
            qs,ks=self._retire(joint_q*root,k.float()*root)
            operands=self._score_operands(qs,k,v);p=self.native_forward_plan
            _,maximum,inverse=self._retire(*build_fp32_probability_forward(p)(*operands,
                self._buffer('statistics.pv',p.vector_shape),self._buffer('maximum',p.statistics_shape),
                self._buffer('inverse',p.statistics_shape)))
            context.save_for_backward(qs,ks,k,v,maximum,inverse)
            self.generation+=1;context.promoted_generation=self.generation
            context.scaled_profile_owner,context.scaled_profile_consumed=self,False
            self.pending=context;self.joint_forward_calls+=1
        self.forward_calls+=1
        matrix=self.query_position.unpack(self._position_rows(result,hq),name='scaled_profile.output')
        self.profile.record('attention_forward',phase=self.profile.phase,SDK_returned=True,
            BF16_K_repeat_before_FP32_root=True,two_axis_tile=[32,32],full_probability=False,
            joint_query_primal='live_FP32_before_SDK_BF16_cast' if joint_q is not None else None)
        return matrix.reshape(b,t,hq,d).transpose(1,2)

    @torch.no_grad()
    def discard_completed_checkpoint(self,context,*,completed_boundary=False):
        """Drop a materialized joint checkpoint for explicit local replay only."""
        if (completed_boundary is not True or self.pending is not context
                or getattr(context,'scaled_profile_owner',None) is not self
                or getattr(context,'scaled_profile_consumed',True)
                or getattr(context,'promoted_generation',None)!=self.generation):
            raise RuntimeError('cannot discard an unowned/uncompleted promoted checkpoint')
        context.saved_tensors=()
        context.scaled_profile_discarded=True
        self.pending=None
        self.discarded_checkpoint_calls+=1

    @torch.no_grad()
    def backward(self,context,gradient):
        g=self.geometry;hq,hk,t,d=g.heads,self.group_plan.kv_heads,g.tokens,g.dimension;p=self.native_forward_plan;b=self.batch_size;rows=b*t
        if (self.pending is not context or getattr(context,'scaled_profile_owner',None) is not self
                or getattr(context,'scaled_profile_consumed',True) or getattr(context,'promoted_generation',None)!=self.generation
                or len(context.saved_tensors)!=6 or gradient.shape!=(b,hq,t,d)
                or gradient.device!=self.device or gradient.dtype!=torch.bfloat16):
            raise RuntimeError('bounded promoted adjoint lost its same-owner compact generation')
        qs,ks,key,v,maximum,inverse=context.saved_tensors
        shapes=((b,hq,t,d),(b,hk,t,d),(b,hk,t,d),(b,hk,t,d),p.statistics_shape,p.statistics_shape)
        types=(torch.float32,torch.float32,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32)
        if any(tuple(v.shape)!=s or v.dtype!=dt or v.device!=self.device
                for v,s,dt in zip(context.saved_tensors,shapes,types,strict=True)):
            raise ValueError('bounded promoted checkpoint changed actual precision/geometry')
        dy=self._position_heads(self.query_position.pack(gradient.transpose(1,2).reshape(rows,hq*d),name='scaled_profile.dy'),hq)
        operands=self._score_operands(qs,key,v)
        dy,=self._retire(dy.float().reshape(p.vector_shape));common=(*operands,dy,maximum,inverse)
        correction,=self._retire(build_fp32_probability_backward(self.native_backward_plans['row_correction'])(
            *common,self._buffer('row_correction',p.statistics_shape)))
        dq,=self._retire(build_separate_key_dq(self.separate_key_plan)(*common,correction,
            ks.reshape(b*hk*t,d),self._buffer('dq.raw',p.vector_shape)))
        dk,dv=self._retire(*build_fp32_probability_backward(self.native_backward_plans['dkdv'])(*common,correction,
            self._buffer('dk.raw',p.vector_shape),self._buffer('dv.raw',p.vector_shape)))
        root=math.sqrt(self.scale)
        # CRITICAL: Query remains FP32 through the actual promoted inverse.
        # K/V round per member BEFORE their ordered, one-pack GQA reduction.
        dq,dk,dv=self._retire(dq*root,(dk*root).bfloat16(),dv.bfloat16())
        reduce=build_bounded_gqa_reduce(self.group_plan)
        dk,dv=self._retire(*(reduce(x,self._buffer(role,self.group_plan.output_shape,torch.bfloat16))
            for x,role in ((dk,'dk.group'),(dv,'dv.group'))))
        qm=query_inverse_fp32(self.query_position,self._position_rows(dq,hq),name='scaled_profile.fp32_query')
        km=self.key_position.backward(self._position_rows(dk,hk),name='scaled_profile.dk')
        vm=self.value_transport.unpack(self._position_rows(dv,hk),name='scaled_profile.dv')
        context.scaled_profile_consumed=True;context.saved_tensors=();self.pending=None;self.backward_calls+=1
        self.profile.fp32_query_inverse_calls+=1
        self.profile.record('attention_backward',compiled_probability_core=True,two_axis_tile=[32,32],
            query_inverse_input_dtype='torch.float32',key_inverse_input_dtype='torch.bfloat16',
            query_first_BF16_cast_after_inverse=True,existing_KV_GQA_contract_unchanged=True)
        return qm.reshape(b,t,hq,d),km.reshape(b,t,hk,d),vm.reshape(b,t,hk,d).transpose(1,2)

    def provenance(self):
        return dict(contract=CONTRACT,owner_class=type(self).__module__+'.'+type(self).__qualname__,
            attention_tile=[32,32],physical_sequence=self.sequence_length,query_heads=self.geometry.heads,
            physical_batch_size=self.batch_size,projection_and_position_rows=self.tokens,
            actual_batch_SDK_forward_NOT_serial_B1_calls=True,
            kv_heads=self.group_plan.kv_heads,head_dimension=self.geometry.dimension,
            score_key='BF16 repeat BEFORE FP32 root',dQ_key='original compact FP32 root K',
            score_query='live joint FP32 promoted producer BEFORE SDK BF16 cast',
            dQ_boundary='FP32 THROUGH promoted inverse, ONE terminal BF16 source cast',
            dKdV_group='per-member BF16 BEFORE ordered one-pack reduction',
            checkpoint='six linear FP32 qs/ks, BF16 original K/V, FP32 max/inverse',
            full_mask_bytes=0,full_probability_bytes=0,full_resident_adjoint_arena_bytes=0,
            checkpoint_bound_destination_lifetime=True,forward_calls=self.forward_calls,
            joint_forward_calls=self.joint_forward_calls,backward_calls=self.backward_calls,
            discarded_checkpoint_calls=self.discarded_checkpoint_calls,
            numerical_accepted=False,physical_peak='UNKNOWN')

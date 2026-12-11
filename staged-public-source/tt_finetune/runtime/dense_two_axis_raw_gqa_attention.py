"""Opt-in complete bounded SDK/raw-GQA candidate; not broad qualification.

Preserve BF16 K expansion BEFORE FP32 root, original compact dQ key, terminal
BF16 dQ before inverse position and existing one-pack grouped dK/dV. The SDK
reported primal is unchanged. No parent full-mask/P/resident-arena constructor.
Existing full-model Original contracts are NOT replaced by this component.
"""
import math
import torch

from .dense_sdk_loss_compiled_gqa import (
    DenseSDKLossCompiledGQA,compiled_gqa_geometry_matches)
from .dense_sdk_loss_forward_attention import DenseSDKLossForwardAttention
from .dense_head_attention import DenseLogicalHeadAttention
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_fp32_probability import (
    FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,PHASES,
    build_fp32_probability_forward,build_fp32_probability_backward)
from ..kernels.tt_lang_two_axis_head_parallel_fp32 import (
    HeadParallelFP32ForwardPlan,HeadParallelFP32BackwardPlan)
from ..kernels.tt_lang_separate_key_adjoint import SeparateKeyDQPlan,build_separate_key_dq
from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan,build_bounded_gqa_reduce


import os

POLICY_ENV='TT_FINETUNE_RAW_COMPILED_GQA_ATTENTION_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'


def compact_raw_gqa_geometry_matches(*,query_heads,kv_heads,tokens,dimension,batch_size=1):
    # Distinct from the legacy full-P/single-wave contract. Keep the actual
    # D128 grouped numerical family; only its bounded physical token geometry
    # and independent-head scheduling are extended. This is NOT acceptance.
    if (any(type(v) is not int for v in (query_heads,kv_heads,tokens,dimension,batch_size))
            or batch_size<=0
            or dimension!=128 or kv_heads<=0 or query_heads<=kv_heads or query_heads%kv_heads):
        return False
    try:
        g=TwoAxisEagerPlan(batch_size,query_heads,tokens,dimension)
        FP32ProbabilityForwardPlan(g,'additive')
        for phase in PHASES:FP32ProbabilityBackwardPlan(g,phase,'additive')
        BoundedGQAReducePlan(batch_size,query_heads,kv_heads,tokens,dimension)
    except (ValueError,OverflowError):
        return False
    return True


def raw_gqa_checkpoint_bound_destinations(*,query_heads,kv_heads,tokens,dimension,batch_size=1):
    # Preserve every old admitted one-wave program/lifetime. Beyond that
    # resource envelope, use the existing completed-boundary cache retirement.
    return batch_size!=1 or not compiled_gqa_geometry_matches(query_heads=query_heads,kv_heads=kv_heads,
        tokens=tokens,dimension=dimension)


def raw_gqa_frozen_prefix_geometry_matches(descriptor, *, batch_size, sequence_length):
    """Match the compact owner whose frozen prefix uses completed-boundary lifetimes."""
    geometry = dict(query_heads=descriptor.attention_heads, kv_heads=descriptor.kv_heads,
                    tokens=sequence_length, dimension=descriptor.head_dimension, batch_size=batch_size)
    return (compact_raw_gqa_geometry_matches(**geometry)
            and raw_gqa_checkpoint_bound_destinations(**geometry))


def raw_gqa_probability_plans(geometry,kv_heads):
    parallel=raw_gqa_checkpoint_bound_destinations(query_heads=geometry.heads,kv_heads=kv_heads,
        tokens=geometry.tokens,dimension=geometry.dimension,batch_size=geometry.batch_size)
    forward=HeadParallelFP32ForwardPlan if parallel else FP32ProbabilityForwardPlan
    backward=HeadParallelFP32BackwardPlan if parallel else FP32ProbabilityBackwardPlan
    return forward(geometry,'additive'),{phase:backward(geometry,phase,'additive') for phase in PHASES}


def configured_raw_gqa_memory_policy():
    policy=os.environ.get(POLICY_ENV,'legacy')
    if policy not in ('legacy',CANDIDATE_POLICY):
        raise ValueError('unknown raw compiled-GQA attention memory policy')
    return policy


def raw_gqa_attention_memory_owner_class():
    policy=configured_raw_gqa_memory_policy()
    if policy=='legacy':
        from . import dense_sdk_loss_compiled_gqa as legacy
        return legacy.DenseSDKLossCompiledGQA
    if policy==CANDIDATE_POLICY:return DenseTwoAxisRawSDKGQA
    raise ValueError('unknown raw compiled-GQA attention memory policy')


class DenseTwoAxisRawSDKGQA(DenseSDKLossCompiledGQA):
    configured_saved_forward_contract='compact_FP32_qs_ks_BF16_original_K_V_FP32_max_inverse'
    configured_attention_kernel_builder='tt_finetune.runtime.dense_two_axis_raw_gqa_attention.DenseTwoAxisRawSDKGQA'

    def __init__(self,*,batch_size=1,**kwargs):
        # This parent validates the real position/statistics contract and
        # constructs ONLY linear position/transport state. The intervening
        # legacy GQA constructor allocates a full mask and is never called.
        sequence=kwargs['tokens']
        if type(batch_size) is not int or batch_size<=0:
            raise ValueError('raw GQA requires an actual positive batch')
        if batch_size!=1:
            cosine,sine=kwargs['cosine'],kwargs['sine']
            if (not isinstance(cosine,torch.Tensor) or not isinstance(sine,torch.Tensor)
                    or cosine.shape[:2]!=(1,sequence) or sine.shape!=cosine.shape):
                raise ValueError('batched raw GQA requires shared physical-S frozen tables')
            kwargs=dict(kwargs,tokens=batch_size*sequence,
                cosine=cosine.repeat(1,batch_size,1),sine=sine.repeat(1,batch_size,1))
        DenseSDKLossForwardAttention.__init__(self,**kwargs)
        self.sequence_length=sequence
        if batch_size!=1:
            from .dense_batched_affine_gated_attention import BatchedHeadPosition
            self.query_position=BatchedHeadPosition(self.query_position,batch_size=batch_size,sequence_length=sequence)
            self.key_position=BatchedHeadPosition(self.key_position,batch_size=batch_size,sequence_length=sequence)
        h,hk,d=self.query_geometry.heads,self.kv_geometry.heads,self.query_geometry.logical_dimension
        if (self.device.type!='xla' or not compact_raw_gqa_geometry_matches(
                query_heads=h,kv_heads=hk,tokens=sequence,dimension=d,batch_size=batch_size)):
            raise ValueError('compact raw GQA requires actual existing aligned grouped D128/B/S execution semantics')
        self.geometry=TwoAxisEagerPlan(batch_size,h,sequence,d)
        self.native_forward_plan,self.native_backward_plans=raw_gqa_probability_plans(self.geometry,hk)
        self.checkpoint_bound_destination_lifetime=raw_gqa_checkpoint_bound_destinations(
            query_heads=h,kv_heads=hk,tokens=sequence,dimension=d,batch_size=batch_size)
        self.separate_key_plan=SeparateKeyDQPlan(self.native_backward_plans['dq'],hk)
        self.group_plan=BoundedGQAReducePlan(batch_size,h,hk,sequence,d)
        self.sdk_mask=None
        self.pending=None;self.generation=0
        self.forward_calls=self.backward_calls=0
        self.discarded_checkpoint_calls=0

    @property
    def tensors(self):return DenseLogicalHeadAttention.tensors.fget(self)

    @property
    def batch_size(self):return self.geometry.batch_size

    def rebind(self,mapping):DenseLogicalHeadAttention.rebind(self,mapping)

    def _heads(self,matrix,transport,name):
        if self.batch_size==1:
            return DenseLogicalHeadAttention._heads(self,matrix,transport,name)
        g=transport.geometry
        return transport.pad(matrix,name=name).reshape(self.batch_size,self.sequence_length,
            g.heads,g.physical_dimension).transpose(1,2)

    def _matrix(self,heads,transport,name):
        if self.batch_size==1:
            return DenseLogicalHeadAttention._matrix(self,heads,transport,name)
        g=transport.geometry
        if (heads.shape!=(self.batch_size,g.heads,self.sequence_length,g.physical_dimension)
                or heads.device!=self.device or heads.dtype!=torch.bfloat16):
            raise ValueError('raw GQA head transport changed actual B/H/S/D geometry')
        return transport.unpad(heads.transpose(1,2).reshape(self.tokens,g.physical_columns),name=name)

    def _retire(self,*values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    def _buffer(self,name,shape,dtype=torch.float32):
        p=self.native_forward_plan
        allowed={'statistics.pv':(p.vector_shape,torch.float32),
            'maximum':(p.statistics_shape,torch.float32),'inverse':(p.statistics_shape,torch.float32),
            'row_correction':(p.statistics_shape,torch.float32),
            'dq.raw':(p.vector_shape,torch.float32),'dk.raw':(p.vector_shape,torch.float32),
            'dv.raw':(p.vector_shape,torch.float32),
            'dk.group':(self.group_plan.output_shape,torch.bfloat16),
            'dv.group':(self.group_plan.output_shape,torch.bfloat16)}
        if allowed.get(name)!=(tuple(shape),dtype):raise ValueError('raw compact GQA workspace changed its admitted linear shape')
        return self.destinations.buffer('two_axis_raw_gqa.'+name,shape,dtype)

    def _score_operands(self,qs,key_bf16,value):
        # EXACT old raw-GQA order. Do not transplant the module-QK path's
        # FP32-repeat-after-root producer, even though its algebra looks equal.
        h,hk,s,d=self.query_geometry.heads,self.kv_geometry.heads,self.geometry.tokens,self.geometry.dimension
        expanded_bf16,=self._retire(key_bf16.repeat_interleave(h//hk,dim=1))
        expanded,=self._retire(expanded_bf16.float()*math.sqrt(self.scale))
        repeated_value,=self._retire(value.float().repeat_interleave(h//hk,dim=1))
        return self._retire(qs.reshape(self.batch_size*h*s,d),expanded.reshape(self.batch_size*h*s,d),
            repeated_value.reshape(self.batch_size*h*s,d))

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        h,hk,s,d=self.query_geometry.heads,self.kv_geometry.heads,self.geometry.tokens,self.geometry.dimension
        b=self.batch_size;rows=b*s
        training=getattr(context,'training',True)
        if (type(training) is not bool or self.pending is not None
                or query.shape!=(b,s,h,d) or key.shape!=(b,s,hk,d) or value.shape!=(b,hk,s,d)
                or scale!=self.scale or any(t.dtype!=torch.bfloat16 or t.device!=self.device for t in (query,key,value))):
            raise ValueError('raw compact GQA lost its actual input or current checkpoint geometry')
        q=self.query_position.forward(self.query_scale(query.reshape(rows,h*d)),name='q')
        k=self.key_position.forward(key.reshape(rows,hk*d),name='k')
        v=self._heads(value.transpose(1,2).reshape(rows,hk*d),self.kv_transport,'v')
        result=self._sdk_forward(q,k,v)  # Preserve the SDK primal, not FP32 P@V.
        context.saved_tensors=()
        if training:
            root=math.sqrt(self.scale)
            qs,ks=self._retire(q.float()*root,k.float()*root)
            operands=self._score_operands(qs,k,v);p=self.native_forward_plan
            _,mx,iv=self._retire(*build_fp32_probability_forward(p)(*operands,
                self._buffer('statistics.pv',p.vector_shape),self._buffer('maximum',p.statistics_shape),
                self._buffer('inverse',p.statistics_shape)))
            # BF16 K is kept separately so rematerialization preserves the
            # actual expand-before-root grammar. All six tensors are linear.
            context.save_for_backward(qs,ks,k,v,mx,iv)
            self.generation+=1;context.compact_raw_gqa_generation=self.generation
            self.pending=context
        self.forward_calls+=1
        matrix=self._matrix(result,self.query_transport,'sdk_loss_output')
        return matrix.reshape(b,s,h,d).transpose(1,2)

    @torch.no_grad()
    def backward(self,context,gradient):
        h,hk,s,d=self.query_geometry.heads,self.kv_geometry.heads,self.geometry.tokens,self.geometry.dimension
        b=self.batch_size;rows=b*s
        p=self.native_forward_plan
        if (self.pending is not context or getattr(context,'compact_raw_gqa_generation',None)!=self.generation
                or len(context.saved_tensors)!=6 or gradient.shape!=(b,h,s,d)
                or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('raw compact GQA backward lost its current six-linear-tensor checkpoint')
        qs,ks,key_bf16,v,mx,iv=context.saved_tensors
        shapes=((b,h,s,d),(b,hk,s,d),(b,hk,s,d),(b,hk,s,d),p.statistics_shape,p.statistics_shape)
        types=(torch.float32,torch.float32,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32)
        if any(tuple(t.shape)!=shape or t.dtype!=dtype or t.device!=self.device
                for t,shape,dtype in zip(context.saved_tensors,shapes,types,strict=True)):
            raise ValueError('raw compact GQA checkpoint changed actual precision/ownership')
        dy=self._heads(gradient.transpose(1,2).reshape(rows,h*d),self.query_transport,'raw_compact.dy')
        operands=self._score_operands(qs,key_bf16,v)
        dy,=self._retire(dy.float().reshape(p.vector_shape));common=(*operands,dy,mx,iv)
        correction,=self._retire(build_fp32_probability_backward(self.native_backward_plans['row_correction'])(
            *common,self._buffer('row_correction',p.statistics_shape)))
        dq,=self._retire(build_separate_key_dq(self.separate_key_plan)(*common,correction,
            ks.reshape(b*hk*s,d),self._buffer('dq.raw',p.vector_shape)))
        dk,dv=self._retire(*build_fp32_probability_backward(self.native_backward_plans['dkdv'])(*common,correction,
            self._buffer('dk.raw',p.vector_shape),self._buffer('dv.raw',p.vector_shape)))
        root=math.sqrt(self.scale)
        dq,dk,dv=self._retire((dq*root).bfloat16(),(dk*root).bfloat16(),dv.bfloat16())
        reduce=build_bounded_gqa_reduce(self.group_plan)
        dk,dv=self._retire(*(reduce(t,self._buffer(role,self.group_plan.output_shape,torch.bfloat16))
            for t,role in ((dk,'dk.group'),(dv,'dv.group'))))
        qm=self.query_position.backward(dq.reshape(b,h,s,d),name='raw_compiled_gqa.dq')
        km=self.key_position.backward(dk.reshape(b,hk,s,d),name='raw_compiled_gqa.dk')
        vm=self._matrix(dv.reshape(b,hk,s,d),self.kv_transport,'raw_compiled_gqa.dv')
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return qm.reshape(b,s,h,d),km.reshape(b,s,hk,d),vm.reshape(b,s,hk,d).transpose(1,2)

    def discard_completed_checkpoint(self,context,*,completed_boundary=False):
        if (completed_boundary is not True or self.pending is not context
                or getattr(context,'compact_raw_gqa_generation',None)!=self.generation
                or len(context.saved_tensors)!=6):
            raise RuntimeError('raw GQA checkpoint discard requires its actual completed forward boundary')
        context.saved_tensors=()
        self.pending=None
        self.discarded_checkpoint_calls+=1

    def provenance(self):
        return dict(contract='two_axis_raw_SDK_GQA_compact_checkpoint_candidate_v1',
            owner_class=type(self).__module__+'.'+type(self).__qualname__,
            legacy_full_matrix_geometry_guard_UNCHANGED=True,attention_tile=[32,32],
            compact_actual_physical_geometry=dict(B=self.batch_size,Hq=self.geometry.heads,Hkv=self.group_plan.kv_heads,
                S=self.geometry.tokens,D=self.geometry.dimension),
            independent_head_core_range=self.native_forward_plan.program()['core_range'],
            checkpoint_bound_destination_lifetime=getattr(self,'checkpoint_bound_destination_lifetime',False),
            primal='unchanged SDK causal BF16 SDPA',
            score_key='BF16 repeat BEFORE FP32 root',dQ_key='original compact FP32 root K',
            dQ_boundary='BF16 BEFORE inverse partial position',
            dKdV_group='unchanged per-member BF16 then ordered one-pack native reduction',
            checkpoint='linear FP32 qs/ks, BF16 original K/V, FP32 max/inverse',
            full_mask_bytes=0,full_probability_bytes=0,full_resident_adjoint_arena_bytes=0,
            forward_calls=self.forward_calls,backward_calls=self.backward_calls,
            discarded_checkpoint_calls=getattr(self,'discarded_checkpoint_calls',0),
            numerical_qualified=False,model_STRICT5_accepted=False,physical_peak='UNKNOWN')

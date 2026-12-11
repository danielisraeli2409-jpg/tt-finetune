"""Explicit two-axis replacement for the typed compiled BF16-score owner.

Keep the observed query-scalar owner, logical projection ABI and original
BF16 score/adjoint contract. Never construct the old full-square mask or save
probabilities. Only an explicit qualification policy selects this subclass;
legacy behavior and unrelated SDK/position/dropout owners are unchanged.
"""
import os
import torch

from .dense_compiled_bf16_attention import DenseCompiledBF16Attention,CONTRACT
from .dense_head_attention import DenseLogicalHeadAttention
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_bf16_score import (
    BF16ScoreForwardPlan,BF16ScoreBackwardPlan,BF16_MASK_FILL,
    build_bf16_score_forward,build_bf16_score_backward,PHASES)

POLICY_ENV='TT_FINETUNE_COMPILED_BF16_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'


def compiled_bf16_attention_owner_class():
    requested=os.environ.get(POLICY_ENV,'legacy')
    if requested=='legacy':return DenseCompiledBF16Attention
    if requested==CANDIDATE_POLICY:return DenseTwoAxisBF16Attention
    raise ValueError('unknown compiled-BF16 attention memory policy')


class DenseTwoAxisBF16Attention(DenseCompiledBF16Attention):
    def __init__(self,**kwargs):
        # This parent only constructs typed geometry/transport metadata here;
        # the intervening BF16 parent's constructor creates an S-square mask.
        DenseLogicalHeadAttention.__init__(self,**kwargs)
        qg,kg=self.query_geometry,self.kv_geometry
        if (self.device.type!='xla' or self.scale!=1. or qg.heads!=kg.heads
                or qg.logical_dimension!=qg.physical_dimension
                or self.query_position is not None or self.key_position is not None
                or self.statistics_precision!='sdk' or kwargs.get('execution_contract') is None
                or self.aligned_partial_split_contract is not None):
            raise ValueError('two-axis BF16 owner needs its observed aligned MHA/no-position/scale-one contract')
        self.geometry=TwoAxisEagerPlan(1,qg.heads,self.tokens,qg.logical_dimension,mask_fill=BF16_MASK_FILL)
        self.native_forward_plan=BF16ScoreForwardPlan(self.geometry)
        self.native_backward_plans={p:BF16ScoreBackwardPlan(self.geometry,p) for p in PHASES}
        self.pending=None;self.forward_calls=self.backward_calls=0

    @property
    def tensors(self):return ()

    def rebind(self,mapping):
        # DenseOrdinaryLayer retires tensors on the SAME live context. There
        # are no separately retained mask/statistic aliases to remap here.
        pass

    def _buffer(self,role,shape,dtype=torch.bfloat16):
        return self.destinations.buffer('two_axis_bf16.'+role,shape,dtype)

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        if self.pending is not None:raise RuntimeError('consume the BF16 two-axis checkpoint lease before scratch reuse')
        qg=self.query_geometry;p=self.native_forward_plan;g=self.geometry
        training=getattr(context,'training',True)
        if (type(training) is not bool or query.shape!=(1,g.tokens,g.heads,g.dimension)
                or key.shape!=query.shape or value.shape!=g.vector_shape or scale!=self.scale
                or any(t.device!=self.device or t.dtype!=torch.bfloat16 for t in (query,key,value))):
            raise ValueError('BF16 two-axis forward changed actual logical projection ABI')
        qm=self.query_scale(query.reshape(self.tokens,qg.logical_columns))
        q,k,v=self._retire(qm.reshape_as(query).transpose(1,2),key.transpose(1,2),value)
        inputs=self._retire(q.reshape(p.vector_shape),k.reshape(p.vector_shape),v.reshape(p.vector_shape))
        targets=(self._buffer('forward',p.vector_shape),
            self._buffer('maximum',p.statistics_shape,torch.float32),
            self._buffer('inverse',p.statistics_shape,torch.float32))
        out,maximum,inverse=self._retire(*build_bf16_score_forward(p)(*inputs,*targets))
        maximum,inverse=self._retire(maximum.reshape(g.statistics_shape),inverse.reshape(g.statistics_shape))
        context.saved_tensors=(q,k,v,maximum,inverse) if training else ()
        self.pending=context if training else None;self.forward_calls+=1
        return self._retire(out.reshape(g.vector_shape))[0]

    @torch.no_grad()
    def backward(self,context,gradient):
        g=self.geometry;p=self.native_forward_plan;qg=self.query_geometry
        if (self.pending is not context or len(context.saved_tensors)!=5
                or gradient.shape!=g.vector_shape or gradient.device!=self.device or gradient.dtype!=torch.bfloat16):
            raise ValueError('BF16 two-axis backward needs its current compact checkpoint')
        q,k,v,maximum,inverse=context.saved_tensors
        if (any(t.shape!=g.vector_shape or t.device!=self.device or t.dtype!=torch.bfloat16 for t in (q,k,v))
                or any(t.shape!=g.statistics_shape or t.device!=self.device or t.dtype!=torch.float32 for t in (maximum,inverse))):
            raise ValueError('BF16 two-axis saved checkpoint changed precision/geometry')
        common=self._retire(q.reshape(p.vector_shape),k.reshape(p.vector_shape),v.reshape(p.vector_shape),
            gradient.reshape(p.vector_shape),maximum.reshape(p.statistics_shape),inverse.reshape(p.statistics_shape))
        correction=self._buffer('row_correction',p.statistics_shape,torch.float32)
        correction,=self._retire(build_bf16_score_backward(self.native_backward_plans['row_correction'])(*common,correction))
        dq=self._buffer('dq',p.vector_shape)
        dq,=self._retire(build_bf16_score_backward(self.native_backward_plans['dq'])(*common,correction,dq))
        dk,dv=(self._buffer(n,p.vector_shape) for n in ('dk','dv'))
        dk,dv=self._retire(*build_bf16_score_backward(self.native_backward_plans['dkdv'])(*common,correction,dk,dv))
        dq,dk,dv=self._retire(dq.reshape(g.vector_shape).transpose(1,2),
            dk.reshape(g.vector_shape).transpose(1,2),dv.reshape(g.vector_shape))
        # Preserve the existing BF16 query-scalar VJP AFTER BF16 dQ matmul.
        dq=self.query_scale(dq.reshape(self.tokens,qg.logical_columns),backward=True)
        result=self._retire(dq.reshape(1,self.tokens,g.heads,g.dimension),dk,dv)
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return result

    def provenance(self):
        g=self.geometry
        return dict(contract=CONTRACT,owner_class=type(self).__module__+'.'+type(self).__qualname__,
            reported_forward='native_BF16_probability_PV',
            standalone_SDK_forward_is_NOT_this_whole_block_contract=True,
            score_dtype='torch.bfloat16',softmax_dtype='torch.float32',probability_dtype='torch.bfloat16',
            saved_adjoint='compact_BF16_Q_K_V_FP32_maximum_inverse_recompute',
            configured_memory_policy=CANDIDATE_POLICY,physical_plan=vars(self.plan).copy(),
            logical_head_dimension=g.dimension,score_scale=self.scale,
            query_scale_operations=[list(v) for v in self.query_scale_operations],
            causal_mask='bounded32x32_native_BF16_finite_min_additive_no_full_mask_tensor',
            probability_checkpoint_bytes=0,compact_checkpoint_shapes=[list(g.vector_shape)]*3+[list(g.statistics_shape)]*2,
            forward_calls=self.forward_calls,backward_calls=self.backward_calls,
            public_custom_calls_per_forward=1,public_custom_calls_per_backward=3,
            attention_tile=[32,32],no_query_times_S_or_S_times_key_attention_slice=True,
            source_CB_bytes_per_phase=dict(forward=self.native_forward_plan.cb_bytes,
                **{n:p.cb_bytes for n,p in self.native_backward_plans.items()}),
            source_bounds_NOT_physical_peak=True,compiler_private_allocations_and_physical_peak_NOT_observed=True,
            no_runtime_coordinate_or_mask_tensor=True,numerical_accepted=False,lifecycle_accepted=False,
            whole_engine_two_axis_accepted=False,opt_in_candidate_only=True)

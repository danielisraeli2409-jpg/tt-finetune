"""Opt-in compact owner for the observed compiled frozen-key-bias contract.

No legacy full-score forward/backward, mask, or probability checkpoint is
constructed. The parent constructor validates/uploads only linear frozen
state and metadata. All attention arithmetic is fixed32x32 native programs.
Component equivalence is not model/lifecycle or actual peak-memory acceptance.
"""
import os
import torch

from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_baddbmm_observation import DenseBaddbmmAttentionObservation
from .dense_compiled_frontend_baddbmm_attention import DenseCompiledFrontendBaddbmmAttention
from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_frozen_score import (
    FrozenScoreForwardPlan,FrozenScoreBackwardPlan,pack_observed_bias,build_frozen_score)
from ..kernels.tt_lang_logical_head_words import LogicalHeadWordsPlan,build_logical_head_words
from .dense_frozen_score_memory import FrozenScoreWorkspace

POLICY_ENV='TT_FINETUNE_COMPILED_FROZEN_SCORE_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'
PHASES=('row_correction','dq','dkdv')


def compiled_frozen_score_attention_owner_class():
    policy=os.environ.get(POLICY_ENV,'legacy')
    if policy=='legacy':
        # Preserve the legacy bridge's late module lookup. Besides normal
        # source identity, host-only constructor tests replace this boundary;
        # a collection-time cached class must never bypass their mock.
        from . import dense_compiled_frontend_baddbmm_attention as legacy
        return legacy.DenseCompiledFrontendBaddbmmAttention
    if policy==CANDIDATE_POLICY:return DenseTwoAxisFrozenScoreAttention
    raise ValueError('unknown compiled frozen-score attention memory policy')


def frozen_score_geometry(plan,observation):
    """Pure geometry/semantics admission, not model-name or capacity proof."""
    if (not isinstance(plan,DenseEagerAttentionPlan)
            or not isinstance(observation,DenseBaddbmmAttentionObservation)
            or not isinstance(observation.arithmetic,DenseAttentionExecutionContract)):
        raise ValueError('two-axis frozen score requires its actual typed observation')
    c,m=observation.arithmetic,observation.mask_contract
    batch=observation.batch_size
    if (type(batch) is not int or batch<=0
            or tuple(observation.bias.shape)!=(batch*plan.query_heads,1,plan.tokens)):
        raise ValueError('two-axis frozen score requires the complete actual batch bias geometry')
    if c.probability_dropout is not None or c.score_output_dtype!=torch.bfloat16:
        raise ValueError('two-axis frozen score does not represent this dropout or score precision')
    c.requires_bounded_eager()
    if ((plan.tokens,plan.query_heads,plan.kv_heads,plan.dimension)!=(
            observation.physical_tokens,observation.query_heads,observation.kv_heads,observation.head_dimension)
            or plan.query_heads!=plan.kv_heads or plan.window is not None
            or observation.beta!=1 or c.query_scale_operations or c.score_scale_operations
            or c.position_provenance or c.probability_dropout is not None
            or c.score_operand_dtype!=torch.bfloat16 or c.softmax_input_dtype!=torch.float32
            or c.softmax_output_dtype!=torch.float32 or c.probability_dtype!=torch.bfloat16
            or m.score_mask_operation!='additive' or m.mask_dtype!=torch.bfloat16
            or m.mask_after_phase!=0 or m.clamp_min is not None
            or m.window is not None or m.mask_fill!=torch.finfo(torch.bfloat16).min
            or plan.mask_fill!=m.mask_fill):
        raise ValueError('two-axis frozen score does not represent this head/mask/position/dropout precision contract')
    m.require_geometry(tokens=plan.tokens,expected_window=None)
    return TwoAxisEagerPlan(batch,plan.query_heads,plan.tokens,(plan.dimension+31)//32*32,mask_fill=plan.mask_fill)


class DenseTwoAxisFrozenScoreAttention(DenseCompiledFrontendBaddbmmAttention):
    fixed_attention_tile_tokens=32
    actual_batch_owned=True

    def __init__(self,plan,observation,**kwargs):
        geometry=frozen_score_geometry(plan,observation)
        if (kwargs.get('physical_dimension') is not None or kwargs.get('dropout_owner') is not None
                or kwargs.get('dropout_controller') is not None):
            raise ValueError('two-axis frozen score owns logical-head padding internally and has no dropout owner yet')
        # This constructor has only typed metadata and O(H*S) bias state.
        # Never call the parent's full-score forward or probability backward.
        super().__init__(plan,observation,**kwargs)
        self.geometry=geometry
        self.native_forward_plan=FrozenScoreForwardPlan(geometry,observation.alpha)
        self.native_backward_plans={p:FrozenScoreBackwardPlan(geometry,p,observation.alpha) for p in PHASES}
        self.workspace=FrozenScoreWorkspace(geometry,plan.dimension,observation.alpha)
        # The existing public bridge retires/rebinds owner.bias. Keep exactly
        # that ONE retained frozen-state authority, now linear packed storage.
        raw=self.bias.float().reshape(geometry.batch_size,plan.query_heads,1,plan.tokens)
        self.bias,=self._retire(pack_observed_bias(raw,self.native_forward_plan))
        self.pending=None;self.forward_calls=self.backward_calls=0

    def _buffer(self,name,shape,dtype):
        if self.workspace.destination_specs().get(name)!=(tuple(shape),dtype):
            raise ValueError('frozen-score destination is outside its admitted owned workspace')
        return self.destinations.buffer('two_axis_frozen_score.'+name,shape,dtype)

    @property
    def logical_vector_shape(self):
        return self.geometry.batch_size,self.plan.query_heads,self.plan.tokens,self.plan.dimension

    def _validate_inputs(self,q,k,v):
        if (any(tuple(value.shape)!=self.logical_vector_shape for value in (q,k,v))
                or any(value.dtype!=torch.bfloat16 or value.device!=self.device for value in (q,k,v))):
            raise ValueError('compact frozen-score inputs differ from actual observed B/H/S/D geometry')

    def _physical_input(self,value,name):
        if self.plan.dimension==self.geometry.dimension:
            return self._retire(value.reshape(self.native_forward_plan.vector_shape))[0]
        # This is raw BF16 page transport, not an FP pad/transpose reduction.
        # Alpha remains the ACTUAL observation; physical D is storage only.
        plan=LogicalHeadWordsPlan(self.geometry.batch_size,self.plan.query_heads,self.plan.tokens,self.plan.dimension,True)
        target=self._buffer('pad.'+name,plan.output_shape,torch.bfloat16)
        return self._retire(build_logical_head_words(plan)(value,target))[0]

    def _logical_output(self,value,name):
        if self.plan.dimension==self.geometry.dimension:
            return self._retire(value.reshape(self.logical_vector_shape))[0]
        plan=LogicalHeadWordsPlan(self.geometry.batch_size,self.plan.query_heads,self.plan.tokens,self.plan.dimension,False)
        target=self._buffer('unpad.'+name,plan.output_shape,torch.bfloat16)
        return self._retire(build_logical_head_words(plan)(value,target))[0]

    @torch.no_grad()
    def forward(self,context,q,k,v,*,training=True):
        if self.pending is not None:
            raise RuntimeError('consume the frozen-score compact checkpoint before scratch reuse')
        if type(training) is not bool:
            raise ValueError('frozen-score training flag must be an actual Boolean')
        self._validate_inputs(q,k,v)
        p=self.native_forward_plan
        q,k,v=(self._physical_input(t,n) for t,n in zip((q,k,v),('q','k','v'),strict=True))
        q,k,v=self._retire(q.float().reshape(p.vector_shape),k.float().reshape(p.vector_shape),v.reshape(p.vector_shape))
        targets=(self._buffer('forward',p.vector_shape,torch.bfloat16),
            self._buffer('maximum',p.statistics_shape,torch.float32),
            self._buffer('inverse',p.statistics_shape,torch.float32))
        out,maximum,inverse=self._retire(*build_frozen_score(p)(q,k,v,self.bias,*targets))
        context.saved_tensors=(q,k,v,maximum,inverse) if training else ()
        self.pending=context if training else None;self.forward_calls+=1
        return self._logical_output(out,'forward')

    @torch.no_grad()
    def backward(self,context,gradient):
        p=self.native_forward_plan;g=self.geometry
        if (self.pending is not context or len(context.saved_tensors)!=5
                or tuple(gradient.shape)!=self.logical_vector_shape or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('two-axis frozen-score backward requires its current compact checkpoint')
        q,k,v,maximum,inverse=context.saved_tensors
        shapes=[p.vector_shape]*3+[p.statistics_shape]*2
        dtypes=[torch.float32,torch.float32,torch.bfloat16,torch.float32,torch.float32]
        if any(tuple(t.shape)!=shape or t.dtype!=dtype or t.device!=self.device
                for t,shape,dtype in zip(context.saved_tensors,shapes,dtypes,strict=True)):
            raise ValueError('two-axis frozen-score checkpoint changed actual geometry or precision')
        common=self._retire(q,k,v,self._physical_input(gradient,'dy'),self.bias,maximum,inverse)
        correction=self._buffer('row_correction',p.statistics_shape,torch.float32)
        correction,=self._retire(build_frozen_score(self.native_backward_plans['row_correction'])(*common,correction))
        dq=self._buffer('dq',p.vector_shape,torch.bfloat16)
        dq,=self._retire(build_frozen_score(self.native_backward_plans['dq'])(*common,correction,dq))
        dk,dv=(self._buffer(n,p.vector_shape,torch.bfloat16) for n in ('dk','dv'))
        dk,dv=self._retire(*build_frozen_score(self.native_backward_plans['dkdv'])(*common,correction,dk,dv))
        result=tuple(self._logical_output(t,n) for t,n in zip((dq,dk,dv),('dq','dk','dv'),strict=True))
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return result

    def provenance(self):
        p=self.native_forward_plan;g=self.geometry
        return dict(contract='two_axis_compiled_frozen_score_F32_VJP_alpha_candidate_v1',
            owner_class=type(self).__module__+'.'+type(self).__qualname__,
            observed_consumer=self.observation.provenance(),configured_memory_policy=CANDIDATE_POLICY,
            attention_tile=[32,32],actual_physical_sequence=g.tokens,logical_head_dimension=self.plan.dimension,
            actual_physical_batch=g.batch_size,
            physical_head_dimension=g.dimension,
            partial_head_transport='raw_BF16_words_zero_tail_logical_D_alpha' if self.plan.dimension!=g.dimension else None,
            score_dtype='FP32_QK_alpha_frozen_bias_then_BF16_score_and_additive_mask',
            softmax_dtype='torch.float32',probability_dtype='torch.bfloat16',
            adjoint='BF16_dP_FP32_softmax_VJP_FP32_alpha_FP32_dQ_dK_then_terminal_BF16',
            compiled_BF16_FP32_dScore_roundtrip_elided=True,literal_Q_transpose_dS=True,
            compact_checkpoint_shapes=[list(p.vector_shape)]*3+[list(p.statistics_shape)]*2,
            frozen_bias_storage_shape=list(self.bias.shape),frozen_bias_storage_bytes=self.bias.numel()*self.bias.element_size(),
            probability_checkpoint_bytes=0,no_full_mask_tensor=True,
            no_Cq_times_S_or_S_times_Ck_attention_workspace=True,
            forward_calls=self.forward_calls,backward_calls=self.backward_calls,
            public_custom_calls_per_forward=5 if self.plan.dimension!=g.dimension else 1,
            public_custom_calls_per_backward=7 if self.plan.dimension!=g.dimension else 3,
            partial_head_transport_source_CB_bytes_per_core=10240 if self.plan.dimension!=g.dimension else 0,
            owned_workspace=self.workspace.provenance(),
            source_CB_bytes_per_phase=dict(forward=p.cb_bytes,**{n:v.cb_bytes for n,v in self.native_backward_plans.items()}),
            source_bounds_NOT_actual_physical_memory_evidence=True,
            registered_public_dispatch=True,default_public_selected=False,
            native_qualified=False,lifecycle_accepted=False,whole_engine_two_axis_accepted=False)

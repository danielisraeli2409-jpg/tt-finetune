"""Compact native parallel-replay FP32 probability contract, opt-in only.

Keep SDK reported forward, actual split-root scale, BF16 positioned Q/K and
the resource-selected resident or batched adjoint's distinct terminal scale/
casts. Recompute fixed attention tiles instead of saving P. The distinct
raw-position replay and GQA contracts are not silently substituted.
"""
import math
import os
import torch

from .dense_compiled_attention import (
    DenseCompiledAttention,compiled_sdpa_loss_scale,compiled_mha_resident_l1_fits,
    _position_contract_provenance)
from .dense_head_attention import DenseLogicalHeadAttention
from .dense_compiled_padded_attention import (
    DenseCompiledPaddedAttention, PADDED_MHA_CONTRACT, compact_parallel_head_width,
)
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_fp32_probability import (
    FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,PHASES,
    build_fp32_probability_forward,build_fp32_probability_backward)

from ..kernels.tt_lang_two_axis_output_schedule import output_scheduled_plan

POLICY_ENV='TT_FINETUNE_COMPILED_PARALLEL_ATTENTION_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'


def compact_parallel_attention_configured():
    return os.environ.get(POLICY_ENV, 'legacy') == CANDIDATE_POLICY


def parallel_attention_selection_options(legacy_probability_bytes):
    if type(legacy_probability_bytes) is not int or legacy_probability_bytes<=0:
        raise ValueError('parallel selection needs its explicit legacy reservation identity')
    requested=os.environ.get(POLICY_ENV,'legacy')
    if requested not in ('legacy',CANDIDATE_POLICY):raise ValueError('unknown parallel-attention memory policy')
    selected=requested==CANDIDATE_POLICY
    return dict(probability_workspace_bytes=0 if selected else legacy_probability_bytes,
        attention_memory_policy=CANDIDATE_POLICY if selected else None)


def parallel_attention_memory_owner_class(legacy):
    requested=os.environ.get(POLICY_ENV,'legacy')
    if requested=='legacy':return legacy
    if requested!=CANDIDATE_POLICY:raise ValueError('unknown parallel-attention memory policy')
    if legacy is DenseCompiledAttention:return DenseTwoAxisCompiledFP32Attention
    if legacy is DenseCompiledPaddedAttention:return DenseTwoAxisCompiledPaddedFP32Attention
    raise NotImplementedError('two-axis parallel candidate does not represent this actual head-owner contract')


class DenseTwoAxisCompiledFP32Attention(DenseCompiledAttention):
    @staticmethod
    def _compact_head_geometry_matches(query,key):
        return (query.heads==key.heads and query.logical_dimension==key.logical_dimension
            and query.logical_dimension==query.physical_dimension==key.physical_dimension
            and compact_parallel_head_width(query.logical_dimension))

    def __init__(self,*,batch_size=1,replay_position_contract='fp32_q_heads_k_tokens',
                 loss_forward_contract='compiled_tt_split_root_scale',**kwargs):
        if (replay_position_contract not in ('bf16_heads','fp32_q_heads_k_tokens')
                or loss_forward_contract!='compiled_tt_split_root_scale'):
            raise ValueError('two-axis parallel owner needs its observed split-root reported-forward contract')
        sequence=kwargs['tokens']
        if type(batch_size) is not int or batch_size<=0:
            raise ValueError('parallel attention requires actual positive batch geometry')
        if batch_size!=1:
            cosine,sine=kwargs['cosine'],kwargs['sine']
            if (cosine is None)!=(sine is None) or (cosine is not None and (
                    not isinstance(cosine,torch.Tensor) or cosine.shape[:2]!=(1,sequence)
                    or sine.shape!=cosine.shape)):
                raise ValueError('parallel batch position needs shared physical-S frozen tables')
            kwargs=dict(kwargs,tokens=batch_size*sequence,
                cosine=None if cosine is None else cosine.repeat(1,batch_size,1),
                sine=None if sine is None else sine.repeat(1,batch_size,1))
        # Avoid the parent's full mask, full probability owner and resident
        # scratch constructor. Existing position/scale transports are linear.
        DenseLogicalHeadAttention.__init__(self,**kwargs)
        self.batch_size,self.sequence_length=batch_size,sequence
        if batch_size!=1:
            from .dense_batched_affine_gated_attention import BatchedHeadPosition
            if self.query_position is not None:
                self.query_position=BatchedHeadPosition(self.query_position,batch_size=batch_size,sequence_length=sequence)
                self.key_position=BatchedHeadPosition(self.key_position,batch_size=batch_size,sequence_length=sequence)
            from ..kernels.tt_lang_explicit_scale_sdpa import ExplicitScaleSDPAPlan
            self.plan=ExplicitScaleSDPAPlan(batch_size,self.query_geometry.heads,self.kv_geometry.heads,sequence,
                self.query_geometry.physical_dimension,self.scale)
        qg,kg=self.query_geometry,self.kv_geometry
        if (self.device.type!='xla' or kwargs.get('execution_contract') is None
                or not self._compact_head_geometry_matches(qg,kg) or self.scale!=qg.attention_scale):
            raise ValueError('two-axis parallel owner requires its actual represented MHA head/scale contract')
        self.resident_terminal=compiled_mha_resident_l1_fits(tokens=sequence,dimension=qg.physical_dimension)
        self.replay_position_contract,self.loss_forward_contract=replay_position_contract,loss_forward_contract
        self.loss_forward_scale=compiled_sdpa_loss_scale(self.scale,contract=loss_forward_contract)
        self.root_scale=math.sqrt(self.scale)
        self.geometry=TwoAxisEagerPlan(batch_size,qg.heads,sequence,qg.physical_dimension)
        self.native_forward_plan=output_scheduled_plan(FP32ProbabilityForwardPlan(self.geometry,'additive'))
        self.native_backward_plans={n:output_scheduled_plan(FP32ProbabilityBackwardPlan(self.geometry,n,'additive')) for n in PHASES}
        self.pending=None;self.forward_calls=self.backward_calls=0;self.compact_forward_calls=0
        from .dense_parallel_attention_memory import ParallelAttentionWorkspace
        self.memory_workspace=ParallelAttentionWorkspace.from_owner(self)

    @property
    def tensors(self):return DenseLogicalHeadAttention.tensors.fget(self)

    def rebind(self,mapping):
        DenseLogicalHeadAttention.rebind(self,mapping)

    def boundary_scratch_names(self):
        return tuple(self.memory_workspace.destination_specs())

    def _retire(self,*ts):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(ts),allow_materialized_aliases=True)

    def _buffer(self,name,shape):
        return self.destinations.buffer('two_axis_parallel_fp32.'+name,shape,torch.float32)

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
            raise ValueError('parallel batch transport changed its actual BF16 B/H/S/D geometry')
        return transport.unpad(heads.transpose(1,2).reshape(self.tokens,g.physical_columns),name=name)

    def _sdk_forward(self,q,k,v):
        import tt_torch.custom_ops
        return torch.ops.tt.scaled_dot_product_attention(q,k,v,None,True,self.loss_forward_scale)

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        if getattr(self,'_original_replay_phase',False):
            raise NotImplementedError('unrounded original position replay is a distinct numerical contract')
        if self.pending is not None:raise RuntimeError('consume the parallel two-axis checkpoint lease before scratch reuse')
        qg,kg=self.query_geometry,self.kv_geometry;g=self.geometry;p=self.native_forward_plan
        b,s,rows=g.batch_size,g.tokens,g.batch_size*g.tokens
        training=getattr(context,'training',True);parallel=getattr(self,'_compiled_parallel_replay_phase',False)
        if (type(training) is not bool or type(parallel) is not bool
                or query.shape!=(b,s,qg.heads,qg.logical_dimension)
                or key.shape!=(b,s,kg.heads,kg.logical_dimension)
                or value.shape!=(b,kg.heads,s,kg.logical_dimension) or scale!=self.scale
                or any(t.dtype!=torch.bfloat16 or t.device!=self.device for t in (query,key,value))):
            raise ValueError('parallel two-axis forward changed its actual BF16 projection ABI')
        if parallel and not training:raise ValueError('parallel rematerialization requires its owned training checkpoint')
        qm=self.query_scale(query.reshape(rows,qg.logical_columns))
        km=key.reshape(rows,kg.logical_columns)
        q=(self._heads(qm,self.query_transport,'q') if self.query_position is None
            else self.query_position.forward(qm,name='q'))
        k=(self._heads(km,self.kv_transport,'k') if self.key_position is None
            else self.key_position.forward(km,name='k'))
        v=self._heads(value.transpose(1,2).reshape(rows,kg.logical_columns),self.kv_transport,'v')
        result=self._sdk_forward(q,k,v)
        context.saved_tensors=()
        if training:
            qs,ks,v=self._retire(q.float()*self.root_scale,k.float()*self.root_scale,v)
            operands=self._retire(qs.reshape(p.vector_shape),ks.reshape(p.vector_shape),v.float().reshape(p.vector_shape))
            out=self._buffer('forward',p.vector_shape);maximum=self._buffer('maximum',p.statistics_shape)
            inverse=self._buffer('inverse',p.statistics_shape)
            out,maximum,inverse=self._retire(*build_fp32_probability_forward(p)(*operands,out,maximum,inverse))
            maximum,inverse=self._retire(maximum.reshape(g.statistics_shape),inverse.reshape(g.statistics_shape))
            context.saved_tensors=(qs,ks,v,maximum,inverse);self.pending=context
            self.compact_forward_calls+=1
            if parallel:result=out.reshape(g.vector_shape).bfloat16()
        self.forward_calls+=1
        logical=self._matrix(result,self.query_transport,'output')
        return logical.reshape(b,s,qg.heads,qg.logical_dimension).transpose(1,2)

    @torch.no_grad()
    def backward(self,context,gradient):
        g=self.geometry;p=self.native_forward_plan;qg,kg=self.query_geometry,self.kv_geometry
        b,s,rows=g.batch_size,g.tokens,g.batch_size*g.tokens
        if (self.pending is not context or len(context.saved_tensors)!=5
                or gradient.shape!=(b,qg.heads,s,qg.logical_dimension)
                or gradient.device!=self.device or gradient.dtype!=torch.bfloat16):
            raise ValueError('parallel two-axis backward needs its current compact checkpoint')
        qs,ks,v,maximum,inverse=context.saved_tensors
        if (any(t.shape!=g.vector_shape or t.dtype!=dtype or t.device!=self.device
                for t,dtype in zip((qs,ks,v),(torch.float32,torch.float32,torch.bfloat16),strict=True))
                or any(t.shape!=g.statistics_shape or t.dtype!=torch.float32 or t.device!=self.device for t in (maximum,inverse))):
            raise ValueError('parallel two-axis checkpoint changed actual precision/geometry')
        do=self._heads(gradient.transpose(1,2).reshape(rows,qg.logical_columns),self.query_transport,'do')
        common=self._retire(qs.reshape(p.vector_shape),ks.reshape(p.vector_shape),v.float().reshape(p.vector_shape),
            do.float().reshape(p.vector_shape),maximum.reshape(p.statistics_shape),inverse.reshape(p.statistics_shape))
        correction=self._buffer('row_correction',p.statistics_shape)
        correction,=self._retire(build_fp32_probability_backward(self.native_backward_plans['row_correction'])(*common,correction))
        dq=self._buffer('dq',p.vector_shape)
        dq,=self._retire(build_fp32_probability_backward(self.native_backward_plans['dq'])(*common,correction,dq))
        dk,dv=(self._buffer(n,p.vector_shape) for n in ('dk','dv'))
        dk,dv=self._retire(*build_fp32_probability_backward(self.native_backward_plans['dkdv'])(*common,correction,dk,dv))
        dq,dk,dv=self._retire(dq.reshape(g.vector_shape),dk.reshape(g.vector_shape),dv.reshape(g.vector_shape))
        if self.resident_terminal:
            # Existing short resident publishes root-scaled BF16 AFTER dK's
            # final transpose. Keep that different terminal caller, selected
            # by the actual unchanged L1 planner, not a sequence/model name.
            dq=(dq*self.root_scale).bfloat16()
            dk=(dk*self.root_scale).bfloat16()
        else:
            # Preserve the existing batched adjoint's SCALE -> BF16 -> TRANSPOSE
            # order for dK, not a changed elementwise matrix-layout consumer.
            dkt,=self._retire(dk.transpose(-1,-2))
            dq=(dq*self.root_scale).bfloat16()
            dk=(dkt*self.root_scale).bfloat16().transpose(-1,-2)
        dv=dv.bfloat16();dq,dk,dv=self._retire(dq,dk,dv)
        qm=(self._matrix(dq,self.query_transport,'dq') if self.query_position is None else self.query_position.backward(dq,name='dq'))
        km=(self._matrix(dk,self.kv_transport,'dk') if self.key_position is None else self.key_position.backward(dk,name='dk'))
        vm=self._matrix(dv,self.kv_transport,'dv')
        result=self._retire(self.query_scale(qm,backward=True).reshape(b,s,qg.heads,qg.logical_dimension),
            km.reshape(b,s,kg.heads,kg.logical_dimension),vm.reshape(b,s,kg.heads,kg.logical_dimension).transpose(1,2))
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return result

    def provenance(self):
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,
            configured_memory_policy=CANDIDATE_POLICY,logical_head_dimension=self.query_geometry.logical_dimension,
            query_heads=self.query_geometry.heads,kv_heads=self.kv_geometry.heads,physical_sequence=self.sequence_length,
            **(dict(physical_batch_size=self.batch_size,projection_and_position_rows=self.tokens)
                if self.batch_size!=1 else {}),
            score_scale=self.scale,root_scale=self.root_scale,loss_forward_contract=self.loss_forward_contract,
            loss_forward_scale=self.loss_forward_scale,forward_owner='unchanged existing SDK causal Flash BF16',
            saved_forward_contract='compact_FP32_root_Q_K_BF16_V_FP32_maximum_inverse_no_probability',
            backward_owner=('two_axis_raw_FP32_then_existing_short_resident_root_BF16_terminal_contract'
                if self.resident_terminal else 'two_axis_raw_FP32_then_existing_batched_root_BF16_terminal_contract'),
            selected_reference_terminal_contract=('resident_root_after_final_dK_transpose_BF16'
                if self.resident_terminal else 'batched_root_before_final_dK_transpose_BF16'),
            terminal_selection='unchanged_compiled_mha_resident_L1_planner',
            full_probability_bytes=0,compiler_private_score_bytes=0,attention_tile=[32,32],
            public_custom_calls_per_compact_forward=1,public_custom_calls_per_backward=3,
            forward_calls=self.forward_calls,backward_calls=self.backward_calls,compact_forward_calls=self.compact_forward_calls,
            replay_position_contract=self.replay_position_contract,
            position_owners=(None if self.query_position is None else {name:dict(
                owner_class=type(position.rope).__module__+'.'+type(position.rope).__qualname__,
                contract=_position_contract_provenance(position.rope)) for name,position in (('query',self.query_position),('key',self.key_position))}),
            owned_workspace=self.memory_workspace.provenance(),
            attention_core_grid=list(getattr(self.native_forward_plan,'core_grid',(1,1))),
            scheduling='complete_independent_output_rows_no_split_reductions',
            boundary_scratch_cache=self.destinations.boundary_release_provenance(),
            no_query_times_S_or_S_times_key_attention_slice=True,no_full_mask_tensor=True,
            reported_only_forward_retains_no_adjoint_checkpoint=True,
            source_CB_bytes_per_phase=dict(forward=self.native_forward_plan.cb_bytes,
                **{n:p.cb_bytes for n,p in self.native_backward_plans.items()}),
            source_bounds_NOT_measured_physical_peak=True,numerical_accepted=False,
            whole_engine_two_axis_accepted=False,default_public_selected=False,
            distinct_resident_raw_position_replay_GQA_contracts_NOT_covered=True)


class DenseTwoAxisCompiledPaddedFP32Attention(DenseTwoAxisCompiledFP32Attention,DenseCompiledPaddedAttention):
    """Same literal terminal with typed padded transport; never physical-D scale.

    Keep the preexisting padded-owner type requirement used by the actual
    parallel engine. No legacy constructor, mask, probability or resident arena
    is allocated. Forward/BW/position transport remains the shared caller.
    """
    @staticmethod
    def _compact_head_geometry_matches(query,key):
        return (query.heads==key.heads and query.logical_dimension==key.logical_dimension==80
            and query.physical_dimension==key.physical_dimension==96)

    def __init__(self,*,replay_position_contract='bf16_heads',**kwargs):
        DenseTwoAxisCompiledFP32Attention.__init__(self,replay_position_contract=replay_position_contract,**kwargs)

    def provenance(self):
        result=DenseTwoAxisCompiledFP32Attention.provenance(self)
        result.update(physical_head_contract=PADDED_MHA_CONTRACT,
            physical_head_dimension=self.query_geometry.physical_dimension,
            padding_is_word_transport_not_scale_or_mathematical_channels=True,
            padded_geometry_construction_NOT_model_accuracy_acceptance=True)
        return result

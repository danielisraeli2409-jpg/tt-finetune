"""Complete compact SDK-reported/raw-position original-TT replay attention.

The actual replay engine performs reported FW with training=False, then ONE
raw-position recomputation with training=True and its sole backward context.
Preserve those distinct numerical paths, existing position helpers and scale/
BF16 boundaries. Neither pass constructs full P/mask. This owner is NOT the
different direct prescaled-resident or parallel-affine adjoint contract.
"""
import hashlib
import math
import os
from pathlib import Path

import torch

from .dense_compiled_attention import (DenseCompiledAttention,compiled_sdpa_loss_scale,
    split_position_replay_forward,split_position_replay_backward,_position_contract_provenance)
from .dense_fp32_split_position import DenseFP32SplitRope
from .dense_head_attention import DenseLogicalHeadAttention
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_fp32_probability import (
    FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,PHASES,
    build_fp32_probability_forward,build_fp32_probability_backward)

POLICY_ENV='TT_FINETUNE_COMPILED_RESIDENT_REPLAY_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'
SAFE_BRANCH_CONTRACT='original_tt_safe_streamed_branch_reported_checkpoints_v1'
REPLAY_POSITION={
    'original_compiled_tt_branch_replay':'fp32_q_heads_k_tokens',
    'original_compiled_tt_pre_norm_replay':'bf16_heads'}


def configured_resident_replay_memory_policy():
    policy=os.environ.get(POLICY_ENV,'legacy')
    if policy not in ('legacy',CANDIDATE_POLICY):raise ValueError('unknown original-replay attention memory policy')
    return policy


def resident_replay_sequence_matches(sequence_buckets, *, policy=None):
    """Construction geometry only, not numerical or physical-fit acceptance.

    The legacy full-probability owner keeps its exact S128-only contract.
    The fixed two-axis owner has sequence-linear operands and independently
    bounded scratch. Admit one actual tiled bucket; do not infer bucket-switch,
    batch, head, position or other semantic support from this predicate.
    """
    buckets=tuple(sequence_buckets)
    if policy is None:
        policy=configured_resident_replay_memory_policy()
    if policy=='legacy':
        return buckets==(128,)
    if policy!=CANDIDATE_POLICY:
        raise ValueError('unknown original-replay attention memory policy')
    return (len(buckets)==1 and type(buckets[0]) is int
        and 128<=buckets[0]<2**31 and buckets[0]%32==0)


def resident_replay_selection_options(legacy_probability_bytes):
    if type(legacy_probability_bytes) is not int or legacy_probability_bytes<=0:
        raise ValueError('original replay needs its explicit legacy reservation identity')
    selected=configured_resident_replay_memory_policy()==CANDIDATE_POLICY
    return dict(probability_workspace_bytes=0 if selected else legacy_probability_bytes,
        attention_memory_policy=CANDIDATE_POLICY if selected else None)


def build_compiled_replay_attention(*,numerical_contract,**kwargs):
    if kwargs.get('batch_size', 1) != 1 and configured_resident_replay_memory_policy() != CANDIDATE_POLICY:
        raise ValueError('batched attention replay needs its bounded original contract')
    if numerical_contract==SAFE_BRANCH_CONTRACT:
        if configured_resident_replay_memory_policy()!=CANDIDATE_POLICY:
            raise ValueError('safe branch replay requires the bounded two-axis policy')
        from .dense_safe_streamed_branch import DenseSafeStreamedBranchAttention
        return DenseSafeStreamedBranchAttention(numerical_contract=numerical_contract,**kwargs)
    if numerical_contract not in REPLAY_POSITION:
        raise ValueError('compact resident replay requires an actual represented engine contract')
    if configured_resident_replay_memory_policy()=='legacy':return DenseCompiledAttention(**kwargs)
    return DenseTwoAxisResidentReplayAttention(numerical_contract=numerical_contract,**kwargs)


class DenseTwoAxisResidentReplayAttention(DenseCompiledAttention):
    def __init__(self,*,numerical_contract,replay_position_contract='fp32_q_heads_k_tokens',
            loss_forward_contract='sdk_causal',batch_size=1,**kwargs):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError('compact replay requires a positive physical batch')
        self.batch_size=batch_size
        if (numerical_contract not in REPLAY_POSITION or REPLAY_POSITION[numerical_contract]!=replay_position_contract
                or loss_forward_contract!='sdk_causal'):
            raise ValueError('compact replay must preserve its actual engine/position/reported-forward contract')
        # Skip the old probability/mask/resident-workspace constructor; retain
        # the SAME linear head/scale/position ownership and frozen uploads.
        DenseLogicalHeadAttention.__init__(self,**kwargs)
        qg,kg=self.query_geometry,self.kv_geometry
        contract=kwargs.get('execution_contract')
        if (self.device.type!='xla' or contract is None or contract.algorithm!='sdpa'
                or qg.heads!=kg.heads or qg.logical_dimension!=kg.logical_dimension
                or qg.logical_dimension!=qg.physical_dimension or kg.logical_dimension!=kg.physical_dimension
                or self.scale!=qg.attention_scale
                or self.query_position is None or self.key_position is None
                or not isinstance(self.query_position.rope,DenseFP32SplitRope)
                or not isinstance(self.key_position.rope,DenseFP32SplitRope)):
            raise ValueError('compact original replay requires actual aligned MHA and typed FP32 split-position owners')
        contract.requires_streamed_sdpa()
        self.rows=self.batch_size*self.tokens
        if self.batch_size!=1:
            from .dense_head_geometry import DenseHeadTransport
            self.query_transport=DenseHeadTransport(qg,tokens=self.rows,device=self.device,destinations=self.destinations)
            self.kv_transport=DenseHeadTransport(kg,tokens=self.rows,device=self.device,destinations=self.destinations)
        self.numerical_contract=numerical_contract
        self.replay_position_contract,self.loss_forward_contract=replay_position_contract,loss_forward_contract
        self.loss_forward_scale=compiled_sdpa_loss_scale(self.scale,contract=loss_forward_contract)
        self.root_scale=math.sqrt(self.scale)
        self.geometry=TwoAxisEagerPlan(self.batch_size,qg.heads,self.tokens,qg.physical_dimension)
        self.native_forward_plan=FP32ProbabilityForwardPlan(self.geometry,'additive')
        self.native_backward_plans={phase:FP32ProbabilityBackwardPlan(self.geometry,phase,'additive') for phase in PHASES}
        self.pending=None;self.generation=0
        self.forward_calls=self.backward_calls=self.reported_forward_calls=self.rematerialization_calls=0

    @property
    def tensors(self):return DenseLogicalHeadAttention.tensors.fget(self)

    def rebind(self,mapping):
        # Containing layers rebind their actual context.saved_tensors. Do not
        # apply that mapping twice or retain separate stale checkpoint roots.
        DenseLogicalHeadAttention.rebind(self,mapping)

    def boundary_scratch_names(self):
        from .dense_resident_replay_memory import ResidentReplayWorkspace
        return tuple(ResidentReplayWorkspace(self.geometry).destination_specs())

    def _retire(self,*values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    def _heads(self,matrix,transport,name):
        if self.batch_size==1:
            return super()._heads(matrix,transport,name)
        g=transport.geometry
        return transport.pad(matrix,name=name).reshape(
            self.batch_size,self.tokens,g.heads,g.physical_dimension).transpose(1,2)

    def _matrix(self,heads,transport,name):
        if self.batch_size==1:
            return super()._matrix(heads,transport,name)
        g=transport.geometry
        if (heads.shape!=(self.batch_size,g.heads,self.tokens,g.physical_dimension)
                or heads.dtype!=torch.bfloat16 or heads.device!=self.device):
            raise ValueError('batched branch attention changed physical BF16 head geometry')
        return transport.unpad(heads.transpose(1,2).reshape(self.rows,g.physical_columns),name=name)

    def _position(self,matrix,position,transport,name):
        if self.batch_size==1:
            return position.forward(matrix,name=name)
        # Actual batch geometry matters to compiler rounding. Position the
        # whole batch, never serialize independent B1 RoPE computations.
        return position.rope.forward(self._heads(matrix,transport,name),name='head_position.'+name)

    def _buffer(self,name,*,statistics=False):
        if name not in ('forward','maximum','inverse','row_correction','dq','dk','dv'):
            raise ValueError('compact replay has no full probability/mask scratch destination')
        shape=self.native_forward_plan.statistics_shape if statistics else self.native_forward_plan.vector_shape
        if statistics!=(name in ('maximum','inverse','row_correction')):
            raise ValueError('compact replay destination changed its vector/statistic role')
        return self.destinations.buffer('two_axis_resident_replay.'+name,shape,torch.float32)

    def _validate_projection(self,query,key,value,scale):
        qg,kg=self.query_geometry,self.kv_geometry
        if (query.shape!=(self.batch_size,self.tokens,qg.heads,qg.logical_dimension)
                or key.shape!=(self.batch_size,self.tokens,kg.heads,kg.logical_dimension)
                or value.shape!=(self.batch_size,kg.heads,self.tokens,kg.logical_dimension) or scale!=self.scale
                or any(t.dtype!=torch.bfloat16 or t.device!=self.device for t in (query,key,value))):
            raise ValueError('compact original replay changed actual BF16 projection ABI')

    def _sdk_forward(self,q,k,v):
        import tt_torch.custom_ops
        return torch.ops.tt.scaled_dot_product_attention(q,k,v,None,True,self.loss_forward_scale)

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        self._validate_projection(query,key,value,scale)
        training=getattr(context,'training',None);replay=getattr(self,'_original_replay_phase',False)
        if type(training) is not bool or type(replay) is not bool:
            raise ValueError('original replay requires explicit reported/recomputation context')
        if self.pending is not None:raise RuntimeError('consume current compact replay checkpoint before workspace reuse')
        if replay:return self.forward_replay(context,query,key,value,scale)
        if training:
            raise ValueError('direct prescaled-resident backward is NOT this original-replay engine contract')
        qg,kg=self.query_geometry,self.kv_geometry
        qm=self.query_scale(query.reshape(self.rows,qg.logical_columns))
        km=key.reshape(self.rows,kg.logical_columns)
        q=self._position(qm,self.query_position,self.query_transport,'q')
        k=self._position(km,self.key_position,self.kv_transport,'k')
        v=self._heads(value.transpose(1,2).reshape(self.rows,kg.logical_columns),self.kv_transport,'v')
        result=self._sdk_forward(q,k,v)
        context.saved_tensors=()  # Actual engine requested NO backward checkpoint.
        self.forward_calls+=1;self.reported_forward_calls+=1
        logical=self._matrix(result,self.query_transport,'output')
        return logical.reshape(self.batch_size,self.tokens,qg.heads,qg.logical_dimension).transpose(1,2)

    @torch.no_grad()
    def forward_replay(self,context,query,key,value,scale):
        self._validate_projection(query,key,value,scale)
        if (getattr(self,'_original_replay_phase',False) is not True or getattr(context,'training',None) is not True
                or self.pending is not None):
            raise RuntimeError('compact recomputation requires actual replay phase and idle checkpoint lease')
        qg,kg=self.query_geometry,self.kv_geometry;p=self.native_forward_plan;g=self.geometry
        qm=self.query_scale(query.reshape(self.rows,qg.logical_columns))
        q=qm.reshape(self.batch_size,self.tokens,qg.heads,qg.logical_dimension).transpose(1,2);k=key.transpose(1,2)
        qr,kr=self.query_position.rope,self.key_position.rope
        qs=split_position_replay_forward(q,qr.cosine,qr.sine,contract=self.replay_position_contract)*self.root_scale
        ks=split_position_replay_forward(k,kr.cosine,kr.sine,contract=self.replay_position_contract,key=True)*self.root_scale
        v=self._heads(value.transpose(1,2).reshape(self.rows,kg.logical_columns),self.kv_transport,'v')
        out,mx,iv=build_fp32_probability_forward(p)(qs.reshape(p.vector_shape),ks.reshape(p.vector_shape),
            v.float().reshape(p.vector_shape),self._buffer('forward'),self._buffer('maximum',statistics=True),
            self._buffer('inverse',statistics=True))
        qs,ks,v,out,mx,iv=self._retire(qs,ks,v,out,mx,iv)
        self.generation+=1;context.two_axis_replay_generation=self.generation
        context.save_for_backward(qs,ks,v,mx,iv);self.pending=context
        self.forward_calls+=1;self.rematerialization_calls+=1
        result=out.reshape(g.vector_shape).bfloat16()
        logical=self._matrix(result,self.query_transport,'replay_output')
        return logical.reshape(self.batch_size,self.tokens,qg.heads,qg.logical_dimension).transpose(1,2)

    @torch.no_grad()
    def backward(self,context,gradient):
        g,p=self.geometry,self.native_forward_plan;qg,kg=self.query_geometry,self.kv_geometry
        if (self.pending is not context or getattr(context,'two_axis_replay_generation',None)!=self.generation
                or len(context.saved_tensors)!=5 or gradient.shape!=g.vector_shape
                or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('compact original replay backward lost its current checkpoint/gradient')
        qs,ks,v,mx,iv=context.saved_tensors
        if (any(t.shape!=g.vector_shape or t.dtype!=dtype or t.device!=self.device
                for t,dtype in zip((qs,ks,v),(torch.float32,torch.float32,torch.bfloat16),strict=True))
                or any(t.shape!=p.statistics_shape or t.dtype!=torch.float32 or t.device!=self.device for t in (mx,iv))):
            raise ValueError('compact replay checkpoint changed actual precision/geometry')
        do=self._heads(gradient.transpose(1,2).reshape(self.rows,qg.logical_columns),self.query_transport,'do')
        common=(qs.reshape(p.vector_shape),ks.reshape(p.vector_shape),v.float().reshape(p.vector_shape),
            do.float().reshape(p.vector_shape),mx,iv)
        correction,=self._retire(build_fp32_probability_backward(self.native_backward_plans['row_correction'])(
            *common,self._buffer('row_correction',statistics=True)))
        dq,=self._retire(build_fp32_probability_backward(self.native_backward_plans['dq'])(*common,correction,self._buffer('dq')))
        dk,dv=self._retire(*build_fp32_probability_backward(self.native_backward_plans['dkdv'])(
            *common,correction,self._buffer('dk'),self._buffer('dv')))
        qr,kr=self.query_position.rope,self.key_position.rope
        dq=split_position_replay_backward(dq.reshape(g.vector_shape)*self.root_scale,qr.cosine,qr.sine,
            contract=self.replay_position_contract)
        dk=split_position_replay_backward(dk.reshape(g.vector_shape)*self.root_scale,kr.cosine,kr.sine,
            contract=self.replay_position_contract,key=True)
        qm=self._matrix(dq,self.query_transport,'dq');km=self._matrix(dk,self.kv_transport,'dk')
        vm=self._matrix(dv.reshape(g.vector_shape).bfloat16(),self.kv_transport,'dv')
        result=(self.query_scale(qm,backward=True).reshape(self.batch_size,self.tokens,qg.heads,qg.logical_dimension),
            km.reshape(self.batch_size,self.tokens,kg.heads,kg.logical_dimension),
            vm.reshape(self.batch_size,self.tokens,kg.heads,kg.logical_dimension).transpose(1,2))
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return result

    def provenance(self):
        from .dense_resident_replay_memory import ResidentReplayWorkspace
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            numerical_engine_contract=self.numerical_contract,configured_memory_policy=CANDIDATE_POLICY,
            replay_position_contract=self.replay_position_contract,loss_forward_contract=self.loss_forward_contract,
            physical_sequence=self.tokens,query_heads=self.query_geometry.heads,kv_heads=self.kv_geometry.heads,
            **(dict(physical_batch_size=self.batch_size,example_isolated_head_lanes=True,
                reported_and_replay_positioning_actual_batch_geometry=True) if self.batch_size!=1 else {}),
            head_dimension=self.query_geometry.logical_dimension,score_scale=self.scale,root_scale=self.root_scale,
            loss_forward_scale=self.loss_forward_scale,attention_tile=[32,32],
            forward_owner='unchanged_SDK_causal_Flash_BF16_reported_only_NO_checkpoint',
            rematerialization_owner='two_axis_FP32_raw_position_probability_PV_then_original_BF16_boundary',
            backward_owner='two_axis_raw_FP32_then_unchanged_root_position_BF16_caller',
            full_probability_bytes=0,compiler_private_score_bytes=0,full_mask_bytes=0,
            forward_calls=self.forward_calls,reported_forward_calls=self.reported_forward_calls,
            rematerialization_calls=self.rematerialization_calls,backward_calls=self.backward_calls,
            checkpoint_live=self.pending is not None,generation=self.generation,
            saved_tensor_count=0 if self.pending is None else len(self.pending.saved_tensors),
            actual_position_owners={name:dict(owner_class=type(position.rope).__module__+'.'+type(position.rope).__qualname__,
                contract=_position_contract_provenance(position.rope)) for name,position in
                    (('query',self.query_position),('key',self.key_position))},
            native_descriptor_identity=dict(forward=self.native_forward_plan.identity(),
                **{phase:plan.identity() for phase,plan in self.native_backward_plans.items()}),
            source_CB_bytes=dict(forward=self.native_forward_plan.cb_bytes,
                **{phase:plan.cb_bytes for phase,plan in self.native_backward_plans.items()}),
            owned_workspace=ResidentReplayWorkspace(self.geometry).provenance(),
            boundary_scratch_cache=self.destinations.boundary_release_provenance(),
            direct_prescaled_resident_backward_NOT_silently_substituted=True,
            physical_complete_peak='UNKNOWN',numerical_or_lifecycle_accepted=False,default_public_selected=False)

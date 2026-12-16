"""Explicit bounded owner for actual typed/phased MHA probability dropout.

Selected by observed semantics and physical geometry, never model labels.
No decoder autograd, CPU attention, full score/P/mask checkpoint or reference
artifact. Admission/resource estimates and numerical qualification are distinct.
"""
from dataclasses import asdict,dataclass,field,replace
import hashlib
import os

import torch
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from .dense_phased_dropout import PhasedDropoutSite,PhasedDropoutFrame
from .native_batch_context import CompactAttentionContextLease
from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_eager_mask import DenseEagerMaskContract
from ..kernels.tt_lang_positive_zero_sdk import PositiveZeroFinitePattern
from ..kernels.tt_lang_two_axis_phased_forward import MixedLoopForwardPlan,build as build_forward
from ..kernels.tt_lang_two_axis_phased_backward import build as build_backward
from ..kernels.tt_lang_two_axis_head_parallel_phased import HeadParallelMixedForwardPlan,HeadParallelMixedBackwardPlan
from ..kernels.tt_lang_two_axis_canonical_score import CanonicalScorePhases

ENVIRONMENT='TT_FINETUNE_PHASED_ATTENTION_MEMORY_POLICY'
LEGACY='legacy_full_matrix'
COMPACT='two_axis_native_loop_candidate'


def selected_policy(environment=None):
    actual = os.environ if environment is None else environment
    value = actual.get(ENVIRONMENT)
    if value is None and environment is None:
        from native_engine.source_rng import requested_attention_policy
        value = requested_attention_policy()
    if value is None:
        value = LEGACY
    if value not in (LEGACY,COMPACT):raise ValueError('unknown explicit phased attention memory policy')
    return value


def observed_mask_pattern(mask,*,tokens,batch_size=1):
    if (not isinstance(mask,torch.Tensor) or mask.device.type!='cpu' or mask.dtype!=torch.bfloat16
            or type(batch_size) is not int or batch_size <= 0
            or tuple(mask.shape)!=(batch_size,1,tokens,tokens) or mask.requires_grad):
        raise ValueError('compact phased attention needs actual frozen host BF16 causal mask words')
    certified=None
    for sample in mask:
        digest=hashlib.sha256()
        for row in sample[0]:
            digest.update(row.contiguous().view(torch.uint8).numpy().tobytes())
        # The constructor checks every byte against the complete expected
        # positive-zero/min pattern using O(S) scratch per physical row.
        certified=PositiveZeroFinitePattern(tokens,'bfloat16',digest.hexdigest())
    return certified


@dataclass(frozen=True)
class PhasedTwoAxisPlan:
    heads:int
    tokens:int
    dimension:int
    qkv_dtype:torch.dtype
    site:PhasedDropoutSite
    batch_size:int = 1
    execution:DenseAttentionExecutionContract|None=field(default=None,kw_only=True)
    mask:DenseEagerMaskContract|None=field(default=None,kw_only=True)
    kv_heads:int|None=field(default=None,kw_only=True)

    def __post_init__(self):
        if (type(self.batch_size) is not int or self.batch_size <= 0
                or type(self.heads) is not int or self.heads <= 0
                or not isinstance(self.site,PhasedDropoutSite) or self.site.dtype!='f32'):
            raise ValueError('compact phased attention changed actual probability site/precision/geometry')
        if self.execution is None:
            if (self.mask is not None or self.kv_heads is not None or self.site.api!='native_dropout'
                    or self.site.shape!=(self.groups,self.tokens,self.tokens)):
                raise ValueError('legacy compact phased attention needs its actual flattened native dropout')
        else:
            self._validate_promoted()
        self.forward_plan

    def _validate_promoted(self):
        actual, mask = self.execution, self.mask
        if (type(actual) is not DenseAttentionExecutionContract or actual.algorithm!='eager'
                or type(self.kv_heads) is not int or self.kv_heads<=0 or self.heads%self.kv_heads
                or self.qkv_dtype!=torch.float32 or self.site.api!='functional_dropout'
                or self.site.shape!=(self.batch_size,self.heads,self.tokens,self.tokens)
                or actual.probability_dropout!=self.site or actual.query_scale_phases
                or actual.query_scale_operations or actual.position_provenance
                or any(dtype!=torch.float32 for dtype in (actual.score_operand_dtype,
                    actual.score_output_dtype,actual.probability_dtype,
                    actual.softmax_input_dtype,actual.softmax_output_dtype))
                or type(mask) is not DenseEagerMaskContract or mask.score_mask_operation!='additive'
                or mask.clamp_min is not None or mask.mask_dtype not in (torch.bfloat16,torch.float32)
                or type(mask.producer_sha256) is not str or len(mask.producer_sha256)!=64
                or dict(actual.eager_mask_provenance)!=mask.provenance()):
            raise ValueError('promoted phased attention needs its actual FP32 score, additive mask and functional site')
        mask.require_geometry(tokens=self.tokens,expected_window=None)
        phases=self.score_phases
        scale=1.
        for operation,scalar,_ in phases.operations:
            scale*=scalar if operation=='mul' else 1./scalar
        if scale!=actual.score_scale:
            raise ValueError('promoted phased attention scalar stages do not match the caller')

    @property
    def score_phases(self):
        if self.execution is None:return None
        return CanonicalScorePhases(self.execution.score_scale_operations,self.mask.mask_after_phase)

    @property
    def grouped(self):
        return self.execution is not None and self.kv_heads!=self.heads

    @property
    def logical_kv_shape(self):
        if self.execution is None:return self.logical_shape
        return self.batch_size,self.kv_heads,self.tokens,self.dimension

    @property
    def groups(self):return self.batch_size*self.heads
    @property
    def geometry(self):
        if self.execution is not None:
            return TwoAxisEagerPlan(self.batch_size,self.heads,self.tokens,self.dimension,
                mask_fill=self.mask.mask_fill)
        # Independently scheduled (example, head) groups share the same
        # proven finite causal mask. The physical RNG consumer remains the
        # observed flattened rank-three probability tensor.
        return TwoAxisEagerPlan(1,self.groups,self.tokens,self.dimension,mask_fill=torch.finfo(torch.bfloat16).min)
    @property
    def forward_plan(self):
        return HeadParallelMixedForwardPlan(self.geometry,self.qkv_dtype,self.site.probability,
            functional_fp32=self.execution is not None,score_phases=self.score_phases)

    def backward_plan(self, phase):
        return HeadParallelMixedBackwardPlan(self.geometry,phase,self.qkv_dtype,self.site.probability,
            functional_fp32=self.execution is not None,score_phases=self.score_phases)
    @property
    def vector_shape(self):return self.groups*self.tokens,self.dimension
    @property
    def logical_shape(self):
        if self.execution is None:return self.groups,self.tokens,self.dimension
        return self.geometry.vector_shape
    @property
    def statistics_shape(self):return self.groups*self.tokens,32


@dataclass(frozen=True)
class PhasedAttentionCheckpoint:
    query:torch.Tensor
    key:torch.Tensor
    value:torch.Tensor
    maximum:torch.Tensor
    inverse:torch.Tensor
    frame:PhasedDropoutFrame
    generation:int
    rng_state:torch.Tensor|None=None
    attention_context:torch.Tensor|None=None
    context_version:int|None=None


class DensePhasedTwoAxisAttention(CompactAttentionContextLease):
    def __init__(self,plan,*,pattern,device,destinations,boundary):
        self.device=torch.device(device)
        if (not isinstance(plan,PhasedTwoAxisPlan) or self.device.type!='xla' or destinations.device!=self.device
                or not callable(boundary)):
            raise ValueError('compact phased owner needs observed pattern, actual XLA geometry and native ownership')
        if plan.execution is None:
            if type(pattern) is not PositiveZeroFinitePattern or pattern.tokens!=plan.tokens:
                raise ValueError('compact phased owner needs its actual frozen mask pattern')
        elif pattern is not None:
            raise ValueError('promoted compact attention gets its mask ownership from the observed plan')
        else:
            pattern=plan.mask
        self.plan,self.pattern,self.destinations,self.boundary=plan,pattern,destinations,boundary
        self.pending=None;self.generation=0;self.failed=False
        self.batch_attention_context=None
        self.owner_ids=set();self.forward_calls=self.backward_calls=self.rematerialization_calls=0
        self._replayed_generation=None
        self._retained_probability=None

    def retain_completed_probability(self,frame):
        p=self.pending
        if (self.plan.execution is None or self.failed or p is None or self._retained_probability is not None
                or p.frame is not frame or p.rng_state is None):
            raise RuntimeError('retain phased RNG only from its completed actual forward generation')
        self._retained_probability=(frame,p.rng_state,p.rng_state._version)
        return p.rng_state

    def require_retained_probability(self,frame,value):
        current=self._retained_probability
        if (current is None or frame is not current[0] or value is not current[1]
                or value._version!=current[2]):
            raise RuntimeError('phased replay changed its original completed RNG input')

    def release_retained_probability(self,frame,value):
        if self.pending is not None:
            raise RuntimeError('release phased RNG only after its completed actual backward')
        self.require_retained_probability(frame,value)
        self._retained_probability=None

    @property
    def site(self):
        # The actual compact owner, not a dormant full-buffer dropout owner,
        # owns this probability consumer and its immutable frame identity.
        return self.plan.site

    def _retire(self,*values):return tuple(self.boundary(tuple(values)))

    @property
    def tensors(self):
        p=self.pending
        if p is None:return ()
        values=(p.query,p.key,p.value,p.maximum,p.inverse)
        if p.rng_state is not None:values=(*values,p.rng_state)
        compact=self.batch_attention_context
        return values if compact is None else (*values,compact)

    def rebind(self,mapping):
        pin=self._require_completed_context_pin()
        compact=self.batch_attention_context
        if compact is not None and pin is None:
            self.batch_attention_context=mapping.get(id(compact),compact)
        if self.pending is not None:
            p=self.pending
            names=('query','key','value','maximum','inverse')
            if p.rng_state is not None and self._retained_probability is None:names=(*names,'rng_state')
            if pin is not None and p.attention_context is not pin.value:
                raise RuntimeError('phased checkpoint substituted its exact completed context')
            self.pending=replace(p,attention_context=self.batch_attention_context,
                **{n:mapping.get(id(getattr(p,n)),getattr(p,n)) for n in names})

    def validate_attention_context(self,value):
        if self.pending is not None or self.failed or self._require_completed_context_pin() is not None:
            raise RuntimeError('cannot change compact mask during an owned dropout checkpoint')
        if value is None:return
        expected=(self.plan.batch_size*self.plan.tokens,32)
        if (self.plan.execution is None or value.device!=self.device or value.dtype!=torch.float32
                or tuple(value.shape)!=expected or value.requires_grad):
            raise ValueError('compact phased mask needs its actual promoted batch metadata')

    def bind_attention_context(self,value):
        self.validate_attention_context(value)
        self.batch_attention_context=value

    def _operation(self,plan,builder):
        if self.plan.execution is None:return builder(plan)
        from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
        return build_compact_attention_mask(CompactAttentionMaskPlan(plan))

    def boundary_scratch_names(self):
        from .dense_phased_attention_memory import PhasedAttentionWorkspace
        return tuple('phased_attention.'+name for name in PhasedAttentionWorkspace(self.plan).destination_specs())

    def _buffer(self,role):
        p=self.plan
        if role in ('maximum','inverse','correction'):shape,dtype=p.statistics_shape,torch.float32
        elif role in ('forward','rematerialized'):shape,dtype=p.vector_shape,torch.float32
        elif role in ('dq','dk','dv'):shape,dtype=p.vector_shape,p.qkv_dtype
        else:raise ValueError('unrepresented phased attention destination or quadratic scratch')
        return self.destinations.buffer('phased_attention.'+role,shape,dtype)

    def _operation_arguments(self, args):
        if self.plan.execution is None:
            return args
        if self.batch_attention_context is None:
            raise RuntimeError('promoted compact attention needs its actual per-batch mask')
        return (*args, self.batch_attention_context)

    def _call(self,operation,*args):
        args = self._operation_arguments(args)
        self.owner_ids.add(operation._tt_lang_operation_entry.operation_id)
        return operation(*args)

    def _metadata(self,frame):
        if (not isinstance(frame,PhasedDropoutFrame) or self.plan.site not in frame.plan.sites or not frame.training):
            raise ValueError('compact attention must retain the actual immutable full-site training frame')
        from .segmented_resident_engine import symbolic_frame_input

        rng = self.plan.forward_plan.rng_plan
        rng.validate_origin(0, 0)
        state = symbolic_frame_input('threefry_site:' + self.plan.site.identity, rng.output_shape, torch.int32)
        if state is None:
            state = rng.pack_metadata(key=frame.key(self.plan.site), row_start=0, column_start=0).to(self.device)
        return self._retire(state)[0]

    def _run_forward(self,q,k,v,frame,role,*,state=None):
        promoted,state=self._retire(v.float(),self._metadata(frame) if state is None else state)
        out,mx,iv=self._retire(self._buffer(role),self._buffer('maximum'),self._buffer('inverse'))
        op=self._operation(self.plan.forward_plan,build_forward)
        return self._retire(*self._call(op,q,k,promoted,state,out,mx,iv))

    def _expand_kv(self,value,role):
        from ..kernels.tt_lang_kv_repeat_words import KVRepeatWordsPlan,build_kv_repeat_words
        p=self.plan
        plan=KVRepeatWordsPlan(p.batch_size,p.heads,p.kv_heads,p.tokens,p.dimension,'float32')
        target=self.destinations.buffer('phased_attention.expanded_'+role,plan.output_shape,value.dtype)
        op=build_kv_repeat_words(plan)
        self.owner_ids.add(op._tt_lang_operation_entry.operation_id)
        result,=self._retire(op(value,target))
        return result

    def _check(self,q,k,v,frame):
        p=self.plan
        if (not isinstance(frame,PhasedDropoutFrame) or p.site not in frame.plan.sites or not frame.training
                or any(tuple(t.shape)!=shape or t.dtype!=p.qkv_dtype or t.device!=self.device
                    or t.requires_grad for t,shape in zip((q,k,v),
                        (p.logical_shape,p.logical_kv_shape,p.logical_kv_shape),strict=True))):
            raise ValueError('compact attention changed its actual input precision/geometry/frame')

    @torch.no_grad()
    def forward(self,q,k,v,frame,*,save_backward=True):
        self._check(q,k,v,frame)
        if type(save_backward) is not bool or self.failed or self.pending is not None:
            raise RuntimeError('compact attention requires a healthy idle explicit checkpoint lifetime')
        try:
            if self.plan.grouped:
                k,v=self._expand_kv(k,'key'),self._expand_kv(v,'value')
            q,k,v=self._retire(*(t.reshape(self.plan.vector_shape) for t in (q,k,v)))
            if self._retained_probability is None:
                state=self._metadata(frame) if self.plan.execution is not None else None
            else:
                state=self._retained_probability[1]
                self.require_retained_probability(frame,state)
            out,mx,iv=self._run_forward(q,k,v,frame,'forward',state=state)
            if save_backward:
                self.generation+=1
                context=self.batch_attention_context
                self.pending=PhasedAttentionCheckpoint(q,k,v,mx,iv,frame,self.generation,state,
                    context,None if context is None else context._version)
            self.forward_calls+=1
            return self._retire(out.reshape(self.plan.logical_shape))[0]
        except Exception:self.failed=True;raise

    @torch.no_grad()
    def rematerialize_output(self,*,expected_checkpoint):
        p=self.pending
        if (self.failed or p is None or p is not expected_checkpoint or p.generation!=self.generation
                or self._replayed_generation==self.generation):
            raise RuntimeError('compact replay needs the unreplayed exact current five-tensor checkpoint')
        try:
            self._require_context(p)
            state={} if p.rng_state is None else dict(state=p.rng_state)
            out,mx,iv=self._run_forward(p.query,p.key,p.value,p.frame,'rematerialized',**state)
            self.pending=replace(p,maximum=mx,inverse=iv)
            self._replayed_generation=self.generation;self.rematerialization_calls+=1
            return self._retire(out.reshape(self.plan.logical_shape))[0]
        except Exception:self.failed=True;raise

    @torch.no_grad()
    def backward(self,gradient,*,expected_generation):
        p=self.pending
        if (self.failed or p is None or type(expected_generation) is not int or expected_generation!=p.generation
                or p.generation!=self.generation or tuple(gradient.shape)!=self.plan.logical_shape
                or gradient.dtype!=torch.float32 or gradient.device!=self.device or gradient.requires_grad):
            raise ValueError('compact backward needs its exact generation/checkpoint and FP32 top')
        try:
            self._require_context(p)
            q,k,v,mx,iv=self.tensors[:5]
            state=self._metadata(p.frame) if p.rng_state is None else p.rng_state
            promoted,dy,state=self._retire(v.float(),gradient.reshape(self.plan.vector_shape),state)
            c,dq,dk,dv=self._retire(*(self._buffer(n) for n in ('correction','dq','dk','dv')))
            common=(q,k,promoted,dy,mx,iv,state)
            for role in ('row_correction','dq','dkdv'):
                op=self._operation(self.plan.backward_plan(role),build_backward)
                if role=='row_correction':c,=self._retire(self._call(op,*common,c))
                elif role=='dq':dq,=self._retire(self._call(op,*common,c,dq))
                else:dk,dv=self._retire(*self._call(op,*common,c,dk,dv))
            result=self._retire(*(t.reshape(self.plan.logical_shape) for t in (dq,dk,dv)))
            if self.plan.grouped:
                p=self.plan
                members=(p.batch_size,p.kv_heads,p.heads//p.kv_heads,p.tokens,p.dimension)
                # The actual repeat VJP accumulates an explicit member axis,
                # separately from the sequence contraction for each head.
                dq,dk,dv=result
                result=self._retire(dq,dk.reshape(members).sum(dim=2),dv.reshape(members).sum(dim=2))
            self.pending=None;self.backward_calls+=1
            return result
        except Exception:self.failed=True;raise

    def provenance(self):
        p=self.pending
        return dict(contract='two_axis_native_loop_typed_phased_probability_attention_v1',
            geometry=dict(B=self.plan.batch_size,H=self.plan.heads,S=self.plan.tokens,D=self.plan.dimension),
            qkv_dtype=str(self.plan.qkv_dtype),probability_dtype='torch.float32',
            attention_core_grid=list(self.plan.forward_plan.core_grid),
            scheduling='independent_whole_heads_literal_per_head_reductions',
            attention_tile=[32,32],saved_tensor_count=len(self.tensors),
            saved_shapes=[list(t.shape) for t in self.tensors],
            full_mask_score_probability_dropped_checkpoint_bytes=0,
            metadata_tile_bytes=4096,forward_calls=self.forward_calls,backward_calls=self.backward_calls,
            rematerialization_calls=self.rematerialization_calls,generation=self.generation,
            checkpoint_live=p is not None,failed=self.failed,actual_owner_ids=sorted(self.owner_ids),
            boundary_scratch_cache=self.destinations.boundary_release_provenance(),
            probability_site=asdict(self.plan.site),actual_mask=self.pattern.provenance(),
            native_backward_program_count=3,no_per_pair_Python_dispatch=True,
            physical_complete_transient_per_core_CB_peak='UNKNOWN',
            model_STRICT5_FULL_RSB_and_physical_peak_NOT_accepted=True)

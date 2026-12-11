"""Explicit bounded owner for actual typed/phased MHA probability dropout.

Selected by observed semantics and physical geometry, never model labels.
No decoder autograd, CPU attention, full score/P/mask checkpoint or reference
artifact. Admission/resource estimates and numerical qualification are distinct.
"""
from dataclasses import asdict,dataclass,replace
import hashlib
import os

import torch
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from .dense_phased_dropout import PhasedDropoutSite,PhasedDropoutFrame
from ..kernels.tt_lang_positive_zero_sdk import PositiveZeroFinitePattern
from ..kernels.tt_lang_two_axis_phased_forward import MixedLoopForwardPlan,build as build_forward
from ..kernels.tt_lang_two_axis_phased_backward import build as build_backward
from ..kernels.tt_lang_two_axis_head_parallel_phased import HeadParallelMixedForwardPlan,HeadParallelMixedBackwardPlan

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

    def __post_init__(self):
        if (type(self.batch_size) is not int or self.batch_size <= 0
                or type(self.heads) is not int or self.heads <= 0
                or not isinstance(self.site,PhasedDropoutSite)
                or self.site.shape!=(self.groups,self.tokens,self.tokens)
                or self.site.dtype!='f32' or self.site.api!='native_dropout'):
            raise ValueError('compact phased attention changed actual probability site/precision/geometry')
        self.forward_plan

    @property
    def groups(self):return self.batch_size*self.heads
    @property
    def geometry(self):
        # Independently scheduled (example, head) groups share the same
        # proven finite causal mask. The physical RNG consumer remains the
        # observed flattened rank-three probability tensor.
        return TwoAxisEagerPlan(1,self.groups,self.tokens,self.dimension,mask_fill=torch.finfo(torch.bfloat16).min)
    @property
    def forward_plan(self):return HeadParallelMixedForwardPlan(self.geometry,self.qkv_dtype,self.site.probability)
    @property
    def vector_shape(self):return self.groups*self.tokens,self.dimension
    @property
    def logical_shape(self):return self.groups,self.tokens,self.dimension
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


class DensePhasedTwoAxisAttention:
    def __init__(self,plan,*,pattern,device,destinations,boundary):
        self.device=torch.device(device)
        if (not isinstance(plan,PhasedTwoAxisPlan) or type(pattern) is not PositiveZeroFinitePattern
                or pattern.tokens!=plan.tokens or self.device.type!='xla' or destinations.device!=self.device
                or not callable(boundary)):
            raise ValueError('compact phased owner needs observed pattern, actual XLA geometry and native ownership')
        self.plan,self.pattern,self.destinations,self.boundary=plan,pattern,destinations,boundary
        self.pending=None;self.generation=0;self.failed=False
        self.owner_ids=set();self.forward_calls=self.backward_calls=self.rematerialization_calls=0
        self._replayed_generation=None

    @property
    def site(self):
        # The actual compact owner, not a dormant full-buffer dropout owner,
        # owns this probability consumer and its immutable frame identity.
        return self.plan.site

    def _retire(self,*values):return tuple(self.boundary(tuple(values)))

    @property
    def tensors(self):
        p=self.pending
        return () if p is None else (p.query,p.key,p.value,p.maximum,p.inverse)

    def rebind(self,mapping):
        if self.pending is not None:
            p=self.pending
            self.pending=replace(p,**{n:mapping.get(id(getattr(p,n)),getattr(p,n))
                for n in ('query','key','value','maximum','inverse')})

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

    def _call(self,operation,*args):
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

    def _run_forward(self,q,k,v,frame,role):
        promoted,state=self._retire(v.float(),self._metadata(frame))
        out,mx,iv=self._retire(self._buffer(role),self._buffer('maximum'),self._buffer('inverse'))
        return self._retire(*self._call(build_forward(self.plan.forward_plan),q,k,promoted,state,out,mx,iv))

    def _check(self,q,k,v,frame):
        p=self.plan
        if (not isinstance(frame,PhasedDropoutFrame) or p.site not in frame.plan.sites or not frame.training
                or any(tuple(t.shape)!=p.logical_shape or t.dtype!=p.qkv_dtype or t.device!=self.device
                    or t.requires_grad for t in (q,k,v))):
            raise ValueError('compact attention changed its actual input precision/geometry/frame')

    @torch.no_grad()
    def forward(self,q,k,v,frame,*,save_backward=True):
        self._check(q,k,v,frame)
        if type(save_backward) is not bool or self.failed or self.pending is not None:
            raise RuntimeError('compact attention requires a healthy idle explicit checkpoint lifetime')
        try:
            q,k,v=self._retire(*(t.reshape(self.plan.vector_shape) for t in (q,k,v)))
            out,mx,iv=self._run_forward(q,k,v,frame,'forward')
            if save_backward:
                self.generation+=1
                self.pending=PhasedAttentionCheckpoint(q,k,v,mx,iv,frame,self.generation)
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
            out,mx,iv=self._run_forward(p.query,p.key,p.value,p.frame,'rematerialized')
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
            q,k,v,mx,iv=self.tensors
            promoted,dy,state=self._retire(v.float(),gradient.reshape(self.plan.vector_shape),self._metadata(p.frame))
            c,dq,dk,dv=self._retire(*(self._buffer(n) for n in ('correction','dq','dk','dv')))
            common=(q,k,promoted,dy,mx,iv,state)
            for role in ('row_correction','dq','dkdv'):
                op=build_backward(HeadParallelMixedBackwardPlan(self.plan.geometry,role,self.plan.qkv_dtype,self.plan.site.probability))
                if role=='row_correction':c,=self._retire(self._call(op,*common,c))
                elif role=='dq':dq,=self._retire(self._call(op,*common,c,dq))
                else:dk,dv=self._retire(*self._call(op,*common,c,dk,dv))
            result=self._retire(*(t.reshape(self.plan.logical_shape) for t in (dq,dk,dv)))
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
            attention_tile=[32,32],saved_tensor_count=5 if p is not None else 0,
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

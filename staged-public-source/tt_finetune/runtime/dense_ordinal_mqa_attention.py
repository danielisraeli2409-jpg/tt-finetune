"""Owned six-tensor attention checkpoint for the ORIGINAL ordinal-FP32 stream.

The phased ThreeFry owner is deliberately separate. Compact MT state is a
stochastic INPUT, not a CPU training oracle. Public/source/runtime/physical
memory qualification remains separate from constructing this typed owner.
"""
from dataclasses import dataclass, replace
import os
from types import SimpleNamespace

import torch

from .dense_two_axis_flattened_mqa_attention import DenseFlattenedMQATwoAxisAttention
from .dense_ordinal_probability_tiles import (
    OrdinalProbabilityGeometry, PreparedOrdinalProbability, torch_cpu_mt_identity)
from .dense_promoted_dropout import OrdinalFP32DropoutFrame, SEED_OFFSET
from .training_dropout import DropoutMaskController
from ..kernels.tt_lang_two_axis_flattened_mqa import FlattenedMQAGeometry
from ..kernels.tt_lang_two_axis_ordinal_mqa import OrdinalMQAForwardPlan, OrdinalMQABackwardPlan, build_forward, build_backward

ENVIRONMENT = 'TT_FINETUNE_ORDINAL_ATTENTION_MEMORY_POLICY'
LEGACY, COMPACT = 'legacy_full_matrix', 'two_axis_ordinal_candidate'


def selected_policy(environment=None):
    value = (os.environ if environment is None else environment).get(ENVIRONMENT, LEGACY)
    if value not in (LEGACY, COMPACT):
        raise ValueError('unknown explicit ordinal attention memory policy')
    return value


@dataclass(frozen=True)
class OrdinalMQAPlan:
    heads: int
    tokens: int
    dimension: int
    probability: float
    divisor: float
    path: str
    ordinal: int
    batch_size: int = 1

    def __post_init__(self):
        if not isinstance(self.path, str) or not self.path or type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError('ordinal attention needs its actual full consumer path/order')
        self.forward_plan

    @property
    def geometry(self):
        return FlattenedMQAGeometry(self.batch_size, self.heads, self.tokens, self.dimension,
            mask_fill=torch.finfo(torch.bfloat16).min)

    @property
    def forward_plan(self):
        return OrdinalMQAForwardPlan(self.geometry, torch.float32, self.probability, self.divisor)

    @property
    def vector_shape(self): return self.batch_size*self.heads*self.tokens, self.dimension
    @property
    def kv_shape(self): return self.batch_size*self.tokens, self.dimension
    @property
    def logical_shape(self):
        return ((self.heads, self.tokens, self.dimension) if self.batch_size == 1 else
            (self.batch_size, self.heads, self.tokens, self.dimension))
    @property
    def logical_kv_shape(self): return self.batch_size, self.tokens, self.dimension
    @property
    def statistics_shape(self): return self.batch_size*self.heads*self.tokens, 32
    @property
    def seed_shape(self): return self.forward_plan.seed_shape


@dataclass(frozen=True)
class OrdinalAttentionCheckpoint:
    query: object
    key: object
    value: object
    maximum: object
    inverse: object
    state_pages: object
    frame: OrdinalFP32DropoutFrame
    input_identity: dict
    generation: int
    attention_context: object = None
    context_version: int | None = None


def _compact_context_key(value):
    if not isinstance(value,torch.Tensor)or value.requires_grad:
        raise ValueError('Completed ordinal context requires its immutable actual input root')
    return (value._version,tuple(value.shape),value.dtype,value.device,tuple(value.stride()),value.requires_grad)


@dataclass(frozen=True)
class CompletedOrdinalAttentionContext:
    """Exact completed input object, never a value-based alias substitute."""
    owner: object
    value: object
    key: object

    def require_current(self):
        owner=self.owner
        if (getattr(owner,'_compact_context_input_pin',None)is not self
                or not owner._compact_context_input_lease
                or getattr(owner,'batch_attention_context',None)is not self.value
                or self.value is not None and _compact_context_key(self.value)!=self.key):
            raise RuntimeError('Completed ordinal context was rebound/substituted/mutated')
        if self.value is not None:
            expected=(owner.plan.batch_size*owner.plan.tokens,32)
            if (self.value.device!=owner.device or self.value.dtype!=torch.float32
                    or tuple(self.value.shape)!=expected or not self.value.is_contiguous()):
                raise ValueError('Completed ordinal context lost its original typed B/S input')
            if owner.device.type=='xla':
                import torch_xla
                from .segmented_resident_engine import _is_single_device_data_root
                if not _is_single_device_data_root(torch_xla._XLAC._get_xla_tensors_text([self.value])):
                    raise RuntimeError('Completed ordinal context is no longer actual device DATA')


class DenseOrdinalMQAAttention(DenseFlattenedMQATwoAxisAttention):
    plan_type = OrdinalMQAPlan

    def __init__(self, plan, *, device, destinations, boundary):
        if (type(plan) is not self.plan_type or torch.device(device).type != 'xla'
                or destinations.device != torch.device(device) or not callable(boundary)):
            raise ValueError('ordinal attention needs its distinct typed XLA plan/destination owner')
        self.plan, self.device, self.destinations, self.boundary = plan, torch.device(device), destinations, boundary
        self.pending, self.generation, self.failed = None, 0, False
        self.owner_ids = set()
        self.forward_calls = self.backward_calls = self.rematerialization_calls = 0
        self._replayed_generation, self._binding = None, None
        self.batch_attention_context = None
        self._compact_context_input_lease = False
        self._compact_context_input_pin = None

    @property
    def tensors(self):
        p = self.pending
        base=() if p is None else (p.query,p.key,p.value,p.maximum,p.inverse,p.state_pages)
        context=getattr(self,'batch_attention_context',None)if p is None else p.attention_context
        return base+(()if context is None else(context,))

    def _compact_plan(self,parent):
        from ..kernels.tt_lang_compact_ordinal_attention_mask import CompactOrdinalAttentionMaskPlan
        return CompactOrdinalAttentionMaskPlan(parent,self.plan.batch_size,self.plan.heads)

    def validate_attention_context(self,value):
        if self.failed or self.pending is not None or getattr(self,'_compact_context_input_lease',False):
            raise RuntimeError('Compact ordinal mask cannot replace a live original input generation')
        if value is None:return
        plan=self._compact_plan(self.plan.forward_plan)
        if (not isinstance(value,torch.Tensor)or value.device!=self.device
                or value.dtype!=torch.float32 or tuple(value.shape)!=plan.context_shape
                or value.requires_grad):
            raise ValueError('Compact ordinal mask requires actual sequence-linear FP32 B/S metadata')
        for phase in ('row_correction','dq','dkdv'):
            self._compact_plan(OrdinalMQABackwardPlan(self.plan.geometry,phase,
                torch.float32,self.plan.probability,self.plan.divisor))

    def bind_attention_context(self,value):
        self.validate_attention_context(value)
        self.batch_attention_context=value

    def retain_completed_attention_context(self,*,completed_boundary):
        if (completed_boundary is not True or self.failed or self.pending is None
                or getattr(self,'_compact_context_input_lease',False)
                or getattr(self,'_compact_context_input_pin',None)is not None):
            raise RuntimeError('Retain ordinal context only at its completed actual forward boundary')
        value=self._require_context(self.pending)
        if getattr(self,'batch_attention_context',None)is not value:
            raise RuntimeError('Ordinal context differs from its original completed checkpoint input')
        pin=CompletedOrdinalAttentionContext(self,value,None if value is None else _compact_context_key(value))
        self._compact_context_input_lease=True;self._compact_context_input_pin=pin
        try:pin.require_current()
        except BaseException:
            self._compact_context_input_lease=False;self._compact_context_input_pin=None
            raise
        return pin

    def release_completed_attention_context(self,pin,*,completed_boundary):
        if (completed_boundary is not True or pin is not getattr(self,'_compact_context_input_pin',None)
                or self.pending is not None):
            raise RuntimeError('Release ordinal context only after its completed actual backward')
        pin.require_current()
        self._compact_context_input_lease=False;self._compact_context_input_pin=None

    def _require_completed_context_pin(self):
        pin=getattr(self,'_compact_context_input_pin',None)
        if getattr(self,'_compact_context_input_lease',False):
            if type(pin)is not CompletedOrdinalAttentionContext:
                raise RuntimeError('Ordinal input context lease lost its exact completed pin')
            pin.require_current()
        elif pin is not None:
            raise RuntimeError('Ordinal context retained an inactive pin')
        return pin

    def _require_context(self,checkpoint):
        value=checkpoint.attention_context
        if value is not None and value._version!=checkpoint.context_version:
            raise RuntimeError('Original ordinal saved compact mask changed in place')
        return value

    def rebind(self, mapping):
        pin=self._require_completed_context_pin()
        if self.pending is not None:
            p = self.pending
            names=('query','key','value','maximum','inverse','state_pages')
            values={name:mapping.get(id(getattr(p,name)),getattr(p,name))for name in names}
            if pin is not None:
                if p.attention_context is not pin.value:
                    raise RuntimeError('Ordinal checkpoint substituted its exact completed context')
            elif p.attention_context is not None:
                values['attention_context']=mapping.get(id(p.attention_context),p.attention_context)
            self.pending=replace(p,**values)
        value=getattr(self,'batch_attention_context',None)
        if pin is None and value is not None:
            self.batch_attention_context=mapping.get(id(value),value)

    def _check(self, q, k, v, prepared):
        from .segmented_resident_engine import building_symbolic_streamed_graph

        p = self.plan
        page_device = self.device if building_symbolic_streamed_graph() else torch.device('cpu')
        if (type(prepared) is not PreparedOrdinalProbability or type(prepared.frame) is not OrdinalFP32DropoutFrame
                or prepared.path != p.path or prepared.ordinal != p.ordinal
                or prepared.geometry != OrdinalProbabilityGeometry(p.heads, p.tokens,
                    p.probability, batch_size=p.batch_size)
                or prepared.pages.device != page_device or prepared.pages.dtype != torch.int32
                or tuple(prepared.pages.shape) != p.seed_shape or prepared.pages.requires_grad
                or prepared.torch_identity != torch_cpu_mt_identity()
                or any(tuple(t.shape) != shape or t.dtype != torch.float32 or t.device != self.device or t.requires_grad
                    for t, shape in zip((q, k, v), (p.logical_shape, p.logical_kv_shape, p.logical_kv_shape), strict=True))):
            raise ValueError('ordinal attention changed original consumer/frame/FP32/compact-KV ABI')
        seed = DropoutMaskController._seed_for(SimpleNamespace(seed=prepared.frame.seed+SEED_OFFSET,
            micro_step=prepared.frame.microstep), p.ordinal)
        binding = (prepared.frame.seed, prepared.consumer_signature, prepared.torch_identity)
        if seed != prepared.original_site_seed or (self._binding is not None and binding != self._binding):
            raise ValueError('ordinal attention original seed or consumer identity changed')
        self._binding = binding

    def _run(self,q,k,v,state,training,role,*,attention_context=None):
        out,mx,iv=self._retire(self._buffer(role),self._buffer('maximum'),self._buffer('inverse'))
        parent=replace(self.plan.forward_plan,training=training)
        kernel_plan=parent
        if attention_context is None:
            operation=build_forward(parent);extra=()
        else:
            from ..kernels.tt_lang_compact_ordinal_attention_mask import build_compact_ordinal_attention_mask
            kernel_plan=self._compact_plan(parent)
            operation=build_compact_ordinal_attention_mask(kernel_plan);extra=(attention_context,)
        from .native_used_owner_census import observe_source_owner_constructor
        observe_source_owner_constructor(operation,kernel_plan)
        return self._retire(*self._call(operation,q,k,v,state,*extra,out,mx,iv))

    @torch.no_grad()
    def forward(self, q, k, v, prepared, *, save_backward=True):
        self._check(q, k, v, prepared)
        if (type(save_backward) is not bool or self.failed or self.pending is not None
                or (save_backward and not prepared.frame.training)):
            raise RuntimeError('ordinal forward requires a healthy idle original training lifetime')
        try:
            pin=self._require_completed_context_pin()
            context=self.batch_attention_context
            inputs=(q.reshape(self.plan.vector_shape),k.reshape(self.plan.kv_shape),
                v.reshape(self.plan.kv_shape),prepared.pages.to(self.device))
            if context is None or pin is not None:
                # The source/scratch outputs still complete normally. This
                # input already is completed DATA owned by the exact lease;
                # do not replace it with a boundary-created wrapper/clone.
                q,k,v,state=self._retire(*inputs)
            else:
                q,k,v,state,context=self._retire(*inputs,context)
                self.batch_attention_context=context
            out,mx,iv=self._run(q,k,v,state,prepared.frame.training,'forward',attention_context=context)
            if save_backward:
                self.generation += 1
                self.pending = OrdinalAttentionCheckpoint(q, k, v, mx, iv, state, prepared.frame,
                    prepared.provenance(),self.generation,context,
                    None if context is None else context._version)
            self.forward_calls += 1
            return self._retire(out.reshape(self.plan.logical_shape))[0]
        except Exception:
            self.failed = True
            raise

    @torch.no_grad()
    def rematerialize_output(self, *, expected_checkpoint):
        p = self.pending
        if (self.failed or p is None or p is not expected_checkpoint or p.generation != self.generation
                or self._replayed_generation == p.generation):
            raise RuntimeError('ordinal replay needs its exact unreplayed six-tensor checkpoint')
        try:
            out,mx,iv=self._run(p.query,p.key,p.value,p.state_pages,p.frame.training,
                'rematerialized',attention_context=self._require_context(p))
            self.pending = replace(p, maximum=mx, inverse=iv)
            self._replayed_generation = p.generation
            self.rematerialization_calls += 1
            return self._retire(out.reshape(self.plan.logical_shape))[0]
        except Exception:
            self.failed = True
            raise

    @torch.no_grad()
    def backward(self, gradient, *, expected_generation):
        p = self.pending
        if (self.failed or p is None or not p.frame.training or type(expected_generation) is not int
                or expected_generation != p.generation or p.generation != self.generation
                or tuple(gradient.shape) != self.plan.logical_shape or gradient.dtype != torch.float32
                or gradient.device != self.device or gradient.requires_grad):
            raise ValueError('ordinal backward needs its exact original generation and FP32 top')
        try:
            context=self._require_context(p)
            q,k,v,mx,iv,state=(p.query,p.key,p.value,p.maximum,p.inverse,p.state_pages)
            dy, = self._retire(gradient.reshape(self.plan.vector_shape))
            c, dq, dk, dv = self._retire(*(self._buffer(n) for n in ('correction', 'dq', 'dk', 'dv')))
            common = q, k, v, dy, mx, iv, state
            for phase in ('row_correction', 'dq', 'dkdv'):
                parent=OrdinalMQABackwardPlan(self.plan.geometry,phase,
                    torch.float32,self.plan.probability,self.plan.divisor)
                extra=()if context is None else(context,)
                kernel_plan=parent
                if context is None:op=build_backward(parent)
                else:
                    from ..kernels.tt_lang_compact_ordinal_attention_mask import build_compact_ordinal_attention_mask
                    kernel_plan=self._compact_plan(parent)
                    op=build_compact_ordinal_attention_mask(kernel_plan)
                from .native_used_owner_census import observe_source_owner_constructor
                observe_source_owner_constructor(op,kernel_plan)
                if phase=='row_correction':c,=self._retire(self._call(op,*common,*extra,c))
                elif phase=='dq':dq,=self._retire(self._call(op,*common,c,*extra,dq))
                else:dk,dv=self._retire(*self._call(op,*common,c,*extra,dk,dv))
            result = self._retire(dq.reshape(self.plan.logical_shape), dk.reshape(self.plan.logical_kv_shape),
                dv.reshape(self.plan.logical_kv_shape))
            self.pending = None
            self.backward_calls += 1
            return result
        except Exception:
            self.failed = True
            raise

    def workspace_provenance(self):
        from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
        specs = self.destination_specs()
        sizes = {n: tiled_interleaved_dram_bytes(shape, dtype, bank_count=8, alignment_bytes=64)
            for n, (shape, dtype) in specs.items()}
        phases = dict(forward=sum(sizes[n] for n in ('forward', 'maximum', 'inverse')),
            rematerialization=sum(sizes[n] for n in ('rematerialized', 'maximum', 'inverse')),
            backward=sum(sizes[n] for n in ('correction', 'dq', 'dk', 'dv')))
        p = self.plan
        return dict(contract='original_ordinal_MQA_linear_state_fixed32_workspace_v1', attention_tile=[32, 32],
            destination_bytes=sizes, phase_cache_bytes=phases, phase_MAX_not_sum_bytes=max(phases.values()),
            retained_seed_pages_bytes=tiled_interleaved_dram_bytes(p.seed_shape, torch.int32, bank_count=8, alignment_bytes=64),
            retained_compact_statistics_bytes=2*sizes['maximum'],
            saved_tensor_count=6+int(getattr(self,'batch_attention_context',None)is not None),
            compact_input_bytes=(0 if getattr(self,'batch_attention_context',None)is None else
                tiled_interleaved_dram_bytes((self.plan.batch_size*self.plan.tokens,32),
                    torch.float32,bank_count=8,alignment_bytes=64)),
            compact_input_owner='same_actual_dynamic_input_port_not_a_new_mask_matrix',
            score_probability_mask_or_coefficient_matrix_DRAM_bytes=0, actual_complete_physical_peak='UNKNOWN')

    def provenance(self):
        geometry = dict(vars(self.plan))
        if self.plan.batch_size == 1:
            geometry.pop('batch_size')
        return dict(contract='original_ordinal_FP32_flattened_MQA_two_axis_v1', geometry=geometry,
            original_stochastic_input_contract='original-tt-lifted-ordinal-fp32-inputs-v1',
            attention_tile=[32, 32], forward_calls=self.forward_calls, backward_calls=self.backward_calls,
            rematerialization_calls=self.rematerialization_calls, generation=self.generation,
            checkpoint_live=self.pending is not None, saved_shapes=[list(t.shape) for t in self.tensors],
            actual_native_owner_ids=sorted(self.owner_ids), failed=self.failed,
            compact_attention_context=(None if self.batch_attention_context is None else
                self._compact_plan(self.plan.forward_plan).provenance()),
            compact_input_forward_lease_live=self._compact_context_input_lease,
            compact_input_exact_completed_object_pinned=(getattr(self,'_compact_context_input_pin',None)is not None),
            boundary_scratch_cache=self.destinations.boundary_release_provenance(),
            workspace=self.workspace_provenance(), construction_NOT_public_model_or_peak_acceptance=True)

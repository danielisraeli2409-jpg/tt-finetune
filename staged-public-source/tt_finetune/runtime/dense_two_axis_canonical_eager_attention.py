"""Post-position FP32 eager core; component candidate, NOT public admission.

No query/key rounding on input or on their adjoints. Positions and pre-score
query/key phases belong to the existing caller. This first represented core
has FP32 QK/softmax, BF16 P/PV, causal/local MHA, and no probability
dropout. Ordered FP32 scalar/additive-mask extension remains independently
qualified; other contracts fail explicitly.
"""
from dataclasses import dataclass
import torch

from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_eager_mask import DenseEagerMaskContract
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_native_forward import NativeLoopForwardPlan,build_native_loop_forward
from ..kernels.tt_lang_two_axis_native_backward import NativeLoopBackwardPlan,build_native_loop_backward
from ..kernels.tt_lang_two_axis_canonical_backward import CanonicalFP32BackwardPlan,build_canonical_backward


@dataclass(frozen=True)
class CanonicalTwoAxisEagerPlan(DenseEagerAttentionPlan):
    """Actual fixed score tile, not the legacy query-times-sequence estimate."""
    def __post_init__(self):
        super().__post_init__()
        if self.tokens%32 or self.dimension%32 or self.block_tokens!=32:
            raise ValueError('canonical two-axis execution needs fixed32 tiles and actual tiled S/D')

    @property
    def score_scratch_elements(self):return 32*32


class CanonicalTwoAxisEagerAttention:
    fixed_attention_tile_tokens=32
    # Stochastic wrappers own a separate qualified scheduling/metadata contract.
    _schedule_complete_heads=True

    def __init__(self,plan,contract,*,mask_contract,device,destinations,batch_size=1):
        if not isinstance(plan,DenseEagerAttentionPlan) or not isinstance(contract,DenseAttentionExecutionContract):
            raise ValueError('canonical core requires actual typed eager geometry/arithmetic')
        contract.requires_bounded_eager()
        if (plan.query_heads!=plan.kv_heads or contract.score_operand_dtype!=torch.float32
                or contract.softmax_input_dtype!=torch.float32 or contract.probability_dropout is not None):
            raise NotImplementedError('canonical two-axis FP32 core does not represent this grouped/typed/scalar/dropout contract')
        if (not isinstance(mask_contract,DenseEagerMaskContract)
                or dict(contract.eager_mask_provenance)!=mask_contract.provenance()
                or plan.mask_fill!=mask_contract.mask_fill or plan.window!=mask_contract.window):
            raise NotImplementedError('canonical two-axis core requires its actual observed causal/local mask semantics')
        self.ordered_additive=mask_contract.score_mask_operation=='additive'
        score_phases=None
        if self.ordered_additive:
            from .dense_score_pipeline import DenseOrderedScorePipeline,DenseScoreScalarPhase
            from ..kernels.tt_lang_two_axis_canonical_score import CanonicalScorePhases
            if (contract.score_output_dtype!=torch.float32 or contract.softmax_output_dtype!=torch.float32
                    or contract.probability_dtype!=torch.bfloat16
                    or not isinstance(mask_contract.producer_sha256,str) or len(mask_contract.producer_sha256)!=64):
                raise NotImplementedError('canonical additive phases require actual generated mask and FP32 score/softmax boundaries')
            DenseOrderedScorePipeline(mask_contract,score_dtype=torch.float32,
                scalar_phases=tuple(DenseScoreScalarPhase(*phase) for phase in contract.score_scale_operations),
                mask_after_phase=mask_contract.mask_after_phase)
            score_phases=CanonicalScorePhases(contract.score_scale_operations,mask_contract.mask_after_phase)
        elif (mask_contract.score_mask_operation!='where' or mask_contract.producer_sha256 is not None
                or mask_contract.mask_after_phase is not None or mask_contract.mask_dtype not in (None,torch.bool,torch.uint8)
                or contract.score_scale!=1. or contract.score_scale_operations):
            raise NotImplementedError('canonical Boolean profile does not represent extra scalar/mask phases')
        mask_contract.require_geometry(tokens=plan.tokens,expected_window=plan.window)
        self.device=torch.device(device);self.destinations=destinations
        if self.device.type!='xla' or destinations.device!=self.device:
            raise ValueError('canonical attention requires its shared actual XLA destination owner')
        self.plan,self.contract,self.mask_contract=plan,contract,mask_contract
        self.geometry=TwoAxisEagerPlan(batch_size,plan.query_heads,plan.tokens,plan.dimension,
            window=plan.window,mask_fill=plan.mask_fill)
        self.forward_plan=NativeLoopForwardPlan(self.geometry)
        self.correction_plan=NativeLoopBackwardPlan(self.geometry,'row_correction')
        self.backward_plans={phase:CanonicalFP32BackwardPlan(self.geometry,phase) for phase in ('dq','dkdv')}
        if self.ordered_additive:
            from ..kernels.tt_lang_two_axis_canonical_score import (CanonicalScoreForwardPlan,
                CanonicalScoreCorrectionPlan,CanonicalScoreBackwardPlan)
            self.forward_plan=CanonicalScoreForwardPlan(self.geometry,score_phases)
            self.correction_plan=CanonicalScoreCorrectionPlan(self.geometry,'row_correction',score_phases)
            self.backward_plans={phase:CanonicalScoreBackwardPlan(self.geometry,phase,score_phases) for phase in ('dq','dkdv')}
        if self._schedule_complete_heads:
            from ..kernels.tt_lang_two_axis_output_schedule import output_scheduled_plan
            self.forward_plan=output_scheduled_plan(self.forward_plan)
            self.correction_plan=output_scheduled_plan(self.correction_plan)
            self.backward_plans={phase:output_scheduled_plan(plan) for phase,plan in self.backward_plans.items()}
        self.pending=None;self.forward_calls=self.backward_calls=self.rematerialization_calls=0;self.operation_ids=set()
        self.batch_attention_context=None

    def validate_attention_context(self,value):
        if self.pending is not None:
            raise RuntimeError('Compact attention cannot replace a live backward generation')
        from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan
        if value is None:return
        plan=CompactAttentionMaskPlan(self.forward_plan)
        for parent in (self.correction_plan,*self.backward_plans.values()):CompactAttentionMaskPlan(parent)
        if (value.device!=self.device
                or value.dtype!=torch.float32 or tuple(value.shape)!=plan.context_shape):
            raise ValueError('Compact batch needs its represented numerical attention owner/geometry')

    def bind_attention_context(self,value):
        self.validate_attention_context(value)
        self.batch_attention_context=value

    def _retire(self,*values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)

    def _buffer(self,name,shape,dtype):
        if self.destination_specs().get(name)!=(tuple(shape),dtype):
            raise ValueError('canonical destination differs from its actual linear workspace')
        return self.destinations.buffer('canonical_two_axis.'+name,shape,dtype)

    def destination_specs(self):
        p=self.forward_plan
        values={name:(p.vector_shape,torch.bfloat16) for name in ('forward','dv','replay.forward')}
        values.update({name:(p.vector_shape,torch.float32) for name in ('dq','dk')})
        values.update({name:(p.statistics_shape,torch.float32)
            for name in ('maximum','inverse','correction','replay.maximum','replay.inverse')})
        return values

    def workspace_provenance(self):
        from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
        physical=lambda shape,dtype:tiled_interleaved_dram_bytes(shape,dtype,bank_count=8,alignment_bytes=64)
        specs=self.destination_specs()
        sizes={name:physical(*value) for name,value in specs.items()}
        forward=sum(sizes[name] for name in ('forward','maximum','inverse'))
        replay=sum(sizes[name] for name in ('replay.forward','replay.maximum','replay.inverse'))
        backward=sum(sizes[name] for name in ('correction','dq','dk','dv'))
        p=self.forward_plan
        checkpoint=2*physical(p.vector_shape,torch.float32)+physical(p.vector_shape,torch.bfloat16)
        checkpoint+=2*physical(p.statistics_shape,torch.float32)
        cbs=dict(forward=p.cb_bytes,row_correction=self.correction_plan.cb_bytes,
            **{name:plan.cb_bytes for name,plan in self.backward_plans.items()})
        grids={name:getattr(plan,'core_grid',(1,1)) for name,plan in dict(
            forward=p,row_correction=self.correction_plan,**self.backward_plans).items()}
        cores={name:grid[0]*grid[1] for name,grid in grids.items()}
        aggregate={name:cbs[name]*cores[name] for name in cbs}
        return dict(contract='canonical_two_axis_core_workspace_v1',attention_tile=[32,32],
            compact_attention_input_bytes=(0 if getattr(self,'batch_attention_context',None) is None
                else self.batch_attention_context.numel()*self.batch_attention_context.element_size()),
            compact_reader_metadata_array_bytes=(0 if getattr(self,'batch_attention_context',None) is None else 384),
            interleaved_DRAM_banks=8,interleaved_DRAM_alignment_bytes=64,
            destinations={name:dict(shape=list(shape),dtype=str(dtype),physical_DRAM_bytes=sizes[name])
                for name,(shape,dtype) in specs.items()},
            source_checkpoint_reserve_bytes=checkpoint,checkpoint_destination_alias_credit_bytes=0,
            serial_cache_bytes_by_phase=dict(forward=forward,rematerialization=replay,
                backward_with_possible_unreleased_explicit_replay=backward+replay),
            cache_phase_MAX_not_forward_plus_backward_SUM_bytes=max(forward,replay,backward+replay),
            source_CB_bytes_by_phase=cbs,source_CB_phase_MAX_bytes=max(cbs.values()),
            source_L1_CB_core_grid_by_phase={name:list(grid) for name,grid in grids.items()},
            source_L1_CB_reserved_core_count_by_phase=cores,
            source_L1_CB_bytes_per_core_by_phase=cbs,source_L1_CB_phase_MAX_per_core=max(cbs.values()),
            source_L1_CB_reserved_grid_bytes_by_phase=aggregate,
            source_L1_CB_phase_MAX_reserved_grid_bytes=max(aggregate.values()),
            L1_CB_phases_NOT_added_to_DRAM=True,
            scheduling=('complete_independent_output_rows_no_split_reductions' if self._schedule_complete_heads
                else 'unchanged_stochastic_owner_schedule'),
            score_probability_matrix_DRAM_bytes=0,
            requires_actual_enclosing_forward_backward_release_boundaries=True,
            core_only_NOT_projection_optimizer_host_edges_or_total_model_admission=True,
            actual_complete_physical_peak='UNKNOWN')

    def boundary_scratch_names(self):
        names=('forward','maximum','inverse','correction','dq','dk','dv',
            'replay.forward','replay.maximum','replay.inverse')
        return tuple('canonical_two_axis.'+name for name in names)

    @property
    def tensors(self):
        values=() if self.pending is None else self.pending.saved_tensors
        compact=getattr(self,'batch_attention_context',None)
        return (*values,compact) if compact is not None and all(compact is not item for item in values) else values

    def rebind(self,mapping):
        compact=getattr(self,'batch_attention_context',None)
        if compact is not None:self.batch_attention_context=mapping[id(compact)]
        if self.pending is not None:
            self.pending.saved_tensors=tuple(mapping[id(value)] for value in self.pending.saved_tensors)

    @property
    def generation(self):
        return self.forward_calls

    def discard_completed_checkpoint(self, context, *, completed_boundary=False):
        """Drop only an already completed same-owner deterministic checkpoint."""
        if (completed_boundary is not True or self.pending is not context
                or self.generation <= 0 or len(context.saved_tensors) not in (5,6)):
            raise RuntimeError('canonical checkpoint discard requires its completed current forward')
        q, k, v, maximum, inverse = context.saved_tensors[:5]
        if (any(t.shape != self.forward_plan.vector_shape or t.dtype != dtype or t.device != self.device
                for t, dtype in zip((q, k, v), (torch.float32, torch.float32, torch.bfloat16), strict=True))
                or any(t.shape != self.forward_plan.statistics_shape or t.dtype != torch.float32
                    or t.device != self.device for t in (maximum, inverse))):
            raise RuntimeError('canonical checkpoint discard changed its actual physical ABI')
        context.saved_tensors = ()
        self.pending = None

    def _record(self,operation):
        self.operation_ids.add(operation._tt_lang_operation_entry.operation_id)

    def _build_terminal_backward(self,plan):
        if self.ordered_additive:
            from ..kernels.tt_lang_two_axis_canonical_score import build_canonical_score_backward
            return build_canonical_score_backward(plan)
        return build_canonical_backward(plan)

    def _evaluate(self,q,k,v,*,prefix='',attention_context=None):
        p=self.forward_plan
        values=self._retire(q.reshape(p.vector_shape),k.reshape(p.vector_shape),v.reshape(p.vector_shape))
        targets=(self._buffer(prefix+'forward',p.vector_shape,torch.bfloat16),
            self._buffer(prefix+'maximum',p.statistics_shape,torch.float32),
            self._buffer(prefix+'inverse',p.statistics_shape,torch.float32))
        if attention_context is None:
            operation=build_native_loop_forward(p);arguments=(*values,*targets)
        else:
            from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
            operation=build_compact_attention_mask(CompactAttentionMaskPlan(p))
            arguments=(*values,*targets,attention_context)
        result=self._retire(*operation(*arguments));self._record(operation)
        return values,result

    @torch.no_grad()
    def forward(self,context,q,k,v,*,training=True):
        g=self.geometry;expected=g.vector_shape
        if self.pending is not None:raise RuntimeError('consume canonical compact checkpoint before scratch reuse')
        if (type(training) is not bool or any(t.shape!=expected or t.device!=self.device or t.dtype!=dtype
                for t,dtype in zip((q,k,v),(torch.float32,torch.float32,torch.bfloat16),strict=True))):
            raise ValueError('canonical input ABI is post-position FP32 Q/K and BF16 V')
        values,(out,maximum,inverse)=self._evaluate(q,k,v,attention_context=self.batch_attention_context)
        extra=()if getattr(self,'batch_attention_context',None) is None else(self.batch_attention_context,)
        context.saved_tensors=(*values,maximum,inverse,*extra) if training else ()
        self.pending=context if training else None;self.forward_calls+=1
        return self._retire(out.reshape(expected))[0]

    @torch.no_grad()
    def rematerialize_output(self,context):
        if self.pending is not context or len(context.saved_tensors) not in(5,6):
            raise ValueError('canonical rematerialization requires its exact live checkpoint')
        # Separate targets: never overwrite the saved maximum/inverse through
        # a cached destination alias, even when replay produces equal words.
        attention_context=context.saved_tensors[5]if len(context.saved_tensors)==6 else None
        _,(out,_,_)=self._evaluate(*context.saved_tensors[:3],prefix='replay.',attention_context=attention_context)
        self.rematerialization_calls+=1
        return self._retire(out.reshape(self.geometry.vector_shape))[0]

    @torch.no_grad()
    def backward(self,context,gradient):
        if (self.pending is not context or len(context.saved_tensors) not in(5,6)
                or gradient.shape!=self.geometry.vector_shape or gradient.dtype!=torch.bfloat16
                or gradient.device!=self.device):
            raise ValueError('canonical backward requires its exact live checkpoint and BF16 top gradient')
        q,k,v,maximum,inverse=context.saved_tensors[:5];p=self.forward_plan
        attention_context=context.saved_tensors[5:]  # Same generation through backward/replay.
        if (any(t.shape!=p.vector_shape or t.dtype!=dtype or t.device!=self.device
                for t,dtype in zip((q,k,v),(torch.float32,torch.float32,torch.bfloat16),strict=True))
                or any(t.shape!=p.statistics_shape or t.dtype!=torch.float32 or t.device!=self.device
                    for t in (maximum,inverse))):
            raise ValueError('canonical checkpoint changed its actual precision or geometry')
        dy,=self._retire(gradient.reshape(p.vector_shape))
        from ..kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan,build_compact_attention_mask
        correction=(build_compact_attention_mask(CompactAttentionMaskPlan(self.correction_plan))
            if attention_context else build_native_loop_backward(self.correction_plan))
        row,=self._retire(correction(q,k,v,dy,maximum,inverse,
            self._buffer('correction',p.statistics_shape,torch.float32),*attention_context))
        self._record(correction)
        operation=(build_compact_attention_mask(CompactAttentionMaskPlan(self.backward_plans['dq']))
            if attention_context else self._build_terminal_backward(self.backward_plans['dq']))
        dq,=self._retire(operation(q,k,v,dy,maximum,inverse,row,
            self._buffer('dq',p.vector_shape,torch.float32),*attention_context));self._record(operation)
        operation=(build_compact_attention_mask(CompactAttentionMaskPlan(self.backward_plans['dkdv']))
            if attention_context else self._build_terminal_backward(self.backward_plans['dkdv']))
        dk,dv=self._retire(*operation(q,k,v,dy,maximum,inverse,row,
            self._buffer('dk',p.vector_shape,torch.float32),self._buffer('dv',p.vector_shape,torch.bfloat16),*attention_context))
        self._record(operation)
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return self._retire(dq.reshape(self.geometry.vector_shape),dk.reshape(self.geometry.vector_shape),dv.reshape(self.geometry.vector_shape))

    def provenance(self):
        return dict(contract='canonical_post_position_FP32_eager_two_axis_candidate_v1',
            score_mask_profile='ordered_FP32_scalar_additive' if self.ordered_additive else 'Boolean_no_postscore_scalar',
            geometry=vars(self.geometry),arithmetic=self.contract.provenance(),
            forward_calls=self.forward_calls,backward_calls=self.backward_calls,
            rematerialization_calls=self.rematerialization_calls,
            compact_checkpoint_live=self.pending is not None,actual_operation_ids=sorted(self.operation_ids),
            QK_input_and_adjoint_dtype='torch.float32',V_probability_and_adjoint_dtype='torch.bfloat16',
            attention_tile=[32,32],full_score_probability_or_mask_checkpoint_bytes=0,
            physical_core_workspace=self.workspace_provenance(),
            boundary_scratch_cache=self.destinations.boundary_release_provenance(),
            numerical_model_or_public_acceptance=False,complete_physical_peak='UNKNOWN')

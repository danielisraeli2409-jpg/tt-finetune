"""Physical typed affine/gated replay ownership; estimate, not measured peak.

There is no quadratic attention storage. Bucket-private frozen position tables
and nonattention destinations persist, while all-layer compact checkpoints and
one serial conversion/projection/loss/update phase belong to the active bucket.
Replace identifiable baseline terms; do not add an old full-P reserve or credit
unproven aliases. Device budget and actual numerical owners remain unchanged.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from .packed_update_memory import dense_packed_update_workspace
from .public_logits_loss_memory import PublicLogitsLossWorkspace
from ..kernels.tt_lang_two_axis_fp32_probability import (
    FP32ProbabilityForwardPlan, FP32ProbabilityBackwardPlan, PHASES)

CONTRACT = 'affine_gated_compact_attention_checkpoint_bound_layer_caches_v2'


def _bytes(shape, dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape), dtype, bank_count=8, alignment_bytes=64)


@dataclass(frozen=True)
class AffineGatedAttentionWorkspace:
    geometry: TwoAxisEagerPlan
    logical_dimension: int

    def __post_init__(self):
        g = self.geometry
        if (not isinstance(g, TwoAxisEagerPlan) or not g.causal
                or g.window is not None or g.mask_fill != float('-inf')
                or self.logical_dimension not in (64, 80) or (self.logical_dimension+31)//32*32 != g.dimension):
            raise ValueError('affine gated workspace needs its actual causal logical/physical MHA batch geometry')
        FP32ProbabilityForwardPlan(g, 'additive')
        for phase in PHASES:
            FP32ProbabilityBackwardPlan(g, phase, 'additive')

    def destination_specs(self):
        g = self.geometry
        p = FP32ProbabilityForwardPlan(g, 'additive')
        result = {'two_axis_affine_gated.'+n: (p.vector_shape, torch.float32) for n in ('forward','dq','dk','dv')}
        result.update({'two_axis_affine_gated.'+n: (p.statistics_shape, torch.float32)
            for n in ('maximum','inverse','row_correction')})
        result.update({'partial_rope.head_position.'+n: (p.vector_shape, torch.bfloat16) for n in ('q','k','dq','dk')})
        if self.logical_dimension != g.dimension:
            result.update({'head_transport.pad.'+n: ((g.batch_size*g.tokens,g.heads*g.dimension),torch.bfloat16)
                for n in ('q','k','v','do')})
            result.update({'head_transport.unpad.'+n: ((g.batch_size*g.tokens,g.heads*self.logical_dimension),torch.bfloat16)
                for n in ('output','replay_output','dq','dk','dv')})
        return result

    @property
    def destination_bytes(self):
        return sum(_bytes(*v) for v in self.destination_specs().values())

    @property
    def checkpoint_bytes(self):
        p = FP32ProbabilityForwardPlan(self.geometry, 'additive')
        return (2*_bytes(p.vector_shape,torch.float32)+_bytes(p.vector_shape)
            +2*_bytes(p.statistics_shape,torch.float32))

    @property
    def frozen_position_bytes(self):
        g = self.geometry
        # Two actual Q/K partial owners: BF16 cos/sin/sign and device bool
        # selection mask conservatively reserved as tiled32-bit storage. Plus
        # the containing layer's original BF16 cos/sin. No deduplication credit.
        return (4*_bytes((1,1,g.batch_size*g.tokens,g.dimension))+2*_bytes((1,1,1,g.dimension))
            +2*_bytes((1,1,1,g.dimension),torch.int32)+2*_bytes((1,g.tokens,g.dimension)))

    @property
    def conversion_bytes(self):
        p = FP32ProbabilityForwardPlan(self.geometry, 'additive')
        # One serial reported/rematerialization/adjoint conversion allowance,
        # never SxS or all-layer simultaneous private scratch.
        return 10*_bytes(p.vector_shape,torch.float32)+8*_bytes(p.vector_shape)

    def provenance(self):
        g = self.geometry
        cbs = dict(forward=FP32ProbabilityForwardPlan(g,'additive').cb_bytes,
            **{phase:FP32ProbabilityBackwardPlan(g,phase,'additive').cb_bytes for phase in PHASES})
        return dict(contract=CONTRACT,physical_sequence=g.tokens,physical_batch_size=g.batch_size,heads=g.heads,
            logical_head_dimension=self.logical_dimension,physical_head_dimension=g.dimension,attention_tile=[32,32],
            destinations={n:dict(shape=list(s),dtype=str(t),physical_tiled_bytes=_bytes(s,t))
                for n,(s,t) in self.destination_specs().items()},
            serial_boundary_destination_reserve_bytes=self.destination_bytes,
            bucket_private_frozen_position_reserve_bytes=self.frozen_position_bytes,
            active_checkpoint_reserve_bytes=self.checkpoint_bytes,serial_conversion_MAX_not_SUM_bytes=self.conversion_bytes,
            destination_cache_lifetime='until_completed_enclosing_layer_tensor_boundary',
            between_layer_retained_destination_cache_bytes=0,alias_credit_bytes=0,
            source_L1_CB_bytes_per_core_by_phase=cbs,L1_CB_phases_NOT_added_to_DRAM=True,
            quadratic_attention_storage_bytes=0,complete_physical_peak='UNKNOWN',estimate_NOT_measured_peak=True)


def admit_affine_gated_replay_memory(canonical, selection, *, packed, plan):
    from .dense_affine_gated_profile import AffineGatedSelection
    from .dense_two_axis_affine_gated_attention import CANDIDATE_POLICY
    if not isinstance(selection,AffineGatedSelection) or selection.attention_memory_policy != CANDIDATE_POLICY:
        raise ValueError('compact affine memory requires the actual selected typed policy')
    batch=packed.shape.batch_size
    if (selection.canonical is not canonical or packed.canonical is not canonical
            or type(batch) is not int or batch<=0 or selection.batch_size!=batch or plan.batch_size!=batch
            or plan.architecture.dtype != 'bfloat16' or packed.shape.sequence_length not in selection.sequence_buckets):
        raise ValueError('compact affine memory requires actual same-canonical BF16 matching-batch packing')
    logical = sum(v.numel() for v in canonical.logical_state().values())
    if logical != plan.lora_parameter_count:
        raise ValueError('cannot replace an unidentified logical adapter baseline')
    adapter_credit = logical*12
    hidden_credit = plan.hidden_checkpoint_baseline_bytes
    frozen = plan.estimated_device_bytes-adapter_credit-hidden_credit
    if frozen != plan.estimated_base_parameter_count*2 or frozen <= 0:
        raise ValueError('cannot replace an unidentified frozen/six-hidden baseline')
    update = dense_packed_update_workspace(packed).provenance()
    ledgers = {}
    persistent = frozen_positions = active_max = 0
    for sequence in selection.sequence_buckets:
        rows=batch*sequence
        cache = saved = serial_attention = projection_private = serial_layer_cache = 0
        attention_rows = []
        for index,layer in enumerate(canonical.layers):
            d = canonical.architecture.for_layer(index)
            layer_cache=0
            workspace = AffineGatedAttentionWorkspace(TwoAxisEagerPlan(batch,d.attention_heads,sequence,
                (d.head_dimension+31)//32*32),d.head_dimension)
            attention_rows.append(workspace.provenance())
            frozen_positions += workspace.frozen_position_bytes
            saved += workspace.checkpoint_bytes
            serial_attention = max(serial_attention,workspace.destination_bytes+workspace.conversion_bytes)
            for p in layer.projections:
                out,inp = p.weight_out_in.shape
                rank = (p.logical_rank+31)//32*32
                layer_cache += sum(_bytes(s) for s in ((rows,out),(rows,rank),(rows,inp),p.lora_a.shape,p.lora_b.shape))
                # Real projection checkpoints retain source/rank, NOT every
                # cache output/dx forever. No cross-role source alias credit:
                # materialization may give equal-valued operands distinct data.
                saved += _bytes((rows,inp))+_bytes((rows,rank))
                projection_private = max(projection_private,_bytes((rows,6*inp+6*out+3*rank))
                    +_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape))
            layer_cache += 3*_bytes((rows,d.intermediate_size))+2*_bytes((rows,d.hidden_size))
            saved += 2*_bytes((rows,d.intermediate_size))  # actual gate/up checkpoint
            # Two actual DenseCompiledAffineNorm source/gradient F32 DPS caches
            # and centered/rstd saved tensors, NOT literal RMS caller metadata.
            layer_cache += 4*_bytes((rows,d.hidden_size),torch.float32)
            saved += 2*(_bytes((1,rows,d.hidden_size),torch.float32)+_bytes((1,rows,1),torch.float32))
            cache += 4*_bytes((1,d.hidden_size))  # additional uploaded affine frozen pairs
            serial_layer_cache=max(serial_layer_cache,layer_cache)
        loss=PublicLogitsLossWorkspace(batch,sequence,canonical.architecture.vocabulary_size)
        plane=loss.plane_bytes
        cache += loss.persistent_bytes
        loss_private = 7*plane+16*rows*canonical.architecture.hidden_size+16*rows
        phases = dict(replay=saved+max(serial_attention,serial_layer_cache+projection_private),
            causal_loss=saved+loss_private,
            backward=saved+max(serial_attention,serial_layer_cache+projection_private)+update['raw_gradient_bytes'],
            packed_update=update['raw_gradient_bytes']+update['serial_private_MAX_not_SUM_bytes'])
        persistent += cache
        active_max = max(active_max,max(phases.values()))
        ledgers[sequence] = dict(attention_workspaces=attention_rows,persistent_nonattention_destination_bytes=cache,
            actual_affine_and_attention_checkpoint_bytes=saved,serial_attention_bytes=serial_attention,
            serial_completed_layer_cache_MAX_bytes=serial_layer_cache,
            all_layer_cache_bank_bytes=0,live_checkpoint_aliases_NOT_cleared_or_overwritten=True,
            serial_projection_private_bytes=projection_private,public_loss_private_bytes=loss_private,
            public_loss_cached_workspaces=loss.provenance(),phase_bytes=phases)
    refreshed = len(selection.sequence_buckets)*sum(_bytes(r.physical_shape) for r in packed.regions)
    common = frozen+update['persistent_buffer_reserve_bytes']+persistent+refreshed+frozen_positions
    total = common+active_max
    if estimated_memory_rejected(total,selection.budget_bytes):
        raise MemoryError(f'SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: compact affine gated physical estimate {total} exceeds budget {selection.budget_bytes}; NOT measured hardware capacity')
    return dict(contract=CONTRACT,estimated_device_bytes=total,budget_bytes=selection.budget_bytes,
        unchanged_frozen_baseline_bytes=frozen,logical_adapter_baseline_replaced_bytes=adapter_credit,
        six_hidden_baseline_replaced_bytes=hidden_credit,packed_update_workspace=update,
        persistent_nonattention_destination_bytes=persistent,refreshed_adapter_matrix_reserve_bytes=refreshed,
        bucket_private_frozen_position_bytes=frozen_positions,common_persistent_bytes=common,
        serial_active_phase_MAX_not_SUM_bytes=active_max,physical_bucket_engine_ledgers=ledgers,
        physical_sequence_buckets=list(selection.sequence_buckets),physical_batch_size=batch,
        quadratic_attention_storage_bytes=0,base_terms_replaced_NOT_double_counted=True,
        checkpoint_bound_completed_layer_cache_lifetime=True,all_layer_cache_bank_bytes=0,
        device_budget_unchanged=True,complete_physical_peak='UNKNOWN',estimate_NOT_measured_capacity=True,
        numerical_or_lifecycle_accepted=False)

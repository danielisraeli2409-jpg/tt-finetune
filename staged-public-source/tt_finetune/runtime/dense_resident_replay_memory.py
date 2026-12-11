"""Actual compact replay destinations and lifetimes, NOT a measured peak.

The ordinary dense baseline has no identified promoted quadratic term to
subtract. Add a positive selected-owner reserve without changing that baseline
or device budget. Inactive buckets retain identity METADATA and frozen position
tables, not the now boundary-released destination caches. Checkpoints belong
only to the active bucket; cache/conversion phases belong to one serial owner.
Never assume forced alias/donation or sum mutually exclusive CB phases.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass
import math

import torch

from .dense_frozen_score_memory import physical_tensor_bytes
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan, FP32ProbabilityBackwardPlan, PHASES

CONTRACT = 'original_replay_two_axis_boundary_released_workspace_estimate_v2'


@dataclass(frozen=True)
class ResidentReplayWorkspace:
    geometry: TwoAxisEagerPlan

    def __post_init__(self):
        g = self.geometry
        if (not isinstance(g, TwoAxisEagerPlan) or not g.causal
                or g.window is not None or g.mask_fill != float('-inf')):
            raise ValueError('replay workspace requires its actual causal aligned MHA contract')
        FP32ProbabilityForwardPlan(g, 'additive')
        for phase in PHASES:
            FP32ProbabilityBackwardPlan(g, phase, 'additive')

    @property
    def vector_shape(self):
        g = self.geometry
        return g.batch_size*g.heads*g.tokens, g.dimension

    @property
    def statistic_shape(self):
        return self.geometry.batch_size*self.geometry.heads*self.geometry.tokens, 32

    def destination_specs(self):
        result = {'two_axis_resident_replay.'+name: (self.vector_shape, torch.float32)
            for name in ('forward', 'dq', 'dk', 'dv')}
        result.update({'two_axis_resident_replay.'+name: (self.statistic_shape, torch.float32)
            for name in ('maximum', 'inverse', 'row_correction')})
        # Reported SDK FW uses the unchanged typed position owner. Raw replay
        # uses different literal helpers, so no position-backward DPS exists.
        result.update({'fp32_split.head_position.'+name: (self.vector_shape, torch.float32)
            for name in ('q', 'q.rotated', 'k', 'k.rotated')})
        result.update({'fp32_split.permute.head_position.'+name+'.rotated': (self.vector_shape, torch.bfloat16)
            for name in ('q', 'k')})
        return result

    @property
    def persistent_bytes(self):
        return sum(physical_tensor_bytes(*spec) for spec in self.destination_specs().values())

    @property
    def fixed_position_sign_bytes(self):
        return 2*physical_tensor_bytes((1, 1, 1, self.geometry.dimension), torch.float32)

    @property
    def frozen_position_bytes(self):
        # Two real Q/K position owners, each with F32 cosine/sine/sign. Do
        # not assume compiler deduplication or positional-table sharing.
        g = self.geometry
        return 4*physical_tensor_bytes((1, g.tokens, g.dimension), torch.float32)+self.fixed_position_sign_bytes

    @property
    def checkpoint_bytes(self):
        return (2*physical_tensor_bytes(self.vector_shape, torch.float32)
            +physical_tensor_bytes(self.vector_shape, torch.bfloat16)
            +2*physical_tensor_bytes(self.statistic_shape, torch.float32))

    def conversion_bytes_by_phase(self):
        f32 = physical_tensor_bytes(self.vector_shape, torch.float32)
        bf16 = physical_tensor_bytes(self.vector_shape, torch.bfloat16)
        # Conservative linear caller/conversion allowance, not a claim of
        # complete compiler allocation observation or DPS donation. Preserve
        # actual reported, raw-position and inverse-position phases separately.
        return dict(reported_SDK_forward=6*f32+6*bf16,
            raw_position_rematerialization=8*f32+6*bf16,
            raw_backward_inverse_position=10*f32+8*bf16)

    def provenance(self):
        transient = self.conversion_bytes_by_phase()
        cbs = dict(forward=FP32ProbabilityForwardPlan(self.geometry, 'additive').cb_bytes,
            **{phase: FP32ProbabilityBackwardPlan(self.geometry, phase, 'additive').cb_bytes for phase in PHASES})
        return dict(contract=CONTRACT, physical_sequence=self.geometry.tokens,
            heads=self.geometry.heads, head_dimension=self.geometry.dimension, physical_batch_size=self.geometry.batch_size,
            attention_tile=[32, 32], destinations={name: dict(shape=list(shape), dtype=str(dtype),
                physical_tiled_bytes=physical_tensor_bytes(shape, dtype)) for name, (shape, dtype) in self.destination_specs().items()},
            persistent_destination_reserve_bytes=self.persistent_bytes,
            bucket_private_frozen_position_reserve_bytes=self.frozen_position_bytes,
            fixed_Q_K_position_sign_bytes=self.fixed_position_sign_bytes,
            active_checkpoint_reserve_bytes=self.checkpoint_bytes,
            checkpoint_vs_destination_alias_credit_bytes=0,
            destination_cache_lifetime='until_completed_enclosing_layer_tensor_boundary',
            between_layer_retained_destination_cache_bytes=0,
            saved_checkpoint_and_projection_aliases_remain_live=True,
            conversion_reserve_bytes_by_phase=transient,
            serial_conversion_MAX_not_SUM_bytes=max(transient.values()),
            source_L1_CB_bytes_per_core_by_phase=cbs,
            source_L1_CB_phase_MAX_per_core=max(cbs.values()),
            L1_CB_phases_NOT_added_to_DRAM=True, quadratic_attention_storage_bytes=0,
            complete_physical_peak='UNKNOWN', estimate_NOT_measured_peak=True)


def admit_compact_resident_replay_memory(canonical, selection, *, base_estimated_device_bytes, budget_bytes=None):
    from .dense_two_axis_resident_replay_attention import CANDIDATE_POLICY, REPLAY_POSITION
    if selection.attention_memory_policy is None:
        return None
    buckets = selection.physical_sequence_buckets
    if (selection.attention_memory_policy != CANDIDATE_POLICY or selection.contract not in REPLAY_POSITION
            or type(selection.batch_size) is not int or selection.batch_size<=0
            or not buckets or tuple(sorted(set(buckets))) != buckets
            or not canonical.layers or type(base_estimated_device_bytes) is not int or base_estimated_device_bytes <= 0):
        raise ValueError('compact replay memory needs actual selected engine/batch/buckets and positive baseline')
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes = HardwareCapabilities().dram_bytes
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError('compact replay memory budget must be a positive integer')
    ledgers, active = {}, []
    serial_destinations = frozen = 0
    for sequence in buckets:
        ledgers[sequence] = []
        checkpoints = conversions = destinations = 0
        for index in range(len(canonical.layers)):
            d = canonical.architecture.for_layer(index)
            if d.attention_heads != d.kv_heads or d.head_dimension % 32:
                raise ValueError('compact replay memory cannot promote another head/semantic contract')
            workspace = ResidentReplayWorkspace(TwoAxisEagerPlan(selection.batch_size, d.attention_heads, sequence, d.head_dimension))
            ledgers[sequence].append(workspace.provenance())
            destinations = max(destinations, workspace.persistent_bytes)
            frozen += workspace.frozen_position_bytes
            checkpoints += workspace.checkpoint_bytes
            conversions = max(conversions, max(workspace.conversion_bytes_by_phase().values()))
        active.append(checkpoints+conversions+destinations)
        serial_destinations=max(serial_destinations,destinations)
    additional = math.ceil(1.25*(frozen+max(active)))
    total = base_estimated_device_bytes+additional
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: compact replay estimate exceeds budget; NOT measured hardware capacity')
    return dict(contract=CONTRACT, numerical_engine_contract=selection.contract,
        base_estimated_device_bytes=base_estimated_device_bytes, estimated_device_bytes=total,
        budget_bytes=budget_bytes, attention_reserve_safety_factor=1.25,
        additional_attention_reserve_bytes=additional, persistent_destination_bytes=0,
        serial_boundary_destination_cache_MAX_bytes=serial_destinations,
        bucket_private_frozen_position_bytes=frozen,
        active_bucket_checkpoint_and_serial_destination_conversion_MAX_bytes=max(active),
        physical_sequence_buckets=list(buckets), physical_batch_size=selection.batch_size, attention_workspaces=ledgers,
        inactive_bucket_destination_identity_metadata_and_frozen_position_reserved=True,
        inactive_bucket_destination_cache_bytes=0,
        actual_cache_reference_release_NOT_shared_writes_or_tensor_alias_credit=True,
        original_dense_baseline_and_budget_NOT_reduced_or_increased=True,
        removed_legacy_quadratic_bytes=0, no_promoted_quadratic_baseline_assumed=True,
        base_activation_overlap_credit_bytes=0, quadratic_attention_storage_bytes=0,
        complete_physical_peak='UNKNOWN', estimate_NOT_measured_capacity=True,
        numerical_or_lifecycle_accepted=False)

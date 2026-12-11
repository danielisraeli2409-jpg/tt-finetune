"""Actual compact parallel-attention ownership; not allocator/peak evidence.

This is the prescaled parallel caller, NOT the raw-position replay ledger.
Count padded column transport, the actual BF16 position variant, seven native
destinations and every layer's retained checkpoint roots. The opted-in caller
drops destination cache references at completed enclosing layer boundaries;
only that real lifetime permits a serial cache maximum. No forced alias/donation
is assumed. The existing model baseline and budget stay intact.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from dataclasses import dataclass
import math

import torch

from .dense_frozen_score_memory import physical_tensor_bytes
from .dense_head_geometry import DenseHeadGeometry
from .dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan, FP32ProbabilityBackwardPlan, PHASES

CONTRACT = 'parallel_prescaled_two_axis_boundary_released_workspace_estimate_v2'


def _storage_bytes(shape, dtype):
    # The public allocator's bool lowering/alignment is not established here.
    # Reserve a full 32-bit storage tile rather than claim packed bool bytes.
    return physical_tensor_bytes(shape, torch.int32 if dtype == torch.bool else dtype)


@dataclass(frozen=True)
class ParallelAttentionWorkspace:
    geometry: TwoAxisEagerPlan
    logical_dimension: int
    position_kind: str = 'none'

    def __post_init__(self):
        from .dense_compiled_padded_attention import compact_parallel_head_width

        g = self.geometry
        if (not isinstance(g, TwoAxisEagerPlan) or not g.causal
                or g.window is not None or g.mask_fill != float('-inf')
                or not compact_parallel_head_width(self.logical_dimension)
                or (self.logical_dimension+31)//32*32 != g.dimension
                or self.position_kind not in ('none', 'full_width_partial_bf16', 'aligned_partial_bf16')
                or (self.position_kind == 'aligned_partial_bf16' and self.logical_dimension != g.dimension)):
            raise ValueError('parallel workspace needs its actual B1 causal MHA logical/physical/position contract')
        DenseHeadGeometry.tiled(heads=g.heads, logical_dimension=self.logical_dimension)
        FP32ProbabilityForwardPlan(g, 'additive')
        for phase in PHASES:
            FP32ProbabilityBackwardPlan(g, phase, 'additive')

    @property
    def vector_shape(self):
        return self.geometry.batch_size*self.geometry.heads*self.geometry.tokens, self.geometry.dimension

    @property
    def statistic_shape(self):
        return self.geometry.batch_size*self.geometry.heads*self.geometry.tokens, 32

    def destination_specs(self):
        g = self.geometry
        result = {'two_axis_parallel_fp32.'+name: (self.vector_shape, torch.float32)
            for name in ('forward', 'dq', 'dk', 'dv')}
        result.update({'two_axis_parallel_fp32.'+name: (self.statistic_shape, torch.float32)
            for name in ('maximum', 'inverse', 'row_correction')})
        if self.logical_dimension != g.dimension:
            result.update({'head_transport.pad.'+name: ((g.batch_size*g.tokens, g.heads*g.dimension), torch.bfloat16)
                for name in ('q', 'k', 'v', 'do')})
            result.update({'head_transport.unpad.'+name: ((g.batch_size*g.tokens, g.heads*self.logical_dimension), torch.bfloat16)
                for name in ('output', 'dq', 'dk', 'dv')})
        if self.position_kind != 'none':
            # Aligned partial forward is a literal split/concat expression,
            # not a permutation DPS. Its unchanged backward still owns DPS.
            names = ('dq', 'dk') if self.position_kind == 'aligned_partial_bf16' else ('q', 'k', 'dq', 'dk')
            result.update({'partial_rope.head_position.'+name: (self.vector_shape, torch.bfloat16) for name in names})
        return result

    def frozen_specs(self):
        if self.position_kind == 'none':
            return {}
        g = self.geometry
        return {role+'.'+name: (shape, dtype) for role in ('query', 'key') for name, shape, dtype in (
            ('cosine', (1, 1, g.batch_size*g.tokens, g.dimension), torch.bfloat16),
            ('sine', (1, 1, g.batch_size*g.tokens, g.dimension), torch.bfloat16),
            ('sign', (1, 1, 1, g.dimension), torch.bfloat16),
            ('mask', (1, 1, 1, g.dimension), torch.bool))}

    @property
    def persistent_bytes(self):
        return sum(_storage_bytes(*spec) for spec in self.destination_specs().values())

    @property
    def frozen_position_bytes(self):
        return sum(_storage_bytes(*spec) for spec in self.frozen_specs().values())

    @property
    def checkpoint_bytes(self):
        return (2*_storage_bytes(self.vector_shape, torch.float32)
            + _storage_bytes(self.vector_shape, torch.bfloat16)
            + 2*_storage_bytes(self.statistic_shape, torch.float32))

    def conversion_bytes_by_phase(self):
        f32 = _storage_bytes(self.vector_shape, torch.float32)
        bf16 = _storage_bytes(self.vector_shape, torch.bfloat16)
        # Linear conservative allowance for layout/cast/position/SDK roots.
        # Not an asserted compiler-private allocation inventory or alias credit.
        return dict(reported_SDK_forward=6*f32+8*bf16,
            compact_rematerialization=8*f32+8*bf16,
            terminal_and_inverse_position=10*f32+10*bf16)

    def provenance(self):
        def rows(specs):
            return {name: dict(shape=list(shape), dtype=str(dtype), tiled_storage_reserve_bytes=_storage_bytes(shape, dtype),
                **(dict(bool_storage_reserved_as_int32=True) if dtype == torch.bool else {}))
                for name, (shape, dtype) in specs.items()}
        transient = self.conversion_bytes_by_phase()
        cbs = dict(forward=FP32ProbabilityForwardPlan(self.geometry, 'additive').cb_bytes,
            **{phase: FP32ProbabilityBackwardPlan(self.geometry, phase, 'additive').cb_bytes for phase in PHASES})
        from ..kernels.tt_lang_two_axis_output_schedule import grid as output_grid
        grid=output_grid(self.geometry)
        cores=grid[0]*grid[1]
        aggregate={name:size*cores for name,size in cbs.items()}
        return dict(contract=CONTRACT, logical_head_dimension=self.logical_dimension,
            physical_head_dimension=self.geometry.dimension, physical_sequence=self.geometry.tokens,
            heads=self.geometry.heads, physical_batch_size=self.geometry.batch_size, position_kind=self.position_kind,
            attention_tile=[32, 32], destinations=rows(self.destination_specs()), frozen_position=rows(self.frozen_specs()),
            persistent_destination_reserve_bytes=self.persistent_bytes,
            bucket_private_frozen_position_reserve_bytes=self.frozen_position_bytes,
            active_checkpoint_reserve_bytes=self.checkpoint_bytes,
            checkpoint_vs_destination_alias_credit_bytes=0, cross_layer_scratch_alias_credit_bytes=0,
            destination_cache_lifetime='until_completed_enclosing_layer_tensor_boundary',
            between_layer_retained_destination_cache_bytes=0,
            saved_checkpoint_and_projection_aliases_remain_live=True,
            conversion_reserve_bytes_by_phase=transient, serial_conversion_MAX_not_SUM_bytes=max(transient.values()),
            source_L1_CB_bytes_per_core_by_phase=cbs, source_L1_CB_phase_MAX_per_core=max(cbs.values()),
            source_L1_CB_core_grid=list(grid),source_L1_CB_reserved_core_count=cores,
            source_L1_CB_reserved_grid_bytes_by_phase=aggregate,
            source_L1_CB_phase_MAX_reserved_grid_bytes=max(aggregate.values()),
            scheduling='complete_independent_output_rows_no_split_reductions',
            L1_CB_phases_NOT_added_to_DRAM=True, quadratic_attention_storage_bytes=0,
            allocator_bank_page_alignment_NOT_proven=True, complete_physical_peak='UNKNOWN', estimate_NOT_measured_peak=True)

    @classmethod
    def from_owner(cls, owner):
        from .dense_aligned_partial_position import DenseAlignedPartialSplitRope
        from .dense_position import FullWidthPartialRope
        if owner.query_geometry.heads != owner.kv_geometry.heads:
            raise ValueError('parallel workspace cannot infer GQA storage')
        positions = (owner.query_position, owner.key_position)
        if positions == (None, None):
            kind = 'none'
        elif any(position is None for position in positions):
            raise ValueError('parallel workspace requires the actual complete Q/K position pair')
        elif all(type(position.rope) is DenseAlignedPartialSplitRope for position in positions):
            kind = 'aligned_partial_bf16'
        elif all(type(position.rope) is FullWidthPartialRope for position in positions):
            kind = 'full_width_partial_bf16'
        else:
            raise ValueError('parallel workspace does not represent another position allocation contract')
        result = cls(owner.geometry, owner.query_geometry.logical_dimension, kind)
        actual = {role+'.'+name: (tuple(getattr(position.rope, name).shape), getattr(position.rope, name).dtype)
            for role, position in zip(('query', 'key'), positions, strict=True) if position is not None
            for name in ('cosine', 'sine', 'sign', 'mask')}
        if actual != result.frozen_specs():
            raise ValueError('constructed parallel position storage differs from admitted frozen geometry')
        return result


def admit_compact_parallel_memory(canonical, selection, *, base_estimated_device_bytes, budget_bytes=None):
    from .dense_compiled_parallel_replay import CONTRACT as NUMERICAL_CONTRACT
    from .dense_two_axis_compiled_fp32_attention import CANDIDATE_POLICY
    from .dense_aligned_partial_position import aligned_partial_split_contract
    if selection.contract != NUMERICAL_CONTRACT or selection.attention_memory_policy is None:
        return None
    if (selection.attention_memory_policy != CANDIDATE_POLICY or type(selection.batch_size) is not int or selection.batch_size<=0
            or selection.probability_workspace_bytes != 0 or len(selection.physical_sequence_buckets) != 1
            or not canonical.layers or type(base_estimated_device_bytes) is not int or base_estimated_device_bytes <= 0):
        raise ValueError('compact parallel memory needs its actual selected engine/B1/bucket and positive baseline')
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes = HardwareCapabilities().dram_bytes
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError('compact parallel memory budget must be a positive integer')
    sequence, = selection.physical_sequence_buckets
    ledgers = []
    serial_destinations = frozen = checkpoints = conversion = 0
    for index in range(len(canonical.layers)):
        d = canonical.architecture.for_layer(index)
        if d.attention_heads != d.kv_heads:
            raise ValueError('compact parallel memory cannot promote another head/semantic contract')
        physical = (d.head_dimension+31)//32*32
        kind = 'none'
        if d.rope.uses_rope:
            if (type(d.rope.rotary_dimension) is not int or d.rope.rotary_dimension <= 0
                    or d.rope.rotary_dimension > d.head_dimension or d.rope.rotary_dimension % 2):
                raise ValueError('compact parallel memory needs the actual rotary prefix geometry')
            kind = ('aligned_partial_bf16' if aligned_partial_split_contract(logical_dimension=d.head_dimension,
                physical_dimension=physical, rotary_dimension=d.rope.rotary_dimension) is not None else 'full_width_partial_bf16')
        workspace = ParallelAttentionWorkspace(TwoAxisEagerPlan(selection.batch_size, d.attention_heads, sequence, physical), d.head_dimension, kind)
        ledgers.append(workspace.provenance())
        serial_destinations = max(serial_destinations, workspace.persistent_bytes)
        frozen += workspace.frozen_position_bytes
        checkpoints += workspace.checkpoint_bytes
        conversion = max(conversion, max(workspace.conversion_bytes_by_phase().values()))
    # Keep the old caller's non-attention affine/rematerialization reserve.
    affine = 16*selection.batch_size*sequence*canonical.architecture.hidden_size*(len(canonical.layers)+1)
    additional = math.ceil(1.25*(serial_destinations+frozen+checkpoints+conversion))
    total = base_estimated_device_bytes+affine+additional
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: compact parallel estimate exceeds budget; NOT measured hardware capacity')
    return dict(contract=CONTRACT, numerical_engine_contract=selection.contract,
        base_estimated_device_bytes=base_estimated_device_bytes, estimated_device_bytes=total, budget_bytes=budget_bytes,
        affine_replay_reserve_bytes=affine, additional_attention_reserve_bytes=additional, attention_reserve_safety_factor=1.25,
        persistent_destination_bytes=0, serial_boundary_destination_cache_MAX_bytes=serial_destinations,
        bucket_private_frozen_position_bytes=frozen,
        active_checkpoint_reserve_bytes=checkpoints, serial_conversion_MAX_not_SUM_bytes=conversion,
        attention_workspaces={sequence: ledgers}, physical_sequence_buckets=[sequence], physical_batch_size=selection.batch_size,
        probability_workspace_bytes=0, quadratic_attention_storage_bytes=0,
        base_and_budget_unchanged=True, removed_from_original_dense_baseline_bytes=0,
        non_attention_affine_reserve_preserved=True, cross_layer_scratch_alias_credit_bytes=0,
        actual_cache_reference_release_NOT_shared_writes_or_tensor_alias_credit=True,
        checkpoint_and_projection_roots_survive_cache_release=True,
        complete_physical_peak='UNKNOWN', estimate_NOT_measured_capacity=True, numerical_or_lifecycle_accepted=False)

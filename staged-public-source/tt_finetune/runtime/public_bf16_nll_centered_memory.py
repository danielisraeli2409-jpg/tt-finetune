"""Selected centered replay phase storage, never a borrowed RMS reservation.

Legacy/default budgets and owners are unchanged. An explicit row-tiled policy
uses the EXISTING guarded P150a public budget with the runtime reserve counted.
Actual packed/head/normalization ownership must be bound again before training.
Estimates are not physical model-fit or numerical/lifecycle acceptance.
"""
from .physical_memory_policy import (memory_contract_valid)
from dataclasses import dataclass
import os

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .memory_planner import P150A_GUARDED_DRAM_BYTES
from .public_bf16_nll_storage import (
    PublicBF16NLLGeometry,BOUNDED_HANDOFF_POLICY,BOUNDED_REPLAY_ROW_TILE,
    ROW_TILED_STORAGE_POLICIES,STREAMED_WORD_HANDOFF_POLICY,BATCHED_WORD_HANDOFF_POLICY,POLICY_ENV,
    row_tiled_replay_schedule,row_tiled_gradient_assembly,
)

CONTRACT='centered_shared_norm_joint_inputs_bounded_public_loss_phases_v3'
STREAMED_CONTRACT='centered_shared_norm_joint_inputs_streamed_public_gradient_words_v4'
BATCHED_CONTRACT='centered_shared_norm_joint_inputs_raw_batched_public_gradient_words_v5'
WORKSPACE_CONTRACT='BF16_full_HW_loss_completed_probability_row_tiled_VJP_storage_v1'
STREAMED_WORKSPACE_CONTRACT='BF16_full_HW_loss_completed_probability_streamed_gradient_words_storage_v2'
BATCHED_WORKSPACE_CONTRACT='BF16_full_HW_loss_raw_batched_compact_and_gradient_words_storage_v3'
RESOURCE_CONTRACT='existing_public_guarded_P150a_complete_centered_phase_admission_v1'
RUNTIME_RESERVE_BYTES=768*1024**2


def configured_centered_loss_policy():
    from .public_training_memory_policy import selected_centered_loss_storage
    selected=selected_centered_loss_storage(os.environ.get(POLICY_ENV,''))
    return selected if selected in ROW_TILED_STORAGE_POLICIES else None


def memory_contract_for(policy):
    if policy not in ROW_TILED_STORAGE_POLICIES:
        raise ValueError('centered loss memory requires its explicit row-tiled replay policy')
    return (BATCHED_CONTRACT if policy==BATCHED_WORD_HANDOFF_POLICY else
        STREAMED_CONTRACT if policy==STREAMED_WORD_HANDOFF_POLICY else CONTRACT)


def _bytes(shape,dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape),dtype,bank_count=8,alignment_bytes=64)


@dataclass(frozen=True)
class CenteredReplayLossWorkspace:
    geometry:PublicBF16NLLGeometry
    policy:str=BOUNDED_HANDOFF_POLICY

    def __post_init__(self):
        if (type(self.geometry) is not PublicBF16NLLGeometry
                or self.policy==STREAMED_WORD_HANDOFF_POLICY and self.geometry.batch_size!=1
                or self.policy==BATCHED_WORD_HANDOFF_POLICY and self.geometry.sequence_length%32
                or self.policy not in ROW_TILED_STORAGE_POLICIES):
            raise ValueError('centered loss memory requires actual BF16 geometry; streamed words remain BF16/B1')

    @property
    def plane_bytes(self):
        return max(_bytes(self.geometry.shape),_bytes(self.geometry.reduced_shape))

    @property
    def tile_bytes(self):
        return _bytes((min(BOUNDED_REPLAY_ROW_TILE,self.geometry.rows),self.geometry.vocabulary_size))

    @property
    def metadata_bytes(self):
        g=self.geometry
        return 8*_bytes((((g.rows+31)//32)*32,32),torch.int32)+16*g.rows

    @property
    def phase_bytes(self):
        p,t,m=self.plane_bytes,self.tile_bytes,self.metadata_bytes
        if self.policy in (STREAMED_WORD_HANDOFF_POLICY,BATCHED_WORD_HANDOFF_POLICY):
            # One previous full gradient state, probability, bounded VJP/store
            # source/layout overlap. No growing list or concat reservation.
            # Long-component global peak remains the unchanged full-HW NLL;
            # short rows can require more. Actual model fit is still separate.
            phases=dict(reported_logprob=4*p+m,nll_scalar_and_probability=4*p+m,
                row_tiled_vjp=3*p+8*t+m,streamed_gradient_word_store=3*p+8*t+m,
                final_state_reshape=3*p+m)
            if self.policy==BATCHED_WORD_HANDOFF_POLICY:
                phases['final_state_word_publication']=phases.pop('final_state_reshape')
            return phases
        # Full logical-HW sums remain full planes, not tile sums. Tile VJP
        # retains linear probability/output plus bounded slice/seed/layout/
        # arithmetic overlap. Short geometry may need MORE than four planes:
        # do not universalize one long-component four-plane observation.
        return dict(reported_logprob=4*p+m,nll_scalar_and_probability=4*p+m,
            row_tiled_vjp=2*p+8*t+m,balanced_word_assembly_and_pad=3*p+m)

    @property
    def private_bytes(self):return max(self.phase_bytes.values())

    def provenance(self):
        result=dict(contract=(BATCHED_WORKSPACE_CONTRACT if self.policy==BATCHED_WORD_HANDOFF_POLICY else
                STREAMED_WORKSPACE_CONTRACT if self.policy==STREAMED_WORD_HANDOFF_POLICY else WORKSPACE_CONTRACT),
            policy=self.policy,loss_storage_schedule=row_tiled_replay_schedule(self.policy),geometry=vars(self.geometry),
            vjp_row_tile=BOUNDED_REPLAY_ROW_TILE,gradient_word_assembly=row_tiled_gradient_assembly(self.policy),
            physical_vocabulary_plane_bytes=self.plane_bytes,physical_row_tile_bytes=self.tile_bytes,
            metadata_reserve_bytes=self.metadata_bytes,phase_bytes=self.phase_bytes,
            serial_private_MAX_not_SUM_bytes=self.private_bytes,
            full_HW_BF16_numerator_and_count_reductions_unchanged=True,
            short_geometry_not_assumed_four_planes=True,head_layout_and_norm_reserved_by_containing_ledger=True,
            actual_model_fit_or_numerical_lifecycle_acceptance=False)
        if self.policy==BATCHED_WORD_HANDOFF_POLICY:
            result.update(raw_rank3_logit_and_gradient_transport=True,
                cached_batch_reshape_mapping_bytes=0,
                no_post_publication_batch_reshape=True,
                previous_and_new_gradient_states_both_reserved=True)
        return result


def centered_head_loss_phases(workspace,*,retained_inputs,norm,head,terminal):
    """Actual separated scalar-head/LP/NLL/JOINT-adjoint phase estimates.

    Reported `_logits(...).detach()` abandons its autograd norm checkpoint;
    the JOINT head builds a fresh one only AFTER completed NLL. Completed
    scalar destinations are serial scratch, not three persistent banks.
    Keep the incoming public gradient through JOINT head/norm backward.
    """
    p=workspace.plane_bytes
    adjoint_head=head['weight_layout_copy_bytes']+head['hidden_layout_bytes']+3*p
    return dict(head_projection=retained_inputs+norm['saved_bytes']+
            max(head['private_bytes'],norm['serial_private_bytes'])+terminal,
        reported_logprob=retained_inputs+workspace.phase_bytes['reported_logprob']+terminal,
        causal_loss=retained_inputs+workspace.private_bytes+terminal,
        head_backward=retained_inputs+norm['saved_bytes']+
            max(adjoint_head,p+norm['serial_private_bytes'])+terminal)


def require_selected_centered_budget(memory,selection):
    from .execution_planner import HardwareCapabilities
    if (selection.public_loss_policy not in ROW_TILED_STORAGE_POLICIES
            or selection.resource_budget_contract!=RESOURCE_CONTRACT
            or memory.get('contract')!=memory_contract_for(selection.public_loss_policy)
            or memory.get('resource_budget_contract')!=RESOURCE_CONTRACT
            or memory.get('runtime_reserve_bytes')!=RUNTIME_RESERVE_BYTES
            or memory.get('public_device_guard_bytes')!=P150A_GUARDED_DRAM_BYTES
            or memory.get('legacy_default_budget_bytes')!=HardwareCapabilities().dram_bytes
            or memory.get('legacy_admission_relabelled') is not False
            or memory.get('public_device_guard_unchanged') is not True
            or memory.get('device_budget_unchanged') is not False
            or not memory_contract_valid(memory['estimated_device_bytes'],memory['budget_bytes'],legacy_upper_bound=P150A_GUARDED_DRAM_BYTES)
            or memory['budget_bytes']!=selection.budget_bytes):
        raise ValueError('selected centered loss needs its explicit complete-accounting unchanged public guard contract')


def require_bound_centered_replay_loss_memory(memory,binding):
    if memory is None or 'selected_public_centered_replay_loss_memory' not in memory:return
    if binding is None or binding.policy not in ROW_TILED_STORAGE_POLICIES or not binding.requires_reported_logit_handoff:
        raise RuntimeError('selected centered loss memory requires the actual bounded public handoff owner')
    from .dense_centered_compiled_replay import CenteredReplayDeviceEdges
    if not isinstance(binding.edges,CenteredReplayDeviceEdges):
        raise RuntimeError('centered loss memory cannot borrow another output/replay architecture')
    profile=binding.target;selection=profile.selection
    if (getattr(binding.engine,'centered_compiled_profile',None) is not profile
            or selection.physical_memory is not memory or binding.engine.packed.canonical is not selection.canonical
            or binding.head is not profile.head_edges.lm_head_weight
            or profile.head_edges.contract is not selection.output_contract or not binding.head_scalar_retirement):
        raise RuntimeError('centered loss memory changed its actual packed/head/scalar/profile authority')
    require_selected_centered_budget(memory,selection)
    policy=binding.policy
    if policy!=selection.public_loss_policy:
        raise RuntimeError('selected centered loss memory changed its actual selected replay policy')
    identity=binding.checkpoint_identity()
    if (identity['contract']!=policy or identity['loss_storage_schedule']!=row_tiled_replay_schedule(policy)
            or identity['head_replay_identity']['kind']!='centered_joint_head_replay'
            or identity.get('vjp_row_tile')!=BOUNDED_REPLAY_ROW_TILE
            or identity.get('gradient_word_assembly')!=row_tiled_gradient_assembly(policy)):
        raise RuntimeError('selected centered loss memory changed its actual execution schedule')
    selected=memory['selected_public_centered_replay_loss_memory']
    if (selected.get('policy')!=policy
            or selected.get('loss_storage_schedule')!=row_tiled_replay_schedule(policy)
            or selected.get('head_scalar_cache_lifetime')!='completed_each_scalar_primitive'
            or selected.get('reported_norm_saved_roots_overlap_NLL') is not False
            or selected.get('head_forward_and_JOINT_backward_are_separate') is not True
            or set(selected['physical_bucket_workspaces'])!=set(binding.geometries)
            or set(binding.geometries)!=set(selection.sequence_buckets)):
        raise RuntimeError('selected centered loss memory changed its physical buckets/policy')
    for sequence,geometry in binding.geometries.items():
        expected=CenteredReplayLossWorkspace(geometry,policy).provenance()
        row=memory['physical_bucket_engine_ledgers'][sequence]
        if policy==BATCHED_WORD_HANDOFF_POLICY:
            maps=row.get('selected_public_bounded_loss_cached_reshape_maps')
            if (not isinstance(maps,dict) or maps.get('cached_reshape_mapping_bytes')!=0
                    or maps.get('persistent_constant_reserve_bytes')!=0
                    or maps.get('reshape_mapping_workspaces')!=[]
                    or maps.get('actual_lifetime')!='no_batch_reshape_mapping_created_raw_rank3_words'
                    or maps.get('ordinary_prefix_mask_and_arange_NOT_executed') is not True):
                raise RuntimeError('raw batched centered loss needs its actual map-free transport ledger')
        if (selected['physical_bucket_workspaces'][sequence]!=expected
                or row.get('selected_public_bounded_loss_workspace')!=expected
                or row['public_loss_private_bytes']!=expected['serial_private_MAX_not_SUM_bytes']
                or row.get('retained_reported_joint_head_scalar_destinations_bytes')!=0
                or row.get('reported_final_norm_checkpoints_live_during_NLL')!=0
                or geometry.batch_size!=selection.batch_size or tuple(binding.head.shape)!=(geometry.vocabulary_size,selection.canonical.architecture.hidden_size)):
            raise RuntimeError('selected centered loss memory changed its actual head/geometry/reservation')
    binding.validate_idle()
    binding._selected_replay_memory=dict(contract=memory_contract_for(policy),policy=policy,
        physical_sequences=list(selection.sequence_buckets),
        source='actual_preupload_centered_packing_and_actual_installed_head_loss_owner')

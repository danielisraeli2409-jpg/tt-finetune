"""Complete physical reservation for the selected compact parallel engine.

Replace logical adapter/activation allowances with the actual packed update
authority, retained layer destinations/checkpoints, and causal head/loss owners.
Only attention scratch expires at layer boundaries. Private phases use MAX;
frozen state and persistent roots are counted once. No allocation or math changes.
"""
from .physical_memory_policy import (
    PARALLEL_AFFINE_STORAGE, allocator_driven_public_training, estimated_memory_rejected,
    planning_capacity_bytes, public_physical_memory_report,
)
import math
import os

import torch

from .causal_lm import CausalLMHostEdges
from .dense_compiled_parallel_replay import CONTRACT as NUMERICAL_CONTRACT
from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .dense_parallel_attention_memory import CONTRACT as ATTENTION_CONTRACT
from .packed_update_memory import dense_packed_update_workspace
from .public_logits_loss_memory import PublicLogitsLossWorkspace
from .module_cache_storage import COMPLETED, selected_module_cache_storage

CONTRACT = 'public_two_axis_parallel_complete_packed_layer_head_loss_lifetimes_v1'


def _bytes(shape, dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape), torch.int32 if dtype == torch.bool else dtype,
                                      bank_count=8, alignment_bytes=64)


def select_parallel_loss(loss, *, hidden_width, common_bytes, phases, saved_bytes, head_scratch_bytes,
                         planning_target_bytes):
    """Use the original bounded BF16 loss when the full public loss limits the plan."""
    from .public_bf16_nll_batched_memory import BatchedReplayLossWorkspace
    from .public_bf16_nll_storage import POLICY_ENV, PublicBF16NLLGeometry

    default_total = common_bytes + max(phases.values())
    if (not allocator_driven_public_training() or loss.batch_size < 2 or hidden_width % 32
            or os.environ.get(POLICY_ENV) not in (None, '')
            or default_total <= planning_capacity_bytes(
                planning_target_bytes, planning_domain=PARALLEL_AFFINE_STORAGE)):
        return phases, None
    bounded = BatchedReplayLossWorkspace(
        PublicBF16NLLGeometry(loss.batch_size, loss.sequence_length, loss.vocabulary_size), hidden_width)
    # Maintain the existing head replay allowance even if the loss uses less
    # space. It includes the two untouched final affine norm graphs.
    # The compact gradient survives decoder rematerialization. Keep a full
    # plane for that overlap and preserve the old conservative loss-phase
    # reservation for checkpoints until the new placement is measured.
    planned = dict(phases, causal_loss=saved_bytes + bounded.private_bytes + head_scratch_bytes,
                   replay=phases['replay'] + bounded.plane_bytes)
    if max(planned.values()) >= max(phases.values()):
        return phases, None
    return planned, bounded.provenance()


def plan_completed_parallel_layer_destinations(phases, *, common_bytes, layers, planning_target_bytes):
    """Account for the original completed-layer cache lifetime and all saved aliases."""
    if (not allocator_driven_public_training() or selected_module_cache_storage() != COMPLETED
            or common_bytes + max(phases.values()) <= planning_capacity_bytes(
                planning_target_bytes, planning_domain=PARALLEL_AFFINE_STORAGE)):
        return phases, common_bytes, None
    layer_bytes = [sum(row[key] for key in ('projection_destination_bytes', 'norm_destination_bytes',
                                           'residual_destination_bytes')) for row in layers]
    if len(layer_bytes) < 2:
        return phases, common_bytes, None
    active = max(layer_bytes)
    # Existing completed-layer barriers discard cache references. Keep the
    # largest active layer in addition to its private phase and leave all
    # forward/backward checkpoints, output tensors and frozen owners charged.
    return (dict(phases, replay=phases['replay'] + active, backward=phases['backward'] + active),
            common_bytes - sum(layer_bytes),
            dict(policy=COMPLETED, active_layer_destination_reserve_bytes=active,
                 prior_persistent_destination_reserve_bytes=sum(layer_bytes),
                 every_saved_checkpoint_alias_retained=True))


def _plan_parallel_storage(loss, *, hidden_width, common_bytes, phases, layers, saved_bytes,
                           head_scratch_bytes, planning_target_bytes):
    bounded_phases, bounded_loss = select_parallel_loss(loss, hidden_width=hidden_width,
        common_bytes=common_bytes, phases=phases, saved_bytes=saved_bytes,
        head_scratch_bytes=head_scratch_bytes, planning_target_bytes=planning_target_bytes)
    selected, common, completed = plan_completed_parallel_layer_destinations(
        bounded_phases, common_bytes=common_bytes, layers=layers, planning_target_bytes=planning_target_bytes)
    if bounded_loss is not None and completed is not None:
        # Keep ordinary loss if the same completed destinations already make
        # room for its full workspace. Retain all original saved aliases.
        ordinary, roots, ordinary_completion = plan_completed_parallel_layer_destinations(
            phases, common_bytes=common_bytes, layers=layers, planning_target_bytes=planning_target_bytes)
        if (ordinary_completion == completed
                and roots + max(ordinary.values()) <= planning_capacity_bytes(
                    planning_target_bytes, planning_domain=PARALLEL_AFFINE_STORAGE)):
            return ordinary, roots, None, completed
    return selected, common, bounded_loss, completed


def admit_parallel_training_memory(canonical, selection, *, packed, plan, attention_memory,
                                   host_edges, budget_bytes=None):
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes = HardwareCapabilities().dram_bytes
    d = canonical.architecture
    batch, sequence = packed.shape.batch_size, packed.shape.sequence_length
    sequence_geometry = plan.sequence_geometry
    if (type(budget_bytes) is not int or budget_bytes <= 0 or packed.canonical is not canonical
            or selection.contract != NUMERICAL_CONTRACT or selection.attention_memory_policy is None
            or type(batch) is not int or batch <= 0 or plan.batch_size != batch or selection.batch_size != batch
            or selection.physical_sequence_buckets != (sequence,) or sequence_geometry.physical_sequence_length != sequence
            or type(sequence) is not int or sequence <= 0 or sequence % 32
            or plan.architecture.semantic_fingerprint != d.semantic_fingerprint or d.dtype != 'bfloat16'
            or d.block_norm_placement != 'parallel_pre_norm' or d.norm_kind != 'layer_norm'
            or d.mlp_kind != 'ordinary' or d.mlp_activation != 'gelu' or canonical.global_projections
            or attention_memory.get('contract') != ATTENTION_CONTRACT
            or attention_memory.get('physical_batch_size') != batch
            or attention_memory.get('physical_sequence_buckets') != [sequence]):
        raise ValueError('complete parallel memory requires its actual selected packed B/S/owner geometry')
    logical = sum(value.numel() for value in canonical.logical_state().values())
    logical_credit, hidden_credit = 12 * logical, plan.hidden_checkpoint_baseline_bytes
    frozen = plan.estimated_device_bytes - logical_credit - hidden_credit
    if logical != plan.lora_parameter_count or frozen != 2 * plan.estimated_base_parameter_count or frozen <= 0:
        raise ValueError('complete parallel memory cannot replace an unidentified architectural baseline')
    output = getattr(host_edges, 'output_edges', host_edges)
    if (type(output) is not CausalLMHostEdges or output.final_norm_kind != 'layer_norm'
            or output.final_norm_bias is None
            or tuple(output.lm_head_weight.shape) != (d.vocabulary_size, d.hidden_size)
            or output.lm_head_weight.dtype != torch.bfloat16
            or tuple(output.lm_head_weight_t.shape) != (d.hidden_size, d.vocabulary_size)
            or output.lm_head_weight_t.dtype != torch.bfloat16):
        raise ValueError('complete parallel memory needs its actual frozen BF16 causal head')
    workspaces = attention_memory['attention_workspaces'][sequence]
    if len(workspaces) != len(canonical.layers) or not workspaces:
        raise ValueError('complete parallel memory needs every actual layer attention workspace')
    rows = batch * sequence
    retained = saved = frozen_position = 0
    projection_private = norm_private = attention_private = activation_private = 0
    layers = []
    safety = attention_memory['attention_reserve_safety_factor']
    for index, (layer, workspace) in enumerate(zip(canonical.layers, workspaces, strict=True)):
        actual = d.for_layer(index)
        roles = {p.role: p for p in layer.projections}
        if (set(roles) != {'qkv', 'o', 'mlp_up', 'mlp_down'} or actual.attention_heads != actual.kv_heads
                or actual.mlp_activation != 'gelu' or layer.query_norm is not None or layer.key_norm is not None
                or any(n is None or n.kind != 'layer_norm' or n.native_caller is not None
                       or n.weight is None or n.bias is None for n in (layer.input_norm, layer.post_norm))
                or layer.input_norm.path == layer.post_norm.path
                or (workspace['physical_batch_size'], workspace['physical_sequence'], workspace['heads'],
                    workspace['logical_head_dimension']) != (batch, sequence, actual.attention_heads, actual.head_dimension)):
            raise ValueError('complete parallel memory cannot borrow another numerical layer owner')
        cache = checkpoint = 0
        for projection in layer.projections:
            out, inp = projection.weight_out_in.shape
            rank = (projection.logical_rank + 31) // 32 * 32
            cache += sum(_bytes(shape) for shape in ((rows, out), (rows, rank), (rows, inp),
                         projection.lora_a.shape, projection.lora_b.shape))
            checkpoint += _bytes((rows, rank)) + _bytes((rows, inp))
            projection_private = max(projection_private, _bytes((rows, 6 * inp + 6 * out + 3 * rank))
                                     + _bytes(projection.lora_a.shape) + _bytes(projection.lora_b.shape))
        h, h32, stats = _bytes((rows, actual.hidden_size)), _bytes((rows, actual.hidden_size), torch.float32), _bytes((rows, 1), torch.float32)
        intermediate = roles['mlp_up'].weight_out_in.shape[0]
        # Ordinary erf GELU saves its BF16 source, with no gelu_new tanh state.
        activation_saved = _bytes((rows, intermediate))
        activation_private = max(activation_private, 8 * _bytes((rows, intermediate), torch.float32))
        norm_cache, norm_saved, residual_cache = 4 * h32, 2 * (h32 + stats), 5 * h
        norm_private = max(norm_private, 16 * h32 + 8 * stats)
        # The shared O/down adjoint owns one BF16 concatenation and its output.
        width = roles['o'].weight_out_in.shape[1] + roles['mlp_down'].weight_out_in.shape[1]
        width += roles['o'].logical_rank + roles['mlp_down'].logical_rank
        projection_private = max(projection_private, _bytes((actual.hidden_size, width)) + _bytes((rows, width)))
        attention_saved = math.ceil(safety * workspace['active_checkpoint_reserve_bytes'])
        attention_private = max(attention_private, math.ceil(safety * (
            workspace['persistent_destination_reserve_bytes'] + workspace['serial_conversion_MAX_not_SUM_bytes'])))
        frozen_position += math.ceil(safety * workspace['bucket_private_frozen_position_reserve_bytes'])
        retained += cache + norm_cache + residual_cache
        saved += checkpoint + norm_saved + activation_saved + attention_saved
        layers.append(dict(layer=index, projection_destination_bytes=cache, projection_checkpoint_bytes=checkpoint,
            norm_destination_bytes=norm_cache, norm_checkpoint_bytes=norm_saved, residual_destination_bytes=residual_cache,
            GELU_erf_BF16_checkpoint_bytes=activation_saved, attention_checkpoint_reserve_bytes=attention_saved,
            attention_destination_lifetime='until_completed_enclosing_layer_boundary', attention_tile=[32, 32]))
    h, h32, stats = _bytes((rows, d.hidden_size)), _bytes((rows, d.hidden_size), torch.float32), _bytes((rows, 1), torch.float32)
    edge_cache, edge_saved = 2 * h32, 2 * (h32 + stats) + h32 + 2 * h
    loss = PublicLogitsLossWorkspace(batch, sequence, d.vocabulary_size)
    linear_head = 16 * rows * d.hidden_size + 16 * rows
    loss_private = loss.provenance()['private_loss_plane_reserve_bytes'] + linear_head
    head_private = _bytes(output.lm_head_weight.shape) + 2 * loss.plane_bytes + linear_head
    update = dense_packed_update_workspace(packed).provenance()
    refreshed = sum(_bytes(region.physical_shape) for region in packed.regions)
    saved += edge_saved
    serial = max(projection_private, norm_private, attention_private, activation_private)
    phases = dict(replay=saved + serial, causal_loss=saved + loss_private,
                  head_projection=saved + head_private, backward=saved + serial + update['raw_gradient_bytes'],
                  packed_update=update['raw_gradient_bytes'] + update['serial_private_MAX_not_SUM_bytes'])
    transposed_head = _bytes(output.lm_head_weight_t.shape)
    common = (frozen + transposed_head + update['persistent_buffer_reserve_bytes'] + refreshed
              + retained + edge_cache + frozen_position + loss.persistent_bytes)
    default_total = common + max(phases.values())
    phases, common, bounded_loss, completed_layer_cache = _plan_parallel_storage(
        loss, hidden_width=d.hidden_size, common_bytes=common, phases=phases, layers=layers,
        saved_bytes=saved, head_scratch_bytes=linear_head, planning_target_bytes=budget_bytes)
    loss_private = phases['causal_loss'] - saved
    total = common + max(phases.values())
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: complete parallel physical owner estimate exceeds budget; NOT measured hardware capacity')
    result = dict(attention_memory, engine_memory_contract=CONTRACT, complete_public_engine_reservation=True,
        attention_only_estimated_device_bytes=attention_memory['estimated_device_bytes'], estimated_device_bytes=total,
        budget_bytes=budget_bytes, unchanged_frozen_baseline_bytes=frozen,
        logical_adapter_baseline_replaced_bytes=logical_credit, six_hidden_baseline_replaced_bytes=hidden_credit,
        explicit_transposed_head_reserve_bytes=transposed_head, transposed_head_alias_credit_bytes=0,
        packed_update_workspace=update, refreshed_adapter_matrix_reserve_bytes=refreshed,
        layer_workspaces=layers, persistent_layer_destination_bytes=retained if completed_layer_cache is None else 0,
        all_layer_checkpoint_reserve_bytes=saved, global_final_norm_destination_bytes=edge_cache,
        global_final_norm_checkpoint_bytes=edge_saved, bucket_frozen_position_reserve_bytes=frozen_position,
        public_loss_workspace=loss.provenance(), public_loss_private_bytes=loss_private,
        serial_private_workspace_bytes=dict(projection=projection_private, norm=norm_private,
            attention=attention_private, activation=activation_private, head=head_private, loss=loss_private),
        common_persistent_bytes=common, phase_bytes=phases, serial_active_phase_MAX_not_SUM_bytes=max(phases.values()),
        attention_safety_factor_unchanged=safety, legacy_affine_allowance_NOT_added_again=True,
        base_and_budget_unchanged=False, non_attention_affine_reserve_preserved=False,
        removed_from_original_dense_baseline_bytes=logical_credit + hidden_credit,
        device_budget_unchanged=True,
        numerical_programs_and_lifetimes_UNCHANGED=bounded_loss is None and completed_layer_cache is None,
        estimate_NOT_measured_capacity=True, independent_full_engine_physical_peak='UNKNOWN', numerical_or_lifecycle_accepted=False)
    report = public_physical_memory_report() or {}
    if report.get('allocator_planning_domain') == PARALLEL_AFFINE_STORAGE:
        result['observed_source_planning_capacity_bytes'] = planning_capacity_bytes(
            budget_bytes, planning_domain=PARALLEL_AFFINE_STORAGE)
    if bounded_loss is not None:
        result.update(selected_parallel_public_loss=bounded_loss,
                      unmodified_public_logit_plan_estimated_bytes=default_total,
                      decoder_replay_logit_gradient_reserve_bytes=loss.plane_bytes,
                      original_public_loss_persistent_reserve_retained=True)
    if completed_layer_cache is not None:
        result['completed_layer_destination_cache'] = completed_layer_cache
    if sequence_geometry.padding:
        result['logical_physical_sequence'] = sequence_geometry.to_dict()
    return result

"""Owned memory for public two-axis sequential affine replay, before upload.

Legacy low-level full-matrix admission and every numerical program stay intact.
This ledger represents the actual public native-loop owner: its destination
caches persist for ALL layers (there is no boundary release capability), whereas
loss/projection/norm/update private phases are serial. Returned checkpoints and
DPS seeds receive no unproven alias credit. Estimates are not measured peaks.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import os

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes
from .packed_update_memory import dense_packed_update_workspace
from .public_logits_loss_memory import PublicLogitsLossWorkspace

CONTRACT = 'public_two_axis_affine_owned_lifetimes_cached_reshape_memory_v1'
NUMERICAL_CONTRACT = 'architecture_safe_compiled_tt_affine_pre_norm_replay'


def _bytes(shape, dtype=torch.bfloat16):
    return tiled_interleaved_dram_bytes(tuple(shape), dtype, bank_count=8, alignment_bytes=64)


def public_compact_affine_requested(selection):
    from .public_attention_memory_policy import public_attention_memory_report, TWO_AXIS_POLICY
    if selection.contract != NUMERICAL_CONTRACT or public_attention_memory_report() is None:
        return False
    if os.environ.get('TT_FINETUNE_COMPILED_EAGER_MEMORY_POLICY') != TWO_AXIS_POLICY:
        raise ValueError('compact affine admission requires the actual scoped native-loop attention owner')
    return True


def admit_compact_affine_memory(canonical, selection, *, packed, plan, budget_bytes=None):
    if not public_compact_affine_requested(selection):
        return None
    if len(selection.physical_sequence_buckets) > 1:
        return _admit_cached_affine_geometries(canonical,selection,packed=packed,plan=plan,budget_bytes=budget_bytes)
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes = HardwareCapabilities().dram_bytes
    batch, sequence = packed.shape.batch_size, packed.shape.sequence_length
    sequence_geometry = plan.sequence_geometry
    if (type(budget_bytes) is not int or budget_bytes <= 0 or packed.canonical is not canonical
            or type(batch) is not int or batch <= 0 or selection.batch_size != batch or plan.batch_size != batch
            or selection.physical_sequence_buckets != (sequence,) or sequence % 32
            or sequence_geometry.physical_sequence_length != sequence or plan.architecture.dtype != 'bfloat16'
            or canonical.architecture.block_norm_placement != 'sequential_pre_norm'
            or canonical.architecture.norm_kind != 'layer_norm'
            or canonical.architecture.mlp_kind != 'ordinary'
            or canonical.architecture.mlp_activation != 'gelu_new'
            or canonical.global_projections):
        raise ValueError('compact affine admission requires matching actual BF16 sequential packed/plan geometry')
    logical = sum(v.numel() for v in canonical.logical_state().values())
    if logical != plan.lora_parameter_count:
        raise ValueError('compact affine cannot replace an unidentified architectural adapter baseline')
    logical_credit = 12*logical
    # The architectural baseline is logical B*S. Replace that exact baseline;
    # all actual buffers below use the packed physical bucket instead.
    hidden_credit = plan.hidden_checkpoint_baseline_bytes
    frozen = plan.estimated_device_bytes - logical_credit - hidden_credit
    if frozen != 2*plan.estimated_base_parameter_count or frozen <= 0:
        raise ValueError('compact affine cannot replace an unidentified baseline memory term')
    update = dense_packed_update_workspace(packed).provenance()
    rows = batch*sequence
    retained = saved = 0
    projection_private = norm_private = attention_private = 0
    layers = []
    for index, layer in enumerate(canonical.layers):
        d = canonical.architecture.for_layer(index)
        if (d.attention_heads != d.kv_heads or d.head_dimension % 32 or d.rope.uses_rope
                or {p.role for p in layer.projections} != {'q','k','v','o','mlp_up','mlp_down'}
                or layer.query_norm is not None or layer.key_norm is not None
                or any(n is None or n.kind != 'layer_norm' or n.native_caller is not None
                    or n.weight is None or n.bias is None for n in (layer.input_norm, layer.post_norm))):
            raise ValueError('compact affine layer differs from its actual selected numerical owner')
        projection_cache = projection_saved = 0
        for p in layer.projections:
            out, inp = p.weight_out_in.shape
            rank = (p.logical_rank+31)//32*32
            projection_cache += sum(_bytes(s) for s in ((rows,out), (rows,rank), (rows,inp),
                tuple(p.lora_a.shape), tuple(p.lora_b.shape)))
            projection_saved += _bytes((rows,rank))
            projection_private = max(projection_private, _bytes((rows,6*inp+6*out+3*rank))
                + _bytes(p.lora_a.shape)+_bytes(p.lora_b.shape))
        h = _bytes((rows,d.hidden_size))
        h32 = _bytes((rows,d.hidden_size),torch.float32)
        norm_stats = _bytes((rows,1),torch.float32)
        # Q/K/V share ONE normalized source object; O, MLP-up and MLP-down
        # have distinct caller sources. GELU keeps its BF16 source and tanh.
        projection_saved += 3*h + _bytes((rows,d.intermediate_size))
        activation_saved = 2*_bytes((rows,d.intermediate_size))
        norm_cache = 4*h32  # source/gradient widening destinations, two norms
        norm_saved = 2*(h32+norm_stats)
        # DenseBlockContract validates two output-tree additions and one
        # sequential MLP-source addition. Affine backward adds two more.
        residual_cache = 5*h
        vector = _bytes((batch*d.attention_heads*sequence,d.head_dimension))
        vector32 = _bytes((batch*d.attention_heads*sequence,d.head_dimension),torch.float32)
        statistics = _bytes((batch*d.attention_heads*sequence,32),torch.float32)
        attention_cache = 4*vector+3*statistics
        attention_saved = 2*vector32+vector+2*statistics
        attention_private = max(attention_private, 4*vector32+4*vector+2*statistics)
        # Same conservative linear norm/top-gradient allowance as replay;
        # no sum of mutually exclusive compiler-private phases.
        norm_private = max(norm_private,16*h32+8*norm_stats)
        cache = projection_cache+norm_cache+residual_cache+attention_cache
        checkpoint = projection_saved+activation_saved+norm_saved+attention_saved
        retained += cache
        saved += checkpoint
        layers.append(dict(layer=index,projection_destination_bytes=projection_cache,
            projection_checkpoint_bytes=projection_saved,GELU_BF16_saved_bytes=activation_saved,
            norm_destination_bytes=norm_cache,norm_checkpoint_bytes=norm_saved,
            residual_destination_bytes=residual_cache,attention_destination_bytes=attention_cache,
            attention_checkpoint_bytes=attention_saved,attention_tile=[32,32],
            attention_destination_cache_lifetime='all_layers_until_engine_retirement',
            no_checkpoint_DPS_alias_credit=True))
    if not layers:
        raise ValueError('compact affine admission requires actual layers')
    loss = PublicLogitsLossWorkspace(batch,sequence,canonical.architecture.vocabulary_size)
    loss_private = 7*loss.plane_bytes+16*rows*canonical.architecture.hidden_size+16*rows
    phases = dict(replay=saved+max(projection_private,norm_private,attention_private),
        causal_loss=saved+loss_private,
        backward=saved+max(projection_private,norm_private,attention_private)+update['raw_gradient_bytes'],
        packed_update=update['raw_gradient_bytes']+update['serial_private_MAX_not_SUM_bytes'])
    refreshed = sum(_bytes(r.physical_shape) for r in packed.regions)
    common = frozen+update['persistent_buffer_reserve_bytes']+refreshed+retained+loss.persistent_bytes
    total = common+max(phases.values())
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: compact affine physical owner estimate exceeds budget; NOT measured hardware capacity')
    result = dict(contract=CONTRACT,physical_batch_size=batch,physical_sequence_buckets=[sequence],
        estimated_device_bytes=total,budget_bytes=budget_bytes,logical_adapter_baseline_replaced_bytes=logical_credit,
        six_hidden_baseline_replaced_bytes=hidden_credit,unchanged_frozen_baseline_bytes=frozen,
        packed_update_workspace=update,refreshed_adapter_matrix_reserve_bytes=refreshed,
        layer_workspaces=layers,persistent_layer_destination_bytes=retained,
        all_layer_checkpoint_reserve_bytes=saved,public_loss_cached_workspaces=loss.provenance(),
        serial_projection_private_bytes=projection_private,serial_norm_private_bytes=norm_private,
        serial_attention_conversion_bytes=attention_private,public_loss_private_bytes=loss_private,
        common_persistent_bytes=common,phase_bytes=phases,serial_active_phase_MAX_not_SUM_bytes=max(phases.values()),
        quadratic_attention_storage_bytes=0,total_memory_NOT_sequence_bounded=False,
        legacy_probability_workspace_is_reference_geometry_NOT_physical_reservation=True,
        device_budget_unchanged=True,numerical_programs_and_lifetimes_UNCHANGED=True,
        estimate_NOT_measured_capacity=True,independent_full_engine_physical_peak='UNKNOWN',
        numerical_or_lifecycle_accepted=False)
    if sequence_geometry.padding:
        result['logical_physical_sequence'] = sequence_geometry.to_dict()
    return result


def _admit_cached_affine_geometries(canonical,selection,*,packed,plan,budget_bytes):
    """Conservative complete-cache reservation, never an observed peak.

    Existing chains keep replay/parameter-generation aliases and destinations
    until engine retirement. Count every admitted B/S view independently,
    including saved graph roots; share only the proven frozen operand baseline.
    No new synchronization, retirement, aliasing or numerical operation.
    """
    from dataclasses import replace
    from .dense_buckets import dense_bucket_view
    from .dense_compiled_eager_attention import compiled_eager_sequence_matches
    buckets=selection.physical_sequence_buckets
    ceiling=plan.sequence_geometry
    batch=packed.shape.batch_size
    if (type(buckets)is not tuple or not buckets or tuple(sorted(set(buckets)))!=buckets
            or not all(compiled_eager_sequence_matches(sequence)for sequence in buckets)
            or max(buckets)!=ceiling.physical_sequence_length
            or packed.shape.sequence_length not in buckets or selection.batch_size!=batch
            or type(batch)is not int or batch<=0 or plan.batch_size!=batch
            or packed.canonical is not canonical):
        raise ValueError('compact affine cached admission requires matching actual BF16 sequential packed/plan geometry')
    if budget_bytes is None:
        from .execution_planner import HardwareCapabilities
        budget_bytes=HardwareCapabilities().dram_bytes
    logical_credit=12*sum(v.numel()for v in canonical.logical_state().values())
    hidden_credit=plan.hidden_checkpoint_baseline_bytes
    frozen=plan.estimated_device_bytes-logical_credit-hidden_credit
    members=[]
    for sequence in buckets:
        for actual_batch in range(1,batch+1):
            view=dense_bucket_view(packed,sequence_length=sequence,batch_size=actual_batch)
            member_plan=replace(plan,batch_size=actual_batch,sequence_length=sequence,
                estimated_device_bytes=frozen+logical_credit+12*actual_batch*sequence*plan.architecture.hidden_size)
            workspace=(0 if(actual_batch,sequence)==(1,128)else sum(
                12*actual_batch*canonical.architecture.for_layer(i).attention_heads*sequence**2
                for i in range(len(canonical.layers))))
            member_selection=replace(selection,physical_sequence_buckets=(sequence,),
                batch_size=actual_batch,probability_workspace_bytes=workspace)
            member=admit_compact_affine_memory(canonical,member_selection,packed=view,
                plan=member_plan,budget_bytes=budget_bytes)
            members.append(member)
    expected=sum(12*batch*canonical.architecture.for_layer(i).attention_heads*sequence**2
        for sequence in buckets for i in range(len(canonical.layers)))
    if selection.probability_workspace_bytes!=expected:
        raise ValueError('compiled affine workspace differs from actual physical layers')
    # Full per-member reserve also covers inactive cached old optimizer-state
    # views and replay graph roots. Deliberately do not assume safe retirement.
    common=sum(row['common_persistent_bytes']for row in members)-(len(members)-1)*frozen
    saved=sum(row['all_layer_checkpoint_reserve_bytes']for row in members)
    private=max(value-(0 if name=='packed_update'else row['all_layer_checkpoint_reserve_bytes'])
        for row in members for name,value in row['phase_bytes'].items())
    total=common+saved+private
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: compact affine cached physical owner estimate exceeds budget; NOT measured hardware capacity')
    return dict(contract=CONTRACT,physical_batch_size=batch,physical_sequence_buckets=list(buckets),
        estimated_device_bytes=total,budget_bytes=budget_bytes,
        unchanged_frozen_baseline_bytes=frozen,retained_geometry_workspaces=members,
        common_persistent_bytes=common,all_geometry_checkpoint_reserve_bytes=saved,
        serial_active_private_phase_MAX_not_SUM_bytes=private,
        physical_geometry_cache=[[row['physical_batch_size'],row['physical_sequence_buckets'][0]]for row in members],
        retained_geometry_cache_lifetime='until_engine_retirement',
        retained_inactive_replay_input_parameter_and_hidden_roots=True,
        all_possible_smaller_batch_views_reserved=True,
        conservative_complete_per_geometry_reserve_without_alias_credit=True,
        shared_frozen_baseline_counted_once=True,
        quadratic_attention_storage_bytes=0,total_memory_NOT_sequence_bounded=False,
        device_budget_unchanged=True,numerical_programs_and_lifetimes_UNCHANGED=True,
        estimate_NOT_measured_capacity=True,independent_full_engine_physical_peak='UNKNOWN',
        numerical_or_lifecycle_accepted=False,
        **(dict(logical_physical_sequence=ceiling.to_dict())if ceiling.padding else{}))

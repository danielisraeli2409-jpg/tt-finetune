"""Physical packed/layer/interleaved-position/FP32-head ownership, before upload.

The shared-affine eager contract differs from separate-norm Flash replay.
Count its actual GELU-new checkpoint and FP32 tables. Completed full layer
boundaries retire destination cache references; saved aliases remain owned.
One active layer's destinations overlap its private scratch. Serial
loss, backward and AdamW workspaces use MAX; no numerical owner is replaced.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import torch

from .dense_parallel_training_memory import _bytes
from .dense_promoted_loss_memory import PromotedLogitsLossWorkspace
from .packed_update_memory import dense_packed_update_workspace
from .dense_shared_affine_profile import SharedAffineSelection

CONTRACT='public_two_axis_shared_affine_complete_packed_position_head_loss_lifetimes_v1'


def admit_shared_affine_training_memory(canonical, selection, *, packed, plan, budget_bytes=None):
    from .public_training_memory_policy import (choose_shared_affine_training_storage,
        ordinal_storage_geometry)
    if not isinstance(selection,SharedAffineSelection):
        raise ValueError('shared affine resource admission requires its actual typed selection')
    budget = selection.budget_bytes if budget_bytes is None else budget_bytes
    geometry = ordinal_storage_geometry(canonical, (packed.shape.sequence_length,), packed.shape.batch_size)
    def evaluate(schedule):
        return _shared_affine_training_memory(canonical, selection, packed=packed, plan=plan,
            budget_bytes=budget, checkpoint_schedule=schedule)
    memory = choose_shared_affine_training_storage(owner_contract=CONTRACT, geometry=geometry,
        budget_bytes=budget, evaluate=evaluate)
    if estimated_memory_rejected(memory['estimated_device_bytes'],memory['budget_bytes']):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: complete shared-affine physical estimate exceeds budget; NOT measured hardware capacity')
    return memory


def _shared_affine_training_memory(canonical,selection,*,packed,plan,budget_bytes=None,
        checkpoint_schedule='expanded_v1'):
    if checkpoint_schedule not in ('expanded_v1', 'forward_inputs_v1'):
        raise ValueError('unknown shared-affine checkpoint schedule')
    if not isinstance(selection,SharedAffineSelection):
        raise ValueError('shared affine resource admission requires its actual typed selection')
    batch,sequence=packed.shape.batch_size,packed.shape.sequence_length
    sequence_geometry=plan.sequence_geometry
    selection.validate(canonical,sequence,batch_size=batch)
    if budget_bytes is None:budget_bytes=selection.budget_bytes
    if (type(budget_bytes) is not int or budget_bytes<=0 or packed.canonical is not canonical
            or plan.batch_size!=batch or sequence_geometry.physical_sequence_length!=sequence
            or plan.architecture.semantic_fingerprint!=canonical.architecture.semantic_fingerprint):
        raise ValueError('shared affine resources require actual matching packing/plan/geometry')
    d=canonical.architecture;rows=batch*sequence
    logical=sum(value.numel() for value in canonical.logical_state().values())
    logical_credit, hidden_credit = 12 * logical, plan.hidden_checkpoint_baseline_bytes
    frozen=plan.estimated_device_bytes-logical_credit-hidden_credit
    if logical!=plan.lora_parameter_count or frozen!=2*plan.estimated_base_parameter_count or frozen<=0:
        raise ValueError('shared affine resources cannot replace an unidentified architectural baseline')
    active_cache=saved=position_frozen=0;private=0;layers=[]
    for index,layer in enumerate(canonical.layers):
        actual=d.for_layer(index);roles={p.role:p for p in layer.projections}
        if (set(roles)!={'qkv','o','mlp_up','mlp_down'} or layer.post_norm is not None
                or layer.input_norm is None or layer.input_norm.kind!='layer_norm'
                or actual.mlp_activation!='gelu_new' or actual.attention_heads!=actual.kv_heads):
            raise ValueError('shared affine resources cannot borrow another layer owner')
        cache=checkpoint=0
        for p in layer.projections:
            out,inp=p.weight_out_in.shape;rank=(p.logical_rank+31)//32*32
            cache+=sum(_bytes(shape) for shape in ((rows,out),(rows,rank),(rows,inp),p.lora_a.shape,p.lora_b.shape))
            checkpoint+=_bytes((rows,rank))+_bytes((rows,inp))
            private=max(private,_bytes((rows,6*inp+6*out+3*rank))+_bytes(p.lora_a.shape)+_bytes(p.lora_b.shape))
        h=_bytes((rows,actual.hidden_size));h32=_bytes((rows,actual.hidden_size),torch.float32)
        stats=_bytes((rows,1),torch.float32);intermediate=roles['mlp_up'].weight_out_in.shape[0]
        activation=2*_bytes((rows,intermediate))
        norm_cache,norm_saved,residual_cache=2*h32,h32+stats,5*h
        physical=(actual.head_dimension+31)//32*32
        vector_shape=(batch*actual.attention_heads*sequence,physical)
        vector,vector32=_bytes(vector_shape),_bytes(vector_shape,torch.float32)
        statistic=_bytes((batch*actual.attention_heads*sequence,32),torch.float32)
        # Two forward permutations and eight inverse/product/slice destinations.
        position_cache=10*vector
        frozen_tables=2*_bytes((1,1,sequence,physical),torch.float32)+3*_bytes((1,1,1,physical),torch.bool)
        transport=0
        if physical!=actual.head_dimension:
            transport=8*_bytes((rows,actual.attention_heads*physical))
            transport+=4*_bytes((rows,actual.attention_heads*actual.head_dimension))
        # Q/K FP32, V BF16 and compact normalization; no score/probability matrix.
        attention_saved=2*vector32+vector+2*statistic
        attention_private=3*vector+2*vector32+5*statistic+8*vector32
        private=max(private,attention_private,16*h32+8*stats,8*_bytes((rows,intermediate),torch.float32))
        # Whole-tile split Q/K/V and joined gradient are separate DPS cache
        # roots until the enclosing layer completes. CB is L1, not DRAM.
        # Keep both explicit linear buffers; do not add an S*S workspace or
        # infer that a measured peak grants unconditional capacity support.
        word_transport=(2*_bytes((rows,roles['qkv'].weight_out_in.shape[0]))
            if actual.head_dimension%32==0 else 0)
        layer_cache=cache+norm_cache+residual_cache+position_cache+transport+word_transport
        active_cache=max(active_cache,layer_cache)
        saved+=checkpoint+norm_saved+activation+attention_saved
        position_frozen+=frozen_tables
        layers.append(dict(layer=index,projection_destination_bytes=cache,projection_checkpoint_bytes=checkpoint,
            norm_destination_bytes=norm_cache,norm_checkpoint_bytes=norm_saved,residual_destination_bytes=residual_cache,
            GELU_new_source_and_tanh_checkpoint_bytes=activation,position_destination_bytes=position_cache,
            position_frozen_bytes=frozen_tables,physical_head_transport_bytes=transport,
            fused_qkv_word_destination_bytes=word_transport,
            fused_qkv_word_internal_DRAM_bytes=0,
            fused_qkv_word_CB_bytes_per_core=4096 if word_transport else 0,
            serial_active_layer_destination_bytes=layer_cache,
            destination_cache_lifetime='until_completed_enclosing_layer_boundary',
            saved_checkpoint_aliases_retained_after_cache_release=True,
            attention_checkpoint_bytes=attention_saved,attention_serial_private_bytes=attention_private,
            physical_batch_size=batch,physical_sequence=sequence,logical_head_dimension=actual.head_dimension,
            physical_head_dimension=physical,attention_tile=[32,32],score_probability_matrix_DRAM_bytes=0))
    h32=_bytes((rows,d.hidden_size),torch.float32);stats=_bytes((rows,1),torch.float32)
    edge_cache,edge_saved=2*h32,2*(h32+stats)+h32
    loss=PromotedLogitsLossWorkspace(batch,sequence,canonical.lm_head_weight.shape[0])
    loss_phases=loss.phase_reserves(d.hidden_size)
    update=dense_packed_update_workspace(packed).provenance()
    refreshed=sum(_bytes(region.physical_shape) for region in packed.regions)
    saved+=edge_saved
    expanded_saved=saved
    active_saved=loss_saved=saved
    if checkpoint_schedule=='forward_inputs_v1':
        input_leases=sum(_bytes((rows,d.for_layer(i).hidden_size)) for i in range(len(canonical.layers)))
        local_checkpoint=max(row['projection_checkpoint_bytes']+row['norm_checkpoint_bytes']
            +row['GELU_new_source_and_tanh_checkpoint_bytes']+row['attention_checkpoint_bytes'] for row in layers)
        loss_saved=input_leases+edge_saved
        active_saved=loss_saved+local_checkpoint
        saved=active_saved
    phases=dict(forward=active_saved+active_cache+private,causal_loss=loss_saved+loss_phases['causal_loss'],
        head_projection=loss_saved+loss_phases['head_projection']+h32,backward=active_saved+active_cache+private+update['raw_gradient_bytes'],
        packed_update=update['raw_gradient_bytes']+update['serial_private_MAX_not_SUM_bytes'])
    transpose=_bytes(tuple(reversed(canonical.lm_head_weight.shape)))
    common=frozen+transpose+update['persistent_buffer_reserve_bytes']+refreshed+edge_cache+position_frozen+loss.persistent_bytes
    training_peak=common+max(phases.values())
    # DenseTrainingEngine prepares its packed update layout before the lazy
    # chain's training weights/heads are materialized by execution. The old
    # roots and atomic staging replacements are a real independent peak.
    # Keep full persistent template reserves; do not add mutually exclusive
    # frozen-model/training phases to this initialization component.
    staging=update['initial_device_layout_staging']
    total=max(training_peak,staging['peak_device_bytes'])
    result=dict(engine_memory_contract=CONTRACT,physical_batch_size=batch,physical_sequence_buckets=[sequence],
        complete_public_engine_reservation=True,estimated_device_bytes=total,budget_bytes=budget_bytes,
        unchanged_frozen_baseline_bytes=frozen,logical_adapter_baseline_replaced_bytes=logical_credit,
        six_hidden_baseline_replaced_bytes=hidden_credit,packed_update_workspace=update,
        explicit_transposed_head_reserve_bytes=transpose,refreshed_adapter_matrix_reserve_bytes=refreshed,
        persistent_layer_destination_bytes=0,serial_active_layer_destination_MAX_bytes=active_cache,
        all_layer_checkpoint_reserve_bytes=saved,
        global_final_norm_destination_bytes=edge_cache,global_final_norm_checkpoint_bytes=edge_saved,
        possible_unrounded_head_caller_active_phase_bytes=h32,
        head_caller_reserve='one active FP32 B*S*H affine caller; no FP32 vocabulary weight copy',
        frozen_position_reserve_bytes=position_frozen,layer_workspaces=layers,public_loss_workspace=loss.provenance(),
        common_persistent_bytes=common,phase_bytes=phases,serial_active_phase_MAX_not_SUM_bytes=max(phases.values()),
        complete_phase_peak_bytes=dict(native_training=training_peak,
            initial_update_layout_staging=staging['peak_device_bytes']),
        initialization_and_training_phase_MAX_not_SUM=True,
        initial_update_layout_staging=staging,
        legacy_affine_allowance_NOT_added_again=True,private_phases_MAX_not_SUM=True,
        attention_core_destination_cache_lifetime='until_completed_enclosing_layer_boundary',
        positional_destination_cache_lifetime='until_completed_enclosing_layer_boundary',
        checkpoint_bound_destination_lifetime=True,
        only_layer_cache_references_retired_after_existing_complete_boundary=True,
        quadratic_attention_storage_bytes=0,device_budget_unchanged=True,
        numerical_programs_and_lifetimes_UNCHANGED=False,numerical_programs_UNCHANGED=True,
        completed_checkpoint_rebind_and_saved_alias_ownership_UNCHANGED=True,
        estimate_NOT_measured_capacity=True,actual_complete_physical_peak='UNKNOWN',numerical_or_lifecycle_accepted=False)
    if checkpoint_schedule=='forward_inputs_v1':
        from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
        result.update(replay_checkpoint_schedule=FORWARD_INPUT_CHECKPOINT_SCHEDULE,
            selected_shared_affine_checkpoint_storage=checkpoint_schedule,
            all_layer_expanded_checkpoints_retained=False,
            legacy_all_layer_checkpoint_bytes_NOT_simultaneously_reserved=expanded_saved,
            original_forward_input_checkpoint_bytes=input_leases,
            serial_expanded_checkpoint_MAX_bytes=local_checkpoint,
            loss_phase_expanded_decoder_checkpoint_bytes=0,
            original_forward_output_NOT_replaced=True,
            complete_original_forward_inputs_and_one_active_local_checkpoint_reserved=True,
            numerical_programs_and_all_loss_planes_maps_UNCHANGED=True,
            completed_checkpoint_rebind_and_saved_alias_ownership_UNCHANGED=False)
    if sequence_geometry.padding:
        result['logical_physical_sequence']=sequence_geometry.to_dict()
    return result

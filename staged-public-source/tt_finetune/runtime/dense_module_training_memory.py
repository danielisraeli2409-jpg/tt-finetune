"""Physical reservation for single-bucket fused/module-QK native training.

The architectural estimate accounts for logical adapters, not the packed
clip/AdamW templates, immutable outputs and serial private clones. Replace it
with the actual packing and owner geometry before upload. No math, allocation,
cache lifetime, precision option or device budget is changed here.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import torch

from .dense_parallel_training_memory import _bytes
from .packed_update_memory import dense_packed_update_workspace
from .public_logits_loss_memory import PublicLogitsLossWorkspace
from .module_cache_storage import selected_module_cache_storage,COMPLETED,CONTRACT as CACHE_CONTRACT

CONTRACT='public_two_axis_module_complete_packed_position_head_loss_lifetimes_v1'


def _frozen_tensor_bytes(value):
    shape=tuple(value.shape)
    if len(shape)==1:shape=(1,shape[0])
    return _bytes(shape,value.dtype)


def admit_module_training_memory(canonical,*,packed,plan,buckets,budget_bytes=None):
    from .dense_module_qk_rms_layer import is_module_qk_rms_state
    from .execution_planner import HardwareCapabilities
    if budget_bytes is None:budget_bytes=HardwareCapabilities().dram_bytes
    batch,sequence=packed.shape.batch_size,packed.shape.sequence_length
    d=canonical.architecture
    if (type(budget_bytes) is not int or budget_bytes<=0 or packed.canonical is not canonical
            or not is_module_qk_rms_state(canonical) or canonical.global_projections
            or plan.batch_size!=batch or plan.architecture.semantic_fingerprint!=d.semantic_fingerprint
            or type(sequence) is not int or sequence<=0 or sequence%32
            or sequence>plan.sequence_geometry.physical_sequence_length
            or set(buckets)!=set(range(len(canonical.layers)))):
        raise ValueError('module memory requires its actual single packed physical bucket and semantics')
    rows=batch*sequence
    cache_storage=selected_module_cache_storage()
    retire_cache=cache_storage==COMPLETED
    if retire_cache:
        from .dense_two_axis_module_attention import module_attention_memory_owner_class,DenseTwoAxisModuleAttention
        from .dense_compiled_module_position import CompiledModuleChunkPositionContract
        if module_attention_memory_owner_class() is not DenseTwoAxisModuleAttention:
            raise ValueError('module cache lifetime requires the actual bounded module owner')
    # Native input/head/projection owners may create distinct device constants
    # even when the CPU checkpoint ties storage. No unproven device alias credit.
    frozen=_frozen_tensor_bytes(canonical.embedding_weight)+_frozen_tensor_bytes(canonical.lm_head_weight)
    frozen+=_bytes(tuple(reversed(canonical.lm_head_weight.shape)))
    for norm in (canonical.final_norm,):
        if norm is not None:
            frozen+=sum(_frozen_tensor_bytes(value) for value in (norm.weight,norm.bias) if value is not None)
    retained=saved=position_frozen=0;private=0;layers=[]
    active_cache=retired_cache_sum=0
    for index,layer in enumerate(canonical.layers):
        actual=d.for_layer(index);roles={p.role:p for p in layer.projections}
        cosine,sine,bucket=buckets[index];observation=bucket.observation
        if retire_cache and not isinstance(observation.position,CompiledModuleChunkPositionContract):
            raise ValueError('module cache lifetime requires its actual compiled position bucket')
        if (set(roles)!={'qkv','o','gate_up','down'} or actual.head_dimension%32
                or actual.attention_heads%actual.kv_heads or observation.tokens!=sequence
                or observation.batch_size!=batch or observation.sdpa_enable_gqa
                or observation.gqa_mode not in ('mha','repeat_kv')
                or (observation.fused_layout.query_heads,observation.fused_layout.kv_heads,
                    observation.fused_layout.head_dimension)!=(actual.attention_heads,actual.kv_heads,actual.head_dimension)):
            raise ValueError('module memory cannot borrow a different projection/attention bucket')
        for projection in layer.projections:
            frozen+=_frozen_tensor_bytes(projection.weight_out_in)
            if projection.bias is not None:frozen+=_frozen_tensor_bytes(projection.bias)
        for norm in (layer.input_norm,layer.post_norm,layer.query_norm,layer.key_norm):
            if norm is not None:
                frozen+=sum(_frozen_tensor_bytes(value) for value in (norm.weight,norm.bias) if value is not None)
        cache=checkpoint=0
        for projection in layer.projections:
            out,inp=projection.weight_out_in.shape;rank=(projection.logical_rank+31)//32*32
            cache+=sum(_bytes(shape) for shape in ((rows,out),(rows,rank),(rows,inp),
                projection.lora_a.shape,projection.lora_b.shape))
            checkpoint+=_bytes((rows,rank))+_bytes((rows,inp))
            private=max(private,_bytes((rows,6*inp+6*out+3*rank))
                +_bytes(projection.lora_a.shape)+_bytes(projection.lora_b.shape))
        h=_bytes((rows,actual.hidden_size));h32=_bytes((rows,actual.hidden_size),torch.float32)
        stats=_bytes((rows,1),torch.float32);intermediate=roles['down'].weight_out_in.shape[1]
        if roles['gate_up'].weight_out_in.shape!=(2*intermediate,actual.hidden_size):
            raise ValueError('module memory requires its observed fused gate/up width')
        activation_cache=6*_bytes((rows,intermediate))  # halves, reported/replay products and pair adjoint
        activation_saved=2*_bytes((rows,intermediate))
        norm_cache,norm_saved,residual_cache=4*h32,2*(h+stats),5*h
        qshape=(batch*actual.attention_heads*sequence,actual.head_dimension)
        kshape=(batch*actual.kv_heads*sequence,actual.head_dimension)
        q,q32=_bytes(qshape),_bytes(qshape,torch.float32)
        k,k32=_bytes(kshape),_bytes(kshape,torch.float32)
        statistic=_bytes((qshape[0],32),torch.float32)
        # Default caches remain on every layer. Only the actual opt-in module
        # owner can retire roots at the existing complete layer tensor join.
        attention_cache=q+4*q32+3*statistic+(2*k if actual.attention_heads!=actual.kv_heads else 0)
        attention_saved=q32+k32+k+2*statistic
        # Actual module permutation/adjoint destinations and per-head RMS state.
        position_cache=10*(q+k)+2*(q32+k32)
        position_saved=q+k+_bytes((qshape[0],1),torch.float32)+_bytes((kshape[0],1),torch.float32)
        tables=_bytes(cosine.shape,cosine.dtype)+_bytes(sine.shape,sine.dtype)
        position_frozen+=tables
        attention_private=8*q32+2*k32+5*statistic
        private=max(private,attention_private,16*h32+8*stats,
            8*_bytes((rows,intermediate),torch.float32))
        other_cache=activation_cache+norm_cache+residual_cache+attention_cache+position_cache
        if retire_cache:
            active_cache=max(active_cache,other_cache)
            retired_cache_sum+=other_cache
            # Keep ALL projection destination banks conservatively reserved.
            # Returned DA/DB gradients may remain live until final packing;
            # dropping a cache reference is not proof of that storage's death.
            retained+=cache
        else:
            retained+=cache+other_cache
        saved+=checkpoint+activation_saved+norm_saved+attention_saved+position_saved
        layers.append(dict(layer=index,physical_batch_size=batch,physical_sequence=sequence,
            query_heads=actual.attention_heads,kv_heads=actual.kv_heads,head_dimension=actual.head_dimension,
            projection_destinations_bytes=cache,projection_checkpoints_bytes=checkpoint,
            activation_destination_bytes=activation_cache,activation_checkpoint_bytes=activation_saved,
            norm_destination_bytes=norm_cache,norm_checkpoint_bytes=norm_saved,residual_destination_bytes=residual_cache,
            attention_destination_bytes=attention_cache,attention_checkpoint_bytes=attention_saved,
            position_destination_bytes=position_cache,position_checkpoint_bytes=position_saved,
            nonprojection_cache_bytes=other_cache,
            completed_layer_cache_retirement_selected=retire_cache,
            frozen_position_bytes=tables,attention_active_private_bytes=attention_private,
            attention_tile=[32,32],quadratic_attention_storage_bytes=0))
    update=dense_packed_update_workspace(packed).provenance()
    refreshed=sum(_bytes(region.physical_shape) for region in packed.regions)
    h32=_bytes((rows,d.hidden_size),torch.float32);stats=_bytes((rows,1),torch.float32)
    edge_cache,edge_saved=2*h32,2*(h32+stats)+h32
    saved+=edge_saved
    loss=PublicLogitsLossWorkspace(batch,sequence,canonical.lm_head_weight.shape[0])
    phases=dict(forward=saved+private+active_cache,causal_loss=saved+7*loss.plane_bytes+3*h32,
        backward=saved+private+active_cache+update['raw_gradient_bytes'],
        packed_update=update['raw_gradient_bytes']+update['serial_private_MAX_not_SUM_bytes'])
    common=frozen+position_frozen+update['persistent_buffer_reserve_bytes']+refreshed+retained+edge_cache+loss.persistent_bytes
    total=common+max(phases.values())
    if estimated_memory_rejected(total,budget_bytes):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: complete module physical estimate exceeds budget; NOT measured hardware capacity')
    return dict(engine_memory_contract=CACHE_CONTRACT if retire_cache else CONTRACT,complete_public_engine_reservation=True,
        physical_batch_size=batch,physical_sequence_buckets=[sequence],
        logical_context_ceiling=plan.sequence_length,estimated_device_bytes=total,budget_bytes=budget_bytes,
        architectural_logical_baseline_bytes=plan.estimated_device_bytes,
        explicit_frozen_owner_and_transposed_head_bytes=frozen,frozen_position_bytes=position_frozen,
        packed_update_workspace=update,refreshed_adapter_matrix_reserve_bytes=refreshed,
        persistent_layer_destination_bytes=retained,all_layer_checkpoint_reserve_bytes=saved,
        global_final_norm_destination_bytes=edge_cache,global_final_norm_checkpoint_bytes=edge_saved,
        layer_workspaces=layers,public_loss_workspace=loss.provenance(),common_persistent_bytes=common,
        phase_bytes=phases,serial_active_phase_MAX_not_SUM_bytes=max(phases.values()),
        all_layers_attention_cache_lifetime=('until_actual_completed_layer_boundary; saved_aliases_remain_live' if retire_cache
            else 'until_engine_retirement; no unsupported per-layer retirement credit'),
        selected_module_cache_storage=cache_storage,
        active_layer_nonprojection_destination_cache_MAX_bytes=active_cache,
        all_layer_nonprojection_cache_sum_replaced_bytes=retired_cache_sum,
        all_projection_destination_banks_conservatively_retained=True,
        checkpoint_retention_and_existing_private_and_update_reserves_unchanged=True,
        private_phases_MAX_not_SUM=True,logical_adapter_baseline_NOT_added_again=True,
        quadratic_attention_storage_bytes=0,device_budget_unchanged=True,
        numerical_programs_and_lifetimes_UNCHANGED=not retire_cache,numerical_programs_UNCHANGED=True,
        estimate_NOT_measured_capacity=True,
        actual_complete_physical_peak='UNKNOWN',numerical_or_lifecycle_accepted=False)

"""Captured ordinal checkpoint storage and actual linear/tiled owner geometry.

Explicit opt-in resource admission. Keep all destination banks, old active
arithmetic, loss planes/maps, packed state, guard and non-update allowance.
"""
from copy import deepcopy
import math
import os

from .public_training_memory_policy import selected_training_storage

import torch

from tt_finetune.runtime.dense_frozen_score_memory import tiled_interleaved_dram_bytes
from tt_finetune.runtime.dense_ordinal_update_memory import account_ordinal_update_memory

ENVIRONMENT='TT_FINETUNE_ORDINAL_CHECKPOINT_STORAGE'
EXPANDED='expanded_v1'
FORWARD_INPUTS='forward_inputs_v1'
CONTRACT='ordinal_original_forward_inputs_one_complete_active_checkpoint_memory_v1'


def selected_ordinal_checkpoint_storage():
    selected=selected_training_storage(ENVIRONMENT,EXPANDED)
    if selected not in (EXPANDED,FORWARD_INPUTS):
        raise ValueError('unknown ordinal checkpoint storage policy')
    return selected


def _bytes(shape,dtype=torch.float32):
    return tiled_interleaved_dram_bytes(tuple(shape),dtype,bank_count=8,alignment_bytes=64)


def checkpoint_geometry(layer,descriptor,*,batch_size,sequence,activation_bytes,
                        phased_attention_workspace=None):
    if (any(type(n) is not int or n<=0 for n in (batch_size,sequence,activation_bytes)) or sequence%32
            or descriptor.hidden_size!=descriptor.attention_heads*descriptor.head_dimension
            or descriptor.head_dimension%32):
        raise ValueError('ordinal checkpoint geometry requires its actual tiled FP32 layer')
    projections={p.role:p for p in layer.projections}
    if set(projections)=={'q','kv','o','mlp_up','mlp_down'}:
        if (descriptor.kv_heads!=1 or projections['q'].weight_out_in.shape[0]!=descriptor.hidden_size
                or projections['kv'].weight_out_in.shape[0]!=2*descriptor.head_dimension):
            raise ValueError('ordinal MQA checkpoints require the actual compact-KV projection')
    elif set(projections)=={'qkv','o','mlp_up','mlp_down'}:
        expected=(descriptor.attention_heads+2*descriptor.kv_heads)*descriptor.head_dimension
        if (projections['qkv'].weight_out_in.shape[0]!=expected
                or phased_attention_workspace is None and descriptor.kv_heads!=descriptor.attention_heads):
            raise ValueError('ordinal MHA checkpoints require its actual contiguous fused QKV')
    else:raise ValueError('unrepresented ordinal checkpoint projection geometry')
    rows=batch_size*sequence;h=_bytes((batch_size,sequence,descriptor.hidden_size))
    sources=sum(_bytes((rows,p.weight_out_in.shape[1]),torch.bfloat16) for p in projections.values())
    ranks=sum(_bytes((rows,p.logical_rank),torch.bfloat16) for p in projections.values())
    norm=2*(h+_bytes((batch_size,sequence,1)))
    query=_bytes((batch_size*descriptor.attention_heads*sequence,descriptor.head_dimension))
    kv=2*_bytes((batch_size*descriptor.kv_heads*sequence,descriptor.head_dimension))
    statistics=2*_bytes((batch_size*descriptor.attention_heads*sequence,32))
    pages=_bytes((batch_size*descriptor.attention_heads*sequence,32),torch.int32)
    probability_kind='original_ordinal_MT_state_pages'
    if phased_attention_workspace is not None:
        from .dense_phased_attention_memory import CONTRACT as PHASED_CONTRACT

        actual=phased_attention_workspace
        if (actual['contract']!=PHASED_CONTRACT or actual['heads']!=descriptor.attention_heads
                or actual['physical_sequence']!=sequence or actual['head_dimension']!=descriptor.head_dimension
                or actual['active_checkpoint_reserve_bytes']!=3*query+statistics):
            raise ValueError('ordinal replay must retain the actual expanded phased QKV/statistics geometry')
        # The actual compact forward stores expanded K/V; the post-replay
        # gradient still reduces to the observed original compact geometry.
        kv=2*query
        pages=_bytes((32,32),torch.int32)
        probability_kind='original_completed_ThreeFry_key_tile'
    return dict(original_input_bytes=h,actual_residual_mask_bytes=2*h,
        projection_source_checkpoint_bytes=sources,projection_rank_checkpoint_bytes=ranks,
        affine_centered_and_root_checkpoint_bytes=norm,query_checkpoint_bytes=query,
        key_value_checkpoint_bytes=kv,statistics_checkpoint_bytes=statistics,
        retained_original_probability_HOST_bytes=pages if phased_attention_workspace is None else 0,
        **(dict(retained_original_probability_device_bytes=pages,probability_storage=probability_kind)
           if phased_attention_workspace is not None else dict(original_device_MT_checkpoint_bytes=pages)),
        activation_checkpoint_bytes=activation_bytes,
        complete_expanded_checkpoint_bytes=sources+ranks+norm+query+kv+statistics+pages+activation_bytes,
        unproved_alias_credit_bytes=0,quadratic_attention_storage_bytes=0)


def account_ordinal_checkpoint_memory(canonical,legacy):
    policy=selected_ordinal_checkpoint_storage()
    if policy==EXPANDED:
        # Default metadata, phase bounds and arithmetic remain byte-for-byte
        # the existing resource selection; no speculative retirement credit.
        return account_ordinal_update_memory(canonical,legacy)
    value=deepcopy(legacy)
    batch=value.get('batch_size',1)
    for sequence,bucket in value['per_bucket'].items():
        if len(bucket['layers'])!=len(canonical.layers):
            raise ValueError('ordinal checkpoint storage requires every actual layer ledger')
        original_inputs=masks=0;checkpoint_max=host_pages=key_tiles=0
        for index,(layer,record) in enumerate(zip(canonical.layers,bucket['layers'],strict=True)):
            if record['layer']!=index or record['attention_tile']!=[32,32] or record['quadratic_attention_bytes']!=0:
                raise ValueError('ordinal checkpoint storage cannot borrow a different attention path')
            activation=(record['activation_checkpoint']['retained_bytes'] if 'activation_checkpoint' in record
                else record['activation_checkpoint_bytes'])
            actual=checkpoint_geometry(layer,canonical.architecture.for_layer(index),
                batch_size=batch,sequence=sequence,activation_bytes=activation,
                **(dict(phased_attention_workspace=record['promoted_attention_workspace'])
                   if 'promoted_attention_workspace' in record else {}))
            seed=actual.get('original_device_MT_checkpoint_bytes',actual.get('retained_original_probability_device_bytes'))
            if (actual['statistics_checkpoint_bytes']!=record['statistics_checkpoint_bytes']
                    or seed!=record['seed_checkpoint_bytes']):
                raise ValueError('ordinal checkpoint storage changed its actual RNG/statistics geometry')
            record['forward_input_checkpoint_storage']=actual
            original_inputs+=actual['original_input_bytes'];masks+=actual['actual_residual_mask_bytes']
            host_pages+=actual['retained_original_probability_HOST_bytes']
            key_tiles+=actual.get('retained_original_probability_device_bytes',0)
            checkpoint_max=max(checkpoint_max,actual['complete_expanded_checkpoint_bytes'])
        first=bucket['layers'][0]['forward_input_checkpoint_storage']['original_input_bytes']
        last=bucket['layers'][-1]['forward_input_checkpoint_storage']['original_input_bytes']
        retained=original_inputs+masks+first+last+key_tiles
        old_retained=bucket['retained_bytes'];old_layer=bucket['serial_private_phase_bytes']['layer']
        bucket.update(retained_bytes=retained,
            all_original_layer_inputs_bytes=original_inputs,all_actual_residual_masks_bytes=masks,
            input_coefficient_bytes=first,original_authoritative_final_output_bytes=last,
            original_probability_pages_HOST_retention_bytes=host_pages,
            old_expanded_checkpoint_and_input_reserve_bytes=old_retained,
            complete_one_active_checkpoint_MAX_bytes=checkpoint_max,
            existing_layer_arithmetic_reserve_bytes=old_layer,
            full_expanded_checkpoints_replaced_by_actual_original_input_leases=True)
        if key_tiles:
            bucket['original_completed_probability_device_bytes']=key_tiles
        bucket['serial_private_phase_bytes']['layer']=old_layer+checkpoint_max
        bucket['peak_workspace_bytes']=max(bucket['serial_private_phase_bytes'].values())
    value['estimated_device_bytes']=math.ceil((value['frozen_bytes']+value['optimizer_and_gradient_bytes']
        +sum(b['private_destination_bytes'] for b in value['per_bucket'].values())
        +max(b['retained_bytes']+b['peak_workspace_bytes'] for b in value['per_bucket'].values()))*value['safety_factor'])
    result=account_ordinal_update_memory(canonical,value)
    result.update(checkpoint_memory_contract=CONTRACT,selected_ordinal_checkpoint_storage=policy,
        all_layer_checkpoints_retained=False,all_original_layer_input_leases_retained=True,
        same_actual_prepared_probability_inputs_retained=True,
        one_complete_active_expanded_checkpoint_RESERVED=True,
        all_projection_destinations_and_loss_planes_maps_preserved=True,
        existing_non_update_reserves_and_safety_factor_preserved=False,
        existing_noncheckpoint_reserves_and_safety_factor_preserved=True,
        all_checkpoint_retention_preserved_without_new_alias_credit=False,
        numerical_methods_and_RNG_ordinal_and_parameter_generations_UNCHANGED=True,
        necessary_resource_prediction_NOT_measured_capacity=True)
    return result

"""Physical-layout ledger for the explicitly selected compact typed owner.

This is a conservative source-owned estimate, NOT a measured training peak.
Destination identity metadata survives, but the actual selected chain boundary
releases tensor caches. Only one serial owner's destination/conversion phase
and one bucket's checkpoints are active. Count tiled BSHD head padding as well as head-channel padding. Do not
infer model storage by scaling the sampled H2 component's bytes to H32.
"""
from dataclasses import dataclass
import math

import torch

from .dense_frozen_score_memory import physical_tensor_bytes
from .dense_typed_logical_attention import typed_attention_shape

CONTRACT='two_axis_typed_logical_boundary_released_workspace_estimate_v2'


@dataclass(frozen=True)
class TypedAttentionWorkspace:
    tokens:int
    heads:int
    dimension:int
    phase:torch.dtype
    batch_size:int=1

    def __post_init__(self):
        typed_attention_shape(tokens=self.tokens,heads=self.heads,dimension=self.dimension,
            batch_size=self.batch_size)
        if self.phase not in (torch.bfloat16,torch.float32):
            raise ValueError('typed memory needs the actual BF16/FP32 consumer phase')

    @property
    def physical_dimension(self):return (self.dimension+31)//32*32

    @property
    def vector_shape(self):return self.batch_size*self.heads*self.tokens,self.physical_dimension

    @property
    def statistic_shape(self):return self.batch_size*self.heads*self.tokens,32

    @property
    def logical_shape(self):return self.batch_size,self.heads,self.tokens,self.dimension

    @property
    def returned_shape(self):return self.batch_size,self.tokens,self.heads,self.dimension

    def destination_specs(self):
        result={n:(self.vector_shape,torch.bfloat16) for n in ('sdk.q','sdk.k','sdk.v','sdk.output')}
        result.update({n:(self.vector_shape,self.phase) for n in
            ('checkpoint.q','checkpoint.k','checkpoint.v','logical.output','gradient','dq','dk','dv')})
        result.update({n:(self.statistic_shape,torch.float32) for n in ('maximum','inverse','row.correction')})
        result['reported.output']=(self.logical_shape,torch.bfloat16)
        result.update({n:(self.logical_shape,self.phase) for n in
            ('logical.output.words','replay.output.words','dq.words','dk.words','dv.words')})
        # Include the optional explicit rematerialization API's distinct DPS
        # identity even when the whole-chain replay does not instantiate it.
        return result

    @property
    def persistent_bytes(self):
        return sum(physical_tensor_bytes(*spec) for spec in self.destination_specs().values())

    @property
    def checkpoint_reserve_bytes(self):
        # Five actual returned checkpoint roots. The identity seed wrappers
        # can also stay resident; do not assume PJRT/DPS aliases or donation
        # removes a second allocation without a physical storage proof.
        return 3*physical_tensor_bytes(self.vector_shape,self.phase)+2*physical_tensor_bytes(self.statistic_shape,torch.float32)

    def conversion_bytes_by_phase(self):
        logical=physical_tensor_bytes(self.logical_shape,self.phase)
        bf16=physical_tensor_bytes(self.logical_shape,torch.bfloat16)
        returned=physical_tensor_bytes(self.returned_shape,self.phase)
        # Caller Q/K/V, word-transport/layout/cast intermediates and final
        # BSHD output are linear. Keep an explicit conversion reserve; never
        # pretend the named DPS logical sum is the physical live peak.
        return dict(reported=3*logical+bf16+logical+returned,
            logical_replay_or_rematerialize=5*logical+returned,
            backward=7*logical+returned)

    def provenance(self):
        conversions=self.conversion_bytes_by_phase()
        return dict(contract=CONTRACT,physical_sequence=self.tokens,heads=self.heads,
            logical_head_dimension=self.dimension,physical_head_dimension=self.physical_dimension,
            actual_phase=str(self.phase),attention_tile=[32,32],
            destinations={name:dict(shape=list(shape),dtype=str(dtype),physical_tiled_bytes=physical_tensor_bytes(shape,dtype))
                for name,(shape,dtype) in self.destination_specs().items()},
            persistent_destination_reserve_bytes=self.persistent_bytes,
            active_checkpoint_reserve_bytes=self.checkpoint_reserve_bytes,
            checkpoint_vs_destination_alias_credit_bytes=0,
            destination_cache_lifetime='until_completed_mixed_chain_block_boundary',
            between_layer_retained_destination_cache_bytes=0,
            saved_checkpoint_and_projection_aliases_remain_live=True,
            returned_BSHD_shape=list(self.returned_shape),
            returned_BSHD_physical_tiled_bytes=physical_tensor_bytes(self.returned_shape,self.phase),
            conversion_reserve_bytes_by_phase=conversions,conversion_reserve_MAX_not_SUM_bytes=max(conversions.values()),
            optional_local_rematerialization_destination_reserved=True,
            L1_CB_phases_NOT_added_to_DRAM=True,quadratic_attention_storage_bytes=0,
            estimate_NOT_measured_peak=True,complete_physical_peak='UNKNOWN')


def compact_mixed_memory(canonical,buckets,legacy,*,batch_size=1):
    """Replace ONLY the selected owner's obsolete quadratic reservation.

    Preserve frozen/optimizer, non-attention and head/projection reserves and
    the 1.25 headroom. Identity metadata remains bucket-private; the actual
    chain boundary releases caches. Checkpoints remain per layer, with active
    bucket and serial phase maxima, not sums over inactive buckets.
    """
    from .dense_two_axis_typed_logical_attention import CANDIDATE_POLICY
    if (legacy['safety_factor']!=1.25 or not legacy['includes_quadratic_FP32_attention']
            or legacy.get('physical_batch_size',1)!=batch_size):
        raise ValueError('compact typed ledger needs its unchanged conservative mixed baseline')
    private={};active=[];serial_destinations=[];checkpoints=[];transients=[]
    for sequence in buckets:
        ledgers=[]
        for index in range(len(canonical.layers)):
            actual=canonical.architecture.for_layer(index)
            if actual.attention_heads!=actual.kv_heads:
                raise ValueError('typed mixed memory requires the actual admitted MHA geometry')
            ledger=TypedAttentionWorkspace(sequence,actual.attention_heads,actual.head_dimension,
                torch.bfloat16 if index==0 else torch.float32,batch_size=batch_size)
            ledgers.append(ledger.provenance())
        obsolete=batch_size*len(canonical.layers)*16*canonical.architecture.attention_heads*sequence*sequence
        non_attention=legacy['per_bucket'][sequence]['retained_and_private_bytes']-obsolete
        if non_attention<0:raise ValueError('mixed non-attention baseline cannot be negative')
        serial=max(v['persistent_destination_reserve_bytes'] for v in ledgers)
        checkpoint=sum(v['active_checkpoint_reserve_bytes'] for v in ledgers)
        conversion=max(v['conversion_reserve_MAX_not_SUM_bytes'] for v in ledgers)
        private[sequence]=dict(retained_and_private_bytes=non_attention,
            workspace_bytes=legacy['per_bucket'][sequence]['workspace_bytes'],
            non_attention_reserve_bytes=non_attention,persistent_attention_reserve_bytes=0,
            serial_boundary_destination_cache_MAX_bytes=serial,
            active_bucket_checkpoint_reserve_bytes=checkpoint,serial_conversion_reserve_bytes=conversion,
            attention_workspaces=ledgers,removed_obsolete_quadratic_attention_reserve_bytes=obsolete)
        checkpoints.append(checkpoint);transients.append(conversion)
        serial_destinations.append(serial);active.append(checkpoint+conversion+serial)
    total=(legacy['frozen_bytes']+legacy['optimizer_and_gradient_bytes']
        +sum(v['retained_and_private_bytes'] for v in private.values())
        +max(v['workspace_bytes'] for v in private.values())+max(active))
    return dict(estimated_device_bytes=math.ceil(total*1.25),frozen_bytes=legacy['frozen_bytes'],
        optimizer_and_gradient_bytes=legacy['optimizer_and_gradient_bytes'],per_bucket=private,safety_factor=1.25,
        includes_quadratic_FP32_attention=False,capacity_proven_by_estimate=False,
        selected_attention_memory_policy=CANDIDATE_POLICY,selected_attention_memory_contract=CONTRACT,
        active_bucket_checkpoint_MAX_not_SUM_bytes=max(checkpoints),
        serial_conversion_phase_MAX_not_SUM_bytes=max(transients),
        serial_boundary_destination_cache_MAX_bytes=max(serial_destinations),
        active_bucket_checkpoint_and_serial_destination_conversion_MAX_bytes=max(active),
        inactive_bucket_destination_identities_reserved=True,inactive_bucket_destination_cache_bytes=0,
        actual_cache_reference_release_NOT_shared_writes_or_tensor_alias_credit=True,
        non_attention_and_head_projection_reserves_unchanged=True,
        **({'physical_batch_size':batch_size} if batch_size!=1 else {}),
        base_activation_overlap_credit_bytes=0,budget_or_headroom_NOT_increased=True,
        physical_complete_training_peak='UNKNOWN',numerical_or_lifecycle_accepted=False)

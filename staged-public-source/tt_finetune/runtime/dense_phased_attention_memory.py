"""Selected two-axis phased attention layout/lifetime ledger, not peak proof.

Reserve bucket-private identity metadata, live checkpoints without alias
credit, and maximum serial cache/conversion phases. The actual selected chain
boundary releases cache tensor references while saved aliases stay owned.
Both attention axes are fixed
tiles. Kernel L1/CB phases are separate from device DRAM, never summed into it.
The legacy baseline's frozen/optimizer/nonattention/head reserves stay intact.
"""
from dataclasses import dataclass
import math

import torch

from .dense_frozen_score_memory import physical_tensor_bytes, tiled_interleaved_dram_bytes
from .dense_two_axis_phased_attention import COMPACT, PhasedTwoAxisPlan
from ..kernels.tt_lang_two_axis_phased_backward import MixedLoopBackwardPlan

CONTRACT = 'two_axis_phased_bank_aligned_boundary_workspace_estimate_v3'


@dataclass(frozen=True)
class PhasedAttentionWorkspace:
    plan: PhasedTwoAxisPlan
    # The represented single-P150a device profile has eight DRAM banks.
    # Explicit fields keep allocation geometry separate from model geometry.
    dram_banks: int = 8
    dram_alignment_bytes: int = 64

    def __post_init__(self):
        if not isinstance(self.plan, PhasedTwoAxisPlan):
            raise ValueError('phased workspace needs the actual typed probability/geometry plan')
        self.plan.forward_plan
        self._physical((32,32),torch.int32)

    def _physical(self,shape,dtype):
        return tiled_interleaved_dram_bytes(shape,dtype,bank_count=self.dram_banks,
            alignment_bytes=self.dram_alignment_bytes)

    def destination_specs(self):
        p = self.plan
        result = {n: (p.vector_shape, torch.float32) for n in ('forward', 'rematerialized')}
        result.update({n: (p.vector_shape, p.qkv_dtype) for n in ('dq', 'dk', 'dv')})
        result.update({n: (p.statistics_shape, torch.float32) for n in ('maximum', 'inverse', 'correction')})
        if p.grouped:
            result.update({n:(p.logical_shape,p.qkv_dtype) for n in ('expanded_key','expanded_value')})
        return result

    @property
    def persistent_bytes(self):
        return sum(self._physical(*spec) for spec in self.destination_specs().values())

    @property
    def checkpoint_bytes(self):
        p = self.plan
        return (3*self._physical(p.vector_shape, p.qkv_dtype)
            + 2*self._physical(p.statistics_shape, torch.float32))

    def conversion_bytes_by_phase(self):
        p = self.plan
        typed = self._physical(p.vector_shape, p.qkv_dtype)
        fp32 = self._physical(p.vector_shape, torch.float32)
        # Preserve caller/reshape roots and FP32 V/top/output conversions
        # without assuming compiler donation/aliasing. Metadata source and
        # returned wrapper get separate reserves until storage is observed.
        metadata = 2*self._physical((32, 32), torch.int32)
        if p.execution is not None:
            metadata += self._physical((p.batch_size*p.tokens,32),torch.float32)
        if p.grouped:
            # Pass through caller-owned compact K/V and the resulting compact gradients.
            metadata += 2*self._physical(p.logical_kv_shape,p.qkv_dtype)
        return dict(forward=3*typed+2*fp32+metadata,
            rematerialization=3*typed+2*fp32+metadata,
            backward=6*typed+3*fp32+metadata)

    def provenance(self):
        p = self.plan
        plans = {role:(p.backward_plan(role) if p.execution is not None
            else MixedLoopBackwardPlan(p.geometry,role,p.qkv_dtype,p.site.probability))
            for role in ('row_correction','dq','dkdv')}
        cbs = dict(forward=p.forward_plan.cb_bytes,**{role:plan.cb_bytes for role,plan in plans.items()})
        conversions = self.conversion_bytes_by_phase()
        return dict(contract=CONTRACT, heads=p.heads, physical_sequence=p.tokens,
            head_dimension=p.dimension, actual_qkv_dtype=str(p.qkv_dtype), attention_tile=[32, 32],
            interleaved_DRAM_banks=self.dram_banks, interleaved_DRAM_alignment_bytes=self.dram_alignment_bytes,
            bank_spread_mirrors_actual_Metal_allocator=True,
            destinations={name: dict(shape=list(shape), dtype=str(dtype),
                physical_tiled_bytes=physical_tensor_bytes(shape, dtype),
                physical_interleaved_DRAM_bytes=self._physical(shape,dtype))
                for name, (shape, dtype) in self.destination_specs().items()},
            persistent_destination_reserve_bytes=self.persistent_bytes,
            active_checkpoint_reserve_bytes=self.checkpoint_bytes,
            checkpoint_vs_destination_alias_credit_bytes=0,
            destination_cache_lifetime='until_completed_phased_chain_block_boundary',
            between_layer_retained_destination_cache_bytes=0,
            saved_checkpoint_and_projection_aliases_remain_live=True,
            conversion_reserve_bytes_by_phase=conversions,
            serial_conversion_MAX_not_SUM_bytes=max(conversions.values()),
            optional_rematerialization_destination_reserved=True,
            actual_return_layout='HSD; sequence/channel tiled, no BSHD head padding inferred',
            source_L1_CB_bytes_per_core_by_phase=cbs, source_L1_CB_phase_MAX_bytes=max(cbs.values()),
            L1_CB_phases_NOT_added_to_DRAM=True, quadratic_attention_storage_bytes=0,
            estimate_NOT_measured_peak=True, complete_physical_peak='UNKNOWN')


def compact_phased_memory(canonical, buckets, contracts, stochastic, legacy,*,dram_banks=8,dram_alignment_bytes=64):
    """Remove only obsolete selected attention terms from the owned baseline."""
    if (legacy.get('safety_factor') != 1.25 or not legacy.get('includes_quadratic_FP32_attention')
            or set(legacy['per_bucket']) != set(buckets)
            or set(contracts) != set(buckets) or set(stochastic) != set(buckets)):
        raise ValueError('compact phased accounting needs its unchanged complete legacy baseline')
    private, active, serial_destinations, extra_linear = {}, [], [], 0
    for sequence in buckets:
        ledgers, quadratic, workspace, original_workspace, linear_extra, uniforms = [], 0, 0, 0, 0, 0
        if len(contracts[sequence]) != len(canonical.layers):
            raise ValueError('phased memory requires every actual layer contract')
        batches = {contract.batch_size for contract in contracts[sequence]}
        if len(batches) != 1:
            raise ValueError('phased memory requires one actual batch inside each bucket')
        batch_size, = batches
        rows = batch_size * sequence
        for index, (layer, contract) in enumerate(zip(canonical.layers, contracts[sequence], strict=True)):
            d = canonical.architecture.for_layer(index)
            if ((contract.tokens, contract.heads, contract.dimension)
                    != (sequence, d.attention_heads, d.head_dimension)
                    or d.attention_heads != d.kv_heads or d.hidden_size != d.attention_heads*d.head_dimension):
                raise ValueError('phased memory differs from actual admitted MHA geometry')
            site, = [s for s in stochastic[sequence].sites if s.identity == f'layer{index}.probability']
            ledger = PhasedAttentionWorkspace(PhasedTwoAxisPlan(d.attention_heads, sequence,
                d.head_dimension, contract.qkv_dtype, site, batch_size),dram_banks=dram_banks,
                dram_alignment_bytes=dram_alignment_bytes)
            ledgers.append(ledger.provenance())
            score_elements = batch_size*d.attention_heads*sequence*sequence
            quadratic += score_elements
            intermediate = layer.projection('mlp_up').weight_out_in.shape[0]
            largest = max(p.weight_out_in.numel() for p in layer.projections)
            workspace = max(workspace, 4*(2*largest+8*rows*intermediate))
            original_workspace = max(original_workspace,
                4*(2*largest+8*score_elements+8*rows*intermediate))
            linear_extra += 48*rows*intermediate
            # Two actual full residual RNG owners survive as named linear
            # uniform + state destinations. No probability RNG buffer exists.
            uniforms += 2*(ledger._physical((batch_size, sequence, d.hidden_size), torch.float32)
                +ledger._physical((32,32),torch.int32))
        head = 20*rows*canonical.lm_head_weight.shape[0]
        old = legacy['per_bucket'][sequence]
        if old['peak_workspace_bytes'] != original_workspace+head:
            raise ValueError('legacy phased workspace composition changed; rederive selected accounting')
        retained = old['retained_bytes']-12*quadratic
        destinations = old['private_destination_bytes']-4*quadratic
        if min(retained, destinations) < 0:
            raise ValueError('phased nonattention baseline cannot become negative')
        # One real frozen-input RNG owner per bucket, not per decoder layer.
        uniforms += ledger._physical((batch_size, sequence, canonical.architecture.hidden_size), torch.float32)
        uniforms += ledger._physical((32,32),torch.int32)
        serial = max(v['persistent_destination_reserve_bytes'] for v in ledgers)
        checkpoints = sum(v['active_checkpoint_reserve_bytes'] for v in ledgers)
        conversion = max(v['serial_conversion_MAX_not_SUM_bytes'] for v in ledgers)
        private[sequence] = dict(non_attention_retained_bytes=retained,
            non_attention_private_destination_bytes=destinations,
            non_attention_workspace_and_head_bytes=workspace+head,
            unchanged_linear_phased_extra_bytes=linear_extra,
            full_input_and_residual_RNG_destination_bytes=uniforms,
            persistent_attention_destination_bytes=0,
            serial_boundary_destination_cache_MAX_bytes=serial,
            active_checkpoint_reserve_bytes=checkpoints, serial_conversion_MAX_bytes=conversion,
            total_persistent_private_bytes=destinations+linear_extra+uniforms,
            active_bucket_reserve_bytes=retained+workspace+head+checkpoints+conversion+serial,
            removed_legacy_retained_quadratic_bytes=12*quadratic,
            removed_legacy_private_quadratic_bytes=4*quadratic,
            removed_legacy_peak_quadratic_bytes=original_workspace-workspace,
            removed_legacy_extra_quadratic_bytes=80*quadratic, attention_workspaces=ledgers)
        active.append(private[sequence]['active_bucket_reserve_bytes'])
        serial_destinations.append(serial)
        extra_linear += linear_extra
    total = legacy['frozen_bytes']+legacy['optimizer_and_gradient_bytes']
    total += sum(v['total_persistent_private_bytes'] for v in private.values())+max(active)
    return dict(estimated_device_bytes=math.ceil(total*1.25), frozen_bytes=legacy['frozen_bytes'],
        optimizer_and_gradient_bytes=legacy['optimizer_and_gradient_bytes'], per_bucket=private,
        safety_factor=1.25, extra_phased_owner_bytes=extra_linear,
        active_bucket_checkpoint_and_workspace_MAX_not_SUM_bytes=max(active),
        serial_boundary_destination_cache_MAX_bytes=max(serial_destinations),
        selected_phased_attention_policy=COMPACT, selected_attention_memory_contract=CONTRACT,
        interleaved_DRAM_banks=dram_banks,interleaved_DRAM_alignment_bytes=dram_alignment_bytes,
        bank_spread_mirrors_actual_Metal_allocator=True,
        attention_reservation_still_conservative_legacy=False,
        includes_quadratic_FP32_attention=False, capacity_proven_by_estimate=False,
        inactive_bucket_destination_identities_reserved=True, checkpoint_alias_credit_bytes=0,
        inactive_bucket_attention_destination_cache_bytes=0,
        actual_cache_reference_release_NOT_shared_writes_or_tensor_alias_credit=True,
        frozen_optimizer_nonattention_head_reserves_preserved=True,
        nonattention_linear_extra_now_also_has_1p25_headroom=True,
        budget_or_headroom_NOT_increased=True, physical_complete_training_peak='UNKNOWN',
        numerical_or_lifecycle_accepted=False)

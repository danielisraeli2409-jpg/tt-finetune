"""Physical packed-update owners added to unchanged ordinal activation reserves.

The old eight-BF16-values allowance cannot even hold the actual persistent
updater buffers. Count that owner and refreshed adapter matrices explicitly.
Keep the existing 1.25 allowance for the other legacy reserves, and compare
serial forward/loss, backward and update phases rather than adding their peaks.
No numerical operation, buffer lifetime, device budget or alias credit changes.
"""
import math

from .packed_update_memory import canonical_packed_update_workspace


CONTRACT='ordinal_physical_packed_update_and_refresh_serial_phases_v1'


def account_ordinal_update_memory(canonical,legacy):
    workspace,refreshed=canonical_packed_update_workspace(canonical)
    update=workspace.provenance()
    if update['contract']in('source_typed_fp32_update_known_roots_v1',
            'source_typed_bf16_module_update_known_roots_v1','source_typed_plural_update_known_roots_v1'):
        return dict(legacy,contract='ordinal_source_typed_known_update_roots_v1',
            packed_update_workspace=update,refreshed_adapter_matrix_reserve_bytes=refreshed,
            estimated_device_bytes=legacy['estimated_device_bytes']+update['known_owner_reserve_bytes']+refreshed,
            legacy_non_update_and_optimizer_reserves_NOT_subtracted=True,
            complete_physical_peak='UNKNOWN_PENDING_ACTUAL_COMPILER_LIFETIME_AND_DEVICE_QUALIFICATION',
            necessary_resource_prediction_NOT_measured_capacity=True)
    factor=legacy['safety_factor']
    if factor!=1.25:raise ValueError('ordinal non-update safety allowance must remain unchanged')
    common=legacy['frozen_bytes']+sum(v['private_destination_bytes'] for v in legacy['per_bucket'].values())
    phases={}
    for sequence,bucket in legacy['per_bucket'].items():
        retained=bucket['retained_bytes']
        layer=bucket['serial_private_phase_bytes']['layer']
        # No unproved early-checkpoint-release credit, even for packed update.
        # Exact physical owner bytes are not inflated a second time by 1.25.
        phases[sequence]=dict(
            forward_and_loss=math.ceil((common+retained+bucket['peak_workspace_bytes'])*factor),
            backward=math.ceil((common+retained+layer)*factor)+update['raw_gradient_bytes'],
            packed_update=math.ceil((common+retained)*factor)+update['raw_gradient_bytes']
                +update['serial_private_MAX_not_SUM_bytes'])
    active=max(value for row in phases.values() for value in row.values())
    persistent=update['persistent_buffer_reserve_bytes']+refreshed
    result=dict(legacy)
    result.update(contract=CONTRACT,legacy_estimated_device_bytes=legacy['estimated_device_bytes'],
        legacy_optimizer_and_gradient_allowance_replaced_bytes=legacy['optimizer_and_gradient_bytes'],
        optimizer_and_gradient_bytes=update['known_owner_reserve_bytes'],
        packed_update_workspace=update,refreshed_adapter_matrix_reserve_bytes=refreshed,
        common_exact_update_and_refresh_bytes=persistent,
        serial_phase_bounds_by_bucket=phases,serial_active_phase_MAX_not_SUM_bytes=active,
        estimated_device_bytes=persistent+active,
        non_update_safety_factor=factor,known_physical_update_bytes_NOT_inflated_again=True,
        nonactivation_conservative_reserves_unchanged=False,
        existing_non_update_reserves_and_safety_factor_preserved=True,
        all_checkpoint_retention_preserved_without_new_alias_credit=True,
        numerical_programs_and_state_padding_and_scalar_schedule_UNCHANGED=True,
        necessary_resource_prediction_NOT_measured_capacity=True)
    return result

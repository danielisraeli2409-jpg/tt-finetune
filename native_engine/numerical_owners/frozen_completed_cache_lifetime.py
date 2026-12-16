"""Isolated completed-layer cache retirement for the compact frozen frontend.

Only strong cache references expire at the existing all-tensor layer boundary.
Saved checkpoints, original numerical functions, marker identities, device
completion and the allocator remain authoritative. This is not fit evidence.
"""
from contextlib import contextmanager
from copy import deepcopy

CONTRACT = 'compact_frozen_completed_layer_destination_cache_retirement_v1'


def completed_cache_memory(previous):
    """Charge saved destination aliases after removing their cache authority.

    Keep frozen packed bias and global edge caches persistent. A complete
    current-layer cache plus the existing private maximum remains reserved.
    V/statistics and a conservative layer output survive in checkpoints; they
    cannot disappear merely because their destination dictionary was cleared.
    """
    import torch
    from tt_finetune.runtime.dense_frozen_training_memory import _bytes, CONTRACT as OLD
    if (previous.get('engine_memory_contract') != OLD
            or previous.get('selected_attention_memory_contract') != 'two_axis_frozen_score_owned_workspace_estimate_v1'
            or not previous.get('complete_public_engine_reservation')):
        raise ValueError('completed cache lifetime needs the complete actual frozen owner ledger')
    result = deepcopy(previous)
    old_common = previous['common_persistent_bytes']
    old_active = previous['active_bucket_phase_MAX_not_SUM_bytes']
    extra = previous['estimated_device_bytes'] - old_common - old_active
    if extra < 0:
        raise ValueError('unidentified negative complete-ledger term')
    persistent = 0
    maxima = []
    released = 0
    for sequence, bucket in result['physical_bucket_engine_ledgers'].items():
        workspaces = previous['attention_workspaces'].get(sequence)
        if workspaces is None:
            workspaces = previous['attention_workspaces'].get(int(sequence))
        if not workspaces or len(workspaces) != len(bucket['layer_workspaces']):
            raise ValueError('missing actual attention/checkpoint geometry')
        new_persistent = bucket['global_affine_destination_bytes']
        saved = bucket['active_checkpoint_bytes']
        current_cache = 0
        for layer, workspace in zip(bucket['layer_workspaces'], workspaces, strict=True):
            specs = workspace['destinations']
            bias = _bytes(workspace['packed_bias_shape'], torch.float32)
            # Complete compact checkpoint is Q,K,V,max,inverse. Q/K were
            # already explicit. V and max/inverse previously lived inside
            # persistent caches; reserve them explicitly after retirement.
            vector = specs['forward']['shape']
            statistics = specs['maximum']['shape']
            if specs['inverse']['shape'] != statistics:
                raise ValueError('attention checkpoint statistics disagree')
            aliases = _bytes(vector) + 2 * _bytes(statistics, torch.float32)
            # Keep one sequence-linear residual/returned output per layer as
            # a conservative extra alias, never infer allocator donation.
            output = layer['residual_destination_bytes'] // 5
            if output * 5 != layer['residual_destination_bytes']:
                raise ValueError('unrepresented residual destination layout')
            cache = sum(layer[key] for key in (
                'projection_destination_bytes', 'norm_destination_bytes',
                'residual_destination_bytes', 'activation_destination_bytes',
                'attention_destination_and_packed_bias_bytes'))
            if cache < bias:
                raise ValueError('frozen bias missing from destination reservation')
            new_persistent += bias
            saved += aliases + output
            current_cache = max(current_cache, cache - bias)
            layer.update(completed_cache_retirement=CONTRACT,
                persistent_frozen_bias_bytes=bias,
                explicit_saved_V_statistics_alias_bytes=aliases,
                conservative_saved_residual_output_bytes=output,
                serial_current_layer_cache_bytes=cache-bias)
        serial = max(bucket['serial_projection_private_bytes'],
            bucket['serial_norm_private_bytes'], bucket['serial_activation_private_bytes'],
            max(w['linear_conversion_reserve_bytes'] for w in workspaces))
        raw = previous['packed_update_workspace']['raw_gradient_bytes']
        phases = dict(forward=saved+current_cache+serial,
            causal_loss=saved+bucket['public_loss_private_bytes'],
            backward=saved+current_cache+serial+raw,
            packed_update=bucket['phase_bytes']['packed_update'])
        released += bucket['persistent_destinations_bytes'] - new_persistent
        bucket.update(persistent_destinations_bytes=new_persistent,
            active_checkpoint_bytes=saved, phase_bytes=phases,
            serial_current_layer_cache_MAX_not_SUM_bytes=current_cache,
            serial_active_phase_MAX_not_SUM_bytes=max(phases.values()))
        persistent += new_persistent
        maxima.append(max(phases.values()))
    common = old_common - previous['persistent_all_bucket_destinations_bytes'] + persistent
    result.update(engine_memory_contract=CONTRACT,
        previous_engine_memory_contract=previous['engine_memory_contract'],
        old_estimated_device_bytes=previous['estimated_device_bytes'],
        estimated_device_bytes=common+max(maxima)+extra,
        persistent_all_bucket_destinations_bytes=persistent,
        common_persistent_bytes=common, active_bucket_phase_MAX_not_SUM_bytes=max(maxima),
        completed_cache_reference_reservation_removed_bytes=released,
        current_layer_cache_and_private_workspace_reserved_together=True,
        actual_checkpoint_aliases_retained=True,
        numerical_programs_UNCHANGED=True, numerical_programs_and_lifetimes_UNCHANGED=False,
        actual_physical_peak='UNKNOWN;HOST_LEDGER_NOT_ALLOCATION_EVIDENCE',
        numerical_or_lifecycle_accepted=False)
    return result


def bind_completed_layer(layer):
    """Bind the original cache retirement rule before the first numerical region."""
    from tt_finetune.runtime.dense_two_axis_frozen_score_attention import DenseTwoAxisFrozenScoreAttention
    from tt_finetune.runtime.dense_compiled_affine_norm import DenseCompiledAffineNorm
    attention = getattr(getattr(layer, 'eager_attention', None), 'owner', None)
    if not layer.compiled_frozen_frontend:
        return
    if (type(attention) is not DenseTwoAxisFrozenScoreAttention
            or attention.destinations is not layer.destinations
            or layer.dropout_controller is not None
            or not layer.native_norms
            or any(not isinstance(n, DenseCompiledAffineNorm) for n in layer.native_norms.values())):
        raise ValueError('completed frozen cache lifetime requires actual compact attention and affine norm owners')
    # Existing rebind retires/rebinds every checkpoint and cache wrapper
    # BEFORE this capability releases references. No extra fence or wait.
    layer.checkpoint_bound_destination_lifetime = True
    layer.completed_frozen_cache_lifetime_contract = CONTRACT

@contextmanager
def completed_frozen_cache_lifetime():
    """One experiment scope; restore original methods even after failure."""
    from tt_finetune.runtime import dense_ordinary_layer as layer_module
    from tt_finetune.runtime import dense_frozen_training_memory as memory_module
    cls = layer_module.DenseOrdinaryLayer
    original_init, original_admit = cls.__init__, memory_module.admit_frozen_training_memory

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        bind_completed_layer(self)

    def admit(*args, **kwargs):
        return completed_cache_memory(original_admit(*args, **kwargs))

    cls.__init__, memory_module.admit_frozen_training_memory = initialize, admit
    try:
        yield dict(contract=CONTRACT, production_defaults_changed=False,
            original_layer_rebind_and_numerical_functions_unchanged=True)
    finally:
        cls.__init__, memory_module.admit_frozen_training_memory = original_init, original_admit

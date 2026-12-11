"""Bind actual RAW frozen BF16 partial tables to the selected TT placement.

CPU and TT transcendental words are not interchangeable. Reuse the existing
qualified frozen-module initializer, not an attention arithmetic variant.
Only frozen constants visit the host; no evolving model/gradient reference.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import torch

from .compiled_bf16_rotary_materialization import (
    compiled_bf16_tt_rotary_provider,requires_tt_rotary_materialization,rotary_materialization_reserve)


def bind_raw_gqa_rotary_placement(model,canonical,previous,profile,*,device,compile_options,memory_admission):
    from .dense_raw_affine_profile import DenseRawAffineNormProfile
    if (torch.device(device).type!='xla' or not isinstance(profile,DenseRawAffineNormProfile)
            or not profile.compact_gqa_geometry or not profile.compiled_gqa_adjoint):
        return previous,{}
    if compile_options is not None and not isinstance(compile_options,dict):
        raise ValueError('RAW frozen placement requires actual selected compile options')
    options=None if compile_options is None else dict(compile_options)
    materialize=options is not None and requires_tt_rotary_materialization(options)
    audit=dict(dense_raw_frozen_rotary_compile_contract=dict(selected_worker_options=options,
        placement_binding_supplied=options is not None,
        selected_producer='actual_TT_BF16_partial_module' if materialize else 'historical_CPU_module',
        no_model_or_sequence_dispatch=True,no_precision_option_change=True))
    if not materialize:return previous,audit
    if profile.canonical is not canonical or not callable(previous):
        raise ValueError('RAW frozen placement requires same-canonical actual shared producer')
    buckets=tuple(profile.physical_sequence_buckets)
    from .dense_raw_gqa_memory import raw_gqa_frozen_initialization_admission
    estimate,budget=raw_gqa_frozen_initialization_admission(canonical,profile,memory_admission)
    d=canonical.architecture;rotary_width=d.rope.rotary_dimension
    startup=rotary_materialization_reserve(head_dimension=rotary_width,hidden_features=d.hidden_size,sequence_buckets=buckets)
    if estimated_memory_rejected(max(estimate,startup),budget):
        raise MemoryError('RAW frozen rotary startup exceeds unchanged guarded DRAM; NOT measured capacity')
    from .execution_runtime import _rotary_owner
    rotary=_rotary_owner(model,canonical.mapping.decoder_path)
    selected=compiled_bf16_tt_rotary_provider(rotary,previous,device=device,head_dimension=rotary_width,
        hidden_features=d.hidden_size,sequence_buckets=buckets)
    def tables(sequence):
        if type(sequence)is int and sequence==32 and sequence not in buckets:
            return previous(sequence)  # Existing tiny HOST semantic probe only.
        return selected(sequence)
    tables.compiled_frozen_rotary_provenance=selected.compiled_frozen_rotary_provenance
    audit.update(dense_raw_rotary_initialization=dict(source_derived_reserve_bytes=startup,
        estimated_phase_MAX_not_SUM_bytes=max(estimate,startup),guarded_dram_bytes=budget,
        mutually_exclusive_with_decoder_upload_and_training=True,no_new_budget_or_runtime_reserve_credit=True,
        actual_rotary_width_NOT_full_head_dimension=rotary_width,physical_peak_proven=False),
        dense_raw_frozen_rotary_factory=selected.compiled_frozen_rotary_provenance)
    return tables,audit

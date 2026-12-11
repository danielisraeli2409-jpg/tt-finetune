"""Preserve actual frozen rotary placement for the four-boundary TT contract.

Reuse the existing admitted BF16 module initializer. Host libm is not the
selected producer when actual compiler options disable CPU constant evaluation.
No attention/norm arithmetic, data, optimizer, model-name or sequence dispatch.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import torch

from .compiled_bf16_rotary_materialization import (
    compiled_bf16_tt_rotary_provider,requires_tt_rotary_materialization,rotary_materialization_reserve)


def bind_four_norm_rotary_placement(model,canonical,previous,profile,*,device,compile_options,memory_admission,
                                    materialize=None):
    from .dense_four_norm_profile import DenseFourNormCompiledProfile
    if torch.device(device).type!='xla' or not isinstance(profile,DenseFourNormCompiledProfile):
        return previous,{}
    if compile_options is not None and not isinstance(compile_options,dict):
        raise ValueError('four-boundary frozen placement needs actual selected compile options')
    options=None if compile_options is None else dict(compile_options)
    use_device_initializer=options is not None and requires_tt_rotary_materialization(options)
    audit=dict(dense_four_norm_frozen_rotary_compile_contract=dict(selected_worker_options=options,
        placement_binding_supplied=options is not None,
        selected_producer='actual_TT_BF16_module' if use_device_initializer else 'historical_CPU_module',
        no_model_or_sequence_dispatch=True,no_precision_option_change=True))
    if not use_device_initializer:return previous,audit
    if profile.canonical is not canonical or not callable(previous):
        raise ValueError('four-boundary frozen placement needs same-canonical actual shared producer')
    buckets=tuple(profile.sequence_buckets);memory=memory_admission
    from .dense_softcap_attention_memory import (FORWARD_INPUT_CONTRACT,SHARED_FROZEN_INPUT_CONTRACT,
        PHASED_HEAD_INPUT_CONTRACT,phased_head_gradient_selected)
    from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
    from .dense_softcap_output_storage import TYPED_OUTPUT_MEMORY_CONTRACTS,require_selected_memory
    if (not isinstance(memory,dict)
            or not (memory.get('contract')=='four_boundary_softcap_physical_update_loss_retained_caches_v1'
                or memory.get('contract') in (FORWARD_INPUT_CONTRACT,SHARED_FROZEN_INPUT_CONTRACT,PHASED_HEAD_INPUT_CONTRACT,*TYPED_OUTPUT_MEMORY_CONTRACTS)
                    and profile.physical_memory is memory
                    and memory.get('replay_checkpoint_schedule')==FORWARD_INPUT_CHECKPOINT_SCHEDULE)
            or memory.get('physical_sequence_buckets')!=list(buckets) or memory.get('physical_batch_size')!=profile.batch_size
            or memory.get('device_budget_unchanged') is not True):
        raise ValueError('four-boundary frozen initialization requires actual matching guarded physical packing')
    if memory['contract'] in TYPED_OUTPUT_MEMORY_CONTRACTS:
        require_selected_memory(memory,batch_size=profile.batch_size,buckets=buckets)
    if memory['contract']==PHASED_HEAD_INPUT_CONTRACT:
        phased_head_gradient_selected(memory)
    estimate,budget=memory.get('estimated_device_bytes'),memory.get('budget_bytes')
    if any(type(v) is not int or v<=0 for v in (estimate,budget)) or estimated_memory_rejected(estimate,budget):
        raise ValueError('four-boundary frozen initialization requires an admitted positive DRAM ledger')
    d=canonical.architecture;rotary_width=d.rope.rotary_dimension
    startup=rotary_materialization_reserve(head_dimension=rotary_width,hidden_features=d.hidden_size,sequence_buckets=buckets)
    if estimated_memory_rejected(max(estimate,startup),budget):
        raise MemoryError('four-boundary frozen rotary startup exceeds unchanged guarded DRAM; NOT measured capacity')
    from .execution_runtime import _rotary_owner
    rotary=_rotary_owner(model,canonical.mapping.decoder_path)
    if materialize is None:
        selected=compiled_bf16_tt_rotary_provider(rotary,previous,device=device,head_dimension=rotary_width,
            hidden_features=d.hidden_size,sequence_buckets=buckets)
    else:
        selected=materialize(rotary, previous, descriptor=d, sequence_buckets=buckets,
            batch_size=profile.batch_size, compile_options=options)
    def tables(sequence):
        if type(sequence)is int and sequence==32 and sequence not in buckets:
            return previous(sequence)  # Existing tiny HOST semantic probe only.
        return selected(sequence)
    tables.compiled_frozen_rotary_provenance=selected.compiled_frozen_rotary_provenance
    audit.update(dense_four_norm_rotary_initialization=dict(source_derived_reserve_bytes=startup,
        estimated_phase_MAX_not_SUM_bytes=max(estimate,startup),guarded_dram_bytes=budget,
        mutually_exclusive_with_decoder_upload_and_training=True,no_new_budget_or_runtime_reserve_credit=True,
        actual_rotary_width=rotary_width,physical_peak_proven=False),
        dense_four_norm_frozen_rotary_factory=selected.compiled_frozen_rotary_provenance)
    return tables,audit

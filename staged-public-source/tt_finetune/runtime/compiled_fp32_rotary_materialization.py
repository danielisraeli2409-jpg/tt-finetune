"""Frozen FP32 rotary constants for the actual non-CPU-folded TT contract.

Distinct from the qualified BF16 producer. Neither libm nor CPU model training
is an oracle for a device transcendental. Retain only CPU frozen constants after
executing the unchanged observed module, before decoder/head upload.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import copy
import hashlib

import torch

from .compiled_bf16_rotary_materialization import (
    requires_tt_rotary_materialization, rotary_materialization_reserve)
from .dense_compiled_rotary import compiled_scalar_rotary_provider

SAFE_BRANCH_CONTRACT = 'original_tt_safe_streamed_branch_reported_checkpoints_v1'


@torch.no_grad()
def compiled_fp32_tt_rotary_provider(model, canonical, previous, *, device, sequence_buckets):
    from .execution_runtime import _rotary_owner

    if torch.device(device).type != 'xla':
        raise ValueError('actual FP32 TT rotary materialization has no CPU fallback')
    # The libm result validates the actual caller grammar only.
    buckets = tuple(sequence_buckets)
    compiled_scalar_rotary_provider(model, canonical, previous, sequence_buckets=buckets)
    rotary = _rotary_owner(model, canonical.mapping.decoder_path)
    d = canonical.architecture
    cache, provenance = materialize_fp32_tt_rotary_tables(rotary, device=device,
        hidden_features=d.hidden_size, head_dimension=d.head_dimension, sequence_buckets=buckets)
    return fp32_rotary_provider_from_tables(previous, cache, provenance)


@torch.no_grad()
def materialize_fp32_tt_rotary_tables(rotary, *, device, hidden_features, head_dimension, sequence_buckets):
    device = torch.device(device)
    if device.type != 'xla':
        raise ValueError('actual FP32 TT rotary materialization has no CPU fallback')
    buckets = tuple(sequence_buckets)
    reserve = rotary_materialization_reserve(head_dimension=head_dimension,
        hidden_features=hidden_features, sequence_buckets=buckets)
    if any(True for _ in rotary.parameters()):
        raise NotImplementedError('FP32 frozen initialization does not represent learned rotary parameters')
    inv = rotary.inv_freq.detach().cpu().contiguous().clone()
    if (inv.dtype != torch.bfloat16 or inv.shape != (head_dimension // 2,)
            or not bool(torch.isfinite(inv).all()) or getattr(rotary, 'attention_scaling', None) != 1.0):
        raise ValueError('FP32 frozen initialization requires observed finite BF16 frequencies and unit amplitude')
    module_class = type(rotary).__module__ + '.' + type(rotary).__qualname__
    producer = copy.deepcopy(rotary).to(device)
    from .segmented_resident_engine import _device_data_leaves
    def retire(*ts): return _device_data_leaves(tuple(ts), allow_materialized_aliases=True)
    cache, digests = {}, {}
    for sequence in sorted(set(buckets)):
        if not torch.equal(rotary.inv_freq.detach().cpu().contiguous().view(torch.uint8), inv.view(torch.uint8)):
            raise NotImplementedError('FP32 frozen inverse frequency changed after admission')
        hidden, positions = retire(torch.zeros(1, sequence, hidden_features, dtype=torch.bfloat16).to(device),
            torch.arange(sequence).reshape(1, -1).to(device))
        result = producer(hidden, positions)
        if (not isinstance(result, tuple) or len(result) != 2 or any(
                t.device != device or t.dtype != torch.float32 or t.shape != (1, sequence, head_dimension)
                for t in result)):
            raise ValueError('actual frozen FP32 producer changed its admitted shape/dtype/device contract')
        result = retire(*result)
        values = tuple(t.detach().cpu().contiguous() for t in result)
        if any(not bool(torch.isfinite(t).all()) for t in values):
            raise ValueError('actual frozen FP32 producer returned nonfinite constants')
        cache[sequence] = values
        digests[str(sequence)] = {name: hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()
            for name, t in zip(('cosine', 'sine'), values, strict=True)}
    provenance = dict(
        contract='original_TT_actual_module_FP32_rotary_materialization_v1', actual_rotary_module_class=module_class,
        physical_sequence_buckets=sorted(cache), inverse_frequency_dtype='torch.bfloat16',
        phase_dtype='torch.float32', output_dtype='torch.float32', unit_amplitude=True,
        actual_CPU_vector_producer_grammar_verified=True, frozen_table_hashes=digests,
        TT_module_executed_no_grad=True, startup_constant_roundtrip_NOT_CPU_model_training=True,
        retained_XLA_module_or_outputs=False, initialization_before_decoder_upload=True,
        source_derived_startup_reserve_bytes=reserve, numerical_model_acceptance=False)
    return cache, provenance


def fp32_rotary_provider_from_tables(previous, cache, provenance):
    # No device module/operands/outputs are captured by the returned closure.
    def tables(sequence):
        if type(sequence) is not int or sequence not in cache:
            if type(sequence) is int and sequence == 32:
                return previous(sequence)  # Existing tiny HOST consumer probe only.
            raise ValueError('FP32 frozen rotary requested outside its admitted physical buckets')
        return cache[sequence]
    tables.compiled_frozen_rotary_provenance = provenance
    return tables


def bind_dense_fp32_rotary_placement(model, canonical, previous, historical, *, device,
        numerical_contract, compile_options, sequence_buckets, memory_admission, batch_size=1,
        materializer=None):
    """Narrow existing numerical owner; no sequence/checkpoint dispatch.

    Legacy callers and other qualified replay owners keep their old producer.
    The actual public worker supplies selected compile options explicitly.
    """
    if numerical_contract != SAFE_BRANCH_CONTRACT or torch.device(device).type != 'xla':
        return historical, {}
    if compile_options is not None and not isinstance(compile_options, dict):
        raise ValueError('FP32 frozen placement needs the actual selected compile-options dictionary')
    options = None if compile_options is None else dict(compile_options)
    materialize = options is not None and requires_tt_rotary_materialization(options)
    audit = dict(dense_frozen_rotary_compile_contract=dict(selected_worker_options=options,
        placement_binding_supplied=options is not None,
        selected_producer='actual_TT_FP32_module' if materialize else 'historical_scalar_libm',
        no_model_or_sequence_dispatch=True, no_precision_option_change=True))
    if not materialize:
        return historical, audit
    buckets = tuple(sequence_buckets)
    memory = memory_admission
    if (type(batch_size) is not int or batch_size <= 0
            or not isinstance(memory, dict) or memory.get('numerical_engine_contract') != numerical_contract
            or memory.get('physical_sequence_buckets') != list(buckets)
            or type(memory.get('physical_batch_size')) is not int
            or memory.get('physical_batch_size') != batch_size):
        raise ValueError('FP32 TT initialization requires actual matching CPU-packing memory admission')
    estimate, budget = memory.get('estimated_device_bytes'), memory.get('budget_bytes')
    runtime = memory.get('runtime_reserve_bytes')
    if any(type(v) is not int or v <= 0 for v in (estimate, budget, runtime)) or estimated_memory_rejected(estimate,budget):
        raise ValueError('FP32 TT initialization requires an admitted positive guarded DRAM ledger')
    d = canonical.architecture
    startup = rotary_materialization_reserve(head_dimension=d.head_dimension,
        hidden_features=d.hidden_size, sequence_buckets=buckets)
    peak = max(estimate, startup + runtime)
    if estimated_memory_rejected(peak,budget):
        raise MemoryError('FP32 frozen rotary startup exceeds unchanged guarded DRAM; NOT measured capacity proof')
    audit['dense_rotary_initialization'] = dict(source_derived_reserve_bytes=startup,
        runtime_reserve_bytes=runtime, mutually_exclusive_with_decoder_upload_and_training=True,
        estimated_phase_max_bytes=peak, guarded_dram_bytes=budget, physical_peak_proven=False,
        physical_batch_size=batch_size, frozen_table_batch_size=1)
    # Position tables are shared across examples. Keep the unchanged B1 TT
    # producer/reserve; the admitted training ledger above must match actual B.
    from .segmented_resident_engine import building_symbolic_streamed_graph

    if building_symbolic_streamed_graph():
        if materializer is None:
            raise ValueError('Symbolic FP32 rotary needs its leased frozen initializer outside the training graph')
        from .execution_runtime import _rotary_owner

        # The dense executor already checked the loaded caller grammar when
        # building historical. Only the original TT producer runs externally.
        selected = materializer(_rotary_owner(model, canonical.mapping.decoder_path), previous,
            descriptor=d, sequence_buckets=buckets, batch_size=batch_size, compile_options=options)
    else:
        selected = compiled_fp32_tt_rotary_provider(model, canonical, previous,
            device=device, sequence_buckets=buckets)
    audit['dense_frozen_rotary_factory'] = selected.compiled_frozen_rotary_provenance
    return selected, audit

"""Frozen BF16 constants from the actual admitted rotary module on TT.

Host libm and the compiled TT transcendental producer need not round to the
same BF16 word. This initialization is not model training or a new oracle:
execute the observed frozen module, then retain only CPU constant tables.
Call only AFTER actual CPU-packing memory admission, before decoder upload.
"""
import copy
import hashlib
import torch

from .dense_compiled_rotary import validate_compiled_bf16_rotary


def requires_tt_rotary_materialization(compile_options):
    """Preserve the qualified producer for the ACTUAL compile placement.

    A runtime position operand prevents CPU folding in a standalone TT module.
    It cannot replace the historical scalar constant producer when folding is
    enabled. Use device transcendentals only for explicit CPU-fold disabling;
    neither a model name nor a guessed sequence threshold selects this path.
    """
    if not isinstance(compile_options,dict):
        raise ValueError('frozen rotary needs the actual selected compile-options dictionary')
    enabled=compile_options.get('enable_const_eval_on_cpu',True)
    if type(enabled) is not bool:
        raise ValueError('CPU constant-evaluation selection must be boolean')
    return not enabled


def rotary_materialization_reserve(*,head_dimension,hidden_features,sequence_buckets):
    buckets=tuple(sequence_buckets)
    if (any(type(v) is not int or v<=0 for v in (head_dimension,hidden_features))
            or head_dimension%2 or not buckets
            or any(type(s) is not int or s<32 or s%32 or s>=2**31 for s in buckets)):
        raise ValueError('frozen TT rotary reservation needs actual tiled buckets and feature geometry')
    # Conservative linear allowance: actual BF16 dummy/transport, integer
    # positions, FP32 phase/broadcast/transpose/cos/sin and output copies.
    # Initialization is finished before decoder weights/destinations upload;
    # its phase peak is a MAX with training, not an all-layer sum.
    return max(64*s*head_dimension+4*s*hidden_features+16*s+64*head_dimension for s in buckets)


@torch.no_grad()
def compiled_bf16_tt_rotary_provider(rotary,previous,*,device,head_dimension,hidden_features,sequence_buckets):
    device=torch.device(device)
    if device.type!='xla':
        raise ValueError('actual TT frozen rotary materialization requires an XLA device, not a CPU fallback')
    sequence_buckets=tuple(sequence_buckets)
    reserve=rotary_materialization_reserve(head_dimension=head_dimension,hidden_features=hidden_features,
        sequence_buckets=sequence_buckets)
    if not isinstance(rotary,torch.nn.Module) or any(True for _ in rotary.parameters()):
        raise NotImplementedError('frozen rotary materialization does not represent learned rotary parameters')
    # Validate the same grammar without materializing unused scalar-libm tables.
    inv, sequence_buckets=validate_compiled_bf16_rotary(rotary,previous,head_dimension=head_dimension,
        sequence_buckets=sequence_buckets)
    original_module_class=type(rotary).__module__+'.'+type(rotary).__qualname__
    from .worker_fences import current_observer, observe, rotary_values
    observer = current_observer()
    if observer is not None:
        observer.begin_rotary(rotary, inv, head_dimension, hidden_features, sequence_buckets)
    observe("rotary")
    producer=copy.deepcopy(rotary).to(device)
    from .segmented_resident_engine import _device_data_leaves
    def retire(*ts):return _device_data_leaves(tuple(ts),allow_materialized_aliases=True)
    cache={};digests={}
    for sequence in sequence_buckets:
        if not torch.equal(rotary.inv_freq.detach().cpu().contiguous().view(torch.uint8),inv.view(torch.uint8)):
            raise NotImplementedError('frozen rotary frequency mutated after CPU admission')
        hidden,positions=retire(torch.zeros(1,sequence,hidden_features,dtype=torch.bfloat16).to(device),
            torch.arange(sequence).reshape(1,-1).to(device))
        result=producer(hidden,positions)
        if (not isinstance(result,tuple) or len(result)!=2 or any(
                t.device!=device or t.dtype!=torch.bfloat16 or t.shape!=(1,sequence,head_dimension) for t in result)):
            raise ValueError('actual TT rotary producer changed its admitted BF16 shape/device contract')
        result=retire(*result)
        values=tuple(t.detach().cpu().contiguous() for t in result)
        values=rotary_values(sequence,values)
        if values is None:
            # The component-only walk ends before any decoder can consume
            # mock bytes. The real component has checked and saved its bytes.
            observe("tables", sequence)
            continue
        if any(not bool(torch.isfinite(t).all()) for t in values):
            raise ValueError('actual TT frozen rotary producer returned nonfinite constants')
        cache[sequence]=values
        observe("tables",sequence)
        digests[str(sequence)]={name:hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()
            for name,t in zip(('cosine','sine'),values,strict=True)}
    if observer is not None:
        observer.finish_rotary(device, retire)
    if set(cache) != set(sequence_buckets):
        raise ValueError("Incomplete numerical rotary tables")
    # Do not retain an XLA module/output or a self-referencing closure in the
    # returned provider. All device initialization temporaries die here.
    def tables(sequence):
        if type(sequence) is not int or sequence not in cache:
            raise ValueError('TT frozen rotary requested outside its actual physical bucket plan')
        return cache[sequence]
    tables.compiled_frozen_rotary_provenance=dict(contract='original_TT_actual_module_BF16_rotary_materialization_v1',
        actual_rotary_module_class=original_module_class,physical_sequence_buckets=sorted(cache),
        inverse_frequency_dtype='torch.bfloat16',phase_dtype='torch.float32',output_dtype='torch.bfloat16',
        unit_amplitude=True,actual_CPU_vector_producer_grammar_verified=True,
        CPU_scalar_libm_tables_materialized=False,
        frozen_table_hashes=digests,TT_module_executed_no_grad=True,
        startup_constant_roundtrip_NOT_CPU_model_training=True,retained_XLA_module_or_outputs=False,
        initialization_before_decoder_upload=True,source_derived_startup_reserve_bytes=reserve,
        numerical_model_acceptance=False,no_attention_math_or_precision_change=True)
    return tables

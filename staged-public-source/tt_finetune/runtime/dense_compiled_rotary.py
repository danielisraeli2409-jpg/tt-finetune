"""Frozen scalar-libm constant producer of the original compiled TT contract.

CPU constant evaluation is NOT CPU model training or a new byte reference.
This opt-in producer preserves already-cast BF16 inverse frequencies and F32
phase construction, and uses separate cosf/sinf calls rather than vector Torch
transcendentals. Unit amplitude/full split-half semantics are owned by its
caller; other positional semantics must not silently select this producer.
"""
import ctypes
import ctypes.util

import torch


@torch.no_grad()
def scalar_compiled_rotary_tables(inv_frequency, sequence):
    if (inv_frequency.device.type != 'cpu' or inv_frequency.ndim != 1
            or inv_frequency.dtype != torch.bfloat16 or type(sequence) is not int
            or sequence < 1 or inv_frequency.numel() == 0
            or not torch.isfinite(inv_frequency).all()):
        raise ValueError('compiled scalar rotary requires actual finite CPU BF16 inverse frequencies')
    name = ctypes.util.find_library('m')
    if name is None:
        raise RuntimeError('compiled scalar rotary requires the host libm constant producer')
    library = ctypes.CDLL(name)
    functions = library.cosf, library.sinf
    for function in functions:
        function.argtypes = [ctypes.c_float]
        function.restype = ctypes.c_float
    phase = (torch.arange(sequence, dtype=torch.float32).reshape(-1, 1)
        * inv_frequency.float().reshape(1, -1)).contiguous()
    phases = phase.reshape(-1).tolist()
    shape = (sequence, inv_frequency.numel())
    values = []
    for function in functions:
        half = torch.tensor([function(value) for value in phases], dtype=torch.float32).reshape(shape)
        values.append(torch.cat((half, half), dim=-1).unsqueeze(0).contiguous())
    return tuple(values)


def compiled_scalar_rotary_provider(model, canonical, previous, *, sequence_buckets):
    """Validate the actual frozen producer before selecting scalar libm tables.

    The physical table comparison checks the represented phase/constant grammar
    against the actual module. It is NOT native/CPU training equality. Tiny CPU
    admission probes retain their original provider. No hardcoded checkpoint,
    expected inverse-frequency values, absolute paths or external reports.
    """
    from .execution_runtime import _rotary_owner
    from .dense_fp32_split_position import observe_fp32_split_position
    d = canonical.architecture
    buckets = tuple(sequence_buckets)
    if not callable(previous) or not d.rope.uses_rope or d.rope.rotary_dimension != d.head_dimension:
        raise ValueError('compiled rotary requires actual shared full-width split-half tables')
    rotary = _rotary_owner(model, canonical.mapping.decoder_path)
    inv = rotary.inv_freq.detach().cpu().contiguous().clone()
    if (inv.dtype != torch.bfloat16 or inv.shape != (d.head_dimension//2,)
            or getattr(rotary, 'attention_scaling', None) != 1.0):
        raise NotImplementedError('compiled scalar rotary requires actual BF16 frequencies and unit amplitude')
    for layer in canonical.mapping.layers:
        observe_fp32_split_position(model.get_submodule(layer.attention_path),
            head_dimension=d.head_dimension, rotary_dimension=d.rope.rotary_dimension)
    cache = {}
    for sequence in buckets:
        actual = previous(sequence)
        if (not isinstance(actual, tuple) or len(actual) != 2
                or any(v.shape != (1, sequence, d.head_dimension) or v.dtype != torch.float32
                    or v.device.type != 'cpu' or not torch.isfinite(v).all() for v in actual)):
            raise ValueError('actual frozen rotary tables do not represent the compiled FP32 contract')
        if not torch.equal(inv.view(torch.uint8), rotary.inv_freq.detach().cpu().contiguous().view(torch.uint8)):
            raise NotImplementedError('dynamic inverse-frequency mutation needs its own compiled producer contract')
        phase = torch.arange(sequence, dtype=torch.float32)[:, None] * inv.float()[None, :]
        embedding = torch.cat((phase, phase), -1).unsqueeze(0)
        vector = embedding.cos(), embedding.sin()
        if any(not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
            for a,b in zip(actual, vector, strict=True)):
            raise NotImplementedError('actual frozen rotary producer differs from represented F32 phase/cos/sin grammar')
        cache[sequence] = scalar_compiled_rotary_tables(inv, sequence)

    def tables(sequence):
        if sequence not in cache:
            # Public admission uses a tiny actual-consumer CPU probe. It is
            # not an extra physical bucket or a new numerical qualification.
            if sequence == 32:
                return previous(sequence)
            raise ValueError('compiled rotary requested a bucket outside its admitted physical plan')
        return cache[sequence]
    return tables


def validate_compiled_bf16_rotary(rotary, previous, *, head_dimension, sequence_buckets):
    """Verify the shared BF16 rotary grammar independently of its placement."""
    if (not callable(previous) or type(head_dimension) is not int or head_dimension<=0
            or head_dimension%2 or not isinstance(getattr(rotary,'inv_freq',None),torch.Tensor)):
        raise ValueError('compiled BF16 rotary requires an observed frozen full-width producer')
    if rotary.inv_freq.device.type!='cpu':
        raise NotImplementedError('compiled BF16 rotary preparation must precede device transfer')
    inv=rotary.inv_freq.detach().cpu().contiguous().clone()
    if (inv.dtype!=torch.bfloat16 or inv.shape!=(head_dimension//2,)
            or not torch.isfinite(inv).all() or getattr(rotary,'attention_scaling',None)!=1.0):
        raise NotImplementedError('compiled BF16 rotary requires actual BF16 frequencies and unit amplitude')
    buckets=tuple(sequence_buckets)
    if not buckets or any(type(s) is not int or s<32 or s%32 for s in buckets):
        raise ValueError('compiled BF16 rotary requires actual tiled physical buckets')
    buckets = tuple(sorted(set(buckets)))
    for sequence in buckets:
        actual=previous(sequence)
        if (not isinstance(actual,tuple) or len(actual)!=2 or any(v.shape!=(1,sequence,head_dimension)
                or v.dtype!=torch.bfloat16 or v.device.type!='cpu' or not torch.isfinite(v).all() for v in actual)):
            raise ValueError('actual frozen rotary outputs do not represent the compiled BF16 contract')
        current=rotary.inv_freq.detach().cpu().contiguous()
        if (current.dtype!=inv.dtype or current.shape!=inv.shape
                or not torch.equal(inv.view(torch.uint8),current.view(torch.uint8))
                or getattr(rotary,'attention_scaling',None)!=1.0):
            raise NotImplementedError('mutable rotary frequency/amplitude needs a separate compiled contract')
        phase=torch.arange(sequence,dtype=torch.float32)[:,None]*inv.float()[None,:]
        embedding=torch.cat((phase,phase),-1).unsqueeze(0)
        vector=embedding.cos().bfloat16(),embedding.sin().bfloat16()
        if any(not torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
                for a,b in zip(actual,vector,strict=True)):
            raise NotImplementedError('actual BF16 rotary producer differs from represented F32 phase/cos/sin grammar')
    return inv, buckets


def compiled_bf16_scalar_rotary_provider(rotary, previous, *, head_dimension, sequence_buckets):
    """Materialize the original scalar-libm BF16 constant tables."""
    inv, buckets = validate_compiled_bf16_rotary(rotary, previous,
        head_dimension=head_dimension, sequence_buckets=sequence_buckets)
    cache = {sequence: tuple(v.bfloat16().contiguous()
                             for v in scalar_compiled_rotary_tables(inv, sequence))
             for sequence in buckets}

    def tables(sequence):
        if type(sequence) is not int or sequence not in cache:
            raise ValueError('compiled BF16 rotary requested outside its actual physical bucket plan')
        return cache[sequence]
    tables.compiled_frozen_rotary_provenance=dict(contract='original_TT_scalar_libm_BF16_rotary_v1',
        physical_sequence_buckets=sorted(cache),inverse_frequency_dtype='torch.bfloat16',
        phase_dtype='torch.float32',output_dtype='torch.bfloat16',unit_amplitude=True,
        actual_CPU_vector_producer_grammar_verified=True,CPU_constant_preparation_NOT_CPU_training=True,
        no_attention_math_or_precision_change=True,numerical_model_acceptance=False)
    return tables

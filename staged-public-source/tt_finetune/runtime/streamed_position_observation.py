"""Actual tiny Q/K consumer observation for split-half RoPE versus NoPE.

Structural CPU evidence only. Projection/norm stubs isolate positional behavior;
they do not qualify projection or normalization mathematics. Unknown transforms
fail closed. No model identity, config flag, helper name or support list selects
the mode. Existing default Flash/normalization admission remains separate.
"""
from dataclasses import dataclass
import hashlib
import inspect

import torch
from torch import nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from tt_finetune.runtime.dense_input_edges import _isolated_modules
from tt_finetune.kernels.full_attention_exact_math import rotate_half


@dataclass(frozen=True)
class StreamedPositionContract:
    mode: str
    rotary_dimension: int
    caller_sha256: str
    observed_tokens: int = 2

    def __post_init__(self):
        if (self.mode not in ('split_half_rope', 'none')
                or type(self.rotary_dimension) is not int
                or (self.mode == 'none' and self.rotary_dimension != 0)
                or (self.mode == 'split_half_rope' and (self.rotary_dimension <= 0 or self.rotary_dimension % 2))
                or len(self.caller_sha256) != 64 or any(c not in '0123456789abcdef' for c in self.caller_sha256)
                or type(self.observed_tokens) is not int or self.observed_tokens < 2):
            raise ValueError('position contract requires its represented actual consumer probe')

    def provenance(self):
        return dict(mode=self.mode, rotary_dimension=self.rotary_dimension,
            caller_sha256=self.caller_sha256, observed_tokens=self.observed_tokens,
            contract='actual_sdpa_qk_two_table_position_probe_v1',
            normalization_math_qualified=False, native_numerical_accepted=False)


def _words_equal(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
        and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def _tags(heads, dimension, role, tokens):
    channel = (torch.arange(dimension).remainder(11).float()-5)/8
    channel = channel + {'q':0., 'k':.25, 'v':.5}[role]
    # Non-identity channel/head tags expose rotary pairing, GQA grouping and
    # sequence reshaping; signed zero remains part of the NoPE byte boundary.
    channel[0], channel[1] = 0., -0.
    value = (channel.unsqueeze(0) + torch.arange(tokens).remainder(2).reshape(-1, 1)*.125).bfloat16()
    # Addition above is probe construction only; restore negative-zero tags
    # explicitly so transport comparisons still test the actual bit contract.
    value = (value.reshape(1,tokens,1,dimension)
        + torch.arange(heads).reshape(1,1,heads,1)*.03125).bfloat16()
    value[:,::2,:,0], value[:,::2,:,1] = 0., -0.
    return value.contiguous()


def _consumer_kv_reference(reference, *, consumer_heads, query_heads):
    """Represent either compact KV operands or exact grouped pre-SDPA copies.

    Some actual callers repeat K/V themselves; others delegate GQA to SDPA.
    Head count alone does not admit a transform: subsequent byte comparisons
    validate every head's actual values against these independent tags.
    """
    kv_heads = reference.shape[1]
    if consumer_heads == kv_heads:
        return reference
    if consumer_heads == query_heads and query_heads % kv_heads == 0:
        return reference.repeat_interleave(query_heads//kv_heads,dim=1)
    raise ValueError('position observation does not own actual KV consumer geometry')


class _Projection(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value.reshape(1, value.shape[1], -1)

    def forward(self, value):
        if value.shape[:2] != self.value.shape[:2] or value.dtype != torch.bfloat16 or value.device.type != 'cpu':
            raise ValueError('position observation requires its tiny CPU BF16 projection caller')
        return self.value.clone()


class _PositionObserved(Exception):
    pass


class _CaptureSDPA(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.operands = None

    def __torch_function__(self, function, types, args=(), kwargs=None):
        if function is F.scaled_dot_product_attention:
            if len(args) < 3:
                raise ValueError('position observation requires explicit actual SDPA Q/K/V operands')
            self.operands = tuple(value.detach().clone() for value in args[:3])
            raise _PositionObserved()
        return function(*args, **(kwargs or {}))


def _replace(view, path, module):
    parent, _, name = path.rpartition('.')
    owner = view.get_submodule(parent) if parent else view
    if name not in owner._modules:
        raise ValueError('position stub requires an actual mapped child module')
    owner._modules[name] = module


def observe_streamed_position(model, layer_map, *, query_heads, kv_heads,
        head_dimension, hidden_dimension, rotary_dimension, tokens=2):
    if (not 0 < rotary_dimension <= head_dimension or rotary_dimension % 2
            or query_heads <= 0 or kv_heads <= 0 or query_heads % kv_heads
            or type(tokens) is not int or tokens < 2):
        raise ValueError('position observation requires explicit split-half query/key geometry')
    attention = model.get_submodule(layer_map.attention_path)
    method = inspect.unwrap(getattr(attention.forward, '__func__', attention.forward))
    caller_sha = hashlib.sha256(inspect.getsource(method).encode()).hexdigest()
    base = {role:_tags(query_heads if role == 'q' else kv_heads, head_dimension, role, tokens)
        for role in ('q', 'k', 'v')}
    expected = {role:value.transpose(1, 2) for role, value in base.items()}
    captures = []
    consumer_references = []
    for rotated in (False, True):
        view = _isolated_modules(attention)
        view.train()
        for role in ('q', 'k', 'v'):
            projection = layer_map.projection(role)
            path = projection.path.removeprefix(layer_map.attention_path+'.')
            _replace(view, path, _Projection(base[role]))
        # Only isolate mapped pre-position normalizers. Their axis/rounding/
        # affine contracts must still be validated by packing/native owners.
        for path in (layer_map.query_norm_path, layer_map.key_norm_path):
            if path is not None:
                _replace(view, path.removeprefix(layer_map.attention_path+'.'), nn.Identity())
        cosine = torch.full((1, tokens, rotary_dimension), 0. if rotated else 1., dtype=torch.bfloat16)
        sine = torch.full_like(cosine, 1. if rotated else 0.)
        inputs = dict(hidden_states=torch.zeros(1, tokens, hidden_dimension, dtype=torch.bfloat16),
            attention_mask=None, position_embeddings=(cosine, sine), position_ids=torch.arange(tokens).reshape(1, tokens),
            cache_position=torch.arange(tokens), past_key_value=None, past_key_values=None,
            use_cache=False, output_attentions=False, head_mask=None, layer_head_mask=None)
        signature = inspect.signature(view.forward)
        missing = [name for name, parameter in signature.parameters.items()
            if parameter.default is inspect.Parameter.empty
            and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD) and name not in inputs]
        if missing:
            raise ValueError(f'unrepresented actual positional caller inputs: {missing}')
        capture = _CaptureSDPA()
        try:
            with torch.random.fork_rng(devices=[]), torch.no_grad(), capture:
                view(**{name:inputs[name] for name in signature.parameters if name in inputs})
        except _PositionObserved:
            pass
        if capture.operands is None:
            raise ValueError('position mode is UNKNOWN: actual SDPA operands not observed')
        key, value = capture.operands[1:]
        if key.ndim != 4 or value.shape != key.shape:
            raise ValueError('position observation does not own actual KV consumer geometry')
        reference = dict(expected)
        for role in ('k','v'):
            reference[role] = _consumer_kv_reference(expected[role],
                consumer_heads=key.shape[1],query_heads=query_heads)
        if not _words_equal(value, reference['v']):
            raise ValueError('position observation does not own actual value transformation')
        captures.append(capture.operands[:2])
        consumer_references.append(reference)
    if all(_words_equal(value, reference[role]) for capture,reference in zip(captures,consumer_references)
            for role, value in zip(('q', 'k'), capture)):
        return StreamedPositionContract('none', 0, caller_sha, tokens)
    rope_expected = []
    # Even identity-table RoPE has observable multiply/add signed-zero
    # boundaries; it must NOT be treated as a byte-preserving NoPE copy.
    for rotated,reference in zip((False,True),consumer_references):
        rope_expected.append({role:torch.cat((
            value[..., :rotary_dimension]*(0 if rotated else 1)
            + rotate_half(value[..., :rotary_dimension])*(1 if rotated else 0),
            value[..., rotary_dimension:]), dim=-1)
            for role, value in reference.items() if role in ('q', 'k')})
    if all(_words_equal(value, reference[role]) for capture, reference in zip(captures, rope_expected)
            for role, value in zip(('q', 'k'), capture)):
        return StreamedPositionContract('split_half_rope', rotary_dimension, caller_sha, tokens)
    raise ValueError('position mode is UNKNOWN: actual Q/K is neither NoPE nor represented split-half RoPE')


def observe_streamed_model_positions(model, mapping, *, head_dimension, rotary_dimension, tokens=2):
    contracts = []
    for layer in mapping.layers:
        query, key = layer.projection('q'), layer.projection('k')
        if query.output_features % head_dimension or key.output_features % head_dimension:
            raise ValueError('position observation requires complete actual query/key head geometry')
        contracts.append(observe_streamed_position(model, layer,
            query_heads=query.output_features//head_dimension, kv_heads=key.output_features//head_dimension,
            head_dimension=head_dimension, hidden_dimension=query.input_features,
            rotary_dimension=rotary_dimension, tokens=tokens))
    return tuple(contracts)


def bind_streamed_model_positions(model, mapping, *, head_dimension, rotary_dimension,
                                  physical_sequences, initial_sequence):
    """Observe the original caller and verify mixed modes at physical buckets."""
    geometry = dict(head_dimension=head_dimension, rotary_dimension=rotary_dimension)
    positions = observe_streamed_model_positions(model, mapping, **geometry)
    if any(contract.mode == 'none' for contract in positions):
        expected = tuple(contract.mode for contract in positions)
        for sequence in sorted(set(physical_sequences)):
            observed = observe_streamed_model_positions(model, mapping, tokens=sequence, **geometry)
            if tuple(contract.mode for contract in observed) != expected:
                raise ValueError('actual positional mode changes between physical buckets')
            if sequence == initial_sequence:
                positions = observed
    return positions

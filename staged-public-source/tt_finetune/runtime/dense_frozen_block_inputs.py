"""Capture actual value-independent block inputs at a full physical B/S bucket.

This is a producer-only host observation, NOT attention/position/native admission.
No family/argument-name dispatch or invented ALiBi slopes. Structural block
outputs stop all real attention/projection work. Actual tiny block callables
establish the represented return envelope first. All frozen tensor words are
captured at the requested physical geometry, shared once across layer bindings.
The default observation uses the all-ones physical mask. A prepared frame
binds its exact binary mask to every captured argument and subsequent use.
"""
from dataclasses import dataclass
import hashlib
import inspect

import torch
from torch import nn

from .dense_external_mask import _FrozenMaskFlow, _LiteralConstants, _producer_identity
from .dense_input_edges import _isolated_modules


def _words_sha256(value):
    if value.device.type != 'cpu' or value.requires_grad:
        raise ValueError('frozen block input needs an actual detached CPU tensor')
    digest = hashlib.sha256()
    digest.update(str((tuple(value.shape), str(value.dtype))).encode())
    words = value.contiguous().view(torch.uint8).reshape(-1)
    for start in range(0, words.numel(), 65536):
        digest.update(words[start:start+65536].numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class DenseFrozenBlockInputPlan:
    tokens: int
    producer_sha256: str
    tables: tuple
    bindings: tuple
    compiled_products: tuple=()
    batch_size: int=1
    frame_mask_sha256: str | None = None
    observed_arguments: tuple = ()

    def provenance(self):
        result=dict(contract='actual_full_bucket_frozen_block_inputs_v1', physical_tokens=self.tokens,
            producer_sha256=self.producer_sha256, physical_mask=(
                'all_ones_B1_unpadded_only' if self.batch_size==1 else 'all_ones_actual_batch_unpadded_only'),
            tables=[dict(index=index, shape=tuple(value.shape), dtype=str(value.dtype), sha256=checksum)
                for index, (checksum, value) in enumerate(self.tables)],
            bindings=self.bindings, positional_consumer_observed=False, native_accepted=False)
        if self.compiled_products:
            result['compiled_static_FP32_products']=[dict(table=index,**product.identity())
                for index,product in self.compiled_products]
        if self.batch_size!=1:
            result['physical_batch_size']=self.batch_size
        if self.frame_mask_sha256 is not None:
            result.update(contract='actual_frame_frozen_block_inputs_v1',
                          physical_mask='prepared_binary_frame', frame_mask_sha256=self.frame_mask_sha256)
        if self.observed_arguments:
            result['observed_arguments'] = self.observed_arguments
        return result

    def _check_frame(self, attention_mask):
        if self.frame_mask_sha256 is None and attention_mask is not None:
            raise ValueError('an explicit attention-mask frame requires a frame-bound observation')
        if self.frame_mask_sha256 is not None and (
                not isinstance(attention_mask, torch.Tensor)
                or _words_sha256(attention_mask) != self.frame_mask_sha256):
            raise ValueError('frozen block inputs require their exact prepared attention-mask frame')

    def argument(self, layer, name, *, attention_mask=None):
        self._check_frame(attention_mask)
        entries = dict(dict(self.bindings)[layer])
        kind, value = entries[name]
        if kind == 'rotary_pair':
            return tuple(self.tables[i][1] for i in value)
        return self.tables[value][1] if kind == 'table' else value

    def validate_integrity(self, *, attention_mask=None):
        self._check_frame(attention_mask)
        if type(self.batch_size) is not int or self.batch_size<=0:
            raise ValueError('frozen block inputs require a positive actual batch size')
        if any(_words_sha256(value) != checksum for checksum, value in self.tables):
            raise ValueError('captured frozen block input words changed after observation')
        if len({index for index,_product in self.compiled_products})!=len(self.compiled_products):
            raise ValueError('frozen product repeats one public table')
        for index,product in self.compiled_products:
            if type(index) is not int or not 0<=index<len(self.tables):
                raise ValueError('frozen product lost its actual public table index')
            product.validate(self.tables[index][1])


class _Projection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, hidden):
        return torch.zeros((*hidden.shape[:-1], self.width), dtype=hidden.dtype, device=hidden.device)


def _return_envelope(model, mapping, descriptor, *, batch_size=1):
    """Only output-envelope observation; zeros are NOT positional evidence."""
    view = _isolated_modules(model.get_submodule(mapping.path))
    view.train()
    for projection in mapping.projections:
        if not projection.path.startswith(mapping.path+'.'):
            raise ValueError('frozen input envelope needs actual mapped block projections')
        relative = projection.path[len(mapping.path)+1:]
        parent, _, attribute = relative.rpartition('.')
        owner = view.get_submodule(parent) if parent else view
        owner._modules[attribute] = _Projection(projection.output_features)
    source = torch.zeros(batch_size, 2, descriptor.hidden_size, dtype=torch.bfloat16)
    values = dict(hidden_states=source, attention_mask=None, head_mask=None, layer_head_mask=None,
        layer_past=None, past_key_value=None, past_key_values=None, use_cache=False, output_attentions=False,
        alibi=torch.zeros(batch_size*descriptor.attention_heads, 1, 2, dtype=torch.bfloat16),
        position_ids=torch.arange(2).reshape(1, 2).expand(batch_size,-1), cache_position=torch.arange(2),
        position_embeddings=(torch.ones(batch_size, 2, descriptor.rope.rotary_dimension, dtype=torch.bfloat16),
                             torch.zeros(batch_size, 2, descriptor.rope.rotary_dimension, dtype=torch.bfloat16)))
    signature = inspect.signature(view.forward)
    missing = [name for name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty and name not in values
        and parameter.kind not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL)]
    if missing:
        raise ValueError(f'unrepresented required frozen-input envelope arguments: {missing}')
    flow = _FrozenMaskFlow(model, torch.zeros(batch_size, 2, dtype=torch.int64), torch.ones(batch_size, 2, dtype=torch.int64))
    with torch.random.fork_rng(devices=[]), torch.no_grad(), flow:
        output = view(**{name: values[name] for name in signature.parameters if name in values})
    payload = output[0] if isinstance(output, tuple) else output
    if (not isinstance(payload, torch.Tensor) or payload.shape != source.shape or payload.dtype != source.dtype
            or isinstance(output, tuple) and any(not isinstance(value, torch.Tensor) and value is not None for value in output[1:])):
        raise ValueError('frozen input probe has an unrepresented block return envelope')
    # Extra tuple outputs are unused under the actual requested no-cache/no-
    # attentions producer call. A caller that consumes them cannot proceed with
    # these structural None slots and must fail rather than invent values.
    return None if isinstance(output, torch.Tensor) else len(output)


class _AllInputsObserved(BaseException):
    pass


class _Block(nn.Module):
    def __init__(self, *, signature, envelope, mapping, tokens, batch_size, hidden_features, flow, pool, bindings, last,
                 observed_arguments, captured_calls, rotary_tables):
        super().__init__()
        self.signature, self.envelope, self.mapping = signature, envelope, mapping
        self.tokens, self.hidden_features, self.flow = tokens, hidden_features, flow
        self.batch_size = batch_size
        self.pool, self.bindings, self.last = pool, bindings, last
        self.observed_arguments = observed_arguments
        self.captured_calls = captured_calls
        self.rotary_tables = rotary_tables

    def forward(self, *args, **kwargs):
        actual = self.signature.bind(*args, **kwargs)
        actual.apply_defaults()
        if not set(self.observed_arguments).issubset(actual.arguments):
            raise ValueError('a requested frozen input is absent from the actual block call')
        source = actual.arguments.get('hidden_states')
        if (not isinstance(source, torch.Tensor) or source.shape != (self.batch_size, self.tokens, self.hidden_features)
                or source.dtype != torch.bfloat16 or self.mapping.index in self.bindings):
            raise ValueError('frozen input producer repeats/skips or changes actual block geometry')
        if self.captured_calls is not None:
            # Preserve the exact outer caller, including optional positional
            # tuples and non-None branch arguments. The evolving hidden input
            # is supplied independently by the original attention operand probe.
            hidden = actual.arguments["hidden_states"]
            actual.arguments["hidden_states"] = torch.zeros((), dtype=hidden.dtype).expand(hidden.shape)
            self.captured_calls[self.mapping.index] = (actual.args, actual.kwargs)
        entries = []
        for name, value in actual.arguments.items():
            if name == 'hidden_states' or (self.observed_arguments and name not in self.observed_arguments):
                continue
            parameter = self.signature.parameters[name]
            if parameter.kind in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL):
                if value:
                    raise ValueError('frozen input producer passes unrepresented variadic state')
                continue
            if isinstance(value, torch.Tensor):
                if self.flow.info(value)[0] or value.device.type != 'cpu' or value.requires_grad:
                    raise ValueError('actual frozen block input depends on token/activation/weight values')
                checksum = _words_sha256(value)
                found = next((index for index, (key, _tensor) in enumerate(self.pool) if key == checksum), None)
                if found is None:
                    found = len(self.pool)
                    self.pool.append((checksum, value.detach().clone()))
                entries.append((name, ('table', found)))
            elif (name == 'position_embeddings' and name in self.observed_arguments
                    and isinstance(value, tuple) and len(value) == 2):
                indices = []
                # The mask taint analysis deliberately treats module buffers (including
                # rotary frequencies) as unknown. Check both words against the actual
                # frozen rotary producer, evaluated without token or layer activations.
                for tensor, expected in zip(value, self.rotary_tables, strict=True):
                    if (not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu'
                            or tensor.requires_grad or _words_sha256(tensor) != expected):
                        raise ValueError("Rotary operands must be actual frozen position tables")
                    checksum = _words_sha256(tensor)
                    index = next((i for i, (key, _) in enumerate(self.pool) if key == checksum), None)
                    if index is None:
                        index = len(self.pool)
                        self.pool.append((checksum, tensor.detach().clone()))
                    indices.append(index)
                entries.append((name, ('rotary_pair', tuple(indices))))
            elif value is None or type(value) in (bool, int, float, str):
                entries.append((name, ('literal', value)))
            else:
                raise ValueError('frozen input producer passes unrepresented mutable/cache state')
        self.bindings[self.mapping.index] = tuple(entries)
        if self.last:
            raise _AllInputsObserved()
        result = torch.zeros_like(source)
        self.flow.remember(result, True)  # Do not launder an evolving activation.
        return result if self.envelope is None else (result, *(None for _ in range(self.envelope-1)))


def observe_dense_frozen_block_inputs(model, canonical, *, tokens, capture_compiled_products=False,
                                      batch_size=1, attention_mask=None, observed_arguments=(), _captured_calls=None):
    """Run the actual physical-frame producer and reject token-dependent inputs."""
    if (type(tokens) is not int or tokens < 2 or type(batch_size) is not int or batch_size<=0
            or not canonical.mapping.layers
            or canonical.global_projections or canonical.architecture.moe is not None
            or any(isinstance(module, nn.Embedding) and module.max_norm is not None for module in model.modules())):
        raise ValueError('frozen block input observation needs owned dense nonmutating physical geometry')
    if _captured_calls is not None and (type(_captured_calls) is not dict or _captured_calls or attention_mask is None):
        raise ValueError("frozen caller capture requires a fresh destination and an actual prepared frame")
    frame_sha256 = None
    if (not isinstance(observed_arguments, tuple)
            or any(type(name) is not str or not name or name == 'hidden_states' for name in observed_arguments)
            or len(set(observed_arguments)) != len(observed_arguments)
            or observed_arguments and attention_mask is None):
        raise ValueError('named frozen input observation requires actual frame-bound block arguments')
    if attention_mask is not None:
        if (not isinstance(attention_mask, torch.Tensor) or attention_mask.device.type != 'cpu'
                or tuple(attention_mask.shape) != (batch_size, tokens)
                or attention_mask.dtype not in (torch.int32, torch.int64, torch.bool)
                or not bool(((attention_mask == 0) | (attention_mask == 1)).all())):
            raise ValueError('frozen block observation requires a binary CPU attention-mask frame of the requested shape')
        frame_sha256 = _words_sha256(attention_mask)
    rotary_tables = ()
    if "position_embeddings" in observed_arguments:
        from .dense_executor import dense_rotary_provider
        provider = dense_rotary_provider(model, canonical)
        if not callable(provider):
            raise ValueError("Explicit position pairs need a shared frozen rotary producer")
        rotary_tables = tuple(_words_sha256(value) for value in provider(tokens))
    producer = _producer_identity(model, canonical)
    envelopes = {mapping.index: _return_envelope(model, mapping, canonical.architecture,batch_size=batch_size)
        for mapping in canonical.mapping.layers}
    variants = []
    for variant in (0, 1):
        view = _isolated_modules(model)
        view.train()
        ids = (torch.arange(batch_size*tokens).reshape(batch_size, tokens)*variant) % canonical.embedding_weight.shape[0]
        physical_mask = torch.ones_like(ids) if attention_mask is None else attention_mask.clone()
        if capture_compiled_products:
            from .dense_compiled_frozen_bias import FrozenProductFlow
            flow=FrozenProductFlow(view,ids,physical_mask)
        else:
            flow = _FrozenMaskFlow(view, ids, physical_mask)
        pool, bindings = [], {}
        for mapping in canonical.mapping.layers:
            parent, _, attribute = mapping.path.rpartition('.')
            owner = view.get_submodule(parent) if parent else view
            owner._modules[attribute] = _Block(signature=inspect.signature(model.get_submodule(mapping.path).forward),
                envelope=envelopes[mapping.index], mapping=mapping, tokens=tokens,batch_size=batch_size,
                hidden_features=canonical.architecture.hidden_size, flow=flow, pool=pool, bindings=bindings,
                last=mapping.index == len(canonical.mapping.layers)-1, observed_arguments=observed_arguments,
                captured_calls=_captured_calls if variant == 0 else None, rotary_tables=rotary_tables)
        try:
            with torch.random.fork_rng(devices=[]), torch.no_grad(), flow, _LiteralConstants(flow):
                view(input_ids=ids, attention_mask=physical_mask, use_cache=False, output_attentions=False)
        except _AllInputsObserved:
            pass
        if set(bindings) != set(range(len(canonical.mapping.layers))):
            raise ValueError('actual frozen input producer did not reach every mapped layer')
        if frame_sha256 is not None and _words_sha256(physical_mask) != frame_sha256:
            raise ValueError('actual frozen input producer mutated its prepared attention-mask frame')
        products=flow.for_tables(pool) if capture_compiled_products else ()
        variants.append(DenseFrozenBlockInputPlan(tokens, producer, tuple(pool), tuple(sorted(bindings.items())),products,
            batch_size=batch_size, frame_mask_sha256=frame_sha256, observed_arguments=observed_arguments))
        del view, flow
    if variants[0].provenance() != variants[1].provenance():
        raise ValueError('actual frozen block inputs depend on unrepresented token values')
    variants[0].validate_integrity(attention_mask=attention_mask)
    return variants[0]

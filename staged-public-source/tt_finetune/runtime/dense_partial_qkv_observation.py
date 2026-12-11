"""Observe ALL Q/K/V consumers of two actual partially fused projections.

Tiny diagnostic tags identify channel, head and token ordering. In eager
attention the QK score is replaced by a diagnostic zero so the actual PV
consumer can also be inspected; no training values or attention math are
qualified. SDPA operands are intercepted directly. Unknown transforms fail
closed. Existing fully fused/separate observers and execution are untouched.
"""
from dataclasses import dataclass
import inspect

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
import torch.nn.functional as F

from .dense_input_edges import _isolated_modules
from .dense_partial_qkv import PartialQKVLayout


class _Captured(BaseException):
    pass


def _tensors(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        return [item for child in value for item in _tensors(child)]
    if isinstance(value, dict):
        return [item for child in value.values() for item in _tensors(child)]
    return []


class _Consumers(TorchDispatchMode):
    # Arithmetic on projection tags is deliberately NOT treated as transport,
    # even x+0 or x*1, which can conceal signed-zero/cast boundaries.
    transport = frozenset('view reshape _unsafe_view alias detach clone contiguous transpose permute '
        'slice select split split_with_sizes unbind cat stack unsqueeze squeeze expand repeat'.split())

    def __init__(self, view):
        super().__init__()
        self.query = self.key = self.value = None
        self.kind = None
        self.tags, self.scores, self.retained, self.calls = {}, set(), [], []
        self.shared = {value.untyped_storage()._cdata for value in view.parameters()}

    def tag(self, tensor, role):
        self.tags[id(tensor)] = frozenset((role,))
        self.retained.append(tensor)
        self.calls.append(role)

    def matrix(self, left, right):
        if self.query is None:
            if not self.tags.get(id(left)) or not self.tags.get(id(right)):
                raise ValueError('Partial QKV score does not consume actual projection tags')
            self.query, self.key = left, right.transpose(-1, -2)
            self.kind = 'eager'
            shape = (*torch.broadcast_shapes(left.shape[:-2], right.shape[:-2]),
                     left.shape[-2], right.shape[-1])
            score = torch.zeros(shape, dtype=left.dtype, device=left.device)
            self.scores.add(id(score))
            self.retained.append(score)
            return score
        if id(left) not in self.scores or not self.tags.get(id(right)):
            raise ValueError('Partial QKV PV does not consume its score and actual value tags')
        self.value = right
        raise _Captured()

    def sdpa(self, query, key, value):
        if self.query is not None or any(not self.tags.get(id(item)) for item in (query, key, value)):
            raise ValueError('Partial QKV SDPA must consume all actual projection tags')
        self.query, self.key, self.value = query, key, value
        self.kind = 'sdpa'
        raise _Captured()

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        inputs = _tensors((args, kwargs))
        name = str(function)
        roles = frozenset(role for value in inputs for role in self.tags.get(id(value), ()))
        dependent = any(id(value) in self.scores for value in inputs)
        if function._schema.is_mutable and any(value.untyped_storage()._cdata in self.shared for value in inputs):
            raise ValueError('Partial QKV observation cannot mutate frozen parameters')
        if name == 'aten._local_scalar_dense.default' and (roles or dependent):
            raise ValueError('Partial QKV cannot infer value-dependent control flow')
        if name in ('aten.bmm.default', 'aten.mm.default', 'aten.matmul.default'):
            return self.matrix(*args[:2])
        if name == 'aten.baddbmm.default':
            return self.matrix(*args[1:3])
        if name.startswith('aten._scaled_dot_product_'):
            return self.sdpa(*args[:3])
        if roles and (function._schema.is_mutable or name.split('.')[1] not in self.transport):
            raise ValueError(f'Partial QKV has unrepresented tagged transform: {name}')
        result = function(*args, **kwargs)
        for value in _tensors(result):
            if roles:
                self.tags[id(value)] = roles
            if dependent:
                self.scores.add(id(value))
            if roles or dependent:
                self.retained.append(value)
        return result


class _Functions(TorchFunctionMode):
    def __init__(self, observer):
        super().__init__()
        self.observer = observer

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # Before any global four-dimensional matmul lowering override.
        if function is torch.matmul:
            return self.observer.matrix(*args[:2])
        if function is F.scaled_dot_product_attention:
            operands = args[:3] if len(args) >= 3 else tuple(kwargs[name] for name in ('query', 'key', 'value'))
            return self.observer.sdpa(*operands)
        return function(*args, **kwargs)


class _Projection(nn.Module):
    def __init__(self, role, width, offset, stride, observer):
        super().__init__()
        self.role, self.width, self.offset, self.stride, self.observer = role, width, offset, stride, observer

    def forward(self, hidden):
        if self.role in self.observer.calls:
            raise ValueError('Partial QKV projection is called more than once')
        channels = torch.arange(1, self.width+1, dtype=torch.float32)+self.offset
        tokens = torch.arange(hidden.shape[1], dtype=torch.float32)*self.stride
        batches = torch.arange(hidden.shape[0], dtype=torch.float32)*hidden.shape[1]*self.stride
        result = (tokens.reshape(1, -1, 1)+channels.reshape(1, 1, -1)+batches.reshape(-1, 1, 1)).clone()
        self.observer.tag(result, self.role)
        return result


@dataclass(frozen=True)
class PartialQKVObservation:
    layout: PartialQKVLayout | None
    reason: str
    observed_tokens: tuple[int, ...] = (2, 3)
    consumer_kind: str | None = None
    score_geometry: str | None = None


def _token_major(value, *, heads, query_heads, tokens, dimension, batch_size=1):
    if tuple(value.shape) == (batch_size, heads, tokens, dimension):
        return value.transpose(1, 2)
    if tuple(value.shape) == (batch_size*heads, tokens, dimension):
        return value.reshape(batch_size, heads, tokens, dimension).transpose(1, 2)
    if tuple(value.shape) == (batch_size, heads*tokens, dimension):
        return value.reshape(batch_size, heads, tokens, dimension).transpose(1, 2)
    if heads != query_heads and tuple(value.shape) == (batch_size, query_heads, tokens, dimension):
        grouped = value.reshape(batch_size, heads, query_heads//heads, tokens, dimension)
        compact = grouped[:, :, 0]
        if not torch.equal(value, compact.repeat_interleave(query_heads//heads, dim=1)):
            raise ValueError('Partial QKV repeated KV heads differ from exact grouped copies')
        return compact.transpose(1, 2)
    raise ValueError('Partial QKV score/PV operands have unrepresented logical geometry')


def observe_partial_qkv_layout(attention, *, projection_attributes, query_heads, kv_heads,
                               head_dimension, hidden_dimension, rotary_dimension=0, batch_size=1):
    """Actual isolated two-projection caller; no weights executed, no admission."""
    try:
        if not isinstance(projection_attributes, dict) or set(projection_attributes) not in ({'q', 'kv'}, {'qk', 'v'}):
            raise ValueError('Partial QKV needs two distinct actual mapped projection roles')
        attributes = tuple(projection_attributes.values())
        if (any(not isinstance(path, str) or not path for path in attributes)
                or len(set(attributes)) != 2 or type(hidden_dimension) is not int or hidden_dimension <= 0
                or type(rotary_dimension) is not int or not 0 <= rotary_dimension <= head_dimension
                or type(batch_size) is not int or batch_size <= 0):
            raise ValueError('Partial QKV requires unique mapped paths and valid hidden/rotary geometry')
        orders = (('concat_kv', 'concat_vk', 'head_interleaved_kv', 'head_interleaved_vk')
                  if 'kv' in projection_attributes else ('concat_qk', 'concat_kq', 'kv_grouped_qk', 'kv_grouped_kq'))
        prototype = PartialQKVLayout(orders[0], query_heads, kv_heads, head_dimension, tuple(projection_attributes))
        widths = prototype.widths
        matches = set(orders)
        call_order = None
        consumer = None
        for tokens in (2, 3):
            view = _isolated_modules(attention)
            view.train()
            observer = _Consumers(view)
            offset, tagged = 0, {}
            stride = sum(widths.values())+1
            if batch_size*tokens*stride >= 2**24:
                raise ValueError('Partial QKV diagnostic tags exceed exact FP32 integer geometry')
            for role in projection_attributes:
                path = projection_attributes[role]
                parent, _, leaf = path.rpartition('.')
                owner = view.get_submodule(parent) if parent else view
                if leaf not in owner._modules or not isinstance(owner._modules[leaf], nn.Module):
                    raise ValueError('Partial QKV requires existing mapped projection modules')
                projection = _Projection(role, widths[role], offset, stride, observer)
                owner._modules[leaf] = projection
                # Expected operands do not participate in the observed invocation.
                channels = torch.arange(1, widths[role]+1, dtype=torch.float32)+offset
                times = torch.arange(tokens, dtype=torch.float32)*stride
                batches = torch.arange(batch_size, dtype=torch.float32)*tokens*stride
                tagged[role] = (times.reshape(1, -1, 1)+channels.reshape(1, 1, -1)
                    +batches.reshape(-1, 1, 1))
                offset += widths[role]
            hidden = torch.zeros(batch_size, tokens, hidden_dimension)
            arguments = dict(hidden_states=hidden, residual=hidden, attention_mask=None,
                head_mask=None, layer_head_mask=None, layer_past=None, past_key_value=None, past_key_values=None,
                output_attentions=False, use_cache=False, cache_position=torch.arange(tokens),
                position_ids=torch.arange(tokens).reshape(1, -1).expand(batch_size, -1),
                position_embeddings=(torch.ones(batch_size, tokens, rotary_dimension), torch.zeros(batch_size, tokens, rotary_dimension)))
            signature = inspect.signature(view.forward)
            supplied = {name: arguments[name] for name in signature.parameters if name in arguments}
            if any(name not in supplied and parameter.default is inspect.Parameter.empty
                   and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
                   for name, parameter in signature.parameters.items()):
                raise ValueError('Partial QKV consumer has unrepresented required inputs')
            try:
                with torch.random.fork_rng(devices=[]), torch.no_grad(), observer, _Functions(observer):
                    view(**supplied)
            except _Captured:
                pass
            if any(value is None for value in (observer.query, observer.key, observer.value)):
                raise ValueError('Partial QKV must observe ALL actual Q/K/V score and PV consumers')
            shapes = tuple(tuple(value.shape) for value in (observer.query, observer.key, observer.value))
            if (kv_heads == 1 and shapes == ((batch_size, query_heads*tokens, head_dimension),
                                            (batch_size, tokens, head_dimension), (batch_size, tokens, head_dimension))):
                geometry = 'flattened_mqa'
            elif all(len(shape) == 4 for shape in shapes):
                geometry = 'head_major'
            elif all(len(shape) == 3 for shape in shapes):
                geometry = 'head_batched'
            else:
                raise ValueError('Partial QKV score/PV tensor geometry is not represented')
            current_consumer = (observer.kind, geometry)
            if consumer is not None and current_consumer != consumer:
                raise ValueError('Partial QKV consumer reduction geometry changes with token length')
            consumer = current_consumer
            current_order = tuple(observer.calls)
            if set(current_order) != set(projection_attributes) or len(current_order) != 2:
                raise ValueError('Partial QKV did not call both real projections exactly once')
            if call_order is not None and current_order != call_order:
                raise ValueError('Partial QKV projection call order changes with token geometry')
            call_order = current_order
            query, key, value = (_token_major(operand, heads=heads, query_heads=query_heads,
                tokens=tokens, dimension=head_dimension, batch_size=batch_size) for operand, heads in
                ((observer.query, query_heads), (observer.key, kv_heads), (observer.value, kv_heads)))
            valid = set()
            for ordering in matches:
                layout = PartialQKVLayout(ordering, query_heads, kv_heads, head_dimension, call_order)
                if all(torch.equal(actual, expected) for actual, expected in zip((query, key, value), layout.split(tagged))):
                    valid.add(ordering)
            matches &= valid
            if not matches:
                raise ValueError('Actual partial Q/K/V consumers do not match represented reversible storage')
        chosen = PartialQKVLayout(next(order for order in orders if order in matches),
                                 query_heads, kv_heads, head_dimension, call_order)
        if any(any(not torch.equal(first, second) for first, second in zip(chosen.split(tagged),
                PartialQKVLayout(order, query_heads, kv_heads, head_dimension, call_order).split(tagged))) for order in matches):
            raise ValueError('Partial consumer leaves distinct projection layouts ambiguous')
        return PartialQKVObservation(chosen, 'Actual Q/K/V consumers identify two reversible projection owners',
                                     consumer_kind=consumer[0], score_geometry=consumer[1])
    except (RuntimeError, TypeError, ValueError, AttributeError, KeyError) as error:
        return PartialQKVObservation(None, f'Partial consumer not represented: {type(error).__name__}: {error}')

"""Observe actual cached split-half position and token-major einsum consumers.

Tiny readonly host probes only, NOT native admission or numerical acceptance.
Buffer lineage and an actual five-input helper call identify table ownership;
no model/type/checkpoint name or invented shared rotary module is used.
Fused channels are independently tagged BEFORE position and key scaling.
"""
from dataclasses import dataclass, field
import hashlib
import inspect
import marshal
import sys
from types import CodeType, FunctionType

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules
from .dense_qkv import FusedQKVLayout


def _helper_code_identity(code):
    """Bind executable code, not a private model-cache deployment filename.

    Keep bytecode, constants, names, flags, line tables and nested helper code.
    Only normalize co_filename recursively; never mutate the actual callable.
    This is identity metadata, not a different position forward or adjoint.
    """
    return code.replace(co_filename='<cached-split-position-helper>', co_consts=tuple(
        _helper_code_identity(value) if isinstance(value, CodeType) else value
        for value in code.co_consts))


def observe_mapped_cached_split_position(model, canonical, *, layer, tokens):
    """Actual mapped cached caller, or None for a different positional interface.

    Absence never permits identity RoPE. The existing positional owner must
    still independently observe non-cached consumers or reject them.
    """
    descriptor = canonical.architecture.for_layer(layer)
    mapping = canonical.mapping.layers[layer]
    if not descriptor.rope.uses_rope or not any(p.role == 'qkv' for p in mapping.projections):
        return None
    projection = mapping.projection('qkv')
    return observe_cached_split_position(model.get_submodule(mapping.attention_path),
        projection_attribute=projection.path.removeprefix(mapping.attention_path+'.'),
        query_heads=descriptor.attention_heads, kv_heads=descriptor.kv_heads,
        head_dimension=descriptor.head_dimension, hidden_dimension=descriptor.hidden_size,
        rotary_dimension=descriptor.rope.rotary_dimension, tokens=tokens)


def _words(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
        and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def _sha(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _rotate(value):
    left, right = value.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def _reference(query, key, cosine, sine, positions):
    cosine = cosine.squeeze(1).squeeze(0)[positions].unsqueeze(1)
    sine = sine.squeeze(1).squeeze(0)[positions].unsqueeze(1)
    return (query*cosine+_rotate(query)*sine, key*cosine+_rotate(key)*sine)


@dataclass(frozen=True)
class CachedSplitPositionObservation:
    cosine: torch.Tensor = field(compare=False, repr=False)
    sine: torch.Tensor = field(compare=False, repr=False)
    source_attributes: tuple[str, str]
    helper_code_sha256: str
    cosine_sha256: str
    sine_sha256: str
    fused_layout: FusedQKVLayout
    head_dimension: int
    rotary_dimension: int
    observed_tokens: int
    query_heads: int
    kv_heads: int
    query_scale_operations: tuple[tuple[str, float], ...]
    key_scale_operations: tuple[tuple[str, float], ...]

    def tables(self, tokens):
        if (type(tokens) is not int or not 0 < tokens <= self.cosine.shape[2]
                or self.cosine.shape != self.sine.shape):
            raise ValueError('cached split position cannot extrapolate the actual frozen table ceiling')
        return (self.cosine[0, :, :tokens].contiguous(), self.sine[0, :, :tokens].contiguous())

    def provenance(self):
        return dict(contract='actual_cached_split_half_position_ids_token_major_einsum_v1',
            source_attributes=self.source_attributes, helper_code_sha256=self.helper_code_sha256,
            cosine_sha256=self.cosine_sha256, sine_sha256=self.sine_sha256,
            context_ceiling=self.cosine.shape[2], observed_tokens=self.observed_tokens,
            head_dimension=self.head_dimension, rotary_dimension=self.rotary_dimension,
            query_heads=self.query_heads, kv_heads=self.kv_heads,
            fused_ordering=self.fused_layout.ordering, fused_partitions=self.fused_layout.partitions,
            query_scale_operations=self.query_scale_operations, key_scale_operations=self.key_scale_operations,
            scalar_placement='after_actual_position_prefix_and_tail_concatenation',
            cpu_actual_helper_adjoint_checked=True, native_accepted=False,
            scope='tiny actual frozen-table/channel/helper observation only; NOT complete attention/model admission')


class _Reached(BaseException):
    pass


class _Projection(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, hidden_states):
        if hidden_states.shape[:2] != self.value.shape[:2]:
            raise ValueError('cached position probe projection changed token geometry')
        return self.value


class _Lineage(TorchDispatchMode):
    def __init__(self, buffers):
        super().__init__()
        self.tags = {id(value): ('table', name) for name, value in buffers.items()}
        self.retained = list(buffers.values())
        self.frames, self.calls = {}, []
        self.query_operations, self.key_operations = [], []
        self.soft = []
        self.soft_inputs = []
        self.score_additions = []

    def tag(self, value, role):
        self.tags[id(value)] = role
        self.retained.append(value)

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        role = self.tags.get(id(args[0])) if args and isinstance(args[0], torch.Tensor) else None
        if op._schema.is_mutable and any(isinstance(value, torch.Tensor)
                and isinstance(self.tags.get(id(value)), tuple)
                and self.tags[id(value)][0] == 'table' for value in args):
            raise ValueError('cached position observation requires readonly frozen tables')
        result = op(*args, **kwargs)
        if str(op) in ('aten.slice.Tensor', 'aten._to_copy.default', 'aten.alias.default',
                'aten.detach.default', 'aten.clone.default', 'aten.permute.default',
                'aten.transpose.int', 'aten.view.default', 'aten._unsafe_view.default',
                'aten.contiguous.default', 'aten.squeeze.dim', 'aten.unsqueeze.default') and role is not None:
            self.tag(result, role)
        elif op is torch.ops.aten.cat.default:
            values = args[0]
            tags = [self.tags.get(id(value)) for value in values]
            dimension = (args[1] if len(args) > 1 else 0) % result.ndim
            if len(tags) == 2 and tags[0] in ('query', 'key') and tags[1] is None and dimension == result.ndim-1:
                self.tag(result, tags[0])
        elif str(op) in ('aten.mul.Tensor', 'aten.div.Tensor') and role in ('query', 'key'):
            scalar = args[1] if len(args) > 1 else None
            if isinstance(scalar, torch.Tensor) and scalar.ndim == 0 and scalar.device.type == 'cpu':
                scalar = float(scalar)
            if (isinstance(scalar, bool) or not isinstance(scalar, (int, float))
                    or not 0 < float(scalar) < float('inf') or result.dtype != args[0].dtype):
                raise ValueError('cached position scalar phase requires an actual typed positive scalar')
            operations = self.query_operations if role == 'query' else self.key_operations
            operations.append(('mul' if str(op) == 'aten.mul.Tensor' else 'div', float(scalar)))
            self.tag(result, role)
        elif op is torch.ops.aten._softmax.default:
            if role != 'scores':
                raise ValueError('cached attention softmax must consume the actual score chain')
            self.soft.append((args[0].dtype, result.dtype))
            self.soft_inputs.append(args[0])
            self.tag(result, 'probability')
        elif str(op) in ('aten.add.Tensor', 'aten.add_.Tensor') and role == 'scores':
            self.score_additions.append((args[1], kwargs.get('alpha',1), args[0].dtype, result.dtype))
            self.tag(result, 'scores')
        elif role == 'scores':
            raise ValueError('cached attention has an unrepresented post-score primitive')
        return result

    def profile(self, frame, event, returned):
        if event == 'call' and frame.f_code.co_argcount == 5:
            values = tuple(frame.f_locals.get(name) for name in frame.f_code.co_varnames[:5])
            query, key, cosine, sine, positions = values
            if (all(isinstance(value, torch.Tensor) for value in values)
                    and query.ndim == key.ndim == 4 and cosine.ndim == sine.ndim == 4
                    and positions.ndim == 2 and cosine.shape[:2] == sine.shape[:2] == (1, 1)):
                ct, st = self.tags.get(id(cosine)), self.tags.get(id(sine))
                if ct is not None and st is not None and ct[0] == st[0] == 'table':
                    helpers = [value for value in frame.f_globals.values()
                        if isinstance(value, FunctionType) and value.__code__ is frame.f_code]
                    if len(helpers) != 1:
                        raise ValueError('actual cached position helper identity is ambiguous')
                    self.frames[id(frame)] = dict(query=query, key=key, cosine=cosine, sine=sine,
                        positions=positions, attributes=(ct[1], st[1]), helper=helpers[0])
        elif event == 'return' and id(frame) in self.frames:
            call = self.frames.pop(id(frame))
            if not isinstance(returned, tuple) or len(returned) != 2 or not all(
                    isinstance(value, torch.Tensor) for value in returned):
                raise ValueError('cached position helper must return the actual query/key pair')
            call['outputs'] = returned
            self.calls.append(call)
            self.tag(returned[0], 'query')
            self.tag(returned[1], 'key')


def _equation(equation, kind):
    """Accept semantic axes, not specific variable letters or checkpoint names."""
    if not isinstance(equation, str):
        return False
    try:
        inputs, out = equation.replace(' ', '').split('->')
        left, right = inputs.split(',')
    except ValueError:
        return False
    if any(len(value) != 4 for value in (left, right, out)):
        return False
    if kind == 'score':
        b, t, h, d = left
        s = right[1]
        return len({b, t, h, d, s}) == 5 and right == b+s+h+d and out == b+h+t+s
    b, h, t, s = left
    d = right[3]
    return len({b, t, h, d, s}) == 5 and right == b+s+h+d and out == b+t+h+d


class _Score(TorchFunctionMode):
    def __init__(self, lineage):
        super().__init__()
        self.query = self.key = self.value = self.probability = None
        self.score_dtype = None
        self.lineage = lineage

    def __torch_function__(self, function, types, args=(), kwargs=None):
        if function is torch.einsum:
            equation, operands = args[0], args[1:]
            if len(operands) == 1 and isinstance(operands[0], (tuple, list)):
                operands = tuple(operands[0])
            if len(operands) != 2:
                raise ValueError('cached position probe needs an actual two-operand score/PV contraction')
            if self.query is None and _equation(equation, 'score'):
                self.query, self.key = operands
                result = function(*args, **(kwargs or {}))  # T2 only, no full attention.
                self.score_dtype = result.dtype
                self.lineage.tag(result, 'scores')
                return result
            if self.query is not None and _equation(equation, 'pv'):
                self.probability, self.value = operands
                if self.lineage.tags.get(id(self.probability)) != 'probability':
                    raise ValueError('cached attention PV requires its actual rounded softmax probability')
                raise _Reached()
            raise ValueError('cached position contraction has unrepresented semantic axes/order')
        return function(*args, **(kwargs or {}))


def _call(attention, value, attribute, buffers, hidden, rotary, probe_attention_mask=None):
    view = _isolated_modules(attention)
    view.train()  # Actual requested TRAINING caller, without touching original flags.
    owner_path, _, leaf = attribute.rpartition('.')
    owner = view.get_submodule(owner_path) if owner_path else view
    if leaf not in owner._modules:
        raise ValueError('cached position needs the actual mapped fused projection')
    owner._modules[leaf] = _Projection(value)
    lineage = _Lineage(dict(view.named_buffers()))
    score = _Score(lineage)
    values = dict(hidden_states=torch.zeros(1, 2, hidden, dtype=value.dtype), attention_mask=probe_attention_mask,
        position_ids=torch.arange(2).reshape(1, 2), past_key_value=None, past_key_values=None,
        output_attentions=False, use_cache=False, layer_past=None, head_mask=None,
        cache_position=torch.arange(2), position_embeddings=None)
    signature = inspect.signature(view.forward)
    missing = [name for name, p in signature.parameters.items()
        if p.default is inspect.Parameter.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and name not in values]
    if missing:
        raise ValueError(f'unrepresented cached position caller inputs: {missing}')
    previous = sys.getprofile()
    if previous is not None:
        raise ValueError('cached position observation must not replace an existing profiler')
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad(), lineage, score:
            sys.setprofile(lineage.profile)
            view(**{name: values[name] for name in signature.parameters if name in values})
    except _Reached:
        pass
    finally:
        sys.setprofile(previous)
    if len(lineage.calls) != 1 or score.value is None or len(lineage.soft) != 1:
        raise ValueError('actual cached helper/score/softmax/PV primitive chain was not uniquely observed')
    return lineage, score


def _score_contract_words(lineage, score, mask=None):
    if mask is None:
        if lineage.score_additions:
            return False
    elif (len(lineage.score_additions)!=1 or lineage.score_additions[0][1]!=1
            or not isinstance(lineage.score_additions[0][0],torch.Tensor)
            or not _words(lineage.score_additions[0][0],mask)
            or lineage.score_additions[0][2:]!=(torch.bfloat16,torch.bfloat16)):
        return False
    expected = torch.einsum('bthd,bshd->bhts', score.query, score.key)
    if mask is not None:
        expected = expected+mask
    expected = expected.float()
    return (_words(lineage.soft_inputs[0], expected)
        and _words(score.probability, expected.softmax(-1).to(score.query.dtype)))


def _apply(value, operations):
    for operation, scalar in operations:
        value = value*scalar if operation == 'mul' else value/scalar
    return value


def _validate(layout, tagged, lineage, score, rotary):
    call = lineage.calls[0]
    q, k, v = (value.transpose(1, 2) for value in layout.split(tagged))
    if (not _words(q[..., :rotary], call['query']) or not _words(k[..., :rotary], call['key'])
            or not torch.equal(call['positions'], torch.arange(2).reshape(1, 2))):
        return False
    rq, rk = _reference(q[..., :rotary], k[..., :rotary], call['cosine'], call['sine'], call['positions'])
    if not all(_words(a, b) for a, b in zip(call['outputs'], (rq, rk), strict=True)):
        return False
    q = torch.cat((rq, q[..., rotary:]), dim=-1).transpose(1, 2)
    k = torch.cat((rk, k[..., rotary:]), dim=-1).transpose(1, 2)
    return (_words(score.query, _apply(q, lineage.query_operations))
        and _words(score.key, _apply(k, lineage.key_operations)) and _words(score.value, v.transpose(1, 2)))


def observe_cached_split_position(attention, *, projection_attribute, query_heads, kv_heads,
        head_dimension, hidden_dimension, rotary_dimension, tokens):
    """Return None when no cached-table interface exists; reject unknown eligible callers.

    F32 tags determine reversible channel storage; a separate BF16 actual call
    checks helper/phase boundaries. Neither probe is a changed model smoke.
    """
    if (any(type(value) is not int or value <= 0 for value in
            (query_heads, kv_heads, head_dimension, hidden_dimension, rotary_dimension, tokens))
            or rotary_dimension % 2 or rotary_dimension > head_dimension):
        raise ValueError('cached split position needs actual positive even rotary geometry')
    buffers = dict(attention.named_buffers())
    eligible = {name: value for name, value in buffers.items() if value.ndim == 4
        and value.shape[:2] == (1, 1) and value.shape[-1] == rotary_dimension
        and value.dtype == torch.bfloat16 and value.device.type == 'cpu'}
    if len(eligible) < 2:
        return None
    width = (query_heads+2*kv_heads)*head_dimension
    tagged = torch.arange(1, width+1, dtype=torch.float32).reshape(1, 1, width).expand(1, 2, width).contiguous()
    lineage, score = _call(attention, tagged, projection_attribute, buffers, hidden_dimension, rotary_dimension)
    candidates = [FusedQKVLayout(order, query_heads, kv_heads, head_dimension)
        for order in ('concat_qkv', 'kv_grouped_qkv')]
    candidates += [FusedQKVLayout('partitioned_qvk', query_heads, kv_heads, head_dimension, p)
        for p in range(1, kv_heads+1) if query_heads % p == kv_heads % p == 0]
    matched = [layout for layout in candidates if _validate(layout, tagged, lineage, score, rotary_dimension)]
    if not matched or any(any(not _words(a, b) for a, b in zip(matched[0].split(tagged), other.split(tagged)))
            for other in matched[1:]):
        raise ValueError('actual cached position Q/K/V do not prove a unique reversible fused layout')
    tagged = torch.linspace(-2.25, 2.25, 2*width).reshape(1, 2, width).bfloat16()
    bf16, score = _call(attention, tagged, projection_attribute, buffers, hidden_dimension, rotary_dimension)
    layout = matched[0]
    if not _validate(layout, tagged, bf16, score, rotary_dimension):
        raise ValueError('actual cached BF16 helper/phase/tail/channel boundaries differ from the observed layout')
    call = bf16.calls[0]
    if (call['attributes'] != lineage.calls[0]['attributes']
            or tuple(bf16.query_operations) != tuple(lineage.query_operations)
            or tuple(bf16.key_operations) != tuple(lineage.key_operations)
            or score.score_dtype != torch.bfloat16 or score.probability.dtype != torch.bfloat16
            or bf16.soft != [(torch.float32, torch.float32)] or not _score_contract_words(bf16, score)):
        raise ValueError('cached position must retain actual BF16 score/PV and FP32 softmax/scalar phase boundaries')
    ca, sa = call['attributes']
    if ca not in eligible or sa not in eligible or ca == sa:
        raise ValueError('cached helper tables must originate in distinct actual frozen BF16 buffers')
    cosine, sine = eligible[ca], eligible[sa]
    if cosine.shape != sine.shape or not 2 <= tokens <= cosine.shape[2]:
        raise ValueError('cached position physical bucket exceeds its actual frozen context ceiling')
    if not torch.isfinite(cosine).all() or not torch.isfinite(sine).all():
        raise ValueError('cached position needs finite actual frozen tables')
    # Test actual helper adjoint against an independent explicit split-half
    # primitive, never a guessed inverse or native acceptance claim.
    generator = torch.Generator().manual_seed(843)
    q = torch.randn(1, query_heads, 2, rotary_dimension, generator=generator).bfloat16()
    k = torch.randn(1, kv_heads, 2, rotary_dimension, generator=generator).bfloat16()
    positions = torch.arange(2).reshape(1, 2)
    args = (cosine[:, :, :2], sine[:, :, :2], positions)
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        actual_leaves = tuple(value.clone().requires_grad_() for value in (q, k))
        reference_leaves = tuple(value.clone().requires_grad_() for value in (q, k))
        actual = call['helper'](*actual_leaves, *args)
        expected = _reference(*reference_leaves, *args)
        gradients = tuple(torch.randn(value.shape, generator=generator).bfloat16() for value in actual)
        da = torch.autograd.grad(actual, actual_leaves, gradients)
        de = torch.autograd.grad(expected, reference_leaves, gradients)
    if not all(_words(a, b) for a, b in zip((*actual, *da), (*expected, *de), strict=True)):
        raise ValueError('actual cached helper forward/adjoint differs from explicit split-half primitive')
    return CachedSplitPositionObservation(cosine.detach().clone(), sine.detach().clone(), (ca, sa),
        hashlib.sha256(marshal.dumps(_helper_code_identity(call['helper'].__code__))).hexdigest(), _sha(cosine), _sha(sine),
        layout, head_dimension, rotary_dimension, tokens, query_heads, kv_heads,
        tuple(bf16.query_operations), tuple(bf16.key_operations))

"""Observe an actual native-LayerNorm caller, including its dtype boundaries.

This is discovery and a CPU diagnostic oracle, NOT a native norm implementation.
In particular, the CPU native_layer_norm_backward here must never run on XLA.
The existing staged StableLayerNorm owner and its qualified callers are unchanged.
"""
from dataclasses import dataclass, replace
import hashlib
import json
import math

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules


_OPS = {str(op): op for op in (
    torch.ops.aten._to_copy.default, torch.ops.aten.detach.default,
    torch.ops.aten.add.Tensor, torch.ops.aten.mul.Tensor,
    torch.ops.aten.native_layer_norm.default)}
_CASTS = ('aten._to_copy.default', 'aten.detach.default')


@dataclass(frozen=True)
class NormCallerNode:
    outputs: tuple
    operator: str
    args: tuple
    kwargs: tuple
    dtypes: tuple


def _decode(value, bindings):
    kind, item = value
    return bindings[item] if kind == 'tensor' else (
        tuple(_decode(v, bindings) for v in item) if kind == 'sequence' else item)


def _cast_origin(index, nodes):
    for node in reversed(nodes):
        if index in node.outputs:
            if node.operator not in _CASTS:
                return index
            if node.args[0][0] != 'tensor':
                raise ValueError('norm casts need their actual tensor operand')
            index = node.args[0][1]
    return index


class _Record(TorchDispatchMode):
    def __init__(self, value, weight, bias):
        super().__init__()
        self.tags = {id(v): i for i, v in enumerate((value, weight, bias)) if v is not None}
        self.retained = [v for v in (value, weight, bias) if v is not None]
        self.dependencies = {i: {i} for i in self.tags.values()}
        self.nodes, self.next_index, self.width = [], 3, value.shape[-1]

    def encode(self, value):
        if isinstance(value, torch.Tensor):
            if id(value) not in self.tags:
                raise ValueError('norm caller consumes unowned tensor state')
            return ('tensor', self.tags[id(value)])
        if isinstance(value, (tuple, list)):
            return ('sequence', tuple(self.encode(v) for v in value))
        if value is None or isinstance(value, (torch.dtype, bool)):
            return ('literal', value)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return ('literal', value)
        raise ValueError('norm caller consumes an unrepresented literal')

    def dependencies_of(self, value):
        kind, item = value
        if kind == 'tensor':
            return self.dependencies[item]
        return set().union(*(self.dependencies_of(v) for v in item)) if kind == 'sequence' else set()

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        name, kwargs = str(op), kwargs or {}
        # Reject mutation and tensor-dependent Python control BEFORE execution.
        if name not in _OPS or op._schema.is_mutable:
            raise ValueError(f'unrepresented norm caller operation: {name}')
        if name == 'aten._to_copy.default' and (
                set(kwargs) - {'dtype'} or kwargs.get('dtype') not in (torch.bfloat16, torch.float32)):
            raise ValueError('norm caller cannot move devices/layout or change represented precision')
        if name == 'aten.add.Tensor' and kwargs.get('alpha', 1) != 1:
            raise ValueError('norm caller does not represent scaled additive affine')
        encoded_args = tuple(self.encode(v) for v in args)
        encoded_kwargs = tuple((k, self.encode(v)) for k, v in kwargs.items())
        if name == 'aten.native_layer_norm.default':
            if (len(args) != 5 or tuple(args[1]) != (self.width,)
                    or isinstance(args[4], bool) or not math.isfinite(args[4]) or args[4] <= 0):
                raise ValueError('norm caller needs one actual hidden axis and positive finite epsilon')
            for actual, encoded in zip(args[2:4], encoded_args[2:4]):
                if 0 in self.dependencies_of(encoded):
                    raise ValueError('norm affine state cannot depend on the hidden input')
                if actual is not None and (actual.shape != (self.width,) or actual.requires_grad):
                    raise ValueError('norm caller requires frozen actual affine operands')
        result = op(*args, **kwargs)
        values = result if isinstance(result, tuple) else (result,)
        if any(not isinstance(v, torch.Tensor) or v.dtype not in (torch.bfloat16, torch.float32)
                or v.device.type != 'cpu' for v in values):
            raise ValueError('norm observation requires CPU BF16/FP32 tensors')
        indices = tuple(range(self.next_index, self.next_index + len(values)))
        self.next_index += len(values)
        self.nodes.append(NormCallerNode(indices, name, encoded_args, encoded_kwargs, tuple(v.dtype for v in values)))
        dependencies = set().union(*(self.dependencies_of(v) for v in encoded_args),
                                   *(self.dependencies_of(v) for _, v in encoded_kwargs))
        for index, value in zip(indices, values):
            self.tags[id(value)], self.dependencies[index] = index, dependencies
            self.retained.append(value)
        return result


@dataclass(frozen=True)
class NormCallerHostCheckpoint:
    caller_sha256: str
    source_dtype: torch.dtype
    normalized_input: torch.Tensor
    mean: torch.Tensor
    reciprocal_std: torch.Tensor
    effective_weight: torch.Tensor | None

    def rebind(self, boundary):
        original = (self.normalized_input, self.mean, self.reciprocal_std)
        if self.effective_weight is not None:
            original += (self.effective_weight,)
        values = tuple(boundary(original))
        if len(values) != len(original) or any(a.shape != b.shape or a.dtype != b.dtype
                or a.device != b.device for a, b in zip(original, values)):
            raise ValueError('norm checkpoint boundary changed its saved tensor contract')
        return replace(self, normalized_input=values[0], mean=values[1], reciprocal_std=values[2],
                       effective_weight=values[3] if self.effective_weight is not None else None)


@dataclass(frozen=True)
class DenseNativeLayerNormCaller:
    hidden_width: int
    has_weight: bool
    has_bias: bool
    nodes: tuple
    output_index: int
    norm_node_index: int
    sha256: str

    @property
    def epsilon(self):
        return float(self.nodes[self.norm_node_index].args[4][1])

    def provenance(self):
        def encoded(v):
            kind, item = v
            return (kind, tuple(encoded(x) for x in item) if kind == 'sequence' else
                    str(item) if isinstance(item, torch.dtype) else item)
        return dict(contract='actual_native_layer_norm_caller_v1', hidden_width=self.hidden_width,
            has_weight=self.has_weight, has_bias=self.has_bias,
            nodes=[dict(outputs=n.outputs, operator=n.operator, args=tuple(encoded(x) for x in n.args),
                kwargs={k: encoded(x) for k, x in n.kwargs}, dtypes=tuple(map(str, n.dtypes))) for n in self.nodes],
            output_index=self.output_index, norm_node_index=self.norm_node_index,
            native_owner_implemented=False, numerical_native_accepted=False, public_model_accepted=False)

    @torch.no_grad()
    def host_forward(self, value, weight, bias):
        # Guard BEFORE dispatch: an XLA result handle would not prove no fallback.
        if not isinstance(value, torch.Tensor) or value.device.type != 'cpu':
            raise ValueError('norm caller host oracle cannot execute on a non-CPU device')
        if (value.dtype != torch.bfloat16 or value.ndim < 2 or value.shape[-1] != self.hidden_width
                or (weight is not None) != self.has_weight or (bias is not None) != self.has_bias):
            raise ValueError('norm runtime operands disagree with the actual observed caller')
        for operand in (weight, bias):
            if operand is not None and (operand.shape != (self.hidden_width,) or operand.requires_grad
                    or operand.dtype != value.dtype or operand.device != value.device):
                raise ValueError('norm host replay requires its frozen raw affine state')
        bindings, saved = {0: value, 1: weight, 2: bias}, None
        for index, node in enumerate(self.nodes):
            args = tuple(_decode(v, bindings) for v in node.args)
            result = _OPS[node.operator](*args, **{k: _decode(v, bindings) for k, v in node.kwargs})
            values = result if isinstance(result, tuple) else (result,)
            if tuple(v.dtype for v in values) != node.dtypes:
                raise ValueError('norm replay changed an observed dtype boundary')
            bindings.update(zip(node.outputs, values))
            if index == self.norm_node_index:
                saved = NormCallerHostCheckpoint(self.sha256, value.dtype, args[0], values[1], values[2], args[2])
        return bindings[self.output_index], saved

    @torch.no_grad()
    def host_backward(self, saved, gradient):
        if (not isinstance(gradient, torch.Tensor) or gradient.device.type != 'cpu'
                or saved.normalized_input.device.type != 'cpu'):
            raise ValueError('norm caller host adjoint cannot execute on a non-CPU device')
        if (saved.caller_sha256 != self.sha256 or gradient.shape != saved.normalized_input.shape
                or gradient.dtype != saved.source_dtype or gradient.device != saved.normalized_input.device):
            raise ValueError('norm host adjoint requires its unchanged checkpoint and gradient')
        dx, _, _ = torch.ops.aten.native_layer_norm_backward.default(
            gradient.to(saved.normalized_input.dtype), saved.normalized_input, [self.hidden_width],
            saved.mean, saved.reciprocal_std, saved.effective_weight, None, [True, False, False])
        return dx.to(saved.source_dtype)


def observe_native_layer_norm_caller(module, *, hidden_width):
    """Trace the actual callable at TWO tiny lengths, preserving original state.

    Diagnostic affine words expose transforms (including raw gamma+offset) but
    never replace runtime weights. No class/model-name test or invented gamma.
    """
    if (type(hidden_width) is not int or hidden_width <= 0 or list(module.children()) or list(module.buffers())
            or any(name not in ('weight', 'bias') for name, _ in module.named_parameters())):
        raise ValueError('native norm observation needs a stateless single-axis actual callable')
    plans = []
    for rows in (2, 3):
        view = _isolated_modules(module)
        view.train()
        for name in ('weight', 'bias'):
            value = getattr(module, name, None)
            if value is not None:
                if (not isinstance(value, torch.Tensor) or value.shape != (hidden_width,) or value.requires_grad
                        or value.dtype != torch.bfloat16 or value.device.type not in ('cpu', 'meta')):
                    raise ValueError('norm raw affine state must be explicitly frozen CPU/meta BF16')
                view._parameters[name] = nn.Parameter(torch.linspace(-.75, .875, hidden_width).bfloat16(),
                                                      requires_grad=False)
        source = torch.linspace(-4.25, 4.5, rows * hidden_width).reshape(1, rows, hidden_width).bfloat16().requires_grad_()
        gradient = torch.linspace(1.125, -.75, source.numel()).reshape_as(source).bfloat16()
        weight, bias = getattr(view, 'weight', None), getattr(view, 'bias', None)
        record = _Record(source, weight, bias)
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), record:
            output = view(source)
        if not isinstance(output, torch.Tensor) or output.shape != source.shape or output.dtype != source.dtype:
            raise ValueError('native norm caller has unrepresented output geometry/dtype')
        norms = [i for i, n in enumerate(record.nodes) if n.operator == 'aten.native_layer_norm.default']
        if len(norms) != 1:
            raise ValueError('norm caller requires exactly one actual native LayerNorm')
        norm_index, output_index = norms[0], record.tags[id(output)]
        node = record.nodes[norm_index]
        if _cast_origin(node.args[0][1], record.nodes[:norm_index]) != 0:
            raise ValueError('native norm input has unrepresented pre-norm arithmetic')
        if _cast_origin(output_index, record.nodes[norm_index + 1:]) != node.outputs[0]:
            raise ValueError('native norm output has unrepresented post-norm arithmetic')
        plan = DenseNativeLayerNormCaller(hidden_width, weight is not None, bias is not None,
            tuple(record.nodes), output_index, norm_index, '')
        plan = replace(plan, sha256=hashlib.sha256(json.dumps(plan.provenance(), sort_keys=True).encode()).hexdigest())
        actual_dx, = torch.autograd.grad(output, source, gradient)
        replay, saved = plan.host_forward(source.detach(), weight, bias)
        replay_dx = plan.host_backward(saved, gradient)
        bits = lambda v: v.detach().contiguous().view(torch.uint8)
        if not torch.equal(bits(replay), bits(output)) or not torch.equal(bits(replay_dx), bits(actual_dx)):
            raise ValueError('actual native norm caller and cast adjoint do not replay exactly on CPU')
        plans.append(plan)
    if plans[0] != plans[1]:
        raise ValueError('native norm caller depends on unrepresented input geometry')
    return plans[0]


def observe_distinct_affine_norm_caller(module, *, hidden_width):
    """Select an actual transformed affine caller, leaving legacy owners alone.

    A passive, isolated CPU probe distinguishes staged normalization (no native
    LayerNorm) from a native caller BEFORE applying the strict caller grammar.
    An invalid native caller is never downgraded to the legacy staged owner.
    Direct raw-affine native callers retain their existing qualified path.
    """
    if (list(module.children()) or list(module.buffers())
            or any(name not in ('weight', 'bias') for name, _ in module.named_parameters())):
        raise ValueError('affine norm discovery needs its frozen stateless actual callable')
    view = _isolated_modules(module)
    for name in ('weight', 'bias'):
        raw = getattr(module, name, None)
        if raw is not None:
            if (raw.shape != (hidden_width,) or raw.dtype != torch.bfloat16 or raw.requires_grad
                    or raw.device.type not in ('cpu', 'meta')):
                raise ValueError('affine norm discovery needs frozen CPU/meta BF16 state')
            view._parameters[name] = nn.Parameter(torch.linspace(-.75, .875, hidden_width).bfloat16(),
                                                  requires_grad=False)

    class Probe(TorchDispatchMode):
        found = False

        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            if op._schema.is_mutable or str(op) == 'aten._local_scalar_dense.default':
                raise ValueError('affine norm discovery cannot execute mutation/data-dependent control')
            if str(op) == 'aten.native_layer_norm.default':
                self.found = True
            return op(*args, **(kwargs or {}))

    probe = Probe()
    source = torch.linspace(-4, 4, 2 * hidden_width).reshape(1, 2, hidden_width).bfloat16()
    with torch.random.fork_rng(devices=[]), torch.no_grad(), probe:
        view(source)
    if not probe.found:
        return None
    caller = observe_native_layer_norm_caller(module, hidden_width=hidden_width)
    node = caller.nodes[caller.norm_node_index]
    if (len(caller.nodes) == 1 and node.args[0] == ('tensor', 0)
            and node.args[2:4] == (('tensor', 1) if caller.has_weight else ('literal', None),
                                  ('tensor', 2) if caller.has_bias else ('literal', None))
            and node.dtypes == (torch.bfloat16,) * 3 and caller.output_index == node.outputs[0]):
        return None
    return caller

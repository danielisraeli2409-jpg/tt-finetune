"""Actual single-axis RMS caller and input-adjoint discovery.

This is a CPU structural/word oracle, NOT native admission. In particular,
gamma-before-cast and gamma-after-cast are different contracts. The actual
autograd input adjoint is recorded once on a tiny isolated CPU callable; replay
never invokes module.forward or autograd. Existing Qwen owners are unchanged.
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
    torch.ops.aten.pow.Tensor_Scalar, torch.ops.aten.mean.dim,
    torch.ops.aten.sum.dim_IntList, torch.ops.aten.rsqrt.default,
    torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar, torch.ops.aten.add.Tensor,
    torch.ops.aten.div.Scalar, torch.ops.aten.neg.default,
    torch.ops.aten.expand.default)}


@dataclass(frozen=True)
class RMSCallerNode:
    output: int
    operator: str
    args: tuple
    kwargs: tuple
    dtype: torch.dtype


def _decode(value, bindings, shape):
    kind, item = value
    if kind == 'tensor':
        return bindings[item]
    if kind == 'source_shape':
        return shape
    if kind == 'sequence':
        return tuple(_decode(v, bindings, shape) for v in item)
    return item


class _Record(TorchDispatchMode):
    operators = _OPS
    def __init__(self, source, weight, gradient):
        super().__init__()
        self.tags = {id(v): i for i, v in enumerate((source, weight, gradient))}
        self.retained = [source, weight, gradient]
        self.nodes, self.shape = [], tuple(source.shape)

    def encode(self, value):
        if isinstance(value, torch.Tensor):
            if id(value) not in self.tags:
                raise ValueError('RMS caller consumes unowned tensor state')
            return 'tensor', self.tags[id(value)]
        if isinstance(value, (tuple, list)):
            return 'sequence', tuple(self.encode(v) for v in value)
        if isinstance(value, torch.dtype) or value is None or isinstance(value, bool):
            return 'literal', value
        if type(value) in (int, float) and math.isfinite(value):
            return 'literal', value
        raise ValueError('RMS caller consumes an unrepresented literal')

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        name, kwargs = str(op), kwargs or {}
        if name not in self.operators or op._schema.is_mutable:
            raise ValueError(f'unrepresented RMS caller operation: {name}')
        if name == 'aten._to_copy.default':
            if (set(kwargs) - {'dtype', 'device', 'layout'} or 'dtype' not in kwargs
                    or kwargs['dtype'] not in (torch.float32, torch.bfloat16)
                    or kwargs.get('device', args[0].device) != args[0].device
                    or kwargs.get('layout', args[0].layout) != args[0].layout):
                raise ValueError('RMS caller cannot move devices/layout or change represented precision')
            # type_as and autograd CopyBackward spell the SAME source device/
            # layout explicitly. Record a portable dtype-only cast after proving
            # these are identities; never replay an implicit CPU move on XLA.
            kwargs = {'dtype': kwargs['dtype']}
        if name in ('aten.mean.dim', 'aten.sum.dim_IntList'):
            if (len(args) != 3 or tuple(args[1]) not in ((-1,), (2,)) or args[2] is not True
                    or kwargs or args[0].dtype != torch.float32):
                raise ValueError('RMS caller requires FP32 last-axis keepdim reductions')
        if name == 'aten.add.Tensor' and kwargs.get('alpha', 1) != 1:
            raise ValueError('RMS caller cannot hide a scaled addition')
        encoded = tuple(self.encode(v) for v in args)
        if name == 'aten.expand.default':
            if len(args) != 2 or tuple(args[1]) != self.shape or kwargs:
                raise ValueError('RMS adjoint expand must use its actual dynamic source shape')
            encoded = encoded[0], ('source_shape', None)
        value = op(*args, **kwargs)
        if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                or value.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError('RMS caller observation requires CPU BF16/FP32 outputs')
        index = 3 + len(self.nodes)
        self.nodes.append(RMSCallerNode(index, name, encoded,
            tuple((k, self.encode(v)) for k, v in kwargs.items()), value.dtype))
        self.tags[id(value)] = index
        self.retained.append(value)
        return value


@dataclass(frozen=True)
class DenseRMSNormCaller:
    hidden_width: int
    forward_nodes: tuple
    backward_nodes: tuple
    output_index: int
    gradient_index: int
    sha256: str

    @property
    def epsilon(self):
        mean, = (n for n in self.forward_nodes if n.operator == 'aten.mean.dim')
        root, = (n for n in self.forward_nodes if n.operator == 'aten.rsqrt.default')
        addition, = (n for n in self.forward_nodes if n.output == root.args[0][1])
        if (addition.operator != 'aten.add.Tensor' or addition.args[0] != ('tensor', mean.output)
                or addition.args[1][0] != 'literal' or type(addition.args[1][1]) not in (float, int)
                or not math.isfinite(addition.args[1][1]) or addition.args[1][1] <= 0):
            raise ValueError('RMS reciprocal root requires its actual variance plus positive literal epsilon')
        return float(addition.args[1][1])

    def provenance(self):
        def encode(value):
            kind, item = value
            return kind, tuple(encode(v) for v in item) if kind == 'sequence' else (
                str(item) if isinstance(item, torch.dtype) else item)
        def nodes(values):
            return [dict(output=n.output, operator=n.operator, args=tuple(encode(v) for v in n.args),
                kwargs={k: encode(v) for k, v in n.kwargs}, dtype=str(n.dtype)) for n in values]
        return dict(contract='actual_fp32_single_axis_rms_caller_and_adjoint_v1',
            hidden_width=self.hidden_width, forward=nodes(self.forward_nodes), backward=nodes(self.backward_nodes),
            output_index=self.output_index, gradient_index=self.gradient_index,
            native_owner_implemented=False, numerical_native_accepted=False, public_model_accepted=False)

    def _check(self, source, weight):
        if (not isinstance(source, torch.Tensor) or source.device.type != 'cpu'
                or source.dtype != torch.bfloat16 or source.ndim != 3 or source.shape[0] != 1
                or source.shape[-1] != self.hidden_width or source.requires_grad
                or not isinstance(weight, torch.Tensor) or weight.device.type != 'cpu'
                or weight.dtype != source.dtype or weight.shape != (self.hidden_width,) or weight.requires_grad):
            raise ValueError('RMS CPU oracle needs frozen actual affine and detached B1 BF16 source')

    @torch.no_grad()
    def host_forward(self, source, weight):
        self._check(source, weight)
        bindings = {0: source, 1: weight}
        self._replay(self.forward_nodes, bindings, source.shape)
        return bindings[self.output_index], bindings

    @torch.no_grad()
    def host_backward(self, bindings, gradient):
        self._check(bindings[0], bindings[1])
        if (gradient.shape != bindings[0].shape or gradient.dtype != torch.bfloat16
                or gradient.device.type != 'cpu' or gradient.requires_grad):
            raise ValueError('RMS CPU adjoint needs its unchanged saved source and BF16 gradient')
        values = dict(bindings)
        values[2] = gradient
        self._replay(self.backward_nodes, values, gradient.shape)
        return values[self.gradient_index]

    def _replay(self, nodes, bindings, shape):
        for node in nodes:
            result = _OPS[node.operator](*(_decode(v, bindings, shape) for v in node.args),
                **{k: _decode(v, bindings, shape) for k, v in node.kwargs})
            if result.dtype != node.dtype:
                raise ValueError('RMS replay changed an observed dtype boundary')
            bindings[node.output] = result


def observe_rms_norm_caller(module, *, hidden_width):
    """Trace real callable and real CPU input adjoint at two tiny lengths.

    Raw affine probes are diagnostic-only. Trainable affine, extra buffers,
    mutable/data-dependent operations and reductions over another axis fail
    before native admission. A new operator is not admitted by shape alone.
    """
    if (type(hidden_width) is not int or hidden_width <= 0 or list(module.children())
            or list(module.buffers()) or set(dict(module.named_parameters())) != {'weight'}):
        raise ValueError('RMS caller observation needs a stateless frozen single-weight callable')
    raw = module.weight
    if (raw.shape != (hidden_width,) or raw.dtype != torch.bfloat16 or raw.requires_grad
            or raw.device.type not in ('cpu', 'meta')):
        raise ValueError('RMS caller requires explicitly frozen CPU/meta BF16 raw weight')
    plans = []
    for rows in (2, 3):
        view = _isolated_modules(module)
        weight = nn.Parameter(torch.linspace(-.75, .875, hidden_width).bfloat16(), requires_grad=False)
        view._parameters['weight'] = weight
        source = torch.linspace(-4.25, 4.5, rows * hidden_width).reshape(1, rows, hidden_width).bfloat16().requires_grad_()
        gradient = torch.linspace(1.125, -.75, source.numel()).reshape_as(source).bfloat16()
        record = _Record(source, weight, gradient)
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), record:
            output = view(source)
            split = len(record.nodes)
            if (not isinstance(output, torch.Tensor) or output.shape != source.shape
                    or output.dtype != torch.bfloat16 or id(output) not in record.tags):
                raise ValueError('RMS caller output geometry/dtype is not represented')
            output_index = record.tags[id(output)]
            dx, = torch.autograd.grad(output, source, gradient)
        forward, backward = tuple(record.nodes[:split]), tuple(record.nodes[split:])
        means = [n for n in forward if n.operator == 'aten.mean.dim']
        roots = [n for n in forward if n.operator == 'aten.rsqrt.default']
        if len(means) != 1 or len(roots) != 1 or id(dx) not in record.tags:
            raise ValueError('RMS caller needs one actual FP32 variance and reciprocal square root')
        plan = DenseRMSNormCaller(hidden_width, forward, backward, output_index, record.tags[id(dx)], '')
        plan.epsilon  # Validate the actual variance/epsilon lineage before replay.
        plan = replace(plan, sha256=hashlib.sha256(json.dumps(plan.provenance(), sort_keys=True).encode()).hexdigest())
        replay, saved = plan.host_forward(source.detach(), weight)
        replay_dx = plan.host_backward(saved, gradient)
        bits = lambda v: v.detach().contiguous().view(torch.uint8)
        if not torch.equal(bits(replay), bits(output)) or not torch.equal(bits(replay_dx), bits(dx)):
            raise ValueError('actual RMS caller and input adjoint do not replay exactly on CPU')
        plans.append(plan)
    if plans[0] != plans[1]:
        raise ValueError('RMS caller depends on unrepresented input geometry')
    return plans[0]

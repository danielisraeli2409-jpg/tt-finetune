"""Actual centered FP32 affine normalization AND actual input-adjoint graph.

Distinct from native_layer_norm, staged LayerNorm and RMSNorm: the callable's
two reductions, centering branches, gamma placement and autograd joins are
recorded, not substituted by a mathematically equivalent normalization.
Observation is a small CPU structural/word oracle, never native acceptance.
"""
from dataclasses import dataclass, replace
import hashlib
import json

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules
from .dense_rms_norm_caller import _Record, _OPS as _RMS_OPS, _decode, DenseRMSNormCaller


_OPS = {**_RMS_OPS, 'aten.sub.Tensor': torch.ops.aten.sub.Tensor}


class _CenteredRecord(_Record):
    operators = _OPS

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if str(op) == 'aten.sub.Tensor' and (kwargs or {}).get('alpha', 1) != 1:
            raise ValueError('centered caller cannot hide a scaled subtraction')
        return super().__torch_dispatch__(op, types, args, kwargs)


@dataclass(frozen=True)
class DenseCenteredNormCaller:
    hidden_width: int
    forward_nodes: tuple
    backward_nodes: tuple
    output_index: int
    gradient_index: int
    sha256: str

    @property
    def epsilon(self):
        by_id = {n.output: n for n in self.forward_nodes}
        means = [n for n in self.forward_nodes if n.operator == 'aten.mean.dim']
        roots = [n for n in self.forward_nodes if n.operator == 'aten.rsqrt.default']
        if len(means) != 2 or len(roots) != 1:
            raise ValueError('centered norm needs actual source mean and centered variance')
        first, second = means
        source = by_id.get(first.args[0][1])
        square = by_id.get(second.args[0][1])
        centered = None if square is None else by_id.get(square.args[0][1])
        addition = by_id.get(roots[0].args[0][1])
        if (source is None or source.operator != 'aten._to_copy.default'
                or source.args != (('tensor', 0),) or source.dtype != torch.float32
                or square is None or square.operator != 'aten.pow.Tensor_Scalar'
                or square.args[1] != ('literal', 2)
                or centered is None or centered.operator != 'aten.sub.Tensor'
                or centered.args != (('tensor', source.output), ('tensor', first.output))
                or addition is None or addition.operator != 'aten.add.Tensor'
                or addition.args[0] != ('tensor', second.output)
                or addition.args[1][0] != 'literal'
                or type(addition.args[1][1]) not in (float, int)
                or not 0 < addition.args[1][1] < float('inf')):
            raise ValueError('centered norm variance/epsilon does not follow actual centered FP32 source')
        final = by_id[self.output_index]
        affine = by_id.get(final.args[0][1])
        if (final.operator != 'aten._to_copy.default' or final.dtype != torch.bfloat16
                or affine is None or affine.operator != 'aten.mul.Tensor' or affine.dtype != torch.float32):
            raise ValueError('centered caller needs actual FP32 affine before its final BF16 cast')
        affine_inputs = [by_id.get(v[1]) for v in affine.args if v[0] == 'tensor']
        gamma = [n for n in affine_inputs if n is not None and n.operator == 'aten._to_copy.default'
                 and n.args == (('tensor', 1),) and n.dtype == torch.float32]
        normal = [n for n in affine_inputs if n is not None and n.operator == 'aten.mul.Tensor'
                  and ('tensor', roots[0].output) in n.args]
        if len(gamma) != 1 or len(normal) != 1:
            raise ValueError('centered affine must consume raw frozen gamma and actual reciprocal root')
        terms = [by_id.get(v[1]) for v in normal[0].args if v[0] == 'tensor'
                 and v[1] != roots[0].output]
        if (len(terms) != 1 or terms[0] is None or terms[0].operator != 'aten.sub.Tensor'
                or terms[0].args != centered.args):
            raise ValueError('centered output must preserve its actual second centering branch')
        return float(addition.args[1][1])

    def provenance(self):
        # Shared node serialization only. This is NOT an RMS caller/owner.
        value = DenseRMSNormCaller.provenance(self)
        value['contract'] = 'actual_fp32_centered_affine_caller_and_adjoint_v1'
        return value

    def _check(self, source, weight):
        DenseRMSNormCaller._check(self, source, weight)

    @torch.no_grad()
    def host_forward(self, source, weight):
        self._check(source, weight)
        values = {0: source, 1: weight}
        self._replay(self.forward_nodes, values, source.shape)
        return values[self.output_index], values

    @torch.no_grad()
    def host_backward(self, bindings, gradient):
        return DenseRMSNormCaller.host_backward(self, bindings, gradient)

    def _replay(self, nodes, bindings, shape):
        for node in nodes:
            result = _OPS[node.operator](*(_decode(v, bindings, shape) for v in node.args),
                **{k: _decode(v, bindings, shape) for k, v in node.kwargs})
            if result.dtype != node.dtype:
                raise ValueError('centered replay changed an observed dtype boundary')
            bindings[node.output] = result


def observe_centered_norm_caller(module, *, hidden_width):
    if (type(hidden_width) is not int or hidden_width <= 0 or list(module.children())
            or list(module.buffers()) or set(dict(module.named_parameters())) != {'weight'}):
        raise ValueError('centered caller requires a stateless frozen single-weight callable')
    raw = module.weight
    if (raw.shape != (hidden_width,) or raw.dtype != torch.bfloat16 or raw.requires_grad
            or raw.device.type not in ('cpu', 'meta')):
        raise ValueError('centered caller requires explicitly frozen CPU/meta BF16 raw gamma')
    plans = []
    for rows in (2, 3):
        view = _isolated_modules(module)
        weight = nn.Parameter(torch.linspace(-.75, .875, hidden_width).bfloat16(), requires_grad=False)
        view._parameters['weight'] = weight
        source = torch.linspace(-4.25, 4.5, rows * hidden_width).reshape(1, rows, hidden_width).bfloat16().requires_grad_()
        gradient = torch.linspace(1.125, -.75, source.numel()).reshape_as(source).bfloat16()
        record = _CenteredRecord(source, weight, gradient)
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), record:
            output = view(source)
            split = len(record.nodes)
            if (not isinstance(output, torch.Tensor) or output.shape != source.shape
                    or output.dtype != torch.bfloat16 or id(output) not in record.tags):
                raise ValueError('centered caller output geometry/dtype is not represented')
            output_index = record.tags[id(output)]
            dx, = torch.autograd.grad(output, source, gradient)
        if id(dx) not in record.tags:
            raise ValueError('centered caller input adjoint is not represented')
        plan = DenseCenteredNormCaller(hidden_width, tuple(record.nodes[:split]),
            tuple(record.nodes[split:]), output_index, record.tags[id(dx)], '')
        plan.epsilon
        plan = replace(plan, sha256=hashlib.sha256(json.dumps(plan.provenance(), sort_keys=True).encode()).hexdigest())
        replay, saved = plan.host_forward(source.detach(), weight)
        replay_dx = plan.host_backward(saved, gradient)
        bits = lambda v: v.detach().contiguous().view(torch.uint8)
        if not torch.equal(bits(replay), bits(output)) or not torch.equal(bits(replay_dx), bits(dx)):
            raise ValueError('centered caller and actual input adjoint do not replay exactly on CPU')
        plans.append(plan)
    if plans[0] != plans[1]:
        raise ValueError('centered caller depends on unrepresented input geometry')
    return plans[0]


def observe_distinct_centered_norm_caller(module, *, hidden_width):
    """Passive family-independent graph selection; legacy staged norms unchanged."""
    # This new primitive owns a RAW single gamma, not legacy gamma+beta or
    # custom-autograd staged norms. Do not turn a two-mean shape hint into
    # admission or disturb the established explicit StableLayerNorm contract.
    if set(dict(module.named_parameters())) != {'weight'} or list(module.children()) or list(module.buffers()):
        return None
    names = []
    class Probe(TorchDispatchMode):
        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            names.append(str(op))
            return op(*args, **(kwargs or {}))
    view = _isolated_modules(module)
    raw = getattr(module, 'weight', None)
    if raw is None or raw.shape != (hidden_width,):
        return None
    view._parameters['weight'] = nn.Parameter(torch.ones(hidden_width).bfloat16(), requires_grad=False)
    from .dense_attention_return_observation import _Readonly
    with torch.random.fork_rng(devices=[]), torch.no_grad(), _Readonly(view), Probe():
        view(torch.linspace(-1, 1, 2 * hidden_width).reshape(1, 2, hidden_width).bfloat16())
    if 'aten.native_layer_norm.default' in names or names.count('aten.mean.dim') != 2 or 'aten.sub.Tensor' not in names:
        return None
    return observe_centered_norm_caller(module, hidden_width=hidden_width)

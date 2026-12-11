"""Actual separate SiLU gate/up/down consumer proof; no guessed activation."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules


@dataclass(frozen=True)
class DenseSeparateSwiGLUObservation:
    mlp_path: str
    gate_path: str
    up_path: str
    down_path: str
    call_order: tuple

    def provenance(self):
        return dict(contract='actual_separate_single_op_silu_left_times_up_right_v1',
            mlp_path=self.mlp_path, gate_path=self.gate_path, up_path=self.up_path,
            down_path=self.down_path, call_order=self.call_order,
            native_owner='existing_DenseGatedMLP', numerical_accepted=False)


class _Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.values, self.order, self.retained = {}, [], []

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        name, kwargs = str(op), kwargs or {}
        if name == 'aten.silu.default' and args == (self.values.get('gate'),) and not kwargs:
            role = 'silu'
        elif (name == 'aten.mul.Tensor' and len(args) == 2
                and args[0] is self.values.get('silu') and args[1] is self.values.get('up') and not kwargs):
            role = 'product'
        else:
            raise ValueError(f'unrepresented separate SwiGLU operation/order: {name}')
        if role in self.values:
            raise ValueError('separate SwiGLU has a repeated unary/product consumer')
        value = op(*args, **kwargs)
        self.values[role] = value
        self.order.append(role)
        self.retained.append(value)
        return value


class _Projection(nn.Module):
    def __init__(self, trace, role, source, result):
        super().__init__()
        self.trace, self.role, self.source, self.result = trace, role, source, result

    def forward(self, value):
        expected = self.source if self.role in ('gate', 'up') else self.trace.values.get('product')
        if value is not expected or self.role in self.trace.values:
            raise ValueError('separate SwiGLU projection consumes unrepresented input/repeated state')
        self.trace.values[self.role] = self.result
        self.trace.order.append(self.role)
        return self.result


def observe_separate_swiglu(model, mapping):
    if not mapping.mlp_path or mapping.mlp_path == mapping.path:
        raise ValueError('separate SwiGLU needs its actual MLP callable path')
    gate, up, down = (mapping.projection(role) for role in ('gate', 'up', 'down'))
    observations = []
    for rows in (2, 3):
        original = model.get_submodule(mapping.mlp_path)
        view = _isolated_modules(original)
        trace = _Trace()
        source = torch.zeros(1, rows, gate.input_features, dtype=torch.bfloat16)
        g = torch.linspace(-4, 4, rows * gate.output_features).reshape(1, rows, gate.output_features).bfloat16()
        u = torch.linspace(2, -1, rows * up.output_features).reshape(1, rows, up.output_features).bfloat16()
        output = torch.zeros_like(source)
        for role, path, result in (('gate', gate.path, g), ('up', up.path, u), ('down', down.path, output)):
            owner = view
            parts = path.removeprefix(mapping.mlp_path + '.').split('.')
            for part in parts[:-1]:
                owner = owner._modules[part]
            owner._modules[parts[-1]] = _Projection(trace, role, source, result)
        with torch.random.fork_rng(devices=[]), torch.no_grad(), trace:
            actual = view(source)
        if actual is not output or tuple(trace.order) != ('gate', 'silu', 'up', 'product', 'down'):
            raise ValueError('separate SwiGLU requires actual single-op SiLU, product and raw down return')
        observations.append(DenseSeparateSwiGLUObservation(mapping.mlp_path, gate.path, up.path, down.path,
            tuple(trace.order)))
    assert observations[0] == observations[1]
    return observations[0]

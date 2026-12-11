"""Bind an actual stateless unary expression to separate gate/up/down.

Config activation labels cannot distinguish fused tanh GELU from staged GELU.
Record the actual consumer and input adjoint, preserving product operand order
and every dtype boundary. This additive component is not public admission.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_activation_expression import DenseActivationExpression, observe_dense_activation_expression
from .dense_input_edges import _isolated_modules


@dataclass(frozen=True)
class DenseSeparateGatedActivationObservation:
    mlp_path: str
    gate_path: str
    up_path: str
    down_path: str
    activation_path: str
    expression: DenseActivationExpression
    call_order: tuple

    def provenance(self):
        return dict(contract='actual_separate_unary_gate_left_times_up_right_v1', mlp_path=self.mlp_path,
            gate_path=self.gate_path, up_path=self.up_path, down_path=self.down_path,
            activation_path=self.activation_path, expression=self.expression.provenance(),
            call_order=self.call_order, native_mlp_implemented=False, numerical_native_accepted=False)


class _Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.values, self.order, self.consumers, self.retained = {}, [], [], []
        self.activation_depth = 0

    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.activation_depth:
            # The unique actual unary consumer is independently captured and
            # validated by DenseActivationExpression before returning a plan.
            return operation(*args, **kwargs)
        if (str(operation) != 'aten.mul.Tensor' or len(args) != 2 or kwargs
                or args[0] is not self.values.get('activation') or args[1] is not self.values.get('up')
                or 'product' in self.values):
            raise ValueError(f'unrepresented separate gated consumer arithmetic/order: {operation}')
        result = operation(*args, **kwargs)
        self.values['product'] = result
        self.order.append('product')
        self.retained.append(result)
        return result


class _Projection(nn.Module):
    def __init__(self, trace, role, hidden, result):
        super().__init__()
        self.trace, self.role, self.hidden, self.result = trace, role, hidden, result

    def forward(self, source):
        expected = self.hidden if self.role in ('gate', 'up') else self.trace.values.get('product')
        if source is not expected or self.role in self.trace.values:
            raise ValueError('separate gated projection has unrepresented input/repeated ownership')
        self.trace.order.append(self.role)
        self.trace.values[self.role] = self.result
        return self.result


def _probe(original, paths, gate, up, rows):
    view, trace = _isolated_modules(original), _Trace()
    view.train()
    source = torch.zeros(1, rows, gate.input_features, dtype=torch.bfloat16)
    g = torch.linspace(-4.25, 4.25, rows*gate.output_features).reshape(1, rows, gate.output_features).bfloat16()
    u = torch.linspace(1.5, -1.125, rows*up.output_features).reshape_as(g).bfloat16()
    output = torch.zeros_like(source)
    for role, relative, value in zip(('gate','up','down'), paths, (g,u,output), strict=True):
        parent, _, attribute = relative.rpartition('.')
        owner = view.get_submodule(parent) if parent else view
        if not relative or attribute not in owner._modules:
            raise ValueError('separate gated projection is not an actual mapped child')
        owner._modules[attribute] = _Projection(trace, role, source, value)
    if list(view.parameters()) or list(view.buffers()):
        raise ValueError('separate gated MLP has unrepresented state outside its projections')
    handles = []
    def before(path):
        def called(module, args, kwargs):
            if len(args) == 1 and args[0] is trace.values.get('gate'):
                if kwargs:
                    raise ValueError('separate gated unary consumer has unrepresented keyword inputs')
                trace.activation_depth += 1
        return called
    def after(path):
        def called(module, args, kwargs, result):
            if len(args) == 1 and args[0] is trace.values.get('gate'):
                trace.activation_depth -= 1
                if (not isinstance(result, torch.Tensor) or result.shape != g.shape or result.dtype != g.dtype):
                    raise ValueError('separate gated unary consumer changed actual BF16 geometry')
                trace.consumers.append(path)
                trace.values['activation'] = result
                trace.order.append('activation')
                trace.retained.append(result)
        return called
    for path, module in view.named_modules():
        if path and not any(path == p or path.startswith(p+'.') for p in paths):
            handles.extend((module.register_forward_pre_hook(before(path), with_kwargs=True),
                            module.register_forward_hook(after(path), with_kwargs=True)))
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad(), trace:
            result = view(source)
    finally:
        for handle in handles:
            handle.remove()
    if (result is not output or trace.activation_depth or len(trace.consumers) != 1
            or tuple(trace.order) != ('gate','activation','up','product','down')):
        raise ValueError('separate gated MLP needs one actual unary, left product and raw down return')
    path = trace.consumers[0]
    module = view.get_submodule(path)
    expression = observe_dense_activation_expression(module)
    # Actual caller is B1/T/I; native owner uses a flat T/I. Verify their host
    # forward and true input adjoint bytes at the mapped intermediate width.
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        leaf = g.clone().requires_grad_()
        gradient = torch.linspace(.875, -1.125, g.numel()).reshape_as(g).bfloat16()
        expected = module(leaf)
        derivative, = torch.autograd.grad(expected, leaf, gradient)
    output, saved = expression.forward(g.reshape(rows, gate.output_features))
    dx = expression.backward(saved, gradient.reshape_as(output))
    bits = lambda value: value.detach().contiguous().view(torch.uint8).reshape(-1)
    if not torch.equal(bits(output), bits(expected)) or not torch.equal(bits(dx), bits(derivative)):
        raise ValueError('actual separate gated unary/adjoint differs at its B1/flat boundary')
    return path, expression


def observe_separate_gated_activation(model, layer_map):
    if not layer_map.mlp_path or layer_map.mlp_path == layer_map.path:
        raise ValueError('separate gated observation needs an actual MLP callable')
    try:
        gate, up, down = (layer_map.projection(role) for role in ('gate','up','down'))
    except KeyError as error:
        raise ValueError('separate gated observation needs unique gate/up/down roles') from error
    if (gate.path == up.path or len({gate.path,up.path,down.path}) != 3
            or any(not p.path.startswith(layer_map.mlp_path+'.') for p in (gate,up,down))
            or gate.input_features != up.input_features or gate.output_features != up.output_features
            or down.input_features != gate.output_features or down.output_features != gate.input_features):
        raise ValueError('separate gated projection paths/geometry do not represent one MLP')
    paths = tuple(p.path[len(layer_map.mlp_path)+1:] for p in (gate,up,down))
    results = [_probe(model.get_submodule(layer_map.mlp_path), paths, gate, up, rows) for rows in (2,3)]
    if results[0] != results[1]:
        raise ValueError('separate gated consumer depends on unrepresented token geometry')
    path, expression = results[0]
    return DenseSeparateGatedActivationObservation(layer_map.mlp_path, gate.path, up.path, down.path,
        layer_map.mlp_path+'.'+path, expression, ('gate','activation','up','product','down'))

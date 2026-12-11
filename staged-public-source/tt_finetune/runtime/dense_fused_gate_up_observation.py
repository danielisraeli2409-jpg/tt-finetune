"""Observe the actual fused projection -> split -> SiLU/product -> down caller.

No model/config/activation-name dispatch. This tiny readonly TRAINING probe
establishes a primitive contract, not public admission or native acceptance.
The two halves remain ONE physical projection and ONE logical adapter pair.
"""
from dataclasses import dataclass
import inspect

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules


@dataclass(frozen=True)
class DenseFusedGateUpObservation:
    mlp_path: str
    fused_path: str
    down_path: str
    hidden_features: int
    intermediate_features: int
    gate_half: int
    product_order: tuple[str, str]

    def __post_init__(self):
        if (type(self.hidden_features) is not int or self.hidden_features <= 0
                or type(self.intermediate_features) is not int or self.intermediate_features <= 0
                or type(self.gate_half) is not int or self.gate_half not in (0, 1)
                or self.product_order not in (('up', 'activated_gate'), ('activated_gate', 'up'))
                or not self.mlp_path or not self.fused_path.startswith(self.mlp_path+'.')
                or not self.down_path.startswith(self.mlp_path+'.') or self.fused_path == self.down_path):
            raise ValueError('invalid actual fused gate/up caller contract')

    def provenance(self):
        return dict(contract='actual_fused_silu_gate_up_consumer_v1', mlp_path=self.mlp_path,
            fused_path=self.fused_path, down_path=self.down_path,
            hidden_features=self.hidden_features, intermediate_features=self.intermediate_features,
            gate_half=self.gate_half, up_half=1-self.gate_half, product_order=self.product_order,
            training_probes=(2, 3), cpu_actual_adjoint_checked=True, native_mlp_accepted=False)


class _Consumer(TorchDispatchMode):
    def __init__(self, fused, intermediate):
        super().__init__()
        self.fused, self.intermediate = fused, intermediate
        self.halves = self.activated = self.product = None
        self.gate_half = self.product_order = None
        self.operations = []
        self.in_projection = False

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if self.in_projection:
            return op(*args, **kwargs)
        if (op is torch.ops.aten.split.Tensor and self.halves is None and len(args) == 3
                and args[0] is self.fused and args[1] == self.intermediate
                and args[2] in (-1, 2) and not kwargs):
            result = op(*args, **kwargs)
            if len(result) != 2:
                raise ValueError('fused gate/up caller must split into exactly two equal halves')
            self.halves = tuple(result)
            self.operations.append('split')
            return result
        if (op is torch.ops.aten.silu.default and self.halves is not None
                and self.activated is None and len(args) == 1 and not kwargs):
            matches = [index for index, half in enumerate(self.halves) if args[0] is half]
            if len(matches) == 1:
                self.gate_half = matches[0]
                self.activated = op(*args, **kwargs)
                self.operations.append('silu')
                return self.activated
        if (op is torch.ops.aten.mul.Tensor and self.activated is not None
                and self.product is None and len(args) == 2 and not kwargs):
            up = self.halves[1-self.gate_half]
            if args[0] is up and args[1] is self.activated:
                self.product_order = ('up', 'activated_gate')
            elif args[0] is self.activated and args[1] is up:
                self.product_order = ('activated_gate', 'up')
            if self.product_order is not None:
                self.product = op(*args, **kwargs)
                self.operations.append('mul')
                return self.product
        raise ValueError(f'unrepresented fused gate/up caller primitive: {op}')


class _Projection(nn.Module):
    def __init__(self, *, role, hidden, fused, down_output, calls, consumer):
        super().__init__()
        self.role, self.hidden, self.fused = role, hidden, fused
        self.down_output, self.calls, self.consumer = down_output, calls, consumer

    def forward(self, source):
        self.calls.append(self.role)
        if self.role == 'gate_up':
            if source is not self.hidden:
                raise ValueError('fused gate/up projection has an unrepresented input consumer')
            return self.fused
        if source is not self.consumer.product or self.consumer.operations != ['split', 'silu', 'mul']:
            raise ValueError('fused gate/up down projection does not consume the actual product once')
        return self.down_output


def _invoke(view, hidden):
    signature = inspect.signature(view.forward)
    values = dict(x=hidden, hidden_states=hidden)
    missing = [name for name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL) and name not in values]
    if missing:
        raise ValueError(f'unrepresented required fused gate/up caller inputs: {missing}')
    return view(**{name: values[name] for name in signature.parameters if name in values})


def _probe(module, *, fused_relative, down_relative, hidden, intermediate, tokens):
    view = _isolated_modules(module)
    view.train()
    source = torch.zeros(1, tokens, hidden, dtype=torch.bfloat16)
    fused = torch.linspace(-4.25, 4.25, tokens*2*intermediate).reshape(1, tokens, 2*intermediate).bfloat16()
    fused.reshape(-1)[0] = 0.0
    fused.reshape(-1)[intermediate] = -0.0
    down_output = torch.zeros_like(source)
    calls = []
    consumer = _Consumer(fused, intermediate)
    for role, path in (('gate_up', fused_relative), ('down', down_relative)):
        parent, _, attribute = path.rpartition('.')
        owner = view.get_submodule(parent) if parent else view
        if not path or attribute not in owner._modules:
            raise ValueError('fused gate/up projections must be actual mapped children')
        owner._modules[attribute] = _Projection(role=role, hidden=source, fused=fused,
            down_output=down_output, calls=calls, consumer=consumer)
    if list(view.parameters()) or list(view.buffers()):
        raise ValueError('fused gate/up caller has unrepresented state outside its projections')
    with torch.random.fork_rng(devices=[]), torch.no_grad(), consumer:
        output = _invoke(view, source)
    if calls != ['gate_up', 'down'] or output is not down_output:
        raise ValueError('fused gate/up caller must consume its two projections and return the down output once')

    # Check the ACTUAL caller's training derivative, not merely the forward
    # op names: a custom autograd function can disguise a different adjoint.
    leaf = fused.clone().requires_grad_()
    gradient = torch.linspace(.875, -1.125, tokens*intermediate).reshape(1, tokens, intermediate).bfloat16()
    class AdjointProjection(nn.Module):
        def __init__(self, role):
            super().__init__()
            self.role = role
        def forward(self, value):
            if self.role == 'gate_up':
                return leaf
            return value
    for role, path in (('gate_up', fused_relative), ('down', down_relative)):
        parent, _, attribute = path.rpartition('.')
        owner = view.get_submodule(parent) if parent else view
        owner._modules[attribute] = AdjointProjection(role)
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        actual = _invoke(view, source)
        derivative, = torch.autograd.grad(actual, leaf, gradient)
    halves = leaf.detach().split(intermediate, dim=-1)
    gate, up = halves[consumer.gate_half], halves[1-consumer.gate_half]
    activated = torch.nn.functional.silu(gate)
    expected = up*activated if consumer.product_order[0] == 'up' else activated*up
    dgate = torch.ops.aten.silu_backward.default(gradient*up, gate)
    dup = gradient*activated
    expected_derivative = torch.cat((dgate, dup) if consumer.gate_half == 0 else (dup, dgate), dim=-1)
    bits = lambda value: value.detach().contiguous().view(torch.uint8).reshape(-1)
    if not torch.equal(bits(actual), bits(expected)) or not torch.equal(bits(derivative), bits(expected_derivative)):
        raise ValueError('actual fused gate/up training result or adjoint differs from its observed primitive contract')
    return consumer.gate_half, consumer.product_order


def observe_dense_fused_gate_up(model, layer_map):
    """Require actual mapped fused/down shapes, then observe both training probes."""
    try:
        fused, down = layer_map.projection('gate_up'), layer_map.projection('down')
    except KeyError as error:
        raise ValueError('actual fused gate/up mapping is required') from error
    mlp = layer_map.mlp_path
    hidden, intermediate = fused.input_features, down.input_features
    if (not mlp or mlp == layer_map.path or fused.output_features != 2*intermediate
            or down.output_features != hidden or hidden <= 0 or intermediate <= 0
            or not fused.path.startswith(mlp+'.') or not down.path.startswith(mlp+'.')):
        raise ValueError('actual fused gate/up mapping geometry is not represented')
    observed = [_probe(model.get_submodule(mlp), fused_relative=fused.path.removeprefix(mlp+'.'),
        down_relative=down.path.removeprefix(mlp+'.'), hidden=hidden, intermediate=intermediate,
        tokens=tokens) for tokens in (2, 3)]
    if observed[0] != observed[1]:
        raise ValueError('actual fused gate/up semantics change across physical token probes')
    return DenseFusedGateUpObservation(mlp, fused.path, down.path, hidden, intermediate, *observed[0])

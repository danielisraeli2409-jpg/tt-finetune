"""Bind an actual stateless activation to mapped ordinary MLP projections.

This is a tiny isolated CPU caller observation, not native MLP/model admission.
No activation/config/model-name dispatch. Existing accepted ordinary activation
owners remain unchanged. Functional-only or ambiguous unary consumers fail
closed until their own actual caller contract is represented.
"""
from dataclasses import dataclass
import inspect

import torch
from torch import nn

from .dense_activation_expression import DenseActivationExpression, observe_dense_activation_expression
from .dense_input_edges import _isolated_modules


@dataclass(frozen=True)
class DenseMappedActivationObservation:
    mlp_path: str
    up_path: str
    down_path: str
    activation_path: str
    hidden_features: int
    intermediate_features: int
    expression: DenseActivationExpression

    def direct_gelu_kind(self):
        nodes=self.expression.forward_nodes
        if len(nodes)!=1 or nodes[0].operator!='aten.gelu.default':
            raise ValueError('actual unary MLP caller is not one literal GELU operation')
        options=dict(nodes[0].kwargs)
        approximate=options.get('approximate',('literal','none'))
        if approximate not in (('literal','none'),('literal','tanh')) or options.keys()-{'approximate'}:
            raise ValueError('actual unary GELU uses an unrepresented approximation')
        return 'gelu' if approximate[1]=='none' else 'gelu_pytorch_tanh'

    def provenance(self):
        return dict(contract='actual_mapped_unary_mlp_consumer_v1', mlp_path=self.mlp_path,
            up_path=self.up_path, down_path=self.down_path, activation_path=self.activation_path,
            hidden_features=self.hidden_features, intermediate_features=self.intermediate_features,
            expression=self.expression.provenance(),
            actual_training_b1_3d_to_flat_2d_probes=(2, 3), native_mlp_accepted=False)


class _Projection(nn.Module):
    def __init__(self, *, role, hidden, up, calls):
        super().__init__()
        self.role, self.hidden, self.up, self.calls = role, hidden, up, calls

    def forward(self, source):
        self.calls.append((self.role, source))
        if self.role == 'up':
            if source is not self.hidden:
                raise ValueError('mapped MLP up projection has an unrepresented input consumer')
            return self.up
        if not isinstance(source, torch.Tensor) or source.shape != self.up.shape or source.dtype != self.up.dtype:
            raise ValueError('mapped MLP down projection has unrepresented activation geometry')
        return torch.zeros_like(self.hidden)


def _probe(module, *, up_relative, down_relative, hidden_features, intermediate_features, tokens):
    view = _isolated_modules(module)
    view.train()
    hidden = torch.zeros(1, tokens, hidden_features, dtype=torch.bfloat16)
    up = torch.linspace(-4.25, 4.25, tokens*intermediate_features).reshape(1, tokens, intermediate_features).bfloat16()
    calls, consumers, handles = [], [], []
    def replace(path, replacement):
        parent, _, attribute = path.rpartition('.')
        owner = view.get_submodule(parent) if parent else view
        if not path or attribute not in owner._modules:
            raise ValueError('mapped MLP projection is not an actual child module')
        owner._modules[attribute] = replacement
    for role, path in (('up', up_relative), ('down', down_relative)):
        replace(path, _Projection(role=role, hidden=hidden, up=up, calls=calls))
    if list(view.parameters()) or list(view.buffers()):
        raise ValueError('mapped MLP contains unrepresented state outside its two projections')

    def hook(path):
        def called(child, args, kwargs, result):
            if len(args) == 1 and args[0] is up:
                if kwargs or not isinstance(result, torch.Tensor):
                    raise ValueError('mapped MLP unary consumer has unrepresented arguments or output')
                consumers.append((path, result))
        return called
    for path, child in view.named_modules():
        if path and path not in (up_relative, down_relative):
            handles.append(child.register_forward_hook(hook(path), with_kwargs=True))
    values = dict(hidden_states=hidden, x=hidden, residual=hidden)
    signature = inspect.signature(view.forward)
    missing = [name for name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL) and name not in values]
    try:
        if missing:
            raise ValueError(f'unrepresented required mapped MLP inputs: {missing}')
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            view(**{name: values[name] for name in signature.parameters if name in values})
    finally:
        for handle in handles:
            handle.remove()
    if [role for role, _value in calls] != ['up', 'down']:
        raise ValueError('mapped MLP does not consume each represented projection exactly once')
    if len(consumers) != 1 or consumers[0][1] is not calls[1][1]:
        raise ValueError('mapped MLP has no unique direct actual unary activation consumer')
    path, _output = consumers[0]
    activation = view.get_submodule(path)
    expression = observe_dense_activation_expression(activation)
    # The engine uses a flat B1 matrix, while the ACTUAL caller uses B1/T/I.
    # Validate both the actual training result and its real adjoint at this
    # mapped intermediate width, not only the recorder's generic 2D fixtures.
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        leaf = up.clone().requires_grad_()
        gradient = torch.linspace(.875, -1.125, up.numel()).reshape_as(up).bfloat16()
        expected = activation(leaf)
        derivative, = torch.autograd.grad(expected, leaf, gradient)
    output, saved = expression.forward(up.reshape(tokens, intermediate_features))
    dx = expression.backward(saved, gradient.reshape_as(output))
    def bits(value):
        return value.contiguous().view(torch.uint8).reshape(-1)
    if (expected.shape != up.shape or expected.dtype != up.dtype
            or not torch.equal(bits(output), bits(expected.detach()))
            or not torch.equal(bits(dx), bits(derivative))):
        raise ValueError('actual mapped training activation or adjoint differs at its B1/flat boundary')
    return path, expression


def observe_dense_mlp_activation(model, layer_map):
    """Actual up -> stateless child -> down TRAINING consumer, no label guesses."""
    mlp_path = layer_map.mlp_path
    if not mlp_path or mlp_path == layer_map.path:
        raise ValueError('mapped activation requires an actual separate ordinary MLP callable')
    try:
        up, down = (layer_map.projection(role) for role in ('mlp_up', 'mlp_down'))
    except KeyError as error:
        raise ValueError('mapped activation requires unique ordinary up/down roles') from error
    if (not up.path.startswith(mlp_path+'.') or not down.path.startswith(mlp_path+'.')
            or up.path == down.path or up.input_features != down.output_features
            or up.output_features != down.input_features
            or any(type(value) is not int or value <= 0 for value in (up.input_features, up.output_features))):
        raise ValueError('mapped activation projection paths/geometry do not describe one ordinary MLP')
    arguments = dict(up_relative=up.path[len(mlp_path)+1:], down_relative=down.path[len(mlp_path)+1:],
        hidden_features=up.input_features, intermediate_features=up.output_features)
    probes = [_probe(model.get_submodule(mlp_path), tokens=tokens, **arguments) for tokens in (2, 3)]
    if probes[0] != probes[1]:
        raise ValueError('mapped activation consumer depends on unrepresented caller geometry')
    path, expression = probes[0]
    return DenseMappedActivationObservation(mlp_path, up.path, down.path, mlp_path+'.'+path,
        up.input_features, up.output_features, expression)

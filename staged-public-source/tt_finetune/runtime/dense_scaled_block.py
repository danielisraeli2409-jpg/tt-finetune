"""Distinct observed wrapped-scalar residual DAG, not blanket RMS admission.

Actual block forward and its residual-only CPU input adjoint are observed with
independent attention/MLP leaves. Norms/projections are structural stubs here;
their numerical contracts need separate owners. Legacy unscaled DAGs remain
strict and unchanged. Scalar phases MUST NOT move across adds or norms.
"""
from dataclasses import dataclass
import inspect
import math

import torch

from .dense_block_observation import DenseBlockContract, _TraceAdds, _build_dense_block_probe


def _leaves(node):
    if not isinstance(node, tuple) or not node:
        raise ValueError('scaled residual needs explicit typed nodes')
    if node[0] == 'add' and len(node) == 3:
        return _leaves(node[1]) + _leaves(node[2])
    if node[0] == 'scalar' and len(node) == 4:
        if (node[1] not in ('mul', 'div') or type(node[2]) not in (int, float)
                or not math.isfinite(node[2]) or node[2] <= 0
                or _leaves(node[3]) not in ([('attention',)], [('mlp',)])):
            raise ValueError('scaled residual phases must consume one actual branch, not a sum/input')
        return _leaves(node[3])
    if len(node) == 1 and node[0] in ('input', 'attention', 'mlp'):
        return [node]
    raise ValueError('unrepresented scaled residual operation')


@dataclass(frozen=True)
class DenseScaledBlockContract(DenseBlockContract):
    def __post_init__(self):
        if (self.dropout_sites or self.parallel or self.attention_norm != 'input' or self.mlp_norm != 'post'
                or sorted(_leaves(self.output_tree)) != [('attention',), ('input',), ('mlp',)]
                or sorted(_leaves(self.mlp_source_tree)) != [('attention',), ('input',)]
                or self.mlp_source_tree not in self.output_tree[1:]
                or not self.phases):
            raise ValueError('scaled block requires complete shared sequential residual/branch scalar ownership')

    @property
    def phases(self):
        def visit(tree):
            if tree[0] == 'add':
                return visit(tree[1]) + visit(tree[2])
            if tree[0] == 'scalar':
                return visit(tree[3]) + ((tree[1], tree[2], torch.bfloat16),)
            return ()
        return visit(self.output_tree)

    def provenance(self):
        return dict(contract='actual_bf16_sequential_scaled_residual_and_cpu_adjoint_v1',
            output_tree=self.output_tree, mlp_source_tree=self.mlp_source_tree,
            attention_norm=self.attention_norm, mlp_norm=self.mlp_norm,
            actual_residual_cpu_adjoint_observed=True, norm_projection_numerics_observed=False,
            numerical_native_accepted=False, lifecycle_accepted=False)


class _TraceScalars(_TraceAdds):
    def __init__(self):
        super().__init__()
        self.leaves = {}

    def tagged(self, value, tag):
        if tag in (('attention',), ('mlp',)):
            if tag[0] in self.leaves:
                raise ValueError('scaled residual probe requires one actual independent branch call')
            offset = .1875 if tag[0] == 'attention' else -.3125
            value = (torch.linspace(-2, 3, value.numel()).reshape_as(value) + offset).bfloat16().requires_grad_()
            self.leaves[tag[0]] = value
        return super().tagged(value, tag)

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if str(function) in ('aten.mul.Tensor', 'aten.div.Tensor'):
            if (len(args) != 2 or kwargs or not isinstance(args[0], torch.Tensor)
                    or args[0].dtype != torch.bfloat16 or type(args[1]) not in (int, float)
                    or not math.isfinite(args[1]) or args[1] <= 0):
                raise ValueError('scaled residual only owns positive BF16 wrapped scalar phases')
            origin = self.tag(args[0])
            if _leaves(origin) not in ([('attention',)], [('mlp',)]):
                raise ValueError('scalar must not consume the input/shared residual')
            value = function(*args, **kwargs)
            if value.dtype != torch.bfloat16 or value.shape != args[0].shape:
                raise ValueError('residual scalar changed actual BF16 geometry')
            return super().tagged(value, ('scalar', 'mul' if str(function) == 'aten.mul.Tensor' else 'div',
                                         args[1], origin))
        return super().__torch_dispatch__(function, types, args, kwargs)


def _replay(tree, leaves):
    if tree[0] == 'add':
        return _replay(tree[1], leaves) + _replay(tree[2], leaves)
    if tree[0] == 'scalar':
        value = _replay(tree[3], leaves)
        return value * tree[2] if tree[1] == 'mul' else value / tree[2]
    return leaves[tree[0]]


def observe_dense_scaled_block(model, mapping, *, hidden_features, attention_return_contract):
    records = []
    for rows in (2, 3):
        view, trace, dropout = _build_dense_block_probe(model, mapping,
            attention_return_contract=attention_return_contract, trace_factory=_TraceScalars)
        source = torch.linspace(-3, 2, rows * hidden_features).reshape(1, rows, hidden_features).bfloat16().requires_grad_()
        trace.tagged(source, ('input',))
        values = dict(hidden_states=source, attention_mask=None, head_mask=None, layer_past=None,
            past_key_value=None, past_key_values=None, use_cache=False, output_attentions=False,
            position_ids=torch.arange(rows).reshape(1, rows), cache_position=torch.arange(rows),
            position_embeddings=(torch.ones(1, rows, hidden_features), torch.zeros(1, rows, hidden_features)))
        signature = inspect.signature(view.forward)
        missing = [name for name, parameter in signature.parameters.items()
            if parameter.default is inspect.Parameter.empty and parameter.kind not in
               (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL) and name not in values]
        if missing:
            raise ValueError(f'unrepresented scaled block inputs: {missing}')
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), trace, dropout:
            output = view(**{name: values[name] for name in signature.parameters if name in values})
        output = output[0] if isinstance(output, tuple) else output
        contract = DenseScaledBlockContract(trace.tag(output), trace.attention_norm,
                                           trace.mlp_norm, trace.mlp_source_tree)
        leaves = {'input': source, **trace.leaves}
        gradient = torch.linspace(1.125, -.875, source.numel()).reshape_as(source).bfloat16()
        replay = _replay(contract.output_tree, leaves)
        with torch.enable_grad():
            actual = torch.autograd.grad(output, tuple(leaves.values()), gradient, retain_graph=True)
            expected = torch.autograd.grad(replay, tuple(leaves.values()), gradient)
        bits = lambda value: value.detach().contiguous().view(torch.uint8)
        if (not torch.equal(bits(output), bits(replay)) or
                any(not torch.equal(bits(a), bits(b)) for a, b in zip(actual, expected, strict=True))):
            raise ValueError('actual scaled residual forward/input adjoint differs from its observed graph')
        records.append(contract)
    if records[0] != records[1]:
        raise ValueError('scaled residual depends on unrepresented token geometry')
    return records[0]


def apply_bf16_scalar_phase(value, *, operation, scalar, destinations, name):
    """One observed phase; retire its DPS result before another DPS consumer."""
    if (operation not in ('mul', 'div') or type(scalar) not in (int, float)
            or not math.isfinite(scalar) or scalar <= 0 or value.ndim != 2
            or value.dtype != torch.bfloat16 or value.device != destinations.device):
        raise ValueError('scalar owner requires its actual BF16 matrix/positive wrapped phase')
    if value.device.type == 'cpu':
        return (value.float() * scalar if operation == 'mul' else value.float() / scalar).bfloat16()
    if value.device.type != 'xla':
        raise ValueError('scalar phase has no other native owner')
    from tt_finetune.kernels.tt_lang_bf16_scalar_boundary import build_bf16_scalar_boundary
    from .segmented_resident_engine import _device_data_leaves
    key = 'scaled.' + name
    target = destinations.buffer(key, tuple(value.shape))
    result = build_bf16_scalar_boundary(rows=value.shape[0], columns=value.shape[1],
        operations=((operation, scalar),))(value, target)
    unique = tuple({id(v): v for v in (value, target, result)}.values())
    mapping = dict(zip(map(id, unique), _device_data_leaves(unique, allow_materialized_aliases=True), strict=True))
    destinations.finish_scalar_after_boundary(key,source=target,replacement=mapping[id(target)],
        retired_tensors=tuple(mapping.values()))
    return mapping[id(result)]

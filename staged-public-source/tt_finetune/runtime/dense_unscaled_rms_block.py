"""Observed unscaled sequential pre-RMS residual DAG and CPU adjoint.

Distinct from wrapped-scalar blocks: even an explicit multiply by one is a
different typed contract. This observes residual edges only, not norm/projection
numerics or native admission. Actual branch leaves are independent CPU probes.
"""
from dataclasses import dataclass
import inspect

import torch

from .dense_block_observation import DenseBlockContract, _build_dense_block_probe
from .dense_scaled_block import _TraceScalars, _replay


class _TraceSharedResidual(_TraceScalars):
    def __init__(self):
        super().__init__()
        self.add_edges = []

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        value = super().__torch_dispatch__(function, types, args, kwargs)
        if str(function) == 'aten.add.Tensor':
            self.add_edges.append((value, args[0], args[1]))
        return value


@dataclass(frozen=True)
class DenseUnscaledRMSBlockContract(DenseBlockContract):
    def __post_init__(self):
        super().__post_init__()
        if (self.dropout_sites or self.parallel or self.attention_norm != 'input'
                or self.mlp_norm != 'post' or self.mlp_source_tree not in self.output_tree[1:]):
            raise ValueError('unscaled pre-RMS block requires its shared sequential residual and two norm inputs')

    def provenance(self):
        return dict(contract='actual_unscaled_sequential_pre_rms_residual_and_cpu_adjoint_v1',
            output_tree=self.output_tree, mlp_source_tree=self.mlp_source_tree,
            attention_norm=self.attention_norm, mlp_norm=self.mlp_norm,
            actual_residual_cpu_adjoint_observed=True, actual_shared_residual_identity_observed=True,
            artificial_scalar_phases=False,
            norm_projection_numerics_observed=False, native_numerical_accepted=False,
            full_model_accepted=False, lifecycle_accepted=False)


def observe_unscaled_rms_block(model, mapping, *, hidden_features, attention_return_contract, batch_size=1):
    """Observe actual block at two lengths, retaining original add operands.

    Real norm/branch modules are structural stubs. Nonzero independent leaves
    and input-only autograd reject detached/recomputed shared residual edges.
    No original model parameters, training flags or RNG state are modified.
    """
    if (type(hidden_features) is not int or hidden_features <= 0
            or type(batch_size) is not int or batch_size <= 0):
        raise ValueError('unscaled residual needs its actual positive hidden width')
    records = []
    for rows in (2, 3):
        view, trace, dropout = _build_dense_block_probe(model, mapping,
            attention_return_contract=attention_return_contract, trace_factory=_TraceSharedResidual)
        if mapping.post_attention_norm_path is None:
            raise ValueError('unscaled pre-RMS residual requires its real second normalization consumer')
        norm_inputs = []
        def capture_norm(module, args):
            if len(args) != 1 or norm_inputs:
                raise ValueError('shared unscaled residual requires one second-norm call')
            norm_inputs.append(args[0])
        view.get_submodule(mapping.post_attention_norm_path.removeprefix(mapping.path+'.')).register_forward_pre_hook(capture_norm)
        source = torch.linspace(-3, 2, batch_size*rows*hidden_features).reshape(batch_size, rows, hidden_features).bfloat16()
        source.reshape(-1)[0] = -0.
        source.requires_grad_()
        trace.tagged(source, ('input',))
        values = dict(hidden_states=source, attention_mask=None, head_mask=None, layer_past=None,
            past_key_value=None, past_key_values=None, use_cache=False, output_attentions=False,
            position_ids=torch.arange(rows).reshape(1, rows), cache_position=torch.arange(rows),
            position_embeddings=(torch.ones(1, rows, hidden_features), torch.zeros(1, rows, hidden_features)))
        signature = inspect.signature(view.forward)
        if any(name not in values and parameter.default is inspect.Parameter.empty
                and parameter.kind not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL)
                for name, parameter in signature.parameters.items()):
            raise ValueError('unscaled residual has unrepresented required block inputs')
        with torch.random.fork_rng(devices=[]), torch.enable_grad(), trace, dropout:
            output = view(**{name: values[name] for name in signature.parameters if name in values})
        output = output[0] if isinstance(output, tuple) else output
        contract = DenseUnscaledRMSBlockContract(trace.tag(output), trace.attention_norm,
                                                trace.mlp_norm, trace.mlp_source_tree)
        outer = [operands for value, *operands in trace.add_edges if value is output]
        if len(norm_inputs) != 1 or len(outer) != 1 or not any(value is norm_inputs[0] for value in outer[0]):
            raise ValueError('actual output must consume the SAME shared residual as the second norm, not a recomputation')
        leaves = {'input': source, **trace.leaves}
        gradient = torch.linspace(1.125, -.875, source.numel()).reshape_as(source).bfloat16()
        gradient.reshape(-1)[0] = -0.
        with torch.enable_grad():
            replay = _replay(contract.output_tree, leaves)
            actual = torch.autograd.grad(output, tuple(leaves.values()), gradient, retain_graph=True)
            expected = torch.autograd.grad(replay, tuple(leaves.values()), gradient)
        bits = lambda value: value.detach().contiguous().view(torch.uint8)
        if (not torch.equal(bits(output), bits(replay))
                or any(not torch.equal(bits(a), bits(b)) for a, b in zip(actual, expected, strict=True))):
            raise ValueError('actual unscaled residual forward/input adjoint differs from the observed shared graph')
        records.append(contract)
    if records[0] != records[1]:
        raise ValueError('actual unscaled residual depends on unrepresented physical geometry')
    return records[0]

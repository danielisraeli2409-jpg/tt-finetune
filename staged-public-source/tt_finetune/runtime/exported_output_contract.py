"""Restore torch.export's public output/mutation ABI at the TT frontend edge.

The decomposed GraphModule returns mutation payloads BEFORE user outputs.
They are not additional public results. AOTAutograd owns its own output ABI
and must receive its original executor unchanged. No tensor arithmetic,
reduction, precision, random input or device synchronization is introduced.
"""
from functools import wraps
import importlib


CONTRACT = 'torch_export_user_outputs_and_input_mutations_v1'


def restore_exported_outputs(outputs, full_inputs, signature):
    """Apply explicit export mutations, returning only flat user outputs.

    Validate every target before making any write. In particular, never copy a
    TT mutation back to an accidentally CPU-resident caller via a host fallback.
    Unsupported output kinds fail closed, rather than being silently dropped.
    """
    import torch
    from torch.export.graph_signature import InputKind, OutputKind

    specs = signature.output_specs
    if all(spec.kind == OutputKind.USER_OUTPUT for spec in specs):
        return outputs
    if not isinstance(outputs, (tuple, list)) or len(outputs) != len(specs):
        raise ValueError('export output payload does not match its signature')
    if len(full_inputs) != len(signature.input_specs):
        raise ValueError('export input payload does not match its signature')
    mutations, users, targets = [], [], set()
    for spec, value in zip(specs, outputs, strict=True):
        if spec.kind == OutputKind.USER_OUTPUT:
            users.append(value)
            continue
        if spec.kind == OutputKind.USER_INPUT_MUTATION:
            indices = [index for index, entry in enumerate(signature.input_specs)
                if entry.kind == InputKind.USER_INPUT and getattr(entry.arg, 'name', None) == spec.target]
        elif spec.kind == OutputKind.BUFFER_MUTATION:
            indices = [index for index, entry in enumerate(signature.input_specs)
                if entry.kind == InputKind.BUFFER and entry.target == spec.target]
        else:
            raise ValueError(f'unrepresented export output kind: {spec.kind}')
        if len(indices) != 1 or indices[0] in targets:
            raise ValueError('export mutation target is missing, ambiguous or repeated')
        index = indices[0]
        destination = full_inputs[index]
        if not isinstance(destination, torch.Tensor) or not isinstance(value, torch.Tensor):
            raise ValueError('export mutation needs a tensor source and destination')
        if (destination.shape != value.shape or destination.dtype != value.dtype
                or destination.device != value.device):
            raise ValueError('export mutation geometry/dtype/device differs from its input')
        targets.add(index)
        mutations.append((destination, value))
    with torch.no_grad():
        for destination, value in mutations:
            destination.copy_(value)
    return tuple(users)


class _ExportedOutputExecutor:
    """Keep execution/compile ownership in the existing qualified executor."""

    def __init__(self, executor):
        self.executor = executor

    def __getattr__(self, name):
        return getattr(self.executor, name)

    def __call__(self, *args):
        outputs = self.executor(*args)
        return restore_exported_outputs(outputs, self.executor.params_and_consts + tuple(args), self.executor.signature)


def install_tt_exported_output_contract(backend=None):
    """Wrap only non-AOT exported graphs with actual output mutations.

    No vendored-runtime edit. No model dispatch. Non-mutating and AOT executor
    objects (including their saved tensors/backward ABI) are returned literally
    unchanged. Install before the first torch.compile call in a fresh worker.
    """
    backend = importlib.import_module('tt_torch.backend.backend') if backend is None else backend
    original = backend.fw_compiler
    installed = getattr(original, '_tt_finetune_exported_output_contract', None)
    if installed is not None:
        if installed != CONTRACT:
            raise RuntimeError('another export-output ABI contract is already installed')
        return dict(contract=CONTRACT, non_AOT_only=True, mutation_graphs_only=True)

    @wraps(original)
    def compiler(gm, example_inputs, options, aot_graph_signature=None):
        executor = original(gm, example_inputs, options, aot_graph_signature=aot_graph_signature)
        if aot_graph_signature is not None or not executor.has_output_mutations:
            return executor
        return _ExportedOutputExecutor(executor)

    compiler._tt_finetune_exported_output_contract = CONTRACT
    backend.fw_compiler = compiler
    return dict(contract=CONTRACT, non_AOT_only=True, mutation_graphs_only=True)

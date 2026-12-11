"""Actual four-boundary RMS block lineage, not checkpoint-name admission.

Input and branch-output norms are four DISTINCT consumers. This additive
contract observes their real order and frozen RMS callables on isolated tiny
CPU probes. It does not route a model to a native executor: attention, MLP,
model-edge scalars and physical geometry need their separate contracts.
"""
from dataclasses import dataclass
import inspect

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules
from .dense_rms_norm_caller import DenseRMSNormCaller, observe_rms_norm_caller


_ROLES = ('attention_input', 'attention_output', 'mlp_input', 'mlp_output')


def _add_pair(tree, first, second):
    return (isinstance(tree, tuple) and len(tree) == 3 and tree[0] == 'add'
        and ((tree[1] == first and tree[2] == second) or (tree[1] == second and tree[2] == first)))


@dataclass(frozen=True)
class DensePrePostNormBlockContract:
    norm_paths: tuple
    norm_callers: tuple
    attention_input_tree: tuple
    attention_residual_tree: tuple
    mlp_input_tree: tuple
    output_tree: tuple
    call_order: tuple

    def __post_init__(self):
        if (tuple(role for role, _ in self.norm_paths) != _ROLES
                or len({path for _, path in self.norm_paths}) != 4
                or any(not isinstance(path, str) or not path for _, path in self.norm_paths)
                or tuple(role for role, _ in self.norm_callers) != _ROLES
                or any(not isinstance(caller, DenseRMSNormCaller) for _, caller in self.norm_callers)):
            raise ValueError('pre/post RMS block requires four distinct actual typed norm consumers')
        paths = dict(self.norm_paths)
        expected_attention_input = ('norm', paths['attention_input'], ('input',))
        attention_output = ('norm', paths['attention_output'], ('attention',))
        expected_mlp_input = ('norm', paths['mlp_input'], self.attention_residual_tree)
        mlp_output = ('norm', paths['mlp_output'], ('mlp',))
        if (self.attention_input_tree != expected_attention_input
                or not _add_pair(self.attention_residual_tree, ('input',), attention_output)
                or self.mlp_input_tree != expected_mlp_input
                or not _add_pair(self.output_tree, self.attention_residual_tree, mlp_output)
                or self.call_order != ('attention_input', 'attention', 'attention_output',
                                       'mlp_input', 'mlp', 'mlp_output')):
            raise ValueError('pre/post RMS block needs actual input -> branch -> output norm BEFORE residual, twice sequentially')

    def provenance(self):
        return dict(contract='actual_four_boundary_sequential_rms_block_v1', norm_paths=dict(self.norm_paths),
            norm_callers={role: caller.provenance() for role, caller in self.norm_callers},
            attention_input_tree=self.attention_input_tree,
            attention_residual_tree=self.attention_residual_tree, mlp_input_tree=self.mlp_input_tree,
            output_tree=self.output_tree, call_order=self.call_order,
            native_layer_implemented=False, numerical_native_accepted=False,
            scope='actual frozen RMS callers and structural lineage, not native admission')


class _Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.tags, self.retained, self.calls = {}, [], []
        self.attention_input = self.mlp_input = None
        self.suspended=False

    def tagged(self, value, tree):
        self.tags[id(value)] = tree
        self.retained.append(value)
        return value

    def tag(self, value):
        if id(value) not in self.tags:
            raise ValueError('pre/post RMS block consumes unowned arithmetic/state')
        return self.tags[id(value)]

    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.suspended:
            # Only the separate mask/consumer pre-hook owns this interval.
            # Underlying shared-state/value-lineage guards remain active.
            return operation(*args,**kwargs)
        if (str(operation) != 'aten.add.Tensor' or len(args) != 2
                or set(kwargs) - {'alpha'} or kwargs.get('alpha', 1) != 1):
            raise ValueError(f'pre/post RMS block has unrepresented residual arithmetic: {operation}')
        left, right = (self.tag(value) for value in args)
        return self.tagged(operation(*args, **kwargs), ('add', left, right))


class _Norm(nn.Module):
    def __init__(self, trace, path, result):
        super().__init__()
        self.trace, self.path, self.result = trace, path, result

    def forward(self, value):
        self.trace.calls.append(('norm', self.path))
        return self.trace.tagged(self.result, ('norm', self.path, self.trace.tag(value)))


class _Branch(nn.Module):
    def __init__(self, trace, role, result, return_contract):
        super().__init__()
        self.trace, self.role, self.result = trace, role, result
        self.return_contract = return_contract

    def forward(self, hidden_states, *args, **kwargs):
        if args or kwargs.get('residual') is not None:
            raise ValueError('pre/post RMS branch has unrepresented positional/residual inputs')
        tree = self.trace.tag(hidden_states)
        if tree[:1] != ('norm',):
            raise ValueError('pre/post RMS branch must consume an actual input norm')
        setattr(self.trace, self.role + '_input', tree)
        self.trace.calls.append((self.role,))
        result = self.trace.tagged(self.result, (self.role,))
        if self.role == 'attention':
            return (result, None) if self.return_contract is None else self.return_contract.pack(result)
        return result


def observe_dense_pre_post_norm_block_contract(model, layer_map, *, hidden_features,
                                               attention_return_contract=None):
    """Discover four norm roles by actual consumer lineage, not attribute names.

    All state outside the mapped attention/MLP must be four frozen RMS modules.
    Unknown norms/scalars/dropout/state fail closed. Two token geometries must
    agree. The original module flags, parameters and RNG are untouched.
    """
    if (not layer_map.mlp_path or layer_map.mlp_path == layer_map.path
            or type(hidden_features) is not int or hidden_features <= 0):
        raise ValueError('pre/post RMS observation needs an actual separate MLP and hidden geometry')
    if attention_return_contract is not None:
        from .dense_attention_return_observation import DenseAttentionReturnContract
        if not isinstance(attention_return_contract, DenseAttentionReturnContract):
            raise ValueError('pre/post RMS attention needs a typed actual return contract')
    original = model.get_submodule(layer_map.path)
    prefix = layer_map.path + '.'
    excluded = tuple(path.removeprefix(prefix) for path in (layer_map.attention_path, layer_map.mlp_path))
    callers = {}
    for path, module in original.named_modules():
        if not path or any(path == branch or path.startswith(branch + '.') for branch in excluded):
            continue
        weight = getattr(module, 'weight', None)
        if isinstance(weight, torch.Tensor) and weight.shape == (hidden_features,):
            callers[prefix + path] = observe_rms_norm_caller(module, hidden_width=hidden_features)
    if len(callers) != 4:
        raise ValueError('pre/post RMS observation needs exactly four distinct frozen actual norm modules')
    contracts = []
    for rows in (2, 3):
        view, trace = _isolated_modules(original), _Trace()
        view.train()
        source = torch.zeros(1, rows, hidden_features, dtype=torch.bfloat16)
        def replace(path, module):
            relative = path.removeprefix(prefix)
            parent, _, attribute = relative.rpartition('.')
            owner = view.get_submodule(parent) if parent else view
            if attribute not in owner._modules:
                raise ValueError('pre/post RMS owner is not an actual mapped child')
            owner._modules[attribute] = module
        for path in callers:
            replace(path, _Norm(trace, path, torch.zeros_like(source)))
        replace(layer_map.attention_path, _Branch(trace, 'attention', torch.zeros_like(source), attention_return_contract))
        replace(layer_map.mlp_path, _Branch(trace, 'mlp', torch.zeros_like(source), None))
        if list(view.parameters()) or list(view.buffers()):
            raise ValueError('pre/post RMS block retains unrepresented state outside its four consumers')
        source = trace.tagged(source, ('input',))
        values = dict(hidden_states=source, attention_mask=None, head_mask=None, layer_past=None,
            past_key_value=None, past_key_values=None, use_cache=False, output_attentions=False,
            position_ids=torch.arange(rows).reshape(1, rows), cache_position=torch.arange(rows),
            position_embeddings=(torch.ones(1, rows, hidden_features), torch.zeros(1, rows, hidden_features)))
        signature = inspect.signature(view.forward)
        missing = [name for name, parameter in signature.parameters.items()
            if parameter.default is inspect.Parameter.empty and parameter.kind not in
            (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL) and name not in values]
        if missing:
            raise ValueError(f'unrepresented required pre/post RMS inputs: {missing}')
        with torch.random.fork_rng(devices=[]), torch.no_grad(), trace:
            output = view(**{name: values[name] for name in signature.parameters if name in values})
        output = output[0] if isinstance(output, tuple) else output
        tree = trace.tag(output)
        attention_input, mlp_input = trace.attention_input, trace.mlp_input
        if (not isinstance(attention_input, tuple) or len(attention_input) != 3
                or not isinstance(mlp_input, tuple) or len(mlp_input) != 3):
            raise ValueError('pre/post RMS block did not execute both input norm consumers')
        first = mlp_input[2]
        def branch_norm(add_tree, branch):
            matches = [node[1] for node in add_tree[1:] if isinstance(node, tuple)
                and len(node) == 3 and node[0] == 'norm' and node[2] == (branch,)]
            if len(matches) != 1:
                raise ValueError('pre/post RMS output norm must consume its raw branch BEFORE residual')
            return matches[0]
        paths = tuple(zip(_ROLES, (attention_input[1], branch_norm(first, 'attention'),
                                   mlp_input[1], branch_norm(tree, 'mlp')), strict=True))
        if {path for _, path in paths} != set(callers):
            raise ValueError('pre/post RMS lineage lost or repeated a distinct actual norm')
        roles = {path: role for role, path in paths}
        order = tuple(roles[event[1]] if event[0] == 'norm' else event[0] for event in trace.calls)
        contracts.append(DensePrePostNormBlockContract(paths, tuple((role, callers[path]) for role, path in paths),
            attention_input, first, mlp_input, tree, order))
    if contracts[0] != contracts[1]:
        raise ValueError('pre/post RMS block depends on unrepresented token geometry')
    return contracts[0]


def build_dense_pre_post_norm_probe(model,layer_map,*,hidden_features,tokens):
    """Actual full-token structural block for mask production, not computation.

    Re-observe the four norm/branch lineage before installing stubs. The real
    block forwards its mask and positional inputs to the attention pre-hook;
    no dense projection, actual norm or MLP is executed by this probe.
    """
    if type(tokens) is not int or tokens<2:
        raise ValueError('four-boundary structural probe needs actual token geometry')
    contract=observe_dense_pre_post_norm_block_contract(model,layer_map,hidden_features=hidden_features)
    original=model.get_submodule(layer_map.path)
    view,trace=_isolated_modules(original),_Trace()
    view.train()
    prefix=layer_map.path+'.'
    shape=(1,tokens,hidden_features)
    def replace(path,module):
        parent,_,attribute=path.removeprefix(prefix).rpartition('.')
        owner=view.get_submodule(parent) if parent else view
        if attribute not in owner._modules:
            raise ValueError('four-boundary structural owner is not an actual mapped child')
        owner._modules[attribute]=module
    for _role,path in contract.norm_paths:
        replace(path,_Norm(trace,path,torch.zeros(shape,dtype=torch.bfloat16)))
    replace(layer_map.attention_path,_Branch(trace,'attention',torch.zeros(shape,dtype=torch.bfloat16),None))
    replace(layer_map.mlp_path,_Branch(trace,'mlp',torch.zeros(shape,dtype=torch.bfloat16),None))
    if list(view.parameters()) or list(view.buffers()):
        raise ValueError('four-boundary mask probe retains unrepresented block state')
    return view,trace

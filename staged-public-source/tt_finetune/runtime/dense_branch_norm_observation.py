"""Observe normalization on branch outputs BEFORE residual addition.

Neither pre-norm nor post-residual norm is equivalent. This isolated structural
probe executes the actual block with tagged attention/MLP/norm stubs. It does
not grant native admission or alter the existing qualified block grammars.
"""
from dataclasses import dataclass
import inspect

import torch
from torch import nn

from .dense_block_observation import _build_dense_block_probe


@dataclass(frozen=True)
class DenseBranchNormBlockContract:
    output_tree: tuple
    attention_residual_tree: tuple
    attention_output_norm: str
    mlp_output_norm: str

    def __post_init__(self):
        if (self.attention_output_norm not in ('input', 'post')
                or self.mlp_output_norm not in ('input', 'post')
                or self.attention_output_norm == self.mlp_output_norm):
            raise ValueError('branch-output norm requires two distinct actual norm consumers')
        attention = ('norm', self.attention_output_norm, ('attention',))
        mlp = ('norm', self.mlp_output_norm, ('mlp',))
        def pair(tree, first, second):
            return (isinstance(tree, tuple) and len(tree) == 3 and tree[0] == 'add'
                and ((tree[1] == first and tree[2] == second) or (tree[1] == second and tree[2] == first)))
        if not pair(self.attention_residual_tree, ('input',), attention):
            raise ValueError('attention norm must consume only its branch, BEFORE the residual add')
        if not pair(self.output_tree, self.attention_residual_tree, mlp):
            raise ValueError('MLP norm must consume only its sequential branch, BEFORE the residual add')

    @property
    def parallel(self):
        return False


class _RawAttention(nn.Module):
    def __init__(self, trace, return_contract):
        super().__init__()
        self.trace, self.return_contract = trace, return_contract

    def forward(self, hidden_states, *args, **kwargs):
        if args or kwargs.get('residual') is not None or self.trace.tag(hidden_states) != ('input',):
            raise ValueError('branch-output norm attention must consume unchanged raw input')
        value = self.trace.tagged(torch.zeros_like(hidden_states), ('attention',))
        return (value, None) if self.return_contract is None else self.return_contract.pack(value)


class _RawMLP(nn.Module):
    def __init__(self, trace):
        super().__init__()
        self.trace = trace

    def forward(self, hidden_states):
        self.trace.mlp_source_tree = self.trace.tag(hidden_states)
        return self.trace.tagged(torch.zeros_like(hidden_states), ('mlp',))


def observe_dense_branch_norm_block_contract(model, layer_map, *, hidden_features,
        attention_return_contract=None):
    if (layer_map.input_norm_path == layer_map.post_attention_norm_path
            or not layer_map.post_attention_norm_path or not layer_map.mlp_path
            or layer_map.mlp_path == layer_map.path):
        raise ValueError('branch-output norm observation needs distinct mapped norms and an actual MLP module')
    contracts = []
    for rows in (2, 3):
        view, trace, dropout = _build_dense_block_probe(model, layer_map,
            attention_return_contract=attention_return_contract)
        def replace(path, module):
            owner = view
            parts = path.removeprefix(layer_map.path + '.').split('.')
            for part in parts[:-1]:
                owner = owner._modules[part]
            owner._modules[parts[-1]] = module  # Existing probe already isolated these owners.
        replace(layer_map.attention_path, _RawAttention(trace, attention_return_contract))
        replace(layer_map.mlp_path, _RawMLP(trace))
        source = trace.tagged(torch.zeros(1, rows, hidden_features, dtype=torch.bfloat16), ('input',))
        values = dict(hidden_states=source, attention_mask=None, head_mask=None, layer_past=None,
            past_key_value=None, past_key_values=None, use_cache=False, output_attentions=False,
            position_ids=torch.arange(rows).reshape(1, rows), cache_position=torch.arange(rows),
            position_embeddings=(torch.ones(1, rows, hidden_features), torch.zeros(1, rows, hidden_features)))
        signature = inspect.signature(view.forward)
        missing = [name for name, p in signature.parameters.items() if p.default is inspect.Parameter.empty
            and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL) and name not in values]
        if missing:
            raise ValueError(f'unrepresented required branch-norm block inputs: {missing}')
        with torch.random.fork_rng(devices=[]), torch.no_grad(), trace, dropout:
            output = view(**{name: values[name] for name in signature.parameters if name in values})
        output = output[0] if isinstance(output, tuple) else output
        tree, source_tree = trace.tag(output), trace.mlp_source_tree
        # Infer slots from the actual tagged consumers, never their attribute names.
        norms = []
        def visit(node):
            if isinstance(node, tuple) and len(node) == 3:
                if node[0] == 'norm':
                    norms.append((node[1], node[2]))
                    visit(node[2])
                elif node[0] == 'add':
                    visit(node[1])
                    visit(node[2])
        visit(tree)
        attention = [slot for slot, child in norms if child == ('attention',)]
        mlp = [slot for slot, child in norms if child == ('mlp',)]
        if len(norms) != 2 or len(attention) != 1 or len(mlp) != 1:
            raise ValueError('actual block does not have two represented branch-output norms')
        contracts.append(DenseBranchNormBlockContract(tree, source_tree, attention[0], mlp[0]))
    if contracts[0] != contracts[1]:
        raise ValueError('branch-output norm contract depends on unrepresented token geometry')
    return contracts[0]

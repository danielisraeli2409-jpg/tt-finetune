"""Observe nested residual consumers using the actual isolated block callable.

Unlike the existing block-level stubs, mapped projection stubs retain actual
attention/MLP output epilogues. All arithmetic is a tiny CPU structural probe;
zero ALiBi and cloned probability dropout are NOT positional/RNG qualification
or permission to admit an attention kernel. Unknown residual arithmetic and
normalized residual skips fail closed. Existing accepted observers are unchanged.
"""
import inspect

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
import torch.nn.functional as F

from .dense_block_observation import DenseBlockContract, _TraceAdds
from .dense_input_edges import _isolated_modules


class _NestedTrace(_TraceAdds):
    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        result = super().__torch_dispatch__(function, types, args, kwargs)
        if str(function) == 'aten._softmax.default':
            self.tagged(result, ('probability',))
        elif (str(function) in ('aten._to_copy.default', 'aten.detach.default')
              and self.tag(args[0]) == ('probability',)):
            self.tagged(result, ('probability',))
        return result


class _Norm(nn.Module):
    def __init__(self, trace, slot):
        super().__init__()
        self.trace, self.slot = trace, slot

    def forward(self, value):
        return self.trace.tagged(torch.zeros_like(value),
            ('norm', self.slot, self.trace.tag(value)))


class _Projection(nn.Module):
    def __init__(self, trace, role, width):
        super().__init__()
        self.trace, self.role, self.width = trace, role, width

    def forward(self, value):
        source = self.trace.tag(value)
        if self.role in ('qkv', 'q', 'k', 'v', 'mlp_up', 'gate', 'up'):
            if source[:1] != ('norm',):
                raise ValueError('nested projection has an unrepresented normalization source')
            if self.role in ('qkv', 'q', 'k', 'v'):
                if source[2] != ('input',):
                    raise ValueError('nested attention consumes an unrepresented normalized residual')
                if self.trace.attention_norm not in (None, source[1]):
                    raise ValueError('nested QKV consumes different normalization slots')
                self.trace.attention_norm = source[1]
            else:
                pair = source[1:]
                previous = (self.trace.mlp_norm, self.trace.mlp_source_tree)
                if previous != (None, None) and previous != pair:
                    raise ValueError('nested MLP projections consume different normalization sources')
                self.trace.mlp_norm, self.trace.mlp_source_tree = pair
        result = torch.zeros((*value.shape[:-1], self.width), dtype=value.dtype, device=value.device)
        if self.role in ('o', 'mlp_down', 'down'):
            self.trace.tagged(result, ('attention' if self.role == 'o' else 'mlp',))
        return result


class _Dropouts(TorchFunctionMode):
    def __init__(self, trace, namespace):
        super().__init__()
        self.trace, self.namespace = trace, namespace
        self.sites, self.counts = [], {}

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if function is F.dropout:
            source = kwargs.get('input', args[0] if args else None)
            probability = kwargs.get('p', args[1] if len(args) > 1 else .5)
            training = kwargs.get('training', args[2] if len(args) > 2 else True)
            inplace = kwargs.get('inplace', args[3] if len(args) > 3 else False)
            if training and probability != 0:
                tree = self.trace.tag(source)
                origin = tree
                while origin[:1] == ('dropout',):
                    origin = origin[2]
                if inplace:
                    raise ValueError('nested residual probe does not own in-place dropout')
                if origin == ('probability',):
                    # Only preserve this separate consumer's structural value.
                    # The attention observer must independently own its actual
                    # probability site/mask; this contract makes no RNG claim.
                    return self.trace.tagged(source.clone(), tree)
                if origin not in (('attention',), ('mlp',)) or self.namespace is None:
                    raise ValueError('nested residual dropout has no represented output consumer')
                from .dense_dropout import DenseDropoutSite
                role = origin[0]
                index = self.counts.get(role, 0)
                self.counts[role] = index + 1
                site = DenseDropoutSite(f'{self.namespace}.{role}.output.{index}', probability, source.dtype)
                self.sites.append(site)
                return self.trace.tagged(source.clone(), ('dropout', site.identity, tree))
        return function(*args, **kwargs)


def observe_nested_dense_block_contract(model, layer_map, *, hidden_features, dropout_namespace=None,batch_size=1):
    """Structural discovery only; does not select a native attention owner."""
    if type(batch_size) is not int or batch_size<=0:
        raise ValueError('nested residual observation needs a positive actual batch size')
    if dropout_namespace is not None and (not isinstance(dropout_namespace, str) or not dropout_namespace):
        raise ValueError('nested residual observation needs a valid semantic namespace')
    trace = _NestedTrace()
    view = _isolated_modules(model.get_submodule(layer_map.path))
    view.train()

    def replace(path, module):
        if path is None or not path.startswith(layer_map.path + '.'):
            raise ValueError('nested probe needs an actual mapped child module')
        relative = path[len(layer_map.path) + 1:]
        parent, _, name = relative.rpartition('.')
        owner = view.get_submodule(parent) if parent else view
        if name not in owner._modules:
            raise ValueError('nested probe cannot replace an unmapped module')
        owner._modules[name] = module

    replace(layer_map.input_norm_path, _Norm(trace, 'input'))
    if layer_map.post_attention_norm_path is not None:
        replace(layer_map.post_attention_norm_path, _Norm(trace, 'post'))
    for projection in layer_map.projections:
        if projection.role not in ('qkv', 'q', 'k', 'v', 'o', 'mlp_up', 'mlp_down', 'gate', 'up', 'down'):
            raise ValueError('nested probe has an unrepresented mapped projection role')
        replace(projection.path, _Projection(trace, projection.role, projection.output_features))
    source = trace.tagged(torch.zeros(batch_size, 2, hidden_features, dtype=torch.bfloat16), ('input',))
    values = dict(hidden_states=source, attention_mask=None, head_mask=None, layer_head_mask=None,
        layer_past=None, past_key_value=None, past_key_values=None, use_cache=False, output_attentions=False,
        position_ids=torch.arange(2).reshape(1, 2).expand(batch_size,-1), cache_position=torch.arange(2),
        # Broadcast-compatible STRUCTURAL fixture, never an observed positional
        # plan. Actual ALiBi producer/baddbmm contracts remain separate gates.
        alibi=torch.zeros(1, 1, 2, dtype=torch.bfloat16))
    signature = inspect.signature(view.forward)
    missing = [name for name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL) and name not in values]
    if missing:
        raise ValueError(f'unrepresented required nested block inputs: {missing}')
    dropout = _Dropouts(trace, dropout_namespace)
    with torch.random.fork_rng(devices=[]), torch.no_grad(), trace, dropout:
        output = view(**{name: values[name] for name in signature.parameters if name in values})
    output = output[0] if isinstance(output, tuple) else output
    if not isinstance(output, torch.Tensor) or tuple(output.shape) != tuple(source.shape) or output.dtype != source.dtype:
        raise ValueError('nested block returned unrepresented residual geometry or dtype')
    return DenseBlockContract(trace.tag(output), trace.attention_norm, trace.mlp_norm,
        trace.mlp_source_tree, tuple(dropout.sites))

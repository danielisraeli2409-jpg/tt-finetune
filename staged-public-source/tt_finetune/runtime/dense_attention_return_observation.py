"""Tiny actual training return structure for explicitly observed cached callers.

No full projections, guessed cache arity or model-name routing. Optional cache/
weights outputs must actually be None with use_cache/output_attentions=False.
This structural probe supplies no native numerical acceptance.
"""
from dataclasses import dataclass
import inspect

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_input_edges import _isolated_modules


@dataclass(frozen=True)
class DenseAttentionReturnContract:
    kind: str
    tuple_size: int | None

    def __post_init__(self):
        if not (self.kind == 'tensor' and self.tuple_size is None
                or self.kind == 'tuple' and type(self.tuple_size) is int and self.tuple_size > 0):
            raise ValueError('attention return requires an observed tensor/tuple structure')

    def pack(self, value):
        return value if self.kind == 'tensor' else (value, *(None for _ in range(self.tuple_size-1)))


class _ShapeProjection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, value):
        return torch.zeros((*value.shape[:-1], self.width), dtype=value.dtype, device=value.device)


class _Readonly(TorchDispatchMode):
    def __init__(self, view):
        super().__init__()
        self.shared = {value.untyped_storage()._cdata for value in (*view.parameters(), *view.buffers())}

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if function._schema.is_mutable and any(isinstance(value, torch.Tensor)
                and value.untyped_storage()._cdata in self.shared for value in args):
            raise ValueError('attention return observation cannot mutate frozen model state')
        if str(function) == 'aten._local_scalar_dense.default':
            raise ValueError('attention return observation cannot infer value-dependent Python control flow')
        return function(*args, **(kwargs or {}))


def observe_dense_attention_return(model, mapping, *, hidden_features, rotary_dimension,
                                   probability_site=None,output_dropout_contract=None,dropout_namespace=None):
    """Actual isolated caller at TWO independent tiny lengths; never full weights."""
    results = []
    owned=output_dropout_contract is not None or probability_site is not None
    if owned:
        from .dense_output_dropout import DenseOutputDropoutContract
        if (not isinstance(output_dropout_contract,DenseOutputDropoutContract)
                or output_dropout_contract.output_role!='o'
                or not isinstance(dropout_namespace,str) or not dropout_namespace):
            raise ValueError('attention return requires its previously observed output/probability dropout authority')
    for tokens in (2, 3):
        view = _isolated_modules(model.get_submodule(mapping.attention_path))
        view.train()
        trace=dropouts=None
        if owned:
            from .dense_output_dropout import _OutputTrace,_Dropouts,_Projection
            trace=_OutputTrace()
            dropouts=_Dropouts(trace,dropout_namespace,probability_site,expected_sites=output_dropout_contract.sites)
        for projection in mapping.projections:
            if projection.role not in ('qkv', 'q', 'k', 'v', 'qk', 'kv', 'o'):
                continue
            attribute = projection.path.removeprefix(mapping.attention_path+'.')
            parent, _, leaf = attribute.rpartition('.')
            owner = view.get_submodule(parent) if parent else view
            if leaf not in owner._modules:
                raise ValueError('attention return probe requires actual mapped projection paths')
            owner._modules[leaf] = (_Projection(projection.output_features,projection.role,'o',trace)
                if owned else _ShapeProjection(projection.output_features))
        source = torch.zeros(1,tokens,hidden_features,dtype=torch.bfloat16)
        values = dict(hidden_states=source, attention_mask=None,
            position_ids=torch.arange(tokens).reshape(1,tokens), cache_position=torch.arange(tokens),
            layer_past=None, past_key_value=None, past_key_values=None, head_mask=None, layer_head_mask=None,
            output_attentions=False, use_cache=False,
            position_embeddings=(torch.ones(1,tokens,rotary_dimension,dtype=torch.bfloat16),
                                 torch.zeros(1,tokens,rotary_dimension,dtype=torch.bfloat16)))
        signature = inspect.signature(view.forward)
        if any(name not in values and p.default is inspect.Parameter.empty
                and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for name,p in signature.parameters.items()):
            raise ValueError('attention return probe has unrepresented required inputs')
        from .dense_block_observation import _RejectUnownedTrainingDropout
        from contextlib import nullcontext
        with torch.random.fork_rng(devices=[]), torch.no_grad(), _Readonly(view), (trace if owned else nullcontext()), (
                dropouts if owned else _RejectUnownedTrainingDropout()):
            output = view(**{name:values[name] for name in signature.parameters if name in values})
        if owned and (tuple(dropouts.sites)!=output_dropout_contract.sites
                or dropouts.probability_calls!=int(probability_site is not None)):
            raise ValueError('attention return changed its previously observed dropout consumer sites')
        primary = output[0] if isinstance(output,tuple) and output else output
        if (not isinstance(primary,torch.Tensor) or primary.shape != source.shape
                or primary.dtype != source.dtype or primary.device != source.device
                or isinstance(output,tuple) and any(value is not None for value in output[1:])):
            raise ValueError('attention return has unowned auxiliary state or projection geometry')
        results.append(DenseAttentionReturnContract('tuple',len(output)) if isinstance(output,tuple)
            else DenseAttentionReturnContract('tensor',None))
    if results[0] != results[1]:
        raise ValueError('attention return structure changes across observed token geometries')
    return results[0]

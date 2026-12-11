"""Actual sequential post-residual norm discovery, NOT native admission.

Distinct from the accepted pre-norm contract: moving a norm across a residual
changes both BF16 boundaries and its adjoint. Only structural stubs run here;
no original weights, training flags or RNG are changed.
"""
from dataclasses import dataclass
import inspect

import torch
from torch import nn

from .dense_block_observation import _build_dense_block_probe


@dataclass(frozen=True)
class DensePostNormBlockContract:
    output_tree: tuple
    attention_residual_tree: tuple
    attention_post_norm: str
    mlp_post_norm: str
    dropout_sites: tuple = ()

    def __post_init__(self):
        from .dense_dropout import DenseDropoutSite
        if (self.attention_post_norm not in ('input','post')
                or self.mlp_post_norm not in ('input','post')
                or self.attention_post_norm==self.mlp_post_norm
                or not isinstance(self.dropout_sites,tuple)
                or any(not isinstance(site,DenseDropoutSite) for site in self.dropout_sites)
                or len({site.identity for site in self.dropout_sites})!=len(self.dropout_sites)):
            raise ValueError('post-norm contract requires distinct actual norms and typed dropout sites')
        sites={site.identity for site in self.dropout_sites}
        used=set()
        attention_hidden=('norm',self.attention_post_norm,self.attention_residual_tree)
        def leaves(node,*,post_attention=False):
            if not isinstance(node,tuple) or not node:
                raise ValueError('post-norm residual requires typed expression nodes')
            if post_attention and node==attention_hidden:
                return [('attention_hidden',)]
            if node[0]=='add' and len(node)==3:
                return leaves(node[1],post_attention=post_attention)+leaves(node[2],post_attention=post_attention)
            if node[0]=='dropout' and len(node)==3 and node[1] in sites:
                if node[1] in used:
                    raise ValueError('post-norm dropout site has a repeated consumer')
                used.add(node[1])
                # The actual observer only owns attention/MLP output dropout;
                # a normalized residual or raw-input dropout is a different op.
                child=node[2]
                origin=child
                while isinstance(origin,tuple) and len(origin)==3 and origin[0]=='dropout':
                    origin=origin[2]
                if origin not in (('attention',),('mlp',)):
                    raise ValueError('post-norm dropout must consume an actual branch output')
                return leaves(child,post_attention=post_attention)
            if len(node)==1 and node[0] in ('input','attention','mlp'):
                return [node]
            raise ValueError('post-norm residual arithmetic is not represented')
        if sorted(leaves(self.attention_residual_tree))!=[('attention',),('input',)]:
            raise ValueError('post-attention norm must consume the complete attention residual')
        tree=self.output_tree
        if (not isinstance(tree,tuple) or len(tree)!=3 or tree[:2]!=('norm',self.mlp_post_norm)
                or sorted(leaves(tree[2],post_attention=True))!=[('attention_hidden',),('mlp',)]
                or used!=sites):
            raise ValueError('post-MLP norm must consume the complete sequential residual')

    @property
    def parallel(self):
        return False


class _RawAttention(nn.Module):
    def __init__(self,trace,return_contract):
        super().__init__()
        self.trace,self.return_contract=trace,return_contract

    def forward(self,hidden_states,*args,**kwargs):
        if args or kwargs.get('residual') is not None or self.trace.tag(hidden_states)!=('input',):
            raise ValueError('post-norm attention must consume the unchanged raw block input')
        value=self.trace.tagged(torch.zeros_like(hidden_states),('attention',))
        return (value,None) if self.return_contract is None else self.return_contract.pack(value)


def observe_dense_post_norm_block_contract(model,layer_map,*,hidden_features,
        dropout_namespace=None,attention_return_contract=None,batch_size=1,tokens=2):
    """Observe actual module execution without widening current public guards."""
    if type(batch_size) is not int or batch_size<=0 or type(tokens) is not int or tokens<=1:
        raise ValueError('post-norm observation needs an actual batch and sequence')
    view,trace,dropout=_build_dense_block_probe(model,layer_map,
        dropout_namespace=dropout_namespace,attention_return_contract=attention_return_contract)
    path=layer_map.attention_path.removeprefix(layer_map.path+'.').split('.')
    owner=view
    for part in path[:-1]:
        owner=owner._modules[part]  # Already isolated by the existing probe.
    owner._modules[path[-1]]=_RawAttention(trace,attention_return_contract)
    shape=(batch_size,tokens,hidden_features)
    source=trace.tagged(torch.zeros(shape,dtype=torch.bfloat16),('input',))
    values=dict(hidden_states=source,attention_mask=None,head_mask=None,layer_past=None,
        past_key_value=None,past_key_values=None,use_cache=False,output_attentions=False,
        position_ids=torch.arange(tokens).reshape(1,tokens).expand(batch_size,tokens),
        cache_position=torch.arange(tokens),position_embeddings=(torch.ones(shape),torch.zeros(shape)))
    signature=inspect.signature(view.forward)
    missing=[name for name,p in signature.parameters.items() if p.default is inspect.Parameter.empty
        and p.kind not in (p.VAR_KEYWORD,p.VAR_POSITIONAL) and name not in values]
    if missing:
        raise ValueError(f'unrepresented required post-norm block inputs: {missing}')
    with torch.random.fork_rng(devices=[]),torch.no_grad(),trace,dropout:
        output=view(**{name:values[name] for name in signature.parameters if name in values})
    output=output[0] if isinstance(output,tuple) else output
    tree=trace.tag(output)
    if batch_size!=1 and (output.shape!=shape or any(
            operand_shape not in (shape,(batch_size*tokens,hidden_features))
            for operand_shape in getattr(dropout,'operand_shapes',{}).values())):
        raise ValueError('post-norm dropout must retain the exact batched residual row order')
    if (trace.attention_norm is not None or trace.mlp_norm is None
            or not isinstance(tree,tuple) or len(tree)!=3 or tree[0]!='norm'):
        raise ValueError('actual block does not represent sequential post-residual normalization')
    return DensePostNormBlockContract(tree,trace.mlp_source_tree,trace.mlp_norm,tree[1],
        tuple(getattr(dropout,'sites',())))

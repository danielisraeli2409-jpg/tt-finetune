"""Observe scaled and unscaled RMS residual graphs without conflating them."""
from dataclasses import replace

from .dense_attention_return_observation import observe_dense_attention_return
from .dense_rms_norm_caller import observe_rms_norm_caller
from .dense_scaled_block import observe_dense_scaled_block,DenseScaledBlockContract
from .dense_unscaled_rms_block import observe_unscaled_rms_block


def observe_sequential_rms_block(model,canonical,layer):
    d=canonical.architecture.for_layer(layer);mapping=canonical.mapping.layers[layer]
    returns=observe_dense_attention_return(model,mapping,hidden_features=d.hidden_size,
                                          rotary_dimension=d.rope.rotary_dimension)
    options=dict(hidden_features=d.hidden_size,attention_return_contract=returns)
    try:
        return observe_unscaled_rms_block(model,mapping,**options)
    except ValueError:
        # This is a distinct actual scalar grammar, never a relaxed unscaled
        # contract. Both independent observers must reject an unknown graph.
        return observe_dense_scaled_block(model,mapping,**options)


def bind_sequential_rms_state(model,canonical):
    """Bind the actual norm callers and residual graph independently of projection and mask owners."""
    d=canonical.architecture
    if (d.norm_kind!='rms_norm'or d.block_norm_placement!='sequential_pre_norm'
            or d.attention_qk_norm is not None or d.mlp_kind!='swiglu'
            or d.mlp_activation!='silu' or d.moe is not None
            or not d.rope.uses_rope or d.rope.rotary_dimension!=d.head_dimension
            or canonical.global_projections or canonical.final_norm is None):
        raise NotImplementedError('sequential RMS requires mapped full-RoPE pre-normalization and SiLU residual semantics')
    def norm(value):
        if value is None or value.kind!='rms_norm':
            raise ValueError('sequential RMS requires both actual normalization consumers')
        caller=observe_rms_norm_caller(model.get_submodule(value.path),hidden_width=d.hidden_size)
        if value.native_caller is not None and value.native_caller!=caller:
            raise ValueError('sequential RMS state has stale actual caller provenance')
        return replace(value,native_caller=caller)
    layers=[];contracts=[]
    for index,layer in enumerate(canonical.layers):
        contracts.append(observe_sequential_rms_block(model,canonical,index))
        layers.append(replace(layer,input_norm=norm(layer.input_norm),post_norm=norm(layer.post_norm)))
    if len({type(contract)for contract in contracts})!=1:
        raise NotImplementedError('Mixed scaled/unscaled residual stacks require per-layer numerical-profile ownership')
    return replace(canonical,layers=tuple(layers),final_norm=norm(canonical.final_norm)),tuple(contracts)

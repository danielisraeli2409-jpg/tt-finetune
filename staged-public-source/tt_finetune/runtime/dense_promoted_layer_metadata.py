"""Cold topology observers; never construct an executable BFP/CPU owner."""
from types import SimpleNamespace


def observe_promoted_layer_metadata(model,canonical,index):
    from .dense_attention_semantics import observe_attention_execution_contract
    from .dense_block_observation import observe_dense_block_contract
    from .dense_qkv_observation import observe_fused_qkv_layout
    from .dense_output_dropout import observe_dense_output_dropout
    mapping=canonical.mapping.layers[index];d=canonical.architecture.for_layer(index)
    attention=model.get_submodule(mapping.attention_path)
    qkv=mapping.projection('qkv')
    observed=observe_fused_qkv_layout(attention,
        projection_attribute=qkv.path.removeprefix(mapping.attention_path+'.'),
        query_heads=d.attention_heads,kv_heads=d.kv_heads,head_dimension=d.head_dimension,
        hidden_dimension=d.hidden_size,rotary_dimension=d.rope.rotary_dimension)
    if observed.layout is None:raise ValueError(observed.reason)
    namespace=f'decoder.layer.{index}'
    attributes={p.role:p.path.removeprefix(mapping.attention_path+'.')
        for p in mapping.projections if p.role in('qkv','q','k','v','qk','kv')}
    execution=observe_attention_execution_contract(attention,projection_attributes=attributes,
        query_heads=d.attention_heads,kv_heads=d.kv_heads,head_dimension=d.head_dimension,
        hidden_dimension=d.hidden_size,rotary_dimension=d.rope.rotary_dimension,
        dropout_namespace=namespace+'.attention')
    attention_roles={'qkv','q','k','v','qk','kv','o'}
    attention_projections={p.role:p for p in mapping.projections if p.role in attention_roles}
    output=observe_dense_output_dropout(attention,
        projection_attributes={role:p.path.removeprefix(mapping.attention_path+'.')for role,p in attention_projections.items()},
        projection_widths={role:p.output_features for role,p in attention_projections.items()},
        output_role='o',hidden_features=d.hidden_size,namespace=namespace+'.attention',
        rotary_dimension=d.rope.rotary_dimension,probability_site=execution.probability_dropout)
    mlp={p.role:p for p in mapping.projections if p.role not in attention_roles}
    mlp_output=observe_dense_output_dropout(model.get_submodule(mapping.mlp_path),
        projection_attributes={role:p.path.removeprefix(mapping.mlp_path+'.')for role,p in mlp.items()},
        projection_widths={role:p.output_features for role,p in mlp.items()},
        output_role='mlp_down',hidden_features=d.hidden_size,namespace=namespace+'.mlp')
    contract=observe_dense_block_contract(model,mapping,hidden_features=d.hidden_size,
        dropout_namespace=namespace+'.block',attention_return_contract=None)
    return SimpleNamespace(contract=contract,layout=observed.layout,
        output_dropout_contracts=(output,mlp_output),metadata_only=True,
        numerical_owner_or_device_program_created=False)

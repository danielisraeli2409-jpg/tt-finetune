"""Actual shared-affine decoder caller for the qualified compiled norm child.

Metadata only. This does not qualify the shared projections, interleaved
attention, arrival schedule, biased head, enclosing runtime or whole model.
"""

FAMILY='ORIGINAL_SOURCE228_SHARED_CALLER_SOURCE552_AFFINE_NORM_CHILD_V1'
CONTRACT='architecture_safe_compiled_tt_shared_affine_interleaved_arrivals_v1'
SCHEMA='ACTUAL_SOURCE228_SHARED_AFFINE_DECODER_NORM_CALLER_V1'
RUNTIME=('tt_finetune.runtime.dense_shared_affine_replay','SharedAffineRuntime')
SELECTION=('tt_finetune.runtime.dense_shared_affine_profile','SharedAffineSelection')
NORM=('tt_finetune.runtime.dense_compiled_affine_norm','DenseCompiledAffineNorm')
ARRIVALS=[['mlp_up','adapter'],['mlp_up','base'],['qkv','adapter'],['qkv','base']]


def _kind(value):return type(value).__module__,type(value).__qualname__


def shared_affine_decoder_norm_context(layer,slot):
    """Observe only actual object identities and static caller geometry."""
    runtime=getattr(layer,'compiled_replay_owner',None)
    if _kind(runtime)!=RUNTIME:return None
    selection=runtime.selection;engine=runtime.engine;index=layer.layer.index
    norms=getattr(layer,'native_norms',{})
    owner=norms.get(slot)
    canonical=engine.packed.canonical
    if (_kind(selection)!=SELECTION or slot!='input' or set(norms)!={'input'}
            or _kind(owner)!=NORM or getattr(engine,'shared_affine_profile',None)is not runtime
            or selection.canonical is not canonical or runtime.layers.get(index)is not layer
            or index<0 or index>=len(canonical.layers)or canonical.layers[index]is not layer.layer
            or not any(candidate is layer for candidate in engine.chain.layers)
            or owner.norm is not layer.layer.input_norm or layer.layer.post_norm is not None
            or layer.numerical_contract is not None or layer.post_norm
            or not layer.contract.parallel or layer.contract.attention_norm!='input'
            or layer.contract.mlp_norm!='input' or layer.gated_mlp is not None
            or set(layer.projections)!={'qkv','o','mlp_up','mlp_down'}
            or layer.device!=engine.device or owner.device!=layer.device
            or layer.device.type!='xla' or owner.rows!=layer.tokens
            or owner.width!=layer.descriptor.hidden_size
            or layer.batch_size!=selection.batch_size
            or layer.sequence_length not in selection.sequence_buckets
            or layer.batch_size*layer.sequence_length!=layer.tokens
            or owner.adjoint_boundary!='caller' or owner.join_gradient_source_retirement is not False
            or getattr(runtime,'completed_forward_norm_sources',False)
            or getattr(runtime,'defer_forward_affine_source_retirement',False)):
        raise ValueError('Actual shared decoder norm lost its selected source owner/caller identity')
    observation=selection.observations[index]
    if [list(pair)for pair in observation.arrivals]!=ARRIVALS:
        raise ValueError('Actual shared source observation has a different arrival schedule')
    return dict(location='decoder',slot='input',batch_size=layer.batch_size,
        actual_sequence_length=layer.sequence_length,numerical_contract=None,
        forward_source_retirement='separate',backward_used=True,
        shared_affine_scope=dict(schema=SCHEMA,selected_contract=CONTRACT,
            runtime_class=list(RUNTIME),selection_class=list(SELECTION),layer_index=index,
            hidden_size=layer.descriptor.hidden_size,
            canonical_layer_is_actual=True,engine_chain_contains_actual_layer=True,
            runtime_layer_is_actual=True,private_norm_is_actual_input_state=True,
            parallel=True,attention_norm='input',mlp_norm='input',
            post_norm_absent=True,gated_mlp_absent=True,
            projection_roles=['qkv','o','mlp_up','mlp_down'],
            actual_observed_arrivals=[list(pair)for pair in observation.arrivals],
            metadata_is_NOT_whole_shared_runtime_acceptance=True))


def require_shared_affine_decoder_norm_context(metadata):
    context=metadata['caller_context'];scope=context.get('shared_affine_scope')
    if not isinstance(scope,dict):raise ValueError('Actual shared source caller scope is absent')
    expected=dict(schema=SCHEMA,selected_contract=CONTRACT,runtime_class=list(RUNTIME),
        selection_class=list(SELECTION),layer_index=scope.get('layer_index'),
        hidden_size=metadata['width'],
        canonical_layer_is_actual=True,engine_chain_contains_actual_layer=True,
        runtime_layer_is_actual=True,private_norm_is_actual_input_state=True,
        parallel=True,attention_norm='input',mlp_norm='input',post_norm_absent=True,
        gated_mlp_absent=True,projection_roles=['qkv','o','mlp_up','mlp_down'],
        actual_observed_arrivals=ARRIVALS,metadata_is_NOT_whole_shared_runtime_acceptance=True)
    if (scope!=expected or type(scope['layer_index'])is not int or scope['layer_index']<0
            or context.get('location')!='decoder'or context.get('slot')!='input'
            or context.get('numerical_contract')is not None
            or context.get('frozen_score_scope')is not None
            or context.get('completed_source_scope')is not None
            or context.get('forward_source_retirement')!='separate'
            or context.get('backward_used')is not True
            or metadata.get('adjoint_boundary')!='caller'
            or metadata.get('join_gradient_source_retirement')is not False):
        raise ValueError('Shared source norm caller is not the separate frozen input-norm branch')
    return scope

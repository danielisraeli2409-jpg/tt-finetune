"""Actual frozen-baddbmm decoder's unchanged plain affine norm context.

This is a typed child join, never an ALiBi/model label or full attention/head
acceptance. Adjacent unrounded input consumers and final raw affine callers
have distinct classes and remain outside this plain-norm child.
"""
import math

FAMILY='ORIGINAL_SOURCE560_FROZEN_SCORE_DECODER_AFFINE_NORM_CHILD_V1'
PROFILE='explicit_original_TT_frozen_baddbmm_affine_frontend_v1'
LAYER=('tt_finetune.runtime.dense_ordinary_layer','DenseOrdinaryLayer')
NORM=('tt_finetune.runtime.dense_compiled_affine_norm','DenseCompiledAffineNorm')
BRIDGE=('tt_finetune.runtime.dense_baddbmm_layer_attention','DenseFrozenBaddbmmLayerAttention')
ATTENTION=('tt_finetune.runtime.dense_two_axis_frozen_score_attention','DenseTwoAxisFrozenScoreAttention')
ADJACENT=('tt_finetune.runtime.dense_adjacent_input_affine','DenseAdjacentInputAffineConsumer')
OBSERVATION=('tt_finetune.runtime.dense_baddbmm_observation','DenseBaddbmmAttentionObservation')

def _kind(value):return type(value).__module__,type(value).__qualname__

def source_frozen_decoder_norm_context(layer,slot):
    """Read actual constructed ownership only; no frozen/device value reads."""
    if not getattr(layer,'compiled_frozen_frontend',False):return None
    if _kind(layer)!=LAYER or slot not in('input','post'):
        raise ValueError('Frozen affine context requires actual selected ordinary decoder/slot')
    norm=layer.native_norms[slot];bridge=layer.eager_attention
    owner=getattr(bridge,'owner',None);observation=bridge.observation
    source=getattr(layer.layer,slot+'_norm')
    return dict(schema='ACTUAL_SOURCE560_FROZEN_SCORE_DECODER_NORM_CONTEXT_V1',profile=PROFILE,
        layer_class=list(_kind(layer)),bridge_class=list(_kind(bridge)),attention_class=list(_kind(owner)),
        norm_class=list(_kind(norm)),actual_source_norm_is_same_slot=norm.norm is source,
        two_distinct_actual_affine_slots=(len(layer.native_norms)==2
            and set(layer.native_norms)=={'input','post'}
            and len({id(v)for v in layer.native_norms.values()})==2
            and all(v.norm is getattr(layer.layer,key+'_norm') for key,v in layer.native_norms.items())),
        peer_norm_classes={key:list(_kind(v))for key,v in layer.native_norms.items()},
        actual_observation_shared=(getattr(owner,'observation',None)is observation),
        observation_class=list(_kind(observation)),
        compiled_frozen_frontend=layer.compiled_frozen_frontend,
        numerical_contract=layer.numerical_contract,dropout_absent=layer.dropout_controller is None,
        post_norm=layer.post_norm,parallel=layer.contract.parallel,
        block_norm_placement=layer.descriptor.block_norm_placement,norm_kind=layer.descriptor.norm_kind,
        attention_norm=layer.contract.attention_norm,mlp_norm=layer.contract.mlp_norm,
        observation=dict(batch_size=observation.batch_size,physical_tokens=observation.physical_tokens,
            query_heads=observation.query_heads,kv_heads=observation.kv_heads,
            head_dimension=observation.head_dimension,alpha=observation.alpha,beta=observation.beta,
            producer_sha256=observation.producer_sha256,bias_sha256=observation.bias_sha256),
        metadata_NOT_independent_attention_or_parent_acceptance=True)


def require_frozen_decoder_norm_context(metadata):
    """Certify the exact caller branch, retaining generic norm precision guards."""
    ctx=metadata['caller_context'];scope=ctx.get('frozen_score_scope')
    if not isinstance(scope,dict):raise ValueError('Actual frozen decoder caller context is absent')
    if (scope.get('schema')!='ACTUAL_SOURCE560_FROZEN_SCORE_DECODER_NORM_CONTEXT_V1'
            or scope.get('profile')!=PROFILE or scope.get('layer_class')!=list(LAYER)
            or scope.get('bridge_class')!=list(BRIDGE)or scope.get('attention_class')!=list(ATTENTION)
            or scope.get('norm_class')!=list(NORM)or scope.get('actual_source_norm_is_same_slot')is not True
            or scope.get('two_distinct_actual_affine_slots')is not True
            or scope.get('actual_observation_shared')is not True or scope.get('observation_class')!=list(OBSERVATION)
            or scope.get('compiled_frozen_frontend')is not True or scope.get('numerical_contract')is not None
            or scope.get('dropout_absent')is not True or scope.get('post_norm')is not False
            or scope.get('parallel')is not False or scope.get('block_norm_placement')!='sequential_pre_norm'
            or scope.get('norm_kind')!='layer_norm' or {scope.get('attention_norm'),scope.get('mlp_norm')}!={'input','post'}
            or ctx.get('location')!='decoder'or ctx.get('slot')not in('input','post')
            or ctx.get('numerical_contract')is not None or ctx.get('backward_used')is not True
            or ctx.get('forward_source_retirement')!='separate'
            or metadata.get('adjoint_boundary')!='caller'or metadata.get('join_gradient_source_retirement')is not False):
        raise ValueError('Actual frozen decoder plain norm/ownership/lifetime branch changed')
    peers=scope.get('peer_norm_classes')
    if (not isinstance(peers,dict)or set(peers)!={'input','post'}
            or peers['post']!=list(NORM)or peers['input']not in(list(NORM),list(ADJACENT))
            or peers[ctx['slot']]!=list(NORM)):
        raise ValueError('Actual plain norm peer/slot identity changed; adjacent consumer has separate authority')
    o=scope['observation'];b,s=ctx['batch_size'],ctx['actual_sequence_length']
    if (o.get('batch_size')!=b or o.get('physical_tokens')!=s
            or type(o.get('query_heads'))is not int or o['query_heads']<=0 or o.get('kv_heads')!=o['query_heads']
            or type(o.get('head_dimension'))is not int or o['head_dimension']<=0
            or o['query_heads']*o['head_dimension']!=metadata['width']
            or type(o.get('alpha'))not in(int,float)or not math.isfinite(o['alpha'])or o['alpha']<=0
            or o.get('beta')!=1):
        raise ValueError('Frozen decoder actual B/S/H observer differs from norm caller')
    for key in('producer_sha256','bias_sha256'):
        value=o.get(key)
        if not isinstance(value,str)or len(value)!=64 or any(c not in '0123456789abcdef'for c in value):
            raise ValueError('Frozen decoder actual producer/bias identity is absent')
    return dict(contract=PROFILE,actual_B_S_H_observation_bound=True,
        separate_completed_source_norm_math='existing_Source552_plain_norm_FW_VJP',
        independent_frozen_score_attention_head_and_parent_gates_required=True)

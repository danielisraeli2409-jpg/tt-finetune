"""Source552 affine pure-BF16 residual calls through original fixed ADD tables.

This adds only the real affine caller relation to the existing Source555 exact
factory verifier. Parent attention/norm/VJP/optimizer/lifetime gates remain.
"""
from copy import deepcopy
from .native_owner_families import canonical,fail
from . import native_source555_children_family as original

FAMILY='ORIGINAL_SOURCE552_AFFINE_LITERAL_RESIDUAL_ADD_TABLES_V1'
CONTRACT='architecture_safe_compiled_tt_affine_pre_norm_replay'


def _need(value,message):
    if not value:fail('NATIVE_OWNER_CAPABILITY_PENDING',message)


def _leaves(tree):
    if isinstance(tree,(list,tuple)):
        if len(tree)==1 and tree[0]in('input','attention','mlp'):return[tree[0]]
        if len(tree)==3 and tree[0]=='add':return _leaves(tree[1])+_leaves(tree[2])
    raise ValueError('Affine residual source contains an unqualified scalar/dropout/operation')


def affine_residual_contexts(record,parent_contexts):
    module,p=original.source555_child_constructor(record)
    if module!=original.ADD:raise ValueError('Affine residual relation cannot qualify another numerical child')
    result=[]
    for context in parent_contexts:
        if(context.get('schema')!='ACTUAL_SOURCE552_SEQUENTIAL_AFFINE_PARENT_V1'
                or context.get('origin')!='LIVE_SOURCE_POST_UPDATE_METADATA'
                or context.get('replay_bound_to_selected_engine')is not True):continue
        for layer in context.get('layers',()):
            if(layer.get('tokens'),layer.get('hidden'))!=(p['rows'],p['columns']):continue
            f=layer.get('block',{}).get('fields',{})
            if(layer.get('numerical_contract')!=CONTRACT or layer.get('layer_replay_is_selected_replay')is not True
                    or any(layer.get(k)is not False for k in('parallel','post_norm','residual_dropout','projection_dropout','gated_mlp','activation_expression','partial_QKV','fused_QKV'))
                    or layer.get('block',{}).get('type')!='tt_finetune.runtime.dense_block_observation.DenseBlockContract'
                    or f.get('dropout_sites')!=[]or f.get('attention_norm')!='input'or f.get('mlp_norm')!='post'
                    or sorted(_leaves(f['output_tree']))!=['attention','input','mlp']
                    or sorted(_leaves(f['mlp_source_tree']))!=['attention','input']
                    or not any(canonical(child)==canonical(f['mlp_source_tree'])for child in f['output_tree'][1:])):
                raise ValueError('Actual affine selected residual/norm tree or precision branch differs')
            b,s=layer.get('batch'),layer.get('sequence')
            if(type(b)is not int or b<=0 or type(s)is not int or s<=0 or b*s!=p['rows']):
                raise ValueError('Actual affine residual lost its true B/S geometry')
            result.append(dict(layer=layer['layer'],batch=b,sequence=s,rows=p['rows'],hidden=p['columns'],
                output_tree=f['output_tree'],mlp_source_tree=f['mlp_source_tree'],
                numerical_contract=CONTRACT,shared_source_subtree_and_operand_order_preserved=True))
    return result


def verify_affine_residual_program(record,rule,*,current_source_files,parent_contexts):
    _need(rule.get('family')==FAMILY and rule.get('source552_original_pure_residual_ADD_qualified')is True,
        'Original affine residual requires its distinct reviewed source-family scope')
    contexts=affine_residual_contexts(record,parent_contexts)
    _need(contexts,'Actual original affine residual caller is absent')
    delegate=deepcopy(rule);delegate['family']=original.FAMILY
    child=original.verify_source555_numerical_child(record,delegate,current_source_files=current_source_files)
    return dict(family=FAMILY,source_module=original.ADD,actual_operation_id=record['operation_id'],
        actual_affine_callers=contexts,source_child=child,
        full_actual_source_factory_tables_and_typed_ports_verified=True,
        parent_numerical_and_instance_SourceNative_physical_RNG_lifecycle_gates_still_required=True,
        stochastic_scaled_postnorm_parallel_or_analytic_norm_profile_NOT_granted=True)

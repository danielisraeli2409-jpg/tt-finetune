"""Typed BF16 DenseProjectionOwner composition over original Source555 tables.

This is a fixed metadata relation, not a numerical executor or a parent grant.
Source-observed Conv1D/FP32/DoRA/IA3/full-module owners have separate authorities.
"""
import math

from .native_owner_families import fail

FAMILY='ORIGINAL_SOURCE555_DENSE_BF16_NO_DROPOUT_PROJECTION_COMPOSITION_V1'
CLASS=('tt_finetune.runtime.dense_projection','DenseProjectionOwner')
BF16='torch.bfloat16'


def dense_projection_contexts(executor):
    """Map actual projection objects to their selected same-LHS source peers."""
    result={}
    for layer in getattr(getattr(executor.engine,'chain',None),'layers',()):
        groups=[(layer,getattr(layer,'projections',{}))]
        mlp=getattr(layer,'gated_mlp',None)
        if mlp is not None:groups.append((mlp,getattr(mlp,'projections',{})))
        for parent,owners in groups:
            if not isinstance(owners,dict):continue
            for role,value in owners.items():
                if(type(value).__module__,type(value).__qualname__)!=CLASS:continue
                candidates=(('q','k','v')if role in('q','k','v')and all(k in owners for k in('q','k','v'))else
                    ('q','kv')if role in('q','kv')and all(k in owners for k in('q','kv'))else
                    ('qk','v')if role in('qk','v')and all(k in owners for k in('qk','v'))else
                    ('gate','up')if role in('gate','up')and all(k in owners for k in('gate','up'))else(role,))
                members=[]
                for name in candidates:
                    peer=owners[name];p=peer.projection
                    members.append(dict(role=name,path=p.path,inputs=p.weight_out_in.shape[1],outputs=p.weight_out_in.shape[0],
                        weight_dtype=str(p.weight_out_in.dtype),active=p.lora_a is not None,
                        logical_rank=p.logical_rank if p.lora_a is not None else None,lora_scale=p.lora_scale,
                        has_bias=p.bias is not None,storage=p.source_storage_layout,
                        different_source_owner=any(getattr(p,k,None)is not None for k in(
                            'dora_magnitude','ia3_scale','trainable_source_module','lora_dropout_source_module'))))
                batch=getattr(layer,'batch_size',1)
                result[id(value)]=dict(batch_size=batch,actual_sequence_length=getattr(layer,'sequence_length',value.tokens//batch),
                    parent_class=type(parent).__module__+'.'+type(parent).__qualname__,source_lhs_members=members,
                    source_outer_result_reshape=getattr(parent,'outer_result_reshape',batch>1),
                    outer_shape_origin=('ACTUAL_OWNER_EXPLICIT_OUTER_RESULT_RESHAPE'if hasattr(parent,'outer_result_reshape')
                        else'ACTUAL_OBSERVED_PARENT_B_S_SOURCE_CALLER_GEOMETRY'))
    return result


def dense_projection_metadata(value,context):
    if(type(value).__module__,type(value).__qualname__)!=CLASS:return None
    p=value.projection
    def tensor(v):return None if v is None else dict(shape=list(v.shape),dtype=str(v.dtype))
    return dict(schema='ACTUAL_SOURCE_DENSE_BF16_PROJECTION_OWNER_V1',path=p.path,role=p.role,
        tokens=value.tokens,inputs=value.inputs,outputs=value.outputs,logical_rank=value.logical_rank,
        physical_rank=value.physical_rank,scale=p.lora_scale,source_storage_layout=p.source_storage_layout,
        source_roots={name:tensor(v)for name,v in(('weight',p.weight_out_in),('a',p.lora_a),('b',p.lora_b),('bias',p.bias))},
        actual_bound_roots={name:tensor(v)for name,v in(('weight',value.weight),('a',value.a),('b',value.b),('bias',value.bias))},
        different_source_owner=any(getattr(p,k,None)is not None for k in(
            'dora_magnitude','ia3_scale','trainable_source_module','lora_dropout_source_module')),
        trainable_bias=p.trainable_bias_parameter_name is not None,
        reference_base_width=value.reference_base_width,reference_rank_width=value.reference_rank_width,
        reference_forward_input_group=value.reference_forward_input_group,
        reference_input_gradient_columns=value.reference_input_gradient_columns,
        bound_generation=value.generation,adjoint_device_leaves=value.adjoint_device_leaves,
        actual_parent_context=context,metadata_wrapper_bindings_are_NOT_physical_alias_proof=True)


def dense_projection_relation(owner):
    if(owner.get('module'),owner.get('qualname'))!=CLASS:raise ValueError('Different projection numerical owner')
    p=owner.get('actual_dense_projection')
    if not isinstance(p,dict)or p.get('schema')!='ACTUAL_SOURCE_DENSE_BF16_PROJECTION_OWNER_V1':
        raise ValueError('Actual Dense projection typed binding is missing')
    n,i,o,r,pr=(p[k]for k in('tokens','inputs','outputs','logical_rank','physical_rank'))
    scale=p['scale']
    if (any(type(v)is not int or v<=0 for v in(n,i,o,r,pr))or any(v%32 for v in(n,i,o,pr))
            or pr!=(r+31)//32*32 or type(scale)not in(int,float)or not math.isfinite(scale)or scale<=0
            or p['different_source_owner']or p['trainable_bias']or p['source_storage_layout']!='out_in'
            or type(p['bound_generation'])is not int or p['bound_generation']<=0):
        raise ValueError('Dense BF16 no-drop owner cannot inherit a different precision/module/bias/scale contract')
    has_bias=p['source_roots']['bias']is not None
    expected=dict(weight=dict(shape=[o,i],dtype=BF16),a=dict(shape=[r,i],dtype=BF16),b=dict(shape=[o,r],dtype=BF16),
        bias=dict(shape=[o],dtype=BF16)if has_bias else None)
    if p['source_roots']!=expected or p['actual_bound_roots']!=expected:
        raise ValueError('Actual current Dense W/A/B/bias shape or BF16 boundary changed')
    context=p['actual_parent_context']
    if (not isinstance(context,dict)or any(type(context.get(k))is not int or context[k]<=0
            for k in('batch_size','actual_sequence_length'))
            or context['batch_size']*context['actual_sequence_length']!=n
            or type(context.get('source_outer_result_reshape'))is not bool):
        raise ValueError('Actual Dense B/S projection source context missing')
    members=context['source_lhs_members']
    own=[m for m in members if m['path']==p['path']]
    if len(own)!=1 or own[0]['role']!=p['role']or any(m['inputs']!=i or m['weight_dtype']!=BF16
            or m['storage']!='out_in'or m['different_source_owner']or m['has_bias']!=has_bias
            or m['active']and(m['logical_rank']!=r or m['lora_scale']!=scale)for m in members):
        raise ValueError('Actual shared source operands differ in rank, scale, precision, activity or operation grammar')
    from ..kernels.interleaved_matmul_contract import shared_lhs_projection_widths,interleaved_matmul_k_phase
    widths=shared_lhs_projection_widths(output_features=tuple(m['outputs']for m in members),logical_rank=r,scale=scale,
        base_has_bias=has_bias,outer_result_reshape=context['source_outer_result_reshape'],
        adapter_active=tuple(m['active']for m in members))
    expected_width=widths[members.index(own[0])]
    phase=lambda columns:interleaved_matmul_k_phase(rows=n,reduction=i,columns=columns)
    actual_width=(p['reference_base_width'],p['reference_rank_width'])
    if any(type(v)is not int or v<=0 for v in actual_width):
        raise ValueError('Actual Dense reference widths must retain their positive integer type')
    if p['reference_forward_input_group']is None:
        if tuple(map(phase,actual_width))!=tuple(map(phase,expected_width)):
            raise ValueError('Actual Dense partial/shared-LHS reduction phase differs from original compiler relation')
    elif (list(p['reference_forward_input_group'])!=list(actual_width)
            or any(type(v)is not int or v<=0 for v in actual_width)):
        raise ValueError('Explicit shared source binding differs from the actually used projection widths')
    ref=p['reference_input_gradient_columns'];options={}
    if ref is not None:
        if type(ref)is not int or ref<i or ref%32:raise ValueError('Actual input-adjoint source reference width changed')
        backward_phase=lambda columns:interleaved_matmul_k_phase(rows=n,reduction=o,columns=columns)
        if backward_phase(ref)!=backward_phase(i):options['input_gradient_reference_columns']=ref
        import torch
        if float(torch.tensor(scale,dtype=torch.bfloat16,device='cpu'))==1. and backward_phase(ref)!=backward_phase(r):options['rank_gradient_reference_columns']=ref
    return dict(role=p['role'],source_projection_path=p['path'],source_caller_kind='DENSE_BF16_NO_DROP',
        tokens=n,inputs=i,outputs=o,logical_rank=r,physical_rank=pr,source_scale=scale,active=True,has_bias=has_bias,
        base_reduction_reference_width=actual_width[0],rank_reduction_reference_width=actual_width[1],
        base_k_tiles_per_phase=phase(actual_width[0]),rank_k_tiles_per_phase=phase(actual_width[1]),
        original_shared_LHS_expected_widths=list(expected_width),actual_source_group=context,
        actual_input_adjoint_group_options=options,
        explicit_shared_bindings_need_separate_parent_source_composition=p['reference_forward_input_group']is not None,
        current_root_generation_is_NOT_device_completion_or_physical_alias_proof=True)


def dense_projection_selector_matches(owner,rule):
    if rule.get('family')!=FAMILY:return False
    try:dense_projection_relation(owner)
    except(ValueError,KeyError,TypeError,AttributeError):return False
    return True


def verify_dense_projection_composition(owners,rules,*,current_source_files):
    selected=[owner for owner in owners if(owner.get('module'),owner.get('qualname'))==CLASS]
    if not selected:return None
    rows=[]
    for owner in selected:
        matching=[r for r in rules if r.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            and isinstance(owner.get('implementation_mro'),list)and owner['implementation_mro']
            and all(owner.get(k)==r.get(k)for k in('module','qualname','class_source_sha256','implementation_mro'))
            and dense_projection_selector_matches(owner,r)]
        if not matching:fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual BF16 Dense projection awaits its typed child review')
        for rule in matching:
            seals=rule.get('implementation_sources',{})
            if (not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                    or rule.get('Source_transport_is_independent_numerical_reference')is not False
                    or any(current_source_files.get(k)!=v for k,v in seals.items())
                    or any(seals.get(base['source'])!=base['source_sha256']for base in owner['implementation_mro'])):
                fail('NATIVE_OWNER_CAPABILITY_PENDING','Dense projection source/independent family evidence changed')
        rows.append(dict(owner_path=owner['actual_dense_projection']['path'],matched_families=[r['id']for r in matching],
            projection=dense_projection_relation(owner)))
    return dict(schema='REVIEWED_SOURCE555_DENSE_BF16_PROJECTION_COMPOSITIONS_V1',projections=rows,
        full_original_factory_tables_and_typed_actual_census_required=True,
        parent_attention_norm_activation_optimizer_and_instance_acceptance_NOT_granted=True,
        physical_alias_CQ_capacity_fullstate_guards_still_required=True,exact_physical_peak='UNKNOWN')

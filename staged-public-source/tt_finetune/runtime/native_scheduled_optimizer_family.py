"""Compositional authority for the original source-typed scheduled AdamW owner.

This checks source layout/scalar/parameter relations. It neither executes an
optimizer nor substitutes Source/native transport for an independent oracle.
"""
import math

from .native_owner_families import fail,identity

FAMILY='SOURCE_TYPED_SCHEDULED_ADAMW_COMPOSITION_V1'
DTYPES={'torch.bfloat16':'SOURCE_TYPED_DYNAMIC_FP32_LR_PACKED_ADAMW_V1',
        'torch.float32':'SOURCE_TYPED_FP32_STATE_DYNAMIC_LR_PACKED_ADAMW_V1'}


def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
def _number(value):return type(value)in(int,float)and math.isfinite(value)


def _lanes(layout):
    if 'source_typed_optimizer_lanes'in layout:
        from .native_typed_state_layout import SerializedMixedLaneTerminalLayout
        manifest=layout['source_typed_optimizer_lanes']
        SerializedMixedLaneTerminalLayout(manifest)
        return manifest['source_global_parameter_order'],manifest['lanes']
    dtype=layout.get('state_dtype');shape=layout.get('physical_optimizer_shape')
    regions=layout.get('regions')
    if (dtype not in DTYPES or not isinstance(shape,list)or len(shape)!=2
            or shape[1]!=32 or type(shape[0])is not int or shape[0]<=0 or shape[0]%96
            or not isinstance(regions,list)or not regions):
        raise ValueError('Scheduled optimizer requires complete typed p/m/v planes')
    cursor=0;names=[]
    for region in regions:
        logical=region['logical_shape'];physical=region['physical_shape']
        if (region['page_offset']!=cursor or type(region['page_offset'])is not int
                or len(logical)!=2 or len(physical)!=2
                or any(type(n)is not int or n<=0 for n in logical+physical)
                or any(n%32 for n in physical)or any(a>b for a,b in zip(logical,physical))
                or type(region['page_count'])is not int
                or region['page_count']!=math.prod(physical)//1024):
            raise ValueError('Scheduled parameter pages omit, overlap or change original logical words')
        cursor+=region['page_count'];name=region['parameter_name']
        if name is not None:
            if not isinstance(name,str)or not name or name in names:raise ValueError('Repeated original optimizer parameter')
            names.append(name)
    if cursor*32!=shape[0]//3:raise ValueError('Scheduled optimizer regions do not cover complete physical arena')
    order=layout.get('norm_parameter_order',names)
    if len(order)!=len(names)or len(set(order))!=len(order)or set(order)!=set(names):
        raise ValueError('Scheduled optimizer original parameter roster differs')
    return order,[dict(lane=0,tensor_key='optimizer_state',dtype=dtype,shape=shape,
        plane_order=['parameter','first_moment','second_moment'],parameter_names=order,regions=regions)]


def verify_scheduled_optimizer_composition(owners,rules,*,layout,source_result,
        census,reviewed_custom,current_source_files):
    """Join independent arithmetic, actual layout and qualified raw publishers.

    The rule is a fixed implementation-family record, not a shape/size policy.
    Hyperparameters and groups remain actual provenance checked against the
    original constructor's numerical domain. No checkpoint-name/R/B/S limits.
    """
    selected=[row for row in owners if row.get('role')=='optimizer'
        and row.get('module')=='tt_finetune.runtime.scheduled_packed_adamw'
        and row.get('qualname')=='ScheduledPackedAdamW']
    if not selected:return None
    if (source_result.get('global_steps',0)<1
            or type(source_result.get('optimizer_tile_packed'))is not bool
            or type(source_result.get('torch_fx_fusion'))is not bool):
        _pending('Scheduled family needs real packed updates with the separately qualified FX-disabled branch')
    source_order,lanes=_lanes(layout)
    if len(selected)!=len(lanes):raise ValueError('Scheduled optimizer omitted or duplicated a typed state lane')
    by_dtype={lane['dtype']:lane for lane in lanes}
    if len(by_dtype)!=len(lanes):raise ValueError('Typed scheduled lanes must preserve original distinct state precision')
    reviewed={}
    for row in reviewed_custom:
        key=(row['operation_id'],row.get('observation_identity'),row.get('artifact_sha256'))
        reviewed.setdefault(key,[]).extend(row['families'])
    covered=[];seen=[]
    for owner in selected:
        metadata=owner.get('actual_scheduled_optimizer')
        if not isinstance(metadata,dict)or metadata.get('schema')!='ACTUAL_SOURCE_SCHEDULED_OPTIMIZER_OWNER_V1':
            _pending('Actual scheduled optimizer hyperparameter/group/layout observation missing')
        dtype=metadata['state_dtype'];lane=by_dtype.get(dtype)
        if lane is None or dtype in seen:raise ValueError('Scheduled state lane precision duplicated or substituted')
        seen.append(dtype)
        selector=owner['selector']
        if (selector.get('state_dtype')!=dtype or selector.get('contract')!=DTYPES[dtype]
                or type(selector.get('actual_TT_frontend_FX_requested'))is not bool):
            _pending('Actual FX optimizer graph needs its separate reviewed frontend arithmetic family')
        fx=selector['actual_TT_frontend_FX_requested']
        if source_result['torch_fx_fusion']is not fx:raise ValueError('Actual optimizer FX selection differs from Source execution')
        from .native_fx_optimizer_family import FAMILY as FX_FAMILY,fx_optimizer_selector_matches,verify_actual_source_exact_fx
        grouped=selector.get('execution_policy')is not None
        if grouped:
            from .native_grouped_optimizer_family import (FAMILY as GROUPED_FAMILY,
                policy_from_selector,grouped_optimizer_selector_matches,verify_grouped_scheduled_relation)
            policy=policy_from_selector(selector)
        if source_result['optimizer_tile_packed']is not(not grouped or policy.optimizer_layout!='per_parameter'):
            raise ValueError('Requested Source layout flag differs from its actual canonical grouped policy')
        dense_owner=metadata['packed_owner'].get('module')=='tt_finetune.runtime.dense_packed_state'
        matching=[rule for rule in rules if rule.get('family')==(FX_FAMILY if fx else GROUPED_FAMILY if grouped else FAMILY)
            and rule.get('module')==owner['module']and rule.get('qualname')==owner['qualname']
            and (fx_optimizer_selector_matches(owner,rule)if fx else grouped_optimizer_selector_matches(owner,rule)if grouped else rule.get('selector')==selector)
            and (not dense_owner or rule.get('typed_dense_page_view_contract')=='SOURCE_TYPED_DENSE_TILE32_PARAMETER_VIEWS_V1')
            and rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER']
        if not matching:_pending('Source-typed scheduled optimizer compositional authority missing')
        rule=matching[0];seals=rule.get('implementation_sources',{})
        required={'runtime/scheduled_packed_adamw.py','runtime/scheduled_adamw_math.py',
            'runtime/source_optimizer_padding.py','runtime/native_frontend_fx.py','runtime/packed_state.py'}
        if not required<=set(seals)or any(current_source_files.get(name)!=value for name,value in seals.items()):
            _pending('Scheduled arithmetic/wrapper/packing/literal-frontend source seals changed')
        if (not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                or rule.get('Source_transport_is_independent_numerical_reference')is not False):
            _pending('Scheduled arithmetic needs separate original-source numerical authority')
        order=metadata['parameter_order'];multipliers=metadata['multipliers'];hyper=metadata['hyperparameters']
        if (order!=lane['parameter_names']or len(order)!=len(set(order))or set(multipliers)!=set(order)
                or metadata['regions']!=lane['regions']or metadata['trainable_shape']!=[lane['shape'][0]//3,32]):
            raise ValueError('Scheduled optimizer does not bind the complete actual typed region/group bijection')
        if any(not _number(value)or value<=0 for value in multipliers.values()):
            raise ValueError('Invalid original source parameter-group multiplier')
        if (set(hyper)!={'beta1','beta2','epsilon','weight_decay'}or any(not _number(v)for v in hyper.values())
                or not 0<=hyper['beta1']<1 or not 0<=hyper['beta2']<1
                or hyper['epsilon']<=0 or hyper['weight_decay']<0):
            raise ValueError('Scheduled source hyperparameters escaped original validated numerical domain')
        from .native_grouped_optimizer_family import verify_scheduled_packed_owner
        packed_relation=verify_scheduled_packed_owner(metadata,rule,current_source_files=current_source_files)
        fx_relation=verify_actual_source_exact_fx(owner,rule,current_source_files=current_source_files)if fx else None
        grouped_relation=(verify_grouped_scheduled_relation(owner,rule,lane,current_source_files=current_source_files,qualified_fx_relation=fx_relation)if grouped else None)
        rows=lane['shape'][0]//3
        regions=[[plane*rows//32+r['page_offset'],*r['physical_shape'],*r['logical_shape']]
            for plane in range(3)for r in lane['regions']if r['parameter_name']is not None]
        wanted='BF16_PHYSICAL_WORD_PUBLICATION_V1'if dtype=='torch.bfloat16'else'FP32_PHYSICAL_WORD_PUBLICATION_V1'
        publishers=[]
        for operation in census['used_operations']:
            key=(operation['operation_id'],identity(operation['observation']),operation['artifact']['sha256'])
            if (not operation.get('used_generic_indices')or not any(item.get('family')==wanted
                    and item.get('original_constructor_and_raw_NoC_source_verified')is True
                    for item in reviewed.get(key,()))):continue
            for plan in operation['implementation']['constructor_plans']:
                module=('tt_finetune.kernels.tt_lang_physical_state_merge'if dtype=='torch.bfloat16'
                    else'tt_finetune.kernels.tt_lang_fp32_physical_state_merge')
                plan_type=module+('.PhysicalStateMergePlan'if dtype=='torch.bfloat16'else'.FP32PhysicalStateMergePlan')
                if (plan.get('type')==plan_type and plan.get('existing_constructor_validation_passed')is True
                        and plan['fields']==dict(rows=lane['shape'][0],regions=regions)):
                    publishers.append(operation['operation_id'])
        if not publishers:_pending('Actual scheduled p/m/v region publication lacks a separately verified arithmetic-free raw owner')
        covered.append(dict(lane=lane['lane'],dtype=dtype,parameter_count=len(order),
            actual_hyperparameters=hyper,actual_group_multipliers=multipliers,
            raw_publication_operations=sorted(set(publishers)),matched_owner_family=rule['id'],actual_grouped_source_relation=grouped_relation,actual_packed_page_relation=packed_relation,actual_source_exact_FX_relation=fx_relation))
    if set(name for lane in lanes for name in lane['parameter_names'])!=set(source_order):
        raise ValueError('Scheduled typed lanes omit original source parameters')
    return dict(schema='REVIEWED_SOURCE_TYPED_SCHEDULED_ADAMW_COMPOSITION_V1',lanes=covered,
        original_scalar_contract=dict(step_dtype='torch.float32',step_shape=[],
            learning_rate_dtype='torch.float32',learning_rate_field_shape=[32,32],
            original_group_multiply_then_1x1_slice=True),
        layout_is_complete_original_typed_p_m_v=True,
        independent_arithmetic_is_NOT_wrapper_self_comparison=True,
        actual_Source_native_full_state_loss_and_CQ_ownership_still_required=True,
        exact_peak_memory='UNKNOWN',historical_14372_signed_zero_copy_failure_unwaived=True,
        checkpoint_names_R_B_S_and_model_size_are_NOT_admission_bounds=True)

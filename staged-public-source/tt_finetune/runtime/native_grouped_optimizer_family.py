"""Fixed source-preserving grouping relation around qualified pointwise AdamW."""
import ast
import hashlib
import inspect
import math
import textwrap
from types import SimpleNamespace

from .native_owner_families import fail

FAMILY='SOURCE_TYPED_GROUPED_SCHEDULED_ADAMW_COMPOSITION_V1'
POLICY='VALIDATED_ORIGINAL_NATIVE_EXECUTION_POLICY_V1'


def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)


def policy_from_selector(selector):
    from .native_execution_policy import NativeExecutionPolicy
    value=selector.get('execution_policy')
    if (not isinstance(value,dict)or set(value)!={'type','fields'}
            or value['type']!='tt_finetune.runtime.native_execution_policy.NativeExecutionPolicy'):
        raise ValueError('Grouped AdamW needs the actual serialized NativeExecutionPolicy owner')
    policy=NativeExecutionPolicy(**value['fields'])
    if not policy.custom_optimizer:raise ValueError('Default optimizer must retain its original ungrouped family')
    return policy


def grouped_optimizer_selector_matches(owner,rule):
    if (owner.get('role')!=rule.get('role')or rule.get('execution_policy_family')!=POLICY
            or not isinstance(rule.get('selector'),dict)):
        return False
    selector=owner.get('selector',{})
    base={'contract','state_dtype','execution_policy','actual_TT_frontend_FX_requested'}
    if not base<=set(selector)or set(selector)-base-{'actual_precision'}:
        return False
    if (selector.get('actual_precision')!=rule['selector'].get('actual_precision')
            or ('actual_precision'in selector and selector['actual_precision']!={'state_dtype':selector.get('state_dtype')})):
        return False
    if any(selector.get(key)!=rule['selector'].get(key)for key in('contract','state_dtype','actual_TT_frontend_FX_requested')):
        return False
    try:policy=policy_from_selector(selector)
    except(TypeError,ValueError):return False
    # FX is another real numerical frontend; this relation never waves it in.
    return policy.experimental_fx_fusion is False and selector['actual_TT_frontend_FX_requested']is False


def grouped_optimizer_source_scope():
    from .native_optimizer_groups import scheduled_group_update
    from .native_execution_policy import NativeExecutionPolicy
    from .native_frontend_fx import source_step
    from .scheduled_adamw_math import scheduled_adamw_parameter_step
    functions=dict(grouping=scheduled_group_update,policy_groups=NativeExecutionPolicy.groups,
        policy_granularity=NativeExecutionPolicy.pack_granularity,source_step=source_step,
        pointwise_adamw=scheduled_adamw_parameter_step)
    return dict(schema='SOURCE_POINTWISE_SCHEDULED_GROUP_AST_V1',
        functions={name:hashlib.sha256(ast.dump(ast.parse(textwrap.dedent(inspect.getsource(fn))),
            include_attributes=False).encode()).hexdigest()for name,fn in functions.items()},
        no_gradient_or_parameter_reduction_regrouped=True,
        actual_Source_Native_full_physical_instance_gates_still_required=True)


def verify_grouped_scheduled_relation(owner,rule,lane,*,current_source_files,qualified_fx_relation=None):
    policy=policy_from_selector(owner['selector'])
    if qualified_fx_relation is None:
        if not grouped_optimizer_selector_matches(owner,rule):_pending('Grouped optimizer source policy/FX domain differs')
    else:
        from .native_fx_optimizer_family import fx_optimizer_selector_matches
        if qualified_fx_relation.get('actual_prefix_and_suffix_TT_FX')is not True or not fx_optimizer_selector_matches(owner,rule):
            _pending('Grouped actual FX needs its independently qualified source-exact relation')
    required={'runtime/native_optimizer_groups.py','runtime/native_execution_policy.py',
        'runtime/scheduled_adamw_math.py','runtime/scheduled_packed_adamw.py',
        'runtime/source_optimizer_padding.py','runtime/native_frontend_fx.py','runtime/packed_state.py'}
    seals=rule.get('implementation_sources',{})
    if (not required<=set(seals)or any(current_source_files.get(name)!=value for name,value in seals.items())
            or rule.get('grouped_optimizer_source_scope')!=grouped_optimizer_source_scope()):
        _pending('Grouped optimizer pointwise/source policy/packing scope changed')
    metadata=owner['actual_scheduled_optimizer'];actual=metadata.get('actual_grouped_execution')
    if not isinstance(actual,dict)or actual.get('schema')!='ACTUAL_SOURCE_SCHEDULED_LOGICAL_GROUPS_V1':
        _pending('Actual post-update grouped Source segments/granularity were not observed')
    itemsize=2 if lane['dtype']=='torch.bfloat16'else 4
    if actual.get('pack_granularity')!=policy.pack_granularity(itemsize):
        raise ValueError('Actual grouped Source granularity differs from requested indivisible typed tiles')
    regions=[SimpleNamespace(**row)for row in lane['regions']]
    expected=[];multipliers=metadata['multipliers']
    for group in policy.groups(regions,itemsize=itemsize,physical=False):
        pending=[];multiplier=None
        for name,begin,size in group:
            current=multipliers[name]
            if pending and current!=multiplier:expected.append(pending);pending=[]
            multiplier=current;pending.append([name,begin,size])
        if pending:expected.append(pending)
    groups=actual.get('groups')
    if groups!=expected:raise ValueError('Actual grouped Source order/segments/LR boundaries differ')
    logical={row['parameter_name']:math.prod(row['logical_shape'])for row in lane['regions']if row['parameter_name']is not None}
    coverage={name:[]for name in logical}
    for group in groups:
        if not group or len({multipliers[name]for name,_,_ in group})!=1:
            raise ValueError('One grouped source update crossed an original LR multiplier boundary')
        for name,begin,size in group:
            if name not in logical or type(begin)is not int or type(size)is not int or begin<0 or size<=0:
                raise ValueError('Grouped source segment is not an actual logical parameter region')
            coverage[name].append((begin,begin+size))
    for name,ranges in coverage.items():
        cursor=0
        for begin,end in sorted(ranges):
            if begin!=cursor:raise ValueError('Grouped source omitted or overlapped original logical words')
            cursor=end
        if cursor!=logical[name]:raise ValueError('Grouped source does not cover complete logical parameter words')
    return dict(schema='REVIEWED_SOURCE_POINTWISE_GROUPED_ADAMW_RELATION_V1',
        actual_groups=groups,actual_pack_granularity=actual['pack_granularity'],
        complete_original_logical_segment_bijection=True,original_LR_multiplier_boundaries_preserved=True,
        same_pointwise_AdamW_source_and_arithmetic_order=True,gradient_norm_order_unchanged=True,
        actual_Source_Native_full_physical_padding_and_CQ_ownership_still_required=True,
        independent_OriginalTT_full_or_lifecycle_acceptance=False)


def verify_scheduled_packed_owner(metadata,rule,*,current_source_files):
    """Fixed original tile-view variants, never a fictitious shared class name."""
    packed=metadata['packed_owner'];seals=rule.get('implementation_sources',{})
    key=(packed.get('module'),packed.get('qualname'))
    allowed={('tt_finetune.runtime.packed_state','PackedTransformerStack'):'runtime/packed_state.py',
        ('tt_finetune.runtime.dense_packed_state','DensePackedAdapters'):'runtime/dense_packed_state.py'}
    relative=allowed.get(key)
    if (relative is None or packed.get('source')!=relative
            or seals.get(relative)!=packed.get('source_sha256')
            or current_source_files.get(relative)!=packed.get('source_sha256')):
        _pending('Scheduled optimizer actual packed-page owner/source is not reviewed')
    if key[1]=='DensePackedAdapters'and (rule.get('typed_dense_page_view_contract')!='SOURCE_TYPED_DENSE_TILE32_PARAMETER_VIEWS_V1'
            or rule.get('typed_dense_page_view_scope')!=dense_page_view_scope()):
        _pending('Typed dense/vector page views need their explicit original packing relation')
    return dict(actual_module=key[0],actual_qualname=key[1],source_sha256=packed['source_sha256'],
        no_class_relabel_or_dtype_cast=True,actual_typed_region_and_full_physical_instance_guards_required=True)


def dense_page_view_scope():
    from .packed_state import PackedTransformerStack
    from .dense_packed_state import DensePackedAdapters
    functions=dict(original_state=PackedTransformerStack.logical_state,original_gradients=PackedTransformerStack.logical_gradients,
        typed_state=DensePackedAdapters.logical_state,typed_gradients=DensePackedAdapters.logical_gradients,
        typed_pack=DensePackedAdapters.pack_logical_gradients)
    return dict(schema='SOURCE_TYPED_TILE32_VIEW_AST_V1',functions={name:hashlib.sha256(
        ast.dump(ast.parse(textwrap.dedent(inspect.getsource(fn))),include_attributes=False).encode()).hexdigest()
        for name,fn in functions.items()},source_dtype_and_original_vector_rank_preserved=True,
        no_floating_point_arithmetic_or_admission_by_class_name=True)

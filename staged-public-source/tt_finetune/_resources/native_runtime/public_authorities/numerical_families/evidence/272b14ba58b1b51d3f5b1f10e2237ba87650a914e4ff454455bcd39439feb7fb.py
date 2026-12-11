"""Reviewed disabled homogeneous source clipping: exact input identity only."""
import ast
from copy import deepcopy
import hashlib
import inspect
import textwrap

from .native_owner_families import fail,source_typed_clip_relations

FAMILY='SOURCE_TYPED_DISABLED_CLIP_IDENTITY_V1'
SCOPE='SOURCE_EXACT_DISABLED_HOMOGENEOUS_GRADIENT_IDENTITY_ONLY'
REQUIRED_SOURCES={'runtime/source_typed_gradient_clip.py','runtime/dense_packed_state.py',
    'runtime/packed_state.py','kernels/optimizer_gradient_arena_planner.py'}


def source_clip_identity_scope():
    from .source_typed_gradient_clip import SourceTypedGradientClip
    call=ast.parse(textwrap.dedent(inspect.getsource(SourceTypedGradientClip.__call__))).body[0]
    # Pin the original control flow, including initial logical views and the
    # early raw return. Merely reporting maximum=None cannot qualify a class.
    if (len(call.body)<2 or not isinstance(call.body[1],ast.If)
            or ast.dump(call.body[1].test)!=ast.dump(ast.parse('self.maximum is None',mode='eval').body)
            or len(call.body[1].body)!=1 or not isinstance(call.body[1].body[0],ast.Return)
            or ast.dump(call.body[1].body[0].value)!=ast.dump(ast.parse('(gradients,None,None)',mode='eval').body)):
        raise ValueError('Original disabled source clip identity branch changed')
    return dict(schema='SOURCE_TYPED_DISABLED_CLIP_AST_SCOPE_V1',
        call_AST_sha256=hashlib.sha256(ast.dump(call,include_attributes=False).encode()).hexdigest(),
        identity_branch_AST_sha256=hashlib.sha256(ast.dump(call.body[1],include_attributes=False).encode()).hexdigest(),
        no_norm_coefficient_or_publisher_executed=True,
        source_AST_identity_is_NOT_full_physical_or_lifecycle_acceptance=True)


def verify_source_clip_identity_composition(owners,rules,*,layout,source_result,current_source_files):
    selected=[owner for owner in owners if owner.get('role')=='gradient_processing'
        and owner.get('module')=='tt_finetune.runtime.source_typed_gradient_clip'
        and owner.get('qualname')=='SourceTypedGradientClip']
    if not selected:return None
    if len(selected)!=1:raise ValueError('Duplicate actual homogeneous source clip owners')
    owner,=selected;live=owner.get('actual_live_clip_provenance')
    if not isinstance(live,dict)or live.get('maximum')!=owner.get('actual_clipping_maximum'):
        raise ValueError('Actual post-update source clipping maximum is missing')
    if live['maximum']is not None:return None # Existing active numerical family stays required.
    selector=owner.get('selector',{})
    if selector.get('clipping_enabled')is not False or live.get('disabled_is_raw_passthrough')is not True:
        raise ValueError('Disabled source clip selector is not actual raw identity')
    if type(source_result.get('global_steps'))is not int or source_result['global_steps']<1:
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Source identity needs actual completed training updates')
    matches=[rule for rule in rules if rule.get('family')==FAMILY
        and rule.get('module')==owner['module']and rule.get('qualname')==owner['qualname']
        and rule.get('selector')==selector and rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER']
    if len(matches)!=1:fail('NATIVE_OWNER_CAPABILITY_PENDING','Disabled source clip needs a unique reviewed identity rule')
    rule,=matches;seals=rule.get('implementation_sources',{})
    if (not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False
            or rule.get('independent_reference_scope')!=SCOPE
            or not REQUIRED_SOURCES<=set(seals)
            or any(current_source_files.get(name)!=value for name,value in seals.items())
            or rule.get('source_clip_identity_scope')!=source_clip_identity_scope()):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Disabled clip identity/source/typed packing proof is incomplete')
    derived=deepcopy(source_result)
    derived['execution']['resident']['packing_audit']['dense_gradient_norm_contract']=live
    relation=source_typed_clip_relations(derived,layout)
    return dict(schema='REVIEWED_SOURCE_TYPED_DISABLED_CLIP_IDENTITY_V1',matched_owner_family=rule['id'],
        actual_live_maximum=None,disabled_is_original_raw_passthrough=True,typed_regions=relation,
        independent_reference_scope=SCOPE,no_norm_coefficient_or_raw_publisher_required=True,
        original_gradient_tensor_identity_preserved=True,
        actual_Source_native_full_physical_words_loss_CQ_ownership_still_required=True,
        independent_OriginalTT_full_or_lifecycle_acceptance=False)

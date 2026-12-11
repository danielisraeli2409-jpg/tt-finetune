"""Actual14522 source-exact moment/FX composition, never a flag-only grant."""
import hashlib
from pathlib import Path
from .native_owner_families import fail

FAMILY='SOURCE_EXACT_MOMENT_FX_SCHEDULED_ADAMW_COMPOSITION_V1'
POLICY='VALIDATED_ORIGINAL_POLICY_OR_NONE_WITH_SOURCE_EXACT_FX_V1'
SDK_FILES=('tt_torch/backend/backend.py','tt_torch/backend/passes.py','tt_torch/backend/decompositions.py')

def fx_optimizer_selector_matches(owner,rule):
    if owner.get('role')!=rule.get('role')or rule.get('execution_policy_family')!=POLICY:return False
    selector=owner.get('selector',{});expected=rule.get('selector',{})
    if selector.get('actual_TT_frontend_FX_requested')is not True:return False
    if any(selector.get(k)!=expected.get(k)for k in('contract','state_dtype','actual_precision','actual_TT_frontend_FX_requested')):return False
    if set(selector)-{'contract','state_dtype','actual_precision','actual_TT_frontend_FX_requested','execution_policy'}:return False
    policy=selector.get('execution_policy')
    if policy is not None:
        from .native_grouped_optimizer_family import policy_from_selector
        try:parsed=policy_from_selector(selector)
        except(TypeError,ValueError):return False
        if parsed.experimental_fx_fusion is not True:return False
    return True

def sdk_frontend_seals():
    from .._runtime_bootstrap import bundled_site_packages
    root=Path(bundled_site_packages()).resolve(strict=True)
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest()for name in SDK_FILES}

def verify_actual_source_exact_fx(owner,rule,*,current_source_files):
    from .native_source_exact_fx_adamw import source_adamw_phases
    from .native_frontend_fx import FRONTEND
    if(rule.get('family')!=FAMILY or not fx_optimizer_selector_matches(owner,rule)
            or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual FX needs reviewed14522 typed-source composition')
    required={'runtime/native_frontend_fx.py','runtime/native_source_exact_fx_adamw.py','runtime/scheduled_adamw_math.py'}
    seals=rule.get('implementation_sources',{})
    if not required<=set(seals)or any(current_source_files.get(k)!=v for k,v in seals.items()):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','FX source/moment boundary changed')
    if rule.get('sdk_frontend_dependencies')!=sdk_frontend_seals():
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Qualified TT FX frontend/promotion passes changed')
    actual=owner['actual_scheduled_optimizer'].get('actual_source_exact_fx')
    proof=source_adamw_phases()[1]
    if (not isinstance(actual,dict)or actual.get('schema')!='ACTUAL_SOURCE_EXACT_MOMENT_FX_OWNER_V1'
            or actual.get('source_split_proof')!=proof or rule.get('source_split_proof')!=proof
            or actual.get('state_dtype')!=owner['selector']['state_dtype']
            or actual.get('frontend_options')!=FRONTEND
            or type(actual.get('literal_moment_calls'))is not int or actual['literal_moment_calls']<1):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual used source-exact FX/moment execution not observed')
    graphs=actual.get('graphs',[])
    if not graphs or {g.get('phase')for g in graphs}!={'original_prefix','original_suffix'}:
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Both actual TT FX phases are required')
    for graph in graphs:
        backend=graph.get('backend',{})
        if (backend.get('module')!='tt_torch.backend.backend'
                or backend.get('source_sha256')!=rule['sdk_frontend_dependencies']['tt_torch/backend/backend.py']
                or not graph.get('before_sha256')or not graph.get('after_frontend_sha256')):
            raise ValueError('Actual source FX used an unqualified/mocked backend')
    return dict(schema='REVIEWED_SOURCE_EXACT_MOMENT_FX_ADAMW_RELATION_V1',family=FAMILY,
        source_split_proof=proof,actual_graphs=len(graphs),literal_moment_calls=actual['literal_moment_calls'],
        actual_prefix_and_suffix_TT_FX=True,original_typed_moment_statements_preserved=True,
        actual_Source_Native_full_physical_padding_CQ_and_ownership_still_required=True,
        historical14519_failure_unwaived=True,whole_model_or_lifecycle_acceptance=False)

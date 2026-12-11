"""Original word-widen program with the actual unscaled RMS caller domain.

The existing full Source552 factory/closure/SDK/CPP/CB validator is shared;
RMS authority comes from its own independent original fused-primal/literal
VJP evidence and complete actual typed caller graph, never an affine grant.
"""
from .native_owner_families import fail
from .native_affine_widen_family import MODULE,widen_constructor,_verify_word_widen_tables
from .native_unscaled_rms_family import RMS,REQUIRED_SOURCES,unscaled_leaf_relation

FAMILY='ORIGINAL_UNSCALED_RMS_BF16_WORD_TO_FP32_WIDEN_TABLES_V1'


def unscaled_word_widen_context_present(record,owners):
    p=widen_constructor(record)
    for owner in owners:
        if(owner.get('module'),owner.get('qualname'))!=RMS:continue
        metadata=owner.get('actual_unscaled_source_math')
        if not isinstance(metadata,dict)or 'physical_shape'not in metadata:return True
        if metadata['physical_shape']==[p['rows'],p['columns']]:return True
    return False


def verify_unscaled_word_widen(record,rule,*,current_source_files,owners):
    seals=rule.get('implementation_sources',{})
    if(rule.get('family')!=FAMILY or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
        or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
        or rule.get('Source_transport_is_independent_numerical_reference')is not False
        or rule.get('independent_original_unscaled_RMS_forward_VJP_word_widen_qualified')is not True
        or not set(REQUIRED_SOURCES)<=set(seals)
        or any(current_source_files.get(k)!=v for k,v in seals.items())):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual original unscaled RMS word-widen authority is missing or changed')
    p=widen_constructor(record);parents=[]
    for owner in owners:
        if(owner.get('module'),owner.get('qualname'))!=RMS:continue
        # No broad try/catch: an invalid actual selected RMS graph fails closed.
        relation=unscaled_leaf_relation(owner)
        if(relation['batch']*relation['sequence'],relation['hidden'])==(p['rows'],p['columns']):
            parents.append(relation)
    if not parents:
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Word-widen lacks its actual complete unscaled RMS B/S/H caller graph')
    child=_verify_word_widen_tables(record,rule,current_source_files=current_source_files)
    return dict(child,family=FAMILY,actual_unscaled_RMS_typed_domains=parents,
        independent_original_unscaled_RMS_forward_VJP_authority_reused=True,
        affine_LayerNorm_or_generic_bitcopy_or_parent_grant_NOT_implied=True)

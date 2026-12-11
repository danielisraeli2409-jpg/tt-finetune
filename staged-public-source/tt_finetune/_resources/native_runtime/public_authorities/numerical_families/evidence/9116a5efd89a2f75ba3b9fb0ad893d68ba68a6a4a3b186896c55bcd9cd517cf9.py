"""Actual raw tensor identity + portable metadata review controls, HOST only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch
import tt_finetune

from tt_finetune.runtime import native_source_clip_identity_family as family
from tt_finetune.runtime.source_typed_gradient_clip import SourceTypedGradientClip
from tt_finetune.runtime.dense_typed_state import pack_dense_parameters


def fixture(dtype=torch.float32,maximum=None):
    packed=pack_dense_parameters({'real.matrix':torch.ones((33,35),dtype=dtype)})
    clip=SourceTypedGradientClip(packed,maximum,allow_bf16_modules=True)
    live=json.loads(json.dumps(clip.provenance()))
    order=list(packed.norm_parameter_order)
    layout=dict(state_dtype=str(dtype),physical_optimizer_shape=[3*packed.trainable_pages.shape[0],32],
        regions=[json.loads(json.dumps(vars(r)))for r in packed.regions])
    audit=dict(dense_gradient_norm_contract={**live,'maximum':42.},global_norm_parameter_order=order,
        global_norm_scalar_order=list(packed.global_norm_scalar_order()))
    result=dict(global_steps=5,execution=dict(resident=dict(packing_audit=audit)))
    owner=dict(role='gradient_processing',module='tt_finetune.runtime.source_typed_gradient_clip',
        qualname='SourceTypedGradientClip',actual_clipping_maximum=maximum,actual_live_clip_provenance=live,
        selector=dict(contract=clip.contract,actual_precision=dict(state_dtype=str(dtype)),clipping_enabled=maximum is not None))
    package=Path(tt_finetune.__file__).resolve().parent
    seals={name:hashlib.sha256((package/name).read_bytes()).hexdigest()for name in family.REQUIRED_SOURCES}
    rule=dict(id='EXPLICIT_HOST_IDENTITY_REVIEW_FIXTURE',family=family.FAMILY,module=owner['module'],qualname=owner['qualname'],
        selector=owner['selector'],status='ACCEPTED_PARAMETERIZED_SOURCE_OWNER',
        independent_numerical_evidence=['HOST-only-independent-identity-fixture'],parameterized_source_proof=['HOST-only-source-AST-fixture'],
        Source_transport_is_independent_numerical_reference=False,independent_reference_scope=family.SCOPE,
        implementation_sources=seals,source_clip_identity_scope=family.source_clip_identity_scope())
    return packed,clip,dict(owners=[owner],rules=[rule],layout=layout,source_result=result,current_source_files=seals)


def check(case):
    case=deepcopy(case);owners=case.pop('owners');rules=case.pop('rules')
    return family.verify_source_clip_identity_composition(owners,rules,**case)


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float32])
def test_default_disabled_clip_preserves_actual_input_identity_and_all_raw_words(dtype):
    packed,clip,case=fixture(dtype)
    raw=packed.trainable_pages.clone();raw[-1,:]=-0.
    before=raw.view(torch.uint8).clone()
    result,norm,coefficient=clip(raw)
    assert result is raw and norm is coefficient is None
    assert torch.equal(raw.view(torch.uint8),before)
    proof=check(case)
    assert proof['actual_live_maximum']is None and proof['original_gradient_tensor_identity_preserved']
    assert proof['no_norm_coefficient_or_raw_publisher_required']
    assert proof['actual_Source_native_full_physical_words_loss_CQ_ownership_still_required']
    assert not proof['independent_OriginalTT_full_or_lifecycle_acceptance']


@pytest.mark.parametrize('bad',['maximum','selector','AST','source','scope','rule','layout','order','no-update'])
def test_disabled_source_identity_is_not_a_flag_or_missing_evidence_waiver(bad):
    _,_,case=fixture();owner=case['owners'][0];rule=case['rules'][0]
    if bad=='maximum':owner['actual_clipping_maximum']=1.
    elif bad=='selector':owner['selector']['clipping_enabled']=True
    elif bad=='AST':rule['source_clip_identity_scope']={}
    elif bad=='source':case['current_source_files']={}
    elif bad=='scope':rule['independent_reference_scope']='ENABLED_MAXIMUM1_LOGICAL_CLIP'
    elif bad=='rule':rule['independent_numerical_evidence']=[]
    elif bad=='layout':case['layout']['regions'][0]['page_count']+=1
    elif bad=='order':case['source_result']['execution']['resident']['packing_audit']['global_norm_parameter_order']=['other']
    else:case['source_result']['global_steps']=0
    with pytest.raises((ValueError,RuntimeError)):check(case)


def test_enabled_source_clip_keeps_its_existing_separate_numerical_family():
    _,_,case=fixture(maximum=.37)
    assert check(case)is None

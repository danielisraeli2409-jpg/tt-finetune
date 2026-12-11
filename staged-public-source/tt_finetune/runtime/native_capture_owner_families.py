"""Reviewed BF16 owner families at the existing public-admission boundary."""
import json
from pathlib import Path
from copy import deepcopy

from .native_owner_families import (fail,sha,pin,identity,verify_python_owner_families,
    verify_custom_owner_families,verify_source_numerical_payloads,source_typed_clip_relations,source_mixed_clip_relations,DESCRIPTORS)
from .native_used_owner_census import verify_saved_used_census


def verify_capture_owner_families(authority,capture,*,source_files):
    """Exact source/precision/owner variants; parameterized geometry, no models."""
    from .native_public_admission import _relative
    item=authority.document.get('numerical_owner_families')
    if not isinstance(item,dict):fail('NATIVE_OWNER_CAPABILITY_PENDING','Reviewed generic numerical-owner families missing')
    registry=json.loads(_relative(authority.package,item).read_text())
    if (registry.get('schema')!='REVIEWED_BF16_NATIVE_NUMERICAL_FAMILIES_V1'
            or registry.get('state')!='REVIEWED_PARAMETERIZED_FAMILIES'
            or registry.get('Source_transport_is_independent_numerical_reference')is not False):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Generic numerical-owner review is pending')
    literal=registry.get('original_SDK_literal_operations',{})
    if (literal.get('status')!='ACCEPTED_UNCHANGED_SOURCE_OPERATION_TABLES'
            or not literal.get('independent_numerical_evidence')):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Original SDK literal authority missing')
    # Every rule's independent numerical evidence is a reviewed installed
    # resource; an arbitrary report path or a transport ABI is not a trust root.
    for rule in[literal,*registry.get('python_owners',[]),*registry.get('custom_operations',[])]:
        for evidence in rule.get('independent_numerical_evidence',[]):_relative(authority.package,evidence)
        for proof in rule.get('parameterized_source_proof',[]):_relative(authority.package,proof)
    observed=capture.get('source_owner_descriptors')
    if not observed or sha(observed['path'])!=observed['sha256']:
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual used Source numerical-owner observations missing or changed')
    document=json.loads(Path(observed['path']).read_text())
    if (document.get('schema')!='ACTUAL_USED_SOURCE_OWNER_DESCRIPTORS_V2'
            or document.get('actual_source_events_and_images_unchanged')is not True
            or document.get('source_numerical_execution_repeated')is not False):
        raise ValueError('Source owner metadata changed numerical preparation')
    if document.get('status')!='COMPLETE_USED_GENERIC_OWNER_CENSUS':
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual Source numerical preparation is preserved; used-owner metadata needs completion: '+str(document.get('metadata_error')))
    from .native_frozen_profile_family import complete_saved_adjacent_consumer_metadata
    document,derived_frozen_members=complete_saved_adjacent_consumer_metadata(document)
    lineage=capture['lineage']
    if sha(lineage['path'])!=lineage['sha256']:raise ValueError('Actual Source numerical lineage changed')
    census=verify_saved_used_census(document['complete_used_GenericOp_census'],
        lineage=json.loads(Path(lineage['path']).read_text()),capture_root=Path(lineage['path']).parent)
    sources={key.removeprefix('package:tt_finetune/'):value for key,value in source_files.items()if key.startswith('package:tt_finetune/')}
    sources.update({key:value for key,value in source_files.items()if key.startswith('@qualified_sdk/')})
    reviewed_python=[verify_python_owner_families(selection,registry.get('python_owners',[]),current_source_files=sources)
        for selection in document['python_owner_selections']]
    if not reviewed_python:raise ValueError('Actual Source training-composition owner observations missing')
    reductions=[]
    for selection in document['python_owner_selections']:
        for owner in selection['owners']:
            relation=(source_typed_clip_relations if owner['module']=='tt_finetune.runtime.source_typed_gradient_clip'and owner['qualname']=='SourceTypedGradientClip'
                else source_mixed_clip_relations if owner['module']=='tt_finetune.runtime.dense_mixed_lane_update'and owner['qualname']=='MixedSourceTypedGradientClip'else None)
            if relation is not None:
                item=capture['source_result'];layout=capture['state_layout']
                if sha(item['path'])!=item['sha256']or sha(layout['path'])!=layout['sha256']:raise ValueError('Actual clipping/layout source metadata changed')
                source_result=json.loads(Path(item['path']).read_text())
                live=owner.get('actual_live_clip_provenance')
                if not live or live.get('maximum')!=owner.get('actual_clipping_maximum'):
                    raise ValueError('Post-update actual clip maximum/policy observation missing')
                if relation is source_mixed_clip_relations and live.get('maximum') is None:
                    continue  # No reduction executed; mandatory reviewed identity join below.
                derived=deepcopy(source_result)
                derived['execution']['resident']['packing_audit']['dense_gradient_norm_contract']=live
                reductions.append(dict(actual_live_Source_owner_observation=live,
                    construction_report_is_NOT_live_maximum_authority=True,
                    relation=relation(derived,json.loads(Path(layout['path']).read_text()))))
    from .native_diagnostic_owner_scope import classify_first_gradient_probe_sites
    diagnostic=classify_first_gradient_probe_sites(capture,census)
    diagnostic_sites={row['actual_GenericOp_index']:row for row in diagnostic['sites']}
    from .native_source555_children_family import (verify_source555_numerical_children,
        verify_source555_numerical_child,source555_default_owner_selected,FAMILY as SOURCE555_CHILD_FAMILY,MODULES as SOURCE555_CHILD_MODULES)
    source555_owners=[owner for selection in document['python_owner_selections']for owner in selection['owners']]
    source555_children=verify_source555_numerical_children(census,registry.get('custom_operations',[]),
        current_source_files=sources,owners=source555_owners)
    from .native_frozen_profile_programs import(verify_frozen_program,verify_frozen_head_program,verify_frozen_head_native_images,
        verify_frozen_residual_program,ATTENTION as FROZEN_ATTENTION,WORDS as FROZEN_WORDS,
        HEAD as FROZEN_HEAD,RESIDUAL as FROZEN_RESIDUAL)
    frozen_contexts=[selection['actual_frozen_score_profile_context']for selection in document['python_owner_selections']
        if selection.get('actual_frozen_score_profile_context')is not None]
    from .native_shared_affine_programs import verify_shared_program,MODULES as SHARED_PROGRAM_MODULES
    shared_contexts=[selection['actual_shared_affine_profile_context']for selection in document['python_owner_selections']
        if selection.get('actual_shared_affine_profile_context')is not None]
    from .native_scaled_rms_family import verify_scaled_residual_program,RESIDUAL as SCALED_RESIDUAL
    scaled_contexts=[selection['actual_scaled_rms_profile_context']for selection in document['python_owner_selections']
        if selection.get('actual_scaled_rms_profile_context')is not None]
    reviewed_custom=[]
    for operation in census['used_operations']:
        used=operation.get('used_generic_indices',[])
        scoped=[diagnostic_sites[index]for index in used if index in diagnostic_sites]
        if scoped:
            if (len(scoped)!=len(used)or operation['arg_roles']!=['in','out']
                    or operation['observation']['attributes']['arg_roles']!='in,out'):
                raise ValueError('Discarded diagnostic operation also participates in training arithmetic')
            reviewed_custom.append(dict(operation_id=operation['operation_id'],
                observation_identity=identity(operation['observation']),artifact_sha256=operation['artifact']['sha256'],families=[dict(
                family='DISCARDED_COLD_FIRST_GRADIENT_PROBE_OUTPUT_SCOPE_V1',source_scopes=scoped,
                numerical_bitcopy_or_physical_alias_qualification_NOT_granted=True)]))
            continue
        matched=[]
        for rule in registry.get('custom_operations',[]):
            if rule.get('family')in SHARED_PROGRAM_MODULES:
                if not shared_contexts or not any(row.get('module')in{'tt_finetune.kernels.'+name for name in SHARED_PROGRAM_MODULES[rule['family']]}
                        for row in operation['implementation']['functions']):continue
                matched.append(verify_shared_program(operation,rule,current_source_files=sources,parent_contexts=shared_contexts))
            elif rule.get('family')in(FROZEN_ATTENTION,FROZEN_WORDS):
                module=('tt_finetune.kernels.tt_lang_two_axis_frozen_score'if rule['family']==FROZEN_ATTENTION
                    else'tt_finetune.kernels.tt_lang_logical_head_words')
                if not frozen_contexts or not any(row.get('module')==module for row in operation['implementation']['functions']):continue
                matched.append(verify_frozen_program(operation,rule,current_source_files=sources,parent_contexts=frozen_contexts))
            elif rule.get('family')==FROZEN_HEAD:
                if not frozen_contexts or not any(row.get('module')=='tt_finetune.kernels.tt_lang_fp32_caller_frozen_head'for row in operation['implementation']['functions']):continue
                matched.append(verify_frozen_head_program(operation,rule,current_source_files=sources,parent_contexts=frozen_contexts))
            elif rule.get('family')==FROZEN_RESIDUAL:
                if not frozen_contexts or not any(row.get('module')=='tt_finetune.kernels.tt_lang_exact_residual_add'for row in operation['implementation']['functions']):continue
                matched.append(verify_frozen_residual_program(operation,rule,current_source_files=sources,parent_contexts=frozen_contexts))
            elif rule.get('family')=='ORIGINAL_BF16_CONTIGUOUS_ARENA_PAGE_COPY_PROGRAM_TABLES_V1':
                from .native_packed_copy_family import verify_packed_copy_program,MODULE as PACKED_COPY_MODULE
                if not any(row['module']==PACKED_COPY_MODULE for row in operation['implementation']['functions']):continue
                if [port['dtype']for port in operation['observation']['ports']]!=['bf16','bf16']:continue
                matched.append(verify_packed_copy_program(operation,rule,current_source_files=sources))
            elif rule.get('family')=='ORIGINAL_SOURCE555_COLD_FP32_WORKSPACE_TEMPLATE_TRANSFORM_V1':
                from .native_workspace_template_family import verify_source_workspace_template,MODULE as WORKSPACE_TEMPLATE_MODULE
                if not any(row['module']==WORKSPACE_TEMPLATE_MODULE for row in operation['implementation']['functions']):continue
                if [port['dtype']for port in operation['observation']['ports']]!=['f32','f32']:continue
                matched.append(verify_source_workspace_template(operation,rule,current_source_files=sources,
                    capture=capture,census=census,owners=source555_owners,custom_rules=registry.get('custom_operations',[])))
            elif rule.get('family')=='ORIGINAL_SOURCE555_PACKED_BF16_GRADIENT_CLIP_TABLES_V1':
                from .native_original_packed_clip_family import verify_packed_clip_program,MODULE as CLIP_MODULE
                if not any(row['module']==CLIP_MODULE for row in operation['implementation']['functions']):continue
                actual_contexts=[selection['actual_default_streamed_context']for selection in document['python_owner_selections']
                    if selection.get('actual_default_streamed_context')is not None]
                result_pin=capture['source_result'];layout_pin=capture['state_layout']
                if sha(result_pin['path'])!=result_pin['sha256']or sha(layout_pin['path'])!=layout_pin['sha256']:
                    raise ValueError('Actual packed clipping Source/layout changed')
                matched.append(verify_packed_clip_program(operation,rule,current_source_files=sources,owners=source555_owners,
                    source_result=json.loads(Path(result_pin['path']).read_text()),layout=json.loads(Path(layout_pin['path']).read_text()),
                    contexts=actual_contexts))
            elif rule.get('family')=='ORIGINAL_SOURCE555_PACKED_ADAMW_PROGRAM_TABLES_V1':
                from .native_legacy_packed_optimizer_family import verify_legacy_packed_program,MODULE
                if not any(row['module']==MODULE for row in operation['implementation']['functions']):continue
                matched.append(verify_legacy_packed_program(operation,rule,current_source_files=sources))
            elif rule.get('family')in('BF16_PHYSICAL_WORD_PUBLICATION_V1','FP32_PHYSICAL_WORD_PUBLICATION_V1'):
                module=('tt_finetune.kernels.tt_lang_physical_state_merge'if rule['family'].startswith('BF16')
                    else'tt_finetune.kernels.tt_lang_fp32_physical_state_merge')
                if not any(row['module']==module for row in operation['implementation']['functions']):continue
                from .native_publication_owner_family import verify_publication_owner
                matched.append(verify_publication_owner(operation,rule,current_source_files=sources))
            elif rule.get('family')=='ORIGINAL_ORDINAL_COMPACT_MASK_MHA_MQA_V1':
                module='tt_finetune.kernels.tt_lang_compact_ordinal_attention_mask'
                if not any(row['module']==module for row in operation['implementation']['functions']):continue
                from .native_compact_mask_owner_family import verify_compact_mask_owner
                matched.append(verify_compact_mask_owner(operation,rule,current_source_files=sources))
            elif rule.get('family')=='REVIEWED_SDK_GENERATOR_WITH_EXISTING_CONSTRUCTOR_V1':
                # The full used-GenericOp census above replaces dump-only
                # completeness; this record is its verified actual artifact.
                artifact=json.loads(Path(operation['artifact']['path']).read_text())
                descriptor=dict(schema=DESCRIPTORS,operations=[dict(operation,operand_metadata=artifact['operand_metadata'])],
                    export_receipt=dict(complete_used_Source_program_census_verified=True))
                try:matched.append(verify_custom_owner_families(descriptor,[rule],current_source_files=sources))
                except RuntimeError as error:
                    if getattr(error,'status',None)!='NATIVE_OWNER_CAPABILITY_PENDING':raise
            elif rule.get('family')=='ORIGINAL_SOURCE552_BF16_WORD_TO_FP32_WIDEN_TABLES_V1':
                from .native_affine_widen_family import verify_affine_word_widen,affine_word_widen_context_present,MODULE as WIDEN_MODULE
                if not any(row['module']==WIDEN_MODULE for row in operation['implementation']['functions']):continue
                if not affine_word_widen_context_present(operation,source555_owners):continue
                matched.append(verify_affine_word_widen(operation,rule,current_source_files=sources,owners=source555_owners))
            elif rule.get('family')=='ORIGINAL_UNSCALED_RMS_BF16_WORD_TO_FP32_WIDEN_TABLES_V1':
                from .native_unscaled_widen_family import verify_unscaled_word_widen,unscaled_word_widen_context_present,MODULE as WIDEN_MODULE
                if not any(row['module']==WIDEN_MODULE for row in operation['implementation']['functions']):continue
                if not unscaled_word_widen_context_present(operation,source555_owners):continue
                matched.append(verify_unscaled_word_widen(operation,rule,current_source_files=sources,owners=source555_owners))
            elif rule.get('family')==SCALED_RESIDUAL:
                if not scaled_contexts or not any(row.get('module')=='tt_finetune.kernels.tt_lang_exact_residual_add'for row in operation['implementation']['functions']):continue
                matched.append(verify_scaled_residual_program(operation,rule,current_source_files=sources,parent_contexts=scaled_contexts))
            elif rule.get('family')=='ORIGINAL_SOURCE552_AFFINE_LITERAL_RESIDUAL_ADD_TABLES_V1':
                from .native_affine_residual_family import verify_affine_residual_program
                if not any(row['module']=='tt_finetune.kernels.tt_lang_exact_residual_add'for row in operation['implementation']['functions']):continue
                actual_affine_parents=[s['actual_compiled_affine_parent_context']for s in document['python_owner_selections']if s.get('actual_compiled_affine_parent_context')is not None]
                actual_parallel_parents=[s['actual_parallel_affine_parent_context']for s in document['python_owner_selections']if s.get('actual_parallel_affine_parent_context')is not None]
                if actual_affine_parents:
                    matched.append(verify_affine_residual_program(operation,rule,current_source_files=sources,
                        parent_contexts=actual_affine_parents))
                if actual_parallel_parents:
                    from .native_parallel_attention_family import verify_parallel_residual_program
                    matched.append(verify_parallel_residual_program(operation,rule,current_source_files=sources,
                        parent_contexts=actual_parallel_parents))
            elif rule.get('family')=='ORIGINAL_SOURCE555_DENSE_SWIGLU_RESIDUAL_TABLES_V1':
                from .native_dense_gated_mlp_family import verify_dense_numerical_child,dense_child_source_contexts
                if not any(row['module']in SOURCE555_CHILD_MODULES for row in operation['implementation']['functions']):continue
                if not dense_child_source_contexts(operation,source555_owners):continue
                matched.append(verify_dense_numerical_child(operation,rule,owners=source555_owners,current_source_files=sources))
            elif rule.get('family')==SOURCE555_CHILD_FAMILY:
                if(not source555_default_owner_selected(source555_owners)or not any(
                        row['module']in SOURCE555_CHILD_MODULES for row in operation['implementation']['functions'])):continue
                matched.append(verify_source555_numerical_child(operation,rule,current_source_files=sources))
            elif rule.get('family')=='ORIGINAL_SOURCE555_TYPED_NO_DROPOUT_PROJECTION_SEQUENCE_V1':
                from .native_source555_projection_family import verify_source555_projection_sequence,FORWARD,BACKWARD
                if not any(row['module']in(FORWARD,BACKWARD)for row in operation['implementation']['functions']):continue
                matched.append(verify_source555_projection_sequence(operation,rule,
                    owners=[owner for selection in document['python_owner_selections']for owner in selection['owners']],
                    current_source_files=sources))
            elif rule.get('family')=='ORIGINAL_SOURCE555_STREAMED_SPLIT_ROOT_ATTENTION_CHILD_TABLES_V1':
                from .native_streamed_attention_family import verify_streamed_attention_child,MODULES as STREAMED_ATTENTION_CHILD_MODULES,OWNER as STREAMED_ATTENTION_OWNER
                if not any(row['module']in STREAMED_ATTENTION_CHILD_MODULES for row in operation['implementation']['functions']):continue
                if not any((owner['module'],owner['qualname'])==STREAMED_ATTENTION_OWNER for owner in source555_owners):continue
                matched.append(verify_streamed_attention_child(operation,rule,current_source_files=sources,
                    selections=document['python_owner_selections'],capture=capture))
            elif rule.get('family')=='ORIGINAL_BF16_CALLER_PROMOTED_GQA_RAW_FP32_PROGRAM_TABLES_V1':
                if not any(row['module']in('tt_finetune.kernels.tt_lang_source_fp32_attention',
                        'tt_finetune.kernels.tt_lang_two_axis_fp32_probability')for row in operation['implementation']['functions']):continue
                from .native_unscaled_rms_family import verify_source_math_gqa_program,ATT as GQA_ATT,DIRECT as GQA_DIRECT
                if not any((owner['module'],owner['qualname'])in(GQA_ATT,GQA_DIRECT)for owner in source555_owners):continue
                matched.append(verify_source_math_gqa_program(operation,rule,
                    owners=[owner for selection in document['python_owner_selections']for owner in selection['owners']],
                    current_source_files=sources))
        from .native_compiled_affine_parent_family import PROGRAM as AFFINE_ATTENTION_PROGRAM,verify_affine_attention_program
        for rule in registry.get('custom_operations',[]):
            if rule.get('family')==AFFINE_ATTENTION_PROGRAM and any(row.get('module')in(
                    'tt_finetune.kernels.tt_lang_two_axis_native_forward','tt_finetune.kernels.tt_lang_two_axis_native_backward')
                    for row in operation['implementation']['functions']):
                matched.append(verify_affine_attention_program(operation,rule,current_source_files=sources,
                    parent_contexts=[selection['actual_compiled_affine_parent_context']for selection in document['python_owner_selections']
                        if selection.get('actual_compiled_affine_parent_context')is not None]))
        from .native_parallel_attention_family import PROGRAM as PARALLEL_ATTENTION_PROGRAM,verify_parallel_attention_program,CLASSES as PARALLEL_ATTENTION_CLASSES
        for rule in registry.get('custom_operations',[]):
            if rule.get('family')==PARALLEL_ATTENTION_PROGRAM and any(row.get('module')=='tt_finetune.kernels.tt_lang_dense_column_permutation'
                    for row in operation['implementation']['functions']):
                from .native_parallel_attention_family import verify_parallel_position_program
                matched.append(verify_parallel_position_program(operation,rule,current_source_files=sources,
                    owners=[owner for selection in document['python_owner_selections']for owner in selection['owners']]))
            if rule.get('family')==PARALLEL_ATTENTION_PROGRAM and any(row.get('module')=='tt_finetune.kernels.tt_lang_two_axis_fp32_probability'
                    for row in operation['implementation']['functions']):
                if not any((owner['module'],owner['qualname'])in PARALLEL_ATTENTION_CLASSES for owner in source555_owners):continue
                matched.append(verify_parallel_attention_program(operation,rule,current_source_files=sources,
                    owners=[owner for selection in document['python_owner_selections']for owner in selection['owners']]))
        if not matched:fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual custom numerical owner has no reviewed family: '+operation['operation_id'])
        reviewed_custom.append(dict(operation_id=operation['operation_id'],
                observation_identity=identity(operation['observation']),artifact_sha256=operation['artifact']['sha256'],families=matched))
    from .native_dense_projection_family import verify_dense_projection_composition
    dense_projections=[verify_dense_projection_composition(selection['owners'],registry.get('python_owners',[]),
        current_source_files=sources)for selection in document['python_owner_selections']]
    from .native_dense_gated_mlp_family import verify_dense_gated_mlp_composition
    dense_gated_mlps=[verify_dense_gated_mlp_composition(selection['owners'],registry.get('python_owners',[]),
        reviewed_python=reviewed_python[index],census=census,reviewed_custom=reviewed_custom,
        current_source_files=sources)for index,selection in enumerate(document['python_owner_selections'])]
    from .native_scheduled_optimizer_family import verify_scheduled_optimizer_composition
    from .native_unscaled_rms_family import verify_unscaled_leaf_composition,PROGRAM as UNSCALED_GQA_PROGRAM
    unscaled_programs=[family for row in reviewed_custom for family in row['families']
        if family.get('family')==UNSCALED_GQA_PROGRAM]
    unscaled_leaves=[verify_unscaled_leaf_composition(selection['owners'],registry.get('python_owners',[]),
        current_source_files=sources,reviewed_core_programs=unscaled_programs)
        for selection in document['python_owner_selections']]
    from .native_parallel_attention_family import PROGRAM as PARALLEL_ATTENTION_PROGRAM,verify_parallel_attention_children
    parallel_programs=[family for row in reviewed_custom for family in row['families']if family.get('family')==PARALLEL_ATTENTION_PROGRAM]
    parallel_attention_children=[verify_parallel_attention_children(selection['owners'],registry.get('python_owners',[]),
        programs=parallel_programs,current_source_files=sources)for selection in document['python_owner_selections']]
    from .native_compiled_affine_child_family import (verify_compiled_affine_norm_composition,
        verify_dense_affine_literal_children)
    compiled_affine_norms=[verify_compiled_affine_norm_composition(selection['owners'],registry.get('python_owners',[]),
        current_source_files=sources)for selection in document['python_owner_selections']]
    from .native_shared_affine_parent_family import verify_shared_bf16_endpoint
    shared_endpoints=[verify_shared_bf16_endpoint(selection['owners'],registry.get('python_owners',[]),
        context=selection.get('actual_shared_affine_profile_context'),compiled_affine=compiled_affine_norms[index],
        current_source_files=sources)for index,selection in enumerate(document['python_owner_selections'])]
    from .native_dense_endpoint_family import verify_dense_endpoint_composition
    dense_endpoints=[verify_dense_endpoint_composition(selection['owners'],registry.get('python_owners',[]),
        context=selection.get('actual_dense_causal_endpoint_context'),unscaled_leaves=unscaled_leaves[index],
        current_source_files=sources,compiled_affine=compiled_affine_norms[index])if selection.get('actual_frozen_score_profile_context')is None and selection.get('actual_shared_affine_profile_context')is None else None for index,selection in enumerate(document['python_owner_selections'])]
    affine_literal_children=[verify_dense_affine_literal_children(selection,registry.get('custom_operations',[]),
        current_source_files=sources,norms=compiled_affine_norms[index])
        for index,selection in enumerate(document['python_owner_selections'])]
    from .native_parallel_affine_child_family import verify_parallel_erf_gelu_children
    parallel_gelu_children=[verify_parallel_erf_gelu_children(selection,registry.get('custom_operations',[]),
        current_source_files=sources)for selection in document['python_owner_selections']]
    from .native_source555_projection_family import verify_source555_literal_compositions
    invocation_projections=verify_source555_literal_compositions(census,registry.get('custom_operations',[]),
        owners=source555_owners,current_source_files=sources)
    if invocation_projections is not None:
        invocation_projections=dict(invocation_projections,
            actual_owner_scope='COMPLETE_CAPTURE_POST_UPDATE_OWNER_UNION',
            every_invocation_program_is_NOT_claimed_executed_in_each_snapshot=True)
    # The census spans the entire Source invocation, including later buckets.
    # Each parent still joins its own typed geometry to these verified tables.
    source555_projections=[invocation_projections for _ in document['python_owner_selections']]
    layout_pin=capture['state_layout'];result_pin=capture['source_result']
    if sha(layout_pin['path'])!=layout_pin['sha256']or sha(result_pin['path'])!=result_pin['sha256']:
        raise ValueError('Actual scheduled Source state/result metadata changed')
    from .native_mixed_clip_family import verify_mixed_clip_composition
    mixed_clips=[verify_mixed_clip_composition(selection['owners'],registry.get('python_owners',[]),
        layout=json.loads(Path(layout_pin['path']).read_text()),source_result=json.loads(Path(result_pin['path']).read_text()),
        census=census,reviewed_custom=reviewed_custom,current_source_files=sources)
        for selection in document['python_owner_selections']]
    scheduled=[verify_scheduled_optimizer_composition(selection['owners'],registry.get('python_owners',[]),
        layout=json.loads(Path(layout_pin['path']).read_text()),source_result=json.loads(Path(result_pin['path']).read_text()),
        census=census,reviewed_custom=reviewed_custom,current_source_files=sources)
        for selection in document['python_owner_selections']]
    from .native_legacy_packed_optimizer_family import verify_legacy_packed_optimizer_composition
    legacy_optimizers=[verify_legacy_packed_optimizer_composition(selection['owners'],registry.get('python_owners',[]),
        layout=json.loads(Path(layout_pin['path']).read_text()),source_result=json.loads(Path(result_pin['path']).read_text()),
        census=census,reviewed_custom=reviewed_custom,current_source_files=sources)
        for selection in document['python_owner_selections']]
    from .native_source_clip_identity_family import verify_source_clip_identity_composition
    clip_identities=[verify_source_clip_identity_composition(selection['owners'],registry.get('python_owners',[]),
        layout=json.loads(Path(layout_pin['path']).read_text()),source_result=json.loads(Path(result_pin['path']).read_text()),
        current_source_files=sources)for selection in document['python_owner_selections']]
    from .native_source_norm_family import verify_highlevel_source_norm_composition
    norms=[verify_highlevel_source_norm_composition(selection['owners'],registry.get('python_owners',[]),
        layout=json.loads(Path(layout_pin['path']).read_text()),current_source_files=sources)
        for selection in document['python_owner_selections']]
    from .native_source_projection_family import verify_source_projection_composition
    projections=[verify_source_projection_composition(selection['owners'],registry.get('python_owners',[]),
        current_source_files=sources,layout=json.loads(Path(layout_pin['path']).read_text()))
        for selection in document['python_owner_selections']]
    from .native_streamed_projection_family import verify_streamed_projection_composition
    streamed_projections=[verify_streamed_projection_composition(selection['owners'],registry.get('python_owners',[]),
        current_source_files=sources)for selection in document['python_owner_selections']]
    from .native_source_module_family import verify_source_module_composition
    from .native_dora_projection_family import verify_dora_projection_composition
    dora_projections=[verify_dora_projection_composition(selection['owners'],registry.get('python_owners',[]),
        layout=json.loads(Path(layout_pin['path']).read_text()),current_source_files=sources)
        for selection in document['python_owner_selections']]
    from .native_ia3_projection_family import verify_ia3_projection_composition
    ia3_projections=[verify_ia3_projection_composition(selection['owners'],registry.get('python_owners',[]),
        current_source_files=sources)for selection in document['python_owner_selections']]
    modules=[verify_source_module_composition(selection['owners'],registry.get('python_owners',[]),
        current_source_files=sources)for selection in document['python_owner_selections']]
    from .native_ordinal_attention_family import verify_ordinal_attention_parent_composition
    ordinal_pin=capture.get('ordinal_inputs')
    ordinal_document=({}if ordinal_pin is None else json.loads(Path(ordinal_pin['path']).read_text()))
    if ordinal_pin is not None and sha(ordinal_pin['path'])!=ordinal_pin['sha256']:
        raise ValueError('Actual original ordinal input metadata changed')
    ordinal_parents=[verify_ordinal_attention_parent_composition(selection['owners'],registry.get('python_owners',[]),
        source_result=json.loads(Path(result_pin['path']).read_text()),census=census,
        reviewed_custom=reviewed_custom,ordinal_document=ordinal_document,current_source_files=sources)
        for selection in document['python_owner_selections']]
    from .native_trainable_module_family import verify_trainable_module_composition
    trainable_modules=[verify_trainable_module_composition(selection['owners'],registry.get('python_owners',[]),
        layout=json.loads(Path(layout_pin['path']).read_text()),current_source_files=sources)
        for selection in document['python_owner_selections']]
    from .native_compact_token_row_family import verify_compact_row_composition
    compact_rows=[verify_compact_row_composition(selection['owners'],registry.get('python_owners',[]),
        layout=json.loads(Path(layout_pin['path']).read_text()),current_source_files=sources)
        for selection in document['python_owner_selections']]
    from .native_ordinal_engine_family import verify_ordinal_engine_composition
    engines=[verify_ordinal_engine_composition(selection['owners'],registry.get('python_owners',[]),
        source_result=json.loads(Path(result_pin['path']).read_text()),ordinal_document=ordinal_document,
        norms=norms[index],projections=projections[index],attention=ordinal_parents[index],
        optimizers=scheduled[index],endpoints=modules[index],reductions=reductions,
        mixed_clip=mixed_clips[index],trainable_endpoints=trainable_modules[index],current_source_files=sources)
        for index,selection in enumerate(document['python_owner_selections'])]
    from .native_streamed_default_family import verify_source555_default_composition
    source555_parents=[verify_source555_default_composition(selection['owners'],registry.get('python_owners',[]),
        source_result=json.loads(Path(result_pin['path']).read_text()),
        layout=json.loads(Path(layout_pin['path']).read_text()),
        context=selection.get('actual_default_streamed_context'),
        projections=streamed_projections[index],projection_programs=source555_projections[index],
        numerical_children=source555_children,optimizers=scheduled[index],reductions=reductions,
        clip_identity=clip_identities[index],legacy_optimizer=legacy_optimizers[index],
        current_source_files=sources)
        for index,selection in enumerate(document['python_owner_selections'])]
    from .native_scaled_rms_family import verify_scaled_norm_children
    scaled_norms=[verify_scaled_norm_children(selection['owners'],registry.get('python_owners',[]),
        current_source_files=sources)for selection in document['python_owner_selections']]
    from .native_ordinary_rms_parent import verify_ordinary_rms_parent
    ordinary_rms_parents=[verify_ordinary_rms_parent(selection['owners'],registry.get('python_owners',[]),
        context=selection.get('actual_ordinary_rms_parent_context'),
        dispatch_context=selection.get('actual_generic_dense_dispatch'),
        source_result=json.loads(Path(result_pin['path']).read_text()),
        layout=json.loads(Path(layout_pin['path']).read_text()),
        unscaled_leaves=unscaled_leaves[index],dense_projections=dense_projections[index],
        projection_programs=source555_projections[index],single_path_projections=ia3_projections[index],
        mlp_children=dense_gated_mlps[index],endpoints=dense_endpoints[index],
        scheduled_optimizer=scheduled[index],legacy_optimizer=legacy_optimizers[index],
        mixed_clip=mixed_clips[index],reductions=reductions,clip_identity=clip_identities[index],
        current_source_files=sources)
        if selection.get('actual_ordinary_rms_parent_context') is not None or any(
            owner.get('actual_ordinary_parent_member') is True for owner in selection['owners']) else None
        for index,selection in enumerate(document['python_owner_selections'])]
    from .native_compiled_affine_parent_family import verify_compiled_affine_parent,PROGRAM as AFFINE_ATTENTION_PROGRAM
    affine_programs=[family for row in reviewed_custom for family in row['families']if family.get('family')==AFFINE_ATTENTION_PROGRAM]
    affine_parents=[verify_compiled_affine_parent(selection['owners'],registry.get('python_owners',[]),
        context=selection.get('actual_compiled_affine_parent_context'),dispatch=selection.get('actual_generic_dense_dispatch'),
        source_result=json.loads(Path(result_pin['path']).read_text()),layout=json.loads(Path(layout_pin['path']).read_text()),
        norms=compiled_affine_norms[index],literals=affine_literal_children[index],projections=dense_projections[index],
        projection_programs=source555_projections[index],endpoints=dense_endpoints[index],attention_programs=affine_programs,
        scheduled_optimizer=scheduled[index],legacy_optimizer=legacy_optimizers[index],clip_identity=clip_identities[index],
        reductions=reductions,current_source_files=sources)for index,selection in enumerate(document['python_owner_selections'])]
    from .native_parallel_affine_parent_family import verify_parallel_affine_parent
    parallel_parents=[verify_parallel_affine_parent(selection['owners'],registry.get('python_owners',[]),
        context=selection.get('actual_parallel_affine_parent_context'),dispatch=selection.get('actual_generic_dense_dispatch'),
        source_result=json.loads(Path(result_pin['path']).read_text()),layout=json.loads(Path(layout_pin['path']).read_text()),
        norms=compiled_affine_norms[index],gelu=parallel_gelu_children[index],attention=parallel_attention_children[index],
        projections=dense_projections[index],projection_programs=source555_projections[index],endpoints=dense_endpoints[index],
        scheduled_optimizer=scheduled[index],legacy_optimizer=legacy_optimizers[index],clip_identity=clip_identities[index],
        reductions=reductions,current_source_files=sources)for index,selection in enumerate(document['python_owner_selections'])]
    from .native_frozen_profile_family import verify_frozen_endpoints,verify_frozen_activations,verify_frozen_profile
    frozen_programs=[family for row in reviewed_custom for family in row['families']
        if family.get('family')in(FROZEN_ATTENTION,FROZEN_WORDS,FROZEN_HEAD,FROZEN_RESIDUAL)]
    for rule in registry.get('custom_operations',[]):
        if rule.get('family')==FROZEN_HEAD and frozen_contexts:
            frozen_programs.extend(verify_frozen_head_native_images(census['source_modules'],rule,
                current_source_files=sources,parent_contexts=frozen_contexts,lineage_pin=lineage))
    frozen_endpoints=[verify_frozen_endpoints(selection['owners'],registry.get('python_owners',[]),
        context=selection.get('actual_frozen_score_profile_context'),current_source_files=sources,programs=frozen_programs)
        for selection in document['python_owner_selections']]
    frozen_activations=[verify_frozen_activations(selection['owners'],registry.get('python_owners',[]),
        context=selection.get('actual_frozen_score_profile_context'),current_source_files=sources)
        for selection in document['python_owner_selections']]
    frozen_parents=[verify_frozen_profile(selection['owners'],registry.get('python_owners',[]),
        context=selection.get('actual_frozen_score_profile_context'),source_result=json.loads(Path(result_pin['path']).read_text()),
        layout=json.loads(Path(layout_pin['path']).read_text()),plain_norms=compiled_affine_norms[index],
        projections=dense_projections[index],projection_programs=source555_projections[index],
        endpoints=frozen_endpoints[index],activations=frozen_activations[index],programs=frozen_programs,
        scheduled_optimizer=scheduled[index],legacy_optimizer=legacy_optimizers[index],
        clip_identity=clip_identities[index],current_source_files=sources,reductions=reductions)
        for index,selection in enumerate(document['python_owner_selections'])]
    from .native_shared_affine_parent_family import verify_shared_parent
    shared_programs=[family for row in reviewed_custom for family in row['families']if family.get('family')in SHARED_PROGRAM_MODULES]
    shared_parents=[verify_shared_parent(selection['owners'],registry.get('python_owners',[]),
        context=selection.get('actual_shared_affine_profile_context'),source_result=json.loads(Path(result_pin['path']).read_text()),
        layout=json.loads(Path(layout_pin['path']).read_text()),compiled_affine=compiled_affine_norms[index],
        projections=dense_projections[index],projection_programs=source555_projections[index],endpoint=shared_endpoints[index],
        programs=shared_programs,scheduled_optimizer=scheduled[index],legacy_optimizer=legacy_optimizers[index],
        clip_identity=clip_identities[index],reductions=reductions,current_source_files=sources)
        for index,selection in enumerate(document['python_owner_selections'])]
    return dict(schema='REVIEWED_GENERIC_BF16_SOURCE_OWNER_CLOSURE_V1',registry=item,
        actual_frozen_score_program_relations=frozen_programs,
        actual_frozen_score_endpoint_relations=frozen_endpoints,
        actual_frozen_score_activation_relations=frozen_activations,
        actual_frozen_score_parent_relations=frozen_parents,
        actual_observations=observed,used_program_census=document['complete_used_GenericOp_census'],
        python_owners=reviewed_python,custom_owners=reviewed_custom,
        actual_source555_projection_relations=source555_projections,actual_source555_numerical_child_relations=source555_children,actual_streamed_projection_contexts=streamed_projections,
        actual_ia3_projection_relations=ia3_projections,actual_source_dora_projection_relations=dora_projections,
        actual_ordinal_attention_parent_relations=ordinal_parents,actual_ordinal_engine_composition_relations=engines,
        actual_reduction_relations=reductions,actual_scheduled_optimizer_relations=scheduled,actual_highlevel_norm_relations=norms,diagnostic_output_scopes=diagnostic,actual_source_projection_relations=projections,actual_source_module_relations=modules,actual_trainable_module_relations=trainable_modules,
        actual_compact_token_row_relations=compact_rows,
        actual_mixed_clip_compositions=mixed_clips,
        actual_source_typed_disabled_clip_identities=clip_identities,
        actual_legacy_packed_optimizer_relations=legacy_optimizers,
        actual_source555_default_parent_relations=source555_parents,
        actual_dense_projection_relations=[row for row in dense_projections if row is not None],
        actual_dense_causal_endpoint_relations=dense_endpoints,
        actual_shared_affine_BF16_biased_endpoint_relations=shared_endpoints,
        actual_shared_affine_typed_program_relations=shared_programs,
        actual_shared_affine_parent_relations=shared_parents,
        actual_dense_gated_mlp_relations=dense_gated_mlps,
        actual_compiled_affine_norm_child_relations=compiled_affine_norms,
        derived_saved_frozen_members=derived_frozen_members,
        actual_parallel_erf_gelu_child_relations=parallel_gelu_children,
        actual_dense_affine_literal_child_relations=affine_literal_children,
        actual_unscaled_rms_gqa_leaf_relations=unscaled_leaves,
        actual_parallel_attention_child_relations=parallel_attention_children,
        actual_scaled_rms_norm_child_relations=scaled_norms,
        actual_ordinary_rms_parent_relations=ordinary_rms_parents,
        actual_compiled_affine_parent_relations=affine_parents,
        actual_parallel_affine_parent_relations=parallel_parents,
        original_SDK_literal_authority=literal['independent_numerical_evidence'],
        model_names_and_R_B_S_allowlists_used=False,Source_transport_is_independent_numerical_reference=False)


def verify_prepared_source_numerics(manifest):
    capture=manifest['compilation_capture'];lineage=capture['lineage']
    if sha(lineage['path'])!=lineage['sha256']:raise ValueError('Reviewed Source lineage changed')
    template=manifest['template']
    if sha(template['path'])!=template['sha256']:raise ValueError('Reviewed Native numerical program changed')
    return verify_source_numerical_payloads(json.loads(Path(template['path']).read_text()),
        json.loads(Path(lineage['path']).read_text()),capture_root=Path(lineage['path']).parent)

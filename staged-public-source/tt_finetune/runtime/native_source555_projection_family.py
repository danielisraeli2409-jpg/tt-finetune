"""Source555-exact BF16 no-drop projection tables and live caller relations."""
import json
from pathlib import Path

from .native_owner_families import canonical,fail,implementation_descriptor,sha
from .native_streamed_projection_family import CLASS,streamed_projection_relation
from .native_used_owner_census import artifact_programs

FAMILY='ORIGINAL_SOURCE555_TYPED_NO_DROPOUT_PROJECTION_SEQUENCE_V1'
FORWARD='tt_finetune.kernels.tt_lang_native_lora_o_path'
BACKWARD='tt_finetune.kernels.tt_lang_native_frozen_lora_backward'


def _normalized_implementation(implementation):
    """Discard only the exact qualified TTL wrapper's generated cache IDs.

    Its actual serialized output is separately compared in full below. Cache
    contents supply no numerical authority and no executable is reused here.
    """
    sdk_functions={row['qualname']for row in implementation['functions']
        if row.get('source')=='@qualified_sdk/ttl/ttl_api.py'}
    if not sdk_functions:raise ValueError('Exact SDK wrapper dependency absent; recover metadata explicitly')
    for row in implementation.get('unrepresented_closure',()):
        if(row.get('function')not in sdk_functions or row.get('name')!='cache'
                or row.get('type')!='builtins.dict'):
            raise ValueError('Unrepresented numerical factory closure')
    literals=[]
    for row in implementation.get('closure_literals',()):
        if row['function']in sdk_functions and row['name']in('cache','kernel_id'):
            if row['name']=='cache'and row['value']!={}:raise ValueError('Unexpected serialized SDK cache state')
            if row['name']=='kernel_id'and type(row['value'])is not int:raise ValueError('SDK code-cache identity changed type')
            continue
        literals.append(row)
    return dict(functions=implementation['functions'],source_files=implementation['source_files'],
        constructor_plans=implementation['constructor_plans'],closure_literals=literals)


def _ports(p,backward,accumulate):
    n,i,o,r,pr=(p[k]for k in('tokens','inputs','outputs','logical_rank','physical_rank'))
    if not backward:
        shapes=[[n,i],[o,i],[pr,i],[o,pr]]
        if p['has_bias']:shapes.append([1,o])
        shapes.extend([[n,o],[n,pr]])
    else:
        shapes=[[n,i],[n,o],[o,i],[r,i],[o,r],[n,r]]
        if accumulate:shapes.append([n,i])
        shapes.extend([[n,i],[r,i],[o,r]])
    return [dict(shape=shape,dtype='torch.bfloat16')for shape in shapes]


def _candidates(p):
    if p.get('source_caller_kind')=='DENSE_BF16_NO_DROP':
        from ..kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path
        from ..kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
        yield(False,False,build_tt_lang_native_lora_o_path(tokens=p['tokens'],hidden_features=p['inputs'],
            output_features=p['outputs'],logical_rank=p['logical_rank'],scale=p['source_scale'],
            memory_mode='all_dram',fused_bf16_epilogue=True,has_bias=p['has_bias'],
            rank_k_tiles_per_phase=p['rank_k_tiles_per_phase'],base_k_tiles_per_phase=p['base_k_tiles_per_phase']))
        for accumulate in(False,True):
            for adapter_first in(False,True):
                yield(True,accumulate,build_tt_lang_native_frozen_lora_backward(tokens=p['tokens'],
                    input_features=p['inputs'],output_features=p['outputs'],logical_rank=p['logical_rank'],
                    physical_rank=p['physical_rank'],scale=p['source_scale'],private_memory='clone',use_saved_rank=True,
                    accumulate_input_gradient=accumulate,adapter_gradient_first=adapter_first,
                    **p['actual_input_adjoint_group_options']))
        return
    from ..kernels.tt_lang_native_lora_o_path import build_tt_lang_geometry_lora_projection_forward
    from ..kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
    yield(False,False,build_tt_lang_geometry_lora_projection_forward(tokens=p['tokens'],
        input_features=p['inputs'],output_features=p['outputs'],logical_rank=p['logical_rank'],
        scale=p['source_scale'],rank_k_tiles_per_phase=p['rank_k_tiles_per_phase'],
        base_reduction_width=p['base_reduction_reference_width'],lora_active=p['active'],
        has_bias=p['has_bias'],fused_bf16_epilogue=True))
    if p['active']:
        for accumulate in(False,True):
            yield(True,accumulate,build_tt_lang_native_frozen_lora_backward(scale=p['source_scale'],
                tokens=p['tokens'],input_features=p['inputs'],output_features=p['outputs'],
                physical_rank=p['physical_rank'],logical_rank=p['logical_rank'],private_memory='clone',
                use_saved_rank=True,accumulate_input_gradient=accumulate,adapter_gradient_first=True))


def verify_source555_projection_sequence(record,rule,*,owners,current_source_files):
    if(rule.get('family')!=FAMILY or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Original typed no-drop projection source family awaits review')
    from . import native_projection_factory_metadata as renderer
    seals=rule.get('implementation_sources',{})
    if not seals or any(current_source_files.get(k)!=v for k,v in seals.items()):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Original no-drop projection generator/dependency changed')
    impl=record['implementation']
    if any(seals.get(k)!=v for k,v in impl['source_files'].items()):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Unreviewed projection closure dependency')
    modules={row['module']for row in impl['functions']}
    if not modules.intersection((FORWARD,BACKWARD)):
        raise ValueError('Not an original Source555 projection composition')
    actual_normalized=_normalized_implementation(impl)
    observation=record['observation'];item=record['artifact']
    if sha(item['path'])!=item['sha256']:raise ValueError('Actual resolved projection artifact changed')
    actual=json.loads(Path(item['path']).read_text())
    if actual.get('format_version')!=4:raise ValueError('Original projection changed artifact-v4 ownership')
    import tt_finetune
    root=Path(tt_finetune.__file__).resolve().parent
    candidates={}
    for owner in owners:
        kind=(owner.get('module'),owner.get('qualname'))
        from .native_dense_projection_family import CLASS as DENSE_CLASS,dense_projection_relation
        if kind==CLASS:projections=streamed_projection_relation(owner)['projections']
        elif kind==DENSE_CLASS:projections=[dense_projection_relation(owner)]
        else:continue
        for projection in projections:
            key=tuple((k,str(v))for k,v in projection.items())
            if key in candidates:continue
            candidates[key]=projection
    compatible=[];validated_tables={}
    for projection in candidates.values():
        for backward,accumulate,operation in _candidates(projection):
            entry=operation._tt_lang_operation_entry
            if(entry.operation_id!=record['operation_id']or entry.version_tag!=record['version_tag']):continue
            ports=_ports(projection,backward,accumulate)
            roles=list(entry.arg_roles)
            if(record['arg_roles']!=roles or observation['attributes']['arg_roles'].split(',')!=roles
                    or [p['shape']for p in observation['ports']]!=[p['shape']for p in ports]
                    or any(p['dtype']!='bf16'for p in observation['ports'])):
                raise ValueError('Actual projection ports changed their source dtype/logical contraction')
            if projection.get('source_caller_kind')=='DENSE_BF16_NO_DROP':
                source_ports=observation['ports']
                if any(type(p.get('wrapper_identity'))is not int for p in source_ports):
                    raise ValueError('Actual Dense source wrapper-role observations missing')
                inputs=[p['wrapper_identity']for p,r in zip(source_ports,roles,strict=True)if r=='in']
                outputs=[p['wrapper_identity']for p,r in zip(source_ports,roles,strict=True)if r=='out']
                if set(inputs)&set(outputs)or len(set(outputs))!=len(outputs):
                    raise ValueError('Actual Dense DPS destination is an input or another output wrapper')
            expected=implementation_descriptor(entry,root)
            if canonical(actual_normalized)!=canonical(_normalized_implementation(expected)):
                raise ValueError('Actual projection factory arithmetic/configuration closure changed')
            table_key=(canonical(_normalized_implementation(expected)),canonical(ports),tuple(roles))
            if table_key not in validated_tables:
                tables=renderer.original_factory_program_metadata(operation,ports)
                expected_artifact=dict(format_version=4,external_num_tensors=len(ports),
                    num_tensors=len(ports)+len(tables['internal_tensors']),**tables)
                # Full dictionary equality checks native scalar, matmul, transpose,
                # arrival order, physical private layout and compact child source.
                if any(actual.get(k)!=expected_artifact[k]for k in expected_artifact):
                    raise ValueError('Actual SDK projection tables differ from the unchanged original metadata builder')
                typed=[dict(shape=p['shape'],dtype='BFloat16',memory='DRAM')for p in ports]
                generic=artifact_programs(actual,typed)
                if len(generic)!=len(artifact_programs(expected_artifact,typed)):
                    raise ValueError('Projection actual GenericOp roster changed')
                validated_tables[table_key]=len(generic)
            generic_count=validated_tables[table_key]
            compatible.append(dict(family=FAMILY,source_role=projection['role'],actual_projection=projection,
                backward=backward,ordered_accumulation=accumulate,actual_GenericOp_programs=generic_count,
                actual_input_gradient_order=list(getattr(operation,'input_gradient_order',()))if backward else None,
                source_caller_kind=projection.get('source_caller_kind','ORIGINAL_STREAMED_SOURCE'),
                wrapper_distinctness_is_NOT_physical_alias_or_ownership_proof=True,
                all_literal_and_custom_program_tables_exact=True,actual_Source555_factory_and_typed_context_joined=True,
                compiler_cache_IS_NOT_numerical_authority=True,original_math_evidence_IS_NOT_Source_native_transport=True,
                actual_Source_native_fullstate_loss_CQ_lifetime_and_capacity_guards_still_required=True,
                no_model_name_R_B_S_or_graph_hash_allowlist=True,exact_peak_memory='UNKNOWN'))
            break
    if compatible:
        # Preserve the existing first-result ABI while carrying every actual
        # selected owner whose complete source/ports/program match this one
        # reused artifact. This does not assign the callback to a layer.
        return dict(compatible[0],compatible_actual_source_projection_contexts=compatible,
            source_observation_is_NOT_per_layer_callback_attestation=True)
    fail('NATIVE_OWNER_CAPABILITY_PENDING','Projection operation lacks its actual source caller/reduction context')


def verify_source555_literal_compositions(census,rules,*,owners,current_source_files):
    """Keep pure SDK sequences distinct from actually executed GenericOps.

    The existing census calls zero-Generic callback observations unused
    constructions. Some are literal SDK sequences and some may be optimized
    away; this join does not claim which survived. Full Source image ancestry,
    sealed caller semantics and per-instance real training state remain gates.
    """
    from .native_dense_projection_family import CLASS as DENSE_CLASS
    if not any((row.get('module'),row.get('qualname'))in(CLASS,DENSE_CLASS)for row in owners):return None
    selected=[rule for rule in rules if rule.get('family')==FAMILY]
    results=[]
    for origin in('used_operations','unused_construction_observations'):
        for record in census.get(origin,()):
            if not any(row.get('module')in(FORWARD,BACKWARD)for row in record['implementation']['functions']):continue
            if not selected:fail('NATIVE_OWNER_CAPABILITY_PENDING','Original no-drop projection tables await reviewed source authority')
            result=verify_source555_projection_sequence(record,selected[0],owners=owners,current_source_files=current_source_files)
            for compatible in result.get('compatible_actual_source_projection_contexts',[result]):
                compatible=dict(compatible,actual_operation_id=record['operation_id'],source_census_classification=origin,
                    zero_Generic_callbacks_are_NOT_claimed_executed_or_unexecuted=True,
                    source_observation_is_NOT_per_layer_callback_attestation=True)
                results.append(compatible)
    if not results:fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual streamed caller has no preserved projection callback metadata')
    return dict(schema='REVIEWED_SOURCE555_NO_DROPOUT_LITERAL_PROJECTION_COMPOSITIONS_V1',operations=results,
        literal_constructor_join_is_NOT_independent_new_numerical_or_execution_evidence=True,
        actual_Source_image_ancestry_and_final_fullstate_and_resource_guards_still_required=True,
        no_model_name_R_B_S_or_graph_hash_allowlist=True)

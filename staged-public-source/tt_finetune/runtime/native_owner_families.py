"""BF16 Native owner-family admission: implementation, not checkpoint geometry.

The Source SDK's actual resolved artifacts supply operand metadata. Qualified
generator source and its existing validation remain the geometric authority;
no R/B/S table, model name, full-model FP32 or reduced-storage mode is added.
Independent owner mathematics, Source/native transport and physical guards
remain distinct authorities.
"""
from contextlib import contextmanager
from dataclasses import fields,is_dataclass,replace
from functools import lru_cache
import hashlib
import inspect
import json
import math
import os
import struct
from pathlib import Path

DESCRIPTORS='ACTUAL_RESOLVED_SOURCE_CUSTOM_OWNER_DESCRIPTORS_V1'
FAMILIES='REVIEWED_SOURCE_NUMERICAL_OWNER_FAMILIES_V1'


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def identity(value):return hashlib.sha256(canonical(value)).hexdigest()
def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def pin(path):return dict(path=str(Path(path).absolute()),sha256=sha(path))
def fail(status,detail):
    from .native_public_admission import NativeAdmissionError
    raise NativeAdmissionError(status,detail)


def _metadata(value):
    if value is None or type(value)in(str,bool,int):return value
    if type(value)is float:
        if math.isfinite(value):return value
        return dict(ieee754_binary64=struct.pack('>d',value).hex())
    if type(value).__module__=='torch'and type(value).__qualname__=='dtype':
        return dict(torch_dtype=str(value)) # dtype identity only; never tensor data
    if type(value).__module__=='torch'and type(value).__qualname__ in ('layout','memory_format'):
        return {type(value).__qualname__:str(value)}
    if isinstance(value,(list,tuple)):return [_metadata(x)for x in value]
    if isinstance(value,dict)and all(isinstance(k,str)for k in value):return {k:_metadata(v)for k,v in value.items()}
    if is_dataclass(value)and not isinstance(value,type):
        return dict(type=type(value).__module__+'.'+type(value).__qualname__,
                    fields={item.name:_metadata(getattr(value,item.name))for item in fields(value)})
    # Never stringify/serialize tensor values, mutable module state or objects.
    raise TypeError('Non-metadata object in a kernel constructor plan')


def implementation_descriptor(entry,package_root):
    package_root=Path(package_root).resolve(strict=True)
    todo=[entry.impl];seen=set();sources={};plans={};functions=[];literals=[];unrepresented=[]
    while todo:
        fn=todo.pop()
        if id(fn)in seen:continue
        if len(seen)>=64:raise ValueError('Numerical implementation wrapper chain exceeded its bounded inspection')
        seen.add(id(fn))
        if not inspect.isfunction(fn):continue
        path=inspect.getsourcefile(fn)
        if path is not None:
            actual=Path(path).resolve(strict=True)
            from .native_sdk_owner_dependencies import source_dependency_name
            relative=source_dependency_name(actual,package_root)
            if relative is not None:
                sources[relative]=sha(actual)
                functions.append(dict(module=fn.__module__,qualname=fn.__qualname__,source=relative,
                    function_source_sha256=hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()))
            else:
                unrepresented.append(dict(function=fn.__qualname__,name='external_callable_source',
                    type=fn.__module__+'.'+fn.__qualname__))
        wrapped=getattr(fn,'__wrapped__',None)
        if inspect.isfunction(wrapped):todo.append(wrapped)
        for name,cell in zip(fn.__code__.co_freevars,fn.__closure__ or ()):
            try:value=cell.cell_contents
            except ValueError:continue
            if inspect.isfunction(value):todo.append(value)
            elif is_dataclass(value)and not isinstance(value,type):
                from .native_legacy_packed_optimizer_family import source_adamw_bundle_metadata
                adamw_bundle=source_adamw_bundle_metadata(value)
                if adamw_bundle is not None:
                    plans[identity(adamw_bundle)]=adamw_bundle
                    continue
                try:
                    document=_metadata(value)
                    # Invokes only the existing constructor's metadata checks;
                    # no new accepted geometry or mathematical formula.
                    replace(value)
                except(TypeError,ValueError,AttributeError,AssertionError):
                    unrepresented.append(dict(function=fn.__qualname__,name=name,type=type(value).__module__+'.'+type(value).__qualname__))
                    continue
                cls=type(value);file=inspect.getsourcefile(cls)
                if file is None:continue
                actual=Path(file).resolve(strict=True)
                if not actual.is_relative_to(package_root):continue
                document.update(source=str(actual.relative_to(package_root)),source_sha256=sha(actual),
                    existing_constructor_validation_passed=True)
                plans[identity(document)]=document
            else:
                try:encoded=_metadata(value)
                except TypeError:
                    unrepresented.append(dict(function=fn.__qualname__,name=name,type=type(value).__module__+'.'+type(value).__qualname__))
                    continue
                literals.append(dict(function=fn.__qualname__,name=name,value=encoded))
    if not sources or not functions:
        fail('NATIVE_OWNER_IMPLEMENTATION_PENDING','Used custom operation has no sealed library implementation')
    functions.sort(key=lambda row:(row['module'],row['qualname'],row['source']))
    return dict(functions=functions,source_files=sources,constructor_plans=[plans[k]for k in sorted(plans)],
                closure_literals=sorted(literals,key=lambda row:(row['function'],row['name'])),
                unrepresented_closure=unrepresented)


def resolved_descriptor_inventory(directory,*,package_root,lookup):
    """Read real SDK dumps only; never call resolve/compile or open a device."""
    records=[]
    for path in sorted(Path(directory).glob('*.json')):
        operation=path.stem;entry=lookup(operation);artifact=json.loads(path.read_text())
        if entry.operation_id!=operation:raise ValueError('SDK dump/registry identity differs')
        metadata=artifact.get('operand_metadata')
        if not isinstance(metadata,dict)or not metadata.get('shapes')or len(metadata['shapes'])!=len(metadata.get('dtypes',())):
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Resolved artifact omitted complete typed operand metadata')
        if any(any(type(v)is not int or v<=0 for v in shape)for shape in metadata['shapes']):
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Resolved artifact has an unrepresented physical operand shape')
        records.append(dict(operation_id=operation,version_tag=entry.version_tag,arg_roles=list(entry.arg_roles),
            implementation=implementation_descriptor(entry,package_root),artifact=pin(path),
            operand_metadata=metadata,artifact_format=artifact.get('format_version')))
    return dict(schema=DESCRIPTORS,operations=records,
        shapes_are_parameters_not_an_approved_geometry_table=True,
        descriptor_export_is_NOT_numerical_acceptance=True)


@contextmanager
def source_descriptor_export(directory):
    """Use the SDK's existing artifact export during ordinary cold preparation.

    A fresh Source worker is required; an already-populated compiler cache is
    recorded as incomplete, never guessed into an attestation. Native steady
    training does not enter this scope.
    """
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    from tt_torch import tt_lang
    previous=os.environ.get('TT_LANG_ARTIFACT_DUMP_DIR')
    initial_cache_nonempty=bool(tt_lang._RESOLVED_ARTIFACT_CACHE)
    os.environ['TT_LANG_ARTIFACT_DUMP_DIR']=str(directory)
    receipt=dict(directory=str(directory),initial_compiler_descriptor_cache_empty=not initial_cache_nonempty)
    try:yield receipt
    finally:
        if previous is None:os.environ.pop('TT_LANG_ARTIFACT_DUMP_DIR',None)
        else:os.environ['TT_LANG_ARTIFACT_DUMP_DIR']=previous
        # The SDK dump filename is operation_id, while the actual cache key
        # also includes typed geometry. Detect an overwritten export rather
        # than silently lose an additional operand variant.
        with tt_lang._RESOLVED_ARTIFACT_CACHE_LOCK:
            cached=list(tt_lang._RESOLVED_ARTIFACT_CACHE.values())
        dumped=[path.read_bytes()for path in directory.glob('*.json')]
        cache_words=sorted(hashlib.sha256(value).hexdigest()for value in cached)
        dump_words=sorted(hashlib.sha256(value).hexdigest()for value in dumped)
        receipt.update(actual_resolved_cache_entries=len(cached),actual_exported_artifacts=len(dumped),
            cache_and_export_artifact_multisets_exact=cache_words==dump_words,
            complete_fresh_worker_export=not initial_cache_nonempty and cache_words==dump_words,
            cached_XLA_images_without_resolver_callbacks_are_NOT_covered=True)


def verify_custom_owner_families(document,rules,*,current_source_files):
    """Match reviewed generators/variants, not geometry-dependent IDs/hashes.

    Rule semantic_plan_fields pins meaningful algorithm switches. Remaining
    plan fields are parameterized only under an explicit reviewed constructor
    proof, with the exact constructor source and valid actual instance.
    """
    receipt=document.get('export_receipt',{})
    if (document.get('schema')!=DESCRIPTORS
            or not(receipt.get('complete_fresh_worker_export')is True
                or receipt.get('complete_used_Source_program_census_verified')is True)):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Complete actual fresh-worker resolved owner descriptors missing')
    accepted=[]
    for record in document['operations']:
        impl=record['implementation'];matches=[]
        for rule in rules:
            if rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER':continue
            if (not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                    or rule.get('Source_transport_is_independent_numerical_reference')is not False):continue
            if (record['arg_roles']!=rule.get('arg_roles')or record['operand_metadata']['dtypes']not in rule.get('operand_dtype_variants',[])):continue
            if not any((fn['module'],fn['qualname'],fn['function_source_sha256'])==(
                rule.get('module'),rule.get('qualname'),rule.get('function_source_sha256'))for fn in impl['functions']):continue
            seals=rule.get('implementation_sources',{})
            if (not seals or impl['source_files']!=seals
                    or any(current_source_files.get(name)!=value for name,value in seals.items())):continue
            functions=[{key:row[key]for key in('module','qualname','source','function_source_sha256')}for row in impl['functions']]
            if functions!=rule.get('function_identities'):continue
            if impl.get('unrepresented_closure'):continue
            semantic=rule.get('semantic_closure_fields',[])
            actual={(item['function'],item['name']):item['value']for item in impl.get('closure_literals',[])}
            if any(actual.get((item['function'],item['name']))!=item['value']for item in semantic):continue
            fixed={(item['function'],item['name'])for item in semantic}
            identity_only={tuple(item)for item in rule.get('reviewed_non_numerical_identity_fields',[])}
            if set(actual)!=fixed|identity_only:continue
            valid=True
            required=rule.get('required_constructor_types',{})
            actual_types={}
            for plan in impl['constructor_plans']:actual_types[plan['type']]=actual_types.get(plan['type'],0)+1
            if actual_types!=required:continue
            for plan in impl['constructor_plans']:
                variants=[item for item in rule.get('constructor_domains',[])if item['type']==plan['type']]
                found=False
                for variant in variants:
                    if (variant.get('source_sha256')!=plan['source_sha256']or not plan.get('existing_constructor_validation_passed')):continue
                    semantic=variant.get('semantic_plan_fields',{})
                    if any(plan['fields'].get(name)!=value for name,value in semantic.items()):continue
                    parameterized=set(variant.get('constructor_validated_parameter_fields',()))
                    if set(plan['fields'])!=set(semantic)|parameterized:continue
                    found=True;break
                if not found:valid=False;break
            if valid and(bool(impl['constructor_plans'])or rule.get('no_constructor_plan_needed')is True and not required):matches.append(rule['id'])
        if not matches:fail('NATIVE_OWNER_CAPABILITY_PENDING','Unreviewed custom numerical generator/variant: '+record['operation_id'])
        accepted.append(dict(actual_operation_id=record['operation_id'],actual_version_tag=record['version_tag'],
            matched_owner_families=sorted(matches),artifact=record['artifact'],operand_metadata=record['operand_metadata']))
    return dict(schema=FAMILIES,accepted_actual_operations=accepted,
        geometry_parameterization_NOT_a_model_or_size_allowlist=True,
        independent_OriginalTT_FULL_claimed=False)


def verify_python_owner_families(document,rules,*,current_source_files):
    """Fixed class/semantic-variant matching after authority resource checking.

    Rules are reviewed numerical-owner records, not arbitrary predicates. The
    outer admission reader still hash-checks their independent evidence. An
    observed ABI string or a Source/native transport receipt supplies no rule.
    """
    if (document.get('schema')!='ACTUAL_SOURCE_PYTHON_NUMERICAL_IMPLEMENTATIONS_V1'
            or not isinstance(document.get('owners'),list)or not document['owners']):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual selected Python numerical owners missing')
    accepted=[]
    for owner in document['owners']:
        from .native_passive_norm_state import dependent_compiled_norm_state
        dependent=dependent_compiled_norm_state(owner,document,rules,
            current_source_files=current_source_files,verify_parent=verify_python_owner_families)
        if dependent is not None:
            accepted.append(dependent)
            continue
        matches=[]
        for rule in rules:
            if (rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
                    or not rule.get('independent_numerical_evidence')
                    or not rule.get('parameterized_source_proof')
                    or rule.get('Source_transport_is_independent_numerical_reference')is not False):continue
            if (not isinstance(owner.get('implementation_mro'),list)
                    or not owner['implementation_mro']):continue
            if any(owner.get(k)!=rule.get(k)for k in('module','qualname','class_source_sha256','implementation_mro')):continue
            if rule.get('family')in('ORIGINAL_SOURCE560_FROZEN_SCORE_DENSE_PROFILE_COMPOSITION_V1',
                    'ORIGINAL_SOURCE288_322_FROZEN_ADJACENT_AND_ELECTED_HEAD_V1',
                    'ORIGINAL_SOURCE560_COMPILED_FORWARD_AUTODIFF_BF16_UNARY_V1'):
                from .native_frozen_profile_family import selector as frozen_profile_selector
                if not frozen_profile_selector(owner,rule):continue
            elif rule.get('family')in('ORIGINAL_SOURCE557_BF16_ELECTED_SHARED_BIASED_ENDPOINT_V1','ORIGINAL_SOURCE228_557_SHARED_AFFINE_PARENT_AND_BF16_ELECTED_HEAD_V1'):
                from .native_shared_affine_parent_family import shared_affine_selector_matches
                if not shared_affine_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_SOURCE232_PARALLEL_AFFINE_DENSE_PARENT_V1':
                from .native_parallel_affine_parent_family import parallel_parent_selector_matches
                if not parallel_parent_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_SOURCE311_337_TYPED_PARALLEL_ATTENTION_OWNER_V1':
                from .native_parallel_attention_family import parallel_attention_selector_matches
                if not parallel_attention_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_SOURCE552_SEQUENTIAL_AFFINE_DENSE_PARENT_V1':
                from .native_compiled_affine_parent_family import affine_parent_selector_matches
                if not affine_parent_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_ORDINARY_FROZEN_BF16_UNSCALED_RMS_DENSE_PARENT_V1':
                from .native_ordinary_rms_parent import ordinary_rms_parent_selector_matches
                if not ordinary_rms_parent_selector_matches(owner,rule):continue
            elif rule.get('family')in('ORIGINAL_SOURCE552_COMPILED_AFFINE_NORM_TYPED_CHILD_V1','ORIGINAL_SOURCE547_PARALLEL_COMPLETED_AFFINE_NORM_CHILD_V1',
                    'ORIGINAL_SOURCE560_FROZEN_SCORE_DECODER_AFFINE_NORM_CHILD_V1',
                    'ORIGINAL_SOURCE228_SHARED_CALLER_SOURCE552_AFFINE_NORM_CHILD_V1'):
                from .native_compiled_affine_child_family import compiled_affine_selector_matches
                if not compiled_affine_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_SOURCE555_DENSE_SWIGLU_WRAPPER_COMPOSITION_V1':
                from .native_dense_gated_mlp_family import dense_gated_mlp_selector_matches
                if not dense_gated_mlp_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_SOURCE226_BRANCH_ROUNDED_MATRIX_RMS_CHILD_V1':
                from .native_scaled_rms_family import scaled_selector_matches
                if not scaled_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_BF16_UNSCALED_FUSED_RMS_LITERAL_VJP_AND_PROMOTED_GQA_LEAVES_V1':
                from .native_unscaled_rms_family import unscaled_leaf_selector_matches
                if not unscaled_leaf_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_ORDINAL_AFFINE_TRAINING_SOURCE_COMPOSITION_V1':
                from .native_ordinal_engine_family import ordinal_engine_selector_matches
                if not ordinal_engine_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_SOURCE555_STREAMED_DEFAULT_PARENT_COMPOSITION_V1':
                from .native_streamed_default_family import streamed_default_selector_matches
                if not streamed_default_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_TYPED_DORA_SOURCE_PROJECTION_AND_VJP_V1':
                from .native_dora_projection_family import dora_projection_selector_matches
                if not dora_projection_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_FROZEN_BF16_DENSE_CAUSAL_ENDPOINT_COMPOSITION_V1':
                from .native_dense_endpoint_family import dense_endpoint_selector_matches
                if not dense_endpoint_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_SOURCE555_DENSE_BF16_NO_DROPOUT_PROJECTION_COMPOSITION_V1':
                from .native_dense_projection_family import dense_projection_selector_matches
                if not dense_projection_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_COMPILED_TT_STREAMED_NO_DROPOUT_PROJECTION_COMPOSITION_V1':
                from .native_streamed_projection_family import streamed_projection_selector_matches
                if not streamed_projection_selector_matches(owner,rule):continue
            elif rule.get('family')in('ORIGINAL_COMPILED_CONV1D_F32_LORA_COEFFICIENT_PROJECTION_V1',
                    'ORIGINAL_COMPILED_CONV1D_F32_LORA_TRAINABLE_BIAS_VJP_V1'):
                from .native_source_projection_family import source_projection_selector_matches
                if not source_projection_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_BF16_COMPACT_APPENDED_TOKEN_ROWS_V1':
                from .native_compact_token_row_family import compact_row_selector_matches
                if not compact_row_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_BF16_TRAINABLE_EMBEDDING_AND_RMS_HEAD_V1':
                from .native_trainable_module_family import trainable_module_selector_matches
                if not trainable_module_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_FROZEN_BF16_MODULE_PREFIX_AND_MIXED_HEAD_V1':
                from .native_source_module_family import source_module_selector_matches
                if not source_module_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_HIGHLEVEL_SOURCE_LAYERNORM_AND_JOINT_VJP_V1':
                from .native_source_norm_family import source_norm_selector_matches
                if not source_norm_selector_matches(owner,rule):continue
            elif rule.get('family')=='ORIGINAL_ORDINAL_FP32_ATTENTION_PARENT_COMPOSITION_V1':
                from .native_ordinal_attention_family import ordinal_attention_selector_matches
                if not ordinal_attention_selector_matches(owner,rule):continue
            elif rule.get('family')in('ORIGINAL_SOURCE_IA3_BF16_LINEAR_FP32_SCALE_COMPOSITION_V1',
                    'ORIGINAL_SOURCE_FROZEN_BF16_LINEAR_PROJECTION_COMPOSITION_V1'):
                from .native_ia3_projection_family import ia3_selector_matches
                if not ia3_selector_matches(owner,rule):continue
            elif rule.get('family')=='SOURCE_EXACT_MOMENT_FX_SCHEDULED_ADAMW_COMPOSITION_V1':
                from .native_fx_optimizer_family import fx_optimizer_selector_matches
                if not fx_optimizer_selector_matches(owner,rule):continue
            elif rule.get('family')=='SOURCE_TYPED_GROUPED_SCHEDULED_ADAMW_COMPOSITION_V1':
                from .native_grouped_optimizer_family import grouped_optimizer_selector_matches
                if not grouped_optimizer_selector_matches(owner,rule):continue
            elif any(owner.get(k)!=rule.get(k)for k in('role','selector')):continue
            if any(current_source_files.get(base['source'])!=base['source_sha256']
                    for base in owner.get('implementation_mro',())):continue
            if (owner['source']!=rule.get('source')or owner['source_sha256']!=rule.get('source_sha256')
                    or current_source_files.get(owner['source'])!=owner['source_sha256']):continue
            # A generic replay class can execute distinct observed programs.
            # Class/precision alone is never their numerical authority.
            if (owner.get('actual_expression')is not None
                    and rule.get('family')not in('ORIGINAL_COMPILED_CONV1D_F32_LORA_COEFFICIENT_PROJECTION_V1',
                        'ORIGINAL_TYPED_DORA_SOURCE_PROJECTION_AND_VJP_V1',
                        'ORIGINAL_COMPILED_CONV1D_F32_LORA_TRAINABLE_BIAS_VJP_V1',
                        'ORIGINAL_SOURCE_IA3_BF16_LINEAR_FP32_SCALE_COMPOSITION_V1',
                        'ORIGINAL_SOURCE_FROZEN_BF16_LINEAR_PROJECTION_COMPOSITION_V1',
                        'ORIGINAL_FROZEN_BF16_MODULE_PREFIX_AND_MIXED_HEAD_V1',
                        'ORIGINAL_BF16_TRAINABLE_EMBEDDING_AND_RMS_HEAD_V1',
                        'ORIGINAL_BF16_COMPACT_APPENDED_TOKEN_ROWS_V1')):
                signature=owner.get('parameterized_expression_signature')
                if signature is None or signature!=rule.get('parameterized_expression_signature'):continue
            if (owner.get('actual_caller_graph')is not None
                    and rule.get('family')!='ORIGINAL_BF16_UNSCALED_FUSED_RMS_LITERAL_VJP_AND_PROMOTED_GQA_LEAVES_V1'):
                # The caller-family relation is deliberately separate from
                # class approval; preserve unknown callers until reviewed.
                if owner.get('caller_family_signature')!=rule.get('caller_family_signature')or not rule.get('caller_family_signature'):continue
            matches.append(rule['id'])
        if not matches:fail('NATIVE_OWNER_CAPABILITY_PENDING','Unreviewed actual numerical owner: '+owner['module']+'.'+owner['qualname'])
        accepted.append(dict(actual_owner=owner,matched_owner_families=sorted(matches)))
    return dict(schema='REVIEWED_SOURCE_PYTHON_NUMERICAL_OWNERS_V1',owners=accepted,
        geometry_is_parameterized_under_actual_source_constructor=True,independent_OriginalTT_FULL_claimed=False)


def source_python_owner_descriptors(executor,*,package_root,execution_context=None):
    """Actual selected implementation objects; no tensor values or device reads."""
    root=Path(package_root).resolve(strict=True);records=[]
    from .native_scaled_rms_family import source_scaled_rms_observations
    scaled_context,actual_scaled_norms=source_scaled_rms_observations(executor,execution_context=execution_context)
    from .native_ordinary_rms_parent import source_ordinary_rms_parent,ordinary_parent_members
    ordinary_context=source_ordinary_rms_parent(executor,execution_context=execution_context)
    ordinary_members=ordinary_parent_members(executor)if ordinary_context is not None else set()
    from .native_compiled_affine_parent_family import source_compiled_affine_parent,affine_parent_members
    affine_parent_context=source_compiled_affine_parent(executor,execution_context=execution_context)
    affine_members=affine_parent_members(executor)if affine_parent_context is not None else set()
    from .native_parallel_affine_parent_family import source_parallel_affine_parent,parallel_parent_members
    parallel_parent_context=source_parallel_affine_parent(executor,execution_context=execution_context)
    parallel_members=parallel_parent_members(executor)if parallel_parent_context is not None else set()
    from .native_dense_projection_family import dense_projection_contexts,dense_projection_metadata
    actual_dense_contexts=dense_projection_contexts(executor)
    from .native_shared_affine_parent_family import source_shared_affine_context,shared_affine_members
    shared_context=source_shared_affine_context(executor,execution_context=execution_context)
    actual_shared_members=shared_affine_members(executor)if shared_context is not None else set()
    from .native_frozen_profile_family import source_frozen_profile_context,frozen_members,member_metadata
    frozen_context=source_frozen_profile_context(executor,execution_context=execution_context)
    actual_frozen_members=frozen_members(executor)if frozen_context is not None else set()
    from .native_dense_gated_mlp_family import (dense_gated_mlp_metadata,
        dense_residual_metadata,dense_projection_binding_contexts)
    actual_mlp_projection_contexts=dense_projection_binding_contexts(executor)
    from .native_compiled_affine_child_family import compiled_affine_contexts,source_compiled_affine_metadata
    actual_compiled_affine_contexts=compiled_affine_contexts(executor)
    from .native_dense_endpoint_family import source_dense_endpoint_affine_contexts
    endpoint_affine_contexts=source_dense_endpoint_affine_contexts(executor)
    if set(endpoint_affine_contexts)&set(actual_compiled_affine_contexts):
        raise ValueError('One private norm owner cannot claim both decoder and endpoint caller context')
    actual_compiled_affine_contexts.update(endpoint_affine_contexts)
    def add(role,value,*,selector=None,source_consumer=None):
        if value is None:return
        cls=type(value);base=_python_class_descriptor(cls,str(root))
        if base is None:return
        semantics=dict(selector or {})
        precision={name:str(getattr(value,name))for name in('input_dtype','output_dtype','state_dtype')
            if getattr(value,name,None)is not None}
        affine=getattr(value,'affine_metadata',None)
        if isinstance(affine,dict):precision['affine']={name:str(metadata[1])for name,metadata in affine.items()}
        if precision:semantics['actual_precision']=precision
        if hasattr(value,'trainable_local'):
            semantics.update(trainable_affine=list(value.trainable_local),
                owned_BF16_literal_statistics=getattr(value,'owned_bf16_algorithm',None)is not None,
                original_source_compiler_private_statistics=getattr(value,'compiler_statistics_ownership',None)is not None)
        observation=getattr(value,'observation',None)
        expression=getattr(observation,'expression',None)
        if expression is not None:
            semantics['actual_source_root_dtypes']=[str(dtype)for dtype in expression.root_dtypes]
            semantics['actual_stochastic_runtime_port_roles']=[name for name,_ in getattr(observation,'runtime_ports',())]
        if hasattr(value,'source_dora_parameter_name'):
            semantics['actual_original_DoRA_magnitude_owned']=value.source_dora_parameter_name is not None
        projection=getattr(value,'projection',None)
        if projection is not None:
            semantics['actual_adapter_operands']={name:getattr(projection,name,None)is not None
                for name in('lora_a','lora_b','ia3_scale','dora_magnitude','lora_dropout_source_module')}
        row=dict(role=role,**base,selector=semantics)
        if id(value)in actual_shared_members:
            row['actual_shared_affine_parent_member']=True
            row['actual_shared_affine_profile_identity']=identity(shared_context)
        if id(value)in actual_frozen_members:
            observed_frozen=member_metadata(value,frozen_context)
            if observed_frozen is not None:row['actual_frozen_profile_member']=observed_frozen
        if id(value)in ordinary_members:row['actual_ordinary_parent_member']=True
        if id(value)in affine_members:row['actual_compiled_affine_parent_member']=True
        if id(value)in parallel_members:row['actual_parallel_affine_parent_member']=True
        from .native_dora_projection_family import source_dora_projection_metadata
        dora_metadata=source_dora_projection_metadata(value)
        if dora_metadata is not None:row['actual_source_dora_projection']=dora_metadata
        if projection is not None:
            from .native_source_projection_family import source_projection_scalar_metadata
            scale_metadata=source_projection_scalar_metadata(value)
            if scale_metadata is not None:row['actual_source_projection_scale']=scale_metadata
        shape=getattr(value,'shape',None)
        if (shape is not None and type(shape).__module__=='tt_finetune.runtime.packed_state'
                and type(shape).__qualname__=='ResidentModelShape'):
            row['actual_resident_shape']=_metadata(shape)
            if hasattr(value,'active_lora_roles'):
                row['actual_active_lora_roles']=_metadata(value.active_lora_roles)
            state=getattr(value,'state',None)
            if state is not None:
                row['actual_state_operand_metadata']={group:{name:dict(shape=list(tensor.shape),dtype=str(tensor.dtype))
                    for name,tensor in getattr(state,group,{}).items()if tensor is not None}
                    for group in('frozen','trainable')}
        if role=='gradient_processing'and hasattr(value,'maximum'):
            semantics['clipping_enabled']=value.maximum is not None
            row['actual_clipping_maximum']=value.maximum
            row['actual_live_clip_provenance']=_metadata(value.provenance())
        if expression is None:expression=getattr(value,'expression',None)
        if expression is not None and hasattr(expression,'forward_nodes'):
            row['actual_expression']=_metadata(expression.provenance())
            if (frozen_context is not None and id(value)in actual_frozen_members
                    and type(expression).__module__=='tt_finetune.runtime.dense_compiled_forward_autodiff_expression'
                    and type(expression).__qualname__=='DenseCompiledForwardAutodiffExpression'):
                # Unary activation tapes have no module parameter root_shapes.
                # Keep their complete actual ordered typed DAG, not invented
                # module-input/parameter metadata.
                row['parameterized_expression_signature']=dict(
                    schema='ACTUAL_FROZEN_UNARY_FORWARD_AUTODIFF_DAG_V1',
                    provenance=_metadata(expression.provenance()))
            else:row['parameterized_expression_signature']=_expression_signature(expression)
        caller=getattr(value,'caller',None)
        if caller is not None and hasattr(caller,'forward_nodes')and hasattr(caller,'backward_nodes'):
            row['actual_caller_graph']=_metadata(caller.provenance())
            row['caller_family_signature']=None # fixed caller-family relation still required
        if any(base['module']=='tt_finetune.runtime.dense_trainable_layer_norm'
                and base['qualname']=='SourceTTTrainableLayerNormBinding'
                for base in row.get('implementation_mro',())):
            row['actual_source_norm']=_metadata(value.provenance())
            row['actual_source_norm_affine_shapes']={name:list(metadata[0])
                for name,metadata in value.affine_metadata.items()}
        if (role=='optimizer'and cls.__module__=='tt_finetune.runtime.scheduled_packed_adamw'
                and cls.__qualname__=='ScheduledPackedAdamW'):
            packed=value.packed
            row['actual_scheduled_optimizer']=dict(schema='ACTUAL_SOURCE_SCHEDULED_OPTIMIZER_OWNER_V1',
                state_dtype=str(value.state_dtype),hyperparameters=_metadata(value.hyperparameters),
                multipliers=_metadata(value.multipliers),parameter_order=list(packed.norm_parameter_order),
                regions=[_metadata(vars(region))for region in packed.regions],
                trainable_shape=list(packed.trainable_pages.shape),
                packed_owner=_python_class_descriptor(type(packed),str(root)))
            if hasattr(value,'_native_fx_source_exact_receipt'):
                row['actual_scheduled_optimizer']['actual_source_exact_fx']=_metadata(value._native_fx_source_exact_receipt)
            if value.execution_policy is not None and hasattr(value,'actual_optimizer_groups'):
                row['actual_scheduled_optimizer']['actual_grouped_execution']=dict(
                    schema='ACTUAL_SOURCE_SCHEDULED_LOGICAL_GROUPS_V1',groups=_metadata(value.actual_optimizer_groups),
                    pack_granularity=_metadata(value.actual_optimizer_pack_granularity))
        from .native_source_module_family import source_module_composition_metadata
        composition=source_module_composition_metadata(value)
        if composition is not None:row['actual_source_module_composition']=_metadata(composition)
        from .native_trainable_module_family import source_module_parameter_metadata
        parameter_binding=source_module_parameter_metadata(value)
        if parameter_binding is not None:row['actual_source_parameter_bindings']=_metadata(parameter_binding)
        if observation is not None and getattr(observation,'source_literal_contracts',()):
            row['actual_source_literal_contracts']=_metadata(observation.source_literal_contracts)
        from .native_compact_token_row_family import actual_row_edges_metadata
        compact_edges=actual_row_edges_metadata(value)
        if compact_edges is not None:row['actual_compact_token_row_edges']=_metadata(compact_edges)
        from .native_legacy_packed_optimizer_family import legacy_packed_optimizer_metadata
        legacy=legacy_packed_optimizer_metadata(value)
        if legacy is not None:row['actual_source_packed_update']=legacy
        dense_projection=dense_projection_metadata(value,actual_dense_contexts.get(id(value)))
        if dense_projection is not None:row['actual_dense_projection']=_metadata(dense_projection)
        from .native_unscaled_rms_family import source_unscaled_math_metadata
        unscaled=source_unscaled_math_metadata(value,consumer=source_consumer)
        if unscaled is not None:row['actual_unscaled_source_math']=_metadata(unscaled)
        from .native_parallel_attention_family import source_parallel_attention_metadata
        parallel=source_parallel_attention_metadata(value,consumer=source_consumer)
        if parallel is not None:row['actual_parallel_attention']=_metadata(parallel)
        from .native_dense_endpoint_family import source_dense_endpoint_metadata
        endpoint=source_dense_endpoint_metadata(value,affine_contexts=actual_compiled_affine_contexts)
        if endpoint is not None:row['actual_dense_causal_endpoint']=_metadata(endpoint)
        if endpoint is not None or unscaled is not None:row['actual_python_wrapper_identity']=id(value)
        mlp_metadata=dense_gated_mlp_metadata(value)
        if mlp_metadata is not None:row['actual_dense_gated_mlp']=_metadata(mlp_metadata)
        residual_metadata=dense_residual_metadata(value)
        if residual_metadata is not None:row['actual_dense_residual']=_metadata(residual_metadata)
        mlp_binding=actual_mlp_projection_contexts.get(id(value))
        if mlp_binding is not None:row['actual_dense_gated_projection_binding']=_metadata(mlp_binding)
        affine_metadata=source_compiled_affine_metadata(value,actual_compiled_affine_contexts.get(id(value)))
        if affine_metadata is not None:row['actual_compiled_affine_norm']=_metadata(affine_metadata)
        if id(value)in actual_scaled_norms:
            row['actual_scaled_rms_norm']=_metadata(actual_scaled_norms[id(value)])
        records.append(row)
    engine=executor.engine;update=engine.update_engine
    add('training_composition',engine,selector=dict(numerical_contract=getattr(engine,'numerical_contract',None),
        centered_norm_contract=getattr(engine,'centered_norm_contract',None)))
    clip=getattr(update,'clip_owner',None)
    clip_selector=dict(contract=getattr(clip,'contract',None))
    lanes=getattr(getattr(clip,'lanes',None),'lanes',None)
    if lanes is not None:clip_selector['actual_lane_dtypes']=[str(lane.trainable_pages.dtype)for lane in lanes]
    add('gradient_processing',clip,selector=clip_selector)
    scheduled=getattr(update,'_scheduled_optimizer',None)
    def optimizer_selector(owner):
        from .native_frontend_fx import receipt
        frontend=receipt()
        policy=getattr(owner,'execution_policy',None)
        return dict(contract=owner.contract,state_dtype=str(owner.state_dtype),
            execution_policy=None if policy is None else _metadata(policy),
            actual_TT_frontend_FX_requested=bool(frontend and frontend['requested']))
    if isinstance(scheduled,tuple):
        for owner in scheduled:add('optimizer',owner,selector=optimizer_selector(owner))
    elif scheduled is not None:add('optimizer',scheduled,selector=optimizer_selector(scheduled))
    else:add('optimizer',update,selector=dict(source_typed_state_policy=getattr(update,'_source_typed_state_policy',None)))
    add('training_replay',getattr(engine,'_streamed_compiled_replay_owner',None),selector=dict(
        contract=getattr(getattr(engine,'_streamed_compiled_replay_owner',None),'contract',None),
        layerwise_local_replay=getattr(getattr(engine,'_streamed_compiled_replay_owner',None),'layerwise_local_replay',None),
        compact_reported_forward=getattr(getattr(engine,'_streamed_compiled_replay_owner',None),'compact_reported_forward',None)))
    dense_replay=getattr(engine,'compiled_replay_owner',None)
    if dense_replay is not None and dense_replay is not getattr(engine,'_streamed_compiled_replay_owner',None):
        add('training_replay',dense_replay,selector=dict(numerical_contract=getattr(engine,'numerical_contract',None),
            norm_execution_contract=getattr(dense_replay,'norm_execution_contract',None),
            compiled_backward_recompute=getattr(engine,'compiled_backward_recompute',False)))
    if shared_context is not None:add('shared_affine_runtime',engine.shared_affine_profile,selector=dict(contract=engine.shared_affine_profile.selection.provenance()['contract']))
    add('input_output_composition',executor.edges)
    if scaled_context is not None:
        add('normalization.final',engine.scaled_rms_profile.final_owner)
    if ordinary_context is not None or affine_parent_context is not None or parallel_parent_context is not None or frozen_context is not None or shared_context is not None:add('training_chain',engine.chain)
    visited=set()
    def numerical_children(role,value):
        if value is None or id(value)in visited:return
        visited.add(id(value))
        if isinstance(value,dict):
            for child in value.values():numerical_children(role,child)
            return
        add(role,value)
        # Actual dispatched child owners only. Never recursively walk model
        # state, tensors, destination buffers, caches or arbitrary __dict__.
        for name in('inputs','outputs','input_edges','output_edges','norm','head','owner','replay'):
            child=getattr(value,name,None)
            if ((frozen_context is not None or shared_context is not None)and name=='norm'and child is not None
                    and(type(child).__module__,type(child).__qualname__)==('tt_finetune.runtime.dense_state','DenseNormState')):
                # Immutable norm metadata, already bound by its actual owner.
                continue
            if child is not None:numerical_children(role+'.'+name,child)
        for name in('lookups','norms','dropouts','projections','norm_owners'):
            children=getattr(value,name,None)
            if isinstance(children,dict):
                for child in children.values():numerical_children(role+'.'+name,child)
        for name in('native_norm_owners','dropout_owners'):
            children=getattr(value,name,None)
            if isinstance(children,tuple):
                for child in children:numerical_children(role+'.'+name,child)
    for name in('inputs','outputs','input_edges','output_edges','norm','head','final_norm','head_owner','input_owner','output_owner'):
        numerical_children('input_output.'+name,getattr(executor.edges,name,None))
    if frozen_context is not None:
        output=getattr(executor.edges,'output_edges',executor.edges)
        for value in getattr(output,'head_owners',{}).values():numerical_children('input_output.head_owners',value)
        for value in getattr(executor.edges,'bindings',{}).values():add('input_output.adjacent_handoff',value)
    if shared_context is not None:
        biased=getattr(executor.edges,'output_edges',executor.edges)
        numerical_children('input_output.shared_affine_base',biased.base)
    final_norms=getattr(executor.edges,'norm_owners',None)
    if isinstance(final_norms,dict):
        for norm in final_norms.values():numerical_children('input_output.norm_owners',norm)
    layers=getattr(getattr(engine,'chain',None),'layers',())
    for layer in layers:
        add('decoder_composition',layer,selector=dict(numerical_contract=getattr(layer,'numerical_contract',None)))
        for name in('attention','compiled_attention','eager_attention','logical_head_attention','gated_mlp','ordinary_mlp','mlp_activation_contract'):
            if name in('gated_mlp','ordinary_mlp')or(name=='eager_attention'and(affine_parent_context is not None or frozen_context is not None or shared_context is not None)):numerical_children(name,getattr(layer,name,None))
            else:add(name,getattr(layer,name,None),source_consumer=layer)
        if shared_context is not None:add('shared_interleaved_position',layer.eager_attention.position)
        if frozen_context is not None and getattr(layer,'mlp_activation_contract',None)is not None:
            add('activation_expression',layer.mlp_activation_contract.expression)
        for projection in(getattr(layer,'projections',{})or{}).values():
            numerical_children('projection',projection)
        norms=getattr(layer,'native_norms',{})or{}
        values=norms.values()if isinstance(norms,dict)else norms
        for norm in values:
            if isinstance(norm,tuple):norm=norm[-1]
            add('normalization',norm)
    # Count/order stays provenance; family acceptance reuses implementation
    # descriptors across repeated layers without a layer-count allowlist.
    from .native_streamed_default_family import source_default_streamed_context
    default_context=source_default_streamed_context(executor,execution_context=execution_context)
    from .native_dense_dispatch_context import source_generic_dense_dispatch_context
    dense_context=source_generic_dense_dispatch_context(executor,package_root=root,execution_context=execution_context)
    from .native_dense_endpoint_family import source_dense_endpoint_context
    endpoint_context=source_dense_endpoint_context(executor,execution_context=execution_context)
    return dict(schema='ACTUAL_SOURCE_PYTHON_NUMERICAL_IMPLEMENTATIONS_V1',owners=records,
        **(dict(actual_scaled_rms_profile_context=scaled_context)if scaled_context is not None else{}),
        **(dict(actual_ordinary_rms_parent_context=ordinary_context)if ordinary_context is not None else{}),
        **(dict(actual_frozen_score_profile_context=frozen_context)if frozen_context is not None else{}),
        **(dict(actual_compiled_affine_parent_context=affine_parent_context)if affine_parent_context is not None else{}),
        **(dict(actual_parallel_affine_parent_context=parallel_parent_context)if parallel_parent_context is not None else{}),
        **(dict(actual_dense_causal_endpoint_context=endpoint_context)if endpoint_context is not None else{}),
        **(dict(actual_generic_dense_dispatch=dense_context)if dense_context is not None else{}),
        **(dict(actual_shared_affine_profile_context=shared_context)if shared_context is not None else{}),
        **(dict(actual_default_streamed_context=default_context)if default_context is not None else{}),
        parameter_values_or_gradients_read=False,descriptor_is_NOT_independent_numerical_acceptance=True)


def _expression_signature(expression):
    """Actual operation/edge/order/precision semantics, with view dimensions
    separated as validated geometry. Scalar arithmetic/reduction flags stay
    literal until a concrete reviewed scalar-domain rule is implemented.
    """
    views={'aten.view.default','aten._unsafe_view.default','aten.reshape.default'}
    shapes={index:tuple(shape)for index,shape in enumerate(expression.root_shapes)}
    nodes=[]
    for phase,values in(('forward',expression.forward_nodes),('backward',expression.backward_nodes)):
        for node in values:
            args=_metadata(node.args)
            if node.operator in views:
                if (len(node.args)!=2 or node.args[0][0]!='tensor'
                        or math.prod(shapes[node.args[0][1]])!=math.prod(node.shape)):
                    raise ValueError('Observed view no longer preserves its actual tensor extent')
                args[1]=dict(actual_view_target_rank=len(node.shape),actual_extent_relation_verified=True)
            shapes[node.index]=tuple(node.shape)
            nodes.append(dict(phase=phase,index=node.index,operator=node.operator,args=args,
                kwargs=_metadata(node.kwargs),dtype=str(node.dtype),rank=len(node.shape)))
    gradient_roles=[(expression.root_names.index(name),index)for name,index in expression.gradient_indices]
    return dict(schema='SOURCE_OBSERVED_EXPRESSION_ORDER_PRECISION_V1',root_ranks=[len(shape)for shape in expression.root_shapes],
        root_dtypes=[str(dtype)for dtype in expression.root_dtypes],
        runtime_root_indices=[expression.root_names.index(name)for name in getattr(expression,'runtime_input_names',())],
        nodes=nodes,output_index=expression.output_index,gradient_roots=gradient_roles,
        saved_indices=list(expression.saved_indices),source_adjoint_contract=_metadata(expression.source_adjoint_contract),
        arbitrary_shape_or_scalar_math_changes_NOT_approved=True)


@lru_cache(maxsize=256)
def _python_class_descriptor(cls,root):
    """Metadata strings only; the enclosing compiler rechecks full Source seal."""
    try:file=inspect.getsourcefile(cls)
    except TypeError:return None
    if file is None:return None
    path=Path(file).resolve(strict=True);root=Path(root)
    if not path.is_relative_to(root):return None
    implementation_mro=[]
    for base in cls.__mro__:
        if base is object:continue
        try:base_file=inspect.getsourcefile(base)
        except TypeError:continue
        if base_file is None:continue
        base_path=Path(base_file).resolve(strict=True)
        if not base_path.is_relative_to(root):continue
        implementation_mro.append(dict(module=base.__module__,qualname=base.__qualname__,
            source=str(base_path.relative_to(root)),source_sha256=sha(base_path),
            class_source_sha256=hashlib.sha256(inspect.getsource(base).encode()).hexdigest()))
    return dict(module=cls.__module__,qualname=cls.__qualname__,source=str(path.relative_to(root)),
        source_sha256=sha(path),class_source_sha256=hashlib.sha256(inspect.getsource(cls).encode()).hexdigest(),
        implementation_mro=implementation_mro)


def verify_source_numerical_payloads(program,lineage,*,capture_root):
    # Historical qualification-tool import; ordinary execution uses the compiler.
    from .native_compiler_ir import verify_source_numerical_payloads as verify
    return verify(program,lineage,capture_root=capture_root)


def source_typed_clip_relations(result,layout):
    """The existing source-typed clip's arbitrary-shape logical-order domain."""
    audit=result['execution']['resident']['packing_audit'];clip=audit.get('dense_gradient_norm_contract',{})
    allowed={'SOURCE_BF16_LOGICAL_PARAMETER_ORDER_L2_CLIP_V1':'torch.bfloat16',
             'SOURCE_FP32_LOGICAL_PARAMETER_ORDER_L2_CLIP_V1':'torch.float32'}
    dtype=allowed.get(clip.get('reduction_contract'))
    if dtype is None or layout.get('state_dtype')!=dtype or clip.get('state_dtype')!=dtype:
        fail('NATIVE_OWNER_CAPABILITY_PENDING','This is not the reviewed homogeneous source-typed clip family')
    if (clip.get('exact_logical_parameter_norm_then_stacked_norm')is not True
            or clip.get('raw_word_publication_preserves_physical_padding')is not True):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Clipping changed its original reduction/publication grammar')
    maximum=clip.get('maximum')
    if maximum is not None and(type(maximum)not in(int,float)or not math.isfinite(maximum)or maximum<=0):
        raise ValueError('Invalid source clipping maximum')
    if clip.get('disabled_is_raw_passthrough')is not(maximum is None):raise ValueError('Disabled source clip is not a raw passthrough')
    shape=layout['physical_optimizer_shape']
    if len(shape)!=2 or shape[1]!=32 or type(shape[0])is not int or shape[0]<=0 or shape[0]%96:
        raise ValueError('Incomplete original tiled p/m/v planes')
    capacity=shape[0]//96;names={};intervals=[]
    for index,region in enumerate(layout['regions']):
        logical=region['logical_shape'];physical=region['physical_shape'];start=region['page_offset'];count=region['page_count']
        if (len(logical)!=2 or len(physical)!=2 or any(type(x)is not int or x<=0 for x in logical+physical)
                or any(x%32 for x in physical)or any(a>b for a,b in zip(logical,physical))
                or type(start)is not int or start<0 or type(count)is not int or count!=math.prod(physical)//1024
                or start+count>capacity):raise ValueError('Source parameter region escaped its actual typed arena')
        intervals.append((start,start+count));name=region['parameter_name']
        if name is None:continue
        if name in names:raise ValueError('Repeated canonical source parameter')
        parameter_shape=region.get('parameter_shape',logical)
        if any(type(x)is not int or x<=0 for x in parameter_shape)or math.prod(parameter_shape)!=math.prod(logical):
            raise ValueError('Logical original parameter shape changed')
        names[name]=(index,list(parameter_shape))
    if any(a[1]>b[0]for a,b in zip(sorted(intervals),sorted(intervals)[1:])):raise ValueError('Source parameter regions overlap')
    order=clip['source_parameter_order'];shapes=clip['logical_gradient_shapes']
    if not names or len(order)!=len(names)or len(set(order))!=len(order)or set(order)!=set(names):raise ValueError('Source clip/parameter roster is not bijective')
    if shapes!=[names[name][1]for name in order]:raise ValueError('Original logical reduction shapes changed')
    if audit.get('global_norm_parameter_order')!=order or audit.get('global_norm_scalar_order')!=[names[name][0]for name in order]:
        raise ValueError('Original logical norm order/physical scalar permutation changed')
    module=audit.get('dense_trainable_module_edges')
    if module is not None and module['roster']['source_global_parameter_order']!=order:raise ValueError('Original module parameter enumeration changed')
    return dict(contract=clip['reduction_contract'],state_dtype=dtype,actual_parameter_count=len(names),
        original_shape_order_and_region_bijection_verified=True,complete_typed_planes_and_nonoverlap_verified=True,
        R_B_S_model_size_are_NOT_admission_bounds=True,
        actual_allocator_CQ_ownership_and_full_physical_state_gates_still_required=True)


def source_mixed_clip_relations(result,layout):
    """Original typed-lane/scalar-order relations, without reading tensor words."""
    from .native_typed_state_layout import SerializedMixedLaneTerminalLayout
    manifest=layout['source_typed_optimizer_lanes']
    SerializedMixedLaneTerminalLayout(manifest) # existing complete region/dtype/SHA validation
    audit=result['execution']['resident']['packing_audit'];clip=audit['dense_gradient_norm_contract']
    observed=audit['dense_source_clip_scalar_order']
    if (clip.get('contract')!='SOURCE_ORDERED_MIXED_PRECISION_LOGICAL_CLIP_V1'
            or observed.get('contract')!='ACTUAL_SOURCE_CLIP_SCALAR_NORM_ORDER_V1'
            or clip.get('scalar_norm_stack_uses_original_pytorch_type_promotion')is not True
            or clip.get('separate_physical_arenas')is not True):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Mixed clipping changed its original precision/promotion grammar')
    dtypes=[lane['dtype']for lane in manifest['lanes']]
    if (set(dtypes)!={'torch.bfloat16','torch.float32'}or len(dtypes)!=2
            or clip.get('original_dtypes')!=dtypes):raise ValueError('Mixed clipping lost distinct original typed arenas')
    source=manifest['source_global_parameter_order'];order=clip['source_norm_parameter_order']
    if (clip['source_parameter_order']!=source or observed['source_parameter_order']!=source
            or len(order)!=len(set(order))or set(order)!=set(source)
            or observed['source_norm_parameter_order']!=order
            or audit['global_norm_parameter_order']!=order or audit['global_norm_scalar_order']!=order):
        raise ValueError('Mixed clipping changed original parameter/scalar norm enumeration')
    actual={name:lane['dtype']for lane in manifest['lanes']for name in lane['parameter_names']}
    if observed['source_parameter_dtypes']!=actual:raise ValueError('Original mixed source parameter precision changed')
    maximum=clip.get('maximum')
    if maximum is not None and(type(maximum)not in(int,float)or not math.isfinite(maximum)or maximum<=0):
        raise ValueError('Invalid mixed-source clipping maximum')
    if audit.get('dense_typed_optimizer_lanes')!=manifest:raise ValueError('Observed mixed physical lanes differ from terminal layout')
    module=audit.get('dense_trainable_module_edges')
    if module is not None and module['roster']['source_global_parameter_order']!=source:
        raise ValueError('Original module parameter enumeration changed')
    return dict(contract=clip['contract'],actual_parameter_count=len(source),actual_lane_dtypes=dtypes,
        original_scalar_order_and_typed_region_bijection_verified=True,
        R_B_S_model_size_are_NOT_admission_bounds=True,
        OriginalTT_independent_numerics_and_actual_physical_word_guards_still_separate=True)

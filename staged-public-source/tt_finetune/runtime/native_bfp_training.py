"""Explicit whole-training BFP qualification seam, not production admission.

The original SDK frontend and descriptor layouts remain the only quantization
and packing authorities. This module constructs no numerical tensor/packer.
"""
from copy import deepcopy
import json
import os

ENV='TT_FINETUNE_NATIVE_BFP_TRAINING_CANDIDATE'
CONTRACT='EXPLICIT_SOURCE_TYPED_FROZEN_BFP_TRAINING_CANDIDATE_V1'


def requested_candidate(args,*,profile):
    """Serialize main's deliberately enabled experiment into the Source job."""
    from .native_public_admission import preparation_capability
    mode=getattr(args,'memory_mode','auto')
    reviewed=(preparation_capability('storage.'+mode)if mode in('bf8_frozen','bf4_frozen')or getattr(args,'weight_dtype_overrides',None)is not None else False)
    if os.environ.get(ENV)!='1'and not reviewed:return None
    if not reviewed and profile.get('allow_integration_candidates')is not True:
        raise ValueError('BFP training experiment requires the existing explicit integration admission')
    mode=getattr(args,'memory_mode','auto')
    overrides=getattr(args,'weight_dtype_overrides',None)
    # TrainingArguments currently exposes memory_mode; compiler expert config
    # can also supply its existing explicit per-weight policy.
    if mode not in('bf8_frozen','bf4_frozen')and overrides is None:
        raise ValueError('BFP training candidate needs an actual requested reduced storage policy')
    return dict(contract=CONTRACT,memory_mode=mode,weight_dtype_overrides=deepcopy(overrides),
        original_source_frontend=True,original_reduced_loader_compile_options=True,
        BF16_equivalence_claimed=False,production_admission=False,
        numerical_or_physical_acceptance=False)


def bind_source_candidate(config,request):
    value=request.get('experimental_frozen_storage_candidate')
    if value is None:return False
    mode=getattr(config,'memory_mode','auto');overrides=getattr(config,'weight_dtype_overrides',None)
    if (value.get('contract')!=CONTRACT or value.get('memory_mode')!=mode
            or value.get('weight_dtype_overrides')!=overrides
            or value.get('original_source_frontend')is not True
            or value.get('original_reduced_loader_compile_options')is not True
            or value.get('production_admission')is not False
            or value.get('numerical_or_physical_acceptance')is not False
            or value.get('BF16_equivalence_claimed')is not False
            or mode not in('bf8_frozen','bf4_frozen')and overrides is None):
        raise ValueError('BFP Source request changed its actual explicit storage contract')
    config._tt_source_frozen_storage_candidate=True
    config._tt_native_trainable_module_candidate=True
    return True


def admitted_storage_policy(config,policy):
    """A flag/shape cannot substitute for the actual unchanged semantic roster."""
    from .native_frozen_storage_plan import SourceFrozenStoragePlan,source_frozen_storage_plan
    if (getattr(config,'_tt_source_frozen_storage_candidate',False)is not True
            or not isinstance(policy,SourceFrozenStoragePlan)or not policy.reduced):return False
    policy.validate()
    expected=source_frozen_storage_plan(policy.model,memory_mode=getattr(config,'memory_mode','auto'),
        weight_dtype_overrides=getattr(config,'weight_dtype_overrides',None))
    return policy.document==expected.document and policy.overrides==expected.overrides


def source_profile(model,config):
    from .native_frozen_storage_plan import original_reduced_source_compile_options
    policy=getattr(model,'_tt_source_frozen_storage_plan',None)
    if not admitted_storage_policy(config,policy):
        raise ValueError('Whole Source BFP capture did not select its actual frozen parameter owners')
    return dict(contract=CONTRACT,policy=policy.document,
        compiler_options=original_reduced_source_compile_options(),
        actual_source_module_owner='OriginalTTSourceStorageModuleOwner',
        parameter_marker_and_storage_annotation_inside_original_frontend=True,
        source_original_frozen_backing_retained=True,
        retained_BF16_HOST_bytes=sum(value.numel()*value.element_size()for value in policy.eligible.values()),
        HOST_bytes_are_NOT_claimed_device_DRAM=True,
        device_BFP_input_descriptors_and_actual_allocator_observation_REQUIRED=True,
        Source5_is_NOT_independent_OriginalTT_or_full_Native_acceptance=True,
        production_admission=False,numerical_or_physical_acceptance=False)


def source_layout_evidence(source_directory,modules):
    """Follow live original parameter → HOST bytes → actual SDK BFP layout.

    This is a read-only qualification report, not an initializer exemption,
    allocator estimate, numerical comparison or quantization implementation.
    """
    from pathlib import Path
    import hashlib,math
    from .native_input_tape import digest
    root=Path(source_directory)
    frozen=json.loads((root/'FROZEN_PARAMETERS.json').read_text())
    rows=frozen.get('source_storage_annotated_matrices',[])
    if not rows:raise ValueError('BFP Source omitted its actual live unchanged matrix witnesses')
    lineage=json.loads((root/'LINEAGE.json').read_text())
    metadata={}
    for row in modules:
        if digest(row['metadata']['path'])!=row['metadata']['sha256']:
            raise ValueError('BFP Source original descriptor metadata changed')
        metadata[row['image']['binary_id']]=json.loads(Path(row['metadata']['path']).read_text())
    layouts={}
    for event in lineage['events']:
        if event['kind']!='getLayout':continue
        key=event['layout_wrapper_global_id']
        if key in layouts and any(layouts[key][name]!=event[name]for name in('binary_id','program','input_port')):
            raise ValueError('BFP original layout identity changed its exact binary/program/port')
        layouts[key]=event
    result=[]
    with (root/'binaries/HOST_BOUNDARY_WORDS.bin').open('rb')as words:
        for parameter in rows:
            if parameter.get('grants_new_initializer_or_device_alias_admission')is not False:
                raise ValueError('BFP source matrix witness incorrectly grants physical/admission credit')
            expected={'bfp_bf8':'BFP_BFloat8','bfp_bf4':'BFP_BFloat4'}[parameter['requested_storage_format']]
            matches=[]
            for event in lineage['events']:
                if (event['kind']not in('create_borrowed_host','create_owned_host')
                        or event.get('host_source_pointer_PROVENANCE_ONLY')!=parameter['host_source_pointer_PROVENANCE_ONLY']):continue
                payload=event['host_payloads'][0]
                if any(payload.get(key)!=parameter.get(key)for key in('shape','stride','bytes','itemsize','data_type_enum')):continue
                words.seek(payload['offset']);checksum=hashlib.sha256();remaining=payload['bytes']
                while remaining:
                    chunk=words.read(min(1048576,remaining))
                    if not chunk:raise ValueError('BFP original HOST parameter payload is truncated')
                    checksum.update(chunk);remaining-=len(chunk)
                if checksum.hexdigest()!=parameter['sha256']:
                    raise ValueError('BFP Source initializer differs from its actual unchanged Parameter words')
                for converted in lineage['events']:
                    if converted['kind']!='toLayout'or converted['inputs']!=event['outputs']:continue
                    layout=layouts[converted['layout_wrapper_global_id']]
                    port=layout['input_port']
                    consumers=[item for item in lineage['events']if item['kind']=='submit'
                        and item['binary_id']==layout['binary_id']and item['program']==layout['program']
                        and len(item['inputs'])>port and item['inputs'][port]in converted['outputs']]
                    if not consumers:continue
                    descriptor=metadata[layout['binary_id']]['programs'][layout['program']]['inputs'][layout['input_port']]['desc']
                    memory=descriptor['layout']['memory_desc']
                    if (memory['data_type']!=expected or memory['storage_type']!='Device'
                            or memory['tile_shape']!=dict(y=32,x=32)):continue
                    shape=descriptor['shape']
                    tiles=math.prod(shape[:-2])*((shape[-2]+31)//32)*((shape[-1]+31)//32)
                    matches.append(dict(creator_call=event['call_id'],conversion_call=converted['call_id'],
                        binary_id=layout['binary_id'],program=layout['program'],input_port=layout['input_port'],
                        actual_consumer_calls=[item['call_id']for item in consumers],
                        actual_descriptor=descriptor,packed_tile_payload_bytes=tiles*(1088 if expected=='BFP_BFloat8' else 576),
                        packed_payload_is_NOT_actual_allocator_reservation=True))
            if not matches:raise ValueError('Actual reduced SDK input layout not proved for frozen Source Parameter: '+parameter['name'])
            result.append(dict(name=parameter['name'],source_parameter_sha256=parameter['sha256'],
                source_HOST_bytes=parameter['bytes'],storage_format=expected,layout_conversions=matches))
    return dict(contract='LIVE_SOURCE_PARAMETER_BYTES_TO_LITERAL_SDK_BFP_INPUT_LAYOUT_V1',parameters=result,
        source_matrix_initializer_allowlist_extended=False,HOST_packing_or_dequantized_BF16_substitution=False,
        actual_peak_DRAM_or_physical_ownership_acceptance=False)

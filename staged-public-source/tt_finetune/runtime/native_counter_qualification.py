"""Cold qualification/cache of actual fixed-scalar counter specializations.

Only original captured Binary images execute. HOST changes exact integer DATA
at one already observed unit-slice port; no optimizer arithmetic is recreated.
The existing archived qualified components remain the first-choice fast path.
"""
from __future__ import annotations
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from types import SimpleNamespace
import uuid

CONTRACT='SOURCE_STATIC_SCALAR_COUNTER_COMPONENT_V2'
CACHE='ACTUAL_SOURCE_SCALAR_QUALIFICATION_CACHE_V1'
REVIEW='SOURCE_STATIC_SCALAR_COUNTER_REBIND_SIGNED_WORD_REVIEW_PASS'
_SCALAR_OPERATIONS=frozenset(('GetDeviceOp','LoadCachedOp','NamedFullOp','FullOp',
    'ToLayoutOp','DeallocateOp','SliceOp','EltwiseBinaryOp','ReshapeOp',
    'EltwiseBinaryCompositeOp','EltwiseUnaryOp','RepeatOp'))


def _sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def _pin(path):return dict(path=str(Path(path).resolve(strict=True)),sha256=_sha(path))


def _check(item):
    if _sha(item['path'])!=item['sha256']:raise ValueError('Actual Source counter artifact changed: '+item['path'])


def _canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def _save(path,value):
    with Path(path).open('x')as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def _validate_scalar_operations(document):
    """Only the original scalar spelling and immutable constant caches.

    Unknown/CPU/stateful execution must acquire a distinct qualification
    contract rather than inheriting the unit-slice counter proof. The original
    archived fast paths do not call this new cold-discovery validator.
    """
    for program in document['programs']:
        for operation in program['operations']:
            kind=operation['type_type'];body=operation['type']
            if kind not in _SCALAR_OPERATIONS:
                raise ValueError('Source scalar counter has an unqualified side-effect/operation: '+kind)
            if kind=='LoadCachedOp'and body.get('inputs'):
                raise ValueError('Source scalar constant cache cannot depend on dynamic inputs')
            if kind=='DeallocateOp'and body.get('force',False):
                raise ValueError('Source scalar counter cannot force-retire an input owner')


def unit_slice_counter(document, index):
    """Read the reusable slot of the original typed scalar program."""
    program = document['programs'][index]
    if (len(program['inputs']) != 1
            or program['inputs'][0]['desc']['layout']['memory_desc']['data_type'] != 'Float32'
            or len(program['inputs'][0]['desc']['shape']) != 1
            or len(program['outputs']) != 2
            or any(port['desc']['shape'] != [32,32]
                   or port['desc']['layout']['memory_desc']['data_type'] != 'Float32'
                   for port in program['outputs'])):
        return None
    slices = [op['type'] for op in program['operations'] if op['type_type'] == 'SliceOp']
    if len(slices) != 1 or slices[0].get('params_type') != 'SliceStaticOpParams' or slices[0].get('step') != [1]:
        return None
    begin, = slices[0]['params']['begins']
    end, = slices[0]['params']['ends']
    if type(begin) is not int or end != begin + 1:
        raise ValueError('Actual scalar counter is not one unit slice')
    _validate_scalar_operations(document)
    return begin


def discover_source_counter(plan,metadata):
    """Use actual Source events/payload ancestry, never hyperparameter guesses."""
    from .native_compiler_ir import read,strip
    images={row['binary_id']:row for row in plan['binaries']}
    _check(plan['original_capture']);_check(plan['source'])
    observation=read(plan['original_capture']['path'])
    first=min(row['next_call']for row in observation['markers']if row['label']=='step1_micro0_input_prepare_begin')
    producer={root:event for event in plan['events']for root in event['outputs']}
    rows=[];canonical=None;creator=None;adapter=None
    for event in plan['events'][:first]:
        if event['kind']!='submit'or len(event['inputs'])!=1 or len(event['outputs'])!=2:continue
        image=images[event['binary_id']];_check(image);item=metadata[image['sha256']];_check(item)
        document=read(item['path']);program=document['programs'][event['program']]
        begin=unit_slice_counter(document,event['program'])
        if begin is None:continue
        normalized=strip(document,normalize_slice=True)
        if canonical is None:canonical=normalized
        if normalized!=canonical:raise ValueError('Source scalar specializations differ beyond one unit counter slice')
        converted=producer[event['inputs'][0]]
        if converted['kind']!='toLayout'or len(converted['inputs'])!=1:raise ValueError('Source counter lost actual typed conversion ancestry')
        host=producer[converted['inputs'][0]]
        if(host['kind']!='create_borrowed_host'or len(host['shape'])!=1 or host['stride']!=[1]
                or host['itemsize']!=4 or host['data_type_enum']!=0 or host['shape']!=program['inputs'][0]['desc']['shape']):
            raise ValueError('Source scalar counter requires its actual FP32 vector owner')
        if creator is None:creator,adapter=host,converted
        if creator!=host or adapter!=converted:raise ValueError('Source scalar schedule has multiple counter vector owners')
        rows.append(dict(step=begin+1,binary=image,program=event['program'],slice_index=begin,
                         metadata=item,counter_cell=event['inputs'][0],output_cells=event['outputs']))
    if len(rows)<2 or len({row['slice_index']for row in rows})!=len(rows):
        raise ValueError('Counter qualification needs at least two independently observed unit-slice variants')
    rows.sort(key=lambda row:row['slice_index'])
    payload,=creator['host_payloads']
    count,=creator['shape']
    if not 2<=count<=1048576 or payload['bytes']!=count*4:
        raise ValueError('Source scalar diagnostic counter vector has an unrepresented physical extent')
    with Path(plan['HOST_boundary_word_file']).open('rb')as stream:
        stream.seek(payload['offset']);raw=stream.read(payload['bytes'])
    vector=struct.unpack('<'+str(count)+'f',raw)
    source_request=read(plan['source']['path'])
    producer_sha=source_request.get('package_sources',{}).get('package:tt_finetune/runtime/resident_training_ops.py')
    return counter_definition(rows,canonical,vector,creator,adapter['retain_option'],
                              producer_sha=producer_sha,origin=plan['source'])


def counter_definition(rows, canonical, vector, creator, retain_option, *, producer_sha, origin):
    """Build the existing scalar component from verified inputs and programs."""
    if len(rows)<2 or len({row['slice_index']for row in rows})!=len(rows):
        raise ValueError('Counter qualification needs at least two unit-slice variants')
    rows=sorted(rows,key=lambda row:row['slice_index'])
    count=len(vector)
    if not 2<=count<=1048576 or any(value!=i for i,value in enumerate(vector)):
        raise ValueError('Scalar counter vector is not its literal original integer range')
    if any(row['slice_index']<0 or row['slice_index']>=count for row in rows):raise ValueError('Source scalar slice exceeds original vector')
    # 23 exact-data comparisons retain the established47104-word component
    # scale. These are explicitly NOT23 captured model-training variants.
    probes=[dict(counter=i,reference_variant=(i-1)%len(rows))for i in range(1,24)]
    if not isinstance(producer_sha,str)or len(producer_sha)!=64:
        raise ValueError('Source scalar qualification requires its actual producer source identity')
    return dict(schema=CONTRACT,original_schedule_variants=rows,reusable_variant=rows[0],
        reusable_counter_slot=rows[0]['slice_index'],original_HOST_counter_creator=creator,
        HOST_counter_vector=list(vector),counter_shape=[count],counter_dtype='Float32',
        original_toLayout_retain_option=retain_option,
        all_observed_metadata_programs_identical_except_unit_counter_slice=True,
        observed_variant_count=len(rows),counter_probes=probes,
        normalized_source_semantics_sha256=hashlib.sha256(_canonical(canonical)).hexdigest(),
        original_source_request=origin,
        source_contract=dict(actual_source_scalar_producer_sha256=producer_sha,counter_shape=[count],counter_dtype='Float32',
            original_toLayout_retain_option=retain_option,
            numerical_semantics_sha256=hashlib.sha256(_canonical(canonical)).hexdigest()),
        first_step_special_fused_contract_remains_bootstrap=True,numerical_images_modified=False,
        CPU_scalar_pow_divide_sqrt_or_training_reference_NOT_used=True,
        exact_executed_image_required=True,production_or_whole_training_acceptance=False)


def qualification_identity(definition,*,runtime,sdk):
    return dict(schema=CACHE,actual_reusable_binary_sha256=definition['reusable_variant']['binary']['sha256'],
        normalized_source_semantics_sha256=definition['normalized_source_semantics_sha256'],
        source_contract=definition['source_contract'],runtime=runtime,SDK=sdk)


def review_signed_output(result,word_path,definition):
    if(result.get('status')!='SOURCE_STATIC_SCALAR_COUNTER_REBIND_SIGNED_WORD_PASS'
            or any(result.get(key)is not True for key in('device_closed','negative_wrong_counter_detected',
                'separate_reference_candidate_Binary_private_caches','all_HOST_backings_retained_until_close'))
            or any(result.get(key)is not False for key in('trace_replay','numerical_images_modified','CPU_scalar_arithmetic_or_training_reference'))):
        raise ValueError('Source scalar counter component did not complete its exact owner/negative gates')
    records=result.get('records',[]);probes=definition['counter_probes']
    if len(records)!=len(probes)or len(probes)!=23:raise ValueError('Incomplete actual counter component observations')
    offset=count=0
    with Path(word_path).open('rb')as stream:
        for row,probe in zip(records,probes,strict=True):
            if(row.get('exact')is not True or row.get('counter')!=probe['counter']
                    or row.get('optimizer_step')!=probe['counter']+1 or row.get('reference_variant')!=probe['reference_variant']
                    or len(row.get('records',[]))!=2):raise ValueError('Source scalar component counter/order differs')
            for port,item in enumerate(row['records']):
                if item!=dict(port=port,reference_offset=offset,candidate_offset=offset+4096,bytes=4096):
                    raise ValueError('Source scalar component word extent differs')
                stream.seek(offset);left=stream.read(4096);right=stream.read(4096)
                if len(left)!=4096 or left!=right or any(value&0x7f800000==0x7f800000 for value in struct.unpack('<1024I',right)):
                    raise ValueError('Source scalar component signed words differ or are nonfinite')
                offset+=8192;count+=1024
        if stream.tell()!=Path(word_path).stat().st_size or count!=result.get('compared_Float32_signed_words') or count!=47104:
            raise ValueError('Source scalar component has missing/undeclared terminal words')
    return dict(status=REVIEW,compared_Float32_signed_words=count,zero_sign_bits_preserved=True,
        full_two_output_32_by_32_tiles_compared=True,actual_native_programs_unchanged=True,
        negative_wrong_counter_detected=True,observed_original_variant_count=len(definition['original_schedule_variants']),
        actual_counter_data_probes=[row['counter']for row in records],
        original_captured_training_variant_count_is_NOT_probe_count=True,
        whole_training_FULL_unbounded_or_clean_performance_acceptance=False)


def validate_resource(identity,*,expected_key,captured_images):
    _check(identity);path=Path(identity['path']);manifest=json.loads(path.read_text())
    if(manifest.get('schema')!='tt-native-qualified-counter-component-resource-v1'
            or manifest.get('cold_source_counter_identity')!=expected_key):
        raise ValueError('Qualified Source scalar cache identity differs')
    root=path.parent
    for name,item in manifest['files'].items():
        if Path(name).name!=name or _sha(root/name)!=item['sha256']or(root/name).stat().st_size!=item['bytes']:
            raise ValueError('Qualified Source scalar cache file changed')
    definition=json.loads((root/'definition.json').read_text())
    actual_key=qualification_identity(definition,runtime=expected_key['runtime'],sdk=expected_key['SDK'])
    selected_sha=definition['reusable_variant']['binary']['sha256']
    if(actual_key!=expected_key or selected_sha!=manifest['files']['module.ttnn']['sha256']
            or selected_sha!=expected_key['actual_reusable_binary_sha256']):
        raise ValueError('Qualified Source scalar cache definition/module identity differs')
    if manifest['files']['module.ttnn']['sha256']not in captured_images:
        raise ValueError('Qualified Source scalar Binary is absent from current captured source')
    loaded=json.loads((root/'loaded-runtime.json').read_text())
    supervision=json.loads((root/'supervision.json').read_text())
    if(loaded.get('SDK')!=expected_key['SDK']or loaded.get('actual_component_runtime')!=expected_key['runtime']
            or loaded.get('inherited_card_reset_leases_held')is not True
            or supervision.get('returncode')!=0 or supervision.get('safety_event')is not None):
        raise ValueError('Qualified Source scalar completion/SDK/runtime authority differs')
    result=json.loads((root/'raw_result.json').read_text())
    expected=review_signed_output(result,root/'SCALAR_WORDS.bin',definition)
    review=json.loads((root/'component.json').read_text())
    if any(review.get(key)!=value for key,value in expected.items()):raise ValueError('Qualified Source scalar saved review differs')
    module=review['module'];expected_module=_pin(root/'definition.json')
    if (str(Path(module['path']).resolve(strict=True))!=expected_module['path']
            or module['sha256']!=expected_module['sha256']):
        raise ValueError('Qualified Source scalar definition changed')
    return identity


def qualify_source_counter(plan,metadata,*,runtime,args,profile,lease):
    """Run only the cheap original-module counter component under EXISTING lease."""
    return qualify_counter(discover_source_counter(plan,metadata),
        images={row['sha256']for row in plan['binaries']},runtime=runtime,args=args,profile=profile,lease=lease)


def qualify_counter(definition, *, images, runtime, args, profile, lease):
    """Verify or reuse the existing signed-word component on its leased card."""
    from .native_runtime_artifact import NativeRuntimeSource
    from .native_launch import cache_root,worker_environment,supervise
    if not {row['binary']['sha256'] for row in definition['original_schedule_variants']} <= images:
        raise ValueError('Counter variants are absent from the current compiler images')
    sdk=NativeRuntimeSource.packaged();verified=sdk.verify();_check(runtime)
    if 'source_static_scalar_counter_qualification_v2'not in sdk.manifest().get('runtime_capabilities',[]):
        raise ValueError('Actual Source scalar needs cold signed-word qualification; selected Native runtime lacks the component entry')
    key=qualification_identity(definition,runtime=runtime,sdk=verified)
    directory=cache_root(args).resolve()/'native/scalar-components'/hashlib.sha256(_canonical(key)).hexdigest()
    directory.parent.mkdir(parents=True,exist_ok=True)
    with directory.with_suffix('.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        manifest=directory/'manifest.json'
        if manifest.is_file():return validate_resource(_pin(manifest),expected_key=key,captured_images=images),key
        if directory.exists():raise ValueError('Incomplete Source counter cache preserved: '+str(directory))
        work=directory.parent/('.component-'+uuid.uuid4().hex);work.mkdir()
        # Copy only tiny immutable scalar images/metadata, never model states,
        # gradients, activations, complete training captures or large weights.
        local=deepcopy(definition);files={};paths={}
        for index,row in enumerate(local['original_schedule_variants']):
            for name,extension in(('binary','ttnn'),('metadata','json')):
                old=row[name];_check(old);file=f'variant-{index}.{extension}';target=work/file
                shutil.copyfile(old['path'],target);paths[old['path']]=str(target);row[name]=dict(old,path=str(target))
                files[file]=dict(original_path=old['path'],sha256=_sha(target),bytes=target.stat().st_size)
        local['reusable_variant']=local['original_schedule_variants'][0]
        definition_path=work/'definition.json';_save(definition_path,local)
        lane,descriptors,lease_paths=lease
        request=dict(definition=_pin(definition_path),runtime=runtime,SDK=verified,
            device=lane['device'],lease_descriptors=descriptors,lease_paths=lease_paths,key=key)
        _save(work/'request.json',request)
        binding=SimpleNamespace(manifest=dict(runtime=runtime,status='INTEGRATION_CANDIDATE'))
        environment=worker_environment(binding,lane,profile,job=work)
        environment.pop('TT_FINETUNE_EXPERIMENTAL_EMBEDDING_BW_REPAIR',None);environment['LD_PRELOAD']=runtime['path']
        code=supervise([sys.executable,'-B','-m','tt_finetune.native_counter_worker',str(work/'request.json')],
            environment=environment,descriptors=descriptors,job=work,lane=lane,profile=profile)
        if code:raise RuntimeError('Actual Source scalar component failed; artifacts preserved: '+str(work))
        raw=json.loads((work/'raw_result.json').read_text());review=review_signed_output(raw,work/'SCALAR_WORDS.bin',local)
        if sdk.verify()!=verified:raise ValueError('SDK changed during Source scalar component')
        # Copy the selected module separately to the established resource ABI.
        shutil.copyfile(local['reusable_variant']['binary']['path'],work/'module.ttnn')
        shutil.copyfile(local['reusable_variant']['metadata']['path'],work/'metadata.json')
        # Final paths are known before atomic publication, retaining module IDs
        # and original Source counter semantics without rewriting Binary bytes.
        def relocate(value):
            if isinstance(value,list):return[relocate(x)for x in value]
            if isinstance(value,dict):return{k:relocate(v)for k,v in value.items()}
            return str(directory/Path(value).relative_to(work))if isinstance(value,str)and value.startswith(str(work)+'/')else value
        local=relocate(local);definition_path.unlink();_save(definition_path,local)
        review['module']=dict(path=str(directory/'definition.json'),sha256=_sha(definition_path))
        _save(work/'component.json',review)
        for name in('module.ttnn','metadata.json','definition.json','component.json','raw_result.json','SCALAR_WORDS.bin','loaded-runtime.json','supervision.json'):
            file=work/name
            if not file.is_file():raise ValueError('Actual Source scalar component omitted '+name)
            files[name]=dict(original_path=str(directory/name),sha256=_sha(file),bytes=file.stat().st_size)
        for name in files:
            with(work/name).open('rb')as stream:os.fsync(stream.fileno())
        _save(work/'manifest.json',dict(schema='tt-native-qualified-counter-component-resource-v1',files=files,
            cold_source_counter_identity=key,arbitrary_other_scalar_Binary_qualification=False,
            original_source_images_unchanged=True,whole_training_or_production_acceptance=False))
        os.rename(work,directory)
        fd=os.open(directory.parent,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        return validate_resource(_pin(manifest),expected_key=key,captured_images=images),key

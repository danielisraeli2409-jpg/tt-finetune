"""Used Source TT-Lang owners, including real XLA executable-cache hits.

Observation is metadata-only at the existing semantic-identity call boundary.
Recovery uses the SAME SDK registry and its device-less resolver. No training
step is rerun, no executable cache is cleared, and no device tensor is cached.
Every actual GenericOp must match a complete recovered physical program.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
import inspect
from dataclasses import replace
from pathlib import Path
import threading

from .native_owner_families import canonical,identity,pin,sha,fail,implementation_descriptor,_metadata

_LOCK=threading.RLock()
_OBSERVER=None


class ObservedCustomCalls(dict):
    def __init__(self):super().__init__();self.constructors={};self.metadata_errors=[]


def _observe_source_owner_constructor(operation,plan):
    """Join an already-existing actual runtime constructor to its SDK entry.

    Some qualified factories close over their rendered program rather than
    the immutable Plan. Record that existing Plan where the runtime already
    selects it; never alter kernel files, operation identity or graph inputs.
    """
    if _OBSERVER is None:return
    entry=operation._tt_lang_operation_entry
    document=_metadata(plan);replace(plan)
    source=Path(inspect.getsourcefile(type(plan))).resolve(strict=True)
    import sys
    root=Path(sys.modules['tt_finetune'].__file__).resolve().parent
    if not source.is_relative_to(root):raise ValueError('Observed owner constructor escaped the actual package')
    document.update(source=str(source.relative_to(root)),source_sha256=sha(source),existing_constructor_validation_passed=True)
    key=entry.operation_id
    with _LOCK:
        if _OBSERVER is None:return
        row=dict(operation_id=key,version_tag=entry.version_tag,constructor=document)
        previous=_OBSERVER.constructors.setdefault(key,row)
        if previous!=row:raise ValueError('One source operation identity acquired different constructor authority')
_TORCH_TO_MLIR={'torch.bfloat16':'bf16','torch.float32':'f32','torch.int64':'i64',
    'torch.int32':'i32','torch.int16':'i16','torch.int8':'i8','torch.uint8':'ui8','torch.bool':'i1'}
_MLIR_TO_SOURCE={'bf16':'BFloat16','f32':'Float32','i32':'Int32','si32':'Int32',
    'ui32':'UInt32','i64':'Int64','si64':'Int64','ui8':'UInt8','i1':'Bool','bool':'Bool'}


def _observe_source_custom_call(args,attributes):
    """Read only shape/dtype/alias metadata, before the existing identity op."""
    if _OBSERVER is None:return
    with _LOCK:
        if _OBSERVER is None:return
        attributes=dict(attributes or {})
        if set(attributes)-{'kernel_id','arg_roles','version_tag','shard_spec'}:
            raise ValueError('Unrepresented TT-Lang custom-call semantic attributes')
        if not attributes.get('kernel_id')or not attributes.get('version_tag'):
            raise ValueError('Observed Source custom call omitted its real registry identity')
        aliases={};ports=[]
        for value in args:
            dtype=_TORCH_TO_MLIR.get(str(value.dtype))
            if dtype is None:raise ValueError('Unrepresented actual Source custom-call dtype')
            shape=list(value.shape)
            if any(type(v)is not int or v<=0 for v in shape):raise ValueError('Unrepresented Source custom-call shape')
            ports.append(dict(shape=shape,dtype=dtype,wrapper_identity=aliases.setdefault(id(value),len(aliases))))
        roles=attributes['arg_roles'].split(',')
        if len(roles)!=len(ports)or any(v not in('in','out')for v in roles):raise ValueError('Actual TT-Lang roles differ from typed ports')
        row=dict(attributes=attributes,ports=ports)
        _OBSERVER.setdefault(identity(row),row)


def _metadata_observe(function,*args):
    if _OBSERVER is None:return
    try:function(*args)
    except Exception as error:
        # Preserve the real Source result. Ordinary admission separately
        # rejects this incomplete metadata; no numerical fallback occurs.
        with _LOCK:
            if _OBSERVER is not None:_OBSERVER.metadata_errors.append(dict(observer=function.__name__,type=type(error).__name__,detail=str(error)))


def observe_source_custom_call(args,attributes):_metadata_observe(_observe_source_custom_call,args,attributes)
def observe_source_owner_constructor(operation,plan):_metadata_observe(_observe_source_owner_constructor,operation,plan)


@contextmanager
def collect_source_custom_calls():
    """One isolated Source process; includes autograd's Python worker threads."""
    global _OBSERVER
    rows=ObservedCustomCalls()
    with _LOCK:
        if _OBSERVER is not None:raise RuntimeError('Source owner census cannot nest')
        _OBSERVER=rows
    try:yield rows
    finally:
        with _LOCK:
            if _OBSERVER is not rows:raise RuntimeError('Source owner census authority changed')
            _OBSERVER=None


def _rectangle(value):
    if set(value)!={'start','end'}or any(len(value[k])!=2 for k in value):raise ValueError('Unknown artifact core range')
    return dict(core_ranges=[dict(start_coord=dict(zip(('x','y'),value['start'])),end_coord=dict(zip(('x','y'),value['end'])))])


def _arg(kind,**values):return dict(arg_type=kind,arg=values)


def _artifact_program(program,ports):
    """The pinned SDK serializer/FlatBuffer field relation, without arithmetic."""
    allowed={'format_version','kernels','core_range','cb_configs','num_tensors','num_pipe_sync_semaphores','semaphores','operand_indices','operand_metadata'}
    if set(program)-allowed:raise ValueError('Unrepresented SDK physical-program field')
    if program['format_version']not in(1,2,3)or program['num_tensors']!=len(ports):raise ValueError('Unknown SDK physical-program tensor table')
    cbs=[];groups={};indices=[]
    for index,cb in enumerate(program['cb_configs']):
        if set(cb)-{'buffer_index','data_format','page_size','total_size','num_tiles','block_count','core_range','alias_slot'}:
            raise ValueError('Unrepresented SDK circular-buffer field')
        idx=cb['buffer_index'];indices.append(idx)
        if idx<0 or idx in indices[:-1]:raise ValueError('Invalid SDK circular-buffer identity')
        rectangle=_rectangle(cb.get('core_range',program['core_range']))
        slot=cb.get('alias_slot',index)
        descriptor=dict(total_size=cb['total_size'],core_range=rectangle,formats=[])
        previous=groups.setdefault(slot,descriptor)
        if previous['total_size']!=descriptor['total_size']or previous['core_range']!=rectangle:
            raise ValueError('Aliased circular-buffer descriptors disagree')
        previous['formats'].append(dict(buffer_index=idx,dtype=cb['data_format'],page_size=cb['page_size']))
    cbs=list(groups.values())
    kernels=[]
    for kernel in program['kernels']:
        if set(kernel)-{'thread_type','cpp_source','tensor_indices','kernel_config','core_range'}:raise ValueError('Unrepresented SDK kernel field')
        config=deepcopy(kernel['kernel_config']);kind=config.pop('type')
        if kind not in('ReaderKernelConfig','WriterKernelConfig','ComputeKernelConfig'):raise ValueError('Unknown SDK kernel processor')
        if kind=='ComputeKernelConfig':
            # Actual pinned GenericOp schema has bfp8_pack_precise=false by
            # default, not DeviceComputeKernelConfig's packer_l1_acc member.
            # The legacy renderer supplies only false for the latter; it is
            # NOT an alias for the former and true cannot be represented.
            if 'packer_l1_acc'in config:
                if config.pop('packer_l1_acc')is not False:
                    raise ValueError('Generic ComputeKernelConfig cannot represent packer_l1_acc=true/nonboolean')
            config.setdefault('bfp8_pack_precise',False)
        tensor_indices=kernel['tensor_indices']
        if any(type(i)is not int or not 0<=i<len(ports)for i in tensor_indices):raise ValueError('SDK kernel escaped its operand table')
        ct=[_arg('KernelArgCBBufferIndex',buffer_index=i)for i in indices]
        if tensor_indices:ct.extend(_arg('KernelArgTensorAccessorArgs',operand_index=i)for i in range(len(ports)))
        kernels.append(dict(source=kernel['cpp_source'],source_type='SOURCE_CODE',config_type=kind,config=config,
            core_ranges=_rectangle(kernel.get('core_range',program['core_range'])),ct_args=dict(args=ct),rt_args=[],
            common_rt_args=dict(args=[_arg('KernelArgBufferAddressOfTensor',operand_index=i)for i in tensor_indices])))
    semaphores=[]
    if 'semaphores'in program:
        if program.get('num_pipe_sync_semaphores',0)not in(0,len(program['semaphores'])):raise ValueError('Ambiguous SDK semaphore declarations')
        for row in program['semaphores']:
            if set(row)!={'id','core_type','core_range','initial_value'}:raise ValueError('Unknown explicit SDK semaphore')
            semaphores.append(dict(id=row['id'],core_type=row['core_type'],core_range=_rectangle(row['core_range']),initial_value=row['initial_value']))
    elif program.get('num_pipe_sync_semaphores',0):
        # Do not infer the emitter's semaphore ABI from a mere count.
        raise ValueError('Implicit semaphore lowering needs its actual schema relation')
    return dict(ports=ports,program=dict(kernels=kernels,semaphores=semaphores,cbs=cbs))


def _literal_sdk_child(child,ports):
    """The pinned SDK's explicit native child union, not a math approval.

    tt_torch.tt_lang's artifact-v4 resolver handles these before its compact
    ProgramDescriptor union. Their actual numerical tables stay in the
    immutable Source image and must separately pass numerical-payload ancestry.
    Never turn an unknown child into an unobserved/custom-kernel exemption.
    """
    operation=child.get('operation')
    binary={'ttnn.add','ttnn.subtract','ttnn.multiply'}
    unary={'ttnn.typecast','ttnn.softmax','ttnn.sigmoid','ttnn.silu','ttnn.permute'}
    matrix={'ttnn.matmul','ttnn.linear'}
    if operation not in binary|unary|matrix|{'ttnn.full'}:return False
    expected=(4 if operation=='ttnn.linear'else 3 if operation in binary|{'ttnn.matmul'}
        else 1 if operation=='ttnn.full'else 2)
    indices=child.get('operand_indices')
    if(not isinstance(indices,list)or len(indices)!=expected
            or any(type(i)is not int or not 0<=i<len(ports)for i in indices)):
        raise ValueError('SDK literal child escaped its declared typed tensor table')
    if operation in matrix and any(key not in child for key in('transpose_a','transpose_b','compute_config')):
        raise ValueError('SDK native matrix child omitted its original reduction/configuration fields')
    if operation=='ttnn.full'and'fill_value'not in child:
        raise ValueError('SDK native full child omitted its literal scalar')
    if operation=='ttnn.softmax'and any(key not in child for key in('dimension','numeric_stable','compute_config')):
        raise ValueError('SDK native softmax child omitted its original reduction/configuration fields')
    if operation=='ttnn.permute':
        order=child.get('permutation')
        if(not isinstance(order,list)or not order or any(type(v)is not int for v in order)
                or sorted(order)!=list(range(len(order)))):
            raise ValueError('SDK native permutation child changed its original dimension map')
    return True


def artifact_programs(artifact,ports):
    if 'programs'not in artifact:return [_artifact_program(artifact,ports)]
    allowed={'format_version','programs','num_tensors','external_num_tensors','internal_tensors','operand_metadata'}
    if set(artifact)-allowed or artifact['format_version']!=4 or artifact['external_num_tensors']!=len(ports):
        raise ValueError('Unrepresented SDK program-sequence ABI')
    all_ports=deepcopy(ports)
    for row in artifact.get('internal_tensors',[]):
        if set(row)-{'source_operand','memory','shape','data_format','layout','initialization'}:raise ValueError('Unrepresented SDK intermediate tensor')
        if not 0<=row['source_operand']<len(ports):raise ValueError('SDK intermediate escaped external operands')
        value=deepcopy(ports[row['source_operand']])
        if row.get('memory','clone')=='l1':value['memory']='L1'
        elif row.get('memory','clone')!='clone':raise ValueError('Unknown SDK intermediate memory')
        if 'shape'in row:value['shape']=row['shape']
        if 'data_format'in row:value['dtype']=row['data_format']
        if row.get('initialization','empty')not in('empty','zero'):raise ValueError('Unknown SDK intermediate initializer')
        if row.get('layout','clone')not in('clone','tile'):raise ValueError('Unknown SDK intermediate layout')
        all_ports.append(value)
    if len(all_ports)!=artifact['num_tensors']:raise ValueError('Incomplete SDK sequence operand roster')
    result=[]
    for child in artifact['programs']:
        if _literal_sdk_child(child,all_ports):
            # These are literal native SDK operation tables, not GenericOps.
            # Their unchanged captured image remains a separate byte-continuity
            # requirement; this census cannot approve a custom kernel for them.
            continue
        indices=child.get('operand_indices',list(range(len(all_ports))))
        if len(set(indices))!=len(indices)or any(type(i)is not int or not 0<=i<len(all_ports)for i in indices):raise ValueError('Invalid SDK compact child ports')
        result.append(_artifact_program(child,[all_ports[i]for i in indices]))
    return result


def source_generic_census(modules):
    """Every actual recorded GenericOp, including private programs and images."""
    rows=[]
    for module in modules:
        for field in('image','metadata'):
            if sha(module[field]['path'])!=module[field]['sha256']:raise ValueError('Recorded Source image or metadata changed')
        document=json.loads(Path(module['metadata']['path']).read_text())
        for program_index,program in enumerate(document['programs']):
            for operation_index,operation in enumerate(program['operations']):
                if operation['type_type']!='GenericOp':continue
                op=operation['type']
                if op['program_type']!='ProgramDescriptor':fail('NATIVE_OWNER_CAPABILITY_PENDING','Unknown actual GenericOp program union')
                if op.get('additional_args_type')or op.get('additional_args'):
                    fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual GenericOp has unrepresented additional semantic arguments')
                ports=[]
                for tensor in op['io_tensors']:
                    desc=tensor['desc'];memory=desc['layout']['memory_desc']
                    if memory['storage_type']!='Device':raise ValueError('Recorded GenericOp has an unrepresented HOST operand')
                    if (memory.get('tile_shape')!=dict(x=32,y=32)
                            or memory['memory_config'].get('tensor_memory_layout')!='Interleaved'
                            or desc.get('shard_status','Unsharded')!='Unsharded'
                            or desc.get('mesh_shape',[1,1])!=[1,1]
                            or desc.get('local_shape',desc['shape'])!=desc['shape']):
                        fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual GenericOp physical layout differs from the SDK device-less tiled/interleaved single-device ABI')
                    ports.append(dict(shape=desc['shape'],dtype=memory['data_type'],memory=memory['memory_config']['buffer_type']))
                rows.append(dict(image=module['image'],metadata=module['metadata'],program_index=program_index,operation_index=operation_index,
                    original_source_global_tensor_ids=[tensor['global_id']for tensor in op['io_tensors']],
                    descriptor=dict(ports=ports,program=op['program'])))
    return rows


def _cached_artifact(sdk,observation):
    attrs=observation['attributes'];shapes=[v['shape']for v in observation['ports']];dtypes=[v['dtype']for v in observation['ports']]
    with sdk._RESOLVED_ARTIFACT_CACHE_LOCK:cache=dict(sdk._RESOLVED_ARTIFACT_CACHE)
    for key,value in cache.items():
        artifact=json.loads(value);metadata=artifact.get('operand_metadata',{})
        if metadata.get('shapes')!=shapes or metadata.get('dtypes')!=dtypes:continue
        cache_document=dict(operation_id=attrs['kernel_id'],version_tag=attrs['version_tag'],
            shapes=shapes,dtypes=dtypes,layouts=metadata['layouts'],mesh_shape=metadata['mesh_shape'],
            arg_roles=metadata['arg_roles'],shard_spec=metadata['shard_spec'],extra={})
        if hashlib.sha256(json.dumps(cache_document,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()==key:
            return value,'EXACT_SDK_RESOLVED_CACHE_IDENTITY'
    return None,None


def recover_used_owner_census(observations,modules,*,sdk,package_root,directory,constructors=None):
    """One preparation export. Resolve only missing ACTUALLY OBSERVED calls."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    generic=source_generic_census(modules);artifacts=[];matches={i:[]for i in range(len(generic))}
    for observation in observations:
        attrs=observation['attributes'];entry=sdk.get_registered_operation(attrs['kernel_id'])
        if entry.version_tag!=attrs['version_tag']or list(entry.arg_roles)!=attrs['arg_roles'].split(','):
            raise ValueError('Actual Source custom call differs from its live registry entry')
        raw,origin=_cached_artifact(sdk,observation)
        if raw is None:
            # This is the SDK's existing compile-only stub path: no numerical
            # training, physical TTNN tensors, cache purge or reference rerun.
            previous_dump=os.environ.pop('TT_LANG_ARTIFACT_DUMP_DIR',None)
            try:
                raw=sdk.resolve_operation(operation_id=attrs['kernel_id'],version_tag=attrs['version_tag'],
                    shapes=[v['shape']for v in observation['ports']],dtypes=[v['dtype']for v in observation['ports']],
                    layouts=['']*len(observation['ports']),mesh_shape=[1,1],arg_roles=attrs['arg_roles'],shard_spec=attrs.get('shard_spec',''))
            finally:
                if previous_dump is not None:os.environ['TT_LANG_ARTIFACT_DUMP_DIR']=previous_dump
            origin='EXISTING_SDK_DEVICELESS_RESOLUTION_OF_OBSERVED_XLA_CACHE_HIT'
        artifact=json.loads(raw)
        ports=[dict(shape=v['shape'],dtype=_MLIR_TO_SOURCE[v['dtype']],memory='DRAM')for v in observation['ports']]
        children=artifact_programs(artifact,ports)
        matched=[]
        for index,row in enumerate(generic):
            if row['descriptor']in children:
                matches[index].append(attrs['kernel_id']);matched.append(index)
        path=directory/(identity(observation)+'.json')
        path.write_bytes(raw)
        implementation=implementation_descriptor(entry,package_root)
        extra=(constructors or{}).get(entry.operation_id)
        if extra is not None:
            if extra['version_tag']!=entry.version_tag:raise ValueError('Actual runtime constructor/registry version differs')
            if extra['constructor']not in implementation['constructor_plans']:implementation['constructor_plans'].append(extra['constructor'])
        artifacts.append(dict(operation_id=entry.operation_id,version_tag=entry.version_tag,arg_roles=list(entry.arg_roles),
            observation=observation,origin=origin,artifact=pin(path),used_generic_indices=matched,
            implementation=implementation))
    # Preserve actual live implementation/constructor observations even if
    # coverage needs a reader-only correction; write once, not once per op.
    records_path=directory/'OWNER_RECORDS.json'
    temporary=directory/'.OWNER_RECORDS.pending'
    temporary.write_text(json.dumps(dict(schema='ACTUAL_SOURCE_USED_OPERATION_RECORDS_V1',operations=artifacts,
        implementation_observation='ORIGINAL_LIVE_SOURCE_REGISTRY'),indent=2)+'\n')
    temporary.replace(records_path)
    missing=[dict(index=index,**row)for index,row in enumerate(generic)if not matches[index]]
    if missing:
        path=directory/'UNMATCHED_GENERIC_OPS.json';path.write_text(json.dumps(missing,indent=2)+'\n')
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual GenericOp has no exact typed SDK artifact/program ancestry: '+str(path))
    result=dict(schema='COMPLETE_USED_SOURCE_GENERIC_OWNER_CENSUS_V1',
        source_modules=modules,
        actual_generics=[dict(**row,matched_operation_ids=sorted(set(matches[index])))for index,row in enumerate(generic)],
        used_operations=[row for row in artifacts if row['used_generic_indices']],
        unused_construction_observations=[row for row in artifacts if not row['used_generic_indices']],
        all_actual_GenericOps_covered=True,source_numerical_execution_repeated=False,executable_cache_purged=False,
        device_less_resolve_is_NOT_independent_numerical_acceptance=True)
    result['wrapper_identity_is_NOT_physical_alias_proof']=True
    result['original_global_tensor_ids_are_source_IR_provenance_NOT_allocator_ownership_acceptance']=True
    target=directory/'CENSUS.json';target.write_text(json.dumps(result,indent=2)+'\n')
    return pin(target)


def verify_saved_used_census(item,*,lineage,capture_root):
    """Recheck actual source images, metadata and artifacts on cache reuse."""
    if sha(item['path'])!=item['sha256']:raise ValueError('Used Source owner census changed')
    document=json.loads(Path(item['path']).read_text())
    if (document.get('schema')!='COMPLETE_USED_SOURCE_GENERIC_OWNER_CENSUS_V1'
            or document.get('all_actual_GenericOps_covered')is not True
            or document.get('source_numerical_execution_repeated')is not False
            or document.get('executable_cache_purged')is not False):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Complete actual Source owner census missing')
    modules=document['source_modules'];root=Path(capture_root).resolve(strict=True)
    actual={row['binary_id']:root/'binaries'/row['filename']for row in lineage['immutable_binaries']}
    if len(actual)!=len(lineage['immutable_binaries'])or len(modules)!=len(actual):raise ValueError('Source owner census omitted a numerical image')
    by_id={module['image']['binary_id']:module for module in modules}
    if set(by_id)!=set(actual):raise ValueError('Source owner census changed the actual numerical image roster')
    for bid,path in actual.items():
        if not path.resolve(strict=True).is_relative_to(root)or sha(path)!=by_id[bid]['image']['sha256']:
            raise ValueError('Source owner census differs from original recorded image')
    actual_generics=source_generic_census(modules);matches={i:[]for i in range(len(actual_generics))}
    for operation in document['used_operations']:
        artifact=operation['artifact']
        if sha(artifact['path'])!=artifact['sha256']:raise ValueError('Resolved used-owner artifact changed')
        observation=operation['observation'];attrs=observation['attributes']
        if (operation['operation_id']!=attrs['kernel_id']or operation['version_tag']!=attrs['version_tag']
                or operation['arg_roles']!=attrs['arg_roles'].split(',')):
            raise ValueError('Saved actual Source custom-call identity changed')
        ports=[dict(shape=v['shape'],dtype=_MLIR_TO_SOURCE[v['dtype']],memory='DRAM')for v in observation['ports']]
        children=artifact_programs(json.loads(Path(artifact['path']).read_text()),ports)
        indices=[]
        for index,row in enumerate(actual_generics):
            if row['descriptor']in children:indices.append(index);matches[index].append(operation['operation_id'])
        if indices!=operation['used_generic_indices']or not indices:raise ValueError('Used-owner artifact no longer covers its actual Source sites')
    expected=[dict(**row,matched_operation_ids=sorted(set(matches[index])))for index,row in enumerate(actual_generics)]
    if document['actual_generics']!=expected or any(not value for value in matches.values()):
        raise ValueError('Actual used Source GenericOp census changed or became incomplete')
    return document


def derive_saved_owner_census(*,capture_root,observations,modules,artifact_directory,
                             output,implementation_records=None):
    """Reader-only successor after a corrected schema relation.

    Original reports/artifacts stay immutable. Reconstructed builder metadata
    is labeled as such; it is not original-process closure attestation and is
    never inferred from an operation ID or a passing transport alone.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    generic=source_generic_census(modules);matches={index:[]for index in range(len(generic))};records=[]
    implementations={row['call_index']:row for row in(implementation_records or{}).get('operations',[])}
    for call_index,observation in enumerate(observations):
        path=Path(artifact_directory)/(identity(observation)+'.json')
        artifact=json.loads(path.read_text());attrs=observation['attributes']
        ports=[dict(shape=port['shape'],dtype=_MLIR_TO_SOURCE[port['dtype']],memory='DRAM')for port in observation['ports']]
        children=artifact_programs(artifact,ports);indices=[]
        for index,row in enumerate(generic):
            if row['descriptor']in children:indices.append(index);matches[index].append(attrs['kernel_id'])
        record=dict(operation_id=attrs['kernel_id'],version_tag=attrs['version_tag'],arg_roles=attrs['arg_roles'].split(','),
            observation=observation,artifact=pin(path),used_generic_indices=indices,
            origin='PRESERVED_ACTUAL_SOURCE_RESOLVED_ARTIFACT;CORRECTED_METADATA_READER_ONLY')
        reconstructed=implementations.get(call_index)
        if reconstructed is not None:
            if (reconstructed['operation_id']!=attrs['kernel_id']or reconstructed['version_tag']!=attrs['version_tag']
                    or reconstructed['observation']!=observation or reconstructed['artifact']!=record['artifact']
                    or reconstructed.get('original_process_implementation_attestation')is not False):
                raise ValueError('Reconstructed implementation does not bind the actual original Source call/artifact')
            record.update(implementation=reconstructed['implementation'],implementation_origin=reconstructed['implementation_origin'],
                original_process_implementation_attestation=False)
        else:
            record.update(implementation=None,implementation_origin='PENDING_ORIGINAL_RECORD_OR_VERIFIED_RECONSTRUCTION',
                original_process_implementation_attestation=False)
        records.append(record)
    if any(not value for value in matches.values()):raise ValueError('Corrected reader still leaves actual Source GenericOps unmatched')
    result=dict(schema='COMPLETE_USED_SOURCE_GENERIC_OWNER_CENSUS_V1',source_modules=modules,
        actual_generics=[dict(**row,matched_operation_ids=sorted(set(matches[index])))for index,row in enumerate(generic)],
        used_operations=[row for row in records if row['used_generic_indices']],
        unused_construction_observations=[row for row in records if not row['used_generic_indices']],
        all_actual_GenericOps_covered=True,source_numerical_execution_repeated=False,executable_cache_purged=False,
        derivation_scope='PRESERVED_SOURCE_IMAGES_METADATA_AND_RAW_RESOLVED_ARTIFACTS;NO_NUMERICAL_CHANGES',
        implementation_observation='OFFLINE_SOURCE_VERIFIED_RECONSTRUCTION'if implementation_records else'PENDING',
        original_process_implementation_attestation=False,wrapper_identity_is_NOT_physical_alias_proof=True,
        device_less_resolve_is_NOT_independent_numerical_acceptance=True)
    target=output/'CENSUS.json'
    with target.open('x')as stream:
        json.dump(result,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    return pin(target)

"""Original Source555 cold FP32 workspace prototype staging transform.

The existing SFPU copy is NOT bit identity (14529). This relation admits only
the actual compact AdamW denominator prototype: source-created positive
seeds, one complete original program, and all actual uses as an unread
shape/dtype prototype for fresh, fully written scratch. It never drops the
copy, buffers, ownership, capacity or completion requirements.
"""
from copy import deepcopy
import json,struct
from pathlib import Path

from .native_owner_families import canonical,fail,implementation_descriptor,sha
from .native_source555_projection_family import _normalized_implementation
from .native_source555_children_family import sdk_metadata_dependencies
from .native_packed_copy_family import MODULE,_factory,_render,_LOGS
from .native_legacy_packed_optimizer_family import verify_legacy_packed_program

FAMILY='ORIGINAL_SOURCE555_COLD_FP32_WORKSPACE_TEMPLATE_TRANSFORM_V1'
LEGACY='ORIGINAL_SOURCE555_PACKED_ADAMW_PROGRAM_TABLES_V1'
OWNER_MODULE='tt_finetune.runtime.resident_engine'
LEGACY_MODULE='tt_finetune.kernels.tt_lang_adamw_descriptor_owner'

def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
def _pin_check(item):
    if sha(item['path'])!=item['sha256']:raise ValueError('Actual workspace Source metadata changed')
    return json.loads(Path(item['path']).read_text())
def _port(record):
    ports=record['observation']['ports'];attrs=record['observation']['attributes']
    if(len(ports)!=2 or any(p.get('shape')!=[32,32]or p.get('dtype')!='f32'for p in ports)
            or any(set(p)-{'shape','dtype','wrapper_identity'}for p in ports)
            or record['arg_roles']!=['in','out']or attrs.get('arg_roles')!='in,out'
            or attrs.get('kernel_id')!=record['operation_id']or attrs.get('version_tag')!=record['version_tag']
            or attrs.get('shard_spec','')!=''or set(attrs)-{'kernel_id','version_tag','arg_roles','shard_spec'}):
        raise ValueError('Cold source template is only the original actual FP32 one-tile prototype')
    return ports

def _original_tables(record,rule,sources):
    ports=_port(record);p=dict(rows=32,columns=32,source_page_offset=0)
    operation=_factory('build_tt_lang_arena_page_copy',p);entry=operation._tt_lang_operation_entry
    if entry.operation_id!=record['operation_id']or entry.version_tag!=record['version_tag']:
        raise ValueError('Actual workspace transform is not the original source arena builder')
    import tt_finetune
    expected=implementation_descriptor(entry,Path(tt_finetune.__file__).resolve().parent)
    if canonical(_normalized_implementation(expected))!=canonical(_normalized_implementation(record['implementation'])):
        raise ValueError('Actual complete original FP32 prototype closure changed')
    seals=rule.get('implementation_sources',{})
    if(not seals or any(sources.get(k)!=v for k,v in seals.items())
            or any(seals.get(k)!=v for k,v in record['implementation']['source_files'].items())):
        _pending('Original FP32 workspace staging/factory helper source changed')
    if rule.get('sdk_metadata_dependencies')!=sdk_metadata_dependencies():_pending('Original qualified workspace serializer changed')
    actual=_pin_check(record['artifact']);metadata=actual.pop('operand_metadata',None)
    if(not isinstance(metadata,dict)or set(metadata)!={'shapes','dtypes','layouts','mesh_shape','arg_roles','shard_spec'}
            or metadata['shapes']!=[[32,32],[32,32]]or metadata['dtypes']!=['f32','f32']
            or metadata['mesh_shape']!=[1,1]or metadata['arg_roles']!='in,out'or metadata['shard_spec']not in(None,'')
            or len(metadata['layouts'])!=2):raise ValueError('Actual workspace typed layouts changed')
    exact='#ttnn.ttnn_layout<(d0, d1) -> (d0, d1), <1x1>, memref<1x1x!ttcore.tile<32x32, f32>, #ttnn.buffer_type<dram>>, <interleaved>>'
    if any(layout not in('',exact)for layout in metadata['layouts']):raise ValueError('Actual workspace prototype changed original layout')
    parameters=canonical(p).decode();typed=canonical([dict(shape=p['shape'],dtype=p['dtype'])for p in ports]).decode()
    expected_table=_render('build_tt_lang_arena_page_copy',parameters,typed)
    if canonical(actual)!=canonical(expected_table):raise ValueError('Actual full FP32 staging CPP/CB/core/config/tensor tables differ')
    compute=[k for k in actual['kernels']if k['thread_type']=='compute']
    if len(compute)!=1 or compute[0]['kernel_config']['fp32_dest_acc_en']is not True:
        raise ValueError('Actual original FP32 destination configuration changed')
    return deepcopy(_LOGS[('build_tt_lang_arena_page_copy',parameters,typed)])

def _program(census,bid,program_index):
    rows=[m for m in census['source_modules']if m['image']['binary_id']==bid]
    if len(rows)!=1:raise ValueError('Actual workspace program image is ambiguous')
    _pin_check(rows[0]['metadata'])
    return json.loads(Path(rows[0]['metadata']['path']).read_text())['programs'][program_index]

def _host_seed(lineage,root,tid,before,nonce):
    seen=set();chain=[]
    while True:
        if tid in seen:raise ValueError('Cold template HOST creator cycle')
        seen.add(tid)
        rows=[e for e in lineage['events']if e['call_id']<before and tid in e.get('outputs',[])]
        if len(rows)!=1:raise ValueError('Cold template requires one exact original creator path')
        event=rows[0];chain.append(dict(call_id=event['call_id'],kind=event['kind'],tensor_id=tid))
        if event['kind']=='toLayout':
            if len(event['inputs'])!=1 or len(event['outputs'])!=1 or event['real_exception']:
                raise ValueError('Cold template layout conversion authority changed')
            tid=event['inputs'][0];before=event['call_id'];continue
        if event['kind']not in('create_owned_host','create_borrowed_host'):
            raise ValueError('FP32 template was produced by numerical/dynamic data, not original cold seed')
        if(event['shape']!=[32,32]or event['stride']!=[32,1]or event['itemsize']!=4
                or event['data_type_enum']!=0 or event['inputs']or event['real_exception']
                or len(event['host_payloads'])!=1):raise ValueError('Original cold seed creator typed metadata changed')
        payload=event['host_payloads'][0]
        if(payload['bytes']!=4096 or payload['role']!='HOST_CREATOR_ARGUMENTS'
                or payload['shape']!=[32,32]or payload['stride']!=[32,1]
                or payload['itemsize']!=4 or payload['data_type_enum']!=0
                or type(payload['offset'])is not int or payload['offset']<0):
            raise ValueError('Original cold seed payload metadata changed')
        with(root/'binaries/HOST_BOUNDARY_WORDS.bin').open('rb')as f:f.seek(payload['offset']);raw=f.read(4096)
        expected=struct.pack('<f',nonce/128.)+bytes(4092)
        if raw!=expected:raise ValueError('Actual template payload differs from source-exact positive seed/positivezero pattern')
        import hashlib
        return dict(chain=chain,creator_call_id=event['call_id'],payload_offset=payload['offset'],payload_bytes=4096,
            payload_sha256=hashlib.sha256(raw).hexdigest(),source_seed_nonce=nonce,
            negative_zero_or_arbitrary_FP32_payload_admitted=False)

def _prototype_consumers(census,lineage,record,legacy_rules,sources):
    indices=record['used_generic_indices']
    if len(indices)!=1:raise ValueError('Cold FP32 template must have one actual initialization GenericOp site')
    site=census['actual_generics'][indices[0]];bid=site['image']['binary_id'];pi=site['program_index']
    p=_program(census,bid,pi);ops=p['operations']
    if(not ops or ops[0]['type_type']!='GenericOp'or len(p['inputs'])!=2 or len(p['outputs'])!=1):
        raise ValueError('Cold source transform has unrepresented neighboring numerical operations')
    op=ops[0]['type'];io=[t['global_id']for t in op['io_tensors']]
    if len(io)!=2 or io[0]==io[1]or [t['global_id']for t in p['outputs']]!=[io[1]]:
        raise ValueError('Cold template source/output dependency changed')
    if any(o['type_type']!='DeallocateOp'or o['type']['in']['global_id']!=io[0]
            or o['type']['force']is not False for o in ops[1:]):
        raise ValueError('Cold template added a numerical operation or changed original retirement')
    submits=[e for e in lineage['events']if e['kind']=='submit'and e['binary_id']==bid and e['program']==pi]
    if len(submits)!=1:raise ValueError('Only genuine one-time cold staging is source-certified')
    submit=submits[0]
    if len(submit['inputs'])!=2 or len(submit['outputs'])!=1 or submit['real_exception']:
        raise ValueError('Actual cold submit binding changed')
    bound=dict(zip((t['global_id']for t in p['inputs']),submit['inputs'],strict=True))
    source_id=bound[io[0]];destination_id=bound[io[1]];result_id=submit['outputs'][0]
    uses=[e for e in lineage['events']if result_id in e.get('inputs',[])]
    if not uses or any(e['kind']!='submit'or e['call_id']<=submit['call_id']for e in uses):
        raise ValueError('Cold prototype output has non-AdamW/numerical/data/readback consumers')
    consumers=[];reviewed={}
    for use in uses:
        parent=_program(census,use['binary_id'],use['program'])
        if(len(parent['inputs'])!=len(use['inputs'])or use['inputs'].count(result_id)!=1
                or len(parent['outputs'])!=1 or use['real_exception']):raise ValueError('Actual prototype consumer binding changed')
        slot=use['inputs'].index(result_id);gid=parent['inputs'][slot]['global_id']
        if gid in[t['global_id']for t in parent['outputs']]:raise ValueError('Prototype became a numerical state output')
        sites=[(i,s)for i,s in enumerate(census['actual_generics'])if s['image']['binary_id']==use['binary_id']and s['program_index']==use['program']]
        parent_records=[r for r in census['used_operations']if any(f['module']==LEGACY_MODULE for f in r['implementation']['functions'])
                        and set(r['used_generic_indices'])=={i for i,s in sites}]
        if len(sites)!=4 or len(parent_records)!=1:raise ValueError('Cold prototype must feed exactly the original four-phase compact AdamW owner')
        key=parent_records[0]['artifact']['sha256']
        if key not in reviewed:
            if len(legacy_rules)!=1:_pending('Cold template requires the separately reviewed original full AdamW program family')
            reviewed[key]=verify_legacy_packed_program(parent_records[0],legacy_rules[0],current_source_files=sources)
            artifact=_pin_check(parent_records[0]['artifact'])
            rows=parent_records[0]['implementation']['constructor_plans'][0]['fields']['rows']
            if artifact.get('internal_tensors')!=[
                {'source_operand':5,'memory':'clone','shape':[4*rows,32],'data_format':'BFloat16','layout':'tile'},
                {'source_operand':6,'memory':'clone','shape':[rows,32],'data_format':'Float32','layout':'tile'},
                {'source_operand':6,'memory':'clone','shape':[rows,32],'data_format':'Float32','layout':'tile'}]:
                raise ValueError('Original fresh scratch clone metadata changed')
        generics=[o for o in parent['operations']if o['type_type']=='GenericOp']
        if len(generics)!=4:raise ValueError('Actual original AdamW phase count changed')
        original_gids=[t['global_id']for t in generics[0]['type']['io_tensors']]
        rows=parent_records[0]['implementation']['constructor_plans'][0]['fields']['rows']
        empty=[o['type']for o in parent['operations']if o['type_type']=='EmptyOp']
        if len(empty)!=3:raise ValueError('Original AdamW needs all three distinct fresh scratch allocations')
        for allocation,index,shape,dtype in zip(empty,(8,9,10),([4*rows,32],[rows,32],[rows,32]),('BFloat16','Float32','Float32'),strict=True):
            if(allocation['out']['global_id']!=original_gids[index]or allocation['shape']!=shape
                    or allocation['out']['desc']['shape']!=shape or allocation['dtype']!=dtype
                    or allocation['layout']!='Tile'or allocation['memcfg']!={'tensor_memory_layout':'Interleaved','buffer_type':'DRAM'}):
                raise ValueError('Actual fresh original workspace scratch dtype/shape/ownership changed')
        first_generic=next(i for i,o in enumerate(parent['operations'])if o['type_type']=='GenericOp')
        if any(o['type_type']=='EmptyOp'for o in parent['operations'][first_generic:]):
            raise ValueError('Scratch is no longer allocated before original four-phase execution')
        phase_rows=[]
        for phase,(write,reads)in enumerate(((8,{0,1}),(9,{3,8}),(10,{4,9}),(7,{2,7,8,10}))):
            addressed={'ReaderKernelConfig':set(),'WriterKernelConfig':set(),'ComputeKernelConfig':set()}
            for kernel in generics[phase]['type']['program']['kernels']:
                kind=kernel['config_type']
                for arg in kernel.get('common_rt_args',{}).get('args',[]):
                    if arg['arg_type']=='KernelArgBufferAddressOfTensor':addressed[kind].add(arg['arg']['operand_index'])
            if(addressed['WriterKernelConfig']!={write}or addressed['ReaderKernelConfig']!=reads
                    or addressed['ComputeKernelConfig']):
                raise ValueError('Actual original scratch producer/read ordering changed')
            phase_rows.append(dict(phase=phase,writer_operand=write,reader_operands=sorted(reads)))
        for o in parent['operations']:
            if o['type_type']=='GenericOp':
                g=o['type'];gids=[t['global_id']for t in g['io_tensors']]
                if len(gids)!=11 or gids.count(gid)!=1 or gids.index(gid)!=6:
                    raise ValueError('Actual staged output is not the denominator shape/dtype prototype operand')
                for kernel in g['program']['kernels']:
                    for field in('ct_args','rt_args','common_rt_args'):
                        values=kernel[field]
                        if field=='rt_args':
                            if values!=[]:raise ValueError('Original workspace gained unproven per-core runtime bindings')
                            continue
                        if not isinstance(values,dict)or set(values)!={'args'}or not isinstance(values['args'],list):
                            raise ValueError('Original typed kernel argument table changed')
                        for arg in values['args']:
                            if arg['arg_type']=='KernelArgBufferAddressOfTensor'and arg['arg']['operand_index']==6:
                                raise ValueError('An actual numerical kernel reads the workspace prototype contents')
            elif o['type_type']not in('GetDeviceOp','EmptyOp','DeallocateOp'):
                raise ValueError('Actual workspace parent added an unproven numerical consumer')
        consumers.append(dict(call_id=use['call_id'],binary_id=use['binary_id'],program=use['program'],
            actual_submit_input_slot=slot,actual_program_input_global_id=gid,actual_GenericOp_operand_index=6,
            numerical_buffer_address_reads=0,four_original_fully_written_scratch_phases=True,
            fresh_scratch_global_ids=original_gids[8:11],actual_scratch_phase_producers=phase_rows,
            exact_original_AdamW_program_report=reviewed[key]))
    return submit,source_id,destination_id,result_id,consumers

def compact_workspace_policy_observations(owners):
    """One exact numerical policy may be observed after successive updates.

    Canonical equality is NOT proof that wrappers/arenas are physical aliases.
    All actual workspace producers/consumers remain independently checked.
    """
    observations=[o.get('actual_source_packed_update')for o in owners
        if(o.get('module'),o.get('qualname'))==(OWNER_MODULE,'PackedUpdateEngine')]
    if not observations or any(not isinstance(v,dict)for v in observations):
        _pending('Actual compact workspace optimizer-policy observations are missing')
    unique={canonical(v):v for v in observations}
    if len(unique)!=1:
        _pending('Cold workspace prototype has multiple distinct unreviewed optimizer policies')
    actual=next(iter(unique.values()))
    if(actual.get('source_typed_state_policy')is not None
            or actual.get('scheduled_optimizer_present')is not False or actual.get('compact_templates')is not True
            or any(actual.get(k)is not False for k in('debug_split','debug_zero','debug_seeded_state','debug_host_fence'))):
        _pending('Only the actual source-exact compact legacy AdamW workspace prototype route is covered')
    return actual,len(observations)


def verify_source_workspace_template(record,rule,*,current_source_files,capture,census,owners,custom_rules):
    if(rule.get('family')!=FAMILY or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False):
        _pending('Original cold workspace transformation requires its distinct source-family review')
    actual,observation_count=compact_workspace_policy_observations(owners)
    log=_original_tables(record,rule,current_source_files)
    lineage=_pin_check(capture['lineage']);root=Path(capture['lineage']['path']).resolve(strict=True).parent
    legacy=[r for r in custom_rules if r.get('family')==LEGACY]
    submit,source_id,destination_id,result_id,consumers=_prototype_consumers(census,lineage,record,legacy,current_source_files)
    source=_host_seed(lineage,root,source_id,submit['call_id'],46)
    destination=_host_seed(lineage,root,destination_id,submit['call_id'],63)
    if source['creator_call_id']==destination['creator_call_id']or source['payload_offset']==destination['payload_offset']:
        raise ValueError('Actual cold workspace source/destination creators are not distinct')
    return dict(family=FAMILY,actual_operation_id=record['operation_id'],
        cold_submit_call_id=submit['call_id'],source_tensor_id=source_id,destination_tensor_id=destination_id,
        actual_output_tensor_id=result_id,source_creator=source,destination_creator=destination,
        all_actual_consumers=consumers,full_actual_source_factory_tables_and_typed_ports_verified=True,
        metadata_compile_log=log,semantic_role='ORIGINAL_COMPACT_ADAMW_DENOMINATOR_SHAPE_DTYPE_TEMPLATE',
        numerical_bit_identity_claimed=False,arbitrary_FP32_copies_admitted=False,
        exact_same_policy_observation_count=observation_count,
        repeated_policy_equality_is_NOT_physical_owner_alias_proof=True,
        original_14529_signedzero_and_low_mantissa_nonidentity_NOT_waived=True,
        actual_copy_and_all_physical_buffers_retained=True,
        physical_alias_capacity_completion_fullstate_guards_still_required=True)

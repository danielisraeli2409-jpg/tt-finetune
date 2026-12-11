"""Exact initialized Source owner of an explicit in-place optimizer return.

This is an ownership/initialization witness, not optimizer math qualification,
an alias inferred from values/shapes, or future output allocation credit.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

CONTRACT='SOURCE_EXPLICIT_INITIALIZED_INPLACE_OPTIMIZER_OWNER_V1'
CAPABILITY='source_initialized_inplace_state_audit_v1'


def _require(value,message):
    if not value:raise ValueError(message)
def _canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def _sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def _read(pin):
    _require(_sha(pin['path'])==pin['sha256'],'Initialized owner source pin changed')
    return json.loads(Path(pin['path']).read_text())
def _pin(path):return dict(path=str(path),sha256=_sha(path))


def _physical(descriptor,shape,precision):
    _require(descriptor['shape']==descriptor['local_shape']==shape
        and descriptor['mesh_shape']==[1,1]and descriptor['shard_status']=='Unsharded',
        'Initialized owner physical source shape changed')
    memory=descriptor['layout']['memory_desc']
    _require(memory==dict(storage_type='Device',tile_shape=dict(y=32,x=32),
        data_type=precision['descriptor_type'],memory_config=dict(
            tensor_memory_layout='Interleaved',buffer_type='DRAM')),
        'Initialized owner physical source precision/storage changed')


def _module(program,operation):
    found=[row for row in program['modules']if row['image']['binary_id']==operation['binary_id']]
    _require(len(found)==1,'Initialized owner module is not unique')
    row,=found
    _require(_sha(row['image']['path'])==row['image']['sha256'],'Initialized owner source binary changed')
    metadata=_read(row['metadata']);body=metadata['programs'][operation['program']]
    _require(len(body['inputs'])==len(operation['inputs'])and len(body['outputs'])==len(operation['outputs']),
        'Initialized owner source module arity changed')
    return row,body


def _source_event(operation,events):
    found=[event for event in events if event['call_id']==operation['source_call']]
    _require(len(found)==1,'Initialized owner source event is not unique')
    event,=found
    _require(event['real_exception']is False and all(event[k]==operation[k]for k in('kind','inputs','outputs')),
        'Initialized owner operation differs from its actual Source event')
    if operation['kind']=='submit':
        _require(all(event[k]==operation[k]for k in('binary_id','program')),'Initialized owner source submit changed')
    if operation['kind']=='toLayout':
        _require(event['layout_wrapper_global_id']==operation['layout']and event['retain_option']==operation['retain_option'],
            'Initialized owner original layout transport changed')
    return event


def initialized_inplace_state_owner(program,*,source_lineage,layout_pin,producer_block,producer_event,root):
    """Derive only a root that is really defined before training and returned in-place."""
    lineage=_read(source_lineage);layout=_read(layout_pin)
    from .native_state_dtype import source_state_precision
    precision=source_state_precision(layout);shape=layout['physical_optimizer_shape']
    _require('source_typed_optimizer_lanes'not in layout and len(shape)==2 and shape[1]==32
        and type(shape[0])is int and shape[0]>0 and shape[0]%768==0,
        'Initialized in-place witness requires the exact singular physical p/m/v layout')
    updates=program['blocks'][producer_block];operation=updates[producer_event]
    _source_event(operation,lineage['events'])
    _require(producer_block=='first'and operation['kind']=='submit','Initialized owner needs its real first committed optimizer submit')
    markers={row['label']:row for row in lineage['markers']}
    begin=markers['step1_optimizer_begin'];end=markers['step1_optimizer_return_committed']
    _require(begin['next_call']<=operation['source_call']<end['next_call']and end['inflight']==0
        and not any(event['kind']=='submit'and operation['source_call']<event['call_id']<end['next_call']
            for event in lineage['events']),'Initialized owner is not the Source committed optimizer output')
    ins=[i for i,label in enumerate(operation['inputs'])if label==root]
    outs=[i for i,label in enumerate(operation['outputs'])if label==root]
    _require(len(ins)==len(outs)==1,'Initialized in-place owner is not an explicit unique input AND output')
    input_port,output_port=ins[0],outs[0]
    update_module,update_body=_module(program,operation)
    descriptor=update_body['inputs'][input_port]
    _require(descriptor==update_body['outputs'][output_port],
        'Initialized in-place source input/output SSA tensor differs')
    _physical(descriptor['desc'],shape,precision)
    generics=[row['type']for row in update_body['operations']if row['type_type']=='GenericOp']
    _require(generics and any(descriptor in row['io_tensors']for row in generics),
        'Initialized owner is not used by its actual numerical optimizer program')
    initial=program['blocks']['initialization'];definitions={}
    for index,event in enumerate(initial):
        for label in event['outputs']:
            _require(label not in definitions,'Initialized owner source definition is ambiguous')
            definitions[label]=(index,event)
    _require(root in definitions,'Initialized owner is a future/uninitialized numerical output')
    init_index,init_operation=definitions[root]
    _require(init_operation['kind']=='submit','Initialized owner requires its actual completed Source initialization submit')
    init_module,init_body=_module(program,init_operation)
    init_ports=[i for i,label in enumerate(init_operation['outputs'])if label==root]
    _require(len(init_ports)==1,'Initialized owner initialization output is ambiguous')
    init_port,=init_ports
    _physical(init_body['outputs'][init_port]['desc'],shape,precision)
    selected={};segments=[]
    cpu=program['CPU_initializer_source'];word_path=Path(cpu['path'])
    def visit(label):
        _require(label in definitions,'Initialized owner depends on a future/dynamic root')
        index,event=definitions[label]
        if index in selected:return
        _require(event['source_call']<markers['step1_input_prepare_begin']['next_call'],
            'Initialized owner crosses into training or future inputs')
        source=_source_event(event,lineage['events'])
        _require(len(event['outputs'])==1 and event['kind']in('create_owned_host','create_borrowed_host','toLayout','submit'),
            'Initialized owner has an unrepresented creation effect')
        for dependency in event['inputs']:
            _require(dependency in definitions and definitions[dependency][0]<index,
                'Initialized owner source initialization is not a closed ordered graph')
            visit(dependency)
        if event['kind'].startswith('create_'):
            _require(not event['inputs']and'dynamic_role'not in event and len(source['host_payloads'])==1,
                'Initialized owner contains an undeclared dynamic HOST input')
            payload,=source['host_payloads'];entry=program['initializers'][event['initializer']]
            _require(all(event[k]==payload[k]for k in('shape','stride','bytes','itemsize','data_type_enum'))
                and entry['bytes']==payload['bytes']and entry['offset']==payload['offset']
                and entry['kind']=='CPU_creator_segment'and entry['origin']=='ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS',
                'Initialized owner creator is not the exact original HOST argument segment')
            digest=hashlib.sha256();remaining=entry['bytes']
            with word_path.open('rb')as stream:
                stream.seek(entry['offset'])
                while remaining:
                    data=stream.read(min(4*1024*1024,remaining));_require(bool(data),'Initialized owner creator segment truncated')
                    digest.update(data);remaining-=len(data)
            _require(digest.hexdigest()==entry['sha256'],'Initialized owner original creator words changed')
            segments.append(dict(source_call=event['source_call'],initializer=event['initializer'],entry=entry))
        elif event['kind']=='toLayout':
            _require(len(event['inputs'])==1 and event['retain_option']==1,'Initialized owner original layout conversion changed')
        else:_module(program,event)
        selected[index]=deepcopy(event)
    visit(root)
    _require(bool(segments),'Initialized owner has no actual original HOST initialization roots')
    kernels=[kernel['source']for row in generics for kernel in row['program']['kernels']]
    proof=dict(contract=CONTRACT,source_state_layout=deepcopy(layout_pin),
        original_initialized_owner=root,retained_conversion_owners=[],future_output_alias_credit=False,
        producer_call=operation['source_call'],original_state_input_port=input_port,
        original_state_output_port=output_port,source_update_block=producer_block,
        source_update_event=producer_event,source_update_module=update_module,
        source_update_program=operation['program'],source_state_tensor=descriptor,
        source_program_table_sha256=hashlib.sha256(_canonical(update_body)).hexdigest(),
        kernel_source_sha256=hashlib.sha256(_canonical(kernels)).hexdigest(),
        kernel_source_hash_scope='EXACT_SAVED_SOURCE_UPDATE_KERNEL_TEXTS;NOT_A_MERGE_KERNEL',
        source_lineage=deepcopy(source_lineage),source_CPU_initializers=deepcopy(cpu),
        initialization=dict(producer_event=init_index,producer_call=init_operation['source_call'],
            module=init_module,program=init_operation['program'],output_port=init_port,
            output_tensor=init_body['outputs'][init_port],
            closed_source_definition_events=[selected[i]for i in sorted(selected)],creator_segments=segments),
        explicit_source_input_output_SSA_identity=True,
        shape_value_or_future_alias_inference=False,
        initialized_physical_words_and_CQ_completion_still_require_actual_device_observation=True)
    return root,proof


def validate_initialized_inplace_state_owner(program,proof):
    _require(proof.get('contract')==CONTRACT,'Different initialized in-place owner contract')
    _,expected=initialized_inplace_state_owner(program,source_lineage=proof['source_lineage'],
        layout_pin=proof['source_state_layout'],producer_block=proof['source_update_block'],
        producer_event=proof['source_update_event'],root=proof['original_initialized_owner'])
    _require(expected==proof,'Initialized in-place owner witness differs from the original Source graph')
    _require(proof['original_initialized_owner']in program['experimental_owned_forward']['optimizer_state_cells'],
        'Initialized owner is not the actual retained optimizer state')

"""Canonical original Native structural compiler.

Function bodies are relocated from the original compiler, not reimplemented.
Only internal import locations and the existing source-provenance label become
package-local/explicit. No numerical images or algorithms are changed.
"""
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import torch

read = lambda p: json.loads(Path(p).read_text())
def pin(path):
    with Path(path).open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=checksum)


def module_documents(program, *, share_identical=False):
    """Read each sealed metadata payload once, preserving its logical IDs."""
    documents = {}
    verified_paths = {}
    decoded = {}
    for module in program["modules"]:
        metadata = module["metadata"]
        path = metadata["path"]
        expected = metadata["sha256"]
        identity = expected if share_identical else path
        if path not in verified_paths:
            contents = Path(path).read_bytes()
            actual = hashlib.sha256(contents).hexdigest()
            if actual != expected:
                raise ValueError("Native module metadata changed before linking")
            verified_paths[path] = actual
            if identity not in decoded:
                decoded[identity] = json.loads(contents)
        if verified_paths[path] != expected:
            raise ValueError("Native module metadata identity changed across callsites")
        documents[module["image"]["binary_id"]] = decoded[identity]
    return documents


ALLOWED = {"getLayout", "toLayout", "submit", "create_owned_host", "create_borrowed_host", "to_host"}


def templates(plan):
    images={b['binary_id']:(i,b['sha256']) for i,b in enumerate(plan['binaries'])}
    events=plan['events'];latest={};layouts={};rows=[];cursor=0
    assert len(images)==len(plan['binaries']) and plan['unobserved_producers']==0
    for step in plan['steps']:
        n=step['step'];begin,end=step['begin_call'],step.get('body_end_call',step['loss_readback_call'])
        while cursor<len(events) and events[cursor]['call_id']<begin:
            e=events[cursor]
            if e['kind']=='getLayout':
                layouts[e['layout_wrapper_global_id']]=(images[e['binary_id']],e['program'],e['input_port'])
            for oi,root in enumerate(e['outputs']):latest[root]=(0,e['call_id'],oi,e['kind'])
            cursor+=1
        local={};external={};extinfo=[];signature=[];calls=[]
        while cursor<len(events) and events[cursor]['call_id']<=end:
            e=events[cursor];k=e['kind'];assert k in ALLOWED
            assert not e['real_exception'] and e['concurrent_calls_on_entry']==1
            abi=None
            if k=='getLayout':
                abi=(images[e['binary_id']],e['program'],e['input_port'])
                layouts[e['layout_wrapper_global_id']]=abi
            elif k=='submit':abi=(images[e['binary_id']],e['program'],'MAY_READ_WRITE_EVERY_INPUT_CELL')
            elif k=='toLayout':abi=(layouts[e['layout_wrapper_global_id']],e['retain_option'])
            elif k.startswith('create_'):
                abi=(e['data_type_enum'],e['itemsize'],tuple(e['shape']),tuple(e['stride']),e['null_host_data'])
            elif k=='to_host':
                abi=(e['blocking'],e['untilize'],tuple((p['data_type_enum'],p['itemsize'],tuple(p['shape']),p['bytes'])
                    for p in e['host_payloads']))
            inputs=[]
            for root in e['inputs']:
                if root in local:inputs.append(('local',local[root]))
                else:
                    if root not in external:
                        assert root in latest,'MISSING_PRESTEP_PRODUCER'
                        external[root]=len(external);extinfo.append((root,latest[root]))
                    inputs.append(('external',external[root]))
            # Wrapper equality is recorded exactly; it is NOT a physical alias.
            same_wrapper=tuple((oi,ii) for oi,out in enumerate(e['outputs']) for ii,inp in enumerate(e['inputs']) if out==inp)
            signature.append((k,abi,tuple(inputs),len(e['outputs']),same_wrapper))
            ordinal=len(calls);calls.append(e['call_id'])
            for oi,root in enumerate(e['outputs']):
                local[root]=(ordinal,oi);latest[root]=(n,ordinal,oi,k)
            cursor+=1
        assert calls and calls[0]==begin and calls[-1]==end
        rows.append(dict(step=n,signature=signature,externals=extinfo,original_calls=calls))
    return rows


def strip(v,*,normalize_slice=False):
    if isinstance(v,list):return [strip(x,normalize_slice=normalize_slice) for x in v]
    if not isinstance(v,dict):return v
    q={k:strip(x,normalize_slice=normalize_slice) for k,x in v.items()
       if k not in ('debug_info','loc_info','name','original_runtime_JSON')}
    if normalize_slice and q.get('params_type')=='SliceStaticOpParams':
        p=q['params'];assert len(p['begins'])==len(p['ends'])==1 and p['ends'][0]==p['begins'][0]+1
        p['begins']=['RUNTIME_BOUND_COUNTER_SLOT'];p['ends']=['RUNTIME_BOUND_COUNTER_SLOT_PLUS_ONE']
    return q


PURE_TYPES=frozenset(('GetDeviceOp','ToLayoutOp','DeallocateOp','TypecastOp',
    'ReductionOp','ReshapeOp','EltwiseBinaryOp','EltwiseBinaryCompositeOp',
    'EltwiseUnaryOp','RMSNormOp','PadOp','EmptyOp','MatmulOp','LinearOp',
    'GenericOp','SliceOp','FullOp','TransposeOp','PermuteOp','RepeatOp'))


def eligible(document):
    programs=document['programs']
    if not programs or any(p['private'] for p in programs):return False
    for program in programs:
        for op in program['operations']:
            if op['type_type'] not in PURE_TYPES:return False
            if op['type_type']=='GenericOp':
                args=op['type']
                if args.get('additional_args') or args.get('additional_args_type'):return False
                if not args.get('io_tensors'):return False
    return True


def normalize(plan,documents):
    out=copy.deepcopy(plan);seen={};mapping={};kept=[];groups={}
    for image in out['binaries']:
        key=image['sha256'];identifier=image['binary_id']
        if eligible(documents[key]) and key in seen:
            mapping[identifier]=seen[key];groups[key]['absorbed_instances'].append(identifier)
        else:
            mapping[identifier]=identifier;kept.append(image)
            if eligible(documents[key]):
                seen[key]=identifier;groups[key]=dict(retained_instance=identifier,
                    absorbed_instances=[],image_sha256=key,
                    admission='IDENTICAL_BYTES;PUBLIC_PROGRAMS;NO_CACHE_CPU_UNKNOWN_OPS;GENERIC_IO_ONLY')
    out['binaries']=kept
    for event in out['events']:
        if event['kind'] in ('getLayout','submit'):event['binary_id']=mapping[event['binary_id']]
    proof=dict(groups=[v for v in groups.values() if v['absorbed_instances']],
        numerical_image_bytes_modified=False,private_and_cacheful_instances_NOT_merged=True,
        every_submit_input_cell_MAY_READ_WRITE=True,no_tensor_alias_or_readonly_credit=True,
        experimental_instance_lifetime_change_REQUIRES_hardware_qualification=True)
    out['experimental_cache_free_instance_normalization']=proof
    return out,proof


def qualify(binary_id, program, operation, document, blocks, events):
    body = operation['type']
    assert operation['type_type'] == 'LoadCachedOp' and body.get('inputs')
    assert program['private'] is False
    assert not any(op['type_type'] == 'StoreCachedOp' or 'Trace' in op['type_type']
                   for p in document['programs'] for op in p['operations'])
    index, = [i for i, p in enumerate(document['programs']) if p is program]
    uses = [(name, e) for name, seq in blocks.items() for e in seq
            if e['kind'] == 'submit' and e['binary_id'] == binary_id]
    assert len(uses) == 1 and uses[0][0] == 'initialization', 'INPUT_CACHE_ESCAPES_ONE_SHOT_INITIALIZATION'
    call = uses[0][1]
    assert call['program'] == index
    # Include original calls, not only the optimized selected graph.
    original = [e for e in events if e['kind'] == 'submit' and e['binary_id'] == binary_id]
    assert len(original) == 1 and original[0]['call_id'] == call['call_id']
    ports = {p['global_id']: i for i, p in enumerate(program['inputs'])}
    assert len(ports) == len(call['inputs'])
    assert all(p['global_id'] in ports for p in body['inputs']), 'UNREPRESENTED_INTERNAL_CACHED_INPUT'
    # Only the operands passed to LoadCachedOp enter the private initializer.
    # Keep proving and retaining the producer chain of every public input
    # below, including a device input consumed by subsequent operations.
    assert all(program['inputs'][ports[p['global_id']]]['desc']['layout']['memory_desc']['storage_type'] == 'Host'
               for p in body['inputs']), 'BOOTSTRAP_CACHE_DEVICE_INPUT'
    target = body['program_idx']
    assert type(target) is int and 0 <= target < len(document['programs']) and target != index
    assert document['programs'][target]['private']
    assert not any(op['type_type'] == 'LoadCachedOp' and op['type'].get('inputs')
                   for op in document['programs'][target]['operations']), 'NESTED_INPUT_CACHE_UNQUALIFIED'
    assert not any(op['type_type'] == 'DeallocateOp' and op['type'].get('force', False)
                   for p in document['programs'] for op in p['operations'])
    producers = {o: e for e in events for o in e['outputs']}
    pins = set()

    def retain(root, consumer_call):
        assert root not in pins, 'CYCLIC_OR_SHARED_BOOTSTRAP_CACHE_ROOT_REQUIRES_EXPLICIT_CONTRACT'
        pins.add(root)
        producer = producers[root]
        assert producer['call_id'] < consumer_call
        if producer['kind'].startswith('create_'):
            assert producer['kind'] in ('create_owned_host', 'create_borrowed_host')
            assert not producer['inputs'] and not producer['null_host_data']
            assert len(producer['host_payloads']) == 1
            assert producer['host_payloads'][0]['role'] == 'HOST_CREATOR_ARGUMENTS'
        else:
            assert producer['kind'] == 'toLayout' and len(producer['inputs']) == 1, 'CACHED_INPUT_NOT_ORIGINAL_HOST_INITIALIZER'
            retain(producer['inputs'][0], producer['call_id'])

    for root in call['inputs']:
        retain(root, call['call_id'])
    return dict(binary_id=binary_id, program=index, source_call=call['call_id'],
                private_callee=target, cache_key_program_hash=body['program_hash'],
                retained_input_cells=sorted(pins),
                scope='ONE_SHOT_INITIALIZATION_ONLY;ALL_ORIGINAL_HOST_INPUT_OWNERS_PINNED_THROUGH_DEVICE_CLOSE',
                original_numerical_image_and_submit_preserved=True,
                repeated_input_cache_or_changing_training_values_NOT_admitted=True,
                all_submit_inputs_remain_MAY_READ_WRITE=True)


def check_pins(pins, first, body, tail, bindings):
    assert not set(pins).intersection(o for seq in (first, body, tail) for e in seq for o in e['outputs']), 'CACHE_INPUT_CELL_REDEFINED'
    assert not set(pins).intersection(b['destination'] for ph in bindings for b in ph), 'CACHE_INPUT_CELL_REBOUND'


def original_host_initializer(payload, raw):
    """Original emitted HOST segment; preserve its literal bytes and origin."""
    assert len(raw) == payload['bytes']
    return dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),offset=payload['offset'],
        kind='zero' if not any(raw) else 'CPU_creator_segment',
        origin='ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS')


def initializer_role(payload,raw):
    """Finite captured HOST initializer, never a device-trained value oracle.

    Match every byte. These are explicit source protocols, not model families,
    tensor-identity inference, or permission to change a numerical operand.
    """
    if payload['data_type_enum'] not in (0,2):
        raise AssertionError('UNQUALIFIED_HOST_INITIALIZER_DTYPE')
    dtype=torch.float32 if payload['data_type_enum']==0 else torch.bfloat16
    value=torch.frombuffer(bytearray(raw),dtype=dtype)
    if not bool(value.view(torch.uint8).any()):
        return dict(role='EXACT_ORIGINAL_HOST_ZERO_INITIALIZER',bytes_verified=len(raw))
    if len(raw)==4 and payload['data_type_enum']==0 and value.tolist()==[1.0]:
        return dict(role='EXACT_ORIGINAL_HOST_FP32_UNIT_SCALAR',bytes_verified=4,
            exact_Python_producer='UNKNOWN;preserve_original_payload')
    if value.numel()>=12:
        head12=value[:12].float().tolist()
        if head12[11]==1.0 and all(0<=x<1 and x*128==int(x*128) for x in head12[:11]):
            marker=sum(int(head12[i]*128)<<(7*i) for i in range(11))
            namespace,serial=marker>>24,marker&((1<<24)-1)
            assert 0<=namespace<1<<48 and 0<serial<1<<24
            assert not bool(value[12:].view(torch.uint8).any()),'NONZERO_VALUES_AFTER_DENSE_IDENTITY'
            return dict(role='DENSE_DESTINATION_IDENTITY_V1',namespace=namespace,serial=serial,
                bytes_verified=len(raw),all_bytes_after12_words_zero=True)
    assert value.numel()>=11,'UNKNOWN_STEADY_HOST_INITIALIZER'
    head=value[:11].float().tolist()
    assert head[7]==1.0 and all(0<=x<1 and x*128==int(x*128) for x in head[:7]+head[8:])
    marker=sum(int(head[i]*128)<<(7*i) for i in range(7))
    namespace=sum(int(head[i+8]*128)<<(7*i) for i in range(3))
    layer,serial=marker>>32,marker&((1<<32)-1)
    assert 0<=layer<1<<17 and serial>0
    assert not bool(value[11:].view(torch.uint8).any()),'NONZERO_TRAINING_VALUES_AFTER_OWNER_TAG'
    return dict(role='STREAMED_DESTINATION_IDENTITY_TAG_V1',layer=layer,serial=serial,
        namespace=namespace,bytes_verified=len(raw),all_bytes_after11_words_zero=True)


def infer_source_period(rows):
    """Original493 observed-period selection; later joins still prove inputs.

    Preserve its prefix-first policy and observed recurrence requirement. The
    relocated two-complete-cycle rule rejected existing original schedules.
    This selection alone grants no numerical or physical acceptance.
    """
    n=len(rows)
    choices=[]
    for prefix in range(1,n-2):
        for period in range(1,n-prefix):
            if all(rows[i]['signature']==rows[prefix+(i-prefix)%period]['signature']
                   for i in range(prefix,n)):
                choices.append((prefix,period))
    assert choices,'CAPABILITY_GAP:NO_OBSERVED_PERIODIC_MODULE_SIGNATURE'
    return min(choices,key=lambda v:(v[0],v[1]))


def compile_program(plan,real,metadata,component,strict):
    events=plan['events'];byid={e['call_id']:e for e in events}
    images={v['binary_id']:v for v in plan['binaries']}
    obs=read(plan['original_capture']['path'])
    markers={v['label']:v['next_call'] for v in obs['markers']}
    steps=[dict(v,body_end_call=max(markers[f"step{v['step']}_optimizer_return_committed"]-1,v['loss_readback_call']))
        for v in plan['steps']]
    assert all(s['body_end_call']<steps[i+1]['begin_call']for i,s in enumerate(steps[:-1]))
    assert all(s['begin_call']<=s['loss_readback_call']<=s['body_end_call'] for s in steps)
    rows=templates(dict(plan,steps=steps));n=len(rows)
    assert n>=5 and [v['step'] for v in rows]==list(range(1,n+1))
    prefix,period=infer_source_period(rows)
    assert period>0 and n-prefix>period
    canonical={i:rows[prefix+i] for i in range(period)}
    proto=[*rows[:prefix],*canonical.values()]
    from tt_finetune.runtime.native_ordinal_replay import expand_source_ports
    roles={v['step']:{p['creator_call']:p['role'] for p in expand_source_ports(v['ports'])}
        for v in plan['dynamic_HOST_port_frames']}
    evaluation_roles={port['creator_call']:port['role']for frame in real.get('evaluation_event_frames',())for port in frame['ports']}
    for selected in roles.values():
        assert not selected.keys()&evaluation_roles.keys(),'SOURCE_EVALUATION_INPUT_ALIASES_TRAINING_CREATOR'
        selected.update(evaluation_roles)
    source_producer={}
    for e in events:
        for port,root in enumerate(e['outputs']):source_producer[root]=(e,port)
    def payload(e):
        p=e['host_payloads'][0]
        with Path(plan['HOST_boundary_word_file']).open('rb') as f:
            f.seek(p['offset']);data=f.read(p['bytes'])
        assert len(data)==p['bytes'];return p,data
    def doc(e):return read(metadata[images[e['binary_id']]['sha256']]['path'])
    optimizer_data_contract=plan.get('optimizer_data_contract')
    if optimizer_data_contract is not None:
        from tt_finetune.runtime.native_optimizer_inputs import CONTRACT,ROLES
        assert optimizer_data_contract==CONTRACT and 'optimizer_data_inputs'in plan
        for frame in plan['dynamic_HOST_port_frames']:
            assert {p['role']for p in frame['ports']if p['role']in ROLES}==set(ROLES)
        executed=read(component['module']['path']) # private completion-anchor layout only
        scalar_roots={};scalar_by_step={};scalar_events=[];decay_roots=set();decay_root=None
        def scalar_port(root):return None
    else:
        executed=read(component['module']['path'])
        reference=executed['reusable_variant']
        assert reference['binary']['sha256'] in {v['sha256'] for v in images.values()},'SCALAR_IMAGE_NOT_IDENTICAL_TO_EXECUTED_COMPONENT'
        assert component['compared_Float32_signed_words']==47104 and component['zero_sign_bits_preserved']
        scalar_semantics=strip(read(reference['metadata']['path']),normalize_slice=True)
        scalar_roots={};scalar_by_step={};scalar_events=[]
        for e in events[:steps[0]['begin_call']]:
            if e['kind']!='submit' or len(e['inputs'])!=1 or len(e['outputs'])!=2:continue
            d=doc(e)
            if strip(d,normalize_slice=True)!=scalar_semantics:continue
            slices=[o['type'] for o in d['programs'][e['program']]['operations'] if o['type_type']=='SliceOp']
            assert len(slices)==1 and slices[0]['params_type']=='SliceStaticOpParams'
            index,=slices[0]['params']['begins'];step=index+1-plan.get('initial_optimizer_step',0)
            assert step not in scalar_by_step
            scalar_by_step[step]=list(e['outputs']);scalar_events.append(e['call_id'])
            scalar_roots.update({root:port for port,root in enumerate(e['outputs'])})
        assert all(s in scalar_by_step for s in range(2,n+1))
        # Identify the one existing invariant HOST decay page by its varying
        # original scalar-preparation cells, not by a checkpoint or guessed value.
        decay_candidates=[]
        for i,example in canonical.items():
            repeated=[v for v in rows[prefix+period:] if (v['step']-prefix-1)%period==i]
            for other in repeated:
                for (root,_),(actual,producer) in zip(example['externals'],other['externals'],strict=True):
                    if root==actual or root in scalar_roots:continue
                    e,_=source_producer[root];q,_=source_producer[actual]
                    if (e['kind']==q['kind']=='create_borrowed_host' and
                        e.get('shape')==q.get('shape')==[32,32] and e.get('data_type_enum')==q.get('data_type_enum')==2):
                        assert payload(e)[1]==payload(q)[1]
                        decay_candidates.append((root,payload(e)[1]))
        assert decay_candidates and len({data for _,data in decay_candidates})==1,'CAPABILITY_GAP:DECAY_ROLE_NOT_BOUND'
        decay_root,decay_bytes=decay_candidates[0]
        decay_roots={root for root,(e,port) in source_producer.items() if
            e['kind']=='create_borrowed_host' and e.get('shape')==[32,32] and
            e.get('data_type_enum')==2 and payload(e)[1]==decay_bytes}
        def scalar_port(root):
            if root in scalar_roots:return scalar_roots[root]
            if root in decay_roots:return 2
            return None
    def remap(root,producer):
        step,ordinal,port,kind=producer
        if step<=prefix:return root
        phase=(step-prefix-1)%period
        call=canonical[phase]['original_calls'][ordinal]
        event=byid[call];assert event['kind']==kind
        return event['outputs'][port]
    def phi(example,actual):
        assert len(example['externals'])==len(actual['externals'])
        result=[]
        for (target,_),(root,producer) in zip(example['externals'],actual['externals'],strict=True):
            port=scalar_port(root)
            if port is not None:result.append(dict(destination=target,kind='scalar',port=port))
            else:result.append(dict(destination=target,kind='cell',source=remap(root,producer)))
        assert Counter(v['port'] for v in result if v['kind']=='scalar')==(Counter() if optimizer_data_contract else Counter({0:1,1:1,2:1}))
        return result
    phase_bindings=[]
    for i,example in canonical.items():
        observed=[v for v in rows[prefix:] if (v['step']-prefix-1)%period==i]
        entry=phi(example,example)
        repeat=phi(example,observed[1] if len(observed)>1 else example)
        assert all(phi(example,v)==repeat for v in observed[1:])
        phase_bindings.append(dict(entry=entry,repeat=repeat,observed_instances=len(observed)))
    # Exact declared-input replay, including simultaneous phi assignment and
    # dynamic role identity. This proves the observed five-step expansion only.
    def symbolic(corrupt=False):
        symbols={};checked=0;negative_used=False
        for e in events[:steps[0]['begin_call']]:
            for root in e['inputs']:assert symbols[root]==root
            symbols.update({root:root for root in e['outputs']})
        for actual in rows:
            s=actual['step']
            if s<=prefix:example=actual;bindings=[]
            else:
                phase=(s-prefix-1)%period;example=canonical[phase]
                bindings=phase_bindings[phase]['entry' if s<=prefix+period else 'repeat']
            changes=[]
            for b in bindings:
                if b['kind']=='cell':value=symbols[b['source']]
                elif b['port']<2:value=scalar_by_step[s][b['port']]
                else:
                    matches=[root for root,_ in actual['externals'] if root in decay_roots];assert len(matches)==1
                    value=matches[0]
                changes.append((b['destination'],value))
            if corrupt and s==rows[-1]['step']:
                candidates=[i for i,(_,value) in enumerate(changes) if value!=changes[0][1]]
                assert candidates;index=candidates[0];changes[index]=(changes[index][0],changes[0][1]);negative_used=True
            symbols.update(changes)
            for original_call,template_call in zip(actual['original_calls'],example['original_calls'],strict=True):
                original,template=byid[original_call],byid[template_call]
                assert roles[s].get(original_call)==roles[example['step']].get(template_call)
                assert len(original['inputs'])==len(template['inputs']) and len(original['outputs'])==len(template['outputs'])
                for x,y in zip(template['inputs'],original['inputs'],strict=True):
                    assert symbols[x]==y,('VARIANT_SYMBOLIC_INPUT_DIVERGENCE',s,original_call,x,symbols.get(x),y)
                    checked+=1
                symbols.update(zip(template['outputs'],original['outputs'],strict=True))
        if corrupt:assert negative_used
        return checked
    checked=symbolic()
    try:symbolic(True)
    except AssertionError as error:negative=repr(error)
    else:raise AssertionError('CORRUPT_VARIANT_PHI_NOT_REJECTED')
    return dict(prefix=prefix,period=period,rows=rows,canonical=canonical,
        phase_bindings=phase_bindings,scalar_roots=scalar_roots,scalar_by_step=scalar_by_step,
        decay_roots=decay_roots,decay_root=decay_root,
        scalar_component=component,scalar_definition=executed,
        all_observed_input_joins=checked,wrong_phi_negative=negative,
        symbolic_observed_expansion_exact=True,future_variants_and_physical_fit_NOT_qualified=True)


def emit(plan,real,metadata,result,component_path,strict_path, *, source_provenance_key="source_STRICT5_qualification", source_layout_path=None):
    events=plan['events'];byid={v['call_id']:v for v in events}
    rows=result['rows'];prefix=result['prefix'];period=result['period']
    # Original prepared captures need no invented optimizer-state sidecar.
    # Typed-state callers supply their actual Source layout explicitly.
    source_layout={};plural_state=False;state_contract=None
    if source_layout_path is not None:
        from tt_finetune.runtime.native_state_dtype import source_state_precision
        source_layout_path=Path(source_layout_path)
        source_layout=read(source_layout_path)
        plural_state='source_typed_optimizer_lanes'in source_layout
        if plural_state:
            from tt_finetune.runtime.native_plural_terminal import source_state_contract
            state_contract=source_state_contract(source_layout,source_layout_path)
        else:
            state_precision=source_state_precision(source_layout)
            state_contract=dict(state_precision,source_layout=pin(source_layout_path))
    canonical=result['canonical'];images={v['binary_id']:v for v in plan['binaries']}
    from tt_finetune.runtime.native_ordinal_replay import expand_source_ports
    frames={v['step']:{p['creator_call']:p for p in expand_source_ports(v['ports'])} for v in plan['dynamic_HOST_port_frames']}
    layout_defs={v['layout_wrapper_global_id']:v for v in events if v['kind']=='getLayout'}
    def sequence(row):return [byid[c] for c in row['original_calls'] if byid[c]['kind']!='getLayout']
    first=sequence(rows[0]);startup=[sequence(v) for v in rows[1:prefix]]
    cycle=[sequence(v) for v in canonical.values()]
    init=[v for v in events[:rows[0]['original_calls'][0]] if v['kind']!='getLayout']
    end=rows[-1]['original_calls'][-1];tail=[v for v in events[end+1:] if v['kind']!='getLayout']
    from tt_finetune.runtime.native_evaluation_schedule import source_event_frames, build_schedule
    event_frames=source_event_frames(plan,real)
    event_roles={port['creator_call']:port for row in event_frames for port in row['ports']}
    initial_evaluation=[]
    if event_frames:
        initial=[row for row in plan['source_evaluations']['document']['events']
                 if row['after_local_updates']==0]
        if len(initial)>1:raise ValueError('More than one initial Source evaluation event')
        if initial:
            start=initial[0]
            initial_evaluation=[e for e in init if start['begin_call']<=e['call_id']<start['end_call']]
            init=[e for e in init if not start['begin_call']<=e['call_id']<start['end_call']]
            if not initial_evaluation:raise ValueError('Initial evaluation is not before actual training')
    initializers={}
    row_indices={v['creator_call']:v for v in real['verified_original_HOST_initializers']
                 if v['role']=='EXACT_ORIGINAL_HOST_ROW_ARANGE_CONSTANT_V1'}
    dense_tags={v['creator_call']:v for v in real['verified_original_HOST_initializers'] if v['role']=='DENSE_DESTINATION_IDENTITY_V1'}
    from tt_finetune.runtime.native_initializer_protocols import streamed_recipes,periodic_streamed_recipes,uniform_streamed_schedule
    streamed,streamed_proof=(periodic_streamed_recipes(plan,real,result)if result['period']>1 or not uniform_streamed_schedule(plan,real)
        else streamed_recipes(plan,real))
    streamed_tags={v['creator_call']:v for v in real['verified_original_HOST_initializers']if v['role']=='STREAMED_DESTINATION_IDENTITY_TAG_V1'}
    units={v['creator_call']:v for v in real['verified_original_HOST_initializers']if v['role']=='EXACT_ORIGINAL_HOST_FP32_UNIT_SCALAR'}
    frozen_inputs={v['creator_call']:v for v in real['verified_original_HOST_initializers']
                   if v['role']=='ORIGINAL_ONE_SHOT_FROZEN_INPUT_LOOKUP'}
    from tt_finetune.runtime.native_frozen_parameters import CONTRACT as FROZEN_PARAMETERS
    frozen_parameters={v['creator_call']:v for v in real['verified_original_HOST_initializers']
                       if v['role']==FROZEN_PARAMETERS}
    bootstrap_literals={v['creator_call']:v for v in real['verified_original_HOST_initializers']
                        if v['role']=='ORIGINAL_FIRST_SOURCE_HOST_LITERAL'}
    first_calls={e['call_id'] for e in first}
    repeated_calls={e['call_id'] for seq in startup+cycle for e in seq}
    assert not set(bootstrap_literals)&repeated_calls, 'HOST_BOOTSTRAP_LITERAL_IN_RECURRENT_SOURCE'
    assert set(bootstrap_literals)<=first_calls, 'HOST_BOOTSTRAP_LITERAL_OUTSIDE_FIRST_SOURCE'
    def initializer(e):
        key=str(e['call_id'])
        if key not in initializers:
            p=e['host_payloads'][0]
            with Path(plan['HOST_boundary_word_file']).open('rb') as f:
                f.seek(p['offset']);raw=f.read(p['bytes'])
            assert len(raw)==p['bytes']
            value=original_host_initializer(p,raw)
            if e['call_id'] in bootstrap_literals:
                tag=bootstrap_literals[e['call_id']]
                assert value['sha256']==tag['sha256'] and value['bytes']==tag['bytes_verified']
            if e['call_id']in row_indices:
                from tt_finetune.runtime.native_source_row_index import recipe
                value=recipe(plan,e,p,raw,row_indices[e['call_id']])
            if e['call_id']in frozen_inputs:
                producer=frozen_inputs[e['call_id']]['source_producer']
                assert producer['sha256']==value['sha256']and all(producer[key]==p[key]
                    for key in('shape','bytes','data_type_enum','itemsize'))
                value.update(kind='source_observed_frozen_lookup_v1',
                    source_protocol='OBSERVED_FROZEN_TABLE_FIXED_INDICES_V1',source_producer=producer,
                    shape=p['shape'],data_type_enum=p['data_type_enum'],itemsize=p['itemsize'])
            if e['call_id']in frozen_parameters:
                from tt_finetune.runtime.native_frozen_parameters import frozen_parameter_initializer
                document=plan['source_frozen_parameters']['document']
                typed=frozen_parameter_initializer(document,e,p,raw)
                assert typed=={k:v for k,v in frozen_parameters[e['call_id']].items()
                               if k not in('step','creator_call','phase')}
                # Keep the literal original initializer. No regenerated
                # constant, precision conversion or device alias is invented.
                value.update(source_protocol=FROZEN_PARAMETERS,source_producer=typed['source_producer'])
            if e['call_id'] in dense_tags:
                tag=dense_tags[e['call_id']]
                assert initializer_role(p,raw)=={k:v for k,v in tag.items() if k not in ('step','creator_call','phase')}
                value.update(kind='source_defined_dense_identity_v1',offset=0,
                    namespace=tag['namespace'],serial=tag['serial'],data_type_enum=e['data_type_enum'],itemsize=e['itemsize'])
            if e['call_id']in streamed:
                tag=streamed_tags[e['call_id']]
                assert initializer_role(p,raw)=={k:v for k,v in tag.items()if k not in('step','creator_call','phase')}
                value.update(streamed[e['call_id']])
            elif e['call_id']in streamed_tags and streamed_proof.get('prefix_only_creators_preserved_literal'):
                tag=streamed_tags[e['call_id']]
                assert tag['step']<=result['prefix']
                assert initializer_role(p,raw)=={k:v for k,v in tag.items()if k not in('step','creator_call','phase')}
                value.update(kind='original_literal_prefix_zero_tail_v1',offset=0,
                    source_defined_recurrent_prefix=True,source_protocol='STREAMED_DESTINATION_IDENTITY_TAG_V1',
                    literal_prefix=list(raw[:64]),literal_prefix_bytes=min(64,len(raw)))
            elif e['call_id']in units:
                assert e['data_type_enum']==0 and raw==b'\x00\x00\x80\x3f'
                value.update(kind='invariant_original_FP32_unit',offset=0)
            initializers[key]=value
        return key
    def encode(seq,step,*,evaluation_ports=None,block=None):
        roles=frames.get(step,{}) if evaluation_ports is None else {
            port['creator_call']:port for port in evaluation_ports}
        if event_frames:roles={**roles,**event_roles}
        result=[]
        for e in seq:
            q={k:e[k] for k in ('kind','inputs','outputs')};q['source_call']=e['call_id']
            if event_frames:
                matches=[row for row in event_frames if row['forward'][0]<=e['call_id']<row['readback'][1]]
                if matches:
                    row,=matches
                    owned=[frame for frame in event_frames if frame['event_id']==row['event_id']]
                    q['evaluation']=dict(site=f"{block}.frame{row['frame']}",frame=row['frame'],
                        first_instruction=e['call_id']==row['forward'][0],
                        observation=e['call_id']==row['scalar_readback_call'],
                        last_frame=row is owned[-1])
            if e['kind'].startswith('create_'):
                q.update({k:e[k] for k in ('shape','stride','itemsize','data_type_enum')});q['bytes']=e['host_payloads'][0]['bytes']
                if e['call_id'] in roles:q['dynamic_role']=roles[e['call_id']]['role']
                else:q['initializer']=initializer(e)
            elif e['kind']=='submit':q.update(binary_id=e['binary_id'],program=e['program'])
            elif e['kind']=='toLayout':q.update(layout=e['layout_wrapper_global_id'],retain_option=e['retain_option'])
            else:
                assert e['kind']=='to_host' and e['blocking']
                q.update(blocking=True,untilize=e['untilize'],readbacks=[{k:p[k] for k in ('shape','itemsize','data_type_enum','bytes')}for p in e['host_payloads']])
            result.append(q)
        return result
    # Preserve the complete tail for dependency/frontier proof below. Only
    # explicitly marked held-out inference is separated from checkpoint I/O.
    # Otherwise terminal_state_port's one exported-state-root gate stays literal.
    evaluation_blocks=[]
    evaluation_calls=set()
    suffix_frames=(tuple(row for row in event_frames if row['after_local_updates']==len(rows))
                   if event_frames else real.get('evaluation_frames',()))
    for row in suffix_frames:
        begin=row['forward'][0];end=row['readback'][1]
        seq=[event for event in tail if begin<=event['call_id']<end]
        if not seq or any(event['call_id']in evaluation_calls for event in seq):
            raise ValueError('Terminal inference must own its complete separate source span')
        evaluation_calls.update(event['call_id']for event in seq)
        evaluation_blocks.append((row,seq))
    checkpoint_tail=[event for event in tail if event['call_id']not in evaluation_calls]
    blocks=dict(initialization=encode(init,0,block='initialization'),
                first=encode(first,1,block='first'),finalization=encode(checkpoint_tail,0,block='finalization'))
    if initial_evaluation:
        blocks['initial_evaluation']=encode(initial_evaluation,0,block='initial_evaluation')
    for row,seq in evaluation_blocks:
        block=f"terminal_evaluation_{row['frame']}"
        blocks[block]=encode(seq,0,evaluation_ports=row['ports'],block=block)
    for i,seq in enumerate(startup,2):blocks[f'startup_{i}']=encode(seq,i,block=f'startup_{i}')
    for i,seq in enumerate(cycle):blocks[f'cycle_{i}']=encode(seq,canonical[i]['step'],block=f'cycle_{i}')
    # Legacy fields are retained only for loader compatibility. v3 never
    # executes this alias or its legacy bindings.
    blocks['body']=copy.deepcopy(blocks['cycle_0'])
    body_source_update=dict(first=rows[0]['step'],body=canonical[0]['step'])
    body_source_update.update({f'startup_{i}':row['step']for i,row in enumerate(rows[1:prefix],2)})
    body_source_update.update({f'cycle_{i}':row['step']for i,row in canonical.items()})
    if streamed_proof:
        streamed_proof['selected_generator_recipes']=sum(value['kind']in('source_defined_streamed_identity_v1','source_defined_periodic_streamed_identity_v1')for value in initializers.values())
    all_selected=[*init,*initial_evaluation,*first,*[e for seq in startup for e in seq],*[e for seq in cycle for e in seq],*tail]
    used_layouts={v['layout_wrapper_global_id'] for v in all_selected if v['kind']=='toLayout'}
    used_images={v['binary_id'] for v in all_selected if v['kind']=='submit'}|{layout_defs[v]['binary_id']for v in used_layouts}
    module_rows=[];cache_contracts=[];cache_cells=set();CPU_initialization_contracts=[]
    for identifier in sorted(used_images):
        image=images[identifier];assert pin(image['path'])=={k:image[k]for k in ('path','sha256')}
        description=read(metadata[image['sha256']]['path'])
        for program in description['programs']:
            for op in program['operations']:
                assert 'Trace' not in op['type_type'] and op['type_type']!='StoreCachedOp'
                if op['type_type']=='CpuOp':
                    CPU_contract=qualify_cpu_initializer(identifier,program,op,description,
                        dict(initialization=init,first=first+[e for seq in startup for e in seq],
                             body=[e for seq in cycle for e in seq],finalization=tail),events)
                    if CPU_contract is not None:CPU_initialization_contracts.append(CPU_contract)
                if op['type_type']=='LoadCachedOp' and op['type'].get('inputs',[]):
                    contract=qualify(identifier,program,op,description,
                        dict(initialization=init,first=first+[e for seq in startup for e in seq],
                            body=[e for seq in cycle for e in seq],finalization=tail),events)
                    cache_contracts.append(contract);cache_cells.update(contract['retained_input_cells'])
        module_rows.append(dict(image=image,metadata=metadata[image['sha256']]))
    layouts=[dict(label=v,binary_id=layout_defs[v]['binary_id'],program=layout_defs[v]['program'],port=layout_defs[v]['input_port'])for v in sorted(used_layouts)]
    def completion(row,seq):
        call=plan['steps'][row['step']-1]['loss_readback_call']
        index=next(i for i,e in enumerate(seq)if e['source_call']==call)
        event=seq[index]
        assert event['kind']=='to_host' and len(event['readbacks'])==1
        p=event['readbacks'][0];assert p['shape']==[] and (p['data_type_enum'],p['itemsize'])in((0,4),(2,2))
        return index
    # Map a final-generation root to a prototype root by the proved SSA ports.
    # Producer correspondence across distinct variants requires identical
    # operation identity, not merely identical output shapes or values.
    row_by_step={v['step']:v for v in rows}
    row_defs={};kind_calls={};coordinate={}
    for row in rows:
        defs={};kinds=defaultdict(list)
        source_step=plan['steps'][row['step']-1]
        training_begin=source_step.get('training_input_begin_call',source_step['begin_call'])
        for call in row['original_calls']:
            e=byid[call]
            # An evaluation prelude is an independent read-only source phase.
            # Its operations cannot shift the ordinal of a training producer
            # when proving a final-generation export on another source body.
            domain='evaluation'if event_frames and call<training_begin else'training'
            key=(e['kind'],domain)
            coordinate[(row['step'],call)]=(e['kind'],len(kinds[key]),domain)
            kinds[key].append(e)
            for port,root in enumerate(e['outputs']):defs[root]=(e,port)
        row_defs[row['step']]=defs;kind_calls[row['step']]=kinds
    final=rows[-1];phase_final=(final['step']-prefix-1)%period
    source_row=canonical[phase_final]
    final_locals={root:(byid[call],port)for call in final['original_calls']for port,root in enumerate(byid[call]['outputs'])}
    source_local_map={root:byid[source_row['original_calls'][i]]['outputs'][port]
        for i,call in enumerate(final['original_calls'])for port,root in enumerate(byid[call]['outputs'])}
    final_externals={root:source_row['externals'][i][0]for i,(root,_)in enumerate(final['externals'])}
    bootstrap_roots={root for e in events[:rows[prefix]['original_calls'][0]] for root in e['outputs']}
    tail_defined=set();tail_roots=[]
    for e in tail:
        for root in e['inputs']:
            if root not in tail_defined and root not in tail_roots:tail_roots.append(root)
        tail_defined.update(e['outputs'])
    def prototype_final(root):
        if root in source_local_map:return source_local_map[root]
        if root in final_externals:return final_externals[root]
        assert root in bootstrap_roots,('UNBOUND_FINAL_ROOT',root)
        return root
    def layout_key(e):
        v=layout_defs[e['layout_wrapper_global_id']]
        return images[v['binary_id']]['sha256'],v['program'],v['input_port'],e['retain_option']
    terminal_role_proofs=[]
    terminal_markers={m['label']:m for m in read(plan['original_capture']['path'])['markers']}
    def corresponding(root,target,memo):
        if root in memo:return memo[root]
        scalar=result['scalar_roots'].get(root)
        if scalar is not None:
            if target['step']<=prefix:value=result['scalar_by_step'][target['step']][scalar]
            else:
                phase=(target['step']-prefix-1)%period
                choices={b['destination']for b in result['phase_bindings'][phase]['repeat']if b['kind']=='scalar'and b['port']==scalar}
                assert len(choices)==1;value=choices.pop()
            memo[root]=value;return value
        if root not in row_defs[source_row['step']]:
            # Opaque external cells retain their original logical identities;
            # no physical alias or immutable-value assumption is introduced.
            memo[root]=root;return root
        event,port=row_defs[source_row['step']][root]
        mapped_port=port
        kind,index,domain=coordinate[(source_row['step'],event['call_id'])]
        if kind=='submit':
            candidates=kind_calls[target['step']][kind,domain]
            other=candidates[index] if index<len(candidates) else None
            if other is None or images[event['binary_id']]['sha256']!=images[other['binary_id']]['sha256']or event['program']!=other['program']:
                from tt_finetune.runtime.native_terminal_roles import committed_optimizer_output,committed_merge_optimizer_output
                if plan.get('optimizer_data_contract'):
                    merge_correspondence=committed_merge_optimizer_output
                    if plural_state:
                        from tt_finetune.runtime.native_plural_terminal import committed_merge_optimizer_output as merge_correspondence
                    other,proof=merge_correspondence(event,port,source_step=source_row['step'],
                        target_step=target['step'],events=events,markers=terminal_markers,images=images,
                        metadata=metadata,plan=plan)
                    mapped_port=proof.get('target_output_port',port)
                else:
                    other,proof=committed_optimizer_output(event,port,source_step=source_row['step'],
                        target_step=target['step'],events=events,markers=terminal_markers,images=images)
                terminal_role_proofs.append(proof)
            else:
                assert len(event['inputs'])==len(other['inputs'])and len(event['outputs'])==len(other['outputs'])
        elif kind in ('toLayout','to_host'):
            assert len(event['inputs'])==1
            source_input=event['inputs'][0];target_input=corresponding(source_input,target,memo)
            def same(e):
                if e['inputs']!=[target_input]:return False
                if kind=='toLayout':return layout_key(e)==layout_key(event)
                return e['untilize']==event['untilize']and e['blocking']==event['blocking']and[
                    (p['shape'],p['data_type_enum'],p['bytes'])for p in e['host_payloads']]==[
                    (p['shape'],p['data_type_enum'],p['bytes'])for p in event['host_payloads']]
            options=[e for e in kind_calls[target['step']][kind,domain]if same(e)]
            assert len(options)==1,('FINAL_ROLE_CONVERSION_NOT_UNIQUE',root,target['step'],len(options))
            other=options[0]
        else:raise AssertionError(('CAPABILITY_GAP:FINAL_CREATOR_ROLE_NOT_TYPED',kind,root))
        value=other['outputs'][mapped_port];memo[root]=value;return value
    final_bindings={}
    for target in [*rows[:prefix],*canonical.values()]:
        memo={};final_bindings[target['step']]=[dict(destination=root,kind='cell',
            source=prototype_final(root)if target is source_row else corresponding(prototype_final(root),target,memo))for root in tail_roots]
    startup_schedule=[dict(block=f'startup_{i}',bindings=[],entry_bindings=[],dynamic_scalar=False,
        completion_index=completion(rows[i-1],blocks[f'startup_{i}']))for i in range(2,prefix+1)]
    cycle_schedule=[]
    for i,row in canonical.items():
        b=result['phase_bindings'][i]
        cycle_schedule.append(dict(block=f'cycle_{i}',bindings=b['repeat'],entry_bindings=b['entry'],
            dynamic_scalar=not bool(plan.get('optimizer_data_contract')),completion_index=completion(row,blocks[f'cycle_{i}']),
            final_bindings=final_bindings[row['step']],observed_source_instances=b['observed_instances']))
    all_phis=[v[k]for v in cycle_schedule for k in ('bindings','entry_bindings','final_bindings')]
    all_phis.append(final_bindings[rows[prefix-1]['step']])
    check_pins(cache_cells,first+[e for seq in startup for e in seq],[e for seq in cycle for e in seq],tail,all_phis)
    def port_contract(p):return{k:p[k]for k in('role','bytes','itemsize','data_type_enum','shape','stride')}
    ports=[port_contract(v)for v in real['frames'][0]['ports']]
    variant_abi=geometry_abi(real,rank=plan['geometry']['R'],envelope=plan['geometry'],adapter_geometry=plan.get('adapter_geometry'))
    if 'input_port_registry'in variant_abi:
        ports=variant_abi.pop('input_port_registry')
    if 'input_window_variants'in variant_abi:
        block_rows={'first':rows[0],'body':canonical[0]}
        block_rows.update({f'startup_{i}':rows[i-1]for i in range(2,prefix+1)})
        block_rows.update({f'cycle_{i}':row for i,row in canonical.items()})
        frame_variants={row['step']:row['variant']for row in variant_abi['source_input_window_frames']}
        variant_abi['body_input_window_variant']={name:frame_variants[row['step']]for name,row in block_rows.items()}
        observations={}
        for name,row in block_rows.items():
            calls=plan['steps'][row['step']-1].get('loss_readback_calls',[plan['steps'][row['step']-1]['loss_readback_call']])
            items=[]
            for micro,call in enumerate(calls):
                matches=[i for i,op in enumerate(blocks[name])if op['source_call']==call and op['kind']=='to_host']
                assert len(matches)==1,'Every Source micro-loss needs one unchanged actual Read'
                items.append(dict(micro=micro,event=matches[0]))
            assert items[-1]['event']==completion(row,blocks[name])
            observations[name]=items
        variant_abi['body_loss_observations']=observations
        variant_abi['required_runtime_capabilities']=['ordered_optimizer_update_windows_v1']
    if event_frames and period>1:
        variant_abi['source_execution_variants']=dict(
            contract='SOURCE_PROVEN_PERIODIC_NUMERICAL_BODIES_V1',
            cause='ACTUAL_READ_ONLY_EVALUATION_PRELUDES',geometry_or_precision_changed=False)
    elif ((prefix>1 or period>1) and 'geometry_variants' not in variant_abi
          and 'input_window_variants' not in variant_abi):
        variant_abi['source_execution_variants']=dict(
            contract='SOURCE_PROVEN_PERIODIC_NUMERICAL_BODIES_V1',
            cause='OBSERVED_FIXED_GEOMETRY_NUMERICAL_BODIES',geometry_or_precision_changed=False)
    if ('geometry_variants'in variant_abi or 'input_window_variants'in variant_abi
            or 'source_execution_variants'in variant_abi):
        variant_abi['source_geometry_schedule_proof']=dict(
            prefix=prefix,period=period,observed_steps=len(rows),
            all_observed_input_joins=result['all_observed_input_joins'],
            wrong_phi_negative=result['wrong_phi_negative'],
            symbolic_observed_expansion_exact=result['symbolic_observed_expansion_exact'],
            arbitrary_unobserved_transitions_admitted=False)
    decay_factory=None
    if not plan.get('optimizer_data_contract'):
        decay_event,_=next((e,port)for e in events for port,root in enumerate(e['outputs'])if root==result['decay_root'])
        decay_factory={k:decay_event[k]for k in('kind','shape','stride','itemsize','data_type_enum')}
        decay_factory['initializer']=initializer(decay_event)
    scalar_definition=result['scalar_definition']
    labels=sorted({r for seq in blocks.values()for e in seq for r in e['inputs']+e['outputs']}|
        {b[k]for group in all_phis for b in group for k in('destination','source')if k in b})
    terminal_evaluation=None
    export_transport=[]
    if evaluation_blocks:
        defined=set();export_roots=set()
        for event in checkpoint_tail:
            export_roots.update(set(event['inputs'])-defined)
            defined.update(event['outputs'])
        def descriptor(root,before):
            producers=[event for event in events if event['call_id']<before and root in event['outputs']]
            if not producers:raise ValueError('Terminal transport has no actual source producer')
            event=producers[-1]
            if event['kind']=='submit':
                image=images[event['binary_id']]
                document=read(metadata[image['sha256']]['path'])
                return document['programs'][event['program']]['outputs'][event['outputs'].index(root)]['desc']
            if event['kind']=='toLayout':
                layout=layout_defs[event['layout_wrapper_global_id']]
                image=images[layout['binary_id']]
                document=read(metadata[image['sha256']]['path'])
                return document['programs'][layout['program']]['inputs'][layout['input_port']]['desc']
            raise ValueError('Terminal layout transport cannot originate in a HOST creator')
        for original in sorted(export_roots):
            root=original;chain=[];visited=set()
            while root not in tail_roots:
                if root in visited:raise ValueError('Cyclic terminal layout transport')
                visited.add(root)
                producers=[event for event in tail if root in event['outputs'] and event['call_id']in evaluation_calls]
                if len(producers)!=1:raise ValueError('Source checkpoint needs its unique terminal layout transport')
                event,=producers
                if (event['kind']!='toLayout' or len(event['inputs'])!=1
                        or len(event['outputs'])!=1 or event['retain_option']!=1):
                    raise ValueError('Checkpoint transport through inference must preserve its literal layout-only contract')
                previous,=event['inputs']
                incoming=descriptor(previous,event['call_id'])
                outgoing=descriptor(root,event['call_id']+1)
                state_layout=read(Path(plan['original_capture']['path']).parent/'STATE_LAYOUT.json')
                if plural_state:
                    from tt_finetune.runtime.native_plural_terminal import typed_manifest,_descriptor_matches
                    lanes=[lane for lane in typed_manifest(state_layout)['lanes']if _descriptor_matches(incoming,lane)]
                    if len(lanes)!=1:raise ValueError('Actual terminal source descriptor has no unique original precision lane')
                    state_lane,=lanes
                proof=qualify_terminal_layout_transport(incoming,outgoing,
                    physical_shape=(state_lane['shape']if plural_state else state_layout['physical_optimizer_shape']),
                    state_dtype=(state_lane['dtype']if plural_state else source_state_precision(state_layout)['dtype']))
                layout=layout_defs[event['layout_wrapper_global_id']]
                image=images[layout['binary_id']]
                chain.append(dict(source_call=event['call_id'],input=previous,output=root,
                    layout=event['layout_wrapper_global_id'],retain_option=event['retain_option'],
                    layout_provenance=dict(binary_id=layout['binary_id'],program=layout['program'],
                        port=layout['input_port'],metadata=metadata[image['sha256']]),
                    state_layout=pin(Path(plan['original_capture']['path']).parent/'STATE_LAYOUT.json'),
                    **(dict(typed_state_lane=state_lane['lane'])if plural_state else {}),**proof))
                root=previous
            if chain:
                export_transport.append(dict(original_export_root=original,
                    committed_training_frontier_root=root,original_source_layout_conversions=chain,
                    physical_alias_or_identity_layout_claim=False))
        terminal_evaluation=dict(contract='SOURCE_TERMINAL_FORWARD_ONLY_EVALUATION_V1',
            source=plan['source_evaluations'if event_frames else'terminal_evaluation']['identity'],
            frames=[dict(frame=row['frame'],block=f"terminal_evaluation_{row['frame']}",
                         geometry=row['geometry'],ports=[port_contract(port)for port in row['ports']],
                         completion_index=next(index for index,op in enumerate(blocks[f"terminal_evaluation_{row['frame']}"])
                             if op['source_call']==row['scalar_readback_call']))for row,_ in evaluation_blocks],
            final_generation_bindings_are_full_source_tail_frontier=True,
            optimizer_updates=0,heldout_input_tape_not_training_cursor=True)
        if event_frames:terminal_evaluation=None
    evaluation_schedule=(build_schedule(plan,event_frames,blocks,body_source_update,port_contract)
                         if event_frames else None)
    program = dict(schema='experimental_compact_training_program_variants_v3',source=plan['source'],model=plan['model'],
        **(dict(source_optimizer_state_contract=state_contract)if state_contract is not None else{}),
        body_source_update=body_source_update,
        **variant_abi,**{source_provenance_key:pin(strict_path)},modules=module_rows,layouts=layouts,cell_labels=labels,blocks=blocks,ports=ports,
        first_bindings=[],steady_bindings=[],final_bindings=[],first_step_final_bindings=[],
        completion_indices=dict(first=completion(rows[0],blocks['first']),body=completion(canonical[0],blocks['body'])),
        completion_keep_cells=dict(first=[],body=[]),initializers=initializers,
        source_initializer_recipe_proof=streamed_proof,
        source_terminal_role_correspondence=terminal_role_proofs,
        CPU_initializer_source=pin(plan['HOST_boundary_word_file']),
        initial_optimizer_step=plan.get('initial_optimizer_step',0),resume_identity=plan.get('resume_identity'),
        scalar_module=dict(definition=scalar_definition,qualified_component=pin(component_path),
            identical_full_executed_image_present_in_current_source=not bool(plan.get('optimizer_data_contract')),
            contract=plan.get('optimizer_data_contract','QUALIFIED_FIXED_COUNTER_SCALARS_V1'),
            archived_component_purpose=('PRIVATE_COMPLETION_ANCHOR_LAYOUT_ONLY'if plan.get('optimizer_data_contract')else'QUALIFIED_COUNTER_NUMERICS')),decay_factory=decay_factory,
        **(dict(optimizer_data_inputs=plan['optimizer_data_inputs'])if 'optimizer_data_inputs'in plan else{}),
        **(dict(ordinal_inputs=plan['ordinal_inputs'])if 'ordinal_inputs'in plan else{}),
        **(dict(source_frozen_parameters=plan['source_frozen_parameters']['identity'])if 'source_frozen_parameters'in plan else{}),
        **(dict(terminal_evaluation=terminal_evaluation)if terminal_evaluation else{}),
        **(dict(evaluation_schedule=evaluation_schedule)if evaluation_schedule else{}),
        **(dict(source_checkpoint_export_transport=export_transport)if export_transport else{}),
        variant_schedule=dict(version=1,startup=startup_schedule,cycle=cycle_schedule,
            minimum_runtime_steps=prefix,retention='CONSERVATIVE_ALL_DEFINED_CELLS;NO_ALIAS_CREDIT',
            startup_final_bindings=final_bindings[rows[prefix-1]['step']],
            startup_final_bindings_by_step={str(row['step']):final_bindings[row['step']]for row in rows[:prefix]}),
        trace_replay=False,numerical_images_modified=False,all_submit_inputs_MAY_READ_WRITE=True,
        no_physical_alias_or_readonly_credit=True,bootstrap_cached_HOST_inputs=cache_contracts,
        initialization_CPU_constant_contracts=CPU_initialization_contracts,
        bootstrap_cache_input_cells_retained_through_device_close=sorted(cache_cells),
        experimental_cache_free_instance_normalization=plan['experimental_cache_free_instance_normalization'],
        physical_fit_memory_ownership_numerics_and_performance_NOT_accepted=True,
        context='ISOLATED_MULTIVARIANT_PROTOTYPE;NOT_PUBLIC_DEFAULT_FULL_LIFECYCLE_OR_AOT')

    if source_layout_path is None:
        # Keep the original serialized contract for original captures. These
        # are only absent/empty annotations or the original fixed-scalar default;
        # no instruction, input, initializer, layout or owner is removed.
        program.pop('body_source_update', None)
        if program.get('initial_optimizer_step') == 0:
            program.pop('initial_optimizer_step')
        if program.get('resume_identity') is None:
            program.pop('resume_identity', None)
        for key in ('initialization_CPU_constant_contracts',
                    'source_initializer_recipe_proof',
                    'source_terminal_role_correspondence'):
            if not program.get(key):
                program.pop(key, None)
        if not plan.get('optimizer_data_contract'):
            program['scalar_module'].pop('contract', None)
            program['scalar_module'].pop('archived_component_purpose', None)
        if prefix == 1:
            program['variant_schedule'].pop('startup_final_bindings_by_step', None)
    return program


def qualify_cpu_initializer(binary_id, program, operation, document, blocks, events):
    """Original one-shot initializer contract from the accepted engine.

    Port of modular_initialization_CPU_contract_2400.validate, used by
    emit_final_initialization_CPU_program_2485. CPU work stays in original
    initialization, with all cached HOST input owners pinned through close.
    """
    assert operation['type_type'] == 'CpuOp'
    assert program['private'], 'CPU_OPERATION_IN_PUBLIC_TRAINING_PROGRAM'
    if not program['inputs'] and not operation['type']['ins']:
        return None
    assert operation['type']['ins'], 'UNCLASSIFIED_INPUT_DEPENDENT_CPU_INITIALIZER'
    assert operation['type']['func_name'].startswith('cpu_hoisted_const_eval_')
    assert all(p['desc']['layout']['memory_desc']['storage_type'] == 'Host'
               for p in operation['type']['ins']), 'CPU_INITIALIZER_DEVICE_INPUT'
    index, = [i for i, p in enumerate(document['programs']) if p is program]
    callers = [(p, op) for p in document['programs'] for op in p['operations']
               if op['type_type'] == 'LoadCachedOp' and op['type']['program_idx'] == index]
    assert len(callers) == 1, 'CPU_INITIALIZER_CALLER_NOT_UNIQUE'
    parent, cached = callers[0]
    assert cached['type'].get('inputs'), 'CPU_INITIALIZER_INPUT_BINDING_MISSING'
    contract = qualify(binary_id, parent, cached, document, blocks, events)
    assert contract['private_callee'] == index
    assert not any(e['kind'] == 'submit' and e['binary_id'] == binary_id and e['program'] == index
                   for e in events), 'PRIVATE_CPU_INITIALIZER_CALLED_DIRECTLY'
    return dict(**contract, CPU_function=operation['type']['func_name'],
                CPU_input_shapes=[p['desc']['shape'] for p in operation['type']['ins']],
                one_shot_initialization_NOT_evolving_CPU_training=True,
                numerical_image_and_original_call_order_unchanged=True)


def geometry_abi(real,*,rank,envelope=None,adapter_geometry=None):
    """Describe only literal source-observed physical port layouts.

    Envelope storage does not pad a numerical body. Each source frame and body
    remains tied to its own exact port contract; equal dimensions never imply
    that different tensor layouts can be substituted.
    """
    from tt_finetune.runtime.native_adapter_geometry import validate_rank
    validate_rank(rank,adapter_geometry)
    if real.get('gradient_accumulation_steps',1)>1:
        from tt_finetune.runtime.native_update_contract import update_window_abi
        return update_window_abi(real,rank=rank,envelope=envelope,adapter_geometry=adapter_geometry)
    variants=[];seen={};frames=[];role_order=None
    from tt_finetune.runtime.native_prepared_data import NativeDataContract
    for index,frame in enumerate(real['frames'],1):
        if frame['step']!=index:
            raise ValueError('Native source geometry frames are not consecutive')
        ports=[{key:value[key]for key in ('role','bytes','itemsize','data_type_enum','shape','stride')}
               for value in frame['ports']]
        ids=[port for port in ports if port['role']=='input_ids']
        if len(ids)!=1 or len(ids[0]['shape'])!=2:
            raise ValueError('Native geometry requires one actual integer input shape')
        batch,sequence=ids[0]['shape'];geometry=dict(R=rank,B=batch,S=sequence)
        capabilities={'compact_attention_context_v1','attention_mask_v1'}
        contract=NativeDataContract.from_program(dict(geometry=geometry,ports=ports),
            attention_mask='explicit',capabilities=capabilities)
        roles=tuple(item[0]for item in contract.ports)
        if role_order is not None and roles!=role_order:
            raise ValueError('Native geometry must preserve the actual ordered input roles')
        role_order=roles;key=(batch,sequence)
        if key in seen:
            slot=seen[key]
            if variants[slot]['ports']!=ports:
                raise ValueError('Native source geometry changed its physical layout')
        else:
            slot=len(variants);seen[key]=slot;variants.append(dict(geometry=geometry,ports=ports))
        frames.append(dict(step=index,variant=slot))
    if not variants:raise ValueError('Native geometry requires actual source frames')
    observed=dict(R=rank,B=max(row['geometry']['B']for row in variants),
        S=max(row['geometry']['S']for row in variants))
    envelope=observed if envelope is None else dict(envelope)
    if (set(envelope)!={'R','B','S'}or envelope['R']!=rank
            or any(type(envelope[axis])is not int or envelope[axis]<observed[axis]for axis in ('B','S'))):
        raise ValueError('Native requested geometry envelope excludes literal source work')
    if len(variants)==1 and envelope==observed:
        return dict(geometry=observed,**(dict(adapter_geometry=adapter_geometry)if adapter_geometry is not None else{}))
    return dict(geometry=envelope,geometry_variants=variants,source_geometry_frames=frames,
        **(dict(adapter_geometry=adapter_geometry)if adapter_geometry is not None else{}))


def qualify_terminal_layout_transport(incoming,outgoing,*,physical_shape,state_dtype='torch.bfloat16'):
    """An original layout conversion is transport, never an alias assumption.

    Retain both descriptors: TILE and ROW_MAJOR have different physical
    owners. Only unchanged source-typed state may cross this explicit seam.
    """
    table={'torch.bfloat16':('BFloat16',2),'torch.float32':('Float32',4)}
    if state_dtype not in table:raise ValueError('Terminal transport has no original state precision')
    descriptor_type,width=table[state_dtype]
    left=copy.deepcopy(incoming);right=copy.deepcopy(outgoing)
    for descriptor in (left,right):
        memory=descriptor['layout']['memory_desc']
        if (memory['data_type']!=descriptor_type or memory['storage_type']!='Device'
                or memory['memory_config']!={'tensor_memory_layout':'Interleaved','buffer_type':'DRAM'}
                or memory['tile_shape']not in ({'x':32,'y':32},{'x':1,'y':1})):
            raise ValueError('Terminal layout transport requires unchanged typed interleaved DRAM state')
    logical_left={key:value for key,value in left.items()if key!='layout'}
    logical_right={key:value for key,value in right.items()if key!='layout'}
    layouts=[]
    for descriptor in (left,right):
        layout=copy.deepcopy(descriptor['layout'])
        del layout['memory_desc']['tile_shape'];layouts.append(layout)
    if (logical_left!=logical_right or layouts[0]!=layouts[1]
            or left['shape']!=list(physical_shape) or left['local_shape']!=list(physical_shape)
            or len(physical_shape)!=2 or any(type(n)is not int or n<32 or n%32 for n in physical_shape)):
        raise ValueError('Terminal layout transport changes the original logical state')
    return dict(input_descriptor=left,output_descriptor=right,
                physical_optimizer_shape=list(physical_shape),physical_optimizer_bytes=physical_shape[0]*physical_shape[1]*width,
                actual_layout_conversion_retained=True,dtype_cast_or_numerical_operation=False)


def terminal_state_port(program, steps):
    if type(steps) is not int or steps < 1:
        raise ValueError('positive integral completed-step count required')
    tail = program['blocks']['finalization']
    defined, external = set(), set()
    for op in tail:
        external.update(set(op.get('inputs', ())) - defined)
        defined.update(op.get('outputs', ()))
    if len(external) != 1 or not any(op['kind'] == 'to_host' for op in tail):
        raise ValueError('one explicit original exported-state root required')
    export_root = next(iter(external))
    schedule = program.get('variant_schedule')
    if schedule is not None:
        startup = schedule['startup']
        if steps <= len(startup) and str(steps)in schedule.get('startup_final_bindings_by_step',{}):
            bindings=schedule['startup_final_bindings_by_step'][str(steps)]
            branch='startup_final_bindings_by_step'
            block='first'if steps==1 else startup[steps-2]['block']
        elif steps == len(startup) + 1:
            bindings = schedule['startup_final_bindings']
            branch = 'startup_final_bindings'
            block = 'first' if steps == 1 else startup[-1]['block']
        elif steps > len(startup) + 1 and schedule['cycle']:
            index = (steps - len(startup) - 2) % len(schedule['cycle'])
            selected = schedule['cycle'][index]
            bindings, block = selected['final_bindings'], selected['block']
            branch = f'cycle[{index}].final_bindings'
        else:
            raise ValueError('intermediate startup terminal contract unavailable')
    else:
        bindings = program['first_step_final_bindings' if steps == 1 else 'final_bindings']
        block = 'first' if steps == 1 else 'body'
        branch = 'first_step_final_bindings' if steps == 1 else 'final_bindings'
    training_root=export_root
    transport=[]
    if not any(binding['destination']==export_root for binding in bindings):
        candidates=[row for row in program.get('source_checkpoint_export_transport',())
                    if row['original_export_root']==export_root]
        if len(candidates)!=1:
            raise ValueError('unique terminal cell binding required')
        proof,=candidates
        current=export_root
        for edge in proof['original_source_layout_conversions']:
            if (edge['output']!=current or edge['actual_layout_conversion_retained']is not True
                    or edge['retain_option']!=1):
                raise ValueError('Terminal checkpoint layout transport changed')
            layout=read(edge['state_layout']['path'])
            if pin(edge['state_layout']['path'])!=edge['state_layout']:
                raise ValueError('Terminal checkpoint physical-state layout changed')
            from tt_finetune.runtime.native_state_dtype import source_state_precision
            qualify_terminal_layout_transport(edge['input_descriptor'],edge['output_descriptor'],
                physical_shape=layout['physical_optimizer_shape'],
                state_dtype=source_state_precision(layout)['dtype'])
            metadata=edge['layout_provenance']['metadata']
            if pin(metadata['path'])!=metadata:
                raise ValueError('Terminal checkpoint layout metadata changed')
            evaluation_blocks=({row['block']for row in program['evaluation_schedule']['sites']}
                if 'evaluation_schedule'in program else
                {row['block']for row in program['terminal_evaluation']['frames']})
            candidates=[op for block in evaluation_blocks for op in program['blocks'][block]
                        if op['source_call']==edge['source_call']]
            if (len(candidates)!=1 or candidates[0]['kind']!='toLayout'
                    or candidates[0]['inputs']!=[edge['input']] or candidates[0]['outputs']!=[edge['output']]
                    or candidates[0]['layout']!=edge['layout'] or candidates[0]['retain_option']!=1):
                raise ValueError('Terminal checkpoint transport differs from actual inference operations')
            current=edge['input']
        if current!=proof['committed_training_frontier_root']:
            raise ValueError('Terminal checkpoint transport omits its original source frontier')
        training_root=current;transport=proof['original_source_layout_conversions']
    matches = [b for b in bindings if b['destination'] == training_root]
    if len(matches) != 1 or matches[0]['kind'] != 'cell':
        raise ValueError('unique terminal cell binding required')
    # These are parallel bindings: resolve one edge from the pre-binding state,
    # not a recursive walk through other destinations in this same binding list.
    owner = matches[0]['source']
    writes = [(index, op) for index, op in enumerate(program['blocks'][block])
              if owner in op.get('outputs', ())]
    if not writes or writes[-1][1]['kind'] != 'submit':
        raise ValueError('terminal owner has no completed numerical producer')
    index, producer = writes[-1]
    return dict(steps=steps, original_export_root=export_root, terminal_owner=owner,
                committed_training_frontier_root=training_root,
                original_checkpoint_layout_transport=transport,
                parallel_phi_scope='COMMITTED_TRAINING_FRONTIER_ONLY',
                selected_final_binding=matches[0], selected_branch=branch,
                producer_block=block, producer_event=index,
                producer_binary=producer['binary_id'], parallel_phi_one_edge=True)


def verify_source_numerical_payloads(program, lineage, *, capture_root):
    """Adapt recorded Source image locations to the shared continuity verifier."""
    root = Path(capture_root).resolve(strict=True)
    rows = lineage['immutable_binaries']
    images = {row['binary_id']: (root / 'binaries' / row['filename'], None) for row in rows}
    if len(images) != len(rows):
        raise ValueError('Repeated captured numerical image identity')
    return _verify_numerical_payloads(program, images, root=root)


def verify_compiled_numerical_payloads(program, compiled_images, *, compiler_root):
    """Verify transformations against the compiler's sealed fresh image roster."""
    root = Path(compiler_root).resolve(strict=True)
    images = {}
    for image in compiled_images:
        binary_id = image['binary_id']
        if binary_id in images:
            raise ValueError('Repeated compiled numerical image identity')
        path = Path(image['path'])
        images[binary_id] = (path, {'path': str(path), 'sha256': image['sha256']})
    result = _verify_numerical_payloads(program, images, root=root)
    result['schema'] = 'COMPILED_NUMERICAL_IMAGE_CONTINUITY_V1'
    for record in result['images']:
        record['compiler_image'] = record.pop('source_image')
        if record['continuity'] == 'EXACT_UNCHANGED_SOURCE_IMAGE':
            record['continuity'] = 'EXACT_UNCHANGED_COMPILER_IMAGE'
    return result


def _verify_numerical_payloads(program, images, *, root):
    """Check original creator/normalizer composition by literal ancestry."""
    if 'experimental_epoch_disjoint_reset_targets' in program:
        from .preparation_lifetimes import verify_disjoint_epoch_reset_targets
        verify_disjoint_epoch_reset_targets(program)
    if 'original_optimization_composition'in program:
        from .optimization_continuity import verify_original_composition
        original,proof=verify_original_composition(program)
        if 'original_optimization_composition'in original:
            raise ValueError('Cyclic original optimization source ancestry')
        result=_verify_numerical_payloads(original, images, root=root)
        result['original_optimization_composition']=proof
        return result
    from tt_finetune.runtime.native_input_tape import digest as sha
    proofs={}
    for initializer in program.get('initializers',{}).values():
        item=initializer.get('literal_module_proof')
        if item is None:continue
        if sha(item['path'])!=item['sha256']:raise ValueError('Source numerical relocation proof changed')
        proof=json.loads(Path(item['path']).read_text());bid=proof['original_image']['binary_id']
        previous=proofs.setdefault(bid,(item,proof))
        if previous!=(item,proof):raise ValueError('Conflicting original numerical image authorities')
    normalized={}
    for item in program.get('ABI_variant_proofs',()):
        if sha(item['path'])!=item['sha256']:raise ValueError('Normalized numerical ancestry proof changed')
        proof=json.loads(Path(item['path']).read_text())
        normalized[proof['variant']['sha256']]=item
    from .preparation_lifetimes import original_static_tile_ancestors, verify_original_static_tile
    static_tiles=original_static_tile_ancestors(program)
    from .update_workspace import original_update_workspace_lineage
    update_workspace, _ = original_update_workspace_lineage(program)

    def creator_ancestor(module,proof):
        current=module['image'];original=proof['original_image']
        if (original['binary_id']!=current['binary_id'] or sha(original['path'])!=original['sha256']
                or proof.get('retained_noncreation_operations_and_all_original_payload_exact')is not True):
            raise ValueError('Creator ancestry does not bind its original numerical image')
        offset=proof['source_payload_offset']
        if type(offset)is not int or offset<=0:raise ValueError('Invalid original numerical payload offset')
        original_path=Path(original['path'])
        if Path(current['path']).stat().st_size!=offset+original_path.stat().st_size:
            raise ValueError('Derived image contains unaccounted numerical payload')
        with Path(current['path']).open('rb')as after,original_path.open('rb')as before:
            after.seek(offset)
            while block:=before.read(1024*1024):
                if after.read(len(block))!=block:raise ValueError('Original numerical payload bytes changed')
        old=proof['original_metadata']
        if sha(old['path'])!=old['sha256']or sha(module['metadata']['path'])!=module['metadata']['sha256']:
            raise ValueError('Numerical operation table metadata changed')
        before=json.loads(Path(old['path']).read_text());after=json.loads(Path(module['metadata']['path']).read_text())
        kept=proof['kept_operation_indices'];original_root=proof['original_root_program']
        if (after['schema_hash']!=before['schema_hash']
                or after['programs'][0]['operations']!=[before['programs'][0]['operations'][i]for i in kept]
                or after['programs'][original_root]!=before['programs'][0]
                or after['programs'][1:len(before['programs'])]!=before['programs'][1:]):
            raise ValueError('Retained source numerical operation tables changed')
        return dict(image=original,metadata=old)

    records=[]
    for module in program['modules']:
        bid=module['image']['binary_id']
        current=update_workspace.get(bid,module)
        source, expected = images[current['image']['binary_id']]
        if not source.resolve(strict=True).is_relative_to(root):
            raise ValueError('Source numerical image escaped its capture' if expected is None
                             else 'Compiled numerical image escaped its artifact directory')
        source_pin = pin(source)
        if expected is not None and source_pin != expected:
            raise ValueError('Compiled numerical image changed after emission')
        seen=set();ancestry={}
        if bid in update_workspace:
            ancestry['original_update_workspace_abi_exact']=True
        while True:
            image=current['image']
            if sha(image['path'])!=image['sha256']:raise ValueError('Prepared numerical image changed')
            if image['sha256']==source_pin['sha256']:break
            if image['sha256']in seen:raise ValueError('Cyclic numerical ancestry')
            seen.add(image['sha256'])
            normalization=normalized.get(image['sha256'])
            if normalization is not None:
                from .normalization import verify_prefix
                current=verify_prefix(current,normalization)
                ancestry.update(normalized_input_ABI_proof=normalization,
                    original_normalized_prefix_payload_and_operation_tables_exact=True)
                continue
            static_tile=static_tiles.get(image['sha256'])
            if static_tile is not None:
                current=verify_original_static_tile(current,static_tile)
                ancestry['original_static_layout_abi_exact']=True
                continue
            if bid in proofs and 'creator_proof'not in ancestry:
                item,proof=proofs[bid]
                current=creator_ancestor(current,proof)
                ancestry['creator_proof']=item
                continue
            variants=[row for row in program.get('qualified_kernel_variants',())if row['binary_id']==bid]
            if variants:
                if len(variants)!=1:raise ValueError('Ambiguous qualified numerical variant')
                from tt_finetune.runtime.native_kernel_variants import verify_qualified_kernel_variant
                ancestry.update(verify_qualified_kernel_variant(current,source,variants[0]))
                break
            raise ValueError('Changed numerical image has no source-preserving creator or normalized-prefix proof')
        continuity=ancestry.pop('continuity',None)or('ORIGINAL_PAYLOAD_AND_RETAINED_OPERATION_TABLES_EXACT'if ancestry else'EXACT_UNCHANGED_SOURCE_IMAGE')
        records.append(dict(binary_id=bid,source_image=source_pin,prepared_image=module['image'],continuity=continuity,**ancestry))
    return dict(schema='SOURCE_NUMERICAL_IMAGE_CONTINUITY_V1',images=records,
        independent_OriginalTT_FULL_claimed=False,numerical_algorithms_unchanged=True)

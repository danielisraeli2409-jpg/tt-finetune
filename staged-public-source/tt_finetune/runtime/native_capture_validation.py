"""Original source capture byte/provenance gates, without qualification wrappers."""
from collections import Counter
import math
import sys
SUPPORTED={"getLayout","toLayout","submit","create_owned_host","create_borrowed_host","borrow_host_alias","aggregate_host_shards","to_host","memcpy_tensor"}

def analyze(observation,start_label=None,end_label=None):
    assert not observation['recording_failed']
    assert not observation['retains_runtime_tensor_handles']
    events=sorted(observation['events'],key=lambda e:e['call_id'])
    assert len({e['call_id'] for e in events})==len(events)
    nodes=[];slots=[];latest={};unresolved=[];first_inputs={};event_nodes={}
    def make(wrapper,node,origin):
        old=latest.get(wrapper)
        slot=len(slots)
        slots.append(dict(slot=slot,wrapper=wrapper,producer_node=node,origin=origin,
            recording_wrapper_generation=0 if old is None else slots[old]['recording_wrapper_generation']+1))
        latest[wrapper]=slot;return slot
    for event in events:
        assert event['kind'] in SUPPORTED and not event['real_exception']
        assert event['start_HOST_steady_ns']<=event['end_HOST_steady_ns']
        if event['kind']=='getLayout':continue
        index=len(nodes);inputs=[]
        for wrapper in event['inputs']:
            if wrapper not in latest:
                slot=make(wrapper,None,'UNKNOWN_MISSING_OBSERVED_PRODUCER')
                unresolved.append(dict(wrapper=wrapper,slot=slot,first_use_call=event['call_id'],kind=event['kind']))
            inputs.append(latest[wrapper]);first_inputs.setdefault(wrapper,event['call_id'])
        kind=event['kind'];origin={
            'create_owned_host':'OWNED_HOST_COPY_FROM_EXTERNAL_CALLER',
            'create_borrowed_host':'CALLER_OWNED_HOST_MEMORY;VALUE_MAY_CHANGE_BEFORE_UPLOAD',
            'borrow_host_alias':'HOST_STORAGE_ALIAS;OWNED_PARENT_MUST_OUTLIVE_CONSUMERS',
            'aggregate_host_shards':'HOST_AGGREGATION_MAY_ALIAS_ORDERED_INPUT_SHARDS',
            'toLayout':'EXPLICIT_LAYOUT_RESULT;PHYSICAL_ALIAS_UNKNOWN',
            'submit':'ORIGINAL_OPAQUE_NUMERICAL_MODULE_OUTPUT',
            'to_host':'HOST_TRANSFER_RESULT;ORIGINAL_FLAGS_PRESERVED',
            'memcpy_tensor':'DESTINATION_CONTENT_GENERATION;FULL_COPY'}[kind]
        if kind in ('create_owned_host','create_borrowed_host'):assert not inputs and len(event['outputs'])==1
        if kind=='borrow_host_alias':assert len(inputs)==len(event['outputs'])==1
        if kind=='memcpy_tensor':
            assert len(inputs)==2 and event['outputs']==[event['inputs'][1]]
        after={};outputs=[]
        for wrapper in event['outputs']:
            if wrapper not in after:after[wrapper]=make(wrapper,index,origin)
            outputs.append(after[wrapper])
        dependencies=sorted({slots[s]['producer_node'] for s in inputs if slots[s]['producer_node'] is not None})
        node=dict(node=index,call_id=event['call_id'],kind=kind,inputs=inputs,outputs=outputs,
            data_dependencies=dependencies,host_interval=[event['start_HOST_steady_ns'],event['end_HOST_steady_ns']],
            physical_device_completion='UNKNOWN;API_return_is_not_a_device_finish_event',
            alias_and_mutation_semantics=origin,source_event=event)
        nodes.append(node);event_nodes[event['call_id']]=index
    result=dict(schema='experimental_wrapper_lineage_provenance_v1',nodes=nodes,slots=slots,
        unresolved_inputs=unresolved,API_counts=dict(Counter(e['kind'] for e in events)),
        physical_storage_aliases_complete=False,opaque_module_input_mutations='UNQUALIFIED',
        named_state_data_and_scalar_roles='UNQUALIFIED',execution_enabled=False,
        host_pointer_numbers_NOT_used_as_value_or_storage_identity=True,
        no_closed_training_or_numerical_acceptance=True)
    if start_label is None:return result
    assert end_label is not None
    markers={m['label']:m for m in observation['markers']}
    start,end=markers[start_label],markers[end_label]
    assert start['inflight']==end['inflight']==0,'HOST_API_WINDOW_NOT_CLOSED'
    begin,finish=start['next_call'],end['next_call'];assert begin<finish
    window=[e for e in events if begin<=e['call_id']<finish]
    # Recompute the old observer's external set IN THIS SAME PROCESS. IDs from
    # a different capture are never joined, even for equal shapes or words.
    seen=set();direct_roots={}
    for event in window:
        if event['kind'] not in ('toLayout','submit'):continue
        for wrapper in event['inputs']:
            if wrapper not in seen:direct_roots.setdefault(wrapper,event['call_id'])
        seen.update(event['outputs'])
    rows=[];categories=Counter()
    for wrapper,call in direct_roots.items():
        node=nodes[event_nodes[call]]
        pair=next((s for s in node['inputs'] if slots[s]['wrapper']==wrapper),None);assert pair is not None
        producer=slots[pair]['producer_node']
        if producer is None:category='UNKNOWN_MISSING_PUBLIC_PRODUCER'
        else:
            parent=nodes[producer]
            if parent['call_id']<begin:category='VALUE_OR_STATE_DEFINED_BEFORE_STEP_WINDOW'
            elif parent['kind'] in ('create_owned_host','create_borrowed_host'):
                category='HOST_INPUT_OR_SCRATCH_CREATED_WITHIN_WINDOW;SEMANTIC_ROLE_UNKNOWN'
            else:category='IN_WINDOW_WRAPPER_PRODUCER_PREVIOUSLY_UNOBSERVED'
        categories[category]+=1
        rows.append(dict(wrapper=wrapper,first_use_call=call,input_slot=pair,
            producer_node=producer,classification=category,
            logical_role='UNKNOWN_UNTIL_NAMED_STATE_INPUT_BINDING'))
    result.update(window=dict(start_call=begin,end_call=finish,
        labels=[start_label,end_label],API_counts=dict(Counter(e['kind'] for e in window)),
        old_boundary_external_root_count=len(rows),root_provenance_categories=dict(categories),roots=rows,
        closed_HOST_API_window=True,physical_device_completion_NOT_implied=True))
    return result

def validate(observation,word_bytes):
    assert observation['schema']=='experimental_public_HOST_boundary_payload_lineage_v1'
    assert not observation['recording_failed'] and not observation['captures_device_intermediate_payloads']
    assert not observation['retains_runtime_tensor_handles']
    assert not observation['adds_waits_readbacks_or_numerical_operations']
    events=sorted(observation['events'],key=lambda e:e['call_id'])
    assert [e['call_id'] for e in events]==list(range(len(events)))
    defined=set();layouts=set();offset=0;creators=[];expected=[]
    interned=observation.get('payload_reuse_requires_complete_byte_comparison',False)
    assert type(interned) is bool
    seen_ranges=set();logical_bytes=0;reused_bytes=0;reuses=0
    for e in events:
        assert not e['real_exception'] and e['concurrent_calls_on_entry']==1
        assert all(w in defined for w in e['inputs']),'MISSING_OR_FUTURE_VALUE_PRODUCER'
        k=e['kind'];assert k in ('create_owned_host','create_borrowed_host','getLayout','toLayout','submit','to_host')
        ps=e['host_payloads']
        if k=='getLayout':
            assert e['layout_wrapper_global_id'] not in layouts
            layouts.add(e['layout_wrapper_global_id']);assert not ps
        elif k.startswith('create_'):
            assert len(ps)==1 and len(e['outputs'])==1 and not e['inputs'] and not e['null_host_data']
            p=ps[0];assert p['role']=='HOST_CREATOR_ARGUMENTS'
            assert (e['data_type_enum'],e['itemsize']) in ((2,2),(0,4),(12,4),(14,8),(18,1))
            assert e['data_type_enum'] not in (14,18) or k=='create_owned_host','INT64_MUST_USE_ORIGINAL_OWNED_CONVERSION'
            assert e['shape'] and len(e['shape'])==len(e['stride'])
            volume=1
            for d,s in zip(reversed(e['shape']),reversed(e['stride']),strict=True):
                assert d>0 and s==volume;volume*=d
            # Preserve the accepted engine's recorded-file / ABI extent bound
            # (prepare_family_final_sized_HOST_plan_1523). The prototype 1 GiB
            # per-creator limit was never a physical capacity constraint.
            assert p['bytes']==volume*e['itemsize'] and 0<p['bytes']<=min(sys.maxsize,word_bytes)
            assert all(p[x]==e[x] for x in ('shape','stride','itemsize','data_type_enum'))
            creators.append(dict(call_id=e['call_id'],wrapper=e['outputs'][0],**p))
        elif k=='toLayout':
            assert len(e['inputs'])==len(e['outputs'])==1
            assert e['layout_wrapper_global_id'] in layouts and e['retain_option'] in (-1,0,1) and not ps
        elif k=='to_host':
            assert e['blocking'] and len(e['inputs'])==1 and len(ps)==len(e['outputs'])
            for i,p in enumerate(ps):
                assert p['role']=='ORIGINAL_BLOCKING_TO_HOST_OUTPUT' and p['port']==i and p['wrapper']==e['outputs'][i]
                assert p['bytes']==math.prod(p['shape'])*p['itemsize']<=1<<30
                expected.append(dict(call_id=e['call_id'],**p))
        else:assert not ps
        for p in ps:
            start,size=p['offset'],p['bytes']
            assert type(start) is int and type(size) is int and 0<=start<=word_bytes and 0<size<=word_bytes-start
            if interned and (start,size) in seen_ranges:
                reused_bytes+=size;reuses+=1
            else:
                assert start==offset,'UNPROVEN_OR_PARTIALLY_OVERLAPPING_PAYLOAD_REUSE'
                if interned:
                    seen_ranges.add((start,size))
                offset+=size
            logical_bytes+=size
        defined.update(e['outputs'])
    assert offset==word_bytes==observation['host_boundary_payload_bytes']
    if interned:
        assert logical_bytes==observation['host_payload_logical_bytes']
        assert reused_bytes==observation['host_payload_reused_bytes'] and reuses==observation['host_payload_exact_reuses']
    ir=analyze(observation);assert not ir['unresolved_inputs']
    return events,creators,expected,ir

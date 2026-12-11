"""Lower a complete, ordered query recurrence to one device-owned KV region.

The original query partials cease to be observable intermediate values. Prove
their consumers are only views and the literal scalar/add recurrence before
replacing it. Keep every original dQ operation and genuine completion cut.
"""
import copy,struct
from collections import defaultdict
from compile_variant_completion_liveness_685 import compile_liveness,backward
from plan_streamed_owner_retirement_1678 import simulate
from whole_query_statistics_linker_3250 import full_inputs
from prepare_dq_scale_passthrough_3279 import proof as update_proof

CONTRACT='DEVICE_OWNED_ORDERED_QUERY_KV_RECURRENCE_V1'
def zero_module(doc):
    root=doc['programs'][0]
    if root['inputs'] or any(o['type_type']!='LoadCachedOp' for o in root['operations']):return False
    private={p['name']:p for p in doc['programs'][1:]}
    for op in root['operations']:
        sub=private.get(op['type']['callee_name'])
        if not sub or sub['inputs']:return False
        full=[o['type'] for o in sub['operations'] if o['type_type']=='FullOp']
        if len(full)!=1 or any(o['type_type'] not in ('GetDeviceOp','FullOp') for o in sub['operations']):return False
        value=full[0]
        if value.get('dtype')!='Float32' or value.get('fill_value_type')!='FP':return False
        if struct.pack('<f',value['fill_value']['value'])!=b'\0'*4:return False
        if any(r['global_id'] not in [o['global_id'] for o in op['type']['outputs']] for r in root['outputs']):return False
    return bool(root['operations'])

def view_sources(doc):
    root=doc['programs'][0];nodes={r['global_id']:i for i,r in enumerate(root['inputs'])}
    if not all(o['type_type'] in ('ReshapeOp','DeallocateOp') for o in root['operations']):return None
    for op in root['operations']:
        if op['type_type']=='DeallocateOp':
            assert not op['type']['force'];continue
        data=op['type'];source=data['in'];target=data['out']
        assert source['global_id'] in nodes
        # This is an identity view, never a conversion or numerical operation.
        assert source['desc']['layout']==target['desc']['layout']
        nodes[target['global_id']]=nodes[source['global_id']]
    return [nodes[r['global_id']] for r in root['outputs']]

def link(program,adjoints,resident_module,resident_ports,updates,metadata):
    assert program['all_submit_inputs_MAY_READ_WRITE'] and program['no_physical_alias_or_readonly_credit'] and not program['trace_replay']
    p=copy.deepcopy(program);modules={m['image']['binary_id']:m for m in program['modules']}
    assert resident_module['image']['binary_id'] not in modules
    zeros={bid for bid,doc in metadata.items() if zero_module(doc)}
    views={bid:view_sources(doc) for bid,doc in metadata.items()}
    records=[];remaps={};changes=0;discarded=0
    for block,seq in program['blocks'].items():
        definitions={};groups=defaultdict(list)
        for i,e in enumerate(seq):
            spec=adjoints.get(e.get('binary_id'))
            if e['kind']=='submit' and spec and spec['phase']=='dkdv':
                common,preps,logical=full_inputs(e,spec['new_ports'],spec['geometry'],definitions,modules,metadata)
                key=tuple(common+logical[4:7]);groups[key].append(dict(index=i,event=e,spec=spec,logical=logical,preparations=preps))
            for c in e['outputs']:definitions[c]=(i,e)
        selected={};owners={};candidate_cells=set()
        for owner,(key,rows) in enumerate(groups.items()):
            rows.sort(key=lambda r:r['spec']['geometry']['query_start']);g=rows[0]['spec']['geometry'];q=g['query_tokens'];s=g['tokens']
            assert [r['spec']['geometry']['query_start'] for r in rows]==list(range(0,s,q)),'INCOMPLETE_RESIDENT_KV_QUERY_COVERAGE'
            assert all({k:v for k,v in r['spec']['geometry'].items() if k!='query_start'}=={k:v for k,v in g.items() if k!='query_start'} for r in rows)
            first,last=rows[0]['index'],rows[-1]['index']
            assert first==min(r['index'] for r in rows) and last==max(r['index'] for r in rows),'QUERY_EPOCH_EXECUTION_ORDER'
            assert not any(set(e['outputs'])&set(key) for e in seq[first:last+1]),'FULL_QUERY_STATE_GENERATION_MUTATED'
            first_outputs=[rows[0]['event']['outputs'][i] for i in rows[0]['spec']['new_ports']['logical_outputs']]
            assert not any(set(e['outputs'])&set(first_outputs) for e in seq[first+1:last+1]),'RESIDENT_OUTPUT_LABEL_REDEFINED'
            owners[owner]=dict(geometry=g,first=first,last=last,final_flat_cells=first_outputs,updates=[],rows=rows)
            for r in rows:
                selected[r['index']]=(owner,r)
                if r['index']!=first:candidate_cells.update(r['logical'][7:])
            records.append(dict(block=block,owner=owner,full_QKV_dY_statistics_cells=list(key),original_query_epochs=len(rows),
                first_event=first,last_event=last,final_flat_cells=first_outputs,reference_query_tokens=q,
                intermediate_partial_consumers='PROVEN_ONLY_VIEWS_AND_ORIGINAL_SCALE_ADD_RECURRENCE',
                first_accumulator='ORIGINAL_POSITIVE_FP32_ZERO',per_RISC_terminal_FIFO_ownership='COMPUTE_PRIVATE_32_36;WRITER_ONLY_37_38'))
        aliases={};roles={};result=[];mapping=[];original_to_result={}
        # Roles always describe ORIGINAL generations. Aliases describe the new
        # graph, and are killed on every redefinition (cell labels are not SSA).
        for i,original in enumerate(seq):
            mapping.append(len(result));e=copy.deepcopy(original);e['inputs']=[aliases.get(c,c) for c in original['inputs']]
            incoming=[roles.get(c) for c in original['inputs']];outroles=[None]*len(original['outputs'])
            emit=True
            if i in selected:
                owner,row=selected[i];spec=row['spec'];g=spec['geometry'];state=owners[owner]
                for logical_role,port in zip(('dk_partial','dv_partial'),spec['new_ports']['logical_outputs'],strict=True):
                    outroles[port]=(logical_role,owner,g['query_start'])
                if i==state['first']:
                    logical=row['logical']
                    common=list(next(key for key,rows in groups.items() if rows[0] is row))
                    values=common+logical[7:]
                    assert len(values)==9
                    inputs=[None]*9;outputs=[None]*2
                    for c,at in zip(values,resident_ports['logical_inputs'],strict=True):inputs[at]=aliases.get(c,c)
                    for c,at in zip(state['final_flat_cells'],resident_ports['logical_outputs'],strict=True):outputs[at]=c
                    assert outputs==original['outputs'],'RESIDENT_OUTPUT_ABI_REORDER_REQUIRES_EXPLICIT_MAP'
                    e.update(binary_id=resident_module['image']['binary_id'],inputs=inputs,outputs=outputs)
                else:emit=False
            elif e['kind']=='toLayout':
                assert len(incoming)==len(outroles)==1;outroles=incoming
            elif e['kind']=='submit':
                bid=e['binary_id'];spec=adjoints.get(bid)
                if spec and spec['phase']=='dq':
                    logical=[original['inputs'][at] for at in spec['new_ports']['logical_inputs']]
                    keys=[key for key,rs in groups.items() if key[4:]==tuple(logical[4:7])]
                    assert len(keys)==1,'DQ_AND_KV_STATS_OWNER_DIFFER'
                    owner=next(oid for oid,state in owners.items() if tuple(state['rows'][0]['logical'][4:7])==keys[0][4:])
                    assert len(outroles)==1;outroles=[('dq_partial',owner,spec['geometry']['query_start'])]
                elif bid in zeros:outroles=[('positive_zero',)]*len(outroles)
                elif bid in updates and any(r and r[0]=='dk_partial' for r in incoming):
                    update=updates[bid];proof=update['proof'];root=metadata[bid]['programs'][0]
                    oldids=[x['global_id'] for x in root['inputs']]
                    binary={o['type']['out']['global_id']:o['type'] for o in root['operations'] if o['type_type']=='EltwiseBinaryOp'}
                    dkadd=binary[root['outputs'][1]['global_id']];dvadd=binary[root['outputs'][2]['global_id']]
                    at=[proof[k] for k in ('DQ_input','DK_partial_input','DV_partial_input')]
                    picked=[incoming[x] for x in at];assert all(picked)
                    owner,start=picked[0][1:];state=owners[owner];q=state['geometry']['query_tokens']
                    assert picked==[(role,owner,start) for role in ('dq_partial','dk_partial','dv_partial')],'SCALE_ADD_PARTIAL_OWNER_MISMATCH'
                    for role,op in (('dk_accumulator',dkadd),('dv_accumulator',dvadd)):
                        previous=incoming[oldids.index(op['lhs']['global_id'])]
                        assert previous==(('positive_zero',) if start==0 else (role,owner,start-q)),'ORDERED_QUERY_ACCUMULATOR_CONTEXT_CHANGED'
                    assert start==len(state['updates'])*q,'DUPLICATED_OR_REORDERED_SCALE_ADD'
                    state['updates'].append(i);e.update(binary_id=update['module']['image']['binary_id'],inputs=[e['inputs'][a] for a in at])
                    outroles=[None,('dk_accumulator',owner,start),('dv_accumulator',owner,start)];changes+=1
                elif views.get(bid) is not None:outroles=[incoming[a] for a in views[bid]]
                else:
                    for role in incoming:
                        if not role or role[0]=='positive_zero':continue
                        assert role[0] in ('dk_accumulator','dv_accumulator') and role[2]==owners[role[1]]['geometry']['tokens']-owners[role[1]]['geometry']['query_tokens'],('UNREPRESENTED_INTERMEDIATE_NUMERICAL_CONSUMER',block,i,bid,role)
            else:
                assert not any(role and role[0]!='positive_zero' for role in incoming),('UNREPRESENTED_INTERMEDIATE_BOUNDARY',block,i,e['kind'])
            for cell,role in zip(original['outputs'],outroles,strict=True):
                aliases.pop(cell,None);roles.pop(cell,None)
                if role:roles[cell]=role
            if not emit:
                owner,row=selected[i];final=owners[owner]['final_flat_cells']
                for logical_out,at in enumerate(row['spec']['new_ports']['logical_outputs']):aliases[original['outputs'][at]]=final[logical_out]
            else:original_to_result[i]=len(result);result.append(e)
        mapping.append(len(result))
        for state in owners.values():assert len(state['updates'])==len(state['rows']),'MISSING_ORIGINAL_QUERY_SCALE_ADD'
        # Only selected pure destination preparations can disappear. Never a
        # numerical operation, dynamic batch or genuine completion operation.
        creators={c:(i,e) for i,e in enumerate(seq) for c in e['outputs'] if e['kind'] in ('create_borrowed_host','create_owned_host','toLayout')}
        candidates=set();todo=list(candidate_cells)
        while todo:
            item=creators.get(todo.pop())
            if not item:continue
            i,e=item
            if i in candidates:continue
            assert 'dynamic_role' not in e
            candidates.add(i);todo.extend(e['inputs'])
        possible={original_to_result[i] for i in candidates if i in original_to_result}
        live=set();removed=set()
        for j in range(len(result)-1,-1,-1):
            e=result[j]
            if j in possible and not set(e['outputs'])&live:removed.add(j);continue
            live.difference_update(e['outputs']);live.update(e['inputs'])
        remaps[block]=[n-sum(r<n for r in removed) for n in mapping]
        p['blocks'][block]=[e for j,e in enumerate(result) if j not in removed];discarded+=len(removed)
    assert records and changes
    for block,index in p['completion_indices'].items():p['completion_indices'][block]=remaps[block][index]
    for field in ('owner_completion_retirement','pre_backward_completion_retirement'):
        for point in p[field]['points']:point['before_event']=remaps[point['block']][point['before_event']]
    for row in p['variant_schedule']['startup']+p['variant_schedule']['cycle']:row['completion_index']=remaps[row['block']][row['completion_index']]
    p['modules'].append(copy.deepcopy(resident_module))
    p['modules'].extend(copy.deepcopy(row['module']) for row in updates.values())
    p=compile_liveness(p)
    assert p['completion_keep_cells']==program['completion_keep_cells'],'TRAINING_BOUNDARY_STATE_CHANGED'
    for old,new in zip(program['variant_schedule']['startup']+program['variant_schedule']['cycle'],p['variant_schedule']['startup']+p['variant_schedule']['cycle'],strict=True):
        assert old['completion_keep_cells']==new['completion_keep_cells'],'VARIANT_BOUNDARY_STATE_CHANGED'
    pins=set(p['bootstrap_cache_input_cells_retained_through_device_close']);assert not pins,'UNREPRESENTED_BOOTSTRAP_PIN'
    exits={'first':set(p['completion_keep_cells']['first']),'body':set(p['completion_keep_cells']['body'])}
    for row in p['variant_schedule']['startup']+p['variant_schedule']['cycle']:exits[row['block']]=set(row['completion_keep_cells'])
    exits['initialization']=backward(p['blocks']['first'],exits['first'])|pins
    at={name:{} for name in p['blocks']}
    for point in p['owner_completion_retirement']['points']:at[point['block']][point['before_event']]=point
    for block,points in at.items():
        if not points:continue
        live=set(exits[block]);seq=p['blocks'][block]
        for i in range(len(seq),-1,-1):
            if i in points:points[i]['keep_cells']=sorted(live|pins)
            if i:live.difference_update(seq[i-1]['outputs']);live.update(seq[i-1]['inputs'])
    assert not p['pre_backward_completion_retirement']['points']
    simulations=[simulate(p,n) for n in (4,8)]
    p['experimental_resident_query_KV']=dict(contract=CONTRACT,whole_step_HOST_autonomy=False,
        ordered_original_query_scale_add_on_device=True,one_KV_program_per_owner=True,original_genuine_completion_locations_preserved=True)
    review=dict(contract=CONTRACT,owners=records,simulations=simulations,transformed_scale_add_calls=changes,
        removed_dead_pure_destination_preparations=discarded,all_training_boundary_loss_RNG_optimizer_live_sets_preserved=True,
        existing_CQ_cuts_preserved_with_recomputed_liveness=True,no_readonly_or_physical_alias_credit=True,
        original_query_group_rounding_and_order_preserved=True,whole_step_HOST_autonomy=False,
        physical_peak_and_model_exactness_and_speedup='PENDING_HARDWARE')
    return p,review

"""Replace independently owned query dQ chunks with one full-query owner.

Preserve the literal scalar Multiply and all post-concat BF16/GQA operations.
Source labels describe generations, not SSA values. No physical alias or
read-only lifetime credit is inferred, and genuine CQ cuts remain intact.
"""
import copy
from collections import defaultdict
from compile_variant_completion_liveness_685 import compile_liveness,backward
from plan_streamed_owner_retirement_1678 import simulate
from whole_query_statistics_linker_3250 import full_inputs
from resident_kv_training_linker_3281 import view_sources

CONTRACT='UNIFORM_REFERENCE_WHOLE_QUERY_DQ_WITH_LITERAL_SDK_TAIL_V1'
def link(program,adjoints,statistics,resident_dq,full_ports,reshape,scale,view_rewrites,updates,tails,metadata):
    assert program['all_submit_inputs_MAY_READ_WRITE'] and program['no_physical_alias_or_readonly_credit'] and not program['trace_replay']
    p=copy.deepcopy(program);modules={m['image']['binary_id']:m for m in program['modules']}
    next_cell=max(p['cell_labels'])+1;call=max((e.get('source_call') or 0) for seq in p['blocks'].values() for e in seq)+1
    records=[];remaps={};changed_updates=changed_tails=removed_pure=0
    pure_views={bid:view_sources(doc) for bid,doc in metadata.items()}
    def fresh():
        nonlocal next_cell
        c=next_cell;next_cell+=1;p['cell_labels'].append(c);return c
    def submit(module,inputs,outputs):
        nonlocal call
        call+=1;return dict(kind='submit',binary_id=module['image']['binary_id'],program=0,inputs=inputs,outputs=outputs,source_call=call)
    for block,seq in program['blocks'].items():
        definitions={};groups=defaultdict(list)
        for i,e in enumerate(seq):
            spec=adjoints.get(e.get('binary_id'))
            if e['kind']=='submit' and spec and spec['phase']=='dq':
                common,preps,logical=full_inputs(e,spec['new_ports'],spec['geometry'],definitions,modules,metadata)
                key=tuple(common+logical[4:7]);origins=[definitions[c] for c in key[4:]]
                assert all(x==origins[0] for x in origins),'STATISTICS_GENERATION_DIFFERS'
                si,se=origins[0];assert se['binary_id']==statistics['module']['image']['binary_id']
                values=[se['outputs'][at] for at in statistics['ports']['logical_outputs']]
                assert values[1:]==list(key[4:]);unused=values[0]
                assert not any(unused in event['inputs'] for event in seq[si+1:]),'ATTENTION_DESTINATION_NOT_UNUSED'
                assert not any(unused in event['outputs'] for event in seq[si+1:]),'UNUSED_DESTINATION_GENERATION_REDEFINED'
                groups[key].append(dict(index=i,event=e,spec=spec,logical=logical,preparations=preps,unused_destination=unused))
            for c in e['outputs']:definitions[c]=(i,e)
        selected={};owners={}
        for owner,(key,rows) in enumerate(groups.items()):
            rows.sort(key=lambda r:r['spec']['geometry']['query_start']);g=rows[0]['spec']['geometry'];q=g['query_tokens'];s=g['tokens']
            assert [r['spec']['geometry']['query_start'] for r in rows]==list(range(0,s,q)),'WHOLE_DQ_QUERY_COVERAGE_INCOMPLETE'
            assert [r['index'] for r in rows]==sorted(r['index'] for r in rows),'WHOLE_DQ_ORIGINAL_QUERY_ORDER_CHANGED'
            assert all({k:v for k,v in r['spec']['geometry'].items() if k!='query_start'}=={k:v for k,v in g.items() if k!='query_start'} for r in rows)
            first,last=rows[0]['index'],rows[-1]['index']
            assert not any(set(e['outputs'])&set(key) for e in seq[first:last+1]),'FULL_QUERY_SOURCE_GENERATION_MUTATED'
            assert len({r['unused_destination'] for r in rows})==1
            flat,four,scaled=fresh(),fresh(),fresh()
            owners[owner]=dict(key=key,rows=rows,geometry=g,first=first,last=last,flat=flat,four=four,scaled=scaled,updates=[],tails=[])
            for row in rows:selected[row['index']]=(owner,row)
            records.append(dict(block=block,owner=owner,full_span_source_statistic_cells=list(key),original_queries=len(rows),
                reference_query_tokens=q,first_event=first,last_event=last,unused_statistics_destination=rows[0]['unused_destination'],
                full_DQ_cells=[flat,four,scaled],numerical_context='ORIGINAL_QUERY_K_PHASES;PHYSICAL_FULL_SPAN_SEPARATE',
                full_DQ_raw_then_literal_SDK_reshape_scale_then_unchanged_BF16_GQA_tail=True))
        roles={};aliases={};result=[];mapping=[]
        for i,original in enumerate(seq):
            mapping.append(len(result));incoming=[roles.get(c) for c in original['inputs']];e=copy.deepcopy(original)
            e['inputs']=[aliases.get(c,c) for c in original['inputs']];outroles=[None]*len(original['outputs']);emit=True;assign_aliases={}
            if i in selected:
                owner,row=selected[i];state=owners[owner];assert len(outroles)==1
                outroles=[('partial',owner,row['spec']['geometry']['query_start'])];emit=False
                if i==state['first']:
                    logical=list(state['key'])+[row['unused_destination']];inputs=[None]*8
                    for c,at in zip(logical,full_ports['logical_inputs'],strict=True):inputs[at]=aliases.get(c,c)
                    assert full_ports['logical_outputs']==[0]
                    result.extend([submit(resident_dq,inputs,[state['flat']]),submit(reshape,[state['flat']],[state['four']]),submit(scale,[state['four']],[state['scaled']])])
            elif e['kind']=='toLayout':outroles=incoming
            elif e['kind']=='submit':
                bid=e['binary_id']
                if bid in view_rewrites and any(incoming):
                    spec=view_rewrites[bid];oldroles=[incoming[at] for at in pure_views[bid]]
                    dq=[r for r in oldroles if r]
                    assert len(dq)==1 and dq[0][0]=='partial','UNREPRESENTED_DQ_RESHAPE_USER'
                    assert not any(incoming[at] for at in spec['proof']['selected_ports']),'DQ_PORT_WAS_NOT_REMOVED'
                    e.update(binary_id=spec['module']['image']['binary_id'],inputs=[e['inputs'][at] for at in spec['proof']['selected_ports']],
                        outputs=[e['outputs'][at] for at in spec['proof']['selected_ports']]);outroles=oldroles
                elif bid in updates and any(incoming):
                    # The current update root has one literal DQ Multiply and
                    # two explicitly passed-through completed KV outputs.
                    root=metadata[bid]['programs'][0]
                    assert len(root['inputs'])==len(root['outputs'])==3
                    assert root['outputs'][1:]==root['inputs'][1:] and incoming[0] and not any(incoming[1:])
                    role,owner,start=incoming[0];assert role=='partial'
                    state=owners[owner];assert start==len(state['updates'])*state['geometry']['query_tokens'],'DQ_SCALE_QUERY_ORDER_CHANGED'
                    state['updates'].append(i);outroles=[('scaled',owner,start),None,None];emit=False
                    assign_aliases={original['outputs'][at]:e['inputs'][at] for at in (1,2)};changed_updates+=1
                elif bid in tails and any(incoming):
                    spec=tails[bid];ordered=spec['proof']['ordered_query_input_ports'];picked=[incoming[at] for at in ordered]
                    assert all(picked),'MISSING_ORIGINAL_DQ_CONCAT_CHUNK';owner=picked[0][1];state=owners[owner];g=state['geometry']
                    assert picked==[('scaled',owner,start) for start in range(0,g['tokens'],g['query_tokens'])],'DQ_CONCAT_ORDER_OR_GENERATION_DIFFERS'
                    assert not any(incoming[at] for at in spec['proof']['retained_input_ports']),'DQ_ROLE_IN_KV_TAIL'
                    state['tails'].append(i);assert len(state['tails'])==1
                    e.update(binary_id=spec['module']['image']['binary_id'],inputs=[state['scaled']]+[e['inputs'][at] for at in spec['proof']['retained_input_ports']]);changed_tails+=1
                elif pure_views.get(bid) is not None:outroles=[incoming[at] for at in pure_views[bid]]
                else:assert not any(incoming),('UNREPRESENTED_DQ_NUMERICAL_CONSUMER',block,i,bid,incoming)
            else:assert not any(incoming),('UNREPRESENTED_DQ_BOUNDARY',block,i,e['kind'])
            # Only original generations get semantic roles; actual full DQ
            # values have fresh cells and never impersonate missing chunks.
            for c,role in zip(original['outputs'],outroles,strict=True):
                aliases.pop(c,None);roles.pop(c,None)
                if role:roles[c]=role
            aliases.update(assign_aliases)
            if emit:result.append(e)
        mapping.append(len(result))
        for state in owners.values():
            assert len(state['updates'])==len(state['rows']) and len(state['tails'])==1,'WHOLE_DQ_CONSUMER_PROOF_INCOMPLETE'
        # Dead pure layout/view preparation is removable; numerical submits,
        # dynamic factories and all explicit completion events are retained.
        exit_live=set(program['completion_keep_cells'].get(block,[]))
        for row in program['variant_schedule']['startup']+program['variant_schedule']['cycle']:
            if row['block']==block:exit_live.update(row['completion_keep_cells'])
        if block=='initialization':exit_live=backward(p['blocks']['first'],set(program['completion_keep_cells']['first']))
        live=set(exit_live);removed=set()
        for j in range(len(result)-1,-1,-1):
            e=result[j];pure=e['kind']=='toLayout' or (e['kind'] in ('create_owned_host','create_borrowed_host') and 'dynamic_role' not in e)
            if e['kind']=='submit' and e['binary_id'] in metadata:
                ops=metadata[e['binary_id']]['programs'][0]['operations']
                pure=bool(ops) and all(o['type_type'] in ('SliceOp','ReshapeOp','DeallocateOp') and not(o['type_type']=='DeallocateOp' and o['type']['force']) for o in ops)
            if block=='initialization':pure=False
            if pure and not set(e['outputs'])&live:removed.add(j);continue
            live.difference_update(e['outputs']);live.update(e['inputs'])
        remaps[block]=[n-sum(j<n for j in removed) for n in mapping]
        p['blocks'][block]=[e for j,e in enumerate(result) if j not in removed];removed_pure+=len(removed)
    assert records and changed_updates and changed_tails
    for b,i in p['completion_indices'].items():p['completion_indices'][b]=remaps[b][i]
    for field in ('owner_completion_retirement','pre_backward_completion_retirement'):
        for row in p[field]['points']:row['before_event']=remaps[row['block']][row['before_event']]
    for row in p['variant_schedule']['startup']+p['variant_schedule']['cycle']:row['completion_index']=remaps[row['block']][row['completion_index']]
    new_modules=[resident_dq,reshape,scale]+[v['module'] for v in view_rewrites.values()]+[v['module'] for v in tails.values()]
    assert len({r['image']['binary_id'] for r in new_modules})==len(new_modules)
    assert not set(modules)&{r['image']['binary_id'] for r in new_modules}
    p['modules'].extend(copy.deepcopy(new_modules));p['cell_labels']=sorted(set(p['cell_labels']));p=compile_liveness(p)
    assert p['completion_keep_cells']==program['completion_keep_cells'],'TRAINING_BOUNDARY_STATE_CHANGED'
    for old,new in zip(program['variant_schedule']['startup']+program['variant_schedule']['cycle'],p['variant_schedule']['startup']+p['variant_schedule']['cycle'],strict=True):
        assert old['completion_keep_cells']==new['completion_keep_cells'],'VARIANT_BOUNDARY_STATE_CHANGED'
    pins=set(p['bootstrap_cache_input_cells_retained_through_device_close']);assert not pins
    exits={'first':set(p['completion_keep_cells']['first']),'body':set(p['completion_keep_cells']['body'])}
    for row in p['variant_schedule']['startup']+p['variant_schedule']['cycle']:exits[row['block']]=set(row['completion_keep_cells'])
    exits['initialization']=backward(p['blocks']['first'],exits['first'])
    at={b:{} for b in p['blocks']}
    for point in p['owner_completion_retirement']['points']:at[point['block']][point['before_event']]=point
    for b,points in at.items():
        if not points:continue
        live=set(exits[b]);seq=p['blocks'][b]
        for i in range(len(seq),-1,-1):
            if i in points:points[i]['keep_cells']=sorted(live)
            if i:live.difference_update(seq[i-1]['outputs']);live.update(seq[i-1]['inputs'])
    assert not p['pre_backward_completion_retirement']['points']
    simulations=[simulate(p,n) for n in (4,8)]
    p['experimental_whole_query_DQ']=dict(contract=CONTRACT,whole_step_HOST_autonomy=False,original_query_reduction_context_preserved=True,
        per_block_owners={b:sum(r['block']==b for r in records) for b in p['blocks']},literal_full_span_SDK_scalar_and_final_BF16_GQA=True)
    return p,dict(contract=CONTRACT,owners=records,simulations=simulations,removed_chunk_scale_calls=changed_updates,
        replaced_concat_tail_calls=changed_tails,removed_dead_pure_preparations=removed_pure,
        all_training_boundary_loss_RNG_optimizer_live_sets_preserved=True,existing_CQ_locations_preserved_with_recomputed_liveness=True,
        no_physical_alias_or_readonly_credit=True,no_fake_chunk_values_or_numerical_fallback=True,
        whole_step_HOST_autonomy=False,actual_peak_full_model_exactness_and_speedup='PENDING_HARDWARE')

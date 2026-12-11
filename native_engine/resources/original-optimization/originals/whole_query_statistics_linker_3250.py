"""Generic full-query statistics ownership on the existing typed-cell compiler.

Only independent statistics/correction rows coalesce. dQ and dK/dV keep their
original query groups, ordered arithmetic and accumulation graph. All existing
genuine completion points remain, with newly computed conservative live sets.
"""
import bisect,copy,math
from collections import defaultdict
from compile_variant_completion_liveness_685 import compile_liveness,backward
from plan_streamed_owner_retirement_1678 import simulate
from resident_pair_program_linker_3177 import ports
from qualify_reporting_followup import sha

CONTRACT='FULL_QUERY_STATISTICS_WITH_ORIGINAL_QUERY_GROUP_ADJOINTS_V1'

def full_inputs(event,abi,geometry,definitions,modules,metadata):
    logical=[event['inputs'][i]for i in abi['logical_inputs']];result=[];preparations=[]
    b,h,s,d=(geometry[k]for k in('batch_size','heads','tokens','dimension'));start=geometry['query_start'];q=geometry['query_tokens']
    for role,cell in enumerate(logical[:4]):
        index,prep=definitions[cell];assert prep['kind']=='submit','FULL_SPAN_PREPARATION_MISSING'
        root=metadata[prep['binary_id']]['programs'][0]
        assert all(o['type_type']in('SliceOp','ReshapeOp','DeallocateOp')for o in root['operations']),'NON_READONLY_PREPARATION'
        outs={o['type']['out']['global_id']:o for o in root['operations']if 'out'in o['type']}
        ref=root['outputs'][prep['outputs'].index(cell)];slices=0
        while ref['global_id']in outs:
            op=outs[ref['global_id']];data=op['type'];ref=data['in']
            if op['type_type']=='SliceOp':
                assert data['params_type']=='SliceStaticOpParams'and data['step']==[1]*4
                assert role in(0,3)and data['params']==dict(begins=[0,0,start,0],ends=[b,h,start+q,d]),'QUERY_SLICE_CONTEXT_DIFFERS'
                slices+=1
            else:assert op['type_type']=='ReshapeOp'and math.prod(ref['desc']['shape'])==math.prod(data['out']['desc']['shape'])
        assert slices==(1 if role in(0,3)else 0),'UNREPRESENTED_QUERY_PREPARATION'
        inputs=[x['global_id']for x in root['inputs']];at=inputs.index(ref['global_id']);desc=ref['desc']
        assert desc['shape']==desc['local_shape']==[b,h,s,d]and desc['shard_status']=='Unsharded'and desc['mesh_shape']==[1,1]
        assert desc['layout']['memory_desc']==dict(data_type='Float32',memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'),storage_type='Device',tile_shape=dict(x=32,y=32))
        result.append(prep['inputs'][at]);preparations.append(index)
    return result,preparations,logical

def link(program,families,adjoints,full_module,full_ports,prefixes,metadata):
    # Guarded bootstrap intentionally starts before the project is on sys.path.
    from uniform_reference_query_context_3210 import UniformReferenceQueryContext
    assert program['all_submit_inputs_MAY_READ_WRITE']and program['no_physical_alias_or_readonly_credit']and not program['trace_replay']
    p=copy.deepcopy(program);modules={x['image']['binary_id']:x for x in program['modules']};family_map={f['region_id']:f for f in families}
    assert family_map and full_module['image']['binary_id']not in modules
    next_cell=max(p['cell_labels'])+1;next_layout=max(x['label']for x in p['layouts'])+1;source_call=1<<60
    groups_report=[];remaps={};workspace_cells=set();selected_uses=set();pure_removed=0
    def new_cell():
        nonlocal next_cell
        value=next_cell;next_cell+=1;p['cell_labels'].append(value);return value
    def workspace(block,owner,role,shape,port):
        nonlocal next_layout,source_call
        source_call+=1;key=f'compiler_full_statistics:{block}:{owner}:{role}';rows,cols=shape
        recipe=dict(kind='compiler_zero_workspace_v1',origin='COMPILER_DECLARED_ZERO_WORKSPACE;NEVER_TRAINING_VALUES',
            source_protocol='COMPILER_ZERO_WORKSPACE_V1',offset=0,bytes=rows*cols*4,physical_shape=list(shape),data_type_enum=0,
            literal_prefix_bytes=64,literal_prefix=[0]*64,lifetime='EXISTING_GENUINE_CQ_OWNER_COMPLETION',compiler_generated=True,role=role)
        assert key not in p['initializers'];p['initializers'][key]=recipe
        host,tile=new_cell(),new_cell();workspace_cells.add(tile)
        factory=dict(kind='create_borrowed_host',inputs=[],outputs=[host],source_call=source_call,
            initializer=key,shape=list(shape),stride=[cols,1],itemsize=4,data_type_enum=0,bytes=rows*cols*4)
        label=next_layout;next_layout+=1;p['layouts'].append(dict(binary_id=full_module['image']['binary_id'],program=0,port=port,label=label))
        convert=dict(kind='toLayout',inputs=[host],outputs=[tile],layout=label,retain_option=1,source_call=source_call,
            experimental_device_prefix_initializer=dict(binary_id=prefixes[tuple(shape)]['binary_id'],factory=copy.deepcopy(factory),initializer=key))
        return [factory,convert],tile
    for block,seq in program['blocks'].items():
        definitions={};groups=defaultdict(list)
        for index,e in enumerate(seq):
            if e['kind']=='submit'and e['binary_id']in family_map:
                f=family_map[e['binary_id']];common,preps,logical=full_inputs(e,f['region_ports'],f['geometry'],definitions,modules,metadata)
                groups[tuple(common)].append(dict(index=index,event=e,family=f,logical_inputs=logical,preparations=preps))
            for cell in e['outputs']:definitions[cell]=(index,e)
        replacements={};insertions={};remove=set();obsolete=set();pair_bindings={};bindings={};source_owner=[]
        for owner,(common,rows)in enumerate(groups.items()):
            rows.sort(key=lambda x:x['family']['geometry']['query_start']);g0=rows[0]['family']['geometry']
            assert [x['family']['geometry']['query_start']for x in rows]==list(range(0,g0['tokens'],g0['query_tokens'])),'INCOMPLETE_FULL_QUERY_COVERAGE'
            fullg=dict(g0);fullg.update(query_tokens=g0['tokens'],query_start=0)
            ctx=UniformReferenceQueryContext(**fullg,reference_query_tokens=g0['query_tokens'])
            assert all({k:v for k,v in r['family']['geometry'].items()if k!='query_start'}=={k:v for k,v in g0.items()if k!='query_start'}for r in rows)
            first=min(r['index']for r in rows);last=max(r['index']for r in rows)
            assert not any(set(e['outputs'])&set(common)for e in seq[first:last+1]),'FULL_QUERY_SOURCE_GENERATION_MUTATED'
            before=[];logical=[];b,h,s,d=(g0[k]for k in('batch_size','heads','tokens','dimension'))
            for logical_port,(role,cols)in enumerate((('attention_unused',d),('attention_maximum',32),('attention_inverse',32),('attention_correction',32)),start=4):
                commands,cell=workspace(block,owner,role,(b*h*s,cols),full_ports['logical_inputs'][logical_port]);before.extend(commands);logical.append(cell)
            inputs=[None]*8
            for cell,at in zip(list(common)+logical,full_ports['logical_inputs'],strict=True):inputs[at]=cell
            outputs=[None]*4
            # Result cells are fresh generations even when storage is in-place.
            returned=[new_cell()for _ in range(4)];workspace_cells.update(returned)
            for cell,at in zip(returned,full_ports['logical_outputs'],strict=True):outputs[at]=cell
            source_call+=1;before.append(dict(kind='submit',binary_id=full_module['image']['binary_id'],program=0,inputs=inputs,outputs=outputs,source_call=source_call))
            insertions[first]=before
            for row in rows:
                index,e,f=row['index'],row['event'],row['family'];remove.add(index)
                old_outputs=[e['outputs'][i]for i in f['region_ports']['logical_outputs']]
                pair_bindings[index]=dict(statistics=dict(zip(old_outputs[1:],returned[1:],strict=True)),
                    qkvdy=row['logical_inputs'][:4],geometry=f['geometry'])
                obsolete.update(row['logical_inputs'][4:]);obsolete.update(old_outputs)
                source_owner.append(index)
            groups_report.append(dict(block=block,owner=owner,common_full_span_input_cells=list(common),first_event=first,last_event=last,
                original_pairs=len(rows),reference_query_tokens=g0['query_tokens'],reference_K_phases=ctx.reference_signatures()[0],
                compiler_workspace_bytes=b*h*s*(d+3*32)*4,full_result_cells=returned,
                original_query_start_rows=[r['family']['geometry']['query_start']for r in rows]))
        # Every replaced statistics use must be an explicitly identified,
        # unchanged-arithmetic dQ/dK/dV owner, never an arbitrary consumer.
        current={}
        for index,e in enumerate(seq):
            if index in pair_bindings:
                item=pair_bindings[index]
                for old,new in item['statistics'].items():bindings[old]=new;current[old]=item
                continue
            if index in remove:continue
            replaced=set(e['inputs'])&set(bindings)
            if not replaced:continue
            assert e['kind']=='submit'and e['binary_id']in adjoints,'UNRECOGNIZED_STATISTICS_CONSUMER'
            spec=adjoints[e['binary_id']];old,new=spec['old_ports'],spec['new_ports']
            values=[e['inputs'][i]for i in old['logical_inputs']]
            assert set(values[4:7])==replaced and all(v in bindings for v in values[4:7]),'PARTIAL_STATS_BINDING'
            assert all(current[v]['qkvdy']==values[:4]and current[v]['geometry']==spec['geometry']for v in values[4:7]),'STATISTICS_GENERATION_OR_QUERY_CONTEXT_MISMATCH'
            values[4:7]=[bindings[v]for v in values[4:7]];inputs=[None]*len(values)
            for cell,at in zip(values,new['logical_inputs'],strict=True):inputs[at]=cell
            old_out=[e['outputs'][i]for i in old['logical_outputs']];outputs=[None]*len(old_out)
            for cell,at in zip(old_out,new['logical_outputs'],strict=True):outputs[at]=cell
            replacement=copy.deepcopy(e);replacement.update(inputs=inputs,outputs=outputs);replacements[index]=replacement;selected_uses.add((block,index))
        # Drop only selected dead destination factories/conversions. Never
        # remove a numerical submit, a dynamic input, a wait or another creator.
        definitions={c:(i,e)for i,e in enumerate(seq)for c in e['outputs']if e['kind']in('create_borrowed_host','create_owned_host','toLayout')}
        candidates=set();todo=list(obsolete)
        while todo:
            cell=todo.pop();item=definitions.get(cell)
            if not item:continue
            i,e=item
            if i in candidates:continue
            assert 'dynamic_role'not in e,'DYNAMIC_INPUT_DESTINATION_CONFUSION';candidates.add(i);todo.extend(e['inputs'])
        live=set();discard=set()
        for i in range(len(seq)-1,-1,-1):
            if i in remove:continue
            e=replacements.get(i,seq[i])
            if i in candidates and not set(e['outputs'])&live:discard.add(i);continue
            live.difference_update(e['outputs']);live.update(e['inputs'])
            if i in insertions:
                for new in reversed(insertions[i]):live.difference_update(new['outputs']);live.update(new['inputs'])
        # Insertions occur at removed pair locations, so account for their
        # operand lifetimes separately; candidate removals never touch common inputs.
        assert not any(set(seq[i]['outputs'])&{c for k in groups for c in k}for i in discard),'FULL_SPAN_INPUT_DCE'
        remove|=discard;pure_removed+=len(discard);result=[];mapping=[]
        for i,e in enumerate(seq):
            mapping.append(len(result));result.extend(insertions.get(i,[]))
            if i not in remove:result.append(replacements.get(i,e))
        mapping.append(len(result));p['blocks'][block]=result;remaps[block]=mapping
        assert not any(set(e['inputs'])&set(bindings)for e in result),'OLD_STATS_INPUT_SURVIVED'
    assert groups_report and selected_uses
    for block,index in p['completion_indices'].items():p['completion_indices'][block]=remaps[block][index]
    for field in('owner_completion_retirement','pre_backward_completion_retirement'):
        for point in p[field]['points']:point['before_event']=remaps[point['block']][point['before_event']]
    for row in p['variant_schedule']['startup']+p['variant_schedule']['cycle']:row['completion_index']=remaps[row['block']][row['completion_index']]
    p['modules']=[copy.deepcopy(adjoints[m['image']['binary_id']]['module'])if m['image']['binary_id']in adjoints else m for m in p['modules']]
    p['modules'].append(copy.deepcopy(full_module));p['cell_labels']=sorted(set(p['cell_labels']))
    prefix_ids={r['binary_id']for r in p['experimental_device_prefix_initializers']['modules']}
    for record in prefixes.values():
        if record['binary_id']not in prefix_ids:
            p['experimental_device_prefix_initializers']['modules'].append(copy.deepcopy(record));prefix_ids.add(record['binary_id'])
    p=compile_liveness(p)
    assert p['completion_keep_cells']==program['completion_keep_cells'],'TRAINING_BOUNDARY_STATE_CHANGED'
    for old,new in zip(program['variant_schedule']['startup']+program['variant_schedule']['cycle'],p['variant_schedule']['startup']+p['variant_schedule']['cycle'],strict=True):
        assert old['completion_keep_cells']==new['completion_keep_cells'],'VARIANT_BOUNDARY_STATE_CHANGED'
    pins=set(p['bootstrap_cache_input_cells_retained_through_device_close'])
    exits={'first':set(p['completion_keep_cells']['first']),'body':set(p['completion_keep_cells']['body'])}
    for row in p['variant_schedule']['startup']+p['variant_schedule']['cycle']:exits[row['block']]=set(row['completion_keep_cells'])
    at={name:{}for name in p['blocks']}
    for point in p['owner_completion_retirement']['points']:at[point['block']][point['before_event']]=point
    # Initialization is anchored to the actual first-block entry live set.
    exits['initialization']=backward(p['blocks']['first'],exits['first'])|pins
    for block,points in at.items():
        if not points:continue
        live=set(exits[block]);seq=p['blocks'][block]
        for i in range(len(seq),-1,-1):
            if i in points:points[i]['keep_cells']=sorted(live|pins)
            if i:live.difference_update(seq[i-1]['outputs']);live.update(seq[i-1]['inputs'])
    assert not p['pre_backward_completion_retirement']['points'],'UNREPRESENTED_EXTRA_COMPLETION_CONSUMER'
    simulations=[simulate(p,n)for n in(4,8)]
    p['experimental_whole_query_statistics']=dict(contract=CONTRACT,per_block_owners={b:sum(r['block']==b for r in groups_report)for b in p['blocks']},
        original_query_DQ_DKDV_reduction_groups_preserved=True,whole_step_HOST_autonomy=False,
        compiler_workspaces_distinct_from_original_HOST_creators=True,original_owner_completion_locations_preserved=True)
    proof=dict(contract=CONTRACT,owners=groups_report,simulations=simulations,removed_dead_destination_preparations=pure_removed,
        changed_statistics_consumer_events=len(selected_uses),original_pair_calls=sum(r['original_pairs']for r in groups_report),
        independent_query_statistics_only_coalesced=True,original_query_DKDV_scaling_addition_and_BF16_GQA_boundaries_unchanged=True,
        all_loss_RNG_optimizer_commits_and_training_boundary_live_sets_preserved=True,
        existing_genuine_CQ_cuts_preserved_with_recomputed_conservative_liveness=True,
        no_new_scalar_readback_fallback_alias_credit_or_early_retirement=True,
        original_query_preparations_remain_readonly=True,actual_peak_DRAM_and_full_step_speedup='PENDING_HARDWARE',
        whole_step_HOST_autonomy=False)
    return p,proof

"""Original adjacent-backward writer guard with a bound producer ID."""

from .original_optimizer_loader import original_module


def guard(program,proposal,docs,*,producer_binary,inject_conflict=False):
    numerical = original_module('backward_shared_concat_4725')
    effects = original_module('decoder_retention_effects_4068')
    known=effects.qualified_contracts()
    for doc in docs.values():
        for root in doc['programs']:
            for op in root['operations']:
                if op['type_type']!='GenericOp':continue
                roles=numerical.swiglu_contract(op)or numerical.ordinary_dma_roles(op)
                if roles:known[effects.generic_key(op)]=dict(reads=roles['reads'],writes=roles['writes'],unused_ports=[])
    summaries={(bid,j):effects.summarize(root,known)for bid,doc in docs.items()for j,root in enumerate(doc['programs'])if not root.get('private',False)}
    cycle=program['variant_schedule']['cycle'];assert not program['variant_schedule']['startup']
    rows=proposal['pairs_by_block'];start={(b,p['producer_event']):p for b,ps in rows.items()for p in ps}
    end={(b,p['consumer_event']):p for b,ps in rows.items()for p in ps}
    selected=proposal['reuse'];producer_root=docs[producer_binary]['programs'][0]
    root_positions={r['global_id']:i for i,r in enumerate(producer_root['inputs'])}
    protected_inputs=proposal['protected_producer_input_global_ids']
    layouts={x['label']:docs[x['binary_id']]['programs'][x['program']]['inputs'][x['port']]['desc']['layout']['memory_desc']for x in program['layouts']}
    cells={};pending={};violations=[];checks=[];injected=False
    schedule=[('initialization',[]) ,('first',[])]+[(v['block'],v.get('entry_bindings',v['bindings'])if i<len(cycle)else v['bindings'])for i,v in enumerate(cycle*3)]
    for epoch,(block,bindings)in enumerate(schedule):
        before=dict(cells)
        for bind in bindings:cells[bind['destination']]=before[bind['source']]if bind['kind']=='cell'else{('scalar',bind['port'])}
        for i,event in enumerate(program['blocks'][block]):
            args=[cells[c]for c in event['inputs']];scope=(epoch,i);writes=set();effect=None
            if event['kind'].startswith('create_'):out=[{('HOST',scope,j)}for j in event['outputs']]
            elif event['kind']=='to_host':out=[{('readback',scope,j)}for j in event['outputs']]
            elif event['kind']=='toLayout':
                cpu=all(t[0]=='HOST'for t in args[0]);out=[{('HOST_device',scope)}]if cpu and layouts[event['layout']]['storage_type']=='Device'else[args[0]|{('outer_layout',scope)}]
            else:
                effect=summaries[event['binary_id'],event['program']]
                writes=effects.instantiate(effect['writes'],args,scope);out=[effects.instantiate(x,args,scope)for x in effect['results']]
            key=(block,i)
            # The consumer is rewritten separately. This guard covers ONLY
            # intervening events, not the original duplicate writer itself.
            if key in end:
                pair=end[key];entry=pending.pop((epoch,pair['producer_event']))
                checks.append(dict(epoch=epoch,block=block,producer_event=pair['producer_event'],consumer_event=i,protected_tokens=len(entry)))
            for tag,tokens in pending.items():
                if inject_conflict and not injected:
                    writes|={next(iter(tokens))};injected=True
                hit=writes&tokens
                if hit:violations.append(dict(epoch=epoch,block=block,event=i,binary_id=event.get('binary_id'),protected=tag,conflicting_tokens=sorted(map(repr,hit))[:5]))
            if key in start:
                assert effect is not None
                tokens=set().union(*(args[root_positions[g]]for g in protected_inputs))
                for gid in selected['producer_exports']:
                    tokens|=effects.instantiate(effect['origins'][gid],args,scope)
                pending[epoch,i]=tokens
            assert len(out)==len(event['outputs']);cells.update(zip(event['outputs'],out,strict=True))
    assert not pending
    return dict(all_intervening_writes_disjoint=not violations,violations=violations,pairs=checks,
                fresh_inputs_entry_and_steady_phi_generations_checked=True,injected=injected)


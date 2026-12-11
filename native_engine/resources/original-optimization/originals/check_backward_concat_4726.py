"""Source-bound adjacent backward reuse proposals and generation guard.

This host stage grants no execution or allocator permission. The eventual
lowering must add explicit ports, retain them to real completion, and rerun
the normal graph liveness and physical admission checks.
"""
import collections,copy,json
from pathlib import Path
from backward_shared_concat_4725 import plan,graph,refs,swiglu_contract,ordinary_dma_roles
from decoder_retention_effects_4068 import summarize,instantiate,generic_key,qualified_contracts
from qualify_reporting_followup import save,sha
from modular_phase_resource_geometry_001 import device_bytes
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))


def pairs(events,producer=179,consumer=509):
    pending=None;result=[]
    for i,e in enumerate(events):
        if e.get('binary_id')==producer:
            assert pending is None;pending=i
        if e.get('binary_id')==consumer:
            assert pending is not None;result.append(dict(producer_event=pending,consumer_event=i));pending=None
    assert pending is None and result
    return result


def alias_pattern(*args):
    names={};out=[]
    for seq in args:
        for cell in seq:
            if cell not in names:names[cell]=len(names)
            out.append(names[cell])
    return out


def source_roots(g,gids):
    seen=set();roots=set()
    def walk(gid):
        if gid in seen:return
        seen.add(gid)
        if gid in g['root_cells']and gid not in g['definitions']:
            roots.add(gid);return
        if gid in g['dependencies']:
            for d in g['dependencies'][gid]:walk(d)
        elif gid in g['root_cells']:roots.add(gid)
    for gid in gids:walk(gid)
    return roots


def guard(program,proposal,docs,*,inject_conflict=False):
    known=qualified_contracts()
    for doc in docs.values():
        for root in doc['programs']:
            for op in root['operations']:
                if op['type_type']!='GenericOp':continue
                roles=swiglu_contract(op)or ordinary_dma_roles(op)
                if roles:known[generic_key(op)]=dict(reads=roles['reads'],writes=roles['writes'],unused_ports=[])
    summaries={(bid,j):summarize(root,known)for bid,doc in docs.items()for j,root in enumerate(doc['programs'])if not root.get('private',False)}
    cycle=program['variant_schedule']['cycle'];assert not program['variant_schedule']['startup']
    rows=proposal['pairs_by_block'];start={(b,p['producer_event']):p for b,ps in rows.items()for p in ps}
    end={(b,p['consumer_event']):p for b,ps in rows.items()for p in ps}
    selected=proposal['reuse'];producer_root=docs[179]['programs'][0]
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
                writes=instantiate(effect['writes'],args,scope);out=[instantiate(x,args,scope)for x in effect['results']]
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
                    tokens|=instantiate(effect['origins'][gid],args,scope)
                pending[epoch,i]=tokens
            assert len(out)==len(event['outputs']);cells.update(zip(event['outputs'],out,strict=True))
    assert not pending
    return dict(all_intervening_writes_disjoint=not violations,violations=violations,pairs=checks,
                fresh_inputs_entry_and_steady_phi_generations_checked=True,injected=injected)


def main():
    output=M/'BACKWARD_SHARED_CONCAT_HOST_4726.json';assert not output.exists();cases=[]
    for tag,num in (('qwen25',4698),('qwen3',4699)):
        prepared=M/f'{tag}-direct-head-tile-plan-{num}/RESULT.json';run=read(prepared);program=read(run['program']['path'])
        mods={m['image']['binary_id']:m for m in program['modules']};docs={bid:read(m['metadata']['path'])for bid,m in mods.items()}
        a,b=(docs[x]['programs'][0]for x in (179,509))
        blocks=['first']+[x['block']for x in program['variant_schedule']['cycle']]
        grouped={block:pairs(program['blocks'][block])for block in blocks}
        block=blocks[0];pair=grouped[block][0];pa,cb=(program['blocks'][block][pair[k]]for k in ('producer_event','consumer_event'))
        reuse=plan(a,b,pa['inputs'],cb['inputs']);pattern=alias_pattern(pa['inputs'],cb['inputs'])
        for block,ps in grouped.items():
            for pair in ps:
                x,y=(program['blocks'][block][pair[k]]for k in ('producer_event','consumer_event'))
                assert alias_pattern(x['inputs'],y['inputs'])==pattern,('DIFFERENT_ROOT_GENERATION_CORRESPONDENCE',tag,block,pair)
        ga=graph(a,pa['inputs'],'producer')
        roots=source_roots(ga,reuse['producer_exports'])
        generic_roots={ga['root_cells'][gid]for gid in ga['root_cells']}
        for entry in reuse['repeated_Generic_ops'].values():
            dest=entry['prior']['output_cell']
            roots.update(gid for gid,cell in ga['root_cells'].items()if cell==dest)
        proposal=dict(model=run['model'],prepared=pin(prepared),program=run['program'],producer=mods[179],consumer=mods[509],
                      reuse=reuse,pairs_by_block=grouped,protected_producer_input_global_ids=sorted(roots),
                      retained_typed_upper_bytes=sum(device_bytes({'desc':s['descriptor']})for s in reuse['seams']),
                      source_generation_pattern=pattern)
        proof=guard(program,proposal,docs)
        negative=guard(program,proposal,docs,inject_conflict=True)
        assert negative['injected']and negative['violations'],'mutating-intermediate negative escaped'
        proposal.update(generation_guard=proof,negative_mutation_guard=negative)
        cases.append(proposal)
        print(tag,reuse['elided_numeric_operations'],'seams',len(reuse['seams']),'MiB',proposal['retained_typed_upper_bytes']/2**20,'violations',len(proof['violations']),proof['violations'][:1])
    save(output,dict(status='BACKWARD_SHARED_VALUE_PROPOSALS_WITH_ACTUAL_GENERATION_GUARD;NOT_EXECUTION_PERMISSION',cases=cases,
                     source=pin(R/'backward_shared_concat_4725.py'),producer=pin(Path(__file__)),
                     no_kernel_or_production_or_runtime_change=True,actual_DRAM_peak_and_performance='UNKNOWN'))


if __name__=='__main__':main()

"""Conservative generation/alias analysis for literal decoder-prefix reuse.

Optional matmul outputs keep the destination allocation identity. Known Generic
DMA roles come only from source-and-descriptor-bound full-writer proofs. Other
Generic IO remains MAY_WRITE. No allocator permission or graph is changed.
"""
import collections,json
from pathlib import Path
from modular_shared_value_analysis_002 import digest,tensor_ids
from modular_shared_value_effects_001 import VIEW,FRESH,outputs
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))

def generic_key(op):
    p=op['type']
    return digest((p['program'],[x['desc']for x in p['io_tensors']]))

def qualified_contracts():
    census=read(M/'DECODER_PREFIX_RETENTION_CENSUS_4060.json')
    checked=read(M/'DECODER_PREFIX_WRITE_CONTRACTS_4063.json');known={}
    for row,owners in zip(census['cases'],checked['cases'],strict=True):
        root=read(row['producer']['metadata']['path'])['programs'][0]
        for contract in owners['verified_Generic_writers']:
            key=generic_key(root['operations'][contract['operation']])
            roles={k:contract[k]for k in('reads','writes','unused_ports')}
            assert key not in known or known[key]==roles
            known[key]=roles
    return known

def summarize(program,known):
    origins={r['global_id']:{('arg',j)}for j,r in enumerate(program['inputs'])}
    descriptors={r['global_id']:r['desc']for r in program['inputs']}
    writes=set();opaque=[];snapshots={}
    for i,op in enumerate(program['operations']):
        p=op['type'];kind=op['type_type'];out=outputs(op);outids={r['global_id']for r in out}
        if kind in ('GetDeviceOp','DeallocateOp'):
            if kind=='DeallocateOp':assert not p['force']
            continue
        if kind=='GenericOp':
            ids=[x['global_id']for x in p['io_tensors']]
            assert all(g in origins for g in ids)
            contract=known.get(generic_key(op))
            ports=contract['writes']if contract else range(len(ids))
            writes.update(t for j in ports for t in origins[ids[j]])
            if contract is None:opaque.append(dict(operation=i,kind=kind))
            continue
        if not out:continue
        incoming=[g for g in tensor_ids(p)if g not in outids]
        assert all(g in origins for g in incoming),(kind,incoming)
        parents=set().union(*(origins[g]for g in incoming))if incoming else set()
        optional=p.get('optional_output_tensor')
        if optional is not None:
            assert kind in ('MatmulOp','LinearOp')
            destination=optional['global_id'];assert destination in origins
            writes.update(origins[destination])
        for r in out:
            gid=r['global_id'];fresh={('fresh',i,gid)}
            if optional is not None:value=set(origins[destination])
            elif kind=='LoadCachedOp':
                assert not p['inputs'];value={('constant',p['program_hash'],gid)}
            elif kind in VIEW:value=parents|fresh
            elif kind in ('ToLayoutOp','TypecastOp'):
                old=descriptors[p['in']['global_id']]['layout']['memory_desc'];new=r['desc']['layout']['memory_desc']
                value=fresh if any(old.get(k)!=new.get(k)for k in('data_type','storage_type','tile_shape'))else parents|fresh
            elif kind in FRESH or kind in {'NamedFullOp','ArangeOp','EltwiseBinaryCompositeOp','RepeatInterleaveOp','RotaryEmbeddingOp','ScaledDotProductAttentionOp'}:
                value=fresh
            else:
                value=parents|fresh;writes.update(parents);opaque.append(dict(operation=i,kind=kind))
            origins[gid]=value;descriptors[gid]=r['desc']
    return dict(origins=origins,writes=writes,opaque=opaque,results=[origins[r['global_id']]for r in program['outputs']])

def instantiate(tokens,args,scope):
    result=set()
    for t in tokens:
        if t[0]=='arg':result.update(args[t[1]])
        elif t[0]=='constant':result.add(t)
        else:result.add((scope,*t))
    return result

def prove(row,known,*,plan_override=None):
    plan=read(row['program']['path'])if plan_override is None else plan_override;docs={m['image']['binary_id']:read(m['metadata']['path'])for m in plan['modules']}
    summaries={(bid,j):summarize(p,known)for bid,doc in docs.items()for j,p in enumerate(doc['programs'])if not p.get('private',False)}
    assert not plan['variant_schedule']['startup'],'STARTUP_VARIANT_NOT_YET_PROVEN'
    actual_blocks=['first']+[v['block']for v in plan['variant_schedule']['cycle']]
    pairs_by_block={name:pair_calls(plan['blocks'][name],len(docs[99]['programs'][0]['inputs']))for name in actual_blocks}
    pairs_p={(block,p['producer_event']):p for block,rows in pairs_by_block.items()for p in rows}
    pairs_c={(block,p['consumer_event']):p for block,rows in pairs_by_block.items()for p in rows}
    layout={x['label']:docs[x['binary_id']]['programs'][x['program']]['inputs'][x['port']]['desc']['layout']['memory_desc']for x in plan['layouts']}
    cells={};pending={};results=[];violations=[]
    cycle=plan['variant_schedule']['cycle']
    scheduled=[('init','initialization',[]),('first','first',[])]+[
        (f'cycle{n}',v['block'],v.get('entry_bindings',v['bindings'])if n<len(cycle)else v['bindings'])
        for n,v in enumerate(cycle*2)]
    for epoch,block,bindings in scheduled:
        prior=dict(cells)
        for b in bindings:cells[b['destination']]=prior[b['source']]if b['kind']=='cell'else{('scalar',b['port'])}
        for n,event in enumerate(plan['blocks'][block]):
            args=[cells[g]for g in event['inputs']];scope=(epoch,n);key=block,n;effect=None;writes=set()
            if event['kind'].startswith('create_'):result=[{('HOST',scope,j)}for j in event['outputs']]
            elif event['kind']=='to_host':result=[{('readback',scope,j)}for j in event['outputs']]
            elif event['kind']=='toLayout':
                cpu=all(t[0]=='HOST'for t in args[0])
                result=[{('HOST_device',scope)}]if cpu and layout[event['layout']]['storage_type']=='Device'else[args[0]|{('outer_layout',scope)}]
            else:
                effect=summaries[event['binary_id'],event['program']]
                writes=instantiate(effect['writes'],args,scope)
                result=[instantiate(v,args,scope)for v in effect['results']]
            # A proposed retained generation is protected AFTER its producer
            # writes it. The original consumer must not mutate that allocation.
            for tag,protected in list(pending.items()):
                hit=writes&protected['tokens']
                if hit:violations.append(dict(epoch=epoch,block=block,event=n,binary_id=event.get('binary_id'),
                    producer_event=protected['producer'],consumer_event=protected['consumer'],
                    conflicting_tokens=sorted(map(repr,hit))[:8],opaque=effect['opaque']if effect else[]))
            if key in pairs_c:
                pair=pairs_c[key];protected=pending.pop((epoch,pair['producer_event']))
                results.append(dict(epoch=epoch,block=block,producer_event=pair['producer_event'],consumer_event=n,
                    retained_and_source_generation_tokens=len(protected['tokens'])))
            if key in pairs_p:
                pair=pairs_p[key];assert effect is not None
                retained=set().union(*(instantiate(effect['origins'][v['global_id']],args,scope)for v in row['frontier']if v['producer_existing_output_port']is not None))
                roots=set().union(*(args[j]for j in pair['same_root_cell_ports']))
                pending[epoch,n]=dict(tokens=retained|roots,producer=n,consumer=pair['consumer_event'])
            assert len(result)==len(event['outputs'])
            cells.update(zip(event['outputs'],result,strict=True))
    assert not pending
    return dict(checkpoint=row['model'],run=row['run'],pairs=results,violations=violations,
        all_intervening_writes_disjoint=not violations,unknown_Generic_owners_remain_MAY_WRITE=True,
        no_retention_execution_or_allocator_permission=True,actual_recurrent_blocks=actual_blocks,entry_and_steady_parallel_phi_bindings_checked=True)

def pair_calls(events,ports):
    producers=[(i,e)for i,e in enumerate(events)if e.get('binary_id')==99]
    consumers=[(i,e)for i,e in enumerate(events)if e.get('binary_id')==177]
    assert len(producers)==len(consumers)>0
    proposals=[]
    for j in range(ports):
        a={e['inputs'][j]:i for i,e in producers};b={e['inputs'][j]:i for i,e in consumers}
        if len(a)==len(producers)and len(b)==len(consumers)and set(a)==set(b):
            proposals.append({b[g]:a[g]for g in a})
    assert proposals and all(v==proposals[0]for v in proposals)
    by_index=dict(producers);result=[]
    for ci,ce in consumers:
        pi=proposals[0][ci];pe=by_index[pi];assert pi<ci
        result.append(dict(producer_event=pi,consumer_event=ci,same_root_cell_ports=[
            j for j,(a,b)in enumerate(zip(pe['inputs'],ce['inputs'],strict=True))if a==b]))
    return result

def main():
    known=qualified_contracts();rows=[prove(r,known)for r in read(M/'DECODER_PREFIX_RETENTION_CENSUS_4060.json')['cases']]
    save(M/'DECODER_RETENTION_EFFECTS_4068.json',dict(status='ACTUAL_RECURRENT_PHI_GENERATIONS_AND_CONSERVATIVE_MUTATION_PROOF;NOT_RETENTION_ACCEPTANCE',
        cases=rows,known_Generic_contract_signatures=len(known),producer=pin(Path(__file__))))
    for r in rows:print(r['checkpoint'],len(r['pairs']),'generation checks',len(r['violations']),'potential mutation conflicts',r['violations'][:1])
if __name__=='__main__':main()

"""Reuse source-exact earlier gradients through literal ports, preserving math.

Multi-producer extension of the existing shared-backward linker. No numerical
kernel edits, no new alias permission, no early completion/retirement credit.
"""
from pure_tiled_writer_contract10630 import activate
activate()
from layernorm_literal_value_contract11210 import activate as activate_layernorm
activate_layernorm()
import argparse,copy,json,subprocess
from pathlib import Path
from qualify_reporting_followup import sha
from backward_shared_concat_4725 import refs
from exact_caller_values_5967 import ExactCallerValues
from decoder_retention_effects_4068 import instantiate
from modular_phase_resource_geometry_001 import device_bytes
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))


def guard(program,docs,pairs,*,negative=False):
    engine=ExactCallerValues(program,docs);summaries=engine.effects
    starts={};ends={}
    for p in pairs:
        starts.setdefault((p['block'],p['producer_event']),[]).append(p)
        ends.setdefault((p['block'],p['consumer_event']),[]).append(p)
    layouts={x['label']:docs[x['binary_id']]['programs'][x['program']]['inputs'][x['port']]['desc']['layout']['memory_desc']for x in program['layouts']}
    cells={};pending={};bad=[];checks=[];injected=False;cycle=program['variant_schedule']['cycle']
    from source_variant_schedule10911 import schedule as source_schedule
    schedule=source_schedule(program,3)
    for epoch,(block,bindings)in enumerate(schedule):
        before=dict(cells)
        for b in bindings:cells[b['destination']]=before[b['source']]if b['kind']=='cell'else{('scalar',b['port'])}
        for i,e in enumerate(program['blocks'][block]):
            args=[cells[c]for c in e['inputs']];scope=(epoch,i);writes=set();effect=None
            if e['kind'].startswith('create_'):out=[{('HOST',scope,j)}for j in e['outputs']]
            elif e['kind']=='to_host':out=[{('readback',scope,j)}for j in e['outputs']]
            elif e['kind']=='toLayout':
                cpu=all(t[0]=='HOST'for t in args[0]);out=[{('HOST_device',scope)}]if cpu and layouts[e['layout']]['storage_type']=='Device'else[args[0]|{('outer_layout',scope)}]
            else:
                effect=summaries[e['binary_id'],e['program']];writes=instantiate(effect['writes'],args,scope);out=[instantiate(x,args,scope)for x in effect['results']]
            for p in ends.get((block,i),[]):
                tag=(epoch,p['producer_event'],i);assert tag in pending;checks.append(dict(epoch=epoch,block=block,producer=p['producer_event'],consumer=i,protected_tokens=len(pending.pop(tag))))
            for tag,tokens in pending.items():
                if negative and not injected and tokens:writes|={next(iter(tokens))};injected=True
                if writes&tokens:bad.append(dict(epoch=epoch,block=block,event=i,binary_id=e.get('binary_id'),producer=tag,conflicts=sorted(map(repr,writes&tokens))[:3]))
            for p in starts.get((block,i),[]):
                assert effect is not None
                tokens=set().union(*(instantiate(effect['origins'][gid],args,scope)for gid in p['exports']))
                pending[epoch,i,p['consumer_event']]=tokens
            assert len(out)==len(e['outputs']);cells.update(zip(e['outputs'],out,strict=True))
    assert not pending
    return dict(all_intervening_writes_disjoint=not bad,violations=bad,checks=checks,injected=injected,three_evolving_cycles_checked=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--census',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir()
    census=read(a.census);binding_path=Path(census['binding']['path']);assert pin(binding_path)==census['binding'];binding=read(binding_path);old=read(binding['program']['path']);mods={x['image']['binary_id']:x for x in old['modules']};docs={bid:read(x['metadata']['path'])for bid,x in mods.items()}
    grouped={}
    for pair in census['pairs']:grouped.setdefault((pair['block'],pair['consumer_event']),[]).append(pair)
    selections=[];producer_exports={};consumer_specs={}
    for (block,index),rows in grouped.items():
        cb=rows[0]['consumer_binary'];root=docs[cb]['programs'][0];drop=set().union(*(set(p['proposal']['consumer_drop_ops'])for p in rows))
        # Recompute the true surviving frontier after the combined removals.
        candidates={}
        for p in rows:
            for s in p['proposal']['seams']:candidates.setdefault(s['consumer_value'],[]).append((p,s))
        used={r['global_id']for i,o in enumerate(root['operations'])if i not in drop for r in refs(o['type'])}
        used.update(r['global_id']for r in root['outputs']);frontier=sorted(set(candidates)&used)
        chosen=[]
        for gid in frontier:
            p,s=max(candidates[gid],key=lambda x:x[0]['producer_event'])
            chosen.append(dict(consumer_value=gid,producer_value=s['producer_value'],producer_event=p['producer_event'],producer_binary=p['producer_binary'],descriptor=s['descriptor']))
            producer_exports.setdefault(p['producer_binary'],set()).add(s['producer_value'])
        # All removed definitions needed by a kept op must be supplied.
        deleted={r['global_id']for i,o in enumerate(root['operations'])if i in drop and o['type_type']!='DeallocateOp'for r in refs(o['type'].get('out',{}))}
        assert deleted&used<=set(frontier)
        spec=dict(extra_inputs=frontier,drop_ops=sorted(drop));assert cb not in consumer_specs or consumer_specs[cb]==spec;consumer_specs[cb]=spec
        selections.append(dict(block=block,consumer_event=index,consumer_binary=cb,imports=chosen))
    pairs=[]
    for s in selections:
        by={}
        for x in s['imports']:by.setdefault((x['producer_event'],x['producer_binary']),set()).add(x['producer_value'])
        pairs.extend(dict(block=s['block'],consumer_event=s['consumer_event'],producer_event=i,producer_binary=bid,exports=sorted(gids))for (i,bid),gids in by.items())
    positive=guard(old,docs,pairs);negative=guard(old,docs,pairs,negative=True)
    proof=dict(census=pin(a.census),source_binding=pin(binding_path),positive=positive,negative=negative,selections=selections,producer_exports={str(k):sorted(v)for k,v in producer_exports.items()},consumer_specs=consumer_specs,producer=pin(__file__),no_execution_permission=True)
    pp=a.output/'HOST_PROOF.json';pp.open('x').write(json.dumps(proof,indent=2)+'\n')
    assert positive['all_intervening_writes_disjoint'],positive['violations'][:2]
    assert negative['injected']and negative['violations']
    # Reuse the original literal-table overlay, not a JSON arithmetic rewrite.
    toolp=M/'layernorm-ports-linker11207/BUILD.json';tool=read(toolp);assert pin(tool['helper']['path'])==tool['helper']
    changed={};patches={}
    for bid in sorted(set(producer_exports)|set(consumer_specs)):
        assert not(bid in producer_exports and bid in consumer_specs)
        root=docs[bid]['programs'][0];prior={r['global_id']for r in root['outputs']};extras=sorted(producer_exports.get(bid,set())-prior)
        drop=[i for i,o in enumerate(root['operations'])if o['type_type']=='DeallocateOp'and o['type']['in']['global_id']in producer_exports.get(bid,set())]
        cs=consumer_specs.get(bid,dict(extra_inputs=[],drop_ops=[]));drop=sorted(set(drop)|set(cs['drop_ops']))
        from pure_tiled_writer_contract10630 import contract as complete_writer_contract
        certified=[];certificates={}
        public={v['global_id']for v in root['inputs']+root['outputs']}
        for index in drop:
            op=root['operations'][index]
            if op['type_type']!='GenericOp':continue
            cert=complete_writer_contract(op);assert cert is not None
            gid=op['type']['io_tensors'][cert['output_port']]['global_id']
            assert gid not in public,'No new public-result alias is authorized by this extension'
            certified.append(index);certificates[str(index)]=cert
        patch=dict(contract='ADJACENT_EXACT_BACKWARD_VALUE_REUSE_V1',extra_inputs=cs['extra_inputs'],extra_outputs=extras,drop_ops=drop,certified_literal_prefix_end=max(drop,default=-1)+1,certified_generic_prefix_ops=certified,certified_generic_source_contracts=certificates,preserve_output_ports=list(range(len(root['outputs']))),source_value_and_actual_generation_proof=pin(pp),readonly_import_proof=pin(pp))
        norm_indices=[i for i in drop if root['operations'][i]['type_type']=='LayerNormOp']
        if norm_indices:
            scalar_reader=read(M/'literal-layernorm-scalar-reader11209/BUILD.json')
            assert pin(scalar_reader['helper']['path'])==scalar_reader['helper']
            scalar_rows=json.loads(subprocess.check_output([scalar_reader['helper']['path'],mods[bid]['image']['path']],text=True))['rows']
            actual={x['operation']:x for x in scalar_rows if x['program']==0 and x['kind']=='LayerNormOp'}
            patch['certified_layernorm_value_ops']={str(i):dict(epsilon_float32_bits=actual[i]['epsilon_float32_bits'],input_ids=[root['operations'][i]['type'][k]['global_id']for k in ('input','weight','bias')if root['operations'][i]['type'].get(k)is not None],output=root['operations'][i]['type']['out']['global_id'])for i in norm_indices}
        folder=a.output/str(bid);folder.mkdir();sp=folder/'PATCH.json';sp.open('x').write(json.dumps(patch,indent=2)+'\n');image=folder/'shared.ttnn';done=subprocess.run([tool['helper']['path'],mods[bid]['image']['path'],str(image),str(sp)],capture_output=True,text=True);(folder/'link.log').open('x').write(done.stdout+done.stderr);assert done.returncode==0,done.stderr
        receipt=json.loads(done.stdout);assert receipt['all_kept_operations_and_private_programs_literal']and image.read_bytes()[receipt['original_payload_offset']:]==Path(mods[bid]['image']['path']).read_bytes()
        meta=copy.deepcopy(docs[bid]);rr=meta['programs'][0];lookup={r['global_id']:r for r in refs(root)};rr['inputs'] += [lookup[g]for g in patch['extra_inputs']];rr['outputs'] += [lookup[g]for g in extras];rr['operations']=[o for i,o in enumerate(rr['operations'])if i not in drop];mp=folder/'metadata.json';mp.open('x').write(json.dumps(meta,indent=2)+'\n');changed[bid]=dict(image=dict(pin(image),binary_id=bid),metadata=pin(mp));patches[bid]=patch
    new=copy.deepcopy(old);new['modules']=[changed.get(x['image']['binary_id'],x)for x in old['modules']];fresh=max(new['cell_labels'])+1;outputs={}
    for block,events in new['blocks'].items():
        for i,e in enumerate(events):
            bid=e.get('binary_id')
            if bid not in producer_exports:continue
            root=docs[bid]['programs'][e['program']];ids=[x['global_id']for x in root['outputs']];mapping=dict(zip(ids,e['outputs'],strict=True))
            for gid in patches[bid]['extra_outputs']:mapping[gid]=fresh;e['outputs'].append(fresh);new['cell_labels'].append(fresh);fresh+=1
            outputs[block,i]=mapping
    for s in selections:
        by={x['consumer_value']:x for x in s['imports']};e=new['blocks'][s['block']][s['consumer_event']]
        held=[]
        for gid in patches[s['consumer_binary']]['extra_inputs']:
            x=by[gid];cell=outputs[s['block'],x['producer_event']][x['producer_value']];e['inputs'].append(cell);held.append(cell)
        for p in new.get('owner_completion_retirement',{}).get('points',[]):
            if p['block']==s['block']:
                available=[outputs[s['block'],x['producer_event']][x['producer_value']]for x in s['imports']if x['producer_event']<p['before_event']<=s['consumer_event']]
                p['keep_cells']=sorted(set(p['keep_cells'])|set(available))
    # Preparation has its own metadata-only completion roots. An exported
    # value must survive both policies until its actual extra consumer.
    preparation=new.get('experimental_compile_load_lifetimes',{}).get('owner_policy',{}).get('points',[])
    for s in selections:
        for point in preparation:
            if point['block']!=s['block']:continue
            available=[outputs[s['block'],x['producer_event']][x['producer_value']]
                       for x in s['imports']if x['producer_event']<point['before_event']<=s['consumer_event']]
            point['keep_cells']=sorted(set(point['keep_cells'])|set(available))
    from compile_variant_completion_liveness_685 import simulate
    simulation=copy.deepcopy(new);all_defined=simulation['cell_labels'];simulation['completion_keep_cells']={k:all_defined for k in simulation['completion_keep_cells']}
    for v in simulation['variant_schedule']['startup']+simulation['variant_schedule']['cycle']:v['completion_keep_cells']=all_defined
    sims=[dict(simulate(simulation,n),policy='ACTUAL_EXISTING_CONSERVATIVE_ALL_DEFINED_OWNER_POLICY')for n in (4,24)]
    (a.output/'LIVENESS.json').open('x').write(json.dumps(sims,indent=2)+'\n')
    new['cell_labels']=sorted(set(new['cell_labels']));new['layout_transport_contract']='ALIGNED_ROW_MAJOR_WINDOW_AND_EXACT_SHARED_BACKWARD_VALUES_V1'
    new['experimental_shared_backward_reuse']=dict(proof=pin(pp),exact_existing_value_and_generation=True,no_new_allocator_alias_readonly_or_completion_permission=True,no_new_HOST_numerical_boundary=True,physical_fit_numerical_and_performance_acceptance=False)
    pr=a.output/'PROGRAM.json';pr.open('x').write(json.dumps(new,indent=2)+'\n')
    report=dict(status='LITERAL_MULTI_PRODUCER_GRADIENT_REUSE_HOST_LOWERED;DEVICE_UNTESTED',parent=pin(binding_path),original_program=binding['program'],candidate_program=pin(pr),HOST_proof=pin(pp),producer=pin(__file__),effect_contract_extension=pin(R/'pure_tiled_writer_contract10630.py'),effect_contract_templates=pin(M/'SOURCE_PURE_TILED_WRITER_TEMPLATES10629.json'),linker=pin(toolp),patches={str(k):v for k,v in patches.items()},changed_modules={str(k):v for k,v in changed.items()},retained_cell_count=fresh-max(old['cell_labels'])-1,maximum_extra_export_bytes=sum(device_bytes(dict(desc=r))for s in selections for r in [x['descriptor']for x in s['imports']]),all_kept_operations_and_outputs_literal=True,no_new_math_precision_RNG_or_reference=True,actual_memory_and_performance='UNKNOWN')
    report.update(layernorm_value_contract=pin(R/'layernorm_literal_value_contract11210.py'),exact_raw_epsilon_reader=pin(M/'literal-layernorm-scalar-reader11209/BUILD.json'),layernorm_HOST_guards=pin(M/'LAYER_NORM_LITERAL_VALUE_HOST_GUARDS11212.json'))
    rp=a.output/'RESULT.json';rp.open('x').write(json.dumps(report,indent=2)+'\n');print('GRADIENT_REUSE_HOST_LOWERED',len(changed),'modules',report['retained_cell_count'],'cells',flush=True)


if __name__=='__main__':main()

"""Literal decoder replay port overlay; no numerical kernel/runtime rewrite."""
import argparse,copy,json,subprocess
from pathlib import Path
from decoder_retention_effects_4068 import pair_calls
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
T=M/'ttnn-opaque-programs-001';SDK=R/'dense-performance-campaign-20261027-001/runtime-workspace-repair-source-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def simulate(plan,count=4):
    cells=set();schedule=plan['variant_schedule'];checks=0
    points={(x['block'],x['before_event']):set(x['keep_cells'])for x in plan['owner_completion_retirement']['points']}
    def execute(block,at=None,keep=()):
        nonlocal checks
        for i,e in enumerate(plan['blocks'][block]):
            if(block,i)in points:cells.intersection_update(points[block,i])
            assert set(e['inputs'])<=cells,('RETAINED_PORT_RETIRED_BEFORE_REAL_CONSUMER',block,i,sorted(set(e['inputs'])-cells))
            cells.update(e['outputs']);checks+=1
            if i==at:cells.intersection_update(keep)
        if(block,len(plan['blocks'][block]))in points:cells.intersection_update(points[block,len(plan['blocks'][block])])
    execute('initialization')
    for step in range(1,count+1):
        if step==1:execute('first',plan['completion_indices']['first'],plan['completion_keep_cells']['first'])
        else:
            row=schedule['cycle'][(step-2)%len(schedule['cycle'])]
            bindings=row['entry_bindings']if step<len(schedule['cycle'])+2 else row['bindings']
            assert all(x['kind']=='scalar'or x['source']in cells for x in bindings),'MISSING_PHI_GENERATION'
            cells.update(x['destination']for x in bindings)
            execute(row['block'],row['completion_index'],row['completion_keep_cells'])
    return dict(steps=count,instructions=checks,all_declared_inputs_and_retained_generations_live=True,
        real_owner_completion_points_and_periodic_phi_bindings_checked=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--layers',type=int,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    out=a.output.resolve();assert out.parent==M and not out.exists()and a.layers>0;out.mkdir()
    src=R/'decoder_retained_ports_linker_4072.cpp';tool=out/'decoder-retained-ports-linker'
    with(out/'build.log').open('x')as f:subprocess.run(['g++','-std=c++20','-O2','-I'+str(T),'-I'+str(SDK/'flatbuffers-source-001/include'),'-I'+str(SDK/'header-dependencies-001/json/include'),str(src),'-o',str(tool)],stdout=f,stderr=subprocess.STDOUT,check=True)
    effect=read(M/'DECODER_RETENTION_EFFECTS_4068.json');negative=read(M/'DECODER_RETENTION_EFFECT_NEGATIVES_4071.json')
    assert all(r['all_intervening_writes_disjoint']and r['entry_and_steady_parallel_phi_bindings_checked']for r in effect['cases'])
    assert negative['detected_conflicts']>0
    cases=[]
    for n,spec in enumerate(read(M/'DECODER_PREFIX_PORT_PLAN_4070.json')['cases']):
        folder=out/str(n);folder.mkdir();run=read(spec['run']['path']);assert pin(run['program']['path'])==run['program']==spec['program']
        old=read(run['program']['path']);new=copy.deepcopy(old);mod=spec['consumer'];root=read(mod['metadata']['path'])['programs'][0]
        refs={r['global_id']:r for r in root['inputs']+root['outputs']}
        patch=dict(extra_inputs=spec['consumer_extra_input_global_ids'],extra_outputs=[],drop_ops=spec['consumer_drop_ops'],
            certified_literal_prefix_end=spec['consumer_suffix_first_operation'],
            certified_generic_prefix_ops=[i for i,o in enumerate(root['operations'][:spec['consumer_suffix_first_operation']])if o['type_type']=='GenericOp'],
            preserve_output_ports=spec['consumer_preserve_output_ports'],
            source_bound_prefix_value_proof=pin(M/'DECODER_PREFIX_VALUE_PROOF_4065.json'),
            actual_runtime_generation_proof=pin(M/'DECODER_RETENTION_EFFECTS_4068.json'))
        save(folder/'PATCH.json',patch);image=folder/'retained-decoder-replay.ttnn'
        linked=subprocess.run([str(tool),mod['image']['path'],str(image),str(folder/'PATCH.json')],capture_output=True,text=True)
        (folder/'link.log').write_text(linked.stdout+linked.stderr);assert linked.returncode==0,linked.stderr;link=json.loads(linked.stdout)
        assert image.read_bytes()[link['original_payload_offset']:]==Path(mod['image']['path']).read_bytes()
        doc=copy.deepcopy(read(mod['metadata']['path']));changed=doc['programs'][0]
        changed['inputs'].extend(refs[g]for g in patch['extra_inputs'])
        changed['outputs']=[root['outputs'][i]for i in patch['preserve_output_ports']]
        changed['operations']=[o for i,o in enumerate(root['operations'])if i not in set(patch['drop_ops'])]
        save(folder/'EXPECTED_METADATA.json',doc)
        bid=max(m['image']['binary_id']for m in new['modules'])+1
        new['modules'].append(dict(image=dict(binary_id=bid,**pin(image)),metadata=pin(folder/'EXPECTED_METADATA.json')))
        selections=[];extended=0
        for block,pairs in spec['pairs_by_actual_block'].items():
            selected=sorted(pairs,key=lambda x:x['producer_event'],reverse=True)[:a.layers]
            assert len(selected)==a.layers
            for pair in selected:
                pe=new['blocks'][block][pair['producer_event']];ce=new['blocks'][block][pair['consumer_event']]
                held=[];bindings=[]
                for seam in spec['seams']:
                    cell=pe['outputs'][seam['producer_output_port']];held.append(cell);port=seam['consumer_existing_input_port']
                    if port is None:ce['inputs'].append(cell)
                    else:ce['inputs'][port]=cell
                    bindings.append(dict(global_id=seam['global_id'],forward_cell=cell,replaced_existing_input=port))
                ce['outputs']=[ce['outputs'][i]for i in patch['preserve_output_ports']];ce['binary_id']=bid
                assert len(ce['inputs'])==len(changed['inputs'])and len(ce['outputs'])==len(changed['outputs'])
                for point in new['owner_completion_retirement']['points']:
                    if point['block']==block and pair['producer_event']<point['before_event']<=pair['consumer_event']:
                        previous=set(point['keep_cells']);point['keep_cells']=sorted(previous|set(held));extended+=len(set(held)-previous)
                selections.append(dict(block=block,**pair,retained_cells=held,bindings=bindings))
        # Completion scalar, RNG, optimizer, every source instruction and fence
        # are preserved. Only selected replay inputs/returns/images and keep
        # sets change. No new synchronization or host numerical operation.
        simulation=simulate(new)
        for block in spec['pairs_by_actual_block']:
            selected={x['consumer_event']for x in selections if x['block']==block}
            assert all(x==y for i,(x,y)in enumerate(zip(old['blocks'][block],new['blocks'][block],strict=True))if i not in selected)
        assert old['completion_keep_cells']==new['completion_keep_cells']and old['variant_schedule']==new['variant_schedule']
        assert [(v['block'],v['before_event'])for v in old['owner_completion_retirement']['points']]==[(v['block'],v['before_event'])for v in new['owner_completion_retirement']['points']]
        new['experimental_literal_decoder_retention']=dict(layers=a.layers,source_plan=pin(M/'DECODER_PREFIX_PORT_PLAN_4070.json'),
            typed_upper_bytes_per_step=a.layers*spec['typed_retention_upper_per_layer_bytes'],actual_peak='PENDING',
            no_new_allocator_alias_readonly_permission_or_completion_fences=True)
        save(folder/'PROGRAM.json',new)
        review=dict(status='LITERAL_DECODER_RETENTION_HOST_LOWERED;DEVICE_EXACTNESS_AND_PHYSICAL_PEAK_PENDING',
            parent_run=spec['run'],program=pin(folder/'PROGRAM.json'),prefix_port_plan=pin(M/'DECODER_PREFIX_PORT_PLAN_4070.json'),
            generation_proof=pin(M/'DECODER_RETENTION_EFFECTS_4068.json'),negative_control=pin(M/'DECODER_RETENTION_EFFECT_NEGATIVES_4071.json'),
            selected=selections,simulation=simulation,additional_owner_keep_entries=extended,retained_layers=a.layers,
            typed_upper_retention_bytes_per_step=a.layers*spec['typed_retention_upper_per_layer_bytes'],
            original_consumer_module=mod,new_consumer_module=new['modules'][-1],literal_link=link,
            no_numerical_kernel_or_precision_or_runtime_binary_changes=True,producer=pin(Path(__file__)),linker_source=pin(src),linker=pin(tool))
        save(folder/'RETENTION_REVIEW.json',review);run.update(program=pin(folder/'PROGRAM.json'),decoder_retention_review=pin(folder/'RETENTION_REVIEW.json'))
        save(folder/'RUN.json',run);cases.append(dict(checkpoint=spec['checkpoint'],run=pin(folder/'RUN.json'),review=pin(folder/'RETENTION_REVIEW.json')))
        print(spec['checkpoint'],a.layers,'layers',review['typed_upper_retention_bytes_per_step']/2**20,'MiB typed upper; HOST_LIVE; DEVICE_PENDING',flush=True)
    save(out/'RESULT.json',dict(status='LITERAL_RETAINED_DECODER_VARIANTS_HOST_ONLY;NOT_HARDWARE_ACCEPTANCE',cases=cases,producer=pin(Path(__file__))))
if __name__=='__main__':main()

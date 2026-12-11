"""HOST-only census of repeated exact-generation mathematical operations.

No lowering permission: retained result storage, aliases and completion still
need the existing owner/effect proofs. Opaque kernels remain conservative.
"""
from pure_tiled_writer_contract10630 import activate
activate()
import argparse,json,subprocess,time,collections
from pathlib import Path
from exact_caller_values_5967 import ExactCallerValues
from caller_mutation_value_graph_5977 import graph,plan_from_generations
from qualify_reporting_followup import sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binding',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists()
    start=time.monotonic();binding=read(a.binding);program=read(binding['program']['path']);mods={x['image']['binary_id']:x for x in program['modules']};docs={bid:read(x['metadata']['path'])for bid,x in mods.items()}
    helper=read(M/'literal-numeric-attributes-reader-5961/BUILD.json');assert pin(helper['helper']['path'])==helper['helper']
    for bid,mod in mods.items():
        raw=json.loads(subprocess.check_output([helper['helper']['path'],mod['image']['path']],text=True))
        for row in raw['rows']:
            op=docs[bid]['programs'][row['program']]['operations'][row['operation']];assert op['type_type']==row['kind']
            op['type']['_exact_scalar_bits']={k:v for k,v in row.items()if k not in ('program','operation','kind','output')}
    state=ExactCallerValues(program,docs);pairs=[];totals=collections.Counter();found=set();binaries=set()
    schedule=[('initialization',[]),('first',[])]+[(x['block'],x.get('entry_bindings',x['bindings']))for x in program['variant_schedule']['cycle']]
    for epoch,(block,bindings)in enumerate(schedule):
        state.bind(bindings,epoch);pool={};snapshots={}
        for i,event in enumerate(program['blocks'][block]):
            bid=event.get('binary_id');root=docs[bid]['programs'][event['program']]if event['kind']=='submit'else None
            if root and not root.get('private',False)and any(o['type_type']in ('MatmulOp','LinearOp','ReductionOp','RMSNormOp','EltwiseBinaryOp','EltwiseUnaryOp')for o in root['operations']):
                generations=state.snapshot(event);values=graph(root,event['inputs'],(epoch,block,i),overrides=generations);candidates={}
                for oi,info in values['eligible'].items():
                    if info['kind']not in ('MatmulOp','LinearOp','ReductionOp','RMSNormOp','EltwiseBinaryOp','EltwiseUnaryOp'):continue
                    for previous in pool.get(info['signature'],[]):
                        if previous[0]!=i:candidates[previous[0]]=previous[1:]
                for previous,(pb,pinputs,pgens)in candidates.items():
                    key=(block,previous,i)
                    if key in found:continue
                    proposal=plan_from_generations(docs[pb]['programs'][0],root,pinputs,event['inputs'],pgens,generations)
                    if sum(proposal['elided_numeric_operations'].get(k,0)for k in ('MatmulOp','LinearOp','ReductionOp','RMSNormOp','EltwiseBinaryOp','EltwiseUnaryOp')):
                        found.add(key);pairs.append(dict(epoch=epoch,block=block,producer_event=previous,consumer_event=i,producer_binary=pb,consumer_binary=bid,proposal=proposal));totals.update(proposal['elided_numeric_operations']);binaries.add((pb,bid))
                for oi,info in values['eligible'].items():
                    if info['kind']in ('MatmulOp','LinearOp','ReductionOp','RMSNormOp','EltwiseBinaryOp','EltwiseUnaryOp'):pool.setdefault(info['signature'],[]).append((i,bid,event['inputs'],generations))
            state.execute(event,(epoch,block,i))
    report=dict(status='HOST_EXACT_GENERATION_CENSUS_ONLY;NO_EXECUTION_OR_RETENTION_PERMISSION',binding=pin(a.binding),producer=pin(__file__),effect_contract_extension=pin(R/'pure_tiled_writer_contract10630.py'),effect_contract_templates=pin(M/'SOURCE_PURE_TILED_WRITER_TEMPLATES10629.json'),pairs=pairs,counts_before_union=dict(totals),binary_pairs=sorted(binaries),seconds=time.monotonic()-start,no_arithmetic_reference_runtime_or_program_change=True,aliasing_lifetimes_capacity_and_final_exactness='NOT_ESTABLISHED')
    a.output.open('x').write(json.dumps(report,indent=2)+'\n');print('REPEATED_EXACT_MATH_CENSUS',dict(totals),'binary pairs',sorted(binaries),'seconds',report['seconds'],flush=True)


if __name__=='__main__':main()

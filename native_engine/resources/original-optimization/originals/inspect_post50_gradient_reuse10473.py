"""Read-only exact-generation census of duplicate parameter-gradient work.

Uses existing conservative value/effect rules, preserves all original outputs,
and grants no lowering, storage, execution or reference permission.
"""
import argparse,json,subprocess,time
from pathlib import Path
from qualify_reporting_followup import sha
from exact_caller_values_5967 import ExactCallerValues
from caller_mutation_value_graph_5977 import plan_from_generations
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binding',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists()
    started=time.monotonic();binding=read(a.binding);program=read(binding['program']['path']);mods={x['image']['binary_id']:x for x in program['modules']};docs={bid:read(x['metadata']['path'])for bid,x in mods.items()}
    helper=read(M/'literal-numeric-attributes-reader-5961/BUILD.json');assert pin(helper['helper']['path'])==helper['helper']
    for bid,mod in mods.items():
        raw=json.loads(subprocess.check_output([helper['helper']['path'],mod['image']['path']],text=True))
        for row in raw['rows']:
            op=docs[bid]['programs'][row['program']]['operations'][row['operation']];assert op['type_type']==row['kind']
            op['type']['_exact_scalar_bits']={k:v for k,v in row.items()if k not in ('program','operation','kind','output')}
    # The pattern is numerical geometry, not a model/checkpoint selector.
    def small_backward(root):
        ms=[o['type']for o in root['operations']if o['type_type']=='MatmulOp']
        return len(ms)==5 and sum(v['a']['desc']['layout']['memory_desc']['data_type']=='Float32'for v in ms)==1
    def grouped_backward(root):
        ms=[o for o in root['operations']if o['type_type']=='MatmulOp']
        return len(ms)>100 and len(root['inputs'])>100
    producers={bid for bid,d in docs.items()if small_backward(d['programs'][0])}
    consumers={bid for bid,d in docs.items()if grouped_backward(d['programs'][0])}
    state=ExactCallerValues(program,docs);pairs=[];summary=[]
    cycle=program['variant_schedule']['cycle'];schedule=[('initialization',[]),('first',[])]+[(v['block'],v.get('entry_bindings',v['bindings']))for v in cycle]
    for epoch,(block,bindings)in enumerate(schedule):
        state.bind(bindings,epoch);pool=[]
        for index,event in enumerate(program['blocks'][block]):
            bid=event.get('binary_id')
            if bid in producers:
                pool.append(dict(event=index,binary=bid,inputs=event['inputs'],generations=state.snapshot(event)))
            if bid in consumers:
                current=state.snapshot(event);union=set();counts={};seams=0
                for p in pool:
                    proposal=plan_from_generations(docs[p['binary']]['programs'][0],docs[bid]['programs'][0],p['inputs'],event['inputs'],p['generations'],current)
                    match=proposal['elided_numeric_operations'].get('MatmulOp',0)
                    if match:
                        pairs.append(dict(epoch=epoch,block=block,producer_event=p['event'],consumer_event=index,producer_binary=p['binary'],consumer_binary=bid,proposed_matmuls=match,proposal=proposal))
                        union.update(proposal['consumer_drop_ops']);seams+=len(proposal['seams'])
                for oi in union:
                    kind=docs[bid]['programs'][0]['operations'][oi]['type_type'];counts[kind]=counts.get(kind,0)+1
                summary.append(dict(epoch=epoch,block=block,producer_calls=len(pool),consumer_binary=bid,union_drop_operation_counts=counts,proposed_seams_before_dedup=seams))
            state.execute(event,(epoch,block,index))
    report=dict(status='CONSERVATIVE_HOST_VALUE_GENERATION_CENSUS;NOT_EXECUTION_PERMISSION',binding=pin(a.binding),producer=pin(__file__),producer_binaries=sorted(producers),consumer_binaries=sorted(consumers),summaries=summary,pairs=pairs,seconds=time.monotonic()-started,
        no_arithmetic_reference_runtime_or_program_change=True,aliasing_lifetimes_capacity_and_final_exactness='NOT_ESTABLISHED',shared_value_rules='UNCHANGED_EXISTING_SOURCE_BOUND_GENERATION_RULES;OPAQUE_OWNERS_STAY_CONSERVATIVE')
    with a.output.open('x')as f:json.dump(report,f,indent=2);f.write('\n')
    print('HOST_GRADIENT_REUSE_CENSUS',json.dumps(summary),flush=True)


if __name__=='__main__':main()

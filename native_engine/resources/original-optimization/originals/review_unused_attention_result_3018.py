"""Prove observable-use exclusion for the discarded attention rematerialization.

Conservative logical classes include declared module output aliases, layout
dependencies and every recurrent cell binding. No physical memory is freed or
reused, and physical non-aliasing is NOT inferred from this logical proof.
"""
import argparse
import collections
import json
from pathlib import Path
from qualify_reporting_followup import save, sha


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    read=lambda p:json.loads(Path(p).read_text())
    pin=lambda p:dict(path=str(p),sha256=sha(p))
    run=read(args.run)
    assert pin(run['program']['path'])==run['program']
    program=read(run['program']['path'])
    review_pin=run['attention_output_rows_review']
    assert pin(review_pin['path'])==review_pin
    selected={x['binary_id']:x for x in read(review_pin['path'])['changed'] if x['phase']=='forward'}
    parent={}
    def root(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def join(a,b):
        a,b=root(a),root(b)
        if a!=b:parent[a]=b
    metas={};ports={}
    for m in program['modules']:
        assert pin(m['metadata']['path'])==m['metadata']
        metas[m['image']['binary_id']]=read(m['metadata']['path'])['programs']
    for bid,row in selected.items():
        p=metas[bid][0]
        ops=[x for x in p['operations'] if x['type_type']!='DeallocateOp']
        assert len(ops)==1 and ops[0]['type_type']=='GenericOp'
        io=ops[0]['type']['io_tensors'];assert len(io)==6
        gid=io[3]['global_id']
        assert gid not in [io[i]['global_id'] for i in (0,1,2,4,5)]
        i,=[k for k,x in enumerate(p['inputs']) if x['global_id']==gid]
        o,=[k for k,x in enumerate(p['outputs']) if x['global_id']==gid]
        ports[bid]=(i,o)
    bindings=[]
    def walk(value):
        if isinstance(value,dict):
            if value.get('kind')=='cell' and isinstance(value.get('source'),int) and isinstance(value.get('destination'),int):
                bindings.append((value['source'],value['destination']))
            for v in value.values():walk(v)
        elif isinstance(value,list):
            for v in value:walk(v)
    for key in ('first_bindings','steady_bindings','final_bindings','first_step_final_bindings','variant_schedule'):
        walk(program[key])
    for a,b in bindings:join(a,b)
    for block in program['blocks'].values():
        for op in block:
            if op['kind']=='to_layout':
                assert len(op['inputs'])==len(op['outputs'])==1
                join(op['inputs'][0],op['outputs'][0])
            elif op['kind']=='submit':
                p=metas[op['binary_id']][op['program']]
                assert len(p['inputs'])==len(op['inputs']) and len(p['outputs'])==len(op['outputs'])
                input_ids={x['global_id']:i for i,x in enumerate(p['inputs'])}
                for oi,x in enumerate(p['outputs']):
                    if x['global_id'] in input_ids:
                        join(op['inputs'][input_ids[x['global_id']]],op['outputs'][oi])
    dead=set();counts=collections.Counter()
    for name,block in program['blocks'].items():
        for op in block:
            if op['kind']=='submit' and op['binary_id'] in ports:
                i,o=ports[op['binary_id']]
                assert root(op['inputs'][i])==root(op['outputs'][o])
                dead.add(root(op['outputs'][o]));counts[name]+=1
    assert dead and counts['first'] and counts['cycle_0']
    allowed=collections.Counter();forbidden=[]
    for name,block in program['blocks'].items():
        for event,op in enumerate(block):
            tainted=[i for i,x in enumerate(op.get('inputs',[])) if root(x) in dead]
            if not tainted:continue
            if op['kind']=='to_layout':allowed['pure_dead_layout']+=1
            elif (op['kind']=='submit' and op['binary_id'] in ports
                    and tainted==[ports[op['binary_id']][0]]):
                allowed['same_literal_forward_write_only_destination']+=1
            else:forbidden.append(dict(block=name,event=event,kind=op['kind'],binary_id=op.get('binary_id'),tainted_ports=tainted))
    report=dict(status='LOGICAL_UNUSED_ATTENTION_RESULT_NO_OBSERVABLE_CONSUMER_PASS' if not forbidden else 'UNUSED_RESULT_PROOF_BLOCKED',
        run=pin(args.run),program=run['program'],row_contract=review_pin,
        producer=pin(Path(__file__)),forward_invocations_by_block=dict(counts),
        logical_dead_classes=len(dead),declared_cell_bindings=len(bindings),allowed_dead_uses=dict(allowed),
        forbidden=forbidden,selected_forward_modules=sorted(selected),
        all_training_outputs_gradients_states_export_and_readback_consumers_checked=True,
        no_physical_alias_assumption_free_reuse_or_hardware_change=True,
        physical_non_aliasing_NOT_proven=True,
        no_numerical_or_performance_acceptance=True)
    save(args.output,report)
    print(report['status'],dict(counts),'FORBIDDEN',len(forbidden))
    assert not forbidden


if __name__=='__main__':main()

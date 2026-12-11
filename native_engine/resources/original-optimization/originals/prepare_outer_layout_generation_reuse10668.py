"""Reuse exact-generation layout values only when no later write can touch them.

This changes no arithmetic, tensor descriptor, conversion option, RNG or kernel.
It retains the original conversion event, supplied with an already converted
value. No general input/output alias permission is granted to numerical modules.
"""
import argparse,copy,json,subprocess
from pathlib import Path
from pure_tiled_writer_contract10630 import activate
activate()
from exact_caller_values_5967 import ExactCallerValues
from decoder_retention_effects_4068 import instantiate
from qualify_reporting_followup import sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))

def exact_docs(program):
    docs={x['image']['binary_id']:read(x['metadata']['path'])for x in program['modules']}
    tool=read(M/'literal-numeric-attributes-reader-5961/BUILD.json');assert pin(tool['helper']['path'])==tool['helper']
    for row in program['modules']:
        bid=row['image']['binary_id'];raw=json.loads(subprocess.check_output([tool['helper']['path'],row['image']['path']],text=True))
        for value in raw['rows']:
            op=docs[bid]['programs'][value['program']]['operations'][value['operation']];assert op['type_type']==value['kind']
            op['type']['_exact_scalar_bits']={k:v for k,v in value.items()if k not in ('program','operation','kind','output')}
    return docs

def guard(program,docs,pairs,negative=False):
    state=ExactCallerValues(program,docs);by={};bad=set();checks=[];injected=False
    for pair in pairs:by.setdefault((pair['block'],pair['producer_event']),[]).append(pair)
    ends={(x['block'],x['consumer_event']):x for x in pairs}
    cycle=program['variant_schedule']['cycle']
    schedule=[('initialization',[]),('first',[])]+[(v['block'],v.get('entry_bindings',v['bindings'])if i<len(cycle)else v['bindings'])for i,v in enumerate(cycle*3)]
    layouts={x['label']:docs[x['binary_id']]['programs'][x['program']]['inputs'][x['port']]['desc']for x in program['layouts']}
    for epoch,(block,bindings)in enumerate(schedule):
        state.bind(bindings,epoch);pending={}
        for index,event in enumerate(program['blocks'][block]):
            writes=set()
            if event['kind']=='submit':
                args=[state.origins[c]for c in event['inputs']]
                writes=instantiate(state.effects[event['binary_id'],event['program']]['writes'],args,(epoch,block,index))
            if negative and pending and not injected:
                writes|={next(iter(next(iter(pending.values()))))};injected=True
            for key,tokens in pending.items():
                if writes&tokens:bad.add(key)
            state.execute(event,(epoch,block,index))
            for pair in by.get((block,index),[]):
                assert event['kind']=='toLayout'and event['outputs']==[pair['producer_cell']]
                pending[block,index]=set(state.origins[pair['producer_cell']])
            pair=ends.get((block,index))
            if pair is not None:
                assert event['kind']=='toLayout'and event['inputs']==[pair['consumer_input']]and event['outputs']==[pair['consumer_output']]
                earlier=program['blocks'][block][pair['producer_event']]
                assert earlier['retain_option']==event['retain_option']==pair['retain_option']
                assert layouts[earlier['layout']]==layouts[event['layout']]
                same=state.values[pair['producer_cell']]==state.values[pair['consumer_output']]
                if not same:bad.add((block,pair['producer_event']))
                checks.append(dict(epoch=epoch,block=block,event=index,same_original_value=same))
    return dict(rejected_producer_keys=sorted([list(x)for x in bad]),checks=checks,injected=injected,protected_through_entire_block=True,three_evolving_cycles_checked=True)

def transform(program,pairs):
    new=copy.deepcopy(program)
    for pair in pairs:
        event=new['blocks'][pair['block']][pair['consumer_event']]
        assert event['inputs']==[pair['consumer_input']];event['inputs']=[pair['producer_cell']]
        for policy in (new.get('owner_completion_retirement',{}),new.get('experimental_compile_load_lifetimes',{}).get('owner_policy',{})):
            for point in policy.get('points',[]):
                if point['block']==pair['block']and pair['producer_event']<point['before_event']<=pair['consumer_event']:
                    point['keep_cells']=sorted(set(point['keep_cells'])|{pair['producer_cell']})
    return new

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--census',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists()
    census=read(a.census);b=read(census['binding']['path']);assert pin(census['binding']['path'])==census['binding'];old=read(b['program']['path']);docs=exact_docs(old)
    full=guard(old,docs,census['pairs']);bad={tuple(k)for k in full['rejected_producer_keys']};pairs=[x for x in census['pairs']if(x['block'],x['producer_event'])not in bad]
    a.output.mkdir();(a.output/'HOST_WRITE_CENSUS.json').open('x').write(json.dumps(full,indent=2)+'\n')
    assert pairs,'NO_LAYOUT_VALUE_HAS_COMPLETE_FUTURE_READONLY_PROOF'
    positive=guard(old,docs,pairs);negative=guard(old,docs,pairs,True)
    assert not positive['rejected_producer_keys']and negative['injected']and negative['rejected_producer_keys']
    new=transform(old,pairs);p=a.output/'PROGRAM.json';p.open('x').write(json.dumps(new,indent=2)+'\n')
    report=dict(parent=census['binding'],parent_program=b['program'],candidate_program=pin(p),census=pin(a.census),pairs=pairs,positive=positive,negative=negative,producer=pin(__file__),all_original_arithmetic_descriptors_options_and_kernels_literal=True,all_reused_storage_protected_through_entire_block=True,not_general_alias_permission=True,numerical_physical_and_performance_acceptance='PENDING')
    rp=a.output/'REUSE_REVIEW.json';rp.open('x').write(json.dumps(report,indent=2)+'\n');b.update(program=pin(p),outer_layout_reuse_parent=census['binding'],outer_layout_reuse_review=pin(rp));(a.output/'RUN.json').open('x').write(json.dumps(b,indent=2)+'\n')
    print('HOST_SOURCE_EXACT_LAYOUT_REUSE',len(pairs),'of',len(census['pairs']),'ONLY_DEVICE_SCREEN_PENDING',flush=True)
if __name__=='__main__':main()

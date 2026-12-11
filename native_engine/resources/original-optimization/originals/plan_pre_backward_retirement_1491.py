"""Reuse the qualified scalar CQ completion at a proven loss/backward boundary.

All future declared reads and private-cache pins remain live. The extra read
does not commit a training step. No numerical instruction or input is changed.
"""
import argparse,copy,inspect,json
from pathlib import Path
import compile_variant_completion_liveness_685 as liveness
from qualify_reporting_followup import sha,save
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
SCHEMA='one_explicit_pre_backward_blocking_scalar_completion_v1'

def policy(program,binary):
    p=program
    module=next(v for v in p['modules']if v['image']['binary_id']==binary)
    assert pin(module['metadata']['path'])==module['metadata']
    main=read(module['metadata']['path'])['programs'][0]
    scalar=[i for i,v in enumerate(main['outputs'])if v['desc']['shape']==[]]
    assert len(scalar)==1 and len(main['outputs'])>=2
    names=[('first',p['completion_indices']['first'],p['completion_keep_cells']['first'])]
    names += [(v['block'],v['completion_index'],v['completion_keep_cells'])for v in p['variant_schedule']['startup']+p['variant_schedule']['cycle']]
    points=[];pins=set(p['bootstrap_cache_input_cells_retained_through_device_close'])
    for block,completion,keep in names:
        seq=p['blocks'][block]
        producers=[i for i,v in enumerate(seq)if v['kind']=='submit'and v['binary_id']==binary and v['program']==0]
        assert len(producers)==1
        at=producers[0];index=next(i for i in range(at+1,completion)if seq[i]['kind']=='submit')
        cell=seq[at]['outputs'][scalar[0]]
        assert all(cell not in v['outputs']for v in seq[at+1:index])
        future=set(liveness.backward(seq[index:],set(keep)))|pins|{cell}
        points.append(dict(block=block,before_event=index,scalar_cell=cell,untilize=True,
            keep_cells=sorted(future),final_completion_event_unchanged=completion,
            following_submit_binary=seq[index]['binary_id']))
    return dict(schema=SCHEMA,points=points,additional_device_scalar_reads_per_step=1,
        step_commit_stays_at_original_final_completion=True,
        no_numerical_operation_or_rng_state_change=True,no_alias_credit=True)

source=inspect.getsource(liveness.simulate).replace('def simulate(', 'def safety_simulate(')
a=' cells=set();maximum=0;released=0;s=p[\'variant_schedule\'];prefix=1+len(s[\'startup\'])'
b=a+"\n points={id(p['blocks'][v['block']]):v for v in p['pre_backward_completion_retirement']['points']}"
assert source.count(a)==1;source=source.replace(a,b)
a='  for i,e in enumerate(seq):\n'
b=a+'''   point=points.get(id(seq))
   if point and i==point['before_event']:
    assert point['scalar_cell']in cells,'MISSING_COMPLETION_SCALAR'
    released+=len(cells-set(point['keep_cells']));cells.intersection_update(point['keep_cells'])
'''
assert source.count(a)==1;source=source.replace(a,b)
exec(compile(source,__file__,'exec'),globals())

def main():
    a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True)
    a.add_argument('--scalar-producer-binary',type=int,required=True);a.add_argument('--output',type=Path,required=True);a=a.parse_args()
    assert not a.output.exists();run=read(a.run);assert pin(run['program']['path'])==run['program'];parent=read(run['program']['path'])
    p=copy.deepcopy(parent);p['pre_backward_completion_retirement']=policy(p,a.scalar_producer_binary)
    simulations=[safety_simulate(p,n)for n in sorted({1+len(p['variant_schedule']['startup']),5,24,65})]
    negative=copy.deepcopy(p);first=negative['pre_backward_completion_retirement']['points'][0]
    needed=negative['blocks'][first['block']][first['before_event']]['inputs'][0]
    assert needed in first['keep_cells'];first['keep_cells'].remove(needed)
    try:safety_simulate(negative,5)
    except AssertionError as e:rejection=repr(e)
    else:raise AssertionError('MISSING_FUTURE_INPUT_NOT_REJECTED')
    assert p['blocks']==parent['blocks']and p['modules']==parent['modules']and p['initializers']==parent['initializers']
    a.output.mkdir();save(a.output/'PROGRAM.json',p);run['program']=pin(a.output/'PROGRAM.json');save(a.output/'RUN.json',run)
    save(a.output/'PHASE_RETIREMENT_REVIEW.json',dict(status='HOST_READINESS_AND_ALL_FUTURE_INPUTS_PASS;NOT_HARDWARE_ACCEPTANCE',
        parent_run=pin(a.run),program=run['program'],run=pin(a.output/'RUN.json'),producer=pin(Path(__file__)),
        scalar_producer_binary=a.scalar_producer_binary,policy=p['pre_backward_completion_retirement'],simulations=simulations,
        negative=dict(removed_required_cell=needed,rejection=rejection),
        one_extra_genuine_blocking_CQ_scalar_read=True,no_wait_tensor_assumption=True,no_partial_training_step_commit=True,
        numerical_modules_layouts_inputs_RNG_and_operation_order_unchanged=True))
    live=read(a.run.parent/'LIVENESS_REVIEW.json')
    live.update(program=run['program'],run=pin(a.output/'RUN.json'),parent_liveness_review=pin(a.run.parent/'LIVENESS_REVIEW.json'),
        one_extra_pre_backward_CQ_completion_explicit=True)
    save(a.output/'LIVENESS_REVIEW.json',live)
    print('PRE_BACKWARD_COMPLETION_PLAN_READY;ALL_FUTURE_INPUTS_AVAILABLE;ONE_EXPLICIT_CQ_READ',flush=True)

if __name__=='__main__':main()

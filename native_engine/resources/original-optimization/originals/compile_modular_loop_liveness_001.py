"""Conservative wrapper liveness at existing device-completion boundaries.

No physical alias, readonly or Binary-private-cache inference. All submit
inputs MAY_READ_WRITE. All phi sources are actual reads even for unused ports.
The steady-loop fixed point uses body/carry/tail IR, never unrolled last_use.
"""
from pathlib import Path
import argparse,json,copy
from qualify_reporting_followup import save,sha,inventory
from combined_safe_program_specs_host_001 import guard
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
def backward(events,live):
    live=set(live)
    for e in reversed(events):live.difference_update(e['outputs']);live.update(e['inputs'])
    return live
def before_phi(bindings,live):
    return (set(live)-{b['destination_cell'] for b in bindings})|{b['source_cell'] for b in bindings}
def compile_liveness(plan):
    loop=plan['compiled_recurrent_loop'];events=plan['events']
    assert loop['all_submit_input_cells_MAY_READ_WRITE'] and loop['unrolled_future_last_use_MUST_NOT_be_used']
    assert loop['distinct_Binary_private_cache_instances_preserved']
    body=[events[c] for c in loop['body_call_ids']]
    first=loop['iterations'][0];steady=loop['iterations'][1:];assert first['step']==2 and steady
    tail=[events[c] for c in loop['tail_call_ids']]
    tail_required=before_phi(loop['tail_input_bindings'],backward(tail,set()))
    live_exit=set(tail_required);rounds=0
    while True:
        rounds+=1;assert rounds<100,'NONCONVERGENT_LIVENESS'
        live_entry=backward(body,live_exit)
        new=live_exit|set().union(*(before_phi(i['input_bindings'],live_entry) for i in steady))
        if new==live_exit:break
        live_exit=new
    body_barrier=plan['steps'][1]['loss_readback_call']
    index=loop['body_call_ids'].index(body_barrier)
    assert events[body_barrier]['kind']=='to_host' and events[body_barrier]['blocking']
    body_keep=backward(body[index+1:],live_exit)
    begin,end=loop['bootstrap_call_range'];bootstrap=events[begin:end+1]
    bootstrap_barrier=plan['steps'][0]['loss_readback_call']
    assert events[bootstrap_barrier]['kind']=='to_host' and events[bootstrap_barrier]['blocking']
    bootstrap_exit=before_phi(first['input_bindings'],live_entry)
    bootstrap_keep=backward(bootstrap[bootstrap_barrier-begin+1:],bootstrap_exit)
    return dict(schema='completion_boundary_loop_wrapper_liveness_v1',
        barriers=[dict(numerical_call=bootstrap_barrier,keep_cells=sorted(bootstrap_keep),role='bootstrap'),
                  dict(numerical_call=body_barrier,keep_cells=sorted(body_keep),role='steady_body')],
        fixed_point_rounds=rounds,loop_entry_cells=len(live_entry),loop_exit_cells=len(live_exit),
        tail_input_dependencies_included=True,all_phi_sources_read_in_parallel_before_assignment=True,
        all_submit_inputs_MAY_READ_WRITE=True,no_Binary_private_cache_or_physical_alias_credit=True,
        existing_device_loss_completion_REQUIRED=True,no_unrolled_future_last_use=True,
        HOST_backings_Binaries_layouts_and_cache_owners_retained=True,
        new_device_waits_conversions_submits_numerical_images=0)
def simulate(plan,liveness,*,corrupt=False):
    loop=plan['compiled_recurrent_loop'];events=plan['events'];cells=set();maximum=0;retired=0
    keep={x['numerical_call']:set(x['keep_cells']) for x in liveness['barriers']}
    def phi(bindings):
        nonlocal cells
        for b in bindings:assert b['source_cell'] in cells,('MISSING_PHI_SOURCE',b['source_cell'])
        cells.update(b['destination_cell'] for b in bindings)
    def execute(numerical,diagnostic):
        nonlocal cells,maximum,retired
        for n,d in zip(numerical,diagnostic,strict=True):
            e=events[n]
            for root in e['inputs']:assert root in cells,('MISSING_DECLARED_INPUT',d,n,root)
            cells.update(e['outputs']);maximum=max(maximum,len(cells))
            if n in keep:
                wanted=keep[n];assert wanted<=cells,('KEEP_SET_CONTAINS_UNDEFINED_CELL',n,sorted(wanted-cells)[:8])
                retired+=len(cells-wanted);cells.intersection_update(wanted)
    begin,end=loop['bootstrap_call_range'];execute(list(range(begin,end+1)),list(range(begin,end+1)))
    for i in loop['iterations']:
        phi(i['input_bindings']);execute(loop['body_call_ids'],i['source_call_ids'])
    phi(loop['tail_input_bindings']);execute(loop['tail_call_ids'],loop['tail_call_ids'])
    return dict(maximum_cells=maximum,retirement_events_removed_handles=retired,final_cells=len(cells),
        all_original_input_and_phi_cells_available=True,no_values_or_physical_alias_inferred=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--real-HOST-review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();guard();assert not a.output.exists();real=read(a.real_HOST_review)
    assert pin(real['plan']['path'])==real['plan'];plan=read(real['plan']['path']);seal=read(plan['source']['path'])
    assert inventory(Path(seal['source']))==seal['inventory']
    compiled=compile_liveness(plan);proof=simulate(plan,compiled)
    # Deliberately lose a declared next-body carry source at the first barrier.
    bad=copy.deepcopy(compiled);first=plan['compiled_recurrent_loop']['iterations'][0]
    victim=next(b['source_cell'] for b in first['input_bindings'] if b['source_cell'] in bad['barriers'][0]['keep_cells'])
    bad['barriers'][0]['keep_cells'].remove(victim)
    try:simulate(plan,bad)
    except AssertionError as e:negative=dict(deliberately_removed_cell=victim,observed_rejection=repr(e))
    else:raise AssertionError('CORRUPT_RETIREMENT_NOT_REJECTED')
    a.output.mkdir();plan['compiled_loop_liveness']=compiled;save(a.output/'PLAN_001.json',plan)
    real.update(previous_real_HOST_proof=pin(a.real_HOST_review),plan=pin(a.output/'PLAN_001.json'),producer=pin(Path(__file__)),
        symbolic_liveness=proof,negative_liveness_control=negative,physical_memory_and_device_accuracy_NOT_proven=True)
    save(a.output/'REAL_HOST_PORTS_REVIEW_001.json',real)
    assert inventory(Path(seal['source']))==seal['inventory'];guard()
    print('COMPLETION_LOOP_LIVENESS_HOST_PROOF',plan['source_training_steps'],proof,'keep',
        [(b['role'],len(b['keep_cells'])) for b in compiled['barriers']],flush=True)
if __name__=='__main__':main()

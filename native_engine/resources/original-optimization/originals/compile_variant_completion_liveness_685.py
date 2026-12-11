"""Generalize the accepted completion-boundary liveness to periodic variants.

Wrapper ownership only. All submit inputs and all phi sources are reads.
No tensor alias/readonly/private-cache inference, no new device synchronization.
"""
import argparse,copy,json
from pathlib import Path
from compile_modular_loop_liveness_001 import backward
from qualify_reporting_followup import sha,save
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
def before_phi(bindings,live):
 return (set(live)-{v['destination']for v in bindings})|{v['source']for v in bindings if v['kind']=='cell'}
def compile_liveness(program):
 p=copy.deepcopy(program);assert p['schema']=='experimental_compact_training_program_variants_v3'
 assert p['all_submit_inputs_MAY_READ_WRITE']and p['no_physical_alias_or_readonly_credit']and not p['trace_replay']
 schedule=p['variant_schedule'];startup=schedule['startup'];cycle=schedule['cycle'];assert cycle
 pins=set(p['bootstrap_cache_input_cells_retained_through_device_close'])
 tail=backward(p['blocks']['finalization'],set())
 def code(row):return p['blocks'][row['block']]
 def ending(row):return before_phi(row['final_bindings'],tail)|pins
 exits=[ending(row)for row in cycle];rounds=0
 while True:
  rounds+=1;assert rounds<=len(p['cell_labels'])+1,'NONCONVERGENT_PERIODIC_LIVENESS'
  new=[]
  for i,row in enumerate(cycle):
   nxt=cycle[(i+1)%len(cycle)];entry=backward(code(nxt),exits[(i+1)%len(cycle)])
   # Both the first traversal and recurring traversal remain conservative.
   new.append(exits[i]|before_phi(nxt['bindings'],entry)|before_phi(nxt['entry_bindings'],entry)|pins)
  if new==exits:break
  exits=new
 def keep(row,live):
  seq=code(row);at=row['completion_index'];e=seq[at]
  assert e['kind']=='to_host'and e['blocking']and len(e['readbacks'])==1 and e['readbacks'][0]['shape']==[]
  return sorted(backward(seq[at+1:],live)|pins)
 for row,live in zip(cycle,exits,strict=True):row['completion_keep_cells']=keep(row,live)
 live=before_phi(cycle[0]['entry_bindings'],backward(code(cycle[0]),exits[0]))|pins
 live|=before_phi(schedule['startup_final_bindings'],tail)
 for row in reversed(startup):
  row['completion_keep_cells']=keep(row,live)
  live=before_phi(row['entry_bindings'],backward(code(row),live))|pins
 first=p['blocks']['first'];at=p['completion_indices']['first'];assert first[at]['kind']=='to_host'and first[at]['blocking']
 p['completion_keep_cells']['first']=sorted(backward(first[at+1:],live)|pins)
 schedule['retention']='COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT'
 proof=dict(schema='variant_completion_wrapper_fixed_point_v1',fixed_point_rounds=rounds,
  first_keep_cells=len(p['completion_keep_cells']['first']),startup_keep_cells=[len(v['completion_keep_cells'])for v in startup],
  cycle_keep_cells=[len(v['completion_keep_cells'])for v in cycle],registered_cells=len(p['cell_labels']),
  all_phi_sources_read_before_parallel_assignment=True,all_submit_inputs_MAY_READ_WRITE=True,
  private_cache_external_input_pins_retained=sorted(pins),no_physical_alias_or_readonly_credit=True,
  existing_blocking_device_scalar_CQ0_readback_required=True,new_device_waits_conversions_submits_or_numerical_changes=0,
  no_unrolled_future_last_use=True,HOST_backings_Binaries_layouts_and_cache_owners_retained=True)
 p['variant_completion_liveness']=proof
 return p
def simulate(p,count,*,remove_first=None):
 cells=set();maximum=0;released=0;s=p['variant_schedule'];prefix=1+len(s['startup'])
 def bind(bs):
  assert all(b['kind']=='scalar'or b['source']in cells for b in bs),'MISSING_PHI_SOURCE'
  cells.update(b['destination']for b in bs)
 def execute(seq,at=None,keep=None):
  nonlocal cells,maximum,released
  for i,e in enumerate(seq):
   assert set(e['inputs'])<=cells,('MISSING_DECLARED_INPUT',e['source_call'],sorted(set(e['inputs'])-cells)[:5])
   cells.update(e['outputs']);maximum=max(maximum,len(cells))
   if i==at:released+=len(cells-set(keep));cells.intersection_update(keep)
 execute(p['blocks']['initialization'])
 for step in range(1,count+1):
  if step==1:
   wanted=set(p['completion_keep_cells']['first']);wanted.discard(remove_first)
   execute(p['blocks']['first'],p['completion_indices']['first'],wanted)
  else:
   row=s['startup'][step-2]if step<=prefix else s['cycle'][(step-prefix-1)%len(s['cycle'])]
   bind(row['entry_bindings']if step<prefix+len(s['cycle'])+1 else row['bindings'])
   execute(p['blocks'][row['block']],row['completion_index'],row['completion_keep_cells'])
 final=s['startup_final_bindings']if count==prefix else s['cycle'][(count-prefix-1)%len(s['cycle'])]['final_bindings']
 bind(final);execute(p['blocks']['finalization'])
 return dict(steps=count,maximum_defined_cells=maximum,final_cells=len(cells),retired_wrapper_handles=released,all_declared_inputs_and_phi_sources_available=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a=a.parse_args();assert not a.output.exists()
 run=read(a.run);assert pin(run['program']['path'])==run['program'];original=read(run['program']['path']);p=compile_liveness(original)
 counts=sorted({1+len(p['variant_schedule']['startup']),5,24,65});simulations=[simulate(p,n)for n in counts]
 first_keep=set(p['completion_keep_cells']['first']);nxt=p['variant_schedule']['startup'][0]if p['variant_schedule']['startup']else p['variant_schedule']['cycle'][0]
 external=backward(p['blocks'][nxt['block']],set());victim=min(first_keep&external)
 try:simulate(p,5,remove_first=victim)
 except AssertionError as e:negative=dict(removed_required_first_boundary_cell=victim,rejection=repr(e))
 else:raise AssertionError('MISSING_FUTURE_INPUT_NOT_REJECTED')
 assert p['modules']==original['modules']and p['blocks']==original['blocks']and p['initializers']==original['initializers']
 a.output.mkdir();save(a.output/'PROGRAM.json',p);run['program']=pin(a.output/'PROGRAM.json');run['completion_liveness_candidate']=pin(Path(__file__));save(a.output/'RUN.json',run)
 save(a.output/'LIVENESS_REVIEW.json',dict(status='HOST_PERIODIC_LIVENESS_ONLY;NOT_HARDWARE_ACCEPTANCE',policy=p['variant_completion_liveness'],simulations=simulations,negative=negative,
  parent_run=pin(a.run),program=pin(a.output/'PROGRAM.json'),run=pin(a.output/'RUN.json'),all_numerical_modules_instructions_and_inputs_unchanged=True,producer=pin(Path(__file__))))
 print('PERIODIC_COMPLETION_LIVENESS_COMPILED',p['variant_completion_liveness']['first_keep_cells'],p['variant_completion_liveness']['cycle_keep_cells'],'kept;NOT physical acceptance',flush=True)
if __name__=='__main__':main()

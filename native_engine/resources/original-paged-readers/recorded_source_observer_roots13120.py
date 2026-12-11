"""Recorded source lifetimes, additionally retaining all runtime observers."""
import inspect
from pathlib import Path
import prepare_recorded_source_lifetimes13117 as original

def candidate(program):
 value=original.candidate(program)
 experiment=value['experimental_owned_forward']
 roots=sorted(set(experiment['optimizer_state_cells']+experiment['final_optimizer_state_cells']+experiment['output_labels']))
 for point in value['owner_completion_retirement']['points']:
  point['keep_cells']=sorted(set(point['keep_cells'])|set(roots))
 value['owner_completion_retirement']['additional_runtime_observer_roots']=roots
 return value
scope=dict(vars(original),candidate=candidate,__file__=str(Path(__file__).resolve()))
exec(compile(inspect.getsource(original.main),str(Path(__file__).resolve()),'exec'),scope)
if __name__=='__main__':scope['main']()

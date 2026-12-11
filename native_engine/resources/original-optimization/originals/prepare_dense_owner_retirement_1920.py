"""Reuse genuine CQ retirement for bounded Dense12 owner generations.

Namespaces are actual source-defined destination owners, never model names.
The configurable pending-owner limit controls only temporary retention. Every
future declared read/phi and opaque-cache pin remains live. No numerical node,
input, dependency, seed, step commit, alias permission or kernel changes.
"""
import argparse,copy,json
from pathlib import Path
from compile_variant_completion_liveness_685 import backward
from plan_streamed_owner_retirement_1678 import simulate
from qualify_reporting_followup import sha,save
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
def destination_owners(program):
 owners={}
 for seq in program['blocks'].values():
  for op in seq:
   if 'initializer'not in op:continue
   item=program['initializers'][op['initializer']]
   if item['kind']=='source_defined_dense_identity_v1':
    for cell in op['outputs']:
     assert cell not in owners;owners[cell]=item['namespace']
 bindings=program['variant_schedule']['startup_final_bindings'][:]
 for row in program['variant_schedule']['startup']+program['variant_schedule']['cycle']:
  bindings.extend(row['bindings']+row['entry_bindings']+row['final_bindings'])
 def assign(dst,src):
  if src not in owners:return
  if dst in owners:assert owners[dst]==owners[src],'CONFLICTING_DESTINATION_OWNER'
  owners[dst]=owners[src]
 for turn in range(len(program['cell_labels'])+1):
  count=len(owners)
  for seq in program['blocks'].values():
   for op in seq:
    if op['kind']=='toLayout'and len(op['inputs'])==len(op['outputs'])==1:assign(op['outputs'][0],op['inputs'][0])
  for binding in bindings:
   if binding['kind']=='cell':assign(binding['destination'],binding['source'])
  if len(owners)==count:break
 else:raise AssertionError('DESTINATION_OWNER_PROPAGATION_NOT_CONVERGED')
 return owners,turn+1

def transform(parent,pending):
 assert type(pending)is int and pending>0
 assert not parent['trace_replay']and parent['all_submit_inputs_MAY_READ_WRITE']and parent['no_physical_alias_or_readonly_credit']
 assert 'owner_completion_retirement'not in parent and 'pre_backward_completion_retirement'not in parent
 p=copy.deepcopy(parent);p['pre_backward_completion_retirement']=dict(points=[])
 pins=set(p['bootstrap_cache_input_cells_retained_through_device_close']);points=[];regions=[]
 owner_cells,owner_rounds=destination_owners(p)
 rows=[('first',p['completion_indices']['first'],p['completion_keep_cells']['first'])]
 rows.extend((r['block'],r['completion_index'],r['completion_keep_cells'])for r in p['variant_schedule']['startup']+p['variant_schedule']['cycle'])
 for block,completion,keep in rows:
  seq=p['blocks'][block];previous=None;count=0;owners=[]
  for index,op in enumerate(seq[:completion]):
   tags={owner_cells[cell]for cell in op['inputs']if cell in owner_cells}
   if not tags:continue
   assert len(tags)==1,'MULTI_OWNER_DESTINATION_BOUNDARY_REQUIRES_EXPLICIT_ANALYSIS'
   namespace,=tags;assert type(namespace)is int and 0<=namespace<2**64
   if namespace==previous:continue
   if count==pending:
    live=sorted(backward(seq[index:],set(keep))|pins)
    points.append(dict(block=block,before_event=index,keep_cells=live,reason='bounded_dense_destination_owner_generations'))
    count=0
   owners.append(dict(before_event=index,namespace=namespace));count+=1;previous=namespace
  # Recurrent ownership follows only explicit layout edges and phi bindings;
  # no alias, mutation or arbitrary numerical-output inference is permitted.
  if owners:assert len(owners)>pending,'NO_CAPACITY_RETIREMENT_NEEDED_FOR_OWNER_COUNT'
  regions.append(dict(block=block,owner_regions=owners))
 p['owner_completion_retirement']=dict(schema='streamed_owner_completion_retirement_v1',anchor='private_qualified_counter_input_copy',anchor_shape=[32],anchor_dtype='Float32',anchor_bytes=128,anchor_untilize=False,anchor_blocking=True,points=points,no_training_graph_or_numerical_input_change=True,original_step_and_RNG_commit_boundaries_unchanged=True,all_opaque_bootstrap_cache_input_pins_retained=sorted(pins))
 assert points and all(v['block']!='initialization'for v in points)
 assert len(p['scalar_module']['definition']['HOST_counter_vector'])==32
 return p,dict(max_pending_owner_regions=pending,owner_protocol='source_defined_dense_identity_v1',actual_regions=regions,tagged_destination_cells=len(owner_cells),propagation_rounds=owner_rounds,ownership_edges='EXPLICIT_SOURCE_TAG_TO_LAYOUT_AND_PHI_ONLY')
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--pending-owners',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
 run=read(a.run);assert pin(run['program']['path'])==run['program'];parent=read(run['program']['path']);program,selection=transform(parent,a.pending_owners)
 simulations=[simulate(program,n)for n in sorted({1+len(program['variant_schedule']['startup']),5,24,65})]
 point=program['owner_completion_retirement']['points'][0];victim=min(point['keep_cells'])
 try:simulate(program,5,(point['block'],point['before_event'],victim))
 except AssertionError:pass
 else:raise AssertionError('MISSING_FUTURE_INPUT_NOT_REJECTED')
 a.output.mkdir();save(a.output/'PROGRAM.json',program);proof=a.output/'OWNER_RETIREMENT_REVIEW.json'
 save(proof,dict(status='HOST_LIVENESS_AND_LITERAL_RUNTIME_REUSE_ONLY;ACTUAL_CAPACITY_AND_ACCURACY_PENDING',parent_run=pin(a.run),program=pin(a.output/'PROGRAM.json'),selection=selection,simulations=simulations,negative_missing_future_input_rejected=True,all_numerical_blocks_modules_initializers_and_ports_unchanged=True,new_completion_bytes=128,producer=pin(Path(__file__))))
 run.update(program=pin(a.output/'PROGRAM.json'),dense_owner_retirement_parent_run=pin(a.run),dense_owner_retirement_proof=pin(proof));save(a.output/'RUN.json',run)
 print('DENSE_OWNER_RETIREMENT_HOST_READY',len(program['owner_completion_retirement']['points']),'points;',a.pending_owners,'pending-owner limit;NOT CAPACITY OR NUMERICAL ACCEPTANCE',flush=True)
if __name__=='__main__':main()

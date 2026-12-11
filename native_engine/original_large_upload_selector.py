"""Complete preparation and retire dead owners before large physical uploads.

No training instructions, numerical kernels, aliases or steady-state fences
change. Reuse the existing CQ anchor and conservative declared-input liveness.
"""
import argparse,copy,hashlib,json
from pathlib import Path
from .liveness import backward
from .original_streamed_owner_lifetimes import simulate
pin=lambda p:dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
read=lambda p:json.loads(Path(p).read_text())
def candidate(original,threshold,*,identity_field='source_call'):
 p=copy.deepcopy(original);policy=p['experimental_compile_load_lifetimes']['owner_policy'];pins=set(p['bootstrap_cache_input_cells_retained_through_device_close']);added=[]
 keeps={'first':p['completion_keep_cells']['first']};keeps.update({x['block']:x['completion_keep_cells']for x in p['variant_schedule']['startup']+p['variant_schedule']['cycle']})
 have={(x['block'],x['before_event'])for x in policy['points']}
 for block,keep in keeps.items():
  seq=p['blocks'][block];creators={o['outputs'][0]:o for o in seq if o['kind']in('create_owned_host','create_borrowed_host')}
  for i,e in enumerate(seq):
   if e['kind']!='toLayout'or len(e['inputs'])!=1 or(block,i)in have:continue
   creator=creators.get(e['inputs'][0])
   if creator is None or creator['bytes']<threshold:continue
   live=backward(seq[i:],set(keep))|pins
   policy['points'].append(dict(block=block,before_event=i,keep_cells=sorted(live),reason='PREPARATION_ONLY_BEFORE_LARGE_DECLARED_HOST_UPLOAD'))
   identity={'source_creator_call':creator[identity_field]} if identity_field=='source_call' else {'direct_initializer':creator.get(identity_field)}
   added.append(dict(block=block,before_event=i,**identity,logical_upload_bytes=creator['bytes'],keep_cells=len(live)))
 policy['points'].sort(key=lambda x:(x['block'],x['before_event']));assert added
 p['experimental_compile_load_lifetimes']['large_upload_completion_boundaries']=added
 p['experimental_compile_load_lifetimes']['large_upload_threshold_bytes']=threshold
 return p,added

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--binding',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--threshold-bytes',type=int,default=1<<30);a=ap.parse_args();b=read(a.binding);assert pin(b['program']['path'])==b['program'];old=read(b['program']['path']);new,added=candidate(old,a.threshold_bytes)
 inverse=copy.deepcopy(new);inverse['experimental_compile_load_lifetimes']=old['experimental_compile_load_lifetimes'];assert inverse==old
 sim=copy.deepcopy(new);sim.setdefault('pre_backward_completion_retirement',dict(points=[]));sim['owner_completion_retirement']=new['experimental_compile_load_lifetimes']['owner_policy'];reviews=[simulate(sim,n)for n in(4,5,24,65)]
 a.output.mkdir();pp=a.output/'PROGRAM.json';pp.write_text(json.dumps(new,indent=2)+'\n');proof=a.output/'UPLOAD_LIFETIMES_REVIEW.json';proof.write_text(json.dumps(dict(parent_binding=pin(a.binding),parent_program=b['program'],candidate_program=pin(pp),threshold_bytes=a.threshold_bytes,added=added,simulations=reviews,all_instructions_kernels_RNG_precision_and_steady_state_schedule_unchanged=True,only_preparation_owner_retirement_changes=True,producer=pin(__file__),hardware_acceptance=False),indent=2)+'\n');b.update(program=pin(pp),large_upload_lifetimes_parent=pin(a.binding),large_upload_lifetimes_review=pin(proof));(a.output/'RESULT.json').write_text(json.dumps(b,indent=2)+'\n');print('PREPARATION_UPLOAD_LIFETIME_BOUNDARIES',len(added),'NO_NEW_TRAINING_FENCE_OR_NUMERICAL_OPERATION',flush=True)
if __name__=='__main__':main()

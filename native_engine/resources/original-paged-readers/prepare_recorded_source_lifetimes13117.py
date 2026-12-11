"""Use proven conservative lifetime sets in the existing recorded owner path.

Only normal shared-owner retirement at declared source last uses is connected.
The physical workspace root survives completion, and the unchanged firmware
program order controls reuse. No numerical operation or HOST boundary is added.
"""
import argparse,copy,json
from pathlib import Path
from qualify_reporting_followup import sha,save
from plan_streamed_owner_retirement_1678 import simulate
from compile_variant_completion_liveness_685 import backward
R=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(Path(p).resolve()),sha256=sha(p))
def candidate(original):
 assert not original['owner_completion_retirement']['points']
 assert original['variant_schedule']['retention']=='COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT'
 p=copy.deepcopy(original);policy=copy.deepcopy(p['experimental_compile_load_lifetimes']['owner_policy'])
 assert policy['schema']=='streamed_owner_completion_retirement_v1'and policy['preparation_only']
 assert policy['no_training_graph_or_numerical_input_change']and policy['original_step_and_RNG_commit_boundaries_unchanged']
 policy['preparation_only']=False
 policy['no_new_recorded_training_CQ_or_retirement']=False
 policy['no_new_recorded_training_CQ']=True
 policy['recorded_device_ordered_retirement']=True
 policy['scope']='CONSERVATIVE_DECLARED_INPUT_LIFETIMES;PHYSICAL_ROOT_RETAINED_THROUGH_TERMINAL_COMPLETION'
 p['owner_completion_retirement']=policy
 inverse=copy.deepcopy(p);inverse['owner_completion_retirement']=original['owner_completion_retirement'];assert inverse==original
 return p

def main():
 ap=argparse.ArgumentParser()
 for k in('binding','output'):ap.add_argument('--'+k,type=Path,required=True)
 a=ap.parse_args();assert not a.output.exists();b=read(a.binding);assert pin(b['program']['path'])==b['program'];old=read(b['program']['path']);p=candidate(old)
 sim=copy.deepcopy(p);sim.setdefault('pre_backward_completion_retirement',dict(points=[]));reviews=[simulate(sim,n)for n in(4,5,24,65)]
 victim=None
 for point in p['owner_completion_retirement']['points']:
  needed=backward(p['blocks'][point['block']][point['before_event']:],set())&set(point['keep_cells'])
  if needed:victim=(point['block'],point['before_event'],min(needed));break
 assert victim is not None
 try:simulate(sim,5,victim)
 except AssertionError as e:negative=dict(removed_required_future_input=list(victim),rejection=repr(e))
 else:raise AssertionError('MISSING_FUTURE_INPUT_NOT_REJECTED')
 a.output.mkdir();save(a.output/'PROGRAM.json',p);proof=a.output/'RECORDED_OWNER_LIFETIMES.json'
 save(proof,dict(status='ALL_DECLARED_INPUTS_AND_PHI_AVAILABLE_AT_4_5_24_65;DEVICE_FIT_PENDING',parent=pin(a.binding),original_program=b['program'],program=pin(a.output/'PROGRAM.json'),simulations=reviews,negative=negative,source_policy=p['experimental_compile_load_lifetimes']['producer'],inverse_only_recorded_owner_policy_exact=True,all_MAY_READ_WRITE_inputs_future_phi_and_bootstrap_roots_preserved=True,no_tensor_alias_or_readonly_permission_added=True,no_arithmetic_dtype_reduction_RNG_or_step_commit_change=True,no_new_recorded_HOST_CQ_or_numerical_submit=True,physical_root_must_remain_owned_through_actual_completion=True,producer=pin(__file__),simulator=pin(R/'plan_streamed_owner_retirement_1678.py')))
 b.update(program=pin(a.output/'PROGRAM.json'),recorded_lifetime_parent=pin(a.binding),recorded_lifetime_proof=pin(proof));save(a.output/'RESULT.json',b)
 print('RECORDED_SOURCE_LIFETIMES_READY',len(p['owner_completion_retirement']['points']),'SIMULATIONS_AND_NEGATIVE_PASS;NO_HARDWARE_ACCEPTANCE',flush=True)
if __name__=='__main__':main()

"""HOST geometry/source/resource checks before a bounded dQ component run."""
from pathlib import Path
import hashlib
from qualify_reporting_followup import save,sha
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from query_packet_DQ_4509 import QueryPacketDQ,qualified_packet_mma
from distributed_KV_cache_3386 import transform
from resident_CB_source_relocation_3155 import specialize_literal_conditionals
from full_statistics_query_backward_3233 import FullStatisticsQueryBackward
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end

R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
CASES=[dict(B=1,H=4,S=160,D=64,KV=2,reference_Q=160),
       dict(B=2,H=3,S=96,D=64,KV=1,reference_Q=96),
       dict(B=1,H=16,S=4096,D=128,KV=2,reference_Q=128),
       dict(B=1,H=32,S=4096,D=128,KV=8,reference_Q=128)]

def function(source,name):
 a=source.index('void '+name+'(');opening=source.index('{',a)
 return source[a:block_end(source,opening)]

def main():
 output=M/'query-packet-DQ-HOST-4510';assert not output.exists();output.mkdir()
 rows=[]
 for i,c in enumerate(CASES):
  b,h,s,d,kv,ref=(c[k]for k in ('B','H','S','D','KV','reference_Q'))
  g=UniformReferenceQueryContext(b,h,s,d,query_tokens=s,reference_query_tokens=ref,score_scale=d**-.5)
  plan=QueryPacketDQ(g,'dq');original=FullStatisticsQueryBackward(g,'dq').program();p=plan.program()
  old,_=specialize_literal_conditionals(original['kernels'][1]['cpp_source']);new=p['kernels'][1]['cpp_source']
  for name in ('exponential_tile','backward_probability','score_gradient','gradient_mma'):
   assert function(old,name)==function(new,name),name
  cached,proof=transform(p,g,kv,role='dq')
  cb_bytes=sum(x['total_size']for x in cached['cb_configs']);assert cb_bytes+131072<=1395968
  assert cached['num_tensors']==9 and proof['transport_replacements']==3
  qp=plan.rows_per_packet;st=s//32;dt=d//32;blocks=(st+qp-1)//qp
  pages=[(group*st+block*qp+lane)*dt+col for group in range(b*h)for block in range(blocks)for lane in range(qp)if block*qp+lane<st for col in range(dt)]
  assert sorted(pages)==list(range(b*h*st*dt)) and len(set(pages))==len(pages)
  row=dict(case=c,packet_rows=qp,score_tiles=qp,score_scratch_independent_of_S=True,
   original_k_phases={role:g.k_phase(role)for role in ('qk','dp','dq')},
   literal_per_row_derivative_and_gradient_mma_helpers=True,
   packet_MMA_source_exact_to_qualified_renderer=qualified_packet_mma(qp)in new,
   unique_complete_valid_output_page_coverage=True,padded_query_lanes_not_written=blocks*qp-st,
   kernel_precision_configurations_unchanged=all(p['kernels'][j]['kernel_config']==original['kernels'][j]['kernel_config']for j in range(3)),
   CB_bytes_per_core=cb_bytes,code_reserve_bytes=131072,qualified_available_L1_per_core=1395968,
   no_added_external_DRAM_workspace=True,KV_cache=proof)
  assert row['packet_MMA_source_exact_to_qualified_renderer']and row['kernel_precision_configurations_unchanged']
  save(output/f'PROGRAM_{i}.json',dict(program=cached,geometry=vars(g),proof=row))
  rows.append(row)
 for bad in (0,5):
  try:QueryPacketDQ(g,'dq',packet_rows=bad)
  except ValueError:pass
  else:raise AssertionError('unbounded/empty destination packet accepted')
 save(output/'RESULT.json',dict(status='HOST_QUERY_PACKET_DQ_BOUNDARIES_SOURCE_COVERAGE_AND_L1_PASS;DEVICE_PENDING',cases=rows,
  source=dict(path=str(R/'query_packet_DQ_4509.py'),sha256=sha(R/'query_packet_DQ_4509.py')),
  producer=dict(path=str(Path(__file__)),sha256=sha(Path(__file__))),no_native_numerical_or_model_performance_acceptance=True))
 for row in rows:print(row['case'],row['packet_rows'],row['CB_bytes_per_core'])
if __name__=='__main__':main()

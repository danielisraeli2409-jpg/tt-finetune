"""Focused source/physical schedule checks before any hardware launch."""
from pathlib import Path
from resident_FP32_group_reduce_4557 import FP32GroupReduce,CPP
from qualify_reporting_followup import save,sha
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
pin=lambda p:dict(path=str(p),sha256=sha(p))
def main():
 out=M/'FP32-group-reduce-HOST-4557';out.mkdir()
 specs=[dict(batch=1,heads=10,kv_heads=2,tokens=96,dimension=64),dict(batch=2,heads=12,kv_heads=3,tokens=160,dimension=96),dict(batch=1,heads=33,kv_heads=1,tokens=32,dimension=32),dict(batch=1,heads=16,kv_heads=2,tokens=4096,dimension=128),dict(batch=1,heads=32,kv_heads=8,tokens=4096,dimension=128)]
 original=(CPP/'attention_resident_backward_compute.cpp').read_text();start=original.index('template <uint32_t packed_rows_id, uint32_t scaler_id, uint32_t reduced_rows_id>\nFORCE_INLINE void exact_gqa_h_reduce');helper=original[start:block_end(original,original.index('{',start))]
 rows=[]
 for spec in specs:
  g=FP32GroupReduce(**spec);p=g.program();assert sum(c['total_size']for c in p['cb_configs'])==g.cb_bytes
  assert p['core_range']==dict(start=[0,0],end=[10,9])and p['num_tensors']==2
  if g.group_tiles==1:assert helper in p['kernels'][1]['cpp_source']
  else:assert helper.replace('ReduceInputBlockShape::single()','ReduceInputBlockShape::of('+str(g.group_tiles)+',1,1)')in p['kernels'][1]['cpp_source']
  assert g.cb_bytes+131072<=1395968
  st,dt=g.tokens//32,g.dimension//32;seen=set()
  for core in range(110):
   for job in range(core,g.jobs,110):
    d=job%dt;row=(job//dt)%st;kv=job//(dt*st);batch=kv//g.kv_heads;head=(kv%g.kv_heads)*g.group
    assert 0<=batch<g.batch and job not in seen;seen.add(job)
    for member in (0,g.group-1):
     page=((batch*g.heads+head+member)*st+row)*dt+d
     assert 0<=page<g.batch*g.heads*st*dt
  assert seen==set(range(g.jobs))
  offsets={((r//16)*2+right)*1024+(r%16)*64+byte for r in range(32)for right in range(2)for byte in range(64)}
  assert offsets==set(range(4096))
  rows.append(dict(geometry=spec,CB_bytes_per_core=g.cb_bytes,code_reserve=131072,output_tile_jobs=g.jobs,all_output_pages_written_exactly_once=True,literal_existing_FPU_H_reduce=True,private_staged_tiles=g.group,no_permuted_DRAM_tensor=True))
 for invalid in (dict(batch=1,heads=4,kv_heads=4,tokens=128,dimension=64),dict(batch=1,heads=5,kv_heads=2,tokens=128,dimension=64),dict(batch=1,heads=4,kv_heads=1,tokens=1057,dimension=64)):
  try:FP32GroupReduce(**invalid)
  except ValueError:pass
  else:raise AssertionError(invalid)
 save(out/'RESULT.json',dict(status='DIRECT_FP32_GROUP_H_REDUCE_SOURCE_L1_AND_OUTPUT_OWNERSHIP_HOST_PASS;DEVICE_PENDING',cases=rows,source=pin(R/'resident_FP32_group_reduce_4557.py'),accepted_compute_source=pin(CPP/'attention_resident_backward_compute.cpp'),producer=pin(Path(__file__)),MHA_identity_rejected_instead_of_changed=True))
 print('DIRECT_FP32_GROUP_REDUCE_HOST_PASS',[(x['geometry'],x['CB_bytes_per_core'])for x in rows])
if __name__=='__main__':main()

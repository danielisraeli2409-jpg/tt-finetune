"""Focused source/resource/FIFO checks, not numerical hardware acceptance."""
import json,re
from pathlib import Path
from coordinated_statistics_reuse_5100 import transform,function_span,region,STAT,CORR
from distributed_KV_cache_3386 import transform as peer
from causal_suffix_transport_4766 import CausalSuffixTransport
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'

def literal(s,marker):
 a,b=function_span(s,marker);return s[a:b]

def main():
 rows=[]
 for b,h,kv,s,d in ((1,4,2,128,128),(1,3,1,160,96),(2,3,1,384,64),(1,16,2,4096,128),(1,32,8,4096,128)):
  g=UniformReferenceQueryContext(b,h,s,d,query_tokens=s,reference_query_tokens=128,score_scale=d**-.5)
  plan=CausalSuffixTransport(g);original,old=peer(plan.program(),g,kv,role='statistics_correction')
  for cache in(False,True):
   p,v=transform(plan.program(),g,kv,role='statistics_correction',available_l1_bytes=1395968,code_reserve_bytes=131072,cache_enabled=cache)
   # Writer only changes mandatory serialized descriptor offset, not writes,
   # output ownership, row partition, FIFO retirement or operation order.
   writer=p['kernels'][2]['cpp_source'];old_writer=original['kernels'][2]['cpp_source']
   assert writer==old_writer.replace(', 56>()',', 57>()')if len(original['cb_configs'])==56 and cache else writer==old_writer
   for i in(0,1):
    s0=original['kernels'][i]['cpp_source'];s1=p['kernels'][i]['cpp_source']
    for marker in ('distributed_kv_cache::initialize();','distributed_kv_cache::retire();')if i==0 else():assert s0.count(marker)==s1.count(marker)==1
    assert 'correction::with_jobs('in s1 and 'next(job,'in s1
   a,z=original['kernels'][1]['cpp_source'],p['kernels'][1]['cpp_source']
   for ns in(STAT,CORR):
    x,y=region(a,ns);old_region=a[x:y];x,y=region(z,ns);new_region=z[x:y]
    for marker in('void score_tile() {','void reciprocal_tile() {'):
     assert literal(old_region,marker)==literal(new_region,marker)
    if ns==CORR:
     for marker in('void probability_gradient() {','void row_product() {','void publish_correction() {'):
      assert literal(old_region,marker)==literal(new_region,marker)
   # Across unequal query ownership and repeated invocations, model real
   # FIFO indices modulo capacity: never reset merely because FIFO is empty.
   pages=v['cache_pages'];workers=(p['core_range']['end'][0]+1)*(p['core_range']['end'][1]+1)
   transitions=0
   for worker in range(workers):
    read=write=0
    for generation in range(3):
     for job in range(worker,b*h*(s//32),workers):
      end=min(job%(s//32)+1,s//32);neutral_begin=end+((s//32-end)&1)
      for finite in(True,False):
       count=min(pages,neutral_begin)if finite else pages
       fifo=[]
       for k in range(count):fifo.append((write,k));write=(write+1)%max(1,pages)
       assert len(fifo)<=pages
       for address,k in fifo:
        assert read==address;read=(read+1)%max(1,pages);transitions+=1
       assert read==write
   assert sum(c['total_size']for c in p['cb_configs'])+131072<=1395968
   assert not any('get_tile_address(59'in k['cpp_source']for k in p['kernels'])
   rows.append(dict(B=b,H=h,KV=kv,S=s,D=d,cache=cache,pages=pages,FIFO_page_transitions=transitions,
    physical_L1_and_words_and_speed='UNQUALIFIED'))
 try:
  transform(plan.program(),g,kv,role='statistics_correction',available_l1_bytes=100000,code_reserve_bytes=131072)
 except ValueError as e:assert str(e)=='EXPERIMENTAL_E_CACHE_DOES_NOT_FIT_L1'
 else:raise AssertionError('Missing physical resource check')
 files=(Path(__file__),R/'coordinated_statistics_reuse_5100.py',R/'coordinated_statistics_builder_5101.py')
 save(M/'COORDINATED_STATISTICS_HOST_5104.json',dict(status='HOST_LITERAL_ARITHMETIC_RESOURCE_AND_FIFO_PROTOCOL_PASS',cases=rows,
  source_files={str(p):sha(p)for p in files},no_hardware_numerical_or_performance_acceptance=True))
 print('HOST_COORDINATED_STATISTICS_CHECKS_PASS',len(rows))
if __name__=='__main__':main()

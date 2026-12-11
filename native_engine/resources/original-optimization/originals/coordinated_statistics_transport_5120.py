"""Elide only transport into input FIFOs proven unused by retained correction.

Keep every FIFO credit, V/dY/statistics read and NoC completion boundary.
Tags describe initialized bytes, never an omitted K or mask generation.
"""
import hashlib,copy,re
from pathlib import Path
from coordinated_statistics_reuse_5100 import transform as owned,region,replace_once,CORR
SOURCE=Path(__file__).resolve()

def transform(original,geometry,kv_heads,**kwargs):
 p,proof=owned(original,geometry,kv_heads,**kwargs)
 if not kwargs.get('cache_enabled',True):return p,proof
 before=copy.deepcopy(p);s=p['kernels'][0]['cpp_source'];a,b=region(s,CORR);t=s[a:b]
 read='distributed_kv_cache::read(0u,krow*dt+d,CoreLocalMem<uint32_t>(k.get_write_ptr()+d*4096));'
 if 'if (!reuse_key) '+read in t:
  t=replace_once(t,'if (!reuse_key) '+read,'if(inner>=cache_count && !reuse_key) '+read)
  # The shared tag also guards V, so invalidation can only cause a real reread.
  t=replace_once(t,'l1_krow=krow;','l1_krow=(inner<cache_count)?0xffffffffu:krow;')
 else:
  # Padded row transport has unconditional reads and no invariant-row tag.
  assert 'reuse_key'not in t and 'l1_krow'not in t
  t=replace_once(t,read,'if(inner>=cache_count){'+read+'}')
 start=t.index('                mask.reserve_back(1);')+len('                mask.reserve_back(1);')
 stop=t.index('                mask.push_back(1);',start)
 body=t[start:stop]
 assert 'previous_mask_kind=kind;previous_mask_address=mask_address;'in body
 t=t[:start]+'\n                if(inner>=cache_count){'+body+'\n                }\n'+t[stop:]
 p['kernels'][0]['cpp_source']=s[:a]+t+s[b:]
 assert p['kernels'][1:]==before['kernels'][1:]
 assert {k:v for k,v in p.items()if k!='kernels'}=={k:v for k,v in before.items()if k!='kernels'}
 return p,dict(proof,transport_contract='RETAINED_E_CORRECTION_UNUSED_K_AND_MASK_PAYLOAD_ELISION_V1',
  omitted_K_and_mask_values_never_unpacked=True,all_original_FIFO_credits_and_NoC_completion_boundaries_preserved=True,
  skipped_payloads_never_gain_initialized_tags=True,changed_math=False,extra_memory=0,
  physical_words_and_full_step_gain='PENDING')

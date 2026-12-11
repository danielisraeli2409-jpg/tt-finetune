"""Replay actual physical requests before trying a generic placement candidate.

The current high best-fit strategy must reproduce every saved address exactly.
Alternatives only predict this recorded prefix, never future model fit/safety.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

def pin(p):
    p=Path(p)
    with p.open('rb')as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(path=str(p),sha256=h)

def replay(snapshot,failed,mode,threshold=None):
    spans=[[(0,size)]for base,size in snapshot['physical_segments_base_and_per_bank_bytes']]
    bases=[base for base,size in snapshot['physical_segments_base_and_per_bank_bytes']]
    live={};peak=0;current=0;count=0;exact_addresses=True
    def allocate(size,alignment,generation,actual=None):
        nonlocal current,peak,count,exact_addresses
        choice=None;best=2**64-1
        high=mode=='high'or(mode=='small_high'and size<threshold)or(mode=='large_high'and size>=threshold)
        for si,free in enumerate(spans):
            for i,(offset,extent)in enumerate(free):
                if size>extent:continue
                at=(offset+extent-size)//alignment*alignment if high else(offset+alignment-1)//alignment*alignment
                if at<offset or at+size>offset+extent:continue
                waste=extent-size
                if waste<best:best=waste;choice=(si,i,at)
        if choice is None:
            return dict(fits=False,source_requests_completed=count,requested_per_bank=size,
                        free_per_bank=sum(n for f in spans for _,n in f),largest_per_bank=max((n for f in spans for _,n in f),default=0),
                        live_per_bank=current,live_buffers=len(live))
        si,i,at=choice;offset,extent=spans[si].pop(i)
        if at>offset:spans[si].append((offset,at-offset))
        if at+size<offset+extent:spans[si].append((at+size,offset+extent-at-size))
        assert generation not in live;live[generation]=(si,at,size)
        current+=size;peak=max(peak,current);count+=1
        if actual is not None:exact_addresses&=bases[si]+at==actual
        return None
    for row in snapshot['allocation_receipts']:
        kind,block,step,event,binary,cell,generation,address,size,requested,alignment,segment,serial=row
        if kind==0:
            result=allocate(size,alignment,generation,address)
            if result:return dict(mode=mode,threshold=threshold,failed_before_original_prefix=True,**result)
        elif kind==1:
            assert generation in live
            si,at,extent=live.pop(generation);current-=extent;spans[si].append((at,extent));spans[si].sort()
            merged=[]
            for offset,n in spans[si]:
                if merged and merged[-1][0]+merged[-1][1]==offset:merged[-1]=(merged[-1][0],merged[-1][1]+n)
                else:merged.append((offset,n))
            spans[si]=merged
    prefix_exact=exact_addresses
    result=allocate(failed['bytes_per_bank'],failed['alignment'],2**63)
    if result is None:result=dict(fits=True,source_requests_completed=count,peak_per_bank=peak,
                                 free_per_bank=sum(n for f in spans for _,n in f),largest_per_bank=max((n for f in spans for _,n in f),default=0))
    return dict(mode=mode,threshold=threshold,failed_before_original_prefix=False,
                all_original_saved_addresses_exact=prefix_exact,**result)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();snapshot_path=a.stage/'FAILED_ALLOCATION_SNAPSHOT.json';s=json.loads(snapshot_path.read_text())
    result=json.loads((a.stage/'RESULT.json').read_text());message=result['error']
    assert message.startswith('OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM;')
    get=lambda key:int(re.search(r'(?:;|^)'+key+r'=(\d+)',message)[1])
    failed=dict(bytes_per_bank=get('requested_aligned_per_bank'),alignment=get('alignment'))
    begin=time.monotonic();rows=[]
    for mode,threshold in [('high',None),('low',None)]+[(mode,n)for mode in ('small_high','large_high')for n in (32768,262144,1048576,4194304,16777216)]:
        row=replay(s,failed,mode,threshold);rows.append(row)
        if mode=='high':assert not row['fits']and row['all_original_saved_addresses_exact']and not row['failed_before_original_prefix']
        print('PLACEMENT_PREFIX',mode,threshold,'fits',row['fits'],'earlier_failure',row['failed_before_original_prefix'],flush=True)
    value=dict(status='ACTUAL_HIGH_BEST_FIT_REPRODUCED;ALTERNATIVES_ARE_PREFIX_PREDICTIONS_ONLY',
        source_failed_snapshot=pin(snapshot_path),source_failure=pin(a.stage/'RESULT.json'),rows=rows,
        future_contexts_and_complete_model_fit_NOT_established=True,no_hardware_or_source_change=True,
        seconds=time.monotonic()-begin,producer=pin(__file__))
    a.output.open('x').write(json.dumps(value,indent=2)+'\n')

if __name__=='__main__':main()

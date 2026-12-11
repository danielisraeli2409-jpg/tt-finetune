"""Pack a real request prefix using lifetime intervals, without early frees.

Buffers still live at the boundary are packed together. Earlier temporaries may
borrow their future space only when the recorded free precedes the planned use.
Unknown later requests remain unproven and use the ordinary guarded allocator.
"""
import argparse
from bisect import bisect_right
import json
import re
import time
from pathlib import Path
from exact_consumed_CPU_authority9153 import read, pin


def compile_prefix(snapshot, failed, high):
    spans=snapshot['physical_segments_base_and_per_bank_bytes']
    assert len(spans)==1, 'interval planner currently requires one owned segment'
    capacity=spans[0][1]
    rows=snapshot['allocation_receipts']
    allocations={};birth={};death={}
    for i,row in enumerate(rows):
        if row[0]==0:
            g=row[6]
            assert g not in allocations
            allocations[g]=dict(generation=g,bytes_per_bank=row[8],alignment=row[10])
            birth[g]=i
        elif row[0]==1:
            assert row[6] in birth and row[6] not in death
            death[row[6]]=i
    assert sorted(allocations)==list(range(1,len(allocations)+1))
    last=len(allocations)+1;end=len(rows)+1
    allocations[last]=dict(generation=last,**failed);birth[last]=end
    persistent=sorted(set(allocations)-set(death),key=birth.__getitem__)
    offsets={};cursor=capacity;frontier=[]
    for g in persistent:
        spec=allocations[g];size,align=spec['bytes_per_bank'],spec['alignment']
        cursor=(cursor-size)//align*align
        if cursor<0:return dict(fits=False,reason='LIVE_BOUNDARY_BYTES_EXCEED_CAPACITY')
        offsets[g]=cursor;frontier.append(cursor)
    times=[birth[g] for g in persistent]
    free=[(0,capacity)];live={};plan=[];used=peak=0
    def allocate(g):
        nonlocal used,peak
        spec=allocations[g];size,align=spec['bytes_per_bank'],spec['alignment']
        if g in offsets:
            at=offsets[g]
            choices=[(i,at) for i,(lo,n) in enumerate(free) if lo<=at and at+size<=lo+n]
            assert len(choices)<=1
        else:
            index=bisect_right(times,death[g]-1)-1
            ceiling=capacity if index<0 else frontier[index]
            choices=[];waste=1<<64
            for i,(lo,n) in enumerate(free):
                hi=min(lo+n,ceiling)
                if hi-lo<size:continue
                at=(hi-size)//align*align if high else (lo+align-1)//align*align
                if at<lo or at+size>hi:continue
                score=hi-lo-size
                if score<waste:waste=score;choices=[(i,at)]
        if not choices:
            return dict(fits=False,reason='INTERVAL_PLACEMENT_FAILED',generation=g,
                        size=size,live_per_bank=used,free_per_bank=sum(n for _,n in free),
                        largest_per_bank=max((n for _,n in free),default=0))
        i,at=choices[0];lo,n=free.pop(i)
        assert at%align==0 and at>=0 and at+size<=capacity
        if at>lo:free.append((lo,at-lo))
        if at+size<lo+n:free.append((at+size,lo+n-at-size))
        live[g]=(at,size);used+=size;peak=max(peak,used)
        plan.append(dict(**spec,segment=0,offset_per_bank=at))
    def release(g):
        nonlocal used
        at,size=live.pop(g);used-=size;free.append((at,size));free.sort()
        merged=[]
        for lo,n in free:
            if merged and merged[-1][0]+merged[-1][1]==lo:merged[-1]=(merged[-1][0],merged[-1][1]+n)
            else:merged.append((lo,n))
        free[:]=merged
    for row in rows:
        if row[0]==0:
            failure=allocate(row[6])
            if failure:return failure
        elif row[0]==1:release(row[6])
    failure=allocate(last)
    if failure:return failure
    assert sorted(live)==sorted(persistent)
    assert used==sum(allocations[g]['bytes_per_bank'] for g in persistent)
    return dict(fits=True,transient_high=high,peak_per_bank=peak,live_per_bank=used,
                free_per_bank=sum(n for _,n in free),largest_per_bank=max(n for _,n in free),
                predicted_boundary_live_buffers=len(live),requests=plan,
                earlier_temporaries_borrow_only_before_future_persistent_birth=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();started=time.monotonic()
    snapshot=read(a.stage/'FAILED_ALLOCATION_SNAPSHOT.json');failure=read(a.stage/'RESULT.json')
    assert failure['error'].startswith('OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM;')
    number=lambda k:int(re.search(r'(?:;|^)'+k+r'=(\d+)',failure['error'])[1])
    request=dict(bytes_per_bank=number('requested_aligned_per_bank'),alignment=number('alignment'))
    candidates=[];winner=None
    for high in (False,True):
        result=compile_prefix(snapshot,request,high)
        if result['fits'] and (winner is None or result['largest_per_bank']>winner['largest_per_bank']):winner=result
        summary={k:v for k,v in result.items() if k!='requests'};candidates.append(summary)
        print('INTERVAL_PREFIX',high,summary,flush=True)
    a.output.mkdir()
    report=dict(status='SOURCE_ALLOCATION_INTERVAL_LAYOUT_REVIEW;FULL_MODEL_FIT_UNPROVEN',
        source_snapshot=pin(a.stage/'FAILED_ALLOCATION_SNAPSHOT.json'),source_failure=pin(a.stage/'RESULT.json'),
        candidates=candidates,elapsed_seconds=time.monotonic()-started,
        no_new_retirement_alias_capacity_or_numerical_permission=True,
        lifetime_scope='RECORDED_PREFIX;CENSORED_BUFFERS_MAY_FREE_LATER;UNKNOWN_FUTURE_UNPROVEN',producer=pin(__file__))
    if winner is not None:
        data=dict(contract='SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1',
                  requests=winner['requests'],segments_per_bank=[n for _,n in snapshot['physical_segments_base_and_per_bank_bytes']],
                  exact_SDK_free_sequence_retained=True,unknown_future_requests='ORIGINAL_HIGH_BEST_FIT',
                  source_snapshot=report['source_snapshot'])
        (a.output/'OFFSET_PLAN.json').open('x').write(json.dumps(data,indent=2)+'\n')
        report.update(offset_plan=pin(a.output/'OFFSET_PLAN.json'),selected={k:v for k,v in winner.items()if k!='requests'})
    (a.output/'RESULT.json').open('x').write(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

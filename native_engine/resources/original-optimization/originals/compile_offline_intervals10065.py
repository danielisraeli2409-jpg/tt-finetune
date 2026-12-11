"""HOST-only static interval placement; actual SDK free events stay authoritative."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from exact_consumed_CPU_authority9153 import read,pin
from check_workspace_intervals10050 import check


def main():
    ap=argparse.ArgumentParser()
    for name in ('stage','output','packer'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir();started=time.monotonic()
    snapshot=read(a.stage/'FAILED_ALLOCATION_SNAPSHOT.json');failure=read(a.stage/'RESULT.json')
    assert failure['error'].startswith('OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM;')
    assert len(snapshot['physical_segments_base_and_per_bank_bytes'])==1
    capacity=snapshot['physical_segments_base_and_per_bank_bytes'][0][1]
    number=lambda k:int(re.search(r'(?:;|^)'+k+r'=(\d+)',failure['error'])[1])
    failed=dict(bytes_per_bank=number('requested_aligned_per_bank'),alignment=number('alignment'))
    rows=snapshot['allocation_receipts'];end=len(rows)+2;items=[]
    for index,row in enumerate(rows):
        if row[0]==0:
            assert row[6]==len(items)+1
            items.append(dict(generation=row[6],birth=index,death=end,bytes_per_bank=row[8],alignment=row[10]))
        elif row[0]==1:
            item=items[row[6]-1];assert item['death']==end
            item['death']=index
    items.append(dict(generation=len(items)+1,birth=end-1,death=end,**failed))
    requests=a.output/'INTERVALS.txt'
    with requests.open('x')as f:
        f.write(f'{capacity} {len(items)}\n')
        for x in items:f.write(f"{x['birth']} {x['death']} {x['bytes_per_bank']} {x['alignment']}\n")
    report=dict(status='SOURCE_ALLOCATION_INTERVAL_LAYOUT_REVIEW;FULL_MODEL_FIT_UNPROVEN',
        source_snapshot=pin(a.stage/'FAILED_ALLOCATION_SNAPSHOT.json'),source_failure=pin(a.stage/'RESULT.json'),
        no_new_retirement_alias_capacity_or_numerical_permission=True,
        lifetime_scope='RECORDED_PREFIX;CENSORED_BUFFERS_MAY_FREE_LATER;UNKNOWN_FUTURE_UNPROVEN',
        producer=pin(__file__),packer=pin(a.packer),candidates=[])
    winner=None
    for mode,direction in [('size','low'),('size','high'),('area','low'),('duration','low')]:
        offsets=a.output/f'OFFSETS_{mode}_{direction}.txt';then=time.monotonic()
        p=subprocess.run([str(a.packer),str(requests),str(offsets),mode,direction],capture_output=True,text=True,timeout=180)
        entry=dict(mode=mode,direction=direction,exit_code=p.returncode,summary=p.stdout.strip(),seconds=time.monotonic()-then)
        report['candidates'].append(entry);print('OFFLINE_INTERVAL',entry,flush=True)
        if p.returncode!=0:continue
        words=[int(x)for x in offsets.read_text().splitlines()];assert len(words)==len(items)
        plan=dict(contract='SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1',
            segments_per_bank=[capacity],exact_SDK_free_sequence_retained=True,
            unknown_future_requests='ORIGINAL_HIGH_BEST_FIT',source_snapshot=report['source_snapshot'],
            requests=[dict(generation=x['generation'],bytes_per_bank=x['bytes_per_bank'],alignment=x['alignment'],
                           segment=0,offset_per_bank=at)for x,at in zip(items,words)])
        independent=check(snapshot,plan,failed)
        winner=plan
        report['selected']=dict(fits=True,mode=mode,direction=direction,**independent)
        break
    if winner:
        (a.output/'OFFSET_PLAN.json').open('x').write(json.dumps(winner,indent=2)+'\n')
        report['offset_plan']=pin(a.output/'OFFSET_PLAN.json')
    report['elapsed_seconds']=time.monotonic()-started
    (a.output/'RESULT.json').open('x').write(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

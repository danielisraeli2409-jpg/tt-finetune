"""Independent address-ordered overlap sweep over the actual SDK event order."""
from bisect import bisect_left


def check(snapshot,plan,failed):
    assert plan['contract']=='SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1'
    assert plan['exact_SDK_free_sequence_retained']is True
    assert len(plan['segments_per_bank'])==1
    capacity=plan['segments_per_bank'][0]
    assert capacity==snapshot['physical_segments_base_and_per_bank_bytes'][0][1]
    ordered=[];live={};count=0;used=peak=0
    def allocate(g,size,align):
        nonlocal count,used,peak
        p=plan['requests'][count];count+=1
        assert p['generation']==g and p['bytes_per_bank']==size and p['alignment']==align and p['segment']==0
        at=p['offset_per_bank'];assert at>=0 and at%align==0 and size>0 and at+size<=capacity
        index=bisect_left(ordered,(at,-1,-1))
        if index:assert ordered[index-1][0]+ordered[index-1][1]<=at,'LIVE_PREDECESSOR_OVERLAP'
        if index<len(ordered):assert at+size<=ordered[index][0],'LIVE_SUCCESSOR_OVERLAP'
        entry=(at,size,g);ordered.insert(index,entry);assert g not in live;live[g]=entry
        used+=size;peak=max(peak,used);assert used<=capacity
    pair=None
    for row in snapshot['allocation_receipts']:
        if row[0]==0:
            if pair is None and live:pair=(next(iter(live)),row[6])
            allocate(row[6],row[8],row[10])
        elif row[0]==1:
            entry=live.pop(row[6]);index=bisect_left(ordered,entry);assert ordered[index]==entry;ordered.pop(index);used-=entry[1]
    allocate(count+1,failed['bytes_per_bank'],failed['alignment'])
    assert count==len(plan['requests'])
    return dict(actual_retire_event_order_preserved=True,all_known_allocations_inside_owned_aligned_root=True,
                no_overlapping_live_intervals=True,requests=count,peak_per_bank=peak,
                final_live_per_bank=used,capacity_per_bank=capacity,example_concurrent_pair=pair)

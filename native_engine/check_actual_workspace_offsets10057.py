"""Reconstruct actual owner intervals independently from runtime summary claims."""
from bisect import bisect_left


def check_actual(snapshot,plan):
    segments=snapshot['physical_segments_base_and_per_bank_bytes']
    assert [n for _,n in segments]==plan['segments_per_bank']
    ordered=[[] for _ in segments];live={};matched=allocations=used=peak=0
    for row in snapshot['allocation_receipts']:
        kind,_,_,_,_,_,g,address,size,_,align,segment,_=row
        if kind==0:
            assert g==allocations+1;allocations+=1
            assert segment<len(segments)
            base,capacity=segments[segment];at=address-base
            assert at>=0 and size>0 and at+size<=capacity and at%align==0
            if g<=len(plan['requests']):
                p=plan['requests'][g-1]
                assert (g,size,align,segment,at)==(p['generation'],p['bytes_per_bank'],p['alignment'],p['segment'],p['offset_per_bank'])
                matched+=1
            lane=ordered[segment];i=bisect_left(lane,(at,-1,-1))
            if i:assert lane[i-1][0]+lane[i-1][1]<=at,'ACTUAL_LIVE_PREDECESSOR_OVERLAP'
            if i<len(lane):assert at+size<=lane[i][0],'ACTUAL_LIVE_SUCCESSOR_OVERLAP'
            entry=(at,size,g);lane.insert(i,entry);assert g not in live;live[g]=(segment,entry)
            used+=size;peak=max(peak,used)
        elif kind==1:
            si,entry=live.pop(g);lane=ordered[si];i=bisect_left(lane,entry)
            assert lane[i]==entry;lane.pop(i);used-=entry[1]
    assert matched==len(plan['requests'])
    per_bank=sum(n for _,n in segments);banks=snapshot['reserved_global_bytes']//per_bank
    assert banks*per_bank==snapshot['reserved_global_bytes']
    assert peak*banks==snapshot['peak_live_routed_workspace_bytes_NOT_total_device_peak']
    return dict(all_actual_live_intervals_inside_owned_roots_and_disjoint=True,
        all_planned_addresses_generation_sizes_and_alignments_exact=True,
        actual_allocations=allocations,planned_requests_matched=matched,
        actual_SDK_frees_preserved=True,peak_live_routed_bytes_NOT_total_device_peak=peak*banks,
        full_device_peak_CB_and_numerical_state_acceptance='PENDING')

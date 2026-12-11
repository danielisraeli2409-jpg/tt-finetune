"""Original workspace replay from replay_workspace_placement9802.py."""

def replay(snapshot,failed,mode,threshold=None,*,offsets=None):
    spans=[[(0,size)]for base,size in snapshot['physical_segments_base_and_per_bank_bytes']]
    bases=[base for base,size in snapshot['physical_segments_base_and_per_bank_bytes']]
    live={};peak=0;current=0;count=0;exact_addresses=True
    def allocate(size,alignment,generation,actual=None):
        nonlocal current,peak,count,exact_addresses
        choice=None;best=2**64-1
        if isinstance(mode, dict):
            high = mode.get(generation, False)
        else:
            high = mode == 'high' or (mode == 'small_high' and size < threshold) or (
                mode == 'large_high' and size >= threshold
            )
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
        if offsets is not None:
            offsets.append(dict(generation=count, bytes_per_bank=size, alignment=alignment,
                                segment=si, offset_per_bank=at))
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

"""Replay actual SDK allocation generations, lifetimes and physical bank holes.

This is an experimental global planner input. It grants no numerical or device
allocation permission. Overlaying holds deliberately keeps all old replay
requests: successful placement is conservative; failure is not actual OOM.
"""
from dataclasses import dataclass
from collections import defaultdict
from bisect import bisect_left

@dataclass
class Life:
 generation:int
 start:int
 end:int|None
 segment:int
 address:int
 size:int
 alignment:int

class Timeline:
 def __init__(self,workspace,banks):
  self.banks=banks;self.rows=workspace['allocation_receipts']
  assert workspace['allocation_receipt_columns']==['kind','block','step','event','binary','cell','generation','address_per_bank','bytes_per_bank','requested_SDK_per_bank','alignment','segment','serial_epoch']
  self.blocks={v:k for k,v in workspace['allocation_receipt_blocks'].items()}
  self.segments=[tuple(v)for v in workspace['physical_segments_base_and_per_bank_bytes']]
  self.life={};self.binding={};self.event_end={};self.curve=[];self.unknown_inside_arena=[]
  live={};total=peak=0
  for index,row in enumerate(self.rows):
   kind,block,step,event,binary,cell,g,address,size,requested,alignment,segment,epoch=row
   assert len(row)==13
   self.event_end[block,step,event]=index+1
   if kind==0:
    assert g>0 and g not in self.life and g not in live
    assert requested<=size and alignment>0 and size%alignment==0
    base,capacity=self.segments[segment];assert address>=base and address-base+size<=capacity and(address-base)%alignment==0
    item=Life(g,index,None,segment,address,size,alignment);self.life[g]=item;live[g]=item
    total+=size;peak=max(peak,total);self.curve.append((index,total))
   elif kind==1:
    item=live.pop(g);assert(item.segment,item.address,item.size)==(segment,address,size)
    item.end=index;total-=size;assert total>=0;self.curve.append((index,total))
   elif kind==2:
    if g:
     item=live[g];assert item.segment==segment and address>=item.address and address-item.address+size<=item.size
    elif any(size>0 and address>=base and address-base+size<=capacity for base,capacity in self.segments):
     self.unknown_inside_arena.append(dict(index=index,cell=cell,address=address,size=size,block=block,step=step,event=event))
    self.binding[block,step,event,cell]=(index,g,address,size)
   else:raise ValueError('Unknown allocation receipt event')
  assert len(self.life)==workspace['SDK_allocations_routed']
  assert sum(v.end is not None for v in self.life.values())==workspace['SDK_logical_retirements']
  assert peak*banks==workspace['peak_live_routed_workspace_bytes_NOT_total_device_peak']
  self.peak=peak*banks;self.live_at_end=total*banks
  self.original_placement=self.replay({})
  assert self.original_placement['fits']and self.original_placement['all_original_addresses_reproduced']

 def overlay_peak(self,ends):
  delta=defaultdict(int)
  for i,row in enumerate(self.rows):
   if row[0]==0:delta[i]+=row[8]
   elif row[0]==1:delta[i]-=row[8]
  for g,end in ends.items():
   life=self.life[g]
   if life.end is not None and life.end<end:
    delta[life.end]+=life.size;delta[end]-=life.size
  level=peak=0
  for i,value in sorted(delta.items()):level+=value;assert level>=0;peak=max(peak,level)
  return peak*self.banks

 def replay(self,ends):
  free=[[(0,n)]for base,n in self.segments];live={};deferred=defaultdict(list)
  original=True;peak=level=0
  def retire(g):
   nonlocal level
   si,offset,size=live.pop(g);level-=size;free[si].append((offset,size));free[si].sort()
   merged=[]
   for at,n in free[si]:
    if merged and merged[-1][0]+merged[-1][1]==at:merged[-1]=(merged[-1][0],merged[-1][1]+n)
    else:merged.append((at,n))
   free[si]=merged
  for index,row in enumerate(self.rows):
   for g in deferred.pop(index,[]):retire(g)
   kind=row[0];g=row[6]
   if kind==1:
    if ends.get(g,index)>index:deferred[ends[g]].append(g)
    else:retire(g)
   elif kind==0:
    size,alignment=row[8],row[10];best=None
    for si,spans in enumerate(free):
     for fi,(at,n)in enumerate(spans):
      offset=(at+alignment-1)//alignment*alignment
      if offset<=at+n and size<=at+n-offset:
       waste=n-size
       if best is None or waste<best[0]:best=(waste,si,fi,offset)
    if best is None:
     return dict(fits=False,first_failed_receipt=index,generation=g,requested_global_bytes=size*self.banks,
      total_free_global_bytes=sum(n for spans in free for at,n in spans)*self.banks,
      largest_free_per_bank=max((n for spans in free for at,n in spans),default=0),
      live_global_bytes=level*self.banks,scope='HOST_REPLAY_WITH_EXTRA_HOLDS_AND_ALL_OLD_RECOMPUTE_REQUESTS;NOT_HARDWARE_OOM')
    _,si,fi,offset=best;at,n=free[si].pop(fi)
    if offset>at:free[si].append((at,offset-at))
    if offset+size<at+n:free[si].append((offset+size,at+n-offset-size))
    live[g]=(si,offset,size);level+=size;peak=max(peak,level)
    original=original and si==row[11]and self.segments[si][0]+offset==row[7]
  for index in sorted(deferred):
   for g in deferred[index]:retire(g)
  return dict(fits=True,all_original_addresses_reproduced=original,peak_live_global_bytes=peak*self.banks,
   scope='HOST_REPLAY_OF_ACTUAL_SEGMENTS_ALIGNMENT_REQUEST_ORDER_AND_LIFETIMES;ACTUAL_CANDIDATE_ALLOCATION_STILL_REQUIRED')

 def prefix_holds(self,program,spec,*,step,block):
  bid=next(k for k,v in self.blocks.items()if v==block)
  slots={cell:i for i,cell in enumerate(program['cell_labels'])}
  assert len(slots)==len(program['cell_labels'])
  layers=[]
  for ordinal,pair in enumerate(sorted(spec['pairs_by_actual_block'][block],key=lambda p:p['producer_event'])):
   pi,ci=pair['producer_event'],pair['consumer_event'];producer=program['blocks'][block][pi]
   end=self.event_end[bid,step,ci];ends={};seams=[];unknown=[]
   for seam in spec['seams']:
    cell=producer['outputs'][seam['producer_output_port']]
    observed_slot=slots[cell]
    bind=self.binding[bid,step,pi,observed_slot];index,g,address,size=bind
    if not g:unknown.append(dict(cell=cell,global_id=seam['global_id'],address=address,extent=size));continue
    life=self.life[g];assert life.start<=index and(life.end is None or index<life.end)
    assert index<end
    ends[g]=max(end,ends.get(g,0))
    seams.append(dict(cell=cell,observed_cell_slot=observed_slot,global_id=seam['global_id'],generation=g,logical_bytes=seam['typed_bytes'],
     actual_backing_global_bytes=life.size*self.banks,baseline_alive_through_consumer=life.end is None or life.end>=end))
   layers.append(dict(ordinal=ordinal,producer_event=pi,consumer_event=ci,ends=ends,seams=seams,unknown_backing_generations=unknown))
  return layers

def union_holds(layers):
 ends={}
 for layer in layers:
  if layer['unknown_backing_generations']:raise ValueError('UNKNOWN_PHYSICAL_GENERATION;NO_PLANNING_CREDIT')
  for g,end in layer['ends'].items():ends[g]=max(end,ends.get(g,0))
 return ends

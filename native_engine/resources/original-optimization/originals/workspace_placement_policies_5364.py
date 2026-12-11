"""HOST-only physical placement candidates; no ownership or numerical permission."""
from collections import defaultdict

def replay(self,ends,policy):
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
      offset=((at+n-size)//alignment*alignment if policy in ('BEST_FIT_HIGH','WORST_FIT_HIGH') else (at+alignment-1)//alignment*alignment)
      if offset>=at and offset<=at+n and size<=at+n-offset:
       waste=(size-n if policy in ('WORST_FIT_LOW','WORST_FIT_HIGH') else (0 if policy=='FIRST_FIT_LOW' else n-size))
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

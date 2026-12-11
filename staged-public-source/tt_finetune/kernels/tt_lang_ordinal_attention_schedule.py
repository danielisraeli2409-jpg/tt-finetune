"""Original ordinal output-row ownership from compile_independent_ordinal_rows_7187."""

from copy import deepcopy
import re

from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID


def once(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
def grid(jobs,gx,gy):
 return max(((x,y)for x in range(1,gx+1)for y in range(1,gy+1)if x*y<=jobs),key=lambda v:(v[0]*v[1],-abs(v[0]-v[1])))
def transform(descriptor,gx,gy):
 before=deepcopy(descriptor);ks=descriptor['kernels'];assert len(ks)==3 and not descriptor['semaphores']
 assert [k['config_type']for k in ks]==['ReaderKernelConfig','ComputeKernelConfig','WriterKernelConfig']
 assert all(k['source_type']=='SOURCE_CODE'and k['rt_args']==[]for k in ks)
 src=[k['source']for k in ks];reader,compute,writer=src
 assert 'prepare_ordinal_probability('in reader and 'ordinal_next_state('in reader and 'threefry('not in reader
 m=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);',reader);assert m
 st,dt,capacity,bh=map(int,m.groups());assert st>0 and dt>0 and capacity>=dt
 if 'for (uint32_t job=0;job<bh*st;++job)'in reader:
  role='forward';axis='job';groups=bh;jobs=groups*st;per_row=dt
 else:
  m=re.search(r'#if (\d) != 0',reader);assert m and int(m[1])in(0,1,2);phase=int(m[1]);role=['row_correction','dq','dkdv'][phase]
  m=re.search(r'for \(uint32_t group=0;group<([^;]+);\+\+group\)',reader);assert m
  groups=bh if m[1]=='bh'else int(m[1].removesuffix('u'));assert groups>0
  axis='group'if groups>=st else'outer';jobs=groups if axis=='group'else st;per_row=1 if phase==0 else dt
  assert 'for (uint32_t outer=0;outer<st;++outer)'in reader and 'for (uint32_t outer=0;outer<st;++outer)'in compute
 x,y=grid(jobs,gx,gy);workers=x*y;assert workers>1
 cores=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=x-1,y=y-1))])
 original_cores=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=0,y=0))])
 assert all(k['core_ranges']==original_cores for k in ks)and all(cb['core_range']==original_cores for cb in descriptor['cbs'])
 edits=[[]for _ in src]
 def edit(i,a,b):src[i]=once(src[i],a,b);edits[i].append((a,b))
 declaration=f'\n    const uint32_t ordinal_row_worker=get_absolute_logical_y()*{x}u+get_absolute_logical_x();'
 for i in range(3):edit(i,'void kernel_main() {','void kernel_main() {'+declaration)
 if axis=='job':
  edit(0,'for (uint32_t job=0;job<bh*st;++job)',f'for (uint32_t job=ordinal_row_worker;job<bh*st;job+={workers}u)')
  edit(1,f'for (uint32_t job=0;job<{bh}u*st;++job)',f'for (uint32_t job=ordinal_row_worker;job<{bh}u*st;job+={workers}u)')
  owner=f'(tile/{dt}u)%{workers}u'
 else:
  if axis=='group':
   for i in [0,1]:
    m=re.search(r'for \(uint32_t group=0;group<([^;]+);\+\+group\)',src[i]);assert m
    edit(i,m[0],f'for (uint32_t group=ordinal_row_worker;group<{m[1]};group+={workers}u)')
   owner=f'(tile/{st*per_row}u)%{workers}u'
  else:
   for i in [0,1]:edit(i,'for (uint32_t outer=0;outer<st;++outer)',f'for (uint32_t outer=ordinal_row_worker;outer<st;outer+={workers}u)')
   owner=f'((tile/{per_row}u)%{st}u)%{workers}u'
 marker=(f'for (uint32_t tile=0;tile<{groups}u*{st}u'+(''if role=='row_correction'else f'*{dt}u')+';++tile) {')
 edit(2,marker,marker+f'\n        if({owner}!=ordinal_row_worker)continue;')
 for i in range(3):
  inverse=src[i]
  for a,b in reversed(edits[i]):inverse=once(inverse,b,a)
  assert inverse==ks[i]['source']
  ks[i]['source']=src[i];ks[i]['core_ranges']=deepcopy(cores)
 for cb in descriptor['cbs']:cb['core_range']=deepcopy(cores)
 inverse=deepcopy(descriptor)
 for i in range(3):inverse['kernels'][i]['source']=before['kernels'][i]['source'];inverse['kernels'][i]['core_ranges']=deepcopy(original_cores)
 for cb in inverse['cbs']:cb['core_range']=deepcopy(original_cores)
 assert inverse==before
 # Every physical output tile is covered once, in its original per-owner order.
 pages=groups*st*per_row;owned=[[]for _ in range(workers)]
 for g in range(groups):
  for outer in range(st):
   who=(g*st+outer)%workers if axis=='job'else(g%workers if axis=='group'else outer%workers)
   for d in range(per_row):owned[who].append((g*st+outer)*per_row+d)
 assert sorted(t for v in owned for t in v)==list(range(pages))and all(v==sorted(set(v))for v in owned)
 return dict(role=role,axis=axis,st=st,dt=dt,groups=groups,workers=workers,grid=[x,y],output_tiles=pages,
  L1_CB_bytes_per_core=sum(c['total_size']for c in before['cbs']),all_output_tiles_have_one_exclusive_owner=True,
  all_inner_reduction_and_RNG_expressions_literal=True,inverse_schedule_and_core_only_rewrite_exact=True,
  edits=[[(a,b)for a,b in v]for v in edits])


def schedule_compact_mqa(program, geometry):
    """Bind the original serialized row scheduler to the existing TTL descriptor."""
    if geometry.batch_size <= 1 or geometry.heads <= 1 or geometry.tokens < 64:
        return program
    if program["core_range"] != {"start": [0, 0], "end": [0, 0]}:
        return program
    if program["num_pipe_sync_semaphores"] != 0 or any(
            kernel.get("runtime_args") or kernel.get("rt_args") or kernel.get("core_range")
            for kernel in program["kernels"]):
        return program
    single_core = dict(core_ranges=[dict(start_coord=dict(x=0, y=0), end_coord=dict(x=0, y=0))])
    descriptor = dict(
        kernels=[dict(config_type=k["kernel_config"]["type"], source_type="SOURCE_CODE",
                      source=k["cpp_source"], rt_args=[], core_ranges=single_core)
                 for k in program["kernels"]],
        cbs=[dict(total_size=cb["total_size"], core_range=single_core) for cb in program["cb_configs"]],
        semaphores=[])
    try:
        certificate = transform(descriptor, *BLACKHOLE_P150A_GRID)
    except AssertionError:
        # Only the original HOST-only descriptor predicate may decline.
        return program
    x, y = certificate["grid"]
    return dict(program, core_range=dict(start=[0, 0], end=[x - 1, y - 1]),
                kernels=[dict(original, cpp_source=replacement["source"])
                         for original, replacement in zip(program["kernels"], descriptor["kernels"], strict=True)])

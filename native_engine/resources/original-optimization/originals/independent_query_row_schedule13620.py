"""Experimental scheduling of independent forward query-tile jobs.

Only the existing complete per-query numerical program is redistributed.
Backward dK/dV reductions are deliberately ineligible. This does not change
production dispatch and has no hardware or training acceptance yet.
"""
import copy
import re

def core_grid(jobs, hardware_grid=(11,10)):
    if type(jobs)is not int or jobs<=0 or jobs>=2**32:
        raise ValueError('invalid actual query job count')
    width,height=hardware_grid
    if any(type(n)is not int or n<=0 for n in hardware_grid):
        raise ValueError('invalid physical grid')
    needed=min(jobs,width*height)
    _,_,x,y=min((x*y,-x,x,y)for x in range(1,width+1)for y in range(1,height+1)if x*y>=needed)
    return x,y

def reschedule_forward(program, *, heads, query_tiles, dimension_tiles, hardware_grid=(11,10)):
    if any(type(n)is not int or n<=0 for n in (heads,query_tiles,dimension_tiles)):
        raise ValueError('actual positive tile geometry required')
    if program.get('num_tensors')!=6 or program.get('num_pipe_sync_semaphores')!=0:
        raise ValueError('only private six-port forward/output/statistics programs are eligible')
    kernels=program.get('kernels',[])
    if [k.get('thread_type')for k in kernels]!=['noc','compute','noc']:
        raise ValueError('expected the existing private forward reader/compute/writer')
    old_grid=program['core_range']
    if old_grid['start']!=[0,0]:raise ValueError('origin-based physical grid required')
    old_x=old_grid['end'][0]+1;old_workers=old_x*(old_grid['end'][1]+1)
    x,y=core_grid(heads*query_tiles,hardware_grid);workers=x*y
    if workers<=old_workers:return copy.deepcopy(program)
    candidate=copy.deepcopy(program);undo=[]
    for index,kernel in enumerate(candidate['kernels']):
        body=kernel['cpp_source'];changes=[]
        old=f'attention_head_worker=get_absolute_logical_y()*{old_x}u+get_absolute_logical_x();'
        if body.count(old)!=1:raise ValueError('qualified coordinate expression changed')
        changes.append((old,f'attention_head_worker=get_absolute_logical_y()*{x}u+get_absolute_logical_x();'))
        if index<2:
            bound='bh'if index==0 else f'{heads}u'
            outer=f'for (uint32_t head_group=attention_head_worker;head_group<{bound};head_group+={old_workers}u) {{'
            inner=('for (uint32_t job=head_group*qt;job<(head_group+1)*qt;++job) {'if index==0 else
                   f'for (uint32_t job=head_group*{query_tiles}u;job<(head_group+1)*{query_tiles}u;++job) {{')
            replacement=f'for (uint32_t assigned_query_job=attention_head_worker;assigned_query_job<{heads*query_tiles}u;assigned_query_job+={workers}u) {{\n        const uint32_t head_group=assigned_query_job/{query_tiles}u;'
            changes.extend(((outer,replacement),(inner,'for (uint32_t job=assigned_query_job;job<assigned_query_job+1u;++job) {')))
        else:
            outer=f'for (uint32_t group=attention_head_worker;group<{heads}u;group+={old_workers}u) {{'
            pages=query_tiles*dimension_tiles
            inner=f'for (uint32_t tile=group*{pages}u;tile<(group+1)*{pages}u;++tile) {{'
            replacement=f'for (uint32_t assigned_query_job=attention_head_worker;assigned_query_job<{heads*query_tiles}u;assigned_query_job+={workers}u) {{\n        const uint32_t group=assigned_query_job/{query_tiles}u;'
            changes.extend(((outer,replacement),(inner,f'for (uint32_t tile=assigned_query_job*{dimension_tiles}u;tile<(assigned_query_job+1u)*{dimension_tiles}u;++tile) {{')))
        for before,after in changes:
            if body.count(before)!=1:raise ValueError('qualified forward loop changed: '+before)
            body=body.replace(before,after)
        kernel['cpp_source']=body;undo.append(changes)
    candidate['core_range']=dict(start=[0,0],end=[x-1,y-1])
    # Literal inverse proves every arithmetic, PACK, reduction, mask, barrier,
    # CB, operand and output-page expression outside job ownership is retained.
    inverse=copy.deepcopy(candidate);inverse['core_range']=copy.deepcopy(old_grid)
    for kernel,changes in zip(inverse['kernels'],undo,strict=True):
        for before,after in reversed(changes):
            if kernel['cpp_source'].count(after)!=1:raise ValueError('ambiguous inverse schedule')
            kernel['cpp_source']=kernel['cpp_source'].replace(after,before)
    if inverse!=program:raise ValueError('non-scheduling field changed')
    return candidate

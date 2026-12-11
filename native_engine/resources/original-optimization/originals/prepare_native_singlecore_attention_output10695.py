"""Connect existing whole-head and whole-output schedulers to literal serial owners.

Reuse qualified source scheduling only. No QueryChunk numerical plan is built,
and no score, probability, gradient, RNG, reduction, or precision body changes.
"""
import ast,copy,inspect,re
from pathlib import Path
import prepare_native_attention_outer10521 as inherited
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry,_head_parallel_program
R,M=inherited.R,inherited.M
outer_scheduled=inherited.scheduled
once=inherited.once

def scheduled(op):
    existing=outer_scheduled(op)
    if existing is not None:return existing
    if op['type_type']!='GenericOp':return None
    p=op['type'];g=p['program'];kernels=g['kernels']
    if len(kernels)!=3 or len(p['io_tensors'])not in (6,7,8,9):return None
    reader,compute,writer=[k['source']for k in kernels]
    if 'attention_head_worker'in reader or 'attention_output_tile_worker'in reader:return None
    if 'Literal Q.T@dS; BF16 cast precedes terminal transpose.'not in compute and '3-pass softmax, BF16-P and PV.'not in compute:return None
    geometry=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);',reader)
    if geometry is None:return None
    st,dt,capacity,bh=map(int,geometry.groups());assert st>0 and dt>0 and capacity>=dt
    assert all(x['desc']['shape']==[bh*st*32,dt*32]for x in p['io_tensors'][:3])
    single=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=0,y=0))])
    if any(k['core_ranges']!=single for k in kernels):return None
    assert not g['semaphores']and all(c['core_range']==single and 'buffer'not in c for c in g['cbs'])
    if bh==1:return None
    # The existing head scheduler needs this shape-only type. Its k_phase,
    # mask, score-scale and numerical QueryChunk plan methods are never used.
    grid_geometry=QueryChunkGeometry(batch_size=1,heads=bh,tokens=st*32,dimension=dt*32,query_tokens=st*32)
    ttl=dict(kernels=[dict(cpp_source=k['source'],thread_type='compute'if i==1 else'noc')for i,k in enumerate(kernels)])
    forward=len(p['io_tensors'])==6
    if forward:
        # Literal spelling normalization from the existing _parallel function.
        s=ttl['kernels'][0]['cpp_source'];s=once(s,'void kernel_main() {',f'void kernel_main() {{\n    constexpr uint32_t qt={st};')
        s=once(s,'job<bh*st','job<bh*qt');s=once(s,'group=job/st,qi=job%st','group=job/qt,qi=job%qt');ttl['kernels'][0]['cpp_source']=s
        ttl['kernels'][1]['cpp_source']=once(ttl['kernels'][1]['cpp_source'],f'job<{bh}u*st',f'job<{bh}u*{st}u')
    ttl=_head_parallel_program(ttl,grid_geometry)
    head_grid=ttl['core_range'];gx,gy=head_grid['end'][0]+1,head_grid['end'][1]+1
    result=copy.deepcopy(op);head_ranges=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=gx-1,y=gy-1))])
    for k,t in zip(result['type']['program']['kernels'],ttl['kernels'],strict=True):k.update(source=t['cpp_source'],core_ranges=head_ranges)
    for cb in result['type']['program']['cbs']:cb['core_range']=head_ranges
    final=outer_scheduled(result)
    if final is None:
        final_result=result;workers=gx*gy
        proof=dict(heads=bh,sequence_tiles=st,dimension_tiles=dt,old_grid=[1,1],new_grid=[gx,gy],output_jobs=bh*st,independent_output_partition_exact=True,inner_reduction_order_unchanged=True,CB_bytes_per_worker=sum(c['total_size']for c in g['cbs']),new_aggregate_CB_bytes=workers*sum(c['total_size']for c in g['cbs']))
    else:
        final_result,proof=final;proof['old_grid']=[1,1]
    proof.update(original_serial_owner=True,reused_source_whole_head_scheduler=True,no_QueryChunk_math_plan_created=True)
    return final_result,proof

def main():
    tree=ast.parse(inspect.getsource(inherited.main))
    # Keep the literal raw-table overlay and original validation unchanged;
    # record all scheduling source dependencies in the immutable report.
    source=inspect.getsource(inherited.main)
    marker="    rp=a.output/'ATTENTION_SCHEDULE_REVIEW.json'"
    assert source.count(marker)==1
    source=source.replace(marker,"    review['scheduling_dependencies']=[pin(R/'prepare_native_attention_outer10521.py'),pin(inspect.getsourcefile(_head_parallel_program))]\n"+marker)
    scope=dict(vars(inherited),__file__=str(Path(__file__).resolve()),scheduled=scheduled,inspect=inspect,_head_parallel_program=_head_parallel_program)
    exec(compile(source,str(Path(__file__).resolve()),'exec'),scope);scope['main']()
if __name__=='__main__':main()

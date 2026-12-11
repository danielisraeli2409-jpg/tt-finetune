"""Isolated scheduling of independent attention output tiles, never reductions.

Recognize the existing literal BF16-score owner. Change only its outer job
assignment and matching writer destinations. Inner numerical bodies, configs,
CB formats/capacities, input/output ports and epoch protocol stay literal.
"""
import argparse, copy, ctypes, json, os, re, subprocess
from pathlib import Path
from prepare_generic_packed_window_701 import signed_json
from qualify_reporting_followup import sha

R=Path(__file__).resolve().parent
M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))


def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b,1)


def scheduled(op):
    if op['type_type']!='GenericOp':return None
    p=op['type'];g=p['program'];ks=g['kernels']
    if len(ks)!=3 or len(p['io_tensors']) not in (6,7,8,9):return None
    reader,compute,writer=[k['source']for k in ks]
    marker='const uint32_t attention_head_worker=get_absolute_logical_y()*'
    if marker not in reader:return None
    forward=len(p['io_tensors'])==6
    if forward and '3-pass softmax, BF16-P and PV.'not in compute:return None
    if not forward and 'Literal Q.T@dS; BF16 cast precedes terminal transpose.'not in compute:return None
    match=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);',reader)
    assert match is not None
    st,dt,capacity,bh=map(int,match.groups());assert st>0 and dt>0 and capacity>=dt
    assert all(x['desc']['shape']==[bh*st*32,dt*32]for x in p['io_tensors'][:3])
    oldgrid=ks[0]['core_ranges'];ranges=oldgrid['core_ranges']
    assert len(ranges)==1 and ranges[0]['start_coord']==dict(x=0,y=0)
    ox,oy=ranges[0]['end_coord']['x']+1,ranges[0]['end_coord']['y']+1
    assert all(k['core_ranges']==oldgrid for k in ks)
    assert all(c['core_range']==oldgrid and 'buffer'not in c for c in g['cbs'])
    assert not g['semaphores']
    jobs=bh*st
    if jobs<=ox*oy:return None
    # Bounded rectangle of actual P150a compute cores, no phantom coordinates.
    choices=[(x*y,x,y)for x in range(1,12)for y in range(1,11)if x*y<=jobs]
    _,gx,gy=max(choices);workers=gx*gy
    newgrid=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=gx-1,y=gy-1))])
    sources=[]
    for role,s in zip(('reader','compute','writer'),(reader,compute,writer),strict=True):
        before=s
        s=once(s,f'{marker}{ox}u+get_absolute_logical_x();',f'{marker}{gx}u+get_absolute_logical_x();')
        if forward and role!='writer':
            outer=(f'for (uint32_t head_group=attention_head_worker;head_group<{"bh"if role=="reader"else str(bh)+"u"};head_group+={ox*oy}u) {{\n'
                   f'        for (uint32_t job=head_group*{"qt"if role=="reader"else str(st)+"u"};job<(head_group+1)*{"qt"if role=="reader"else str(st)+"u"};++job) {{')
            s=once(s,outer,f'for (uint32_t output_job=attention_head_worker;output_job<{jobs}u;output_job+={workers}u) {{\n        {{ const uint32_t job=output_job;')
        elif role!='writer':
            outer=(f'for (uint32_t group=attention_head_worker;group<{"bh"if role=="reader"else str(bh)+"u"};group+={ox*oy}u) {{\n'
                   '        for (uint32_t outer=0;outer<st;++outer) {')
            s=once(s,outer,f'for (uint32_t output_job=attention_head_worker;output_job<{jobs}u;output_job+={workers}u) {{\n        const uint32_t group=output_job/{st}u;\n        {{ const uint32_t outer=output_job%{st}u;')
        else:
            # Backward source retains both compile-time branches. Transform both
            # writers; only the source-selected one is compiled/executed.
            for span in (st,st*dt):
                outer=(f'for (uint32_t group=attention_head_worker;group<{bh}u;group+={ox*oy}u) {{\n'
                       f'        for (uint32_t tile=group*{span}u;tile<(group+1)*{span}u;++tile) {{')
                if outer in s:
                    width=span//st
                    s=once(s,outer,f'for (uint32_t output_job=attention_head_worker;output_job<{jobs}u;output_job+={workers}u) {{\n        for (uint32_t tile=output_job*{width}u;tile<(output_job+1)*{width}u;++tile) {{')
            assert s!=before
        sources.append(s)
    result=copy.deepcopy(op)
    for k,s in zip(result['type']['program']['kernels'],sources,strict=True):k.update(source=s,core_ranges=newgrid)
    for c in result['type']['program']['cbs']:c['core_range']=newgrid
    # Exact integer partition: every whole output/reduction domain gets one
    # worker; every inner contribution remains in its original ordinal order.
    assigned=[j for w in range(workers)for j in range(w,jobs,workers)]
    assert sorted(assigned)==list(range(jobs))and len(set(assigned))==jobs
    old_outputs=sorted(t for h in range(bh)for t in range(h*st*dt,(h+1)*st*dt))
    new_outputs=sorted(t for j in assigned for t in range(j*dt,(j+1)*dt))
    assert old_outputs==new_outputs
    return result,dict(heads=bh,sequence_tiles=st,dimension_tiles=dt,old_grid=[ox,oy],new_grid=[gx,gy],output_jobs=jobs,
                       independent_output_partition_exact=True,inner_reduction_order_unchanged=True,
                       CB_bytes_per_worker=sum(c['total_size']for c in g['cbs']),new_aggregate_CB_bytes=workers*sum(c['total_size']for c in g['cbs']))


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--run',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args();assert not a.output.exists()
    run=read(a.run);assert pin(run['program']['path'])==run['program'];old=read(run['program']['path']);program=copy.deepcopy(old)
    toolp=M/'attention-output-schedule-overlay10520/BUILD.json';tool=read(toolp)
    for k in ('helper','source','header'):assert pin(tool[k]['path'])==tool[k]
    meta=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(meta['helper']['path'])==meta['helper']
    lib=ctypes.CDLL(meta['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    a.output.mkdir();changes=[]
    for module in program['modules']:
        supplied=read(module['metadata']['path']);expected=copy.deepcopy(supplied);patch=[];proofs=[]
        for pi,root in enumerate(supplied['programs']):
            for oi,op in enumerate(root['operations']):
                chosen=scheduled(op)
                if chosen is None:continue
                changed,proof=chosen
                prefix=a.output/f"binary-{module['image']['binary_id']}-p{pi}-o{oi}";row=dict(program=pi,operation=oi,grid=proof['new_grid'])
                for role,kernel in zip(('reader','compute','writer'),changed['type']['program']['kernels'],strict=True):
                    path=prefix.with_name(prefix.name+'-'+role+'.cpp');path.open('x').write(kernel['source']);row[role]=str(path)
                patch.append(row);proofs.append(dict(program=pi,operation=oi,**proof));expected['programs'][pi]['operations'][oi]=changed
        if not patch:continue
        bid=module['image']['binary_id'];pp=a.output/f'binary-{bid}-PATCH.json';pp.open('x').write(json.dumps(dict(contract='INDEPENDENT_OUTPUT_TILE_SCHEDULE_V1',changes=patch),indent=2)+'\n')
        target=a.output/f'binary-{bid}.ttnn'
        done=subprocess.run([tool['helper']['path'],module['image']['path'],str(target),str(pp)],capture_output=True,text=True)
        (a.output/f'binary-{bid}-link.log').open('x').write(done.stdout+done.stderr);assert done.returncode==0,done.stderr
        receipt=json.loads(done.stdout);assert receipt['all_kept_operations_literal']and receipt['all_original_IO_CT_RT_and_empty_vectors_preserved']
        assert target.read_bytes()[receipt['original_payload_offset']:]==Path(module['image']['path']).read_bytes()
        assert lib.tt_modular_program_metadata(os.fsencode(target))==0
        actual=json.loads(lib.tt_modular_program_metadata_report());assert signed_json(actual['programs'])==signed_json(expected['programs'])
        mp=target.with_suffix('.json');mp.open('x').write(json.dumps(actual,indent=2)+'\n');before=copy.deepcopy(module);module['image'].update(pin(target));module['metadata']=pin(mp)
        changes.append(dict(before=before,after=copy.deepcopy(module),patch=pin(pp),proofs=proofs,receipt=receipt,source_files=[pin(row[k])for row in patch for k in ('reader','compute','writer')]))
    assert changes
    program['experimental_independent_attention_output_tiles']=dict(contract='INDEPENDENT_OUTPUT_TILE_SCHEDULE_V1',no_split_reductions=True,no_new_per_worker_buffers=True,no_reference_or_precision_change=True)
    p=a.output/'PROGRAM.json';p.open('x').write(json.dumps(program,indent=2)+'\n')
    review=dict(status='HOST_LOWERED_INDEPENDENT_OUTPUT_TILE_SCHEDULE;DEVICE_AND_FULL_STATE_UNTESTED',parent_run=pin(a.run),parent_program=run['program'],candidate_program=pin(p),module_changes=changes,producer=pin(__file__),overlay_build=pin(toolp),all_math_kernels_inner_loops_IO_CB_formats_and_capacities_unchanged=True)
    rp=a.output/'ATTENTION_SCHEDULE_REVIEW.json';rp.open('x').write(json.dumps(review,indent=2)+'\n');run.update(program=pin(p),attention_output_parent=pin(a.run),attention_output_review=pin(rp));(a.output/'RUN.json').open('x').write(json.dumps(run,indent=2)+'\n')
    print('INDEPENDENT_ATTENTION_OUTPUT_TILES_HOST_READY',len(changes),'modules',sum(len(x['proofs'])for x in changes),'programs',flush=True)


if __name__=='__main__':main()

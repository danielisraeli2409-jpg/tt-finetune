"""Partition independent backward output rows across head and row tiles.

All inner reductions and scalar/precision expressions remain literal. This is
an isolated scheduler candidate, not numerical or physical acceptance.
"""
import argparse,copy,ctypes,json,os,re,subprocess,hashlib
from pathlib import Path
from prepare_generic_packed_window_701 import signed_json
from compile_independent_ordinal_rows_7187 import grid
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())


def transform(descriptor):
    old=copy.deepcopy(descriptor);ks=descriptor['kernels']
    if len(ks)!=3 or descriptor['semaphores']:return None
    if [k['config_type']for k in ks]!=['ReaderKernelConfig','ComputeKernelConfig','WriterKernelConfig']:return None
    if any(k['source_type']!='SOURCE_CODE' or k['rt_args'] for k in ks):return None
    sources=[k['source']for k in ks];reader=sources[0]
    if 'ordinal_row_worker' not in reader:return None
    if any(s in reader for s in ('prepare_ordinal_probability(','ordinal_next_state(','threefry(')):return None
    if '// Reuse exact sealed forward helpers'not in sources[1]:return None
    m=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);',reader)
    phase=re.search(r'#if (\d) != 0',reader)
    if not m or not phase or int(phase[1])not in(0,1,2):return None
    st,dt,capacity,bh=map(int,m.groups());phase=int(phase[1]);per_row=1 if phase==0 else dt
    if st<=1 or bh<=1:return None
    x,y=grid(bh*st,11,10);workers=x*y
    previous=ks[0]['core_ranges'];assert all(k['core_ranges']==previous for k in ks)
    assert all(cb['core_range']==previous for cb in descriptor['cbs'])
    first=previous['core_ranges'];assert len(first)==1 and first[0]['start_coord']==dict(x=0,y=0)
    oldx=first[0]['end_coord']['x']+1;oldy=first[0]['end_coord']['y']+1
    if workers<=oldx*oldy:return None
    edits=[[]for _ in ks]
    def edit(i,a,b):
        assert sources[i].count(a)==1,(i,a,sources[i].count(a))
        sources[i]=sources[i].replace(a,b);edits[i].append(dict(before=a,after=b))
    for i in range(3):
        edit(i,f'ordinal_row_worker=get_absolute_logical_y()*{oldx}u+get_absolute_logical_x()',
            f'ordinal_row_worker=get_absolute_logical_y()*{x}u+get_absolute_logical_x()')
    for i in (0,1):
        group=re.search(r'for \(uint32_t group=ordinal_row_worker;group<([^;]+);group\+=\d+u\)',sources[i]);assert group
        limit=group[1];assert limit in ('bh',f'{bh}u')
        edit(i,group[0],f'for (uint32_t group=0;group<{limit};++group)')
        edit(i,'for (uint32_t outer=0;outer<st;++outer)',
            f'for (uint32_t outer=(ordinal_row_worker+{workers}u-(group*st)%{workers}u)%{workers}u;outer<st;outer+={workers}u)')
    edit(2,f'(tile/{st*per_row}u)%{oldx*oldy}u!=ordinal_row_worker',
           f'(tile/{per_row}u)%{workers}u!=ordinal_row_worker')
    cores=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=x-1,y=y-1))])
    for i in range(3):ks[i].update(source=sources[i],core_ranges=copy.deepcopy(cores))
    for cb in descriptor['cbs']:cb['core_range']=copy.deepcopy(cores)
    inverse=copy.deepcopy(descriptor)
    for i,k in enumerate(inverse['kernels']):
        for e in reversed(edits[i]):
            assert k['source'].count(e['after'])==1;k['source']=k['source'].replace(e['after'],e['before'])
        k['core_ranges']=copy.deepcopy(previous)
    for cb in inverse['cbs']:cb['core_range']=copy.deepcopy(previous)
    assert inverse==old
    schedules=[[]for _ in range(workers)]
    for g in range(bh):
        for w in range(workers):
            start=(w+workers-(g*st)%workers)%workers
            for outer in range(start,st,workers):
                for d in range(per_row):schedules[w].append((g*st+outer)*per_row+d)
    assert sorted(t for s in schedules for t in s)==list(range(bh*st*per_row))
    for w,s in enumerate(schedules):
        assert s==[t for t in range(bh*st*per_row)if(t//per_row)%workers==w]
    return dict(phase=phase,role=['row_correction','dq','dkdv'][phase],sequence_tiles=st,head_dimension_tiles=dt,
        independent_head_groups=bh,previous_grid=[oldx,oldy],grid=[x,y],workers=workers,
        per_core_CB_bytes=sum(cb['total_size']for cb in descriptor['cbs']),edits=edits,
        all_output_tiles_have_exactly_one_owner=True,reader_compute_writer_tile_sequences_identical=True,
        inner_reduction_order_and_arithmetic_literal=True,inverse_schedule_only_exact=True)


def main():
    ap=argparse.ArgumentParser()
    for k in ('binding','output'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists();binding=read(a.binding);old=read(binding['program']['path'])
    assert pin(binding['program']['path'])==binding['program'];plan=copy.deepcopy(old);a.output.mkdir()
    schema_path=M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json';schema=read(schema_path)
    for k in ('flatc','raw_BFBS','runtime'):assert pin(schema[k]['path'])==schema[k]
    flatc,bfbs=schema['flatc']['path'],schema['raw_BFBS']['path']
    tool_path=M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json';tool=read(tool_path)
    assert pin(tool['helper']['path'])==tool['helper']
    lib=ctypes.CDLL(tool['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int
    lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    changes=[]
    for module in plan['modules']:
        metadata=read(module['metadata']['path']);probe=copy.deepcopy(metadata);proofs=[]
        for pi,p in enumerate(probe['programs']):
            for oi,op in enumerate(p['operations']):
                if op['type_type']!='GenericOp':continue
                proof=transform(op['type']['program'])
                if proof:proofs.append(dict(program=pi,operation=oi,proof=proof))
        if not proofs:continue
        original=copy.deepcopy(module);folder=a.output/f"module-{module['image']['binary_id']}";folder.mkdir()
        subprocess.run([flatc,'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(folder),bfbs,'--',module['image']['path']],check=True,capture_output=True)
        rawpath=folder/(Path(module['image']['path']).stem+'.json');raw=read(rawpath);before=copy.deepcopy(raw)
        for r in proofs:
            op=raw['programs'][r['program']]['operations'][r['operation']]
            assert transform(op['type']['program'])==r['proof']
        inverse=copy.deepcopy(raw)
        for r in proofs:inverse['programs'][r['program']]['operations'][r['operation']]=before['programs'][r['program']]['operations'][r['operation']]
        assert signed_json(inverse)==signed_json(before)
        jp=folder/'output-workers.json';jp.write_text(json.dumps(raw,indent=2)+'\n')
        subprocess.run([flatc,'--binary','--size-prefixed','--filename-ext','ttnn','-o',str(folder),bfbs,str(jp)],check=True,capture_output=True)
        image=jp.with_suffix('.ttnn');check=folder/'roundtrip';check.mkdir()
        subprocess.run([flatc,'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(check),bfbs,'--',str(image)],check=True,capture_output=True)
        assert signed_json(read(check/jp.name))==signed_json(raw)
        assert lib.tt_modular_program_metadata(os.fsencode(image))==0
        actual=json.loads(lib.tt_modular_program_metadata_report())
        # Compare the same public SDK view on both sides. Raw-schema roundtrip
        # and complete non-schedule equality are independently proved above.
        assert lib.tt_modular_program_metadata(os.fsencode(original['image']['path']))==0
        sdk_expected=json.loads(lib.tt_modular_program_metadata_report())
        for r in proofs:
            assert transform(sdk_expected['programs'][r['program']]['operations'][r['operation']]['type']['program'])==r['proof']
        assert signed_json(actual['programs'])==signed_json(sdk_expected['programs'])
        mp=folder/'metadata.json';mp.write_text(json.dumps(actual,indent=2)+'\n')
        module.update(image=dict(binary_id=module['image']['binary_id'],**pin(image)),metadata=pin(mp))
        changes.append(dict(before=original,after=copy.deepcopy(module),program_proofs=proofs))
    assert changes
    inverse=copy.deepcopy(plan)
    originals={c['before']['image']['binary_id']:c['before']for c in changes}
    inverse['modules']=[originals.get(m['image']['binary_id'],m)for m in inverse['modules']]
    assert inverse==old
    pp=a.output/'PROGRAM.json';pp.write_text(json.dumps(plan,indent=2)+'\n')
    report=dict(parent=pin(a.binding),parent_program=binding['program'],candidate_program=pin(pp),changes=changes,
        producer=pin(__file__),schema_binding=pin(schema_path),metadata_tool=pin(tool_path),
        grid_helper=pin(R/'compile_independent_ordinal_rows_7187.py'),
        inverse_all_nonschedule_fields_exact=True,no_model_name_or_new_numerical_expression=True,
        status='HOST_DISJOINT_ROW_TILE_OWNERSHIP_ONLY;HARDWARE_AND_NUMERICAL_PENDING')
    rp=a.output/'OUTPUT_WORKERS_REVIEW.json';rp.write_text(json.dumps(report,indent=2)+'\n')
    binding.update(program=pin(pp),output_workers_parent=pin(a.binding),output_workers_review=pin(rp))
    (a.output/'RUN.json').write_text(json.dumps(binding,indent=2)+'\n')
    print('BACKWARD_OUTPUT_TILE_WORKERS_PREPARED',len(changes),'modules',flush=True)

if __name__=='__main__':main()

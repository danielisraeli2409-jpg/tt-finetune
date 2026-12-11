"""Patch actual modules with bounded HOST memory; retain every other plan byte."""
import argparse
import copy
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import subprocess
from independent_query_row_schedule13620 import reschedule_forward
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json

R=Path(__file__).resolve().parent
M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
def pin(path):
    path=Path(path).resolve();h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8<<20),b''):h.update(chunk)
    return dict(path=str(path),sha256=h.hexdigest())

def module_region(path):
    with Path(path).open('rb') as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as mapping:
        start=mapping.find(b'\n  "modules": [\n')+1
        assert start>0
        end=mapping.find(b'\n  ],\n',start)+len(b'\n  ]')
        assert end>start
        text=mapping[start:end]
    rows=json.loads(b'{'+text+b'}')['modules']
    return start,end,text,rows

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--binding',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert not args.output.exists()
    component=M/'query-split-candidate-card0-13659'
    result=read(component/'SPLIT_COMPONENT_RESULT.json');execution=read(component/'EXECUTION.json')
    assert execution['observed']['exit_code']==0 and execution['source_runtime_inputs_unchanged']
    assert execution['observed']['safety_event'] is None
    assert result['executed_candidate_images']==5 and result['executed_original_images']==0
    assert all(x['independent_original_words_exact'] and not x['ATen_delta'] for x in result['checks'])
    tool_path=M/'query-job-rewriter13671/BUILD.json';tool=read(tool_path)
    assert tool['exit_code']==0
    for name in ('source','helper','schema','raw_clone'):
        assert pin(tool[name]['path'])==tool[name]
    metadata=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json')
    for name in ('helper','qualified_runtime'):assert pin(metadata[name]['path'])==metadata[name]
    lib=ctypes.CDLL(metadata['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p]
    lib.tt_modular_program_metadata.restype=ctypes.c_int
    lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    binding=read(args.binding);assert pin(binding['program']['path'])==binding['program']
    original=Path(binding['program']['path']);start,end,old_text,rows=module_region(original)
    args.output.mkdir();changes=[]
    for row in rows:
        before=read(row['metadata']['path']);expected=copy.deepcopy(before);selected=[]
        for pi,program in enumerate(expected['programs']):
            for oi,operation in enumerate(program['operations']):
                if operation['type_type']!='GenericOp':continue
                descriptor=operation['type']['program'];kernels=descriptor['kernels']
                if len(kernels)!=3 or len(descriptor['semaphores']) or len(operation['type']['io_tensors'])!=6:continue
                body=kernels[0]['source']
                if 'for (uint32_t job=head_group*qt;' not in body:continue
                heads=int(re.search(r'\bbh=(\d+);',body)[1])
                qt=int(re.search(r'\bqt=(\d+);',body)[1])
                dt=int(re.search(r'\bdt=(\d+)',body)[1])
                old_cores=kernels[0]['core_ranges'];ranges=old_cores['core_ranges']
                assert len(ranges)==1 and ranges[0]['start_coord']==dict(x=0,y=0)
                end_coord=ranges[0]['end_coord'];old_grid=[end_coord['x']+1,end_coord['y']+1]
                skeleton=dict(num_tensors=6,num_pipe_sync_semaphores=0,
                    core_range=dict(start=[0,0],end=[old_grid[0]-1,old_grid[1]-1]),
                    kernels=[dict(thread_type='compute'if k['config_type']=='ComputeKernelConfig'else'noc',
                        cpp_source=k['source'])for k in kernels])
                rewritten=reschedule_forward(skeleton,heads=heads,query_tiles=qt,dimension_tiles=dt)
                if rewritten==skeleton:continue
                new_end=rewritten['core_range']['end'];new_grid=[new_end[0]+1,new_end[1]+1]
                new_cores=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=new_end[0],y=new_end[1]))])
                sources=[]
                for k,new in zip(kernels,rewritten['kernels'],strict=True):
                    assert k['core_ranges']==old_cores and not k['rt_args']
                    sources.append(dict(before=k['source'],after=new['cpp_source']))
                    k['source']=new['cpp_source'];k['core_ranges']=copy.deepcopy(new_cores)
                for cb in descriptor['cbs']:
                    assert cb['core_range']==old_cores
                    cb['core_range']=copy.deepcopy(new_cores)
                selected.append((pi,oi,dict(original_grid=old_grid,candidate_grid=new_grid,sources=sources,
                    heads=heads,query_tiles=qt,dimension_tiles=dt)))
        if not selected:continue
        assert len(selected)==1
        pi,oi,manifest=selected[0];folder=args.output/f'module-{row["image"]["binary_id"]}';folder.mkdir()
        mp=folder/'SCHEDULE.json';mp.write_text(json.dumps(manifest,indent=2)+'\n')
        assert pin(row['image']['path'])['sha256']==row['image']['sha256']
        image=folder/'candidate.ttnn'
        subprocess.run([tool['helper']['path'],row['image']['path'],str(image),tool['schema']['path'],str(mp)],check=True,stdout=subprocess.DEVNULL)
        assert lib.tt_modular_program_metadata(os.fsencode(image))==0
        actual=json.loads(lib.tt_modular_program_metadata_report())
        assert signed_json(semantics(actual))==signed_json(semantics(expected)),'NON_SCHEDULING_FIELD_CHANGED'
        metadata_path=folder/'candidate.json';metadata_path.write_text(json.dumps(actual,indent=2)+'\n')
        old=copy.deepcopy(row);row['image'].update(pin(image));row['metadata']=pin(metadata_path)
        changes.append(dict(original=old,candidate=copy.deepcopy(row),manifest=pin(mp),
            original_grid=manifest['original_grid'],candidate_grid=manifest['candidate_grid'],
            all_arithmetic_reductions_masks_precision_ports_CB_sizes_and_other_fields_exact=True))
    assert changes
    new_text=('  "modules": '+json.dumps(rows,indent=2).replace('\n','\n  ')).encode()
    path=args.output/'PROGRAM.json'
    with original.open('rb')as src,path.open('xb')as dst:
        remaining=start
        while remaining:
            block=src.read(min(8<<20,remaining));assert block;dst.write(block);remaining-=len(block)
        dst.write(new_text);src.seek(end);shutil.copyfileobj(src,dst,8<<20)
    inverse=copy.deepcopy(rows)
    for item in changes:inverse[inverse.index(item['candidate'])]=item['original']
    assert inverse==json.loads(b'{'+old_text+b'}')['modules']
    s2,e2,_,actual_rows=module_region(path);assert actual_rows==rows and s2==start
    with original.open('rb')as a,path.open('rb')as b:
        remaining=start
        while remaining:
            size=min(8<<20,remaining);assert a.read(size)==b.read(size);remaining-=size
        a.seek(end);b.seek(e2)
        while True:
            x,y=a.read(8<<20),b.read(8<<20);assert x==y
            if not x:break
    proof_path=args.output/'QUERY_SCHEDULE_PROOF.json'
    proof_path.write_text(json.dumps(dict(parent=pin(args.binding),original_program=binding['program'],
        program=pin(path),changes=changes,tool_build=pin(tool_path),
        producer=pin(__file__),scheduler=pin(R/'independent_query_row_schedule13620.py'),
        component=pin(component/'SPLIT_COMPONENT_RESULT.json'),component_execution=pin(component/'EXECUTION.json'),
        all_non_module_plan_bytes_identical=True,module_inverse_exact=True,
        no_model_name_dispatch=True,actual_full_step_gain_and_physical_acceptance='PENDING'),indent=2)+'\n')
    binding.update(program=pin(path),query_schedule_parent=pin(args.binding),query_schedule_proof=pin(proof_path))
    (args.output/'RESULT.json').write_text(json.dumps(binding,indent=2)+'\n')
    print('QUERY_JOB_ACTUAL_MODULES_READY',len(changes),'FULL_STEP_GAIN_PENDING',flush=True)

if __name__=='__main__':main()

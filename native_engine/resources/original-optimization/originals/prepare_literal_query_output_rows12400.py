"""Reconnect the proven output-row schedule to actual captured native images.

Select literal qualified rectangular programs, by source and tensor geometry.
Never match model names. Preserve every non-schedule scalar bit and field.
"""
import argparse
import copy
import ctypes
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from qualify_reporting_followup import save, sha
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
from query_chunk_output_schedule_2944 import OutputQueryChunkForward, OutputQueryChunkBackward
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import (
    QueryChunkGeometry, QueryChunkForwardPlan, QueryChunkBackwardPlan)

R=Path(__file__).resolve().parent
M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))


def select(op):
    if op['type_type'] != 'GenericOp': return None
    program=op['type']['program']
    kernels=program['kernels']
    if len(kernels)!=3 or any(k['source_type']!='SOURCE_CODE' for k in kernels):return None
    if any('attention_head_worker'not in k['source'] for k in kernels):return None
    reader,compute,writer=(k['source'] for k in kernels)
    if 'row=(qi+'not in reader:return None
    shape=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=(\d+),bh=(\d+);',reader)
    start=re.search(r'row=\(qi\+(\d+)u\)\*32\+',reader)
    scale=re.search(r'volatile int32_t scalar=(\d+)u;',compute)
    assert shape and start and scale
    st,dt,capacity,heads=map(int,shape.groups())
    if 'void backward_probability()'in compute:
        phase=re.search(r'#if ([012]) == 2',compute);assert phase
        role=('row_correction','dq','dkdv')[int(phase[1])]
        outer=re.search(r'for \(uint32_t outer=0;outer<(\d+)u;',reader)
        inner=re.search(r'for \(uint32_t inner=0;inner<(\d+)u;',reader)
        assert outer and inner
        q=int(inner[1]if role=='dkdv'else outer[1])*32
    else:
        role='forward';qt=re.search(r'constexpr uint32_t qt=(\d+);',reader);assert qt
        q=int(qt[1])*32
    geometry=QueryChunkGeometry(1,heads,st*32,dt*32,query_tokens=q,query_start=int(start[1])*32,
        score_scale=struct.unpack('<f',struct.pack('<I',int(scale[1])))[0])
    original=QueryChunkForwardPlan(geometry)if role=='forward'else QueryChunkBackwardPlan(geometry,role)
    candidate=OutputQueryChunkForward(geometry)if role=='forward'else OutputQueryChunkBackward(geometry,role)
    old,new=original.program(),candidate.program()
    # Scalar literals are already FP32 packed in the original source. The
    # original generator must reproduce every captured kernel byte first.
    assert [k['cpp_source']for k in old['kernels']]==[k['source']for k in kernels], 'NOT_LITERAL_QUALIFIED_RECTANGULAR_PROGRAM'
    assert old['cb_configs']==new['cb_configs']
    return original,candidate,old,new


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args();assert not args.output.exists()
    run=read(args.run);assert pin(run['program']['path'])==run['program']
    program=read(run['program']['path']);old_program=copy.deepcopy(program)
    assert program['original_numerical_payloads_modified']is False and not program['trace_replay']
    assert program['module_ABI_extension']==dict(kind='normalized_private_inputs',version=1)
    # Existing private-input transport is admitted. Every selected numerical
    # attention body must still reproduce the original source byte-for-byte.
    tool=read(M/'query-attention-schedule-tool-2970/BUILD.json')
    for key in ('source','helper','schema','raw_clone','header'):assert pin(tool[key]['path'])==tool[key]
    meta_build=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json')
    assert pin(meta_build['helper']['path'])==meta_build['helper']
    lib=ctypes.CDLL(meta_build['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p]
    lib.tt_modular_program_metadata.restype=ctypes.c_int
    lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    args.output.mkdir();changed=[]
    for row in program['modules']:
        assert pin(row['metadata']['path'])==row['metadata']
        doc=read(row['metadata']['path'])
        selections=[(i,j,select(op))for i,p in enumerate(doc['programs'])for j,op in enumerate(p['operations'])]
        selections=[(i,j,s)for i,j,s in selections if s is not None]
        if not selections:continue
        assert len(selections)==1,'ONE_REVIEWED_RECTANGULAR_OWNER_PER_IMAGE'
        i,j,(old_plan,new_plan,old,new)=selections[0]
        assert pin(row['image']['path'])=={k:row['image'][k]for k in ('path','sha256')}
        before=copy.deepcopy(row);expected=copy.deepcopy(doc)
        actual_kernels=expected['programs'][i]['operations'][j]['type']['program']['kernels']
        source_dir=args.output/('sources-'+str(row['image']['binary_id']));source_dir.mkdir()
        for index,(a,b,k)in enumerate(zip(old['kernels'],new['kernels'],actual_kernels,strict=True)):
            (source_dir/f'{index}-before.cpp').write_text(a['cpp_source'])
            (source_dir/f'{index}-after.cpp').write_text(b['cpp_source'])
            k['source']=b['cpp_source']
            ranges=k['core_ranges']['core_ranges'];assert len(ranges)==1
            assert ranges[0]['start_coord']==dict(x=0,y=0)
            ranges[0]['end_coord']=dict(x=new_plan.core_grid[0]-1,y=new_plan.core_grid[1]-1)
        # The per-core CB sizes/formats stay literal. Replicate their actual
        # allocation rectangles on EVERY core used by the scheduled kernels.
        target_grid=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),
            end_coord=dict(x=new_plan.core_grid[0]-1,y=new_plan.core_grid[1]-1))])
        for cb in expected['programs'][i]['operations'][j]['type']['program']['cbs']:
            assert len(cb['core_range']['core_ranges'])==1
            cb['core_range']=copy.deepcopy(target_grid)
        target=args.output/f"binary-{row['image']['binary_id']}.ttnn"
        command=[tool['helper']['path'],row['image']['path'],str(target),tool['schema']['path'],str(source_dir),
            *map(str,new_plan.core_grid),*map(str,old_plan.core_grid)]
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
        assert lib.tt_modular_program_metadata(os.fsencode(target))==0
        actual=json.loads(lib.tt_modular_program_metadata_report())
        assert signed_json(semantics(actual))==signed_json(semantics(expected)),'UNEXPECTED_NON_SCHEDULE_IMAGE_CHANGE'
        assert actual['programs'][i]['inputs']==doc['programs'][i]['inputs']
        assert actual['programs'][i]['outputs']==doc['programs'][i]['outputs']
        actual_descriptor=actual['programs'][i]['operations'][j]['type']['program']
        assert all(k['core_ranges']==target_grid for k in actual_descriptor['kernels'])
        assert all(cb['core_range']==target_grid for cb in actual_descriptor['cbs'])
        old_cbs=doc['programs'][i]['operations'][j]['type']['program']['cbs']
        assert [{k:v for k,v in cb.items()if k!='core_range'}for cb in actual_descriptor['cbs']]==[
            {k:v for k,v in cb.items()if k!='core_range'}for cb in old_cbs]
        metadata=target.with_suffix('.json');save(metadata,actual)
        row['image'].update(pin(target));row['metadata']=pin(metadata)
        changed.append(dict(binary_id=row['image']['binary_id'],original=before,candidate=copy.deepcopy(row),
            geometry=vars(old_plan.geometry),phase=getattr(old_plan,'phase','forward'),
            original_core_grid=old_plan.core_grid,candidate_core_grid=new_plan.core_grid,
            all_inner_reduction_mask_scalar_CB_and_tensor_port_fields_unchanged=True))
    assert changed
    assert all(program[k]==old_program[k] for k in program if k!='modules')
    program.update(numerical_images_modified=True,experimental_attention_output_rows=True,
        attention_output_rows_contract='RECTANGULAR_COMPLETE_OUTPUT_ROWS_UNCHANGED_ORDER_V1',
        image_replacement_scope='ONLY_LITERAL_RECTANGULAR_OUTPUT_SCHEDULING;ALL_ARITHMETIC_AND_PORTS_UNCHANGED')
    save(args.output/'PROGRAM.json',program)
    review=dict(status='HOST_SCHEDULE_AND_ALL_NON_SCHEDULE_FIELDS_PASS;MODEL_HW_UNQUALIFIED',
        changed_modules=len(changed),changed=changed,parent_run=pin(args.run),program=pin(args.output/'PROGRAM.json'),
        producer=pin(Path(__file__)),scheduler=pin(R/'query_chunk_output_schedule_2944.py'),tool=tool,
        no_model_name_dispatch=True,no_new_tensor_CB_or_attention_matrix=True,
        no_numerical_operation_or_order_change=True,all_instructions_bindings_initializers_and_retirement_points_unchanged=True,
        source_constants_signed_zero_field_presence_and_non_schedule_metadata_preserved=True)
    save(args.output/'ATTENTION_OUTPUT_ROWS_REVIEW.json',review)
    run.update(program=pin(args.output/'PROGRAM.json'),attention_output_rows_parent_run=pin(args.run),
        attention_output_rows_review=pin(args.output/'ATTENTION_OUTPUT_ROWS_REVIEW.json'))
    save(args.output/'RUN.json',run)
    print('RECTANGULAR_OUTPUT_ROWS_IMAGES_READY',len(changed),'HW_MODEL_QUALIFICATION_PENDING',flush=True)


if __name__=='__main__':main()

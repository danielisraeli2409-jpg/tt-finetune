"""Inspect actual compiled cache binaries from a completed resident component.

Copy the exact size-prefixed TTNN section, without rebuilding or normalizing
any scalar bytes. This proves compiled structure, not an enqueue counter or a
whole-step speedup. Reuses the project's qualified public metadata extractor.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct

from resident_query_statistics_correction_3156 import ResidentStatisticsCorrection
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry

R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
pin=lambda p:dict(path=str(p),sha256=sha(p))


def section(path):
    data=path.read_bytes();assert data[:8]==b'TTSERv00'
    values=struct.unpack_from('<6Q',data,8);offset,size=values[4:]
    begin=56+offset;assert begin>=56 and size>0 and begin+size<=len(data)
    result=data[begin:begin+size]
    assert result[8:12]==b'TTNN' and struct.unpack_from('<I',result)[0]==size-4
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert a.stage.is_absolute() and a.output.is_absolute() and not a.output.exists()
    result=read(a.stage/'RESULT.json');execution=read(a.stage/'EXECUTION.json');contract=read(a.stage/'CONTRACT.json')['inputs']
    assert result['status']=='RESIDENT_STATISTICS_CORRECTION_ALL_ADJOINT_COMPONENT_PASS'
    assert execution['source_runtime_inputs_unchanged'] and execution['observed']['exit_code']==0 and execution['observed']['safety_event']is None
    assert all(v['finite']and v['bit_exact']for c in result['cases']for v in c['comparisons'].values())
    for path in (R/'resident_query_statistics_correction_3156.py',R/'resident_CB_source_relocation_3155.py'):
        assert contract['source_files'][str(path)]==sha(path)
    build=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json')
    assert pin(build['helper']['path'])==build['helper']
    lib=ctypes.CDLL(build['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int
    lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    a.output.mkdir();rows=[];seen=set()
    for case in result['cases']:
        x=case['geometry'];g=QueryChunkGeometry(x['B'],x['H'],x['S'],x['D'],query_tokens=x['Q'],query_start=x['start'],score_scale=x['D']**-.5)
        plan=ResidentStatisticsCorrection(g);program,proof=plan.compose();index=len(rows);matched=[]
        for cache in sorted((a.stage/'xla-cache').iterdir()):
            data=section(cache)
            # Use exact source bytes as a cheap filter; the schema inspector
            # below verifies the operation and complete typed port structure.
            if not all(k['cpp_source'].encode()in data for k in program['kernels']):continue
            image=a.output/f'region-{index}.ttnn'
            assert not image.exists();image.write_bytes(data)
            assert lib.tt_modular_program_metadata(os.fsencode(image))==0
            doc=json.loads(lib.tt_modular_program_metadata_report())
            assert len(doc['programs'])==1
            root=doc['programs'][0];ops=root['operations'];native=[o['type']for o in ops if o['type_type']=='GenericOp']
            assert len(native)==1 and all(o['type_type']in ('GenericOp','DeallocateOp')for o in ops)
            native,=native;actual=native['program']
            assert [k['source']for k in actual['kernels']]==[k['cpp_source']for k in program['kernels']]
            assert len(actual['kernels'])==3 and all(k['source'].count('void kernel_main()')==1 for k in actual['kernels'])
            assert not actual['semaphores'] and len(actual['cbs'])==53
            assert [cb['formats'][0]['buffer_index']for cb in actual['cbs']]==[cb['buffer_index']for cb in program['cb_configs']]
            assert sum(cb['total_size']for cb in actual['cbs'])==proof['CB_bytes_per_core']
            assert len(root['inputs'])==8 and len(root['outputs'])==4 and len(native['io_tensors'])==8
            assert [t['desc']['shape']for t in native['io_tensors']]==[list(s)for s in plan.shapes]
            assert [t['global_id']for t in root['outputs']]==[t['global_id']for t in native['io_tensors'][4:]]
            meta=image.with_suffix('.json');meta.write_text(json.dumps(doc,sort_keys=True,indent=2)+'\n')
            matched.append(dict(cache=pin(cache),image=pin(image),metadata=pin(meta),one_compiled_GenericOp_ProgramDescriptor=True,
                three_RISC_kernel_mains_each_containing_both_noinline_phases=True,
                actual_compiled_CB_descriptor_bytes_per_core=proof['CB_bytes_per_core']))
            seen.add(cache.name)
        assert len(matched)==1,(x,len(matched))
        rows.append(dict(geometry=x,compiled=matched[0],all_six_signed_word_outputs_exact=True))
    value=dict(status='ACTUAL_CACHED_ONE_PROGRAM_RESIDENT_STRUCTURE_AND_COMPONENT_WORDS_PASS',
        component=pin(a.stage/'RESULT.json'),execution=pin(a.stage/'EXECUTION.json'),contract=pin(a.stage/'CONTRACT.json'),
        extractor=build['helper'],source=pin(Path(__file__)),cases=rows,
        actual_enqueue_counter='NOT_MEASURED_BY_THIS_HOST_INSPECTION',
        actual_complete_L1_peak='UNKNOWN;CB descriptors exclude code,firmware,and other reservations',
        whole_step_autonomy=False,whole_step_speedup='NOT_MEASURED;component timings include startup')
    (a.output/'RESULT.json').write_text(json.dumps(value,sort_keys=True,indent=2)+'\n');print(value['status'],len(rows))


if __name__=='__main__':main()

"""Replace only literal recognized RNG programs with the word-tested producer."""
import argparse,copy,ctypes,json,os,re,subprocess
from pathlib import Path
from prepare_paired_threefry_738 import paired
from sfpu_threefry_uniform_6189 import sources
from prepare_generic_packed_window_701 import signed_json
from qualify_reporting_followup import save,sha

R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
S=R/'source560-phased-head-schedule-001/source-qualified-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))


def recognize(op):
    if op['type_type']!='GenericOp':return None
    p=op['type'];ks=p['program']['kernels']
    if len(ks)!=3 or len(p['program']['cbs'])!=3 or p['program']['semaphores'] or len(p['io_tensors'])!=3:return None
    reader=ks[0]['source']
    marker='// Explicit ThreeFry2x32-20, full-width runtime key/counter, exact high-23 uniform.'
    if marker not in reader:return None
    match=re.search(r'constexpr uint32_t rows = (\d+), columns = (\d+), jobs = (\d+);',reader)
    if not match:return None
    rows,columns,jobs=map(int,match.groups())
    ranges=ks[0]['core_ranges']['core_ranges']
    if len(ranges)!=1 or ranges[0]['start_coord']!=dict(x=0,y=0):return None
    grid=(ranges[0]['end_coord']['x']+1,ranges[0]['end_coord']['y']+1)
    # The accepted current generator's literal topology is110 workers. Do not
    # reinterpret a different scheduling source as this contract.
    if grid!=(11,10) or any(k['core_ranges']!=ks[0]['core_ranges']for k in ks):return None
    low7='(word & 0xffu) >> 1'in reader
    template=(S/'tt_finetune/kernels/cpp/threefry_uniform_reader.cpp').read_text()
    if low7:template=template.replace('word >> 9','(word & 0xffu) >> 1').replace('top + 104u','top + 120u')
    for key,value in dict(ROWS=rows,COLUMNS=columns,JOBS=jobs,JOBS_PER_CORE=(jobs+109)//110,STATE_INPUT_SLOT=0).items():
        template=template.replace('@'+key+'@',str(value))
    result=paired(template)
    if result is None:return None
    expected=result[0]
    if reader not in (expected,'#include "api/dataflow/dataflow_api.h"\n'+expected):return None
    if ks[1]['source'].strip()!='void kernel_main() {}':return None
    for index,ports in [(0,[0]),(2,[2,1])]:
        arguments=ks[index]['common_rt_args']['args']
        if arguments!=[dict(arg=dict(operand_index=i),arg_type='KernelArgBufferAddressOfTensor')for i in ports]:return None
    io=p['io_tensors']
    if [r['desc']['shape']for r in io]!=[[32,32],[rows,columns],[32,32]]:return None
    for i,ref in enumerate(io):
        d=ref['desc'];mem=d['layout']['memory_desc']
        if d['mesh_shape']!=[1,1]or d['shard_status']!='Unsharded':return None
        if mem!=dict(data_type='Float32'if i==1 else'Int32',memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'),storage_type='Device',tile_shape=dict(x=32,y=32)):return None
    for cb,config in enumerate(p['program']['cbs']):
        if config!=dict(total_size=4096,core_range=ks[0]['core_ranges'],formats=[dict(buffer_index=cb,dtype='Float32'if cb==1 else'Int32',page_size=4096)]):return None
    return sources(rows,columns,low7,grid)


def expected_program(op,spec):
    changed=copy.deepcopy(op);p=changed['type']['program']
    for k,role in zip(p['kernels'],('reader','compute','writer'),strict=True):k['source']=spec[role]
    config=p['kernels'][1]['config'];config.update(fp32_dest_acc_en=True,math_approx_mode=False,unpack_to_dest_modes=['Default']*8)
    for cb in range(3,8):
        row=copy.deepcopy(p['cbs'][0]);row['formats'][0].update(buffer_index=cb,dtype='UInt32');p['cbs'].append(row)
    return changed


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--run',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args();assert not a.output.exists()
    component=M/'sfpu-uniform-state-card1-6196'
    cr=read(component/'RESULT.json');ce=read(component/'EXECUTION.json')
    assert cr['all_raw_words_exact'] and cr['device_closed']and cr['compared_uint32_words']==1077248
    assert ce['observed']['exit_code']==0 and ce['source_runtime_inputs_unchanged']and ce['observed']['safety_event']is None
    run=read(a.run);assert pin(run['program']['path'])==run['program'];old=read(run['program']['path']);program=copy.deepcopy(old)
    tool=read(M/'rng-program-overlay-6193/BUILD.json')
    for k in ('helper','source','header'):assert pin(tool[k]['path'])==tool[k]
    meta=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(meta['helper']['path'])==meta['helper']
    lib=ctypes.CDLL(meta['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL);lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    a.output.mkdir();changes=[]
    for module in program['modules']:
        for k in ('image','metadata'):assert pin(module[k]['path'])=={x:module[k][x]for x in ('path','sha256')}
        supplied=read(module['metadata']['path']);expected=copy.deepcopy(supplied);patch=[]
        for pi,root in enumerate(supplied['programs']):
            for oi,op in enumerate(root['operations']):
                spec=recognize(op)
                if spec is None:continue
                prefix=a.output/f"binary-{module['image']['binary_id']}-p{pi}-o{oi}"
                row=dict(program=pi,operation=oi)
                for role in ('reader','compute','writer'):
                    path=prefix.with_name(prefix.name+'-'+role+'.cpp')
                    with path.open('x')as f:f.write(spec[role])
                    row[role]=str(path)
                patch.append(row);expected['programs'][pi]['operations'][oi]=expected_program(op,spec)
        if not patch:continue
        bid=module['image']['binary_id'];path=a.output/f'binary-{bid}-PATCH.json'
        save(path,dict(contract='WORD_QUALIFIED_SFPU_THREEFRY_UNIFORM_PROGRAM_V1',changes=patch))
        target=a.output/f'binary-{bid}.ttnn'
        done=subprocess.run([tool['helper']['path'],module['image']['path'],str(target),str(path)],capture_output=True,text=True)
        with(a.output/f'binary-{bid}-link.log').open('x')as f:f.write(done.stdout+done.stderr)
        assert done.returncode==0,done.stderr
        receipt=json.loads(done.stdout)
        assert receipt['all_kept_operations_literal']and receipt['all_original_IO_CT_RT_and_empty_vectors_preserved']
        assert target.read_bytes()[receipt['original_payload_offset']:]==Path(module['image']['path']).read_bytes()
        assert lib.tt_modular_program_metadata(os.fsencode(target))==0
        actual=json.loads(lib.tt_modular_program_metadata_report())
        if signed_json(actual['programs'])!=signed_json(expected['programs']):
            save(a.output/f'binary-{bid}-ACTUAL_MISMATCH.json',actual);save(a.output/f'binary-{bid}-EXPECTED_MISMATCH.json',expected)
            raise AssertionError('NON_CERTIFIED_METADATA_OR_SCALAR_CHANGE')
        metadata=target.with_suffix('.json');save(metadata,actual)
        before=copy.deepcopy(module);module['image'].update(pin(target));module['metadata']=pin(metadata)
        changes.append(dict(before=before,after=copy.deepcopy(module),patch=pin(path),receipt=receipt,source_files=[pin(row[role])for row in patch for role in ('reader','compute','writer')]))
    assert changes
    program['experimental_sfpu_rng_program']=dict(contract='WORD_QUALIFIED_SFPU_THREEFRY_UNIFORM_PROGRAM_V1',CB_bytes_per_core=32768,
        inherited_transport_and_RNG_word_contract_unchanged=True,implementation_experimental=True,final_model_acceptance=False)
    program['image_replacement_scope']='EXPERIMENTAL_WORD_EQUIVALENT_SFPU_RNG_ONLY;OTHER_NUMERICAL_TABLES_LITERAL;FINAL_MODEL_ACCEPTANCE_PENDING'
    for k in ('blocks','layouts','initializers','ports','first_bindings','steady_bindings','final_bindings','variant_schedule','completion_keep_cells'):
        assert program[k]==old[k]
    save(a.output/'PROGRAM.json',program)
    review=dict(status='GENERIC_WORD_QUALIFIED_SFPU_RNG_MODEL_CANDIDATE;NO_MODEL_ACCEPTANCE',parent_run=pin(a.run),parent_program=run['program'],
        candidate_program=pin(a.output/'PROGRAM.json'),module_changes=changes,component_result=pin(component/'RESULT.json'),component_execution=pin(component/'EXECUTION.json'),
        source_generator=pin(R/'sfpu_threefry_uniform_6189.py'),producer=pin(__file__),overlay_build=pin(M/'rng-program-overlay-6193/BUILD.json'),
        qualified_reader_template=pin(S/'tt_finetune/kernels/cpp/threefry_uniform_reader.cpp'),all_non_rng_training_state_RNG_schedule_and_host_input_contracts_unchanged=True,
        independent_model_accuracy_physical_and_clean_performance_acceptance=False)
    save(a.output/'SFPU_RNG_REVIEW.json',review)
    run.update(program=pin(a.output/'PROGRAM.json'),sfpu_rng_parent=pin(a.run),sfpu_rng_review=pin(a.output/'SFPU_RNG_REVIEW.json'))
    save(a.output/'RUN.json',run)
    print('SFPU_RNG_MODEL_CANDIDATE_HOST_READY',len(changes),'modules',sum(x['receipt']['changed_Generic_programs']for x in changes),'programs',flush=True)


if __name__=='__main__':main()

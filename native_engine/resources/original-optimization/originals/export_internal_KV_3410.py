"""Export the actual checked cache programs and bridge only contiguous ports."""
import copy,ctypes,json,os,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from review_resident_cached_regions_3165 import section
from prepare_layout_only_FP32_ports_3189 import refs
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from resident_current_transport_region_3176 import ResidentStatisticsCorrection
from query_reader_invariant_L1_3111 import ReaderTransportBackward
from distributed_KV_cache_3386 import transform
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def ports(doc,outputs):
    root,=doc['programs'];native,=[o['type'] for o in root['operations'] if o['type_type']=='GenericOp']
    assert all(o['type_type'] in ('GetDeviceOp','EmptyOp','GenericOp','DeallocateOp') for o in root['operations'])
    io=native['io_tensors'];assert len(root['inputs'])==8 and len(io)==9 and len(root['outputs'])==outputs
    ins=[r['global_id'] for r in root['inputs']];outs=[r['global_id'] for r in root['outputs']]
    assert len(set(ins))==8 and len({r['global_id'] for r in io})==9 and io[-1]['global_id'] not in ins+outs
    empty,=[o['type'] for o in root['operations'] if o['type_type']=='EmptyOp']
    assert empty['out']==io[-1] and empty['shape']==[32,32] and empty['dtype']=='Float32' and empty['layout']=='Tile'
    assert empty['memcfg']==dict(tensor_memory_layout='Interleaved',buffer_type='DRAM')
    assert len(native['program']['semaphores'])==4 and all(s['initial_value']==0 for s in native['program']['semaphores'])
    public=io[:8]
    outlogical=public[4:] if outputs==4 else [public[7]]
    return dict(logical_inputs=[ins.index(r['global_id']) for r in public],
        logical_outputs=[outs.index(r['global_id']) for r in outlogical],
        logical_descriptors=[r['desc'] for r in public],internal_directory=empty)

def main():
    target=M/'internal-KV-compiled-regions-3410';assert not target.exists();target.mkdir()
    build=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(build['helper']['path'])==build['helper']
    lib=ctypes.CDLL(build['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL);lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p]
    lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    tool=read(M/'internal-tile-port-tool-3409/BUILD.json')
    for k in ('source','helper','raw_clone','schema','header'):assert pin(tool[k]['path'])==tool[k]
    rows=[]
    for stage in (M/'internal-KV-component-card0-3405',M/'internal-KV-component-card1-3406'):
        result=read(stage/'RESULT.json');execution=read(stage/'EXECUTION.json');contract=read(stage/'CONTRACT.json')['inputs']
        assert result['status']=='INTERNAL_DIRECTORY_DISTRIBUTED_KV_COMPONENT_SIGNED_WORD_PASS'
        assert execution['observed']['exit_code']==0 and execution['observed']['safety_event'] is None and execution['source_runtime_inputs_unchanged']
        assert all(v['bit_exact'] and v['finite'] for c in result['cases'] for v in c['comparisons'].values())
        for path in (R/'distributed_KV_cache_3386.py',R/'distributed_KV_internal_3402.py'):
            assert contract['source_files'][str(path)]==sha(path)
        for c in result['cases']:
            spec=c['geometry'];b,h,s,d=(spec[k] for k in ('B','H','S','D'))
            if s!=4096:continue
            g=UniformReferenceQueryContext(b,h,s,d,query_tokens=s,reference_query_tokens=128,score_scale=d**-.5,window=spec['window'])
            for role,plan,outputs in (('statistics_correction',ResidentStatisticsCorrection(g),4),('dq',ReaderTransportBackward(g,'dq'),1)):
                actual_program,proof=transform(plan.program(),g,spec['KV'],role=role);found=[]
                label=f'H{h}-{role}'
                for cache in sorted((stage/'xla-cache').iterdir()):
                    data=section(cache)
                    if not all(k['cpp_source'].encode() in data for k in actual_program['kernels']):continue
                    image=target/f'{label}-flat.ttnn'
                    if found:assert image.read_bytes()==data;continue
                    image.write_bytes(data);assert lib.tt_modular_program_metadata(os.fsencode(image))==0
                    doc=json.loads(lib.tt_modular_program_metadata_report());abi=ports(doc,outputs)
                    native,=[o['type'] for o in doc['programs'][0]['operations'] if o['type_type']=='GenericOp']
                    assert [k['source'] for k in native['program']['kernels']]==[k['cpp_source'] for k in actual_program['kernels']]
                    assert len(native['program']['cbs'])==len(actual_program['cb_configs'])
                    meta=image.with_suffix('.json');save(meta,doc);found.append(dict(image=pin(image),metadata=pin(meta),cache=pin(cache)))
                assert len(found)==1,(label,len(found));flat=found[0];doc=read(flat['metadata']['path']);abi=ports(doc,outputs);root=doc['programs'][0];bridge=[]
                for logical in range(4):
                    port=abi['logical_inputs'][logical];ref=root['inputs'][port];desc=ref['desc']
                    assert desc['shape']==desc['local_shape']==[b*h*s,d]
                    bridge.append(dict(port=port,logical_port=logical,global_id=ref['global_id'],old_shape=[b*h*s,d],new_shape=[b,h,s,d]))
                specpath=target/f'{label}-bridge-proof.json';save(specpath,dict(contract='CONTIGUOUS_FP32_INTERLEAVED_TILE_INPUT_RANK_COLLAPSE_V1',ports=bridge))
                image=target/f'{label}-full-ports.ttnn';subprocess.run([tool['helper']['path'],flat['image']['path'],str(image),tool['schema']['path'],str(specpath)],check=True,stdout=subprocess.DEVNULL)
                expected=copy.deepcopy(doc);shapes={p['global_id']:p['new_shape'] for p in bridge}
                for ref in refs(expected):
                    if ref['global_id'] in shapes:ref['desc'].update(shape=shapes[ref['global_id']],local_shape=shapes[ref['global_id']])
                assert lib.tt_modular_program_metadata(os.fsencode(image))==0;new=json.loads(lib.tt_modular_program_metadata_report())
                assert signed_json(semantics(new))==signed_json(semantics(expected)),'CACHE_PORT_BRIDGE_CHANGED_NON_SHAPE_METADATA'
                meta=image.with_suffix('.json');save(meta,new)
                rows.append(dict(geometry=vars(g),KVheads=spec['KV'],role=role,cache_proof=proof,flat=flat,
                    full_ports=dict(image=pin(image),metadata=pin(meta),ports=ports(new,outputs),proof=pin(specpath)),
                    component=pin(stage/'RESULT.json'),execution=pin(stage/'EXECUTION.json'),source_contract=pin(stage/'CONTRACT.json')))
    assert len(rows)==4
    save(target/'RESULT.json',dict(status='ACTUAL_EXACT_INTERNAL_DISTRIBUTED_KV_REGIONS_EXPORTED',cases=rows,producer=pin(Path(__file__)),port_tool=tool,
        no_model_speedup_or_full_state_or_physical_peak_acceptance=True))
    print('ACTUAL_INTERNAL_DISTRIBUTED_KV_REGIONS_EXPORTED',len(rows))
if __name__=='__main__':main()

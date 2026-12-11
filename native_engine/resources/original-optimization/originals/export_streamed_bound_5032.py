"""Export the actually tested private-directory ABI, never the diagnostic ABI."""
import copy,ctypes,json,os,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from review_resident_cached_regions_3165 import section
from prepare_layout_only_FP32_ports_3189 import refs
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def ports(doc):
    root,=doc['programs'];native,=[o['type']for o in root['operations']if o['type_type']=='GenericOp']
    assert all(o['type_type']in ('GetDeviceOp','EmptyOp','GenericOp','DeallocateOp')for o in root['operations'])
    io=native['io_tensors'];assert len(root['inputs'])==9 and len(root['outputs'])==2 and len(io)==10
    ins=[r['global_id']for r in root['inputs']];outs=[r['global_id']for r in root['outputs']]
    assert len(set(ins))==9 and len({r['global_id']for r in io})==10
    assert io[-1]['global_id']not in ins+outs
    empty,=[o['type']for o in root['operations']if o['type_type']=='EmptyOp']
    assert empty['out']==io[-1]and empty['shape']==[32,32]and empty['dtype']=='Float32'and empty['layout']=='Tile'
    assert empty['memcfg']==dict(tensor_memory_layout='Interleaved',buffer_type='DRAM')
    assert len(native['program']['semaphores'])==4 and all(x['initial_value']==0 for x in native['program']['semaphores'])
    return dict(logical_inputs=[ins.index(r['global_id'])for r in io[:9]],
        logical_outputs=[outs.index(r['global_id'])for r in io[7:9]],
        logical_descriptors=[r['desc']for r in io[:9]],internal_directory=empty)

def main():
    out=M/'streamed-bound-regions-5032';assert not out.exists();out.mkdir()
    meta=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(meta['helper']['path'])==meta['helper']
    lib=ctypes.CDLL(meta['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int
    lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    tool=read(M/'internal-tile-port-tool-3409/BUILD.json')
    for key in ('source','helper','raw_clone','schema','header'):assert pin(tool[key]['path'])==tool[key]
    rows=[]
    for card,n in ((0,5021),(1,5022)):
        stage=M/f'streamed-bound-card{card}-{n}'
        result=read(stage/'RESULT.json');execution=read(stage/'EXECUTION.json');contract=read(stage/'CONTRACT.json')['inputs']
        assert result['status']=='STREAMED_BOUND_SCAN_KV_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN'
        assert execution['observed']['exit_code']==0 and execution['observed']['safety_event']is None and execution['source_runtime_inputs_unchanged']
        for name in ('guarded_causal_KV_prefix_4799.py','guarded_KV_prefix_builder_4800.py','resident_two_key_query_packet_4091.py','collapsed_causal_KV_prefix_4978.py','column_packet_KV_4986.py','streamed_bound_scan_5018.py'):
            assert contract['source_files'][str(R/name)]==sha(R/name)
        for index,c in enumerate(result['cases']):
            spec=c['geometry']
            if spec['S']!=4096 or spec['generation']!=0:continue
            assert c['DEVICE_global_guard']and all(x['bit_exact']and x['finite']for x in c['all_output_F32_words'].values())
            assert all(x['bit_exact']for x in c['diagnostic_and_private_directory_ABI_words'].values())
            actual=read(stage/f'PROGRAM_{index}.json');program=actual['program']
            b,h,s,d=(spec[k]for k in ('B','H','S','D'));found=[];diagnostic=[]
            for ordinal,cache in enumerate(sorted((stage/'xla-cache').iterdir())):
                data=section(cache)
                if not all(k['cpp_source'].encode()in data for k in program['kernels']):continue
                image=out/f'H{h}-cache-{ordinal}.ttnn';image.write_bytes(data)
                assert lib.tt_modular_program_metadata(os.fsencode(image))==0
                doc=json.loads(lib.tt_modular_program_metadata_report());root,=doc['programs']
                if len(root['inputs'])==10 and len(root['outputs'])==3:
                    diagnostic.append(pin(image));continue
                abi=ports(doc)
                native,=[o['type']['program']for o in root['operations']if o['type_type']=='GenericOp']
                assert [k['source']for k in native['kernels']]==[k['cpp_source']for k in program['kernels']]
                assert sum(x['total_size']for x in native['cbs'])==sum(x['total_size']for x in program['cb_configs'])
                if found:assert Path(found[0]['image']['path']).read_bytes()==data;continue
                metadata=image.with_suffix('.json');save(metadata,doc)
                found.append(dict(image=pin(image),metadata=pin(metadata),cache=pin(cache)))
            assert len(found)==1 and diagnostic,(spec,len(found),len(diagnostic))
            flat=found[0];doc=read(flat['metadata']['path']);abi=ports(doc);bridge=[]
            for logical in range(4):
                at=abi['logical_inputs'][logical];ref=doc['programs'][0]['inputs'][at]
                assert ref['desc']['shape']==ref['desc']['local_shape']==[b*h*s,d]
                bridge.append(dict(port=at,logical_port=logical,global_id=ref['global_id'],old_shape=[b*h*s,d],new_shape=[b,h,s,d]))
            proof=out/f'H{h}-bridge.json';save(proof,dict(contract='CONTIGUOUS_FP32_INTERLEAVED_TILE_INPUT_RANK_COLLAPSE_V1',ports=bridge))
            image=out/f'H{h}-private-full-ports.ttnn'
            subprocess.run([tool['helper']['path'],flat['image']['path'],str(image),tool['schema']['path'],str(proof)],check=True,stdout=subprocess.DEVNULL)
            expected=copy.deepcopy(doc);shapes={x['global_id']:x['new_shape']for x in bridge}
            for ref in refs(expected):
                if ref['global_id']in shapes:ref['desc'].update(shape=shapes[ref['global_id']],local_shape=shapes[ref['global_id']])
            assert lib.tt_modular_program_metadata(os.fsencode(image))==0
            new=json.loads(lib.tt_modular_program_metadata_report());assert signed_json(semantics(new))==signed_json(semantics(expected))
            metadata=image.with_suffix('.json');save(metadata,new)
            rows.append(dict(geometry=actual['geometry'],proof=actual['proof'],flat=flat,
                full_ports=dict(image=pin(image),metadata=pin(metadata),ports=ports(new),proof=pin(proof)),
                diagnostic_ABI_images_NOT_for_training=diagnostic,
                component=pin(stage/'RESULT.json'),execution=pin(stage/'EXECUTION.json'),source_contract=pin(stage/'CONTRACT.json'),
                actual_program=pin(stage/f'PROGRAM_{index}.json'),actual_guard_decisions=pin(stage/f'DEVICE_GUARD_{index}.json')))
    assert len(rows)==2
    save(out/'RESULT.json',dict(status='EXACT_COMPONENT_STREAMED_BOUND_PRIVATE_ABI_EXPORTED;FULL_MODEL_PENDING',cases=rows,
        producer=pin(Path(__file__)),wrapper=pin(R/'prepare_bound_scan_regions_5032.py'),port_tool=tool,actual_total_peak_and_full_state_and_clean_performance_acceptance=False))
    print('GUARDED_KV_PREFIX_PRIVATE_ABI_EXPORTED',len(rows))
if __name__=='__main__':main()

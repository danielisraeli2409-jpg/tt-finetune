"""Export exact-word checked independent-output MMA owners with unchanged workspace."""
import copy,ctypes,json,os,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from review_resident_cached_regions_3165 import section
from prepare_layout_only_FP32_ports_3189 import refs
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
from resident_pair_program_linker_3177 import ports as original_ports
def ports(doc):return original_ports(doc,9,2)
def main():
    target=M/'two-key-packet-regions-4098';assert not target.exists();target.mkdir()
    b=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(b['helper']['path'])==b['helper']
    lib=ctypes.CDLL(b['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL);lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p]
    lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    tool=read(M/'contiguous-tile-port-tool-3224/BUILD.json')
    for k in ('source','helper','raw_clone','schema','header'):assert pin(tool[k]['path'])==tool[k]
    rows=[]
    for stage in (M/'two-key-packet-long-card1-4097',):
        result=read(stage/'RESULT.json');ex=read(stage/'EXECUTION.json');contract=read(stage/'CONTRACT.json')['inputs']
        assert result['status']=='TWO_KEY_QUERY_PACKET_RKV_COMPONENT_SIGNED_WORD_PASS'
        assert ex['observed']['exit_code']==0 and ex['observed']['safety_event'] is None and ex['source_runtime_inputs_unchanged']
        assert all(v['finite'] and v['bit_exact'] for c in result['cases'] for v in c['comparisons'].values())
        for file in (R/'resident_two_key_query_packet_4091.py',R/'resident_query_epoch_kv_3275.py'):assert contract['source_files'][str(file)]==sha(file)
        specs=[c['geometry'] for c in result['cases'] if c['generation']==0]
        for index,spec in enumerate(specs):
            b,h,s,d=(spec[k] for k in ('B','H','S','D'))
            if s!=4096:continue
            source=read(stage/f'PROGRAM_{index}.json');p=source['program'];proof=source['proof'];found=[]
            for cache in sorted((stage/'xla-cache').iterdir()):
                data=section(cache)
                if not all(k['cpp_source'].encode() in data for k in p['kernels']):continue
                image=target/f'H{h}-flat.ttnn'
                if found:assert image.read_bytes()==data;continue
                image.write_bytes(data);assert lib.tt_modular_program_metadata(os.fsencode(image))==0
                doc=json.loads(lib.tt_modular_program_metadata_report());abi=ports(doc)
                native,=[o['type'] for o in doc['programs'][0]['operations'] if o['type_type']=='GenericOp']
                assert [k['source'] for k in native['program']['kernels']]==[k['cpp_source'] for k in p['kernels']]
                assert sum(c['total_size'] for c in native['program']['cbs'])==sum(c['total_size']for c in p['cb_configs'])
                meta=image.with_suffix('.json');save(meta,doc);found.append(dict(image=pin(image),metadata=pin(meta),cache=pin(cache)))
            assert len(found)==1,(spec,len(found));flat=found[0];doc=read(flat['metadata']['path']);abi=ports(doc);root=doc['programs'][0];bridge=[]
            for logical in range(4):
                port=abi['logical_inputs'][logical];ref=root['inputs'][port];assert ref['desc']['shape']==ref['desc']['local_shape']==[b*h*s,d]
                bridge.append(dict(port=port,logical_port=logical,global_id=ref['global_id'],old_shape=[b*h*s,d],new_shape=[b,h,s,d]))
            bridge_path=target/f'H{h}-bridge.json';save(bridge_path,dict(contract='CONTIGUOUS_FP32_INTERLEAVED_TILE_INPUT_RANK_COLLAPSE_V1',ports=bridge))
            image=target/f'H{h}-full-ports.ttnn';subprocess.run([tool['helper']['path'],flat['image']['path'],str(image),tool['schema']['path'],str(bridge_path)],check=True,stdout=subprocess.DEVNULL)
            expected=copy.deepcopy(doc);shapes={r['global_id']:r['new_shape'] for r in bridge}
            for ref in refs(expected):
                if ref['global_id'] in shapes:ref['desc'].update(shape=shapes[ref['global_id']],local_shape=shapes[ref['global_id']])
            assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report())
            assert signed_json(semantics(expected))==signed_json(semantics(actual)),'CACHE_BRIDGE_CHANGED_NON_SHAPE_FIELDS'
            meta=image.with_suffix('.json');save(meta,actual)
            rows.append(dict(geometry=source['geometry'],proof=proof,flat=flat,full_ports=dict(image=pin(image),metadata=pin(meta),ports=ports(actual),proof=pin(bridge_path)),
                component=pin(stage/'RESULT.json'),execution=pin(stage/'EXECUTION.json'),source_contract=pin(stage/'CONTRACT.json'),actual_program=pin(stage/f'PROGRAM_{index}.json')))
    assert len(rows)==2
    save(target/'RESULT.json',dict(status='CHECKED_TWO_KEY_QUERY_PACKET_CURRENT_RKV_PROGRAMS_EXPORTED',cases=rows,producer=pin(Path(__file__)),port_tool=tool,
        model_full_state_peak_and_clean_performance_acceptance=False))
    print('CHECKED_DISTRIBUTED_RKV_REGIONS_EXPORTED',len(rows))
if __name__=='__main__':main()

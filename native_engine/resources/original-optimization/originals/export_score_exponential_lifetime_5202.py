"""Export the word-tested coordinated statistics/reuse program; preserve public ports."""
import copy,ctypes,json,os,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from review_resident_cached_regions_3165 import section
from export_internal_KV_3410 import ports
from prepare_layout_only_FP32_ports_3189 import refs
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def main():
    out=M/'score-exponential-lifetime-regions-5202';assert not out.exists();out.mkdir()
    meta=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(meta['helper']['path'])==meta['helper']
    lib=ctypes.CDLL(meta['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int
    lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    tool=read(M/'internal-tile-port-tool-3409/BUILD.json')
    for key in ('source','helper','raw_clone','schema','header'):assert pin(tool[key]['path'])==tool[key]
    rows=[]
    for card,num in ((0,5200),(1,5201)):
        stage=M/f'score-exponential-lifetime-card{card}-{num}'
        result=read(stage/'RESULT.json');execution=read(stage/'EXECUTION.json');contract=read(stage/'CONTRACT.json')['inputs']
        assert result['status']=='SCORE_EXPONENTIAL_LIFETIME_COMPONENT_WORD_PASS;DIAGNOSTIC_ONLY'
        assert execution['observed']['exit_code']==0 and execution['observed']['safety_event']is None and execution['source_runtime_inputs_unchanged']
        for name in ('score_exponential_lifetime_reuse_5195.py','score_exponential_lifetime_builder_5196.py','coordinated_statistics_transport_5120.py','coordinated_statistics_transport_builder_5121.py','coordinated_statistics_reuse_5100.py','coordinated_statistics_builder_5101.py','causal_suffix_transport_4766.py','distributed_KV_cache_3386.py','distributed_KV_internal_3402.py'):
            assert contract['source_files'][str(R/name)]==sha(R/name)
        for index,c in enumerate(result['cases']):
            if c['geometry']['S']!=4096:continue
            assert all(x['bit_exact']and x['finite']for x in c['all_output_F32_words']['reuse'].values())
            spec=c['geometry'];b,h,s,d=(spec[k]for k in ('B','H','S','D'))
            actual=read(stage/f'PROGRAM_{index}_reuse.json')['program']
            assert 'exponential_from_score_cache'in actual['kernels'][1]['cpp_source']
            assert 'suffix_counter'not in actual['kernels'][0]['cpp_source']
            found=[]
            for cache in sorted((stage/'xla-cache').iterdir()):
                data=section(cache)
                if not all(k['cpp_source'].encode()in data for k in actual['kernels']):continue
                image=out/f'H{h}-flat.ttnn'
                if found:assert image.read_bytes()==data;continue
                image.write_bytes(data);assert lib.tt_modular_program_metadata(os.fsencode(image))==0
                doc=json.loads(lib.tt_modular_program_metadata_report());ports(doc,4)
                native,=[x['type']['program']for x in doc['programs'][0]['operations']if x['type_type']=='GenericOp']
                assert [k['source']for k in native['kernels']]==[k['cpp_source']for k in actual['kernels']]
                assert sum(x['total_size']for x in native['cbs'])==sum(x['total_size']for x in actual['cb_configs'])
                metadata=image.with_suffix('.json');save(metadata,doc)
                found.append(dict(image=pin(image),metadata=pin(metadata),cache=pin(cache)))
            assert len(found)==1,(spec,len(found))
            flat=found[0];doc=read(flat['metadata']['path']);abi=ports(doc,4);bridge=[]
            for logical in range(4):
                port=abi['logical_inputs'][logical];ref=doc['programs'][0]['inputs'][port]
                assert ref['desc']['shape']==ref['desc']['local_shape']==[b*h*s,d]
                bridge.append(dict(port=port,logical_port=logical,global_id=ref['global_id'],old_shape=[b*h*s,d],new_shape=[b,h,s,d]))
            proof=out/f'H{h}-bridge.json';save(proof,dict(contract='CONTIGUOUS_FP32_INTERLEAVED_TILE_INPUT_RANK_COLLAPSE_V1',ports=bridge))
            image=out/f'H{h}-full-ports.ttnn'
            subprocess.run([tool['helper']['path'],flat['image']['path'],str(image),tool['schema']['path'],str(proof)],check=True,stdout=subprocess.DEVNULL)
            expected=copy.deepcopy(doc);shapes={x['global_id']:x['new_shape']for x in bridge}
            for ref in refs(expected):
                if ref['global_id']in shapes:ref['desc'].update(shape=shapes[ref['global_id']],local_shape=shapes[ref['global_id']])
            assert lib.tt_modular_program_metadata(os.fsencode(image))==0
            new=json.loads(lib.tt_modular_program_metadata_report())
            assert signed_json(semantics(new))==signed_json(semantics(expected))
            metadata=image.with_suffix('.json');save(metadata,new)
            rows.append(dict(geometry=spec,flat=flat,
                full_ports=dict(image=pin(image),metadata=pin(metadata),ports=ports(new,4),proof=pin(proof)),
                component=pin(stage/'RESULT.json'),execution=pin(stage/'EXECUTION.json'),source_contract=pin(stage/'CONTRACT.json'),
                actual_program=pin(stage/f'PROGRAM_{index}_reuse.json')))
    assert len(rows)==2
    save(out/'RESULT.json',dict(status='EXACT_COMPONENT_SCORE_EXPONENTIAL_LIFETIME_EXPORTED;MODEL_PENDING',cases=rows,
        producer=pin(Path(__file__)),port_tool=tool,final_model_accuracy_or_peak_or_performance_acceptance=False))
    print('COORDINATED_STATISTICS_REUSE_COMPONENTS_EXPORTED',len(rows))

if __name__=='__main__':main()

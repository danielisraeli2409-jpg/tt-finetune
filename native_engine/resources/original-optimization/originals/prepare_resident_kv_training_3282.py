"""Compose actual signed-exact device recurrence into the sealed training DAG."""
import argparse,copy,ctypes,json,os,struct,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from resident_pair_program_linker_3177 import ports
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
from prepare_dq_scale_passthrough_3279 import proof,expected
from resident_kv_training_linker_3281 import link
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
def key(g):
    value=dict(g);value.pop('query_start',None);value['score_scale']=struct.pack('<f',value['score_scale']).hex();return value
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--parent',type=Path,required=True);cli.add_argument('--output',type=Path,required=True);a=cli.parse_args()
    assert a.parent.is_absolute() and a.output.is_absolute() and not a.output.exists()
    run=read(a.parent);assert pin(run['program']['path'])==run['program'];parent=read(run['program']['path'])
    rp=run['whole_query_statistics_review'];assert pin(rp['path'])==rp;old_review=read(rp['path'])
    adjoints={int(k):v for k,v in old_review['changed_adjoints'].items()}
    geometries=[row['geometry'] for row in adjoints.values() if row['phase']=='dkdv'];base=geometries[0]
    assert all(key(g)==key(base) for g in geometries),'NONUNIFORM_KV_RECURRENCE_GEOMETRY'
    export_path=M/'resident-kv-compiled-regions-3280/RESULT.json';export=read(export_path)
    assert export['status']=='ACTUAL_SIGNED_EXACT_RESIDENT_KV_REGIONS_AND_TYPED_FULL_PORTS_EXPORTED'
    for field in ('component','execution','source_contract'):assert pin(export[field]['path'])==export[field]
    component=read(export['component']['path']);execution=read(export['execution']['path'])
    assert execution['observed']['exit_code']==0 and execution['observed']['safety_event'] is None and execution['source_runtime_inputs_unchanged']
    assert all(c['comparisons']['dk']['bit_exact'] and c['comparisons']['dv']['bit_exact'] for c in component['cases'])
    selected=[c for c in export['cases'] if key(c['geometry'])==key(base)];assert len(selected)==1
    selected,=selected;region=selected['full_ports']
    for field in ('image','metadata','proof'):assert pin(region[field]['path'])==region[field]
    doc=read(region['metadata']['path']);resident_ports=ports(doc,9,2)
    modules={r['image']['binary_id']:r for r in parent['modules']};metadata={}
    for bid,module in modules.items():
        for field in ('image','metadata'):assert pin(module[field]['path'])=={k:module[field][k] for k in ('path','sha256')}
        metadata[bid]=read(module['metadata']['path'])
    for spec in adjoints.values():
        if spec['phase']!='dkdv':continue
        desc=copy.deepcopy(spec['new_ports']['logical_descriptors'])
        for i in range(4):desc[i].update(shape=[base[k] for k in ('batch_size','heads','tokens','dimension')],local_shape=[base[k] for k in ('batch_size','heads','tokens','dimension')])
        assert desc==resident_ports['logical_descriptors'],'UNPLANNED_RESIDENT_KV_PORT_CHANGE'
    next_bid=max(modules)+1;resident_module=dict(image=dict(region['image'],binary_id=next_bid),metadata=region['metadata']);next_bid+=1
    a.output.mkdir();tool=read(M/'dq-scale-passthrough-tool-3279/BUILD.json')
    for field in ('source','helper','producer','raw_clone','schema','header'):assert pin(tool[field]['path'])==tool[field]
    extractor=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(extractor['helper']['path'])==extractor['helper']
    lib=ctypes.CDLL(extractor['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    updates={}
    for bid,source in metadata.items():
        try:spec=proof(source,base['score_scale'])
        except (AssertionError,KeyError,ValueError):continue
        image=a.output/f'dq-scale-kv-passthrough-{bid}.ttnn';proof_path=image.with_suffix('.proof.json');save(proof_path,spec)
        subprocess.run([tool['helper']['path'],modules[bid]['image']['path'],str(image),tool['schema']['path'],str(proof_path)],check=True,stdout=subprocess.DEVNULL)
        assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report())
        assert signed_json(semantics(actual))==signed_json(semantics(expected(source,spec))),'UNPLANNED_SCALE_PASSTHROUGH_SOURCE_CHANGE'
        meta=image.with_suffix('.json');save(meta,actual)
        assert len(actual['programs'][0]['inputs'])==3 and len(actual['programs'][0]['outputs'])==3
        updates[bid]=dict(module=dict(image=dict(pin(image),binary_id=next_bid),metadata=pin(meta)),proof=spec,raw_proof=pin(proof_path),original=modules[bid]);next_bid+=1
    assert updates,'LITERAL_ORIGINAL_KV_SCALE_ADD_NOT_FOUND'
    program,graph=link(parent,adjoints,resident_module,resident_ports,updates,metadata)
    save(a.output/'PROGRAM.json',program)
    files=[Path(__file__),R/'resident_kv_training_linker_3281.py',R/'prepare_dq_scale_passthrough_3279.py',R/'resident_query_epoch_kv_3275.py',
        R/'whole_query_statistics_linker_3250.py',R/'compile_variant_completion_liveness_685.py',R/'plan_streamed_owner_retirement_1678.py']
    value=dict(status='RESIDENT_ORDERED_QUERY_KV_HOST_LOWERING_PASS;MODEL_DEVICE_UNTESTED',parent_run=pin(a.parent),program=pin(a.output/'PROGRAM.json'),
        graph_proof=graph,resident_module=resident_module,resident_ports=resident_ports,updates={str(k):v for k,v in updates.items()},
        geometry=base,compiled_regions=pin(export_path),component=export['component'],component_execution=export['execution'],
        source_files={str(p):sha(p) for p in files},raw_tool=tool,no_model_name_dispatch=True,whole_step_HOST_autonomy=False,
        actual_L1_CB_descriptor_bytes_per_core=selected['actual_CB_descriptor_bytes_per_core'],actual_L1_peak='UNKNOWN;descriptor sum is not total L1 peak',
        full_model_numerical_physical_and_clean_performance_acceptance=False)
    save(a.output/'RESIDENT_KV_REVIEW.json',value)
    run.update(program=pin(a.output/'PROGRAM.json'),resident_query_KV_review=pin(a.output/'RESIDENT_KV_REVIEW.json'))
    save(a.output/'RUN.json',run)
    print(value['status'],len(graph['owners']),graph['transformed_scale_add_calls'])
if __name__=='__main__':main()

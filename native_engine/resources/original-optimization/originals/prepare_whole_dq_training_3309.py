"""Reuse actual full-query kernels and literal SDK view/scale/tail subgraphs."""
import argparse,copy,ctypes,json,os,struct,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from resident_pair_program_linker_3177 import ports
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
from literal_root_subgraph_3303 import views,multiply,concat_tail,expected
from whole_dq_training_linker_3308 import link
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
def geometry_key(g):
    value=dict(g)
    for key in ('query_start','query_tokens','reference_query_tokens'):value.pop(key,None)
    value['score_scale']=struct.pack('<f',value['score_scale']).hex();return value
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--parent',type=Path,required=True);cli.add_argument('--output',type=Path,required=True);a=cli.parse_args()
    assert a.parent.is_absolute() and a.output.is_absolute() and not a.output.exists()
    run=read(a.parent);assert pin(run['program']['path'])==run['program'];parent=read(run['program']['path'])
    for key in ('whole_query_statistics_review','resident_query_KV_review'):assert pin(run[key]['path'])==run[key]
    stats_review=read(run['whole_query_statistics_review']['path']);kv_review=read(run['resident_query_KV_review']['path'])
    adjoints={int(k):v for k,v in stats_review['changed_adjoints'].items()};base=next(v['geometry'] for v in adjoints.values() if v['phase']=='dq')
    assert all(geometry_key(v['geometry'])==geometry_key(base) and v['geometry']['query_tokens']==base['query_tokens'] for v in adjoints.values())
    b,h,s,d,q=(base[k] for k in ('batch_size','heads','tokens','dimension','query_tokens'))
    bridge_path=M/'whole-query-contiguous-ports-3223/RESULT.json';bridge=read(bridge_path)
    choices=[v for v in bridge['cases'] if geometry_key(v['geometry'])==geometry_key(base) and v['geometry']['reference_query_tokens']==q and v['geometry']['query_tokens']==s]
    assert len(choices)==1;chosen,=choices;region=chosen['artifacts']['dq']
    for field in ('image','metadata','proof'):assert pin(region[field]['path'])==region[field]
    dq_doc=read(region['metadata']['path']);full_ports=ports(dq_doc,8,1)
    comp=M/'whole-query-reference-context-component-card1-3214';portcomp=M/'contiguous-port-component-card0-3232'
    for directory in (comp,portcomp):
        ex=read(directory/'EXECUTION.json');assert ex['observed']['exit_code']==0 and ex['observed']['safety_event'] is None and ex['source_runtime_inputs_unchanged']
    modules={v['image']['binary_id']:v for v in parent['modules']};metadata={}
    for bid,module in modules.items():
        for key in ('image','metadata'):assert pin(module[key]['path'])=={k:module[key][k] for k in ('path','sha256')}
        metadata[bid]=read(module['metadata']['path'])
    next_bid=max(modules)+1;resident=dict(image=dict(region['image'],binary_id=next_bid),metadata=region['metadata']);next_bid+=1
    tool=read(M/'literal-root-subgraph-tool-3303/BUILD.json')
    for field in ('source','helper','producer','raw_clone','schema','header'):assert pin(tool[field]['path'])==tool[field]
    extractor=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(extractor['helper']['path'])==extractor['helper']
    lib=ctypes.CDLL(extractor['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    a.output.mkdir()
    def extract(bid,spec,label):
        nonlocal next_bid
        image=a.output/(label+'.ttnn');proof=image.with_suffix('.proof.json');save(proof,spec)
        subprocess.run([tool['helper']['path'],modules[bid]['image']['path'],str(image),tool['schema']['path'],str(proof)],check=True,stdout=subprocess.DEVNULL)
        assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report())
        assert signed_json(semantics(actual))==signed_json(semantics(expected(metadata[bid],spec))),'UNPLANNED_RAW_SUBGRAPH_CHANGE'
        meta=image.with_suffix('.json');save(meta,actual)
        module=dict(image=dict(pin(image),binary_id=next_bid),metadata=pin(meta));next_bid+=1
        return dict(module=module,proof=spec,proof_file=pin(proof),original=modules[bid])
    view_rewrites={}
    for bid,doc in metadata.items():
        root=doc['programs'][0]
        if len(root['inputs'])!=3 or len(root['outputs'])!=3 or not root['operations'] or not all(o['type_type']=='ReshapeOp' for o in root['operations']):continue
        if [r['desc']['shape'] for r in root['outputs']]!=[[b,h,q,d],[b,h,s,d],[b,h,s,d]]:continue
        assert [r['desc']['shape'] for r in root['inputs']]==[[b*h*q,d],[b*h*s,d],[b*h*s,d]]
        view_rewrites[bid]=extract(bid,views(doc,[1,2]),f'completed-KV-view-{bid}')
    assert len(view_rewrites)==1,'LITERAL_QUERY_DERIVATIVE_RESHAPE_REQUIRED'
    view_bid=next(iter(view_rewrites));reshape=extract(view_bid,views(metadata[view_bid],[1]),'full-DQ-view')['module']
    update_rows=list(kv_review['updates'].values());assert len(update_rows)==1
    update=update_rows[0];original=update['original'];original_id=original['image']['binary_id'];assert modules[original_id]==original
    spec=multiply(metadata[original_id],base['score_scale']);scale=extract(original_id,spec,'literal-full-DQ-scalar')['module']
    updates={v['module']['image']['binary_id']:v for v in update_rows}
    tails={}
    for bid,doc in metadata.items():
        root=doc['programs'][0]
        if len(root['outputs'])!=3 or root['outputs'][0]['desc']['shape']!=[b,h,s,d]:continue
        try:spec=concat_tail(doc)
        except (AssertionError,KeyError,ValueError):continue
        assert len(spec['ordered_query_input_ports'])==s//q
        tails[bid]=extract(bid,spec,f'literal-post-concat-tail-{bid}')
    assert len(tails)==1,'EXACT_QUERY_CONCAT_AND_GQA_TAIL_REQUIRED'
    statistics=dict(module=stats_review['full_module'],ports=stats_review['full_ports'])
    program,graph=link(parent,adjoints,statistics,resident,full_ports,reshape,scale,view_rewrites,updates,tails,metadata)
    save(a.output/'PROGRAM.json',program)
    files=[Path(__file__),R/'whole_dq_training_linker_3308.py',R/'literal_root_subgraph_3303.py',R/'uniform_reference_query_context_3210.py',
        R/'whole_query_statistics_linker_3250.py',R/'resident_kv_training_linker_3281.py',R/'compile_variant_completion_liveness_685.py',R/'plan_streamed_owner_retirement_1678.py']
    review=dict(status='WHOLE_QUERY_DQ_LITERAL_SDK_TAIL_HOST_PASS;MODEL_DEVICE_UNTESTED',parent_run=pin(a.parent),program=pin(a.output/'PROGRAM.json'),
        graph_proof=graph,resident_DQ=resident,full_ports=full_ports,reshape=reshape,scale=scale,view_rewrites={str(k):v for k,v in view_rewrites.items()},
        updates={str(k):v for k,v in updates.items()},tails={str(k):v for k,v in tails.items()},statistics=statistics,source_files={str(p):sha(p) for p in files},
        compiled_regions=pin(bridge_path),component=pin(comp/'RESULT.json'),component_execution=pin(comp/'EXECUTION.json'),
        port_component=pin(portcomp/'RESULT.json'),port_component_execution=pin(portcomp/'EXECUTION.json'),raw_tool=tool,
        original_query_K_phase_context_and_all_literal_final_cast_GQA_reductions_preserved=True,no_model_name_dispatch=True,
        whole_step_HOST_autonomy=False,full_model_numerical_physical_clean_acceptance=False)
    save(a.output/'WHOLE_DQ_REVIEW.json',review)
    run.update(program=pin(a.output/'PROGRAM.json'),whole_query_DQ_review=pin(a.output/'WHOLE_DQ_REVIEW.json'));save(a.output/'RUN.json',run)
    print(review['status'],len(graph['owners']),graph['removed_chunk_scale_calls'],graph['removed_dead_pure_preparations'])
if __name__=='__main__':main()

"""Lower shared full-statistics ownership using actual compiled module ABIs.

Use semantic geometry and typed graph dependencies, never checkpoint routing.
No reference re-execution, altered arithmetic, model weights or Trace Replay.
"""
import argparse,copy,ctypes,json,os,shutil,struct,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from resident_pair_program_linker_3177 import ports
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
from full_statistics_query_backward_3233 import FullStatisticsQueryBackward
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from resident_current_transport_region_3176 import ResidentStatisticsCorrection
from whole_query_statistics_linker_3240 import link
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
def native(doc):
    root,=doc['programs'];ops=[o['type']for o in root['operations']if o['type_type']=='GenericOp'];assert len(ops)==1;return ops[0]
def geometry_key(g):
    # The sealed _scaled_score emits literal packed-F32 bits, not Python's
    # binary64 value. Still require byte-identical generated kernel sources.
    value=dict(g);value['score_scale']=struct.pack('<f',value['score_scale']).hex();return value
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--parent',type=Path,required=True);cli.add_argument('--output',type=Path,required=True);a=cli.parse_args()
    assert a.parent.is_absolute()and a.output.is_absolute()and not a.output.exists()
    run=read(a.parent);assert pin(run['program']['path'])==run['program'];parent=read(run['program']['path'])
    pairs=read(run['resident_pair_review']['path']);assert pin(run['resident_pair_review']['path'])==run['resident_pair_review'];families=pairs['families']
    modules={r['image']['binary_id']:r for r in parent['modules']};metadata={bid:read(r['metadata']['path'])for bid,r in modules.items()}
    for module in modules.values():
        for k in('image','metadata'):assert pin(module[k]['path'])=={s:module[k][s]for s in('path','sha256')}
    geometries=[r['geometry']for r in families];base=geometries[0];s=base['tokens'];h=base['heads'];b=base['batch_size'];d=base['dimension'];q=base['query_tokens']
    assert all({k:v for k,v in g.items()if k!='query_start'}=={k:v for k,v in base.items()if k!='query_start'}for g in geometries)
    full=dict(base);full.update(query_tokens=s,query_start=0);ctx=UniformReferenceQueryContext(**full,reference_query_tokens=q)
    bridge_path=M/'whole-query-contiguous-ports-3223/RESULT.json';bridge=read(bridge_path)
    selected=[c for c in bridge['cases']if geometry_key(c['geometry'])==geometry_key(vars(ctx))];assert len(selected)==1,'QUALIFIED_TYPED_FULL_QUERY_MODULE_REQUIRED';selected,=selected
    region=selected['artifacts']['statistics_correction'];doc=read(region['metadata']['path']);full_abi=ports(doc,8,4)
    assert [k['source']for k in native(doc)['program']['kernels']]==[k['cpp_source']for k in ResidentStatisticsCorrection(ctx).program()['kernels']]
    region_id=max(modules)+1;assert region_id<1<<63
    full_module=dict(image=dict(region['image'],binary_id=region_id),metadata=region['metadata'])
    a.output.mkdir();changed={};export_path=M/'full-statistics-compiled-regions-3238/RESULT.json';export=read(export_path)
    row_review=read(run['attention_output_rows_review']['path'])
    assert pin(run['attention_output_rows_review']['path'])==run['attention_output_rows_review']
    raw=read(M/'attention-reader-tool-3009/BUILD.json')
    for k in('source','helper','schema','raw_clone','header'):assert pin(raw[k]['path'])==raw[k]
    extractor=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(extractor['helper']['path'])==extractor['helper']
    lib=ctypes.CDLL(extractor['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    for row in row_review['changed']:
        if row['phase']not in('dq','dkdv'):continue
        bid=row['binary_id'];g=QueryChunkGeometry(**row['geometry']);plan=FullStatisticsQueryBackward(g,row['phase']);after=plan.program()
        seeds=[x for x in export['cases']if all(geometry_key(x['geometry'])[k]==geometry_key(vars(g))[k]for k in vars(g)if k!='query_start')]
        assert seeds,'ACTUAL_COMPILED_FULL_STATISTICS_ADJOINT_REQUIRED'
        seed=seeds[0]['artifacts'][row['phase']];source=read(seed['metadata']['path']);actual_op=native(source)
        original=modules[bid];old_abi=ports(metadata[bid],8 if row['phase']=='dq'else 9,1 if row['phase']=='dq'else 2);new_abi=seed['ports']
        expected_desc=copy.deepcopy(old_abi['logical_descriptors'])
        for i in(4,5,6):expected_desc[i].update(shape=[b*h*s,32],local_shape=[b*h*s,32])
        assert expected_desc==new_abi['logical_descriptors'],'NON_STATISTICS_PORT_CHANGED'
        assert native(metadata[bid])['program']['kernels'][1:]==actual_op['program']['kernels'][1:],'NUMERICAL_COMPUTE_OR_WRITER_CONTEXT_CHANGED'
        assert [k['source']for k in actual_op['program']['kernels'][1:]]==[k['cpp_source']for k in after['kernels'][1:]]
        before=actual_op['program']['kernels'][0]['source'];after_reader=after['kernels'][0]['cpp_source'];image=a.output/f'adjoint-{bid}.ttnn'
        expected=copy.deepcopy(source);native(expected)['program']['kernels'][0]['source']=after_reader
        if before==after_reader:shutil.copy2(seed['image']['path'],image)
        else:
            beforepath=a.output/f'{bid}-reader-before.cpp';afterpath=a.output/f'{bid}-reader-after.cpp';beforepath.write_text(before);afterpath.write_text(after_reader)
            subprocess.run([raw['helper']['path'],seed['image']['path'],str(image),raw['schema']['path'],str(beforepath),str(afterpath)],check=True,stdout=subprocess.DEVNULL)
        assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report())
        assert signed_json(semantics(actual))==signed_json(semantics(expected)),'UNPLANNED_NONREADER_METADATA_CHANGE'
        meta=image.with_suffix('.json');save(meta,actual);module=dict(image=dict(pin(image),binary_id=bid),metadata=pin(meta))
        changed[bid]=dict(module=module,original=original,old_ports=old_abi,new_ports=ports(actual,len(old_abi['logical_inputs']),len(old_abi['logical_outputs'])),
            geometry=vars(g),phase=row['phase'],seed=seed,numerical_compute_writer_CB_and_reduction_context_unchanged=True)
    assert changed
    pad=read(M/'tagged-prefix-native-pad-primitives-3073/BUILD.json')
    for k in('helper','source','seed'):assert pin(pad[k]['path'])=={s:pad[k][s]for s in('path','sha256')}
    prefix_policy=parent['experimental_device_prefix_initializers'];prefixes={};next_prefix=max(r['binary_id']for r in prefix_policy['modules'])+1
    for shape in((b*h*s,d),(b*h*s,32)):
        old=[r for r in prefix_policy['modules']if r['dtype']==0 and r['shape']==list(shape)]
        if old:assert len(old)==1;prefixes[shape]=old[0];continue
        image=a.output/f'workspace-zero-pad-{shape[0]}-{shape[1]}.ttnn'
        subprocess.run([pad['helper']['path'],pad['seed']['path'],str(image),str(shape[0]),str(shape[1]),'0'],check=True,stdout=subprocess.DEVNULL)
        prefixes[shape]=dict(binary_id=next_prefix,dtype=0,shape=list(shape),image=pin(image));next_prefix+=1
    linked,proof=link(parent,families,changed,full_module,full_abi,prefixes,metadata)
    save(a.output/'PROGRAM.json',linked)
    paths=[Path(__file__),R/'whole_query_statistics_linker_3240.py',R/'full_statistics_query_backward_3233.py',R/'uniform_reference_query_context_3210.py',
        R/'compile_variant_completion_liveness_685.py',R/'plan_streamed_owner_retirement_1678.py',R/'build_compiler_workspace_runtime_3237.py']
    value=dict(status='WHOLE_QUERY_STATISTICS_TYPED_LOWERING_HOST_PASS;MODEL_DEVICE_UNTESTED',parent_run=pin(a.parent),program=pin(a.output/'PROGRAM.json'),
        graph_proof=proof,changed_adjoints={str(k):v for k,v in changed.items()},full_module=full_module,full_ports=full_abi,prefixes=list(prefixes.values()),
        source_files={str(p):sha(p)for p in paths},raw_reader_tool=raw,pad_emitter=pad,typed_bridge=pin(bridge_path),compiled_adjoints=pin(export_path),
        component=export['component'],component_execution=export['execution'],no_model_name_dispatch=True,
        score_scale_identity='LITERAL_F32_BITS_FROM_SEALED_scaled_score;GENERATED_KERNELS_ALSO_BYTE_IDENTICAL',
        all_original_training_boundary_state_RNG_and_optimizer_contracts_preserved=True,whole_step_HOST_autonomy=False)
    save(a.output/'WHOLE_QUERY_REVIEW.json',value)
    run.update(program=pin(a.output/'PROGRAM.json'),whole_query_statistics_review=pin(a.output/'WHOLE_QUERY_REVIEW.json'),
        compiler_workspace_runtime=pin(M/'compiler-workspace-runtime-3237/BUILD.json'))
    save(a.output/'RUN.json',run)
    print('GENERIC_FULL_QUERY_STATISTICS_TRAINING_CANDIDATE_READY',len(proof['owners']),len(changed),'NO_SPEED_OR_MODEL_ACCEPTANCE')
if __name__=='__main__':main()

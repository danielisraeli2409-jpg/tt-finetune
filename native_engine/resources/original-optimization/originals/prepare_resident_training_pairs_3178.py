"""Generic source/typed-port linker for a real one-program attention region.

Reuse actual compiled ABI seeds and the existing raw-bit-preserving reader
rewriter. Match architecture/geometry and the literal current numerical bodies;
no checkpoint-name routing, invented outputs, or new reference compilation.
"""
import argparse
import copy
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess

from qualify_reporting_followup import save,sha
from prepare_packed_window_candidate_663 import semantics
from prepare_generic_packed_window_701 import signed_json
from resident_pair_program_linker_3177 import ports,link
from resident_current_transport_region_3176 import ResidentStatisticsCorrection
from query_chunk_statistics_only_3019 import StatisticsOnlyQueryChunkForward
from query_reader_invariant_L1_3111 import ReaderTransportBackward
from query_chunk_boolean_mask_cache_3001 import transform as mask_cache
from query_reader_complete_overwrite_3014 import transform as complete_overwrite
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry

R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))


def native(metadata):
    xs=[o for p in metadata['programs']for o in p['operations']if o['type_type']=='GenericOp']
    assert len(xs)==1
    return xs[0]


def validate_native(module,plan):
    for key in('image','metadata'):assert pin(module[key]['path'])=={k:module[key][k]for k in('path','sha256')}
    metadata=read(module['metadata']['path']);op=native(metadata)
    assert [k['source']for k in op['type']['program']['kernels']]==[k['cpp_source']for k in plan['kernels']], 'CURRENT_LITERAL_ATTENTION_SOURCE_DIFFERS'
    return metadata


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--parent',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    assert a.parent.is_absolute()and a.output.is_absolute()and not a.output.exists()
    run=read(a.parent);assert run['schema']=='short_complete_training_profile_v1'
    assert pin(run['program']['path'])==run['program'];program=read(run['program']['path'])
    rowpin=run['attention_output_rows_review'];assert pin(rowpin['path'])==rowpin
    rows=read(rowpin['path'])['changed'];modules={m['image']['binary_id']:m for m in program['modules']}
    geometry_key=lambda g:json.dumps(g,sort_keys=True)
    by_role={(geometry_key(r['geometry']),r['phase']):r for r in rows};assert len(by_role)==len(rows)
    component=M/'resident-statistics-correction-card0-3159'
    result=read(component/'RESULT.json');execution=read(component/'EXECUTION.json')
    assert result['status']=='RESIDENT_STATISTICS_CORRECTION_ALL_ADJOINT_COMPONENT_PASS'
    assert execution['observed']['exit_code']==0 and execution['observed']['safety_event']is None and execution['source_runtime_inputs_unchanged']
    seeds=M/'resident-region-actual-compiled-3165/RESULT.json';seed_review=read(seeds)
    assert seed_review['status']=='ACTUAL_CACHED_ONE_PROGRAM_RESIDENT_STRUCTURE_AND_COMPONENT_WORDS_PASS'
    tool=read(M/'attention-reader-tool-3009/BUILD.json')
    for key in('source','helper','schema','raw_clone','header'):assert pin(tool[key]['path'])==tool[key]
    extractor=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json')
    assert pin(extractor['helper']['path'])==extractor['helper']
    lib=ctypes.CDLL(extractor['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int
    lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    a.output.mkdir();families=[];used=set(modules)
    for row in rows:
        if row['phase']!='forward':continue
        correction=by_role[(geometry_key(row['geometry']),'row_correction')]
        g=QueryChunkGeometry(**row['geometry']);fp=StatisticsOnlyQueryChunkForward(g)
        forward=complete_overwrite(fp,mask_cache(fp,fp.program()))
        backward=ReaderTransportBackward(g,'row_correction').program()
        fm=modules[row['binary_id']];cm=modules[correction['binary_id']]
        fd=validate_native(fm,forward);cd=validate_native(cm,backward)
        fa,ca=ports(fd,6,3),ports(cd,7,1)
        expected_descriptors=fa['logical_descriptors'][:3]+[ca['logical_descriptors'][3]]+fa['logical_descriptors'][3:]+[ca['logical_descriptors'][6]]
        eligible=[]
        for seed in seed_review['cases']:
            c=seed['compiled'];assert pin(c['image']['path'])==c['image']and pin(c['metadata']['path'])==c['metadata']
            doc=read(c['metadata']['path']);rp=ports(doc,8,4)
            if rp['logical_descriptors']==expected_descriptors:eligible.append((seed,doc,rp))
        assert len(eligible)==1,('RESIDENT_ABI_SEED_REQUIRES_COMPILE',vars(g),len(eligible))
        seed,doc,rp=eligible[0];old=native(doc)['type']['program']
        plan=ResidentStatisticsCorrection(g);after,composition=plan.compose()
        assert len(old['kernels'])==3 and [k['source']for k in old['kernels'][1:]]==[k['cpp_source']for k in after['kernels'][1:]],'RESIDENT_NON_READER_SEED_GEOMETRY_DIFFERS'
        assert composition['CB_bytes_per_core']==seed['compiled']['actual_compiled_CB_descriptor_bytes_per_core']
        bid=(1<<62)+len(families);assert bid not in used;used.add(bid)
        image=a.output/f'resident-{bid}.ttnn';before_reader=old['kernels'][0]['source'];after_reader=after['kernels'][0]['cpp_source']
        expected=copy.deepcopy(doc);native(expected)['type']['program']['kernels'][0]['source']=after_reader
        if before_reader==after_reader:shutil.copy2(seed['compiled']['image']['path'],image)
        else:
            before=a.output/f'{bid}-before.cpp';after_path=a.output/f'{bid}-after.cpp'
            before.write_text(before_reader);after_path.write_text(after_reader)
            subprocess.run([tool['helper']['path'],seed['compiled']['image']['path'],str(image),tool['schema']['path'],str(before),str(after_path)],check=True,stdout=subprocess.DEVNULL)
        assert lib.tt_modular_program_metadata(os.fsencode(image))==0
        actual=json.loads(lib.tt_modular_program_metadata_report())
        assert signed_json(semantics(actual))==signed_json(semantics(expected)),'RESIDENT_SEED_NON_READER_RAW_METADATA_CHANGED'
        meta=image.with_suffix('.json');save(meta,actual)
        module=dict(image=dict(pin(image),binary_id=bid),metadata=pin(meta))
        families.append(dict(forward_id=row['binary_id'],correction_id=correction['binary_id'],region_id=bid,
            geometry=vars(g),forward_ports=fa,correction_ports=ca,region_ports=rp,module=module,
            original_forward=fm,original_correction=cm,ABI_seed=seed['compiled'],composition=composition,
            current_parent_numerical_phase_bodies_literal=True,current_forward_reader_optimizations_carried=True,
            only_reader_source_of_compiled_ABI_seed_changed=True))
    linked,proof=link(program,families)
    save(a.output/'PROGRAM.json',linked)
    source_files=[Path(__file__),R/'resident_pair_program_linker_3177.py',R/'resident_current_transport_region_3176.py',R/'resident_CB_source_relocation_3155.py',
        R/'query_chunk_statistics_only_3019.py',R/'query_reader_invariant_L1_3111.py',R/'query_chunk_boolean_mask_cache_3001.py',R/'query_reader_complete_overwrite_3014.py',
        R/'compile_variant_completion_liveness_685.py',R/'compile_modular_loop_liveness_001.py']
    review=dict(status='RESIDENT_PAIR_LITERAL_SOURCE_TYPED_PORT_AND_OWNER_CUT_HOST_PASS;TRAINING_UNTESTED',
        parent_run=pin(a.parent),program=pin(a.output/'PROGRAM.json'),families=families,graph_proof=proof,
        qualified_region_component=pin(component/'RESULT.json'),qualified_component_execution=pin(component/'EXECUTION.json'),compiled_seed_review=pin(seeds),
        source_files={str(p):sha(p)for p in source_files},raw_reader_tool=tool,metadata_extractor=extractor['helper'],
        no_model_or_checkpoint_name_dispatch=True,no_extra_numerical_reference_or_performance_acceptance=True,
        whole_training_step_HOST_autonomy=False)
    save(a.output/'RESIDENT_PAIR_REVIEW.json',review)
    run.update(program=pin(a.output/'PROGRAM.json'),resident_pair_review=pin(a.output/'RESIDENT_PAIR_REVIEW.json'))
    save(a.output/'RUN.json',run)
    print('RESIDENT_TRAINING_PAIRS_READY',len(families),linked['experimental_resident_pairs']['per_block_counts'],'NO_FULL_STEP_ACCEPTANCE')


if __name__=='__main__':main()

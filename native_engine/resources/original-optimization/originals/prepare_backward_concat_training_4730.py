"""Lower exact adjacent backward reuse into explicit ports and lifetimes."""
import copy,ctypes,json,os,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from prepare_generic_packed_window_701 import signed_json
from backward_shared_concat_4725 import refs
from compile_variant_completion_liveness_685 import compile_liveness
from prepare_decoder_retention_4073 import simulate
from check_backward_concat_4726 import pairs
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))


def main():
    censuspath=M/'BACKWARD_SHARED_CONCAT_HOST_4726.json';census=read(censuspath)
    checks_path=M/'BACKWARD_SHARED_CONCAT_CONSUMER_4727.json';checked=read(checks_path)
    assert checked['status'].startswith('READONLY_IMPORTS_AND_DISTINCT_PRECISION_INPUT_GENERATION_NEGATIVES_PASS')
    toolpath=M/'backward-concat-linker-4728/BUILD.json';tool=read(toolpath)
    assert pin(tool['source']['path'])==tool['source']and pin(tool['helper']['path'])==tool['helper']
    meta=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(meta['helper']['path'])==meta['helper']
    lib=ctypes.CDLL(meta['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int
    lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    for n,(spec,check)in enumerate(zip(census['cases'],checked['cases'],strict=True)):
        tag='qwen25'if n==0 else'qwen3';outnum=4731+n;controlnum=4733+n;allocnum=4735+n
        parentcontrol=4700+n;parentalloc=4702+n;seednum=4721+n
        assert spec['model']==check['model']and spec['generation_guard']['all_intervening_writes_disjoint']
        assert check['imported_values_not_written_by_remaining_consumer']
        run=read(spec['prepared']['path']);assert pin(run['program']['path'])==run['program']==spec['program']
        old=read(run['program']['path']);new=copy.deepcopy(old)
        out=M/f'{tag}-shared-backward-concat-plan-{outnum}';assert not out.exists();out.mkdir()
        native={};patches={};links={};reuse=spec['reuse']
        for role,bid in (('producer',179),('consumer',509)):
            module=spec[role];root=read(module['metadata']['path'])['programs'][0]
            for key in ('image','metadata'):assert sha(module[key]['path'])==module[key]['sha256']
            if role=='producer':
                extras=[g for g in reuse['producer_exports']if g not in {r['global_id']for r in root['outputs']}]
                patch=dict(extra_inputs=[],extra_outputs=extras,drop_ops=reuse['producer_drop_ops'],certified_literal_prefix_end=0,certified_generic_prefix_ops=[])
            else:
                patch=dict(extra_inputs=reuse['consumer_imports'],extra_outputs=[],drop_ops=reuse['consumer_drop_ops'],
                           certified_literal_prefix_end=max(reuse['consumer_drop_ops'])+1,
                           certified_generic_prefix_ops=sorted(map(int,reuse['repeated_Generic_ops'])))
            patch.update(contract='ADJACENT_EXACT_BACKWARD_VALUE_REUSE_V1',preserve_output_ports=list(range(len(root['outputs']))),
                         source_value_and_actual_generation_proof=pin(censuspath),readonly_import_proof=pin(checks_path))
            patchpath=out/f'{role}-PATCH.json';save(patchpath,patch);image=out/f'{role}.ttnn'
            linked=subprocess.run([tool['helper']['path'],module['image']['path'],str(image),str(patchpath)],capture_output=True,text=True)
            log=out/f'{role}-link.log';log.write_text(linked.stdout+linked.stderr);assert linked.returncode==0,linked.stderr
            receipt=json.loads(linked.stdout);assert receipt['all_original_bytes_preserved']and receipt['all_kept_operations_and_private_programs_literal']
            assert image.read_bytes()[receipt['original_payload_offset']:]==Path(module['image']['path']).read_bytes()
            assert lib.tt_modular_program_metadata(os.fsencode(image))==0
            doc=json.loads(lib.tt_modular_program_metadata_report());expected=copy.deepcopy(read(module['metadata']['path']))
            eroot=expected['programs'][0];lookup={r['global_id']:r for r in refs(root)}
            eroot['inputs'] += [lookup[g]for g in patch['extra_inputs']]
            eroot['outputs'] += [lookup[g]for g in patch['extra_outputs']]
            dropped=set(patch['drop_ops']);eroot['operations']=[o for i,o in enumerate(root['operations'])if i not in dropped]
            assert signed_json(doc['programs'])==signed_json(expected['programs']),('LITERAL_METADATA_OR_PORT_RELOCATION_MISMATCH',tag,role)
            if role=='consumer':assert signed_json(doc['programs'][0])==signed_json(check['expected_consumer'])
            metadata=out/f'{role}.metadata.json';save(metadata,doc)
            native[bid]=dict(image=dict(pin(image),binary_id=bid),metadata=pin(metadata))
            patches[role]=patch;links[role]=dict(patch=pin(patchpath),receipt=receipt,log=pin(log))
        new['modules']=[native.get(m['image']['binary_id'],m)for m in old['modules']]
        counter=max(old['cell_labels'])+1;bindings=[];added_keep=0
        producer_root=read(spec['producer']['metadata']['path'])['programs'][0]
        oldoutputs=[r['global_id']for r in producer_root['outputs']]
        newoutputs=oldoutputs+patches['producer']['extra_outputs']
        mapping={s['consumer_value']:s['producer_value']for s in reuse['seams']}
        for block,events in new['blocks'].items():
            if not any(e.get('binary_id')==179 for e in events):continue
            for pair in pairs(events):
                pa,cb=(events[pair[k]]for k in ('producer_event','consumer_event'))
                cells={g:cell for g,cell in zip(oldoutputs,pa['outputs'],strict=True)};held=[]
                for gid in patches['producer']['extra_outputs']:
                    cells[gid]=counter;pa['outputs'].append(counter);held.append(counter);counter+=1
                imports=[cells[mapping[g]]for g in patches['consumer']['extra_inputs']]
                cb['inputs'].extend(imports)
                for point in new['owner_completion_retirement']['points']:
                    if point['block']==block and pair['producer_event']<point['before_event']<=pair['consumer_event']:
                        before=set(point['keep_cells']);point['keep_cells']=sorted(before|set(held));added_keep+=len(set(held)-before)
                bindings.append(dict(block=block,**pair,new_held_cells=held,consumer_import_cells=imports))
        new['cell_labels']=sorted(set(old['cell_labels'])|{c for b in bindings for c in b['new_held_cells']})
        new=compile_liveness(new)
        proof=simulate(new,4)
        # No numerical call, epoch, RNG, optimizer or completion event is
        # removed. Only the two explicit interfaces and their keep sets change.
        changed={(b['block'],b[k])for b in bindings for k in ('producer_event','consumer_event')}
        for block in old['blocks']:
            assert len(old['blocks'][block])==len(new['blocks'][block])
            for i,(a,b)in enumerate(zip(old['blocks'][block],new['blocks'][block],strict=True)):
                if(block,i)not in changed:assert a==b
        for key in ('first_bindings','steady_bindings','variant_schedule','final_bindings','first_step_final_bindings','initializers','completion_indices','completion_keep_cells'):
            assert old[key]==new[key],key
        save(out/'PROGRAM.json',new)
        files=[Path(__file__),R/'backward_shared_values_4710.py',R/'backward_shared_concat_4725.py',R/'prepare_backward_concat_probes_4726.py',R/'check_backward_concat_4726.py',R/'check_backward_concat_consumers_4727.py',R/'build_backward_concat_linker_4728.py',
               censuspath,checks_path,toolpath,Path(tool['source']['path']),Path(tool['helper']['path']),R/'decoder_retention_effects_4068.py',R/'modular_shared_value_analysis_002.py',
               R/'compile_variant_completion_liveness_685.py',R/'prepare_decoder_retention_4073.py']
        review=dict(status='EXACT_ADJACENT_BACKWARD_VALUE_REUSE_LOWERED;DEVICE_PENDING',parent=spec['prepared'],source_proposal=pin(censuspath),consumer_checks=pin(checks_path),
                    original_modules={k:spec[k]for k in ('producer','consumer')},candidate_modules=native,links=links,
                    bindings=bindings,additional_owner_keep_entries=added_keep,live_graph_simulation=proof,
                    elided_numeric_operations_per_consumer=reuse['elided_numeric_operations'],
                    retained_typed_upper_bytes_per_layer=spec['retained_typed_upper_bytes'],
                    one_adjacent_layer_pair_live_NOT_all_layers=True,actual_added_DRAM_peak_and_speedup='UNKNOWN',
                    original_retained_numerical_tables_and_private_programs_literal=True,
                    no_new_allocator_alias_readonly_credit_or_completion_fences=True,
                    source_files={str(f):sha(f)for f in files})
        save(out/'BACKWARD_CONCAT_REVIEW.json',review)
        run.update(parent=spec['prepared'],program=pin(out/'PROGRAM.json'),backward_sharing_review=pin(out/'BACKWARD_CONCAT_REVIEW.json'),status=review['status'])
        save(out/'RESULT.json',run)
        source=(R/f'head_tile_training_control_{parentcontrol}.py').read_text()
        substitutions={f'{tag}-direct-head-tile-plan-{4698+n}':out.name,
                       f'head_tile_training_allocator_{parentalloc}.py':f'backward_concat_training_allocator_{allocnum}.py',
                       f'{tag}-raw-token-group-handoff-card'+('0-4573'if n==0 else'1-4574'):f'{tag}-shared-backward-card'+('0-'if n==0 else'1-')+str(seednum),
                       'DIRECT_WHOLE_TILE_HEAD_TRANSPORT_IN_UNCHANGED_AUTONOMOUS_RAW_TOKEN4;NO_FINAL_ACCEPTANCE':'ADJACENT_EXACT_BACKWARD_VALUE_REUSE_IN_AUTONOMOUS_RAW_TOKEN4;FINAL_ACCEPTANCE_PENDING'}
        for a,b in substitutions.items():assert a in source,a;source=source.replace(a,b)
        marker=" v['source_files'].update({str(p):base.sha(p)for p in paths})";assert source.count(marker)==1
        source=source.replace(marker," share=prepared['backward_sharing_review'];assert base.pin(share['path'])==share;paths.append(Path(share['path']))\n for p,h in base.read(share['path'])['source_files'].items():assert base.sha(p)==h;paths.append(Path(p))\n for change in base.read(share['path'])['candidate_modules'].values():\n  for key in ('image','metadata'):\n   p=change[key];assert base.sha(p['path'])==p['sha256'];paths.append(Path(p['path']))\n"+marker)
        controller=R/f'backward_concat_training_control_{controlnum}.py';assert not controller.exists();compile(source,str(controller),'exec');controller.write_text(source)
        source=(R/f'head_tile_training_allocator_{parentalloc}.py').read_text().replace(f'head_tile_training_control_{parentcontrol}',f'backward_concat_training_control_{controlnum}')
        allocator=R/f'backward_concat_training_allocator_{allocnum}.py';assert not allocator.exists();compile(source,str(allocator),'exec');allocator.write_text(source)
        print('ADJACENT_BACKWARD_PLAN_READY',tag,len(bindings),'pairs',review['elided_numeric_operations_per_consumer'])


if __name__=='__main__':main()

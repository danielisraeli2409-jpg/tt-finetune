"""Bind the tested guarded KV module to the current autonomous training plan."""
import copy,json
from pathlib import Path
from qualify_reporting_followup import save,sha
from export_guarded_KV_prefix_4806 import ports
from resident_pair_program_linker_3177 import ports as original_ports
from resident_two_key_query_packet_4091 import TwoKeyQueryPacketKV
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from compile_variant_completion_liveness_685 import compile_liveness
from prepare_decoder_retention_4073 import simulate
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def main():
    export_path=M/'guarded-KV-prefix-regions-4806/RESULT.json';export=read(export_path)
    assert export['status']=='EXACT_COMPONENT_GUARDED_KV_PRIVATE_ABI_EXPORTED;FULL_MODEL_PENDING'
    for n,tag in enumerate(('qwen25','qwen3')):
        parent=M/f'{tag}-causal-suffix-plan-{4774+n}/RESULT.json'
        prepared=read(parent);assert pin(prepared['program']['path'])==prepared['program']
        original=read(prepared['program']['path']);p=copy.deepcopy(original);bid=2**62+33
        old,=[m for m in p['modules']if m['image']['binary_id']==bid]
        for key in ('image','metadata'):assert sha(old[key]['path'])==old[key]['sha256']
        doc=read(old['metadata']['path']);oldabi=original_ports(doc,9,2);shape=oldabi['logical_descriptors'][0]['shape']
        matches=[row for row in export['cases']if [row['geometry'][k]for k in ('batch_size','heads','tokens','dimension')]==shape]
        assert len(matches)==1;row=matches[0]
        for key in ('image','metadata','proof'):assert pin(row['full_ports'][key]['path'])==row['full_ports'][key]
        for key in ('component','execution','source_contract','actual_program','actual_guard_decisions'):assert pin(row[key]['path'])==row[key]
        g=QueryChunkGeometry(**row['geometry']);expected=TwoKeyQueryPacketKV(g,'dkdv').program()
        native,=[o['type']['program']for o in doc['programs'][0]['operations']if o['type_type']=='GenericOp']
        assert [k['source']for k in native['kernels']]==[k['cpp_source']for k in expected['kernels']]
        newdoc=read(row['full_ports']['metadata']['path']);newabi=ports(newdoc)
        assert oldabi['logical_descriptors']==newabi['logical_descriptors']
        candidate=dict(image=dict(row['full_ports']['image'],binary_id=bid),metadata=row['full_ports']['metadata'])
        changes=[]
        for block,events in p['blocks'].items():
            for index,e in enumerate(events):
                if e.get('binary_id')!=bid:continue
                assert e['kind']=='submit';before=copy.deepcopy(e)
                logical=[e['inputs'][at]for at in oldabi['logical_inputs']]
                inputs=[None]*9;outputs=[None]*2
                for cell,at in zip(logical,newabi['logical_inputs'],strict=True):inputs[at]=cell
                for j,at in enumerate(newabi['logical_outputs']):outputs[at]=e['outputs'][oldabi['logical_outputs'][j]]
                assert None not in inputs+outputs and sorted(inputs)==sorted(e['inputs'])and sorted(outputs)==sorted(e['outputs'])
                e.update(inputs=inputs,outputs=outputs);changes.append(dict(block=block,event=index,original=before,candidate=copy.deepcopy(e)))
        assert changes
        p['modules']=[candidate if m['image']['binary_id']==bid else m for m in p['modules']]
        assert compile_liveness(p)==p
        simulations=[simulate(p,count)for count in (4,8)]
        restored=copy.deepcopy(p);restored['modules']=original['modules']
        for change in changes:restored['blocks'][change['block']][change['event']]=change['original']
        assert restored==original
        out=M/f'{tag}-guarded-KV-prefix-plan-{4808+n}';assert not out.exists();out.mkdir()
        files=[Path(__file__),R/'guarded_causal_KV_prefix_4799.py',R/'guarded_KV_prefix_builder_4800.py',
            R/'check_guarded_KV_prefix_4801.py',R/'export_guarded_KV_prefix_4806.py',R/'resident_two_key_query_packet_4091.py',
            R/'resident_query_epoch_kv_3275.py',R/'peer_L1_explicit_source_3391.py',R/'noc_topology_probe_3370.py',
            M/'noc-topology-card0-3373/RESULT.json',M/'noc-topology-card1-3382/RESULT.json',M/'GUARDED_CAUSAL_KV_PREFIX_HOST_4801.json']
        review=dict(status='SOURCE_IDENTIFIED_GUARDED_KV_PREFIX_PRIVATE_ABI_BOUND;FULL_MODEL_PENDING',parent=pin(parent),
            original=old,candidate=candidate,geometry=vars(g),component=row,compiled_regions=pin(export_path),
            external_graph_changes=changes,live_graph_simulations=simulations,
            original_external_state_RNG_optimizer_completions_and_cells_retained=True,
            new_allocator_alias_or_readonly_permission=False,
            extra_private_DRAM_bytes_per_invocation=4096,extra_CB_bytes_per_core=8192,
            per_invocation_guard_never_reuses_another_generation_or_HOST_decision=True,
            original_every_query_epoch_scale_FP32_PACK_Add_and_bank_parity_retained=True,
            generic_applicability='CAUSAL_BOOLEAN_NEG_INF_FULLY_MASKED_LEADING_QUERY_EPOCHS;RUNTIME_BOUNDS_OF_ACTUAL_CONSUMED_VALUES;FAILED_GUARD_USES_LITERAL_ORIGINAL_MATH',
            actual_full_model_guard_counts='UNKNOWN;ONLY_COMPONENT_DIRECTORY_OBSERVED',
            total_DEVICE_peak_and_independent_full_state_and_clean_performance_acceptance='PENDING',
            source_files={str(path):sha(path)for path in files})
        save(out/'GUARDED_KV_REVIEW.json',review);save(out/'PROGRAM.json',p)
        prepared.update(parent=pin(parent),program=pin(out/'PROGRAM.json'),guarded_KV_prefix_review=pin(out/'GUARDED_KV_REVIEW.json'),status=review['status'])
        save(out/'RESULT.json',prepared)
        src=(R/f'causal_suffix_training_control_{4776+n}.py').read_text()
        replacements={f'{tag}-causal-suffix-plan-{4774+n}':out.name,
            f'causal_suffix_training_allocator_{4778+n}.py':f'guarded_KV_training_allocator_{4812+n}.py',
            f'{tag}-backward-concat-card{n}-{4737+n}':f'{tag}-causal-suffix-card{n}-{4780+n}',
            'DEVICE_LOCAL_FINITE_CAUSAL_SUFFIX_TRANSPORT_IN_AUTONOMOUS_RAW_TOKEN4;FINAL_ACCEPTANCE_PENDING':
            'DEVICE_GUARDED_CAUSAL_KV_PREFIX_IN_AUTONOMOUS_RAW_TOKEN4;FINAL_ACCEPTANCE_PENDING'}
        for a,b in replacements.items():assert a in src,a;src=src.replace(a,b)
        marker=" v['source_files'].update({str(p):base.sha(p)for p in paths})";assert src.count(marker)==1
        extra=" kv_guard=prepared['guarded_KV_prefix_review'];assert base.pin(kv_guard['path'])==kv_guard;paths.append(Path(kv_guard['path']))\n for p,h in base.read(kv_guard['path'])['source_files'].items():assert base.sha(p)==h;paths.append(Path(p))\n for key in ('image','metadata'):\n  p=base.read(kv_guard['path'])['candidate'][key];assert base.sha(p['path'])==p['sha256'];paths.append(Path(p['path']))\n for key in ('component','execution','source_contract','actual_program','actual_guard_decisions'):\n  p=base.read(kv_guard['path'])['component'][key];assert base.pin(p['path'])==p;paths.append(Path(p['path']))\n"
        src=src.replace(marker,extra+marker)
        control=R/f'guarded_KV_training_control_{4810+n}.py';assert not control.exists();compile(src,str(control),'exec');control.write_text(src)
        src=(R/f'causal_suffix_training_allocator_{4778+n}.py').read_text().replace(f'causal_suffix_training_control_{4776+n}',f'guarded_KV_training_control_{4810+n}')
        allocator=R/f'guarded_KV_training_allocator_{4812+n}.py';assert not allocator.exists();compile(src,str(allocator),'exec');allocator.write_text(src)
        print('GUARDED_KV_AUTONOMOUS4_PLAN_READY',tag,len(changes),'external calls unchanged')
if __name__=='__main__':main()

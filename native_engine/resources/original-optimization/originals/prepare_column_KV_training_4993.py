"""Replace one current KV module; preserve every external autonomous state edge."""
import copy,json
from pathlib import Path
from qualify_reporting_followup import save,sha
from export_guarded_KV_prefix_4806 import ports
from guarded_causal_KV_prefix_4799 import GuardedCausalKVPrefix
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from compile_variant_completion_liveness_685 import compile_liveness
from prepare_decoder_retention_4073 import simulate
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))


def main():
    exported=M/'column-KV-regions-4992/RESULT.json';ex=read(exported)
    assert ex['status']=='EXACT_COMPONENT_COLUMN_KV_PRIVATE_ABI_EXPORTED;FULL_MODEL_PENDING'
    for card,tag in enumerate(('qwen25','qwen3')):
        parent=M/f'{tag}-broad-row-plan-{4926+card}/RESULT.json';prepared=read(parent)
        assert pin(prepared['program']['path'])==prepared['program']
        original=read(prepared['program']['path']);p=copy.deepcopy(original);bid=2**62+33
        old,=[v for v in p['modules']if v['image']['binary_id']==bid]
        for key in ('image','metadata'):assert sha(old[key]['path'])==old[key]['sha256']
        doc=read(old['metadata']['path']);oldabi=ports(doc);shape=oldabi['logical_descriptors'][0]['shape']
        row,=[v for v in ex['cases']if [v['geometry'][k]for k in ('batch_size','heads','tokens','dimension')]==shape]
        for key in ('image','metadata','proof'):assert pin(row['full_ports'][key]['path'])==row['full_ports'][key]
        g=QueryChunkGeometry(**row['geometry']);expected=GuardedCausalKVPrefix(g,'dkdv').program()
        native,=[o['type']['program']for o in doc['programs'][0]['operations']if o['type_type']=='GenericOp']
        assert [k['source']for k in native['kernels']]==[k['cpp_source']for k in expected['kernels']]
        newdoc=read(row['full_ports']['metadata']['path']);newabi=ports(newdoc)
        assert oldabi['logical_descriptors']==newabi['logical_descriptors']
        newnative,=[o['type']['program']for o in newdoc['programs'][0]['operations']if o['type_type']=='GenericOp']
        for k in ('cbs','semaphores'):
            assert newnative[k]==native[k],k
        candidate=dict(image=dict(row['full_ports']['image'],binary_id=bid),metadata=row['full_ports']['metadata'])
        changes=[]
        for block,events in p['blocks'].items():
            for index,e in enumerate(events):
                if e.get('binary_id')!=bid:continue
                before=copy.deepcopy(e);assert e['kind']=='submit'
                logical=[e['inputs'][at]for at in oldabi['logical_inputs']]
                inputs=[None]*9;outputs=[None]*2
                for cell,at in zip(logical,newabi['logical_inputs'],strict=True):inputs[at]=cell
                for j,at in enumerate(newabi['logical_outputs']):outputs[at]=e['outputs'][oldabi['logical_outputs'][j]]
                assert None not in inputs+outputs and sorted(inputs)==sorted(e['inputs']) and sorted(outputs)==sorted(e['outputs'])
                e.update(inputs=inputs,outputs=outputs);changes.append(dict(block=block,event=index,original=before,candidate=copy.deepcopy(e)))
        assert changes;p['modules']=[candidate if m['image']['binary_id']==bid else m for m in p['modules']]
        assert compile_liveness(p)==p
        simulations=[simulate(p,count)for count in (4,24)]
        restored=copy.deepcopy(p);restored['modules']=original['modules']
        for change in changes:restored['blocks'][change['block']][change['event']]=change['original']
        assert restored==original
        out=M/f'{tag}-column-KV-plan-{4994+card}';out.mkdir()
        files=[Path(__file__),R/'column_packet_KV_4986.py',R/'collapsed_causal_KV_prefix_4978.py',R/'guarded_KV_prefix_builder_4800.py',
               R/'prepare_collapsed_KV_4980.py',R/'prepare_column_KV_4987.py',R/'export_column_KV_4992.py',R/'prepare_column_KV_export_4992.py',
               R/'guarded_causal_KV_prefix_4799.py',R/'resident_two_key_query_packet_4091.py',R/'resident_query_epoch_kv_3275.py',
               M/'COLLAPSED_CAUSAL_KV_HOST_4980.json',M/'COLUMN_KV_HOST_4987.json']
        review=dict(status='CURRENT_KV_PREFIX_AND_INDEPENDENT_COLUMN_MODULE_BOUND;FULL_MODEL_PENDING',parent=pin(parent),
            original=old,candidate=candidate,component=row,compiled_regions=pin(exported),graph_changes=changes,live_graph_simulations=simulations,
            original_state_RNG_optimizer_completion_retention_and_external_cells_unchanged=True,
            current_guard_and_literal_active_K_phase_reductions_preserved=True,
            redundant_leading_positive_zero_identity_transitions_elided=True,extra_L1_or_DRAM=0,
            no_new_allocator_alias_or_readonly_permission=True,full_training_and_final_acceptance=False,
            source_files={str(f):sha(f)for f in files})
        save(out/'COLUMN_KV_REVIEW.json',review);save(out/'PROGRAM.json',p)
        prepared.update(parent=pin(parent),program=pin(out/'PROGRAM.json'),column_KV_review=pin(out/'COLUMN_KV_REVIEW.json'),status=review['status'])
        save(out/'RESULT.json',prepared)
        oldcontrol=R/f'broad_row_training_control_{4926+card}.py';oldalloc=R/f'broad_row_training_allocator_{4928+card}.py'
        newcontrol=R/f'column_KV_training_control_{4994+card}.py';newalloc=R/f'column_KV_training_allocator_{4996+card}.py'
        source=oldcontrol.read_text().replace(f'{tag}-broad-row-plan-{4926+card}',out.name).replace(oldalloc.name,newalloc.name)
        seed=f'{tag}-broad-row-training-card{card}-{4930+card}'
        oldseed=f'{tag}-column-DQ-training-card{card}-{4912+card}'
        assert oldseed in source;source=source.replace(oldseed,seed)
        marker=" v['source_files'].update({str(p):base.sha(p)for p in paths})";assert source.count(marker)==1
        extra=" kv=prepared['column_KV_review'];assert base.pin(kv['path'])==kv;paths.append(Path(kv['path']))\n for path,h in base.read(kv['path'])['source_files'].items():assert base.sha(path)==h;paths.append(Path(path))\n for key in ('image','metadata'):\n  pp=base.read(kv['path'])['candidate'][key];assert base.sha(pp['path'])==pp['sha256'];paths.append(Path(pp['path']))\n for key in ('component','execution','source_contract','actual_program','actual_guard_decisions'):\n  pp=base.read(kv['path'])['component'][key];assert base.pin(pp['path'])==pp;paths.append(Path(pp['path']))\n v['experimental_column_KV']=dict(review=kv,final_acceptance=False)\n"
        source=source.replace(marker,extra+marker).replace('REUSED_RESIDENT_ROW_SCHEDULES_IN_CURRENT_AUTONOMOUS4;FINAL_ACCEPTANCE_PENDING','KV_PREFIX_AND_COLUMN_PACKET_IN_CURRENT_AUTONOMOUS4;FINAL_ACCEPTANCE_PENDING')
        compile(source,str(newcontrol),'exec')
        with newcontrol.open('x')as f:f.write(source)
        source=oldalloc.read_text().replace(oldcontrol.stem,newcontrol.stem);compile(source,str(newalloc),'exec')
        with newalloc.open('x')as f:f.write(source)
        print('COLUMN_KV_AUTONOMOUS4_READY',tag,len(changes),newcontrol)


if __name__=='__main__':main()

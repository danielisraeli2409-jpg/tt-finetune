"""Bind a tested statistics transport module to the unchanged autonomous plan."""
import copy,json
from pathlib import Path
from qualify_reporting_followup import save,sha
from export_internal_KV_3410 import ports
from resident_current_transport_region_3176 import ResidentStatisticsCorrection
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from distributed_KV_cache_3386 import transform
from compile_variant_completion_liveness_685 import compile_liveness
from prepare_decoder_retention_4073 import simulate
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def main():
    export_path=M/'causal-suffix-transport-regions-4772/RESULT.json';export=read(export_path)
    assert export['status']=='EXACT_COMPONENT_LOCAL_CAUSAL_SUFFIX_TRANSPORT_EXPORTED;MODEL_PENDING'
    for n,tag in enumerate(('qwen25','qwen3')):
        parent=M/f'{tag}-shared-backward-concat-plan-{4731+n}/RESULT.json'
        prepared=read(parent);assert pin(prepared['program']['path'])==prepared['program']
        original=read(prepared['program']['path']);p=copy.deepcopy(original)
        bid=2**62+32
        old,=[m for m in p['modules']if m['image']['binary_id']==bid]
        for key in ('image','metadata'):assert sha(old[key]['path'])==old[key]['sha256']
        doc=read(old['metadata']['path']);oldabi=ports(doc,4)
        shape=oldabi['logical_descriptors'][0]['shape']
        matches=[row for row in export['cases']if [row['geometry'][k]for k in ('B','H','S','D')]==shape]
        assert len(matches)==1;row=matches[0];spec=row['geometry']
        for key in ('image','metadata','proof'):assert pin(row['full_ports'][key]['path'])==row['full_ports'][key]
        for key in ('component','execution','source_contract','actual_program'):assert pin(row[key]['path'])==row[key]
        g=UniformReferenceQueryContext(*shape,reference_query_tokens=128,query_tokens=shape[2],score_scale=shape[3]**-.5,window=spec['window']or None)
        expected,_=transform(ResidentStatisticsCorrection(g).program(),g,spec['KV'],role='statistics_correction')
        native,=[o['type']['program']for o in doc['programs'][0]['operations']if o['type_type']=='GenericOp']
        assert [k['source']for k in native['kernels']]==[k['cpp_source']for k in expected['kernels']]
        newdoc=read(row['full_ports']['metadata']['path']);newabi=ports(newdoc,4)
        assert oldabi['logical_descriptors']==newabi['logical_descriptors']
        candidate=dict(image=dict(row['full_ports']['image'],binary_id=bid),metadata=row['full_ports']['metadata'])
        changes=[]
        for block,events in p['blocks'].items():
            for index,e in enumerate(events):
                if e.get('binary_id')!=bid:continue
                assert e['kind']=='submit';before=copy.deepcopy(e)
                logical=[e['inputs'][at]for at in oldabi['logical_inputs']]
                inputs=[None]*8;outputs=[None]*4
                for cell,at in zip(logical,newabi['logical_inputs'],strict=True):inputs[at]=cell
                for j,at in enumerate(newabi['logical_outputs']):outputs[at]=e['outputs'][oldabi['logical_outputs'][j]]
                assert None not in inputs+outputs
                assert sorted(inputs)==sorted(e['inputs'])and sorted(outputs)==sorted(e['outputs'])
                e.update(inputs=inputs,outputs=outputs)
                changes.append(dict(block=block,event=index,original=before,candidate=copy.deepcopy(e)))
        assert changes
        p['modules']=[candidate if m['image']['binary_id']==bid else m for m in p['modules']]
        assert compile_liveness(p)==p
        simulations=[simulate(p,count)for count in (4,8)]
        # Only the source-qualified module image and ABI order may differ.
        restored=copy.deepcopy(p);restored['modules']=original['modules']
        for change in changes:restored['blocks'][change['block']][change['event']]=change['original']
        assert restored==original
        out=M/f'{tag}-causal-suffix-plan-{4774+n}';assert not out.exists();out.mkdir()
        files=[Path(__file__),R/'causal_statistics_suffix_4756.py',R/'check_causal_statistics_suffix_4757.py',
            R/'causal_suffix_transport_4766.py',R/'check_causal_suffix_transport_4767.py',R/'export_causal_suffix_transport_4772.py',
            R/'distributed_KV_cache_3386.py',R/'distributed_KV_internal_3402.py',
            M/'CAUSAL_STATISTICS_SUFFIX_HOST_4757.json',M/'CAUSAL_SUFFIX_TRANSPORT_HOST_4767.json']
        review=dict(status='SOURCE_IDENTIFIED_DEVICE_LOCAL_CAUSAL_SUFFIX_BOUND;FULL_MODEL_PENDING',parent=pin(parent),
            original=old,candidate=candidate,geometry=vars(g),component=row,compiled_regions=pin(export_path),
            external_graph_changes=changes,live_graph_simulations=simulations,
            all_original_external_state_RNG_optimizer_completion_events_and_cells_retained=True,
            no_new_external_workspace_or_allocator_permission=True,
            generic_applicability='BOOLEAN_WHERE_NEGATIVE_INFINITY_CAUSAL_SUFFIX;RUNTIME_FINITE_MAXIMA;ORIGINAL_K_PHASES_AND_EVEN_ACCUMULATOR_PARITY',
            extra_CB_allocations_or_global_barriers=0,
            total_DEVICE_peak_and_independent_full_state_and_clean_performance_acceptance='PENDING',
            source_files={str(path):sha(path)for path in files})
        save(out/'CAUSAL_SUFFIX_REVIEW.json',review);save(out/'PROGRAM.json',p)
        prepared.update(parent=pin(parent),program=pin(out/'PROGRAM.json'),causal_suffix_review=pin(out/'CAUSAL_SUFFIX_REVIEW.json'),status=review['status'])
        save(out/'RESULT.json',prepared)
        src=(R/f'backward_concat_training_control_{4733+n}.py').read_text()
        replacements={f'{tag}-shared-backward-concat-plan-{4731+n}':out.name,
            f'backward_concat_training_allocator_{4735+n}.py':f'causal_suffix_training_allocator_{4778+n}.py',
            f'{tag}-shared-backward-card{n}-{4721+n}':f'{tag}-backward-concat-card{n}-{4737+n}',
            'ADJACENT_EXACT_BACKWARD_VALUE_REUSE_IN_AUTONOMOUS_RAW_TOKEN4;FINAL_ACCEPTANCE_PENDING':
            'DEVICE_LOCAL_FINITE_CAUSAL_SUFFIX_TRANSPORT_IN_AUTONOMOUS_RAW_TOKEN4;FINAL_ACCEPTANCE_PENDING'}
        for a,b in replacements.items():assert a in src,a;src=src.replace(a,b)
        marker=" v['source_files'].update({str(p):base.sha(p)for p in paths})";assert src.count(marker)==1
        extra=" suffix=prepared['causal_suffix_review'];assert base.pin(suffix['path'])==suffix;paths.append(Path(suffix['path']))\n for p,h in base.read(suffix['path'])['source_files'].items():assert base.sha(p)==h;paths.append(Path(p))\n for key in ('image','metadata'):\n  p=base.read(suffix['path'])['candidate'][key];assert base.sha(p['path'])==p['sha256'];paths.append(Path(p['path']))\n for key in ('component','execution','source_contract','actual_program'):\n  p=base.read(suffix['path'])['component'][key];assert base.pin(p['path'])==p;paths.append(Path(p['path']))\n"
        src=src.replace(marker,extra+marker)
        control=R/f'causal_suffix_training_control_{4776+n}.py';assert not control.exists();compile(src,str(control),'exec');control.write_text(src)
        src=(R/f'backward_concat_training_allocator_{4735+n}.py').read_text().replace(f'backward_concat_training_control_{4733+n}',f'causal_suffix_training_control_{4776+n}')
        allocator=R/f'causal_suffix_training_allocator_{4778+n}.py';assert not allocator.exists();compile(src,str(allocator),'exec');allocator.write_text(src)
        print('CAUSAL_SUFFIX_AUTONOMOUS4_PLAN_READY',tag,len(changes),'unchanged external calls')

if __name__=='__main__':main()

"""Replace only the cached dQ image in the current retained training graph."""
import copy,json
from pathlib import Path
from qualify_reporting_followup import save,sha
from export_internal_KV_3410 import ports
from uniform_reference_query_context_3210 import UniformReferenceQueryContext
from query_packet_DQ_4509 import QueryPacketDQ
from distributed_KV_cache_3386 import transform
from compile_variant_completion_liveness_685 import compile_liveness
from prepare_decoder_retention_4073 import simulate
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def main():
    export_path=M/'column-DQ-regions-4906/RESULT.json';export=read(export_path)
    assert export['status']=='EXACT_COMPONENT_COLUMN_DQ_EXPORTED;FULL_MODEL_PENDING'
    specs=(('qwen25','contiguous-resource-retention-4887/qwen25',4888,4890,'qwen25-contiguous-retention-card0-4892'),
           ('qwen3','resource-selected-retention-4853/qwen3',4872,4874,'qwen3-sdk-aligned-retention-card1-4876'))
    for n,(tag,parent_name,old_control,old_alloc,seed)in enumerate(specs):
        parent=M/parent_name/'RESULT.json';prepared=read(parent);assert pin(prepared['program']['path'])==prepared['program']
        original=read(prepared['program']['path']);p=copy.deepcopy(original);bid=2**62+35
        old,=[v for v in p['modules']if v['image']['binary_id']==bid]
        for key in ('image','metadata'):assert sha(old[key]['path'])==old[key]['sha256']
        doc=read(old['metadata']['path']);oldabi=ports(doc,1);shape=oldabi['logical_descriptors'][0]['shape']
        row,=[v for v in export['cases']if [v['geometry'][k]for k in ('batch_size','heads','tokens','dimension')]==shape]
        for key in ('image','metadata','proof'):assert pin(row['full_ports'][key]['path'])==row['full_ports'][key]
        g=UniformReferenceQueryContext(**row['geometry']);expected,_=transform(QueryPacketDQ(g,'dq').program(),g,row['KVheads'],role='dq')
        native,=[o['type']['program']for o in doc['programs'][0]['operations']if o['type_type']=='GenericOp']
        assert [v['source']for v in native['kernels']]==[v['cpp_source']for v in expected['kernels']]
        newabi=ports(read(row['full_ports']['metadata']['path']),1)
        assert oldabi['logical_descriptors']==newabi['logical_descriptors']
        candidate=dict(image=dict(row['full_ports']['image'],binary_id=bid),metadata=row['full_ports']['metadata'])
        changes=[]
        for block,events in p['blocks'].items():
            for index,event in enumerate(events):
                if event.get('binary_id')!=bid:continue
                before=copy.deepcopy(event);assert event['kind']=='submit'
                logical=[event['inputs'][at]for at in oldabi['logical_inputs']]
                ins=[None]*8;outs=[None]
                for cell,at in zip(logical,newabi['logical_inputs'],strict=True):ins[at]=cell
                outs[newabi['logical_outputs'][0]]=event['outputs'][oldabi['logical_outputs'][0]]
                assert None not in ins+outs and sorted(ins)==sorted(event['inputs'])and outs==event['outputs']
                event.update(inputs=ins,outputs=outs);changes.append(dict(block=block,event=index,original=before,candidate=copy.deepcopy(event)))
        assert changes;p['modules']=[candidate if v['image']['binary_id']==bid else v for v in p['modules']]
        assert compile_liveness(p)==p
        simulations=[simulate(p,count)for count in (4,24)]
        restored=copy.deepcopy(p);restored['modules']=original['modules']
        for change in changes:restored['blocks'][change['block']][change['event']]=change['original']
        assert restored==original
        out=M/f'{tag}-column-DQ-plan-{4908+n}';assert not out.exists();out.mkdir()
        files=[Path(__file__),R/'export_column_DQ_4906.py',R/'causal_DQ_zero_exponential_4894.py',R/'column_packet_DQ_4900.py',
            R/'prepare_column_DQ_4901.py',R/'query_packet_DQ_4509.py',R/'distributed_KV_cache_3386.py',R/'distributed_KV_internal_3402.py',
            M/'CAUSAL_DQ_HOST_4895.json',M/'COLUMN_DQ_HOST_4901.json']
        review=dict(status='SOURCE_IDENTIFIED_COLUMN_DQ_BOUND_WITH_ALL_EXTERNAL_STATE_EDGES;FULL_MODEL_PENDING',
            parent=pin(parent),original=old,candidate=candidate,geometry=vars(g),component=row,compiled_regions=pin(export_path),
            graph_changes=changes,live_graph_simulations=simulations,
            original_state_RNG_optimizer_completion_and_retention_edges_unchanged=True,
            same_allocation_CB_and_internal_directory_extents=True,
            source_files={str(f):sha(f)for f in files},full_training_or_final_accuracy_or_clean_performance=False)
        save(out/'COLUMN_DQ_REVIEW.json',review);save(out/'PROGRAM.json',p)
        prepared.update(parent=pin(parent),program=pin(out/'PROGRAM.json'),column_DQ_review=pin(out/'COLUMN_DQ_REVIEW.json'),status=review['status'])
        save(out/'RESULT.json',prepared)
        old_name=('contiguous_retention_control_'if n==0 else'sdk_aligned_retention_control_')+str(old_control)+'.py'
        source=(R/old_name).read_text()
        newcontrol=R/f'column_DQ_training_control_{4908+n}.py';newalloc=R/f'column_DQ_training_allocator_{4910+n}.py'
        source=source.replace(parent_name+'/RESULT.json',out.name+'/RESULT.json')
        old_allocator=('contiguous_retention_allocator_'if n==0 else'sdk_aligned_retention_allocator_')+str(old_alloc)+'.py'
        assert old_allocator in source;source=source.replace(old_allocator,newalloc.name)
        old_seed=('qwen25-owned-memory-baseline-card0-4846'if n==0 else'qwen3-memory-repeat-card1-4861')
        assert old_seed in source;source=source.replace(old_seed,seed)
        marker=" v['source_files'].update({str(p):base.sha(p)for p in paths})";assert source.count(marker)==1
        extra=" column=prepared['column_DQ_review'];assert base.pin(column['path'])==column;paths.append(Path(column['path']))\n for p,h in base.read(column['path'])['source_files'].items():assert base.sha(p)==h;paths.append(Path(p))\n for key in ('image','metadata'):\n  p=base.read(column['path'])['candidate'][key];assert base.sha(p['path'])==p['sha256'];paths.append(Path(p['path']))\n for key in ('component','execution','source_contract','actual_program'):\n  p=base.read(column['path'])['component'][key];assert base.pin(p['path'])==p;paths.append(Path(p['path']))\n v['experimental_column_DQ']=dict(review=column,numerical_and_performance_acceptance=False)\n"
        source=source.replace(marker,extra+marker)
        source=source.replace("purpose='RESOURCE_SELECTED_LITERAL_REPLAY_AND_SDK_ALIGNED_OWNED_ARENA;NO_NEW_MATH'", "purpose='BOUNDED_COLUMN_DQ_IN_CURRENT_RETAINED_AUTONOMOUS4;FINAL_ACCEPTANCE_PENDING'")
        compile(source,str(newcontrol),'exec')
        with newcontrol.open('x')as f:f.write(source)
        source=(R/old_allocator).read_text().replace(old_name[:-3],newcontrol.stem)
        compile(source,str(newalloc),'exec')
        with newalloc.open('x')as f:f.write(source)
        print('COLUMN_DQ_AUTONOMOUS4_READY',tag,len(changes),newcontrol)

if __name__=='__main__':main()

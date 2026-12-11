"""Read actual GQA copy cones for future distributed-L1 transport planning.

This is source evidence, not a numerical or hardware-cache qualification.
Do not infer readonly input ownership from an opaque caller or claim peak L1.
"""
import json,math
from pathlib import Path
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
def cone(root,output):
    by={o['type']['out']['global_id']:o for o in root['operations'] if isinstance(o['type'].get('out'),dict) and 'global_id' in o['type']['out']}
    value=output;steps=[];repeats=[]
    while value['global_id'] in by:
        op=by[value['global_id']];d=op['type'];kind=op['type_type'];assert kind in ('TypecastOp','ToLayoutOp','RepeatInterleaveOp'),'NOT_A_PURE_GQA_COPY_CONE'
        source=d['input'] if kind=='RepeatInterleaveOp' else d['in']
        if kind=='RepeatInterleaveOp':
            assert d['dim']==1 and d['repeats']>1
            a,b=source['desc']['shape'],value['desc']['shape'];assert len(a)==len(b)==4
            assert a[0]==b[0] and a[2:]==b[2:] and a[1]*d['repeats']==b[1]
            repeats.append(d['repeats'])
        if kind=='ToLayoutOp':assert d['dtype'] is None
        steps.append(dict(operation=kind,in_id=source['global_id'],out_id=value['global_id'],
            input_shape=source['desc']['shape'],output_shape=value['desc']['shape'],dtype=d.get('dtype'),repeats=d.get('repeats')))
        value=source
    assert len(repeats)==1 and output['desc']['layout']['memory_desc']['data_type']=='Float32'
    at=[v['global_id'] for v in root['inputs']].index(value['global_id'])
    assert value['desc']['layout']['memory_desc']['data_type']=='BFloat16'
    return dict(root_input_port=at,input_descriptor=value['desc'],output_descriptor=output['desc'],copy_steps=steps,
        GQA_repeat=repeats[0],modelled_compact_F32_bytes=math.prod(value['desc']['shape'])*4,
        current_expanded_F32_bytes=math.prod(output['desc']['shape'])*4,
        numerical_reorder_or_cache_qualification='NOT_TESTED',MAY_READ_WRITE_input_ownership='NO_READONLY_CREDIT;EXPLICIT_TYPED_OUTPUT_OR_LIFETIME_PROOF_REQUIRED')
def main():
    target=M/'COMPACT_KV_SOURCE_CONES_3340.json';assert not target.exists();models=[]
    for directory in (M/'qwen25-whole-dq-candidate-3311',M/'qwen3-whole-dq-candidate-3312'):
        run=read(directory/'RUN.json');assert pin(run['program']['path'])==run['program'];program=read(run['program']['path'])
        stats=read(run['whole_query_statistics_review']['path']);bid=stats['full_module']['image']['binary_id'];abi=stats['full_ports']
        modules={m['image']['binary_id']:m for m in program['modules']};metadata={};owners=[]
        for block,seq in program['blocks'].items():
            definitions={}
            for i,e in enumerate(seq):
                if e['kind']=='submit' and e['binary_id']==bid:
                    common=[e['inputs'][at] for at in abi['logical_inputs'][:4]];ports=[]
                    for role,cell in zip(('key','value'),common[1:3],strict=True):
                        index,prep=definitions[cell]
                        while prep['kind']=='toLayout':cell=prep['inputs'][0];index,prep=definitions[cell]
                        assert prep['kind']=='submit';module=modules[prep['binary_id']]
                        if prep['binary_id'] not in metadata:metadata[prep['binary_id']]=read(module['metadata']['path'])
                        root=metadata[prep['binary_id']]['programs'][0];output=root['outputs'][prep['outputs'].index(cell)]
                        result=cone(root,output);result.update(role=role,producer_binary=prep['binary_id'],producer_event=index,
                            source_input_cell=prep['inputs'][result['root_input_port']],original_module=module)
                        ports.append(result)
                    compact=sum(p['modelled_compact_F32_bytes'] for p in ports);expanded=sum(p['current_expanded_F32_bytes'] for p in ports)
                    owners.append(dict(block=block,event=i,ports=ports,modelled_both_operand_cache_bytes_per_core_110_workers=sum(math.ceil(p['modelled_compact_F32_bytes']/4096/110)*4096 for p in ports),
                        compact_F32_bytes=compact,expanded_F32_bytes=expanded,expansion_ratio=expanded/compact))
                for cell in e['outputs']:definitions[cell]=(i,e)
        assert len(owners)==108;models.append(dict(model=run['model'],run=pin(directory/'RUN.json'),program=run['program'],owners=owners))
    save(target,dict(status='PURE_TYPED_GQA_REPEAT_CAST_CONES_FOUND_IN_ALL216_CURRENT_OWNERS;NOT_CACHE_ACCEPTANCE',models=models,
        producer=pin(Path(__file__)),future_constraints=[
            'Prove exact compact BF16->F32 conversion and repeated-head indexing independently,including signed zero and nonfinite cast behavior. Do not assume cast/repeat commute at arbitrary kernel boundaries.',
            'Opaque submit arguments remain MAY_READ_WRITE. Export explicit canonical compact values or prove their input generations survive;never infer readonly lifetime credit.',
            'Fetch actual logical-to-virtual NoC worker mapping during guarded initialization. Never guess coordinates or reinterpret opaque runtime handles.',
            'Use real distributed-L1 producer arrival/go/consumed generations,NoC read barriers and writer credits from the old Resident source. Cache lives until ALL remote readers retire.',
            'Account for per-core cache pages,CBs,semaphores,pointer tables,kernel workspace and a reserve against actual L1 capacity. These numbers are modelled cache costs,not measured total L1 peaks.',
            'Preserve full-head gradient generation and original final GQA reduction. This is transport/ownership work,not a change in arithmetic or a new oracle.'
        ],no_hardware_job=True,no_speedup_or_numerical_or_physical_acceptance=True))
    for model in models:
        first=model['owners'][0];print(model['model'],len(model['owners']),'repeat',first['expansion_ratio'],'compactMiB',first['compact_F32_bytes']/2**20,
            'modelledcacheKiB/core',first['modelled_both_operand_cache_bytes_per_core_110_workers']/1024)
if __name__=='__main__':main()

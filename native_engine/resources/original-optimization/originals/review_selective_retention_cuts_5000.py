"""Discover smaller literal replay cuts in current modules; no execution rewrite.

Every cut must use existing forward exports and keep all currently observable
replay outputs. Counts describe work, not time. They grant no physical alias,
generation, memory-fit or numerical permission to a future implementation.
"""
import collections,json
from pathlib import Path
from decoder_prefix_port_plan_4074 import access
from decoder_retention_effects_4068 import qualified_contracts
from current_retention_analysis_4838 import head_copy_contracts
from modular_shared_value_analysis_002 import stable,tensor_ids
from modular_phase_resource_geometry_001 import device_bytes
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))


def refs(v):
    if isinstance(v,dict):
        if 'global_id'in v and'desc'in v:return[v]
        return sum((refs(x)for x in v.values()),[])
    if isinstance(v,list):return sum((refs(x)for x in v),[])
    return[]


def main():
    cases=[]
    for card,tag in enumerate(('qwen25','qwen3')):
        parent=M/f'{tag}-column-KV-plan-{4994+card}/RESULT.json';prepared=read(parent);assert pin(prepared['program']['path'])==prepared['program']
        p=read(prepared['program']['path']);mods={v['image']['binary_id']:v for v in p['modules']}
        a,b=[read(mods[k]['metadata']['path'])['programs'][0]for k in (99,177)]
        for k in (99,177):
            for field in ('image','metadata'):assert sha(mods[k][field]['path'])==mods[k][field]['sha256']
        assert a['inputs']==b['inputs']
        known=qualified_contracts();head_copy_contracts(prepared,(a,b),known)
        retention=read(prepared['resource_selected_retention_review']['path']);full=read(retention['port_plan']['path'])
        needed_outputs=full['consumer_preserve_output_ports']
        an=[(i,o)for i,o in enumerate(a['operations'])if o['type_type']!='DeallocateOp']
        bn=[(i,o)for i,o in enumerate(b['operations'])if o['type_type']!='DeallocateOp']
        common=0
        for (_,x),(_,y)in zip(an,bn):
            if stable(x)!=stable(y):break
            common+=1
        assert common>=full['literal_elided_numerical_operations']
        rmap={r['global_id']:r for r in refs(b)};exports={r['global_id']:i for i,r in enumerate(a['outputs'])}
        inputs={r['global_id']:i for i,r in enumerate(b['inputs'])};cuts=[]
        for n in range(2,full['literal_elided_numerical_operations']+1):
            cut=bn[n][0]
            defined=set()
            for op in b['operations'][:cut]:defined.update(access(op,known)[1])
            needed=set();new=set()
            for op in b['operations'][cut:]:
                reads,writes=access(op,known);needed.update((reads-new)&defined);new.update(writes)
            needed.update({b['outputs'][i]['global_id']for i in needed_outputs}-new)
            frontier=sorted(needed&defined)
            missing=sorted(set(frontier)-set(exports))
            if missing:continue
            seams=[dict(global_id=g,producer_output_port=exports[g],consumer_existing_input_port=inputs.get(g),
                        typed_bytes=device_bytes(rmap[g]),shape=rmap[g]['desc']['shape'])for g in frontier]
            if not seams:continue
            counts=collections.Counter(op['type_type']for _,op in bn[:n]if op['type_type']not in ('GetDeviceOp','EmptyOp'))
            cuts.append(dict(prefix_numerical_entries=n,consumer_suffix_first_operation=cut,
                typed_retention_upper_per_layer_bytes=sum(s['typed_bytes']for s in seams),
                numerical_operation_counts=dict(counts),seams=seams,
                all_prefix_operations_literal_current_producer=True,existing_exports_only=True))
        # Pareto by retained bytes and amount of prefix work, not latency.
        pareto=[x for x in cuts if not any(y['typed_retention_upper_per_layer_bytes']<=x['typed_retention_upper_per_layer_bytes']
                 and y['prefix_numerical_entries']>=x['prefix_numerical_entries']
                 and(y['typed_retention_upper_per_layer_bytes']<x['typed_retention_upper_per_layer_bytes']or y['prefix_numerical_entries']>x['prefix_numerical_entries'])for y in cuts)]
        case=dict(model=prepared['model'],geometry=prepared['geometry'],parent=pin(parent),
            current_modules={str(k):mods[k]for k in (99,177)},literal_common_prefix_entries=common,
            current_full_prefix_retention_upper_per_layer_bytes=full['typed_retention_upper_per_layer_bytes'],
            feasible_existing_export_cuts=cuts,work_count_memory_pareto_NOT_latency_pareto=pareto,
            physical_fit_generation_alias_and_elapsed_time='UNPROVEN;PER_CUT_ACTUAL_CALL_GENERATION_AND_COMPLETION_PROOF_REQUIRED',
            original_whole_prefix_generation_proof_is_not_automatically_reused_for_earlier_frontier_values=True)
        cases.append(case)
        print(tag,'current full prefix MiB',full['typed_retention_upper_per_layer_bytes']/2**20,
              'cuts',len(cuts),'pareto',[(r['prefix_numerical_entries'],r['typed_retention_upper_per_layer_bytes']/2**20)for r in pareto])
    save(M/'SELECTIVE_RETENTION_CUT_FRONTIER_5000.json',dict(status='CURRENT_LITERAL_SMALLER_RETENTION_CUTS_DISCOVERED;NO_FIT_GENERATION_OR_EXECUTION_ACCEPTANCE',
        cases=cases,producer=pin(Path(__file__)),no_hardware_job_or_running_candidate_or_production_change=True,
        next='Select a materially cheaper existing-export cut;prove its own actual recurrent allocation generations and lifetimes before implementing or claiming memory/time savings.'))


if __name__=='__main__':main()

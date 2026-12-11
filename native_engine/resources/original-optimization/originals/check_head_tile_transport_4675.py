"""Check direct tile coordinates and locate typed two-operation source chains."""
import json
from pathlib import Path
from qualify_reporting_followup import save,sha
from head_tile_transport_4674 import geometry,destination_page,program

R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
pin=lambda p:dict(path=str(p),sha256=sha(p))


def select(doc):
    root=doc['programs'][0];ops=root['operations'];found=[]
    for i,o in enumerate(ops):
        if o['type_type']!='ReshapeOp':continue
        t=o['type'];source=t['in'];middle=t['out'];a=source['desc']['shape'];m=middle['desc']['shape']
        if len(a)!=2 or len(m)!=4:continue
        b,s,h,d=m
        if a!=[b*s,h*d] or s%32 or d%32:continue
        following=next((j for j in range(i+1,min(i+8,len(ops)))if ops[j]['type_type']!='DeallocateOp'),None)
        if following is None:continue
        p=ops[following]
        if p['type_type']!='PermuteOp' or p['type']['permutation']!=[0,2,1,3] or p['type']['in']!=middle:continue
        target=p['type']['out']
        if target['desc']['shape']!=[b,h,s,d]:continue
        kind=source['desc']['layout']['memory_desc']['data_type']
        if kind not in ('BFloat16','Float32'):continue
        valid=True
        for ref in (source,middle,target):
            desc=ref['desc'];mem=desc['layout']['memory_desc']
            valid &= mem==dict(data_type=kind,storage_type='Device',tile_shape=dict(x=32,y=32),memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'))
            valid &= desc['shape']==desc['local_shape'] and desc['mesh_shape']==[1,1]
        if not valid:continue
        # The intermediate must be private to the consumed chain and its
        # retirement. Do not silently remove externally visible/aliased ports.
        midid=middle['global_id']
        if midid in {r['global_id']for r in root['inputs']+root['outputs']}:continue
        def ids(v):
            if isinstance(v,dict):
                if 'global_id'in v and 'desc'in v:return [v['global_id']]
                return sum((ids(x)for x in v.values()),[])
            if isinstance(v,list):return sum((ids(x)for x in v),[])
            return []
        uses=[j for j,x in enumerate(ops)if midid in ids(x)]
        if any(j not in (i,following) and ops[j]['type_type']!='DeallocateOp'for j in uses):continue
        found.append(dict(operation=i,permutation_operation=following,
                          removed_operations=sorted(set([i,following]+[j for j in uses if ops[j]['type_type']=='DeallocateOp'])),
                          input_id=source['global_id'],output_id=target['global_id'],intermediate_id=midid,
                          B=b,H=h,S=s,D=d,kind=kind,direction='split'))
    return found


def main():
    tests=[]
    for b,h,s,d in ((1,2,128,64),(2,3,160,64),(1,16,4096,128),(1,32,4096,128)):
        tiles=b*h*(s//32)*(d//32)
        for direction in ('split','merge'):
            pages=[destination_page(i,b,h,s,d,direction)for i in range(tiles)]
            assert sorted(pages)==list(range(tiles))
            reverse='merge'if direction=='split'else'split'
            assert all(destination_page(p,b,h,s,d,reverse)==i for i,p in enumerate(pages))
            for kind in ('BFloat16','Float32'):
                p,proof=program(b,h,s,d,kind,direction)
                assert len(p['cb_configs'])==1 and sum(c['total_size']for c in p['cb_configs'])<=16384
                assert len(p['kernels'])==3 and p['num_tensors']==2 and p['num_pipe_sync_semaphores']==0
                tests.append(dict(B=b,H=h,S=s,D=d,kind=kind,direction=direction,page_bijection_and_inverse=True,proof=proof))
    for args in ((1,2,1057,64,'Float32','split'),(1,2,128,73,'BFloat16','split'),(1,2,128,64,'Float16','split')):
        try:geometry(*args)
        except ValueError:pass
        else:raise AssertionError('unrepresented layout admitted')
    models=[]
    for tag,num in (('qwen25',4567),('qwen3',4568)):
        prepared=M/f'{tag}-raw-token-group-handoff-plan-{num}/RESULT.json'
        run=json.loads(prepared.read_text());plan=json.loads(Path(run['program']['path']).read_text());rows=[]
        for module in plan['modules']:
            if module['image']['binary_id']not in (99,177,179,509):continue
            changes=select(json.loads(Path(module['metadata']['path']).read_text()))
            if changes:rows.append(dict(module=module,replacements=changes))
        models.append(dict(tag=tag,prepared=pin(prepared),modules=rows))
    save(M/'HEAD_TILE_TRANSPORT_HOST_4675.json',dict(status='HOST_ALIGNED_HEAD_TILE_BIJECTION_AND_TYPED_CHAIN_SELECTION_PASS;DEVICE_PENDING',
        cases=tests,models=models,source=pin(R/'head_tile_transport_4674.py'),producer=pin(Path(__file__)),
        numerical_arithmetic_changed=False,actual_full_step_latency_memory_and_acceptance='UNKNOWN'))
    print('HEAD_TILE_TRANSPORT_HOST_READY',len(tests),[(m['tag'],[(r['module']['image']['binary_id'],len(r['replacements']))for r in m['modules']])for m in models])


if __name__=='__main__':main()

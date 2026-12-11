"""Retain exactly the dQ subgraph of the original scaled KV update module.

The caller must replace dK/dV with the qualified on-chip recurrence. No claim
that discarded operations were dead in the original program is made.
"""
import copy,json,struct,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
CONTRACT='SDK_DQ_SCALE_WITH_EXPLICIT_COMPLETED_KV_PASSTHROUGH_V1'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
def proof(doc,scale):
    root=doc['programs'][0];ins=root['inputs'];outs=root['outputs'];ops=root['operations']
    assert len(ins)==5 and len(outs)==3
    assert all(r['desc']['layout']['memory_desc']==dict(data_type='Float32',memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'),
        storage_type='Device',tile_shape=dict(x=32,y=32))for r in ins+outs)
    by_output={o['type']['out']['global_id']:(i,o['type'])for i,o in enumerate(ops)if o['type_type']=='EltwiseBinaryOp'}
    assert len(by_output)==4 and all(o['type_type']in('EltwiseBinaryOp','LoadCachedOp','DeallocateOp')for o in ops)
    dq_i,dq=by_output[outs[0]['global_id']];dk_add_i,dk_add=by_output[outs[1]['global_id']];dv_add_i,dv_add=by_output[outs[2]['global_id']]
    assert dq['type']=='Multiply'and dk_add['type']==dv_add['type']=='Add'
    dk_i,dk=by_output[dk_add['rhs']['global_id']];assert dk['type']=='Multiply'
    ids=[r['global_id']for r in ins];dq_port=ids.index(dq['lhs']['global_id']);dk_port=ids.index(dk['lhs']['global_id']);dv_port=ids.index(dv_add['rhs']['global_id'])
    assert dk_add['lhs']['global_id']in ids and dv_add['lhs']['global_id']in ids
    assert dq['rhs']['global_id']==dk['rhs']['global_id'];constant=dq['rhs']['global_id']
    loads=[i for i,o in enumerate(ops)if o['type_type']=='LoadCachedOp'and[r['global_id']for r in o['type']['outputs']]==[constant]]
    assert len(loads)==1 and len({dq_port,dk_port,dv_port})==3
    kept=loads+[dq_i]
    # Retain only non-forced deallocation of the unchanged scalar/dQ subgraph.
    for i,o in enumerate(ops):
        if o['type_type']=='DeallocateOp'and o['type']['in']['global_id']in(ids[dq_port],constant):
            assert not o['type']['force'];kept.append(i)
    return dict(contract=CONTRACT,DQ_input=dq_port,DK_partial_input=dk_port,DV_partial_input=dv_port,kept_operations=sorted(kept),
        expected_scalar_bits=struct.unpack('<I',struct.pack('<f',scale))[0],
        explicit_output_aliases=dict(DK='new input1',DV='new input2'),
        DK_DV_operations_moved_to_resident_recurrence_NOT_originally_dead=True)
def expected(doc,spec):
    result=copy.deepcopy(doc);root=result['programs'][0];old=copy.deepcopy(root)
    root['inputs']=[old['inputs'][spec[k]]for k in('DQ_input','DK_partial_input','DV_partial_input')]
    root['outputs']=[old['outputs'][0],copy.deepcopy(root['inputs'][1]),copy.deepcopy(root['inputs'][2])]
    root['operations']=[old['operations'][i]for i in spec['kept_operations']];return result
def main():
    target=M/'dq-scale-passthrough-tool-3279';assert not target.exists();target.mkdir()
    parent=read(M/'raw-input-layout-tool-3102/BUILD.json')
    for key in('source','helper','raw_clone','schema','header'):assert pin(parent[key]['path'])==parent[key]
    source=R/'rewrite_dq_scale_passthrough_3279.cpp';helper=target/'rewrite_dq_scale_passthrough'
    cmd=[str(source)if x==parent['source']['path']else str(helper)if x==parent['helper']['path']else x for x in parent['command']]
    with(target/'BUILD.log').open('x')as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    save(target/'BUILD.json',dict(status='HOST_BUILD_PASS;DEVICE_UNTESTED',source=pin(source),helper=pin(helper),producer=pin(Path(__file__)),
        command=cmd,raw_clone=parent['raw_clone'],schema=parent['schema'],header=parent['header']))
    print('DQ_SCALE_PASSTHROUGH_TOOL_READY;NO_HARDWARE')
if __name__=='__main__':main()

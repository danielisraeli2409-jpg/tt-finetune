"""Proof and extraction of unchanged SDK view/scale/post-concat operations."""
import copy,json,struct,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001';CONTRACT='LITERAL_TYPED_SDK_ROOT_SUBGRAPH_V1'
pin=lambda p:dict(path=str(p),sha256=sha(p))
def views(doc,selected):
    root=doc['programs'][0];assert len(root['inputs'])==len(root['outputs']) and selected
    assert all(o['type_type']=='ReshapeOp' for o in root['operations'])
    indexes=[]
    for port in selected:
        a,b=root['inputs'][port],root['outputs'][port]
        found=[i for i,o in enumerate(root['operations']) if o['type']['in']==a and o['type']['out']==b];assert len(found)==1
        assert a['desc']['layout']==b['desc']['layout'] and a['desc']['layout']['memory_desc']['data_type']=='Float32'
        assert a['desc']['shape'][-1]==b['desc']['shape'][-1] and b['desc']['shape'][-2]%32==0
        indexes.extend(found)
    return dict(contract=CONTRACT,mode='RESHAPE_PORT_SELECTION',selected_ports=selected,kept_operations=sorted(indexes))
def multiply(doc,scale):
    root=doc['programs'][0];assert len(root['inputs'])==5 and len(root['outputs'])==3
    ops=root['operations'];dkadd=next(o['type'] for o in ops if o.get('type_type')=='EltwiseBinaryOp' and o['type']['out']==root['outputs'][1])
    assert dkadd['type']=='Add'
    at,mul=next((i,o['type']) for i,o in enumerate(ops) if o['type_type']=='EltwiseBinaryOp' and o['type']['out']==dkadd['rhs'])
    assert mul['type']=='Multiply' and mul['output_dtype']=='Float32';port=root['inputs'].index(mul['lhs']);scalar=mul['rhs']
    loads=[i for i,o in enumerate(ops) if o['type_type']=='LoadCachedOp' and o['type']['outputs']==[scalar]];assert len(loads)==1
    a,b=mul['lhs']['desc'],mul['out']['desc'];assert a==b and a['shape'][-2]>root['inputs'][0]['desc']['shape'][-2]
    assert a['layout']['memory_desc']['data_type']=='Float32'
    kept=loads+[at]+[i for i,o in enumerate(ops) if o['type_type']=='DeallocateOp' and o['type']['in']==scalar and not o['type']['force']]
    return dict(contract=CONTRACT,mode='FULL_SPAN_SCALAR_MULTIPLY',source_input=port,multiply_operation=at,kept_operations=sorted(kept),
        expected_scalar_bits=struct.unpack('<I',struct.pack('<f',scale))[0])
def concat_tail(doc):
    root=doc['programs'][0];ops=root['operations'];cats=[(i,o['type']) for i,o in enumerate(ops) if o['type_type']=='ConcatOp'];assert len(cats)==1
    at,cat=cats[0];assert cat['dim']==2 and cat['out']['desc']['layout']['memory_desc']['data_type']=='Float32'
    # Trace each concat input only through literal layout views, preserving
    # actual query order even when the root argument order is reversed.
    provenance={r['global_id']:i for i,r in enumerate(root['inputs'])}
    for op in ops[:at]:
        assert op['type_type'] in ('ToLayoutOp','DeallocateOp')
        d=op['type']
        if op['type_type']=='DeallocateOp':assert not d['force'];continue
        assert d['dtype'] is None and d['in']['desc']['shape']==d['out']['desc']['shape']
        assert d['in']['desc']['layout']['memory_desc']['data_type']==d['out']['desc']['layout']['memory_desc']['data_type']=='Float32'
        provenance[d['out']['global_id']]=provenance[d['in']['global_id']]
    ordered=[provenance[r['global_id']] for r in cat['inputs']];assert len(set(ordered))==len(ordered)
    retained=[i for i in range(len(root['inputs'])) if i not in ordered];assert len(retained)==2
    ins=[cat['out']]+[root['inputs'][i] for i in retained];available={r['global_id'] for r in ins};kept=[]
    for i,op in enumerate(ops[at+1:],start=at+1):
        assert op['type_type'] in ('DeallocateOp','TypecastOp','ToLayoutOp','ReshapeOp','ReductionOp')
        d=op['type']
        if op['type_type']=='DeallocateOp':
            assert not d['force']
            if d['in']['global_id'] in available:kept.append(i)
            continue
        assert d['in']['global_id'] in available,'POST_CONCAT_DEPENDENCY_NOT_RETAINED';available.add(d['out']['global_id']);kept.append(i)
    assert all(r['global_id'] in available for r in root['outputs'])
    return dict(contract=CONTRACT,mode='POST_CONCAT_ADJOINT_TAIL',concat_operation=at,retained_input_ports=retained,
        ordered_query_input_ports=ordered,kept_operations=kept)
def expected(doc,spec):
    result=copy.deepcopy(doc);root=result['programs'][0];old=copy.deepcopy(root);mode=spec['mode']
    if mode=='RESHAPE_PORT_SELECTION':
        root['inputs']=[old['inputs'][i] for i in spec['selected_ports']];root['outputs']=[old['outputs'][i] for i in spec['selected_ports']]
    elif mode=='FULL_SPAN_SCALAR_MULTIPLY':
        root['inputs']=[old['inputs'][spec['source_input']]];root['outputs']=[old['operations'][spec['multiply_operation']]['type']['out']]
    elif mode=='POST_CONCAT_ADJOINT_TAIL':
        root['inputs']=[old['operations'][spec['concat_operation']]['type']['out']]+[old['inputs'][i] for i in spec['retained_input_ports']]
    else:raise AssertionError(mode)
    root['operations']=[old['operations'][i] for i in spec['kept_operations']];return result
def main():
    target=M/'literal-root-subgraph-tool-3303';assert not target.exists();target.mkdir()
    parent=json.loads((M/'dq-scale-passthrough-tool-3279/BUILD.json').read_text())
    for field in ('source','helper','raw_clone','schema','header'):assert pin(parent[field]['path'])==parent[field]
    source=R/'rewrite_literal_root_subgraph_3302.cpp';helper=target/'rewrite_literal_root_subgraph'
    cmd=[str(source) if x==parent['source']['path'] else str(helper) if x==parent['helper']['path'] else x for x in parent['command']]
    with (target/'BUILD.log').open('x') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    save(target/'BUILD.json',dict(status='HOST_BUILD_PASS;DEVICE_UNTESTED',source=pin(source),helper=pin(helper),producer=pin(Path(__file__)),
        command=cmd,raw_clone=parent['raw_clone'],schema=parent['schema'],header=parent['header']))
    print('LITERAL_TYPED_ROOT_SUBGRAPH_TOOL_READY;NO_DEVICE')
if __name__=='__main__':main()

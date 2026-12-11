"""Reuse the existing raw FP32 tile-port linker for source-read-only regions.

Extend its semantic reader proof through unchanged SDK views/reductions, with
single-consumer caller guards. No padding, dtype, arithmetic or kernel rewrite.
All original caller ownership/completion and nonselected operations remain.
"""
import argparse,copy,ctypes,json,os,subprocess
from pathlib import Path
from prepare_tiled_FP32_inputs_3104 import refs
from prepare_generic_packed_window_701 import signed_json
from prepare_packed_window_candidate_663 import semantics
from exact_consumed_CPU_authority9153 import read,pin
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
SAFE={'ToLayoutOp','DeallocateOp','EltwiseBinaryOp','EltwiseBinaryCompositeScalarOp','ReshapeOp','TypecastOp','RMSNormOp','ReductionOp','GetDeviceOp','EmptyOp','PermuteOp','SliceOp','FullOp','EltwiseUnaryOp'}
VIEWS={'ReshapeOp','PermuteOp','SliceOp','ToLayoutOp'}


def proof(root):
    ops=root['operations'];inputs={x['global_id']for x in root['inputs']};outputs={x['global_id']for x in root['outputs']}
    if root.get('private',False)or any(o['type_type']not in SAFE for o in ops):return None
    if any(o['type_type']=='DeallocateOp'and o['type']['force']for o in ops):return None
    if any('out'in o['type']and isinstance(o['type']['out'],dict)and o['type']['out'].get('global_id')in inputs for o in ops):return None
    rows=[]
    for port,x in enumerate(root['inputs']):
        shape=x['desc']['shape'];mem=x['desc']['layout']['memory_desc'];gid=x['global_id']
        if len(shape)<2 or any(n<=0 for n in shape)or any(n%32 for n in shape[-2:]):continue
        if mem!=dict(data_type='Float32',storage_type='Device',tile_shape=dict(x=1,y=1),memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved')):continue
        uses=[(i,o)for i,o in enumerate(ops)if any(r['global_id']==gid for r in refs(o['type']))]
        roots=[(i,o)for i,o in uses if o['type_type']=='ToLayoutOp'and o['type']['in']==x]
        if len(roots)!=1 or any(o['type_type']not in ('ToLayoutOp','DeallocateOp')for i,o in uses):continue
        at,convert=roots[0];p=convert['type'];y=p['out'];target=copy.deepcopy(x['desc']);target['layout']['memory_desc']['tile_shape']=dict(x=32,y=32)
        if p['dtype']is not None or p['layout']!='Tile'or y['desc']!=target or gid in outputs or y['global_id']in inputs:continue
        aliases={y['global_id']};valid=True
        for i,o in enumerate(ops):
            if i==at:continue
            kind=o['type_type'];data=o['type'];hits=[r for r in refs(data)if r['global_id']in aliases]
            if not hits:continue
            if kind=='DeallocateOp':continue
            if kind in VIEWS:
                if data.get('out',{}).get('global_id')in aliases:valid=False;break
                aliases.add(data['out']['global_id']);continue
            if kind not in ('EltwiseBinaryOp','EltwiseBinaryCompositeScalarOp','EltwiseUnaryOp','ReductionOp','RMSNormOp'):
                valid=False;break
            if data.get('out',{}).get('global_id')in aliases|inputs:valid=False;break
        if not valid or aliases&outputs:continue
        dealloc=[i for i,o in enumerate(ops)if o['type_type']=='DeallocateOp'and o['type']['in']['global_id']in (gid,y['global_id'])]
        rows.append(dict(port=port,original_id=gid,tiled_id=y['global_id'],to_layout_operation=at,deallocation_operations=dealloc))
    return dict(contract='DIRECT_FP32_INPUT_TILIZE_ONLY_READ_CONSUMERS_V1',program=0,ports=rows)if rows else None


def caller_filter(program,docs,selected):
    # Every changed adapter result is private to one adapted callee input.
    # No cross-call alias/readonly permission is inferred from descriptors.
    all_bindings=program['first_bindings']+program['steady_bindings']+program['first_step_final_bindings']+program['final_bindings']
    for v in program['variant_schedule']['startup']+program['variant_schedule']['cycle']:
        all_bindings+=v['bindings']+v.get('entry_bindings',[])+v.get('final_bindings',[])
    bound={v['source']for v in all_bindings if v['kind']=='cell'}|{v['destination']for v in all_bindings}
    rejected=[]
    while True:
        ports={(bid,0,q['port'])for bid,s in selected.items()for q in s['ports']};labels={l['label']:(l['binary_id'],l['program'],l['port'])for l in program['layouts']}
        bad=set()
        for block,events in program['blocks'].items():
            users={}
            for i,e in enumerate(events):
                for port,c in enumerate(e['inputs']):users.setdefault(c,[]).append((i,e,port))
            for i,e in enumerate(events):
                if e['kind']!='toLayout'or labels[e['layout']]not in ports:continue
                target=labels[e['layout']];out=e['outputs'][0];use=users.get(out,[])
                if out in bound or len(use)!=1 or use[0][1]['kind']!='submit'or(use[0][1]['binary_id'],use[0][1]['program'],use[0][2])not in ports:
                    bad.add(target);rejected.append(dict(block=block,event=i,port=target,reason='ADAPTER_RESULT_NOT_SINGLE_PRIVATE_ADAPTED_CONSUMER'))
        if not bad:return selected,rejected
        for bid,_,port in bad:
            if bid in selected:
                selected[bid]['ports']=[x for x in selected[bid]['ports']if x['port']!=port]
                if not selected[bid]['ports']:selected.pop(bid)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists();run=read(a.parent);old=read(run['program']['path']);program=copy.deepcopy(old)
    docs={x['image']['binary_id']:read(x['metadata']['path'])for x in program['modules']};selected={}
    for bid,d in docs.items():
        if len(d['programs'])==1:
            p=proof(d['programs'][0])
            if p:selected[bid]=p
    selected,rejected=caller_filter(program,docs,selected)
    assert selected,'NO_SOURCE_PROVEN_PRIVATE_FP32_HANDOFF'
    toolp=M/'raw-input-layout-tool-3102/BUILD.json';tool=read(toolp)
    for key in ('source','helper','raw_clone','schema','header'):assert pin(tool[key]['path'])==tool[key]
    extractor=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(extractor['helper']['path'])==extractor['helper']
    lib=ctypes.CDLL(extractor['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL);lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    a.output.mkdir();changes=[]
    for row in program['modules']:
        bid=row['image']['binary_id']
        if bid not in selected:continue
        original=copy.deepcopy(row);spec=selected[bid];sp=a.output/f'proof-{bid}.json';sp.open('x').write(json.dumps(spec,indent=2)+'\n');image=a.output/f'binary-{bid}.ttnn'
        done=subprocess.run([tool['helper']['path'],row['image']['path'],str(image),tool['schema']['path'],str(sp)],capture_output=True,text=True);(a.output/f'link-{bid}.log').open('x').write(done.stdout+done.stderr);assert done.returncode==0,done.stderr
        expected=copy.deepcopy(docs[bid]);root=expected['programs'][0];ops=copy.deepcopy(root['operations']);drop=set()
        for x in spec['ports']:root['inputs'][x['port']]=copy.deepcopy(ops[x['to_layout_operation']]['type']['out']);drop.add(x['to_layout_operation']);drop.update(x['deallocation_operations'])
        root['operations']=[o for i,o in enumerate(ops)if i not in drop]
        assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report());assert signed_json(semantics(actual))==signed_json(semantics(expected))
        mp=image.with_suffix('.json');mp.open('x').write(json.dumps(actual,indent=2)+'\n');row['image'].update(pin(image));row['metadata']=pin(mp);changes.append(dict(before=original,after=copy.deepcopy(row),proof=pin(sp),removed_operations=sorted(drop)))
    program['image_replacement_scope']=old['image_replacement_scope']+';SOURCE_READ_ONLY_FP32_ALIGNED_PRIVATE_HANDOFFS;ALL_ARITHMETIC_TABLES_LITERAL'
    pp=a.output/'PROGRAM.json';pp.open('x').write(json.dumps(program,indent=2)+'\n');report=dict(status='SOURCE_READ_ONLY_ALIGNED_FP32_PRIVATE_TILE_HANDOFF_HOST_PASS;DEVICE_UNTESTED',parent=pin(a.parent),parent_program=run['program'],candidate_program=pin(pp),changes=changes,caller_rejections=rejected,producer=pin(__file__),raw_linker_build=pin(toolp),no_dtype_padding_arithmetic_precision_RNG_or_owner_policy_change=True,only_layout_and_nonforce_deallocation_removal=True)
    rp=a.output/'FP32_HANDOFF_REVIEW.json';rp.open('x').write(json.dumps(report,indent=2)+'\n');run.update(program=pin(pp),FP32_handoff_parent=pin(a.parent),FP32_handoff_review=pin(rp));(a.output/'RUN.json').open('x').write(json.dumps(run,indent=2)+'\n');print('PRIVATE_FP32_HANDOFF_HOST_READY',len(changes),'modules',sum(len(x['ports'])for x in selected.values()),'ports',flush=True)


if __name__=='__main__':main()

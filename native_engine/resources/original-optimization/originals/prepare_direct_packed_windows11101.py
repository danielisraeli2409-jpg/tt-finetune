"""Generalize the existing packed-window-before-tilize transport pass.

Supports direct slices of a packed input, without inventing a common prefix
slice. Existing SDK Slice/ToLayout implement all movement; no numerical kernel
or caller port changes. No raw bank-address offset shortcut is introduced.
"""
import argparse,copy,ctypes,json,os,subprocess,hashlib
from pathlib import Path
from prepare_packed_window_candidate_663 import refs
from prepare_generic_packed_window_701 import signed_json
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def all_ids(value):
    if isinstance(value,dict):
        if 'global_id'in value:yield value['global_id']
        for x in value.values():yield from all_ids(x)
    elif isinstance(value,list):
        for x in value:yield from all_ids(x)

MOVEMENT={'ToLayoutOp','SliceOp','DeallocateOp','ReshapeOp','ConcatenateHeadsOp','TransposeOp','PermuteOp','GetDeviceOp'}


def geometry(doc):
    if len(doc['programs'])!=1:return None
    p=doc['programs'][0];ops=p['operations']
    if len(p['inputs'])!=1 or len(ops)<4 or ops[0]['type_type']!='ToLayoutOp':return None
    if any(op['type_type']not in MOVEMENT for op in ops):return None
    original=p['inputs'][0];t=ops[0]['type'];shape=original['desc']['shape']
    if t['in']!=original or t['layout']!='Tile' or t['dtype']is not None:return None
    mem=original['desc']['layout']['memory_desc']
    if mem!=dict(data_type='BFloat16',storage_type='Device',tile_shape=dict(x=1,y=1),memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved')):return None
    if len(shape)!=2 or shape[1]%32 or original['desc']['mesh_shape']!=[1,1] or original['desc']['shard_status']!='Unsharded':return None
    if t['out']['desc']['shape']!=shape or t['out']['desc']['layout']['memory_desc']['tile_shape']!=dict(x=32,y=32):return None
    oldid=original['global_id'];tileid=t['out']['global_id']
    if any(r['global_id']in(oldid,tileid)for r in p['outputs']):return None
    uses=[]
    for i,op in enumerate(ops[1:],1):
        hits=[r for r in refs(op['type'])if r['global_id']in(oldid,tileid)]
        if not hits:continue
        if op['type_type']=='DeallocateOp' and len(hits)==1 and not op['type']['force']:continue
        s=op['type']
        if op['type_type']!='SliceOp' or len(hits)!=1 or hits[0]!=t['out']:return None
        if s['params_type']!='SliceStaticOpParams' or s['step']!=[1,1]:return None
        start,end=s['params']['begins'],s['params']['ends']
        if len(start)!=2 or len(end)!=2 or not(0<=start[0]<end[0]<=shape[0] and 0<=start[1]<end[1]<=shape[1]):return None
        uses.append(i)
    if not uses:return None
    start=min(ops[i]['type']['params']['begins'][0]for i in uses)//32*32
    end=(max(ops[i]['type']['params']['ends'][0]for i in uses)+31)//32*32
    if end>shape[0] or (end-start)*4>=shape[0]:return None
    return dict(start=start,end=end,shape=shape,uses=uses,old_input_id=oldid,old_tile_id=tileid,
        fresh_row_id=max(all_ids(p))+1,
        existing_SDK_slice_then_existing_SDK_tilize=True,raw_bank_offset_or_alias_credit=False)


def expected(doc,w):
    d=copy.deepcopy(doc);p=d['programs'][0];ops=p['operations'];layout=copy.deepcopy(ops[0]);t=layout['type']
    row=copy.deepcopy(t['in']);row['global_id']=w['fresh_row_id']
    row['desc']['shape']=row['desc']['local_shape']=[w['end']-w['start'],w['shape'][1]]
    tile=copy.deepcopy(t['out']);tile['desc']['shape']=tile['desc']['local_shape']=list(row['desc']['shape'])
    small=dict(type_type='SliceOp',type=dict(type='SliceStaticOp',**{'in':copy.deepcopy(t['in'])},out=row,
        params_type='SliceStaticOpParams',params=dict(begins=[w['start'],0],ends=[w['end'],w['shape'][1]]),step=[1,1]),debug_info='',loc_info='')
    t.update(**{'in':row},out=tile)
    tail=copy.deepcopy(ops[1:])
    for op in tail:
        s=op['type']
        if op['type_type']=='SliceOp' and s['in']['global_id']==w['old_tile_id']:
            s['in']=copy.deepcopy(tile);s['params']['begins'][0]-=w['start'];s['params']['ends'][0]-=w['start']
        elif op['type_type']=='DeallocateOp' and s['in']['global_id']==w['old_tile_id']:
            s['in']=copy.deepcopy(tile)
    p['operations']=[small,layout,dict(type_type='DeallocateOp',type=dict(**{'in':row},force=False),debug_info='',loc_info='')]+tail
    return d


def main():
    ap=argparse.ArgumentParser()
    for key in ('binding','output'):ap.add_argument('--'+key,type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists();b=read(a.binding);old=read(b['program']['path']);assert pin(b['program']['path'])==b['program']
    plan=copy.deepcopy(old);a.output.mkdir();changes=[]
    schema_path=M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json';schema=read(schema_path)
    for k in ('flatc','raw_BFBS','runtime'):assert pin(schema[k]['path'])==schema[k]
    flatc,bfbs=schema['flatc']['path'],schema['raw_BFBS']['path'];toolp=M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json';tool=read(toolp)
    assert pin(tool['helper']['path'])==tool['helper']
    lib=ctypes.CDLL(tool['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int
    lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    for module in plan['modules']:
        md=read(module['metadata']['path']);w=geometry(md)
        if w is None:continue
        previous=copy.deepcopy(module);folder=a.output/f"module-{module['image']['binary_id']}";folder.mkdir()
        subprocess.run([flatc,'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(folder),bfbs,'--',module['image']['path']],check=True,capture_output=True)
        raw=read(folder/(Path(module['image']['path']).stem+'.json'));assert geometry(raw)==w
        new=expected(raw,w);assert new['programs'][0]['inputs']==raw['programs'][0]['inputs']and new['programs'][0]['outputs']==raw['programs'][0]['outputs']
        jp=folder/'window.json';jp.write_text(json.dumps(new,indent=2)+'\n')
        subprocess.run([flatc,'--binary','--size-prefixed','--filename-ext','ttnn','-o',str(folder),bfbs,str(jp)],check=True,capture_output=True)
        image=jp.with_suffix('.ttnn');rt=folder/'roundtrip';rt.mkdir()
        subprocess.run([flatc,'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(rt),bfbs,'--',str(image)],check=True,capture_output=True)
        assert signed_json(read(rt/jp.name))==signed_json(new)
        assert lib.tt_modular_program_metadata(os.fsencode(previous['image']['path']))==0
        sdk=read_json=__import__('json').loads(lib.tt_modular_program_metadata_report())
        assert geometry(sdk)==w;wanted=expected(sdk,w)
        assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report())
        assert signed_json(wanted['programs'])==signed_json(actual['programs'])
        mp=folder/'metadata.json';mp.write_text(json.dumps(actual,indent=2)+'\n')
        module.update(image=dict(binary_id=module['image']['binary_id'],**pin(image)),metadata=pin(mp))
        changes.append(dict(before=previous,after=copy.deepcopy(module),window=w,
            original_tilize_bytes=w['shape'][0]*w['shape'][1]*2,new_tilize_bytes=(w['end']-w['start'])*w['shape'][1]*2))
    assert changes
    inv=copy.deepcopy(plan);before={r['before']['image']['binary_id']:r['before']for r in changes}
    inv['modules']=[before.get(r['image']['binary_id'],r)for r in inv['modules']];assert inv==old
    pp=a.output/'PROGRAM.json';pp.write_text(json.dumps(plan,indent=2)+'\n')
    report=dict(parent=pin(a.binding),parent_program=b['program'],candidate_program=pin(pp),changes=changes,
        producer=pin(__file__),schema_binding=pin(schema_path),metadata_tool=pin(toolp),
        existing_packed_window_mechanism=pin(R/'prepare_packed_window_candidate_663.py'),
        no_numerical_arithmetic_kernel_precision_or_public_port_change=True,raw_bank_offset_or_alias_credit=False,
        status='HOST_STRUCTURE_AND_ROUNDTRIP_ONLY;DEVICE_AND_FULL_TERMINAL_PENDING')
    rp=a.output/'REVIEW.json';rp.write_text(json.dumps(report,indent=2)+'\n')
    b.update(program=pin(pp),direct_window_parent=pin(a.binding),direct_window_review=pin(rp))
    (a.output/'RUN.json').write_text(json.dumps(b,indent=2)+'\n')
    print('DIRECT_PACKED_WINDOWS_PREPARED',len(changes),sum(r['original_tilize_bytes']for r in changes),'->',sum(r['new_tilize_bytes']for r in changes),flush=True)

if __name__=='__main__':main()

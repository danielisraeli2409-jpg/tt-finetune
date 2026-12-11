"""Move aligned external-input windows before an internal tilize.

Generalizes the checked direct-slice transport to multiple input ports and a
layout operation after an unrelated prefix. No arithmetic or public port moves.
"""
import copy
from types import FunctionType
import prepare_direct_packed_windows11101 as original


def geometry(doc):
    if len(doc['programs'])!=1:return None
    p=doc['programs'][0];ops=p['operations']
    for index,op in enumerate(ops):
        if op['type_type']!='ToLayoutOp':continue
        t=op['type'];src=t['in'];shape=src['desc']['shape'];mem=src['desc']['layout']['memory_desc']
        if src not in p['inputs'] or len(shape)!=2 or shape[1]%32:continue
        if t['layout']!='Tile' or t['dtype']is not None:continue
        if mem!=dict(data_type='BFloat16',storage_type='Device',tile_shape=dict(x=1,y=1),memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved')):continue
        if src['desc']['mesh_shape']!=[1,1] or src['desc']['shard_status']!='Unsharded':continue
        if t['out']['desc']['shape']!=shape or t['out']['desc']['layout']['memory_desc']['tile_shape']!=dict(x=32,y=32):continue
        target=t['out']['global_id']
        if any(r['global_id']==target for r in p['outputs']):continue
        uses=[];valid=True
        for i,o in enumerate(ops[index+1:],index+1):
            hits=[r for r in original.refs(o['type'])if r['global_id']==target]
            if not hits:continue
            if o['type_type']=='DeallocateOp'and len(hits)==1 and not o['type']['force']:continue
            s=o['type']
            if o['type_type']!='SliceOp'or len(hits)!=1 or hits[0]!=t['out']:
                valid=False;break
            if s['params_type']!='SliceStaticOpParams'or s['step']!=[1,1]:valid=False;break
            a,b=s['params']['begins'],s['params']['ends']
            if len(a)!=2 or len(b)!=2 or not(0<=a[0]<b[0]<=shape[0]and 0<=a[1]<b[1]<=shape[1]):valid=False;break
            uses.append(i)
        if not valid or not uses:continue
        start=min(ops[i]['type']['params']['begins'][0]for i in uses)//32*32
        end=(max(ops[i]['type']['params']['ends'][0]for i in uses)+31)//32*32
        # Traffic saving must exceed25%; avoids near-full copies with added work.
        if end>shape[0]or(end-start)*4>=shape[0]*3:continue
        return dict(layout_index=index,start=start,end=end,shape=shape,uses=uses,
            old_input_id=src['global_id'],old_tile_id=target,fresh_row_id=max(original.all_ids(p))+1,
            existing_SDK_slice_then_existing_SDK_tilize=True,raw_bank_offset_or_alias_credit=False,
            unrelated_prefix_and_other_public_ports_unchanged=True)
    return None


def expected(doc,w):
    d=copy.deepcopy(doc);p=d['programs'][0];ops=p['operations'];index=w['layout_index'];layout=copy.deepcopy(ops[index]);t=layout['type']
    row=copy.deepcopy(t['in']);row['global_id']=w['fresh_row_id']
    row['desc']['shape']=row['desc']['local_shape']=[w['end']-w['start'],w['shape'][1]]
    tile=copy.deepcopy(t['out']);tile['desc']['shape']=tile['desc']['local_shape']=list(row['desc']['shape'])
    small=dict(type_type='SliceOp',type=dict(type='SliceStaticOp',**{'in':copy.deepcopy(t['in'])},out=row,
        params_type='SliceStaticOpParams',params=dict(begins=[w['start'],0],ends=[w['end'],w['shape'][1]]),step=[1,1]),debug_info='',loc_info='')
    t.update(**{'in':row},out=tile)
    tail=copy.deepcopy(ops[index+1:])
    for op in tail:
        s=op['type']
        if op['type_type']=='SliceOp'and s['in']['global_id']==w['old_tile_id']:
            s['in']=copy.deepcopy(tile);s['params']['begins'][0]-=w['start'];s['params']['ends'][0]-=w['start']
        elif op['type_type']=='DeallocateOp'and s['in']['global_id']==w['old_tile_id']:s['in']=copy.deepcopy(tile)
    p['operations']=ops[:index]+[small,layout,dict(type_type='DeallocateOp',type=dict(**{'in':row},force=False),debug_info='',loc_info='')]+tail
    assert p['operations'][:index]==doc['programs'][0]['operations'][:index]
    return d


main=FunctionType(original.main.__code__,dict(original.main.__globals__,geometry=geometry,expected=expected,__file__=__file__))
if __name__=='__main__':main()

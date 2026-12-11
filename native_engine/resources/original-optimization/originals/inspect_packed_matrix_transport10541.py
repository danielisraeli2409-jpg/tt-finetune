"""Derive a tile-copy packing contract from a pure source layout subgraph.

HOST semantic proof only. This grants no device-layout, lifetime or numerical
acceptance. No checkpoint name, parameter order guess or floating arithmetic.
"""
import argparse,json,math,struct
from pathlib import Path
import numpy as np
from qualify_reporting_followup import sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))


def derive(root):
    allowed={'ToLayoutOp','DeallocateOp','PadOp','ReshapeOp','PermuteOp','ConcatOp'}
    assert all(o['type_type']in allowed for o in root['operations'])and len(root['outputs'])==1
    inputs=root['inputs'];positions={x['global_id']:i for i,x in enumerate(inputs)}
    assert len(positions)==len(inputs)
    specs={x['global_id']:dict(input=i,shape=x['desc']['shape'],operations=[])for i,x in enumerate(inputs)}
    for x in inputs:
        d=x['desc'];mem=d['layout']['memory_desc'];assert len(d['shape'])==2 and d['shape']==d['local_shape']and d['mesh_shape']==[1,1]and d['shard_status']=='Unsharded'
        assert mem['data_type']=='BFloat16'and mem['storage_type']=='Device'and mem['memory_config']==dict(buffer_type='DRAM',tensor_memory_layout='Interleaved')and mem['tile_shape']==dict(x=1,y=1)
    concat=None
    for i,o in enumerate(root['operations']):
        k=o['type_type'];p=o['type']
        if k=='DeallocateOp':continue
        if k=='ConcatOp':assert concat is None and p['dim']==0;concat=p;continue
        s=dict(specs[p['in']['global_id']]);s['operations']=s['operations']+[(k,p)]
        if k=='PadOp':assert struct.pack('<f',p['value'])==b'\0'*4
        if k=='PermuteOp':assert struct.pack('<f',p['pad_value'])==b'\0'*4
        if k=='ToLayoutOp':assert p['dtype']is None and p['layout']=='Tile'
        specs[p['out']['global_id']]=s
    assert concat is not None and concat['out']==root['outputs'][0]
    output=concat['out']['desc'];assert output['shape'][1]==32 and output['shape'][0]%32==0
    result=[];offset=0;words=0
    for x in concat['inputs']:
        s=specs[x['global_id']];rows,cols=s['shape'];i=s['input']
        # Word patterns include +0/-0, infinities and NaN payloads. None of the
        # operations below may numerically reinterpret or canonicalize them.
        original=(np.arange(rows*cols,dtype=np.uint32)*40503+32768).astype(np.uint16).reshape(rows,cols)
        data=original
        for kind,p in s['operations']:
            assert list(data.shape)==p['in']['desc']['shape']
            if kind=='PadOp':
                widths=list(zip(p['padding'][0::2],p['padding'][1::2],strict=True));data=np.pad(data,widths,constant_values=0)
            elif kind=='ReshapeOp':data=data.reshape(p['shape'])
            elif kind=='PermuteOp':data=data.transpose(p['permutation'])
            assert list(data.shape)==p['out']['desc']['shape']
        assert list(data.shape)==x['desc']['shape']and data.shape[1]==32
        padded=np.pad(original,((0,(-rows)%32),(0,(-cols)%32)),constant_values=0)
        tiled=padded.reshape(padded.shape[0]//32,32,padded.shape[1]//32,32).transpose(0,2,1,3).reshape(-1,32,32)
        actual=data.reshape(-1,32,32)
        assert np.array_equal(tiled,actual),'SOURCE_PACK_IS_NOT_DIRECT_PADDED_TILE_ORDER'
        count=len(tiled);result.append(dict(input=i,rows=rows,columns=cols,tiles=count,output_tile_offset=offset,source_tensor=x['global_id'],source_root=inputs[i]['global_id']))
        offset+=count;words+=actual.size
    assert len(result)==len(inputs)and sorted(x['input']for x in result)==list(range(len(inputs)))
    assert offset*1024==math.prod(output['shape'])
    return dict(contract='SOURCE_PROVEN_PADDED_BF16_MATRIX_TILE_CONCAT_V1',copies=result,shape=output['shape'],output_tiles=offset,output_bytes=offset*2048,HOST_raw_words_exact=words,
                runtime_page_stride_must_come_from_actual_TensorAccessorArgs=True,logical_padding_bits=0,all_source_input_order_and_tile_padding_preserved=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--metadata',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists()
    d=read(a.metadata);assert len(d['programs'])==1;report=derive(d['programs'][0]);report.update(metadata=pin(a.metadata),producer=pin(__file__),status='HOST_SYMBOLIC_AND_RAW_WORD_LAYOUT_PROOF;DEVICE_UNTESTED')
    a.output.open('x').write(json.dumps(report,indent=2)+'\n');print('PACK_TILE_COPY_HOST_WORDS_EXACT',report['HOST_raw_words_exact'],'inputs',len(report['copies']),'output bytes',report['output_bytes'])


if __name__=='__main__':main()

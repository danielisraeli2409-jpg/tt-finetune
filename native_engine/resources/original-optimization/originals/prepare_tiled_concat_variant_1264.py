"""Lossless transport-only module variant; unchanged external ABI/math tables."""
import argparse,json,subprocess
from pathlib import Path
from qualify_reporting_followup import sha,save
from combined_safe_program_specs_host_001 import guard
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))

def build(out,image,metadata,descriptor):
    guard();out=Path(out);assert M in out.parents and not out.exists();out.mkdir()
    assert pin(image['path'])==image and pin(metadata['path'])==metadata
    word=read(descriptor);assert word['status']=='HOST_DESCRIPTOR_READY;DEVICE_AND_TRAINING_PENDING'
    for k in ('image','metadata','producer','plan_source'):assert pin(word[k]['path'])==word[k]
    doc=read(metadata['path']);assert len(doc['programs'])==1;p=doc['programs'][0]
    rows,widths=word['rows'],word['widths'];selected=[]
    for index,op in enumerate(p['operations']):
        if op['type_type']!='ConcatOp':continue
        v=op['type'];inputs=v['inputs'];output=v['out']
        if v['dim']!=1 or [t['desc']['shape']for t in inputs]!=[[rows,w]for w in widths]:continue
        assert output['desc']['shape']==[rows,sum(widths)]
        for t in inputs+[output]:
            d=t['desc'];mem=d['layout']['memory_desc']
            assert d['local_shape']==d['shape']and d['mesh_shape']==[1,1]and d['shard_status']=='Unsharded'
            assert mem==dict(data_type='BFloat16',storage_type='Device',tile_shape=dict(x=32,y=32),memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'))
        selected.append(index)
    assert len(selected)==1,'one measured transport boundary per candidate module required'
    tool=M/'tiled-concat-linker-build-1261/concat-linker'
    schema=read(M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json')
    for k in ('raw_BFBS','flatc'):assert pin(schema[k]['path'])==schema[k]
    variant=out/'tiled-concat.ttnn'
    cmd=[str(tool),schema['raw_BFBS']['path'],image['path'],str(variant),str(selected[0]),word['image']['path']]
    done=subprocess.run(cmd,capture_output=True,text=True);(out/'link.log').write_text(done.stdout+done.stderr)
    assert done.returncode==0,done.stderr;proof=json.loads(done.stdout)
    assert proof['all_original_bytes_preserved']and proof['no_original_math_table_reencoding']
    assert variant.read_bytes()[proof['original_payload_offset']:]==Path(image['path']).read_bytes()
    cmd=[schema['flatc']['path'],'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(out),schema['raw_BFBS']['path'],'--',str(variant)]
    subprocess.run(cmd,capture_output=True,check=True)
    decoded=read(variant.with_suffix('.json'));q=decoded['programs'][0];index=selected[0]
    assert q['inputs']==p['inputs']and q['outputs']==p['outputs']
    assert len(q['operations'])==len(p['operations'])+1
    for i,op in enumerate(p['operations']):
        if i!=index:assert op==q['operations'][i+(i>index)],'retained operation changed'
    assert q['operations'][index]['type_type']=='EmptyOp'
    assert q['operations'][index+1]['type_type']=='GenericOp'
    save(out/'PUBLIC_METADATA.json',dict(schema_hash=doc['schema_hash'],programs=[{k:q[k]for k in ('name','inputs','outputs','operations')}]))
    receipt=out/'VARIANT.json'
    save(receipt,dict(status='LOSSLESS_TILED_CONCAT_HOST_PASS;DEVICE_PENDING',original=image,original_metadata=metadata,
        variant=pin(variant),expected_metadata=pin(out/'PUBLIC_METADATA.json'),descriptor=pin(descriptor),
        tool=pin(tool),tool_source=pin(R/'modular_tiled_concat_linker_1261.cpp'),producer=pin(Path(__file__)),
        link_proof=proof,unchanged_external_module_ABI=True,all_other_operations_forwarded_byte_exact=True,
        original_numerical_payloads_modified=False,new_transport_only=True,no_input_mutation=True,
        independent_fresh_output_allocation=True,not_whole_training_or_physical_acceptance=True,trace_replay=False))
    guard();return receipt

def main():
    p=argparse.ArgumentParser()
    for n in ('image','metadata','descriptor','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();print(build(a.output,pin(a.image),pin(a.metadata),a.descriptor),flush=True)
if __name__=='__main__':main()

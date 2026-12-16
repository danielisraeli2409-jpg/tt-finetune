"""Serialize the bounded word-transport descriptor against the qualified schema."""
import argparse, copy, json, subprocess
from pathlib import Path
from tiled_concat_words_1259 import TiledConcatWords
from qualify_reporting_followup import sha, save
from combined_safe_program_specs_host_001 import guard

R=Path(__file__).resolve().parent
M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))

def build(out, rows, widths):
    guard();out=Path(out);assert M in out.parents and not out.exists();out.mkdir()
    plan=TiledConcatWords(rows,tuple(widths));raw=plan.program();count=len(widths)
    template=M/'normalizing-copy-artifacts-001/activation-normalize.json'
    doc=copy.deepcopy(read(template));p=doc['programs'][0]
    old=next(op['type']for op in p['operations']if op['type_type']=='GenericOp')
    def tensor(index, width):
        t=copy.deepcopy(old['io_tensors'][0]);t['global_id']=index
        t['desc']['shape']=t['desc']['local_shape']=[rows,width]
        return t
    inputs=[tensor(i+1,w)for i,w in enumerate(widths)]
    output=tensor(count+1,plan.columns);ios=inputs+[output]
    generic=copy.deepcopy(old);generic['io_tensors']=ios
    descriptor=generic['program'];descriptor['semaphores']=[]
    core=copy.deepcopy(descriptor['cbs'][0]['core_range'])
    descriptor['cbs']=[dict(core_range=core,formats=[dict(buffer_index=v['buffer_index'],dtype='BFloat16',page_size=2048)],
                            total_size=v['total_size'])for v in raw['cb_configs']]
    for kernel,source in zip(descriptor['kernels'],raw['kernels']):
        kernel['source']=source['cpp_source'];kernel['rt_args']=[]
        kernel['common_rt_args']['args']=[dict(arg_type='KernelArgBufferAddressOfTensor',arg=dict(operand_index=i))for i in source['tensor_indices']]
        cta=[dict(arg_type='KernelArgCBBufferIndex',arg=dict(buffer_index=i))for i in range(2)]
        if source['thread_type']=='noc':
            cta += [dict(arg_type='KernelArgTensorAccessorArgs',arg=dict(operand_index=i))for i in range(count+1)]
        kernel['ct_args']['args']=cta
    p.update(name='generic_tiled_concat_words',inputs=ios,outputs=[output],
             operations=[dict(type_type='GenericOp',type=generic,debug_info='experimental raw tiled concat',loc_info='geometry_only_v1')])
    path=out/'word-concat.json';save(path,doc)
    schema=read(M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json')
    for k in ('flatc','raw_BFBS'):assert pin(schema[k]['path'])==schema[k]
    cmd=[schema['flatc']['path'],'--binary','--strict-json','--size-prefixed','-o',str(out),schema['raw_BFBS']['path'],str(path)]
    done=subprocess.run(cmd,capture_output=True,text=True)
    (out/'serialize.log').write_text(done.stdout+done.stderr);assert done.returncode==0,done.stderr
    image=path.with_suffix('.ttnn');assert image.is_file()
    receipt=out/'DESCRIPTOR.json'
    save(receipt,dict(status='HOST_DESCRIPTOR_READY;DEVICE_AND_TRAINING_PENDING',rows=rows,widths=list(widths),
         output_columns=plan.columns,physical_output_bytes=plan.jobs*2048,core_grid=raw['core_range'],
         CB_bytes_per_core=sum(v['total_size']for v in raw['cb_configs']),
         BF16_input_words_preserved_without_FP_arithmetic=True,padding_policy='positive_zero_unused_output_columns',
         image=pin(image),metadata=pin(path),producer=pin(Path(__file__)),plan_source=pin(R/'tiled_concat_words_1259.py'),
         reused_resident_sources=[pin(R.parent/'tt-finetune-release/tt_finetune/kernels/tt_lang_dense_pair_concat.py'),
           pin(R.parent/'tt-finetune-release/tt_finetune/kernels/cpp/dense_pair_concat_reader.cpp')],
         no_model_dispatch=True,trace_replay=False))
    guard();return receipt

def main():
    p=argparse.ArgumentParser();p.add_argument('--rows',type=int,required=True)
    p.add_argument('--width',type=int,action='append',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(build(a.output,a.rows,a.width),flush=True)
if __name__=='__main__':main()

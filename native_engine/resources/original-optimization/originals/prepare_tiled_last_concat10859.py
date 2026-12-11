"""Byte-only last-axis concatenation of BF16 Tile32 DRAM tensors.

No floating arithmetic, reduction, transpose, precision or caller ownership
changes. Irregular column boundaries are gathered through bounded 4KiB/core.
Every valid output word is copied exactly; undefined output padding is zeroed.
"""
import argparse,copy,ctypes,json,math,os,subprocess
from pathlib import Path
from prepare_generic_packed_window_701 import signed_json
from qualify_reporting_followup import sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
GRID=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=10,y=9))])
def geometry(op):
    assert op['type_type']=='ConcatOp';t=op['type'];xs=t['inputs'];y=t['out'];shape=y['desc']['shape'];ndim=len(shape)
    assert ndim>=2 and t['dim']in(-1,ndim-1)and shape[-2]%32==0
    mem=dict(data_type='BFloat16',storage_type='Device',tile_shape=dict(x=32,y=32),memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'))
    for x in xs+[y]:
        d=x['desc'];assert d['layout']['memory_desc']==mem and d['shape']==d['local_shape']and d['shape'][:-1]==shape[:-1]and d['mesh_shape']==[1,1]and d['shard_status']=='Unsharded'
        assert all(type(n)is int and n>0 for n in d['shape']);assert math.prod(d['shape'][:-2])*(d['shape'][-2]//32)*((d['shape'][-1]+31)//32)%8==0,'Incomplete bank-tail contract'
    assert t['memory_config']==mem['memory_config'];widths=[x['desc']['shape'][-1]for x in xs];assert sum(widths)==shape[-1]
    return dict(shape=shape,widths=widths,row_tiles=math.prod(shape[:-2])*(shape[-2]//32),output_columns=shape[-1],output_tile_columns=(shape[-1]+31)//32,output_tiles=math.prod(shape[:-2])*(shape[-2]//32)*((shape[-1]+31)//32),input_tile_columns=[(n+31)//32 for n in widths],physical_padding_contract='Only undefined last-axis padding zeroed;all logical BF16 words copied unchanged')
def source(g):
    n=len(g['widths']);lines=['#include "api/dataflow/dataflow_api.h"','#include "api/compile_time_args.h"','#include "api/core_local_mem.h"','#include "api/dataflow/circular_buffer.h"','#include "api/dataflow/noc.h"','#include "api/tensor/noc_traits.h"','static inline uint32_t face(uint32_t r,uint32_t c){return ((r/16u)*2u+c/16u)*256u+(r%16u)*16u+c%16u;}','void kernel_main(){',' const uint32_t worker=get_absolute_logical_y()*11u+get_absolute_logical_x();',' Noc noc(0);CircularBuffer scratch(0);scratch.reserve_back(1);const uint32_t input_base=scratch.get_write_ptr(),output_base=input_base+2048u;',' volatile tt_l1_ptr uint16_t* input=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(input_base);',' volatile tt_l1_ptr uint16_t* output=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(output_base);']
    for i in range(n+1):lines.append(f' const auto tensor{i}=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<{i},1>(),0>(),get_common_arg_val<uint32_t>({i}));')
    lines +=[f' for(uint32_t tile=worker;tile<{g["output_tiles"]}u;tile+=110u){{',f'  const uint32_t row=tile/{g["output_tile_columns"]}u,column=(tile%{g["output_tile_columns"]}u)*32u;bool copied=false;']
    prefix=0
    for i,(width,nt)in enumerate(zip(g['widths'],g['input_tile_columns'],strict=True)):
        lines +=[f'  if(column>={prefix}u && column+32u<={prefix+width}u && (column-{prefix}u)%32u==0u){{',f'   noc.async_read(tensor{i},CoreLocalMem<uint32_t>(output_base),2048u,{{.page_id=row*{nt}u+(column-{prefix}u)/32u}},{{}});noc.async_read_barrier();copied=true;','  }'];prefix+=width
    lines +=['  if(!copied){','   for(uint32_t k=0;k<1024u;++k)output[k]=0u;'];prefix=0
    for i,(width,nt)in enumerate(zip(g['widths'],g['input_tile_columns'],strict=True)):
        lines +=[f'   if(column<{prefix+width}u && column+32u>{prefix}u){{',f'    uint32_t left=column>{prefix}u?column:{prefix}u;const uint32_t right=column+32u<{prefix+width}u?column+32u:{prefix+width}u;', '    while(left<right){',f'     const uint32_t local=left-{prefix}u,source_tile=local/32u;uint32_t extent=32u-local%32u;if(extent>right-left)extent=right-left;',f'     noc.async_read(tensor{i},CoreLocalMem<uint32_t>(input_base),2048u,{{.page_id=row*{nt}u+source_tile}},{{}});noc.async_read_barrier();','     for(uint32_t r=0;r<32u;++r)for(uint32_t c=0;c<extent;++c)output[face(r,left-column+c)]=input[face(r,local%32u+c)];','     left+=extent;','    }','   }'];prefix+=width
    lines +=['  }',f'  noc.async_write(CoreLocalMem<uint32_t>(output_base),tensor{n},2048u,{{}},{{.page_id=tile}});noc.async_write_barrier();',' }','}'];return '\n'.join(lines)+'\n'
def replacement(op,device):
    g=geometry(op);t=op['type'];y=t['out'];args=lambda kind,values:dict(args=[dict(arg_type=kind,arg=x)for x in values]);n=len(t['inputs'])+1
    ct=args('KernelArgCBBufferIndex',[dict(buffer_index=0)]);ct['args']+=args('KernelArgTensorAccessorArgs',[dict(operand_index=i)for i in range(n)])['args']
    kernel=dict(source=source(g),source_type='SOURCE_CODE',config_type='ReaderKernelConfig',config={},core_ranges=GRID,ct_args=ct,rt_args=[],common_rt_args=args('KernelArgBufferAddressOfTensor',[dict(operand_index=i)for i in range(n)]))
    program=dict(kernels=[kernel],semaphores=[],cbs=[dict(total_size=4096,core_range=GRID,formats=[dict(buffer_index=0,dtype='UInt32',page_size=4096)])])
    out=[dict(type_type='EmptyOp',type=dict(device=device,dtype='BFloat16',layout='Tile',memcfg=t['memory_config'],out=y,shape=g['shape']),debug_info='',loc_info=''),dict(type_type='GenericOp',type=dict(io_tensors=t['inputs']+[y],additional_args_type=[],additional_args=[],program_type='ProgramDescriptor',program=program),debug_info='',loc_info='')]
    return out,g

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--binary-id',type=int,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists();a.output.mkdir()
    b=read(a.parent);p=read(b['program']['path']);new=copy.deepcopy(p);row=next(x for x in new['modules']if x['image']['binary_id']==a.binary_id);before=copy.deepcopy(row);old=read(row['metadata']['path']);root=old['programs'][0]
    choices=[i for i,o in enumerate(root['operations'])if o['type_type']=='ConcatOp'];assert len(choices)==1;index=choices[0];device=next(o['type']['out']for o in root['operations'][:index]if o['type_type']=='GetDeviceOp');ops,g=replacement(root['operations'][index],device)
    schema=read(M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json');flatc,bfbs=schema['flatc']['path'],schema['raw_BFBS']['path'];folder=a.output/'module';folder.mkdir();subprocess.run([flatc,'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(folder),bfbs,'--',row['image']['path']],capture_output=True,check=True)
    container=read(folder/(Path(row['image']['path']).stem+'.json'));raw=container['programs'][0];raw.update(operations=ops,outputs=[],private=False,dylibs=[],semaphore_inputs=[]);container['programs']=[raw];jp=folder/'replacement.json';jp.open('x').write(json.dumps(container,indent=2)+'\n');subprocess.run([flatc,'--binary','--size-prefixed','--filename-ext','ttnn','-o',str(folder),bfbs,str(jp)],capture_output=True,check=True)
    tp=M/'literal-operation-replacement10856/BUILD.json';tool=read(tp);assert pin(tool['helper']['path'])==tool['helper'];image=folder/'candidate.ttnn';done=subprocess.run([tool['helper']['path'],row['image']['path'],str(jp.with_suffix('.ttnn')),str(index),str(image)],capture_output=True,text=True);assert done.returncode==0,done.stderr;receipt=json.loads(done.stdout)
    md=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');lib=ctypes.CDLL(md['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL);lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p;assert lib.tt_modular_program_metadata(os.fsencode(image))==0;observed=json.loads(lib.tt_modular_program_metadata_report());expected=copy.deepcopy(old);expected['programs'][0].setdefault('private',False);expected['programs'][0]['operations'][index:index+1]=ops;assert signed_json(observed['programs'])==signed_json(expected['programs'])
    mp=folder/'metadata.json';mp.open('x').write(json.dumps(observed,indent=2)+'\n');row.update(image=dict(pin(image),binary_id=a.binary_id),metadata=pin(mp));new['experimental_tiled_last_concat']=dict(contract='RAW_BF16_TILE32_LAST_AXIS_CONCAT_V1',scratch_bytes_per_core=4096,all_logical_words_unchanged=True,no_floating_arithmetic=True)
    pp=a.output/'PROGRAM.json';pp.open('x').write(json.dumps(new,indent=2)+'\n');review=dict(parent=pin(a.parent),parent_program=b['program'],candidate_program=pin(pp),producer=pin(__file__),tool=pin(tp),before=before,after=row,operation=index,geometry=g,source=source(g),replacement=ops,receipt=receipt,replacement_binary=pin(jp.with_suffix('.ttnn')),status='HOST_LITERAL_RAW_TRANSPORT_PREPARED;DEVICE_AND_FINAL_STATE_PENDING');rp=a.output/'REVIEW.json';rp.open('x').write(json.dumps(review,indent=2)+'\n');b.update(program=pin(pp),tiled_concat_parent=pin(a.parent),tiled_concat_review=pin(rp));(a.output/'RUN.json').open('x').write(json.dumps(b,indent=2)+'\n');print('TILED_CONCAT_READY',g['shape'],g['widths'],flush=True)
if __name__=='__main__':main()

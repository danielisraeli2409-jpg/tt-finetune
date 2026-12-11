"""Create source-identity prefixes in private device output buffers, without arithmetic."""
import argparse,copy,json,math,subprocess,hashlib
from contextlib import contextmanager
from pathlib import Path
import os
import shutil
from tempfile import TemporaryDirectory

RESOURCES = Path(__file__).resolve().parent / "resources/normalization"
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())


def _verified_inputs():
    manifest = read(RESOURCES / "manifest.json")
    if manifest["schema"] != "ORIGINAL_NATIVE_PRIVATE_INPUT_NORMALIZATION_RESOURCES_V1":
        raise ValueError("Unknown original prefix tool manifest")
    paths = {}
    for name in ("template.json", "schema.bfbs", "flatc", "port-relinker"):
        path = RESOURCES / name
        expected = manifest["files"][name]
        if (path.is_symlink() or path.stat().st_size != expected["bytes"]
                or pin(path)["sha256"] != expected["sha256"]):
            raise ValueError(f"Original prefix tool or descriptor changed: {name}")
        paths[name] = path
    return paths


@contextmanager
def _executable(path, out):
    # Wheel data may have its executable bit stripped. Permissions on the
    # installed package belong to the installer.
    if os.access(path, os.X_OK):
        yield path
        return
    with TemporaryDirectory(dir=out) as directory:
        local = Path(directory) / path.name
        shutil.copyfile(path, local)
        local.chmod(0o700)
        if pin(local)["sha256"] != pin(path)["sha256"]:
            raise ValueError(f"Copied prefix tool changed: {path.name}")
        yield local


def emit(shape,dtype,out):
 item=2 if dtype=='BFloat16'else 4;tile=1024*item
 assert 2<=len(shape)<=4 and all(type(n)is int and n>0 for n in shape) and shape[-1]>=32
 jobs=math.prod(shape[:-2])*math.ceil(shape[-2]/32)*math.ceil(shape[-1]/32);per=math.ceil(jobs/110);assert 0<jobs<2**32
 resources = _verified_inputs()
 doc=read(resources['template.json']);p=doc['programs'][0]
 source=copy.deepcopy(p['inputs'][0]);source['global_id']=1;source['desc'].update(shape=[32,256],local_shape=[32,256]);source['desc']['layout']['memory_desc']['data_type']=dtype
 target=copy.deepcopy(source);target['global_id']=2;target['desc'].update(shape=shape,local_shape=shape)
 generic=copy.deepcopy(p['operations'][0]);g=generic['type'];g['io_tensors']=[source,target];descriptor=g['program']
 reader=copy.deepcopy(descriptor['kernels'][0]);writer=copy.deepcopy(descriptor['kernels'][2]);reader['common_rt_args']['args'][0]['arg']['operand_index']=0;writer['common_rt_args']['args'][0]['arg']['operand_index']=1
 for k in(reader,writer):
  k['ct_args']['args']=[dict(arg_type='KernelArgCBBufferIndex',arg=dict(buffer_index=0)),dict(arg_type='KernelArgTensorAccessorArgs',arg=dict(operand_index=0)),dict(arg_type='KernelArgTensorAccessorArgs',arg=dict(operand_index=1))]
 prefix='#include <cstdint>\n#include "api/compile_time_args.h"\n#include "api/core_local_mem.h"\n#include "api/dataflow/circular_buffer.h"\n#include "api/dataflow/noc.h"\n#include "api/tensor/noc_traits.h"\n'
 reader['source']=prefix+f'''void kernel_main() {{
 Noc noc(0);const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
 const auto input=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,1>(),0>(),get_common_arg_val<uint32_t>(0),{tile});
 CircularBuffer words(get_compile_time_arg_val(0));
 for(uint32_t local=0;local<{per}u;++local){{const uint32_t job=node*{per}u+local;if(job>={jobs}u)continue;
  words.reserve_back(1);auto address=words.get_write_ptr();
  if(job==0){{noc.async_read(input,CoreLocalMem<uint32_t>(address),{tile},{{.page_id=0}},{{}});noc.async_read_barrier();}}
  else{{volatile tt_l1_ptr uint32_t* bits=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);for(uint32_t w=0;w<{tile//4}u;++w)bits[w]=0u;}}
  words.push_back(1);
 }}
}}
'''
 writer['source']=prefix+f'''void kernel_main() {{
 Noc noc(1);const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
 const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,1>(),0>(),get_common_arg_val<uint32_t>(0),{tile});
 CircularBuffer words(get_compile_time_arg_val(0));
 for(uint32_t local=0;local<{per}u;++local){{const uint32_t job=node*{per}u+local;if(job>={jobs}u)continue;
  words.wait_front(1);noc.async_write(CoreLocalMem<uint32_t>(words.get_read_ptr()),output,{tile},{{}},{{.page_id=job}});noc.async_write_barrier();words.pop_front(1);
 }}
}}
'''
 cb=copy.deepcopy(descriptor['cbs'][0]);cb['formats'][0].update(dtype=dtype,page_size=tile);cb['total_size']=tile*2
 descriptor['kernels']=[reader,writer];descriptor['cbs']=[cb]
 generic.update(debug_info='Exact prefix tile copy and positive-zero physical fill; no floating-point operations',loc_info='source-defined-device-initializer-v2')
 device=dict(type_type='GetDeviceOp',type=dict(chip_ids=[0],mesh=dict(x=1,y=1),offset=dict(x=0,y=0),out=dict(global_id=8)),loc_info='source-defined-device-initializer-v2',debug_info='filtered logical leased device')
 empty=dict(type_type='EmptyOp',type=dict(device=dict(global_id=8),dtype=dtype,layout='Tile',memcfg=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'),out=target,shape=shape),loc_info='source-defined-device-initializer-v2',debug_info='fresh private device destination; actual allocator owns capacity')
 p.update(name='source_defined_prefix_private_device_output',inputs=[source],outputs=[target],operations=[device,empty,generic],private=False);doc['mlir']=None
 witness=copy.deepcopy(p);witness.update(name='original_source_toLayout_witness',inputs=[target],outputs=[target],operations=[]);doc['programs'].append(witness)
 out.mkdir();meta=out/'initializer.json';meta.write_text(json.dumps(doc,indent=2)+'\n')
 with _executable(resources['flatc'], out) as flatc:
  subprocess.run([flatc,'--binary','--strict-json','--size-prefixed','-o',out,resources['schema.bfbs'],meta],check=True,capture_output=True)
 with _executable(resources['port-relinker'], out) as verifier:
  subprocess.run([verifier,out/'initializer.ttnn','verify'],check=True,capture_output=True)
 return dict(shape=shape,dtype=dtype,physical_tiles=jobs,physical_bytes=jobs*tile,per_core_CB_bytes=2*tile,image=pin(out/'initializer.ttnn'),metadata=pin(meta),no_compute_kernel_or_floating_point_operation=True,hardware_qualification='PENDING')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--shape',type=int,nargs='+',required=True);p.add_argument('--dtype',choices=['BFloat16','Float32'],default='BFloat16');p.add_argument('--output',type=Path,required=True);a=p.parse_args();row=emit(a.shape,a.dtype,a.output);(a.output/'BUILD.json').write_text(json.dumps(dict(row,producer=pin(__file__)),indent=2)+'\n');print('PRIVATE_DEVICE_PREFIX_MODULE_EMITTED;PHYSICAL_WORD_COMPONENT_PENDING',a.shape)

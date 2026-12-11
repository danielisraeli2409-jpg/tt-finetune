"""Materialize private physical copies before consuming retained exact values.

This does not waive the earlier public-alias/write rejection: every imported
value is isolated before the original consumer. Original operations, private
programs, outer schedule, completion and input generations stay literal.
"""
import argparse,copy,ctypes,json,math,os,subprocess
from pathlib import Path
from prepare_generic_packed_window_701 import signed_json
from backward_shared_concat_4725 import refs
from qualify_reporting_followup import sha
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
pin=lambda p:dict(path=str(p),sha256=sha(p))
GRID=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=10,y=9))])

def source(tiles,page_bytes=2048):
    assert page_bytes in (2048,4096)
    return '''#include "api/dataflow/dataflow_api.h"
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main(){
 const uint32_t worker=get_absolute_logical_y()*11u+get_absolute_logical_x();
 const auto input=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,1>(),0>(),get_common_arg_val<uint32_t>(0));
 const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,1>(),0>(),get_common_arg_val<uint32_t>(1));
 Noc noc(0);CircularBuffer scratch(0);scratch.reserve_back(1);const uint32_t base=scratch.get_write_ptr();
 for(uint32_t tile=worker;tile<@TILES@u;tile+=110u){
  noc.async_read(input,CoreLocalMem<uint32_t>(base),@PAGE_BYTES@u,{.page_id=tile},{});noc.async_read_barrier();
  noc.async_write(CoreLocalMem<uint32_t>(base),output,@PAGE_BYTES@u,{},{.page_id=tile});noc.async_write_barrier();
 }
}
'''.replace('@TILES@',str(tiles)).replace('@PAGE_BYTES@',str(page_bytes))

def prefix(root,extra):
    result=copy.deepcopy(root);result.update(outputs=[],operations=[],private=False,dylibs=[],semaphore_inputs=[])
    occupied={x['global_id']for x in refs(root)};fresh=max(occupied)+1;device=fresh;fresh+=1
    ops=[dict(type_type='GetDeviceOp',type=dict(chip_ids=[0],mesh=dict(x=1,y=1),offset=dict(x=0,y=0),out=dict(global_id=device)),debug_info='',loc_info='')]
    certificates=[]
    for i,tensor in enumerate(result['inputs']):
        old=copy.deepcopy(tensor)
        if old['global_id']not in extra:continue
        d=old['desc'];s=d['shape'];mem=d['layout']['memory_desc']
        assert 2<=len(s)<=4 and s==d['local_shape']and all(type(x)is int and x>0 for x in s)
        assert d['mesh_shape']==[1,1]and d['shard_status']=='Unsharded'
        assert mem['data_type']in ('BFloat16','Float32')
        assert mem==dict(data_type=mem['data_type'],storage_type='Device',tile_shape=dict(x=32,y=32),memory_config=dict(buffer_type='DRAM',tensor_memory_layout='Interleaved'))
        page_bytes=2048 if mem['data_type']=='BFloat16'else 4096
        tiles=math.prod(s[:-2])*((s[-2]+31)//32)*((s[-1]+31)//32);assert tiles%8==0,'unwritten bank tails require a separate contract'
        tensor['global_id']=fresh;fresh+=1
        ops.append(dict(type_type='EmptyOp',type=dict(device=dict(global_id=device),dtype=mem['data_type'],layout='Tile',memcfg=mem['memory_config'],out=old,shape=s),debug_info='',loc_info=''))
        args=lambda kind,values:dict(args=[dict(arg_type=kind,arg=x)for x in values])
        ct=args('KernelArgCBBufferIndex',[dict(buffer_index=0)]);ct['args']+=args('KernelArgTensorAccessorArgs',[dict(operand_index=0),dict(operand_index=1)])['args']
        kernel=dict(source=source(tiles,page_bytes),source_type='SOURCE_CODE',config_type='ReaderKernelConfig',config={},core_ranges=GRID,ct_args=ct,rt_args=[],common_rt_args=args('KernelArgBufferAddressOfTensor',[dict(operand_index=0),dict(operand_index=1)]))
        program=dict(kernels=[kernel],semaphores=[],cbs=[dict(total_size=4096,core_range=GRID,formats=[dict(buffer_index=0,dtype='UInt32',page_size=4096)])])
        ops.append(dict(type_type='GenericOp',type=dict(io_tensors=[copy.deepcopy(tensor),old],additional_args_type=[],additional_args=[],program_type='ProgramDescriptor',program=program),debug_info='',loc_info=''))
        assigned=[j for worker in range(110)for j in range(worker,tiles,110)];assert sorted(assigned)==list(range(tiles))
        assert tensor['global_id']not in occupied and tensor['global_id']!=old['global_id']
        certificates.append(dict(port=i,source_id=tensor['global_id'],isolated_id=old['global_id'],tiles=tiles,physical_bytes=tiles*page_bytes,no_floating_operations=True,unique_complete_write=True,private_CB_bytes_per_core=4096))
    result['operations']=ops
    assert {x['isolated_id']for x in certificates}==set(extra)
    return result,certificates

def required_copies(program,patches):
    from pure_tiled_writer_contract10630 import activate
    activate()
    from exact_caller_values_5967 import ExactCallerValues
    from decoder_retention_effects_4068 import instantiate
    docs={m['image']['binary_id']:read(m['metadata']['path'])for m in program['modules']}
    engine=ExactCallerValues(program,docs);result={};checks=[]
    for bid,patch in patches.items():
        if not patch['extra_inputs']:continue
        root=docs[int(bid)]['programs'][0];n=len(root['inputs'])-len(patch['extra_inputs'])
        args=[{('ISOLATION_PORT',i)}for i in range(len(root['inputs']))]
        writes=instantiate(engine.effects[int(bid),0]['writes'],args,('ISOLATION_CHECK',int(bid)))
        public={x['global_id']for x in root['outputs']};copies=[]
        for port,x in enumerate(root['inputs'][n:],n):
            written=bool(args[port]&writes);is_public=x['global_id']in public
            if written or is_public:copies.append(x['global_id'])
            checks.append(dict(binary=int(bid),port=port,gid=x['global_id'],possibly_written=written,original_public_return=is_public,copy_required=written or is_public))
        result[int(bid)]=copies
    return result,checks

def expected_metadata(old,pre):
    new=copy.deepcopy(old);root=new['programs'][0];root['inputs']=pre['inputs'];root['operations']=pre['operations']+root['operations']
    for program in new['programs']:program.setdefault('private',False)
    return new

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binding',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists();a.output.mkdir()
    binding=read(a.binding);run=read(binding['gradient_reuse_lowering']['path']);old=read(binding['program']['path']);new=copy.deepcopy(old)
    buildp=M/'private-import-prefix-tool10745/BUILD.json';tool=read(buildp);assert pin(tool['helper']['path'])==tool['helper']
    schema=read(M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json');flatc,bfbs=schema['flatc']['path'],schema['raw_BFBS']['path']
    mt=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');lib=ctypes.CDLL(mt['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL);lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    required,effect_checks=required_copies(old,run['patches'])
    changes=[]
    for row in new['modules']:
        bid=row['image']['binary_id'];patch=run['patches'].get(str(bid))
        if not patch or not patch['extra_inputs']:continue
        before=copy.deepcopy(row);d=read(row['metadata']['path']);pre,certs=prefix(d['programs'][0],required[bid]);directory=a.output/f'module-{bid}';directory.mkdir()
        subprocess.run([flatc,'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(directory),bfbs,'--',row['image']['path']],check=True,capture_output=True)
        container=read(directory/(Path(row['image']['path']).stem+'.json'));raw=container['programs'][0];raw['inputs']=pre['inputs'];raw['operations']=pre['operations'];raw.update(outputs=[],private=False,dylibs=[],semaphore_inputs=[]);container['programs']=[raw]
        jp=directory/'prefix.json';jp.open('x').write(json.dumps(container,indent=2)+'\n');subprocess.run([flatc,'--binary','--size-prefixed','--filename-ext','ttnn','-o',str(directory),bfbs,str(jp)],check=True,capture_output=True)
        image=directory/'isolated.ttnn';process=subprocess.run([tool['helper']['path'],row['image']['path'],str(jp.with_suffix('.ttnn')),str(image)],text=True,capture_output=True);assert process.returncode==0,process.stderr;receipt=json.loads(process.stdout)
        assert lib.tt_modular_program_metadata(os.fsencode(image))==0;actual=json.loads(lib.tt_modular_program_metadata_report());wanted=expected_metadata(d,pre)
        assert signed_json(actual['programs'])==signed_json(wanted['programs'])
        mp=directory/'metadata.json';mp.open('x').write(json.dumps(actual,indent=2)+'\n');row.update(image=dict(pin(image),binary_id=bid),metadata=pin(mp));changes.append(dict(before=before,after=copy.deepcopy(row),prefix_image=pin(jp.with_suffix('.ttnn')),prefix_json=pin(jp),certificates=certs,receipt=receipt))
    assert changes
    new['experimental_private_import_isolation']=dict(contract='BYTE_EXACT_FRESH_OWNER_BEFORE_RETAINED_CONSUMER_V1',all_potentially_written_or_public_imports_copied=True,uncopied_imports_private_and_source_readonly=True,original_outer_schedule_and_kept_numerical_operations_unchanged=True,no_alias_waiver=True)
    pp=a.output/'PROGRAM.json';pp.open('x').write(json.dumps(new,indent=2)+'\n');report=dict(parent=pin(a.binding),parent_program=binding['program'],candidate_program=pin(pp),producer=pin(__file__),tool=pin(buildp),changes=changes,effect_checks=effect_checks,status='HOST_SOURCE_PROVEN_PRIVATE_COPIES;DEVICE_UNTESTED')
    rp=a.output/'ISOLATION_REVIEW.json';rp.open('x').write(json.dumps(report,indent=2)+'\n');binding.update(program=pin(pp),private_import_parent=pin(a.binding),private_import_review=pin(rp));(a.output/'RUN.json').open('x').write(json.dumps(binding,indent=2)+'\n');print('PRIVATE_IMPORT_PREFIX_READY',len(changes),'modules',flush=True)

if __name__=='__main__':main()

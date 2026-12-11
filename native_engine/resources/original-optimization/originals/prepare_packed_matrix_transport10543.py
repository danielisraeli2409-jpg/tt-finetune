"""Isolated byte-only fusion of a proven padded-matrix tile concatenation.

Reuse SDK accessors with actual aligned page sizes, bounded private scratch,
and standard queue ordering. No numerical operation or datatype conversion.
"""
import argparse,copy,ctypes,json,os,subprocess
from pathlib import Path
from inspect_packed_matrix_transport10541 import derive,read,pin,R,M
from prepare_generic_packed_window_701 import signed_json


def reader_source(copies):
    n=len(copies);lines=['''#include "api/dataflow/dataflow_api.h"
#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
// Byte-only physical packing; no floating arithmetic or precision conversion.
template<class Input,class Output>
__attribute__((noinline)) void copy_matrix_tiles(const Input& input,const Output& output,
    uint32_t rows,uint32_t columns,uint32_t output_tile_base,uint32_t worker,
    uint32_t scratch_base,Noc& noc) {
    const uint32_t column_tiles=(columns+31u)/32u;
    const uint32_t count=((rows+31u)/32u)*column_tiles;
    volatile tt_l1_ptr uint16_t* packed=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch_base);
    volatile tt_l1_ptr uint16_t* cached=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch_base+2048);
    // Global output ordinal distributes even small matrices over the grid.
    for(uint32_t tile=(worker+110u-(output_tile_base%110u))%110u;tile<count;tile+=110u) {
        const uint32_t row_base=(tile/column_tiles)*32u,col_base=(tile%column_tiles)*32u;
        const uint32_t valid_columns=(columns-col_base)<32u?(columns-col_base):32u;
        for(uint32_t row=0;row<32u&&row_base+row<rows;++row) {
            noc.async_read(input,CoreLocalMem<uint32_t>(scratch_base+2048u+row*64u),valid_columns*2u,
                {.page_id=row_base+row,.offset_bytes=col_base*2u},{});
        }
        noc.async_read_barrier();
        for(uint32_t row=0;row<32u;++row)for(uint32_t col=0;col<32u;++col) {
            const uint32_t face=((row/16u)*2u+col/16u)*256u+(row%16u)*16u+col%16u;
            packed[face]=(row_base+row<rows&&col<valid_columns)?cached[row*32u+col]:uint16_t(0);
        }
        noc.async_write(CoreLocalMem<uint32_t>(scratch_base),output,2048u,{},{.page_id=output_tile_base+tile});
        noc.async_write_barrier();
    }
}
void kernel_main() {
    const uint32_t worker=get_absolute_logical_y()*11u+get_absolute_logical_x();
    Noc noc(0);CircularBuffer scratch(0);scratch.reserve_back(1);
    const uint32_t base=scratch.get_write_ptr();
''']
    # Omit explicit page_size: the SDK encodes the ACTUAL aligned buffer-page
    # size in TensorAccessorArgs. Never assume row stride from logical width.
    def acc(i):return f'TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<{i},1>(),0>(),get_common_arg_val<uint32_t>({i}))'
    lines.append(f'    const auto target={acc(n)};\n')
    for i,c in enumerate(copies):
        lines.append(f'    const auto input_{i}={acc(i)};\n')
        lines.append(f'    copy_matrix_tiles(input_{i},target,{c["rows"]}u,{c["columns"]}u,{c["output_tile_offset"]}u,worker,base,noc);\n')
    lines.append('}\n');return ''.join(lines)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binding',type=Path,required=True);ap.add_argument('--binary-id',type=int,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists()
    binding=read(a.binding);old=read(binding['program']['path']);module=next(x for x in old['modules']if x['image']['binary_id']==a.binary_id);metadata=read(module['metadata']['path']);assert len(metadata['programs'])==1
    proof=derive(metadata['programs'][0]);a.output.mkdir()
    schema_pin=M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json';schema=read(schema_pin)
    for key in ('flatc','raw_BFBS','runtime'):assert pin(schema[key]['path'])==schema[key]
    flatc,bfbs=schema['flatc']['path'],schema['raw_BFBS']['path']
    def decode(path):
        subprocess.run([flatc,'--json','--strict-json','--defaults-json','--size-prefixed','-o',str(a.output),bfbs,'--',str(path)],check=True,capture_output=True)
        return read(a.output/(path.stem+'.json'))
    before=decode(Path(module['image']['path']));changed=copy.deepcopy(before);root=changed['programs'][0];assert signed_json(root['inputs'])==signed_json(metadata['programs'][0]['inputs'])
    original_root=copy.deepcopy(root);output=root['outputs'][0];mem=output['desc']['layout']['memory_desc'];device_id=max(x['global_id']for x in root['inputs']+root['outputs'])+1
    operations=[dict(type_type='GetDeviceOp',type=dict(chip_ids=[0],mesh=dict(x=1,y=1),offset=dict(x=0,y=0),out=dict(global_id=device_id)),debug_info='',loc_info=''),
                dict(type_type='EmptyOp',type=dict(device=dict(global_id=device_id),dtype='BFloat16',layout='Tile',memcfg=mem['memory_config'],out=output,shape=proof['shape']),debug_info='',loc_info='')]
    grid=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=10,y=9))]);source_files=[];groups=[]
    args=lambda kind,values:dict(args=[dict(arg_type=kind,arg=value)for value in values])
    for start in range(0,len(proof['copies']),64):
        copies=proof['copies'][start:start+64];refs=[root['inputs'][c['input']]for c in copies]+[output];n=len(copies)
        src=reader_source(copies);path=a.output/f'pack-group-{len(groups)}.cpp';path.open('x').write(src);source_files.append(pin(path))
        ct=args('KernelArgCBBufferIndex',[dict(buffer_index=0)]);ct['args']+=args('KernelArgTensorAccessorArgs',[dict(operand_index=i)for i in range(n+1)])['args']
        kernel=dict(source=src,source_type='SOURCE_CODE',config_type='ReaderKernelConfig',config={},core_ranges=grid,ct_args=ct,rt_args=[],common_rt_args=args('KernelArgBufferAddressOfTensor',[dict(operand_index=i)for i in range(n+1)]))
        program=dict(kernels=[kernel],semaphores=[],cbs=[dict(total_size=4096,core_range=grid,formats=[dict(buffer_index=0,dtype='UInt32',page_size=4096)])])
        op=dict(type_type='GenericOp',type=dict(io_tensors=refs,additional_args_type=[],additional_args=[],program_type='ProgramDescriptor',program=program),debug_info='',loc_info='')
        operations.append(op);groups.append(dict(inputs=[c['input']for c in copies],tiles=sum(c['tiles']for c in copies),source=pin(path)))
    # Preserve original caller-input release operations, in their source order.
    ids={x['global_id']for x in root['inputs']}
    kept=[o for o in root['operations']if o['type_type']=='DeallocateOp'and o['type']['in']['global_id']in ids]
    assert len(kept)==len(ids);operations+=kept;root['operations']=operations
    inverse=copy.deepcopy(changed);inverse['programs'][0]['operations']=before['programs'][0]['operations'];assert signed_json(inverse)==signed_json(before)
    jp=a.output/'packed-copy.json';jp.open('x').write(json.dumps(changed,indent=2)+'\n')
    subprocess.run([flatc,'--binary','--size-prefixed','--filename-ext','ttnn','-o',str(a.output),bfbs,str(jp)],check=True,capture_output=True)
    image=a.output/'packed-copy.ttnn';actual=decode(image);assert signed_json(actual)==signed_json(changed)
    meta_tool=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');assert pin(meta_tool['helper']['path'])==meta_tool['helper']
    lib=ctypes.CDLL(meta_tool['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL);lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
    assert lib.tt_modular_program_metadata(os.fsencode(image))==0;observed=json.loads(lib.tt_modular_program_metadata_report())
    # The SDK metadata view omits non-execution Program debug/dylib/mesh fields.
    # Full raw-schema roundtrip equality was checked above; compare the same
    # original SDK view here, retaining every represented field and operation.
    sdk_expected=copy.deepcopy(metadata['programs']);sdk_expected[0]['operations']=changed['programs'][0]['operations']
    assert signed_json(observed['programs'])==signed_json(sdk_expected)
    mp=a.output/'metadata.json';mp.open('x').write(json.dumps(observed,indent=2)+'\n')
    new=copy.deepcopy(old);replacement=copy.deepcopy(module);replacement.update(image=dict(pin(image),binary_id=a.binary_id),metadata=pin(mp));new['modules']=[replacement if x==module else x for x in new['modules']]
    new['experimental_byte_only_packed_transport']=dict(contract=proof['contract'],pure_layout_only=True,no_arithmetic_precision_or_state_order_change=True,private_scratch_per_core_bytes=4096)
    pp=a.output/'PROGRAM.json';pp.open('x').write(json.dumps(new,indent=2)+'\n')
    report=dict(status='HOST_WORD_PROVEN_PACKED_COPY;DEVICE_UNTESTED',parent=pin(a.binding),parent_program=binding['program'],candidate_program=pin(pp),original_module=module,candidate_module=replacement,HOST_word_proof=proof,groups=groups,source_files=source_files,producer=pin(__file__),proof_generator=pin(R/'inspect_packed_matrix_transport10541.py'),schema_binding=pin(schema_pin),metadata_tool=pin(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json'),all_non_layout_source_modules_and_input_release_operations_unchanged=True,no_reference_or_model_name_special_case=True)
    rp=a.output/'PACK_TRANSPORT_REVIEW.json';rp.open('x').write(json.dumps(report,indent=2)+'\n');binding.update(program=pin(pp),pack_transport_parent=pin(a.binding),pack_transport_review=pin(rp));(a.output/'RUN.json').open('x').write(json.dumps(binding,indent=2)+'\n')
    print('PACKED_BYTE_COPY_HOST_READY',len(groups),'bounded programs',proof['HOST_raw_words_exact'],'HOST words',flush=True)


if __name__=='__main__':main()

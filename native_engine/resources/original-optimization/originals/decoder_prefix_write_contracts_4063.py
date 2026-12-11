"""Scoped DMA/full-write contracts for a literal-prefix retention analysis.

Regenerate known qualified writers; never infer readonly from IO position or
comments alone. This grants no allocator alias permissions and edits no graph.
Unknown owners stay unproved. The existing head-sharing proof is untouched.
"""
import hashlib,json,math,re
from pathlib import Path
from qualify_reporting_followup import save,sha
from modular_shared_value_analysis_002 import tensor_ids
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))

def core_nodes(kernel,width=11):
    result=set()
    for r in kernel['core_ranges']['core_ranges']:
        a,b=r['start_coord'],r['end_coord']
        for y in range(a['y'],b['y']+1):
            for x in range(a['x'],b['x']+1):result.add(width*y+x)
    return result

def footprint(ref):
    d=ref['desc'];shape=d['local_shape'];mem=d['layout']['memory_desc']
    assert mem['storage_type']=='Device'and mem['tile_shape']=={'x':32,'y':32}
    assert all(x%32==0 for x in shape[-2:])
    item={'BFloat16':2,'Float32':4}[mem['data_type']]
    return math.prod(shape)//1024,item*1024

def source_ports(source):
    return set(map(int,re.findall(r'get_tensor_accessor_args_cta_offset<\s*(\d+)\s*,',source)))


TTLANG_COMPLETE_WRITER_TEMPLATE='#include <cstdint>\n#include "api/compile_time_args.h"\n#include "api/core_local_mem.h"\n#include "api/dataflow/circular_buffer.h"\n#include "api/dataflow/dataflow_api.h"\n#include "api/dataflow/endpoints.h"\n#include "api/dataflow/noc.h"\n#include "api/tensor/noc_traits.h"\n#include "tools/profiler/kernel_profiler.hpp"\nvoid kernel_main() {\n  Noc noc1(1);\n  int8_t v1 = 1;\n  int32_t v2 = 0;\n  int32_t v3 = 2048;\n  int32_t v4 = 1;\n  size_t v5 = 1;\n  size_t v6 = 0;\n  size_t v7 = @v7@;\n  size_t v8 = @v8@;\n  size_t v9 = @v9@;\n  size_t v10 = @v10@;\n  CircularBuffer cb_ctarg_2(get_compile_time_arg_val(2));\n  size_t v11 = get_absolute_logical_x();\n  size_t v12 = get_absolute_logical_y();\n  size_t v13 = v12 * v9;\n  size_t v14 = v13 + v11;\n  for (size_t i15 = v6; i15 < v10; i15 += v5) {\n    size_t v16 = v14 * v10;\n    size_t v17 = v16 + i15;\n    ptrdiff_t v18 = (ptrdiff_t) v17;\n    ptrdiff_t v19 = (ptrdiff_t) v7;\n    bool v20 = v18 < v19;\n    if (v20) {\n      size_t v21 = v17 / v8;\n      size_t v22 = v21 * v8;\n      size_t v23 = v17 - v22;\n      cb_ctarg_2.wait_front(v4);\n      int32_t v24 = get_common_arg_val<uint32_t>(v6);\n      auto tensor_accessor_args_0 = TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2, 3>(), 0>();\n      TensorAccessor v25 = TensorAccessor(tensor_accessor_args_0, v24, v3);\n      size_t v26 = v21 * v8;\n      size_t v27 = v26 + v23;\n      ptrdiff_t v28 = (ptrdiff_t) v27;\n      int32_t v29 = (int32_t) v28;\n      noc1.async_write(CoreLocalMem<uint32_t>(cb_ctarg_2.get_read_ptr()), v25, v25.get_aligned_page_size(), {} , {.page_id = static_cast<uint32_t>(v29)});\n      noc1.async_write_barrier();\n      cb_ctarg_2.pop_front(v4);\n    }\n  }\n  return;\n}\n\n'

def contract(op):
    p=op['type'];kernels=p['program']['kernels'];assert len(kernels)==3
    reader,compute,writer=kernels
    assert compute['config_type']=='ComputeKernelConfig'
    r,c,w=(k['source']for k in kernels);read_ports=source_ports(r);write_ports=source_ports(w)
    assert len(write_ports)==1 and not source_ports(c)
    assert not(read_ports&write_ports)
    assert not re.search(r'(?:\.async_write\s*\(|\bnoc_async_write\s*\()',r),'UNQUALIFIED_READER_EXTERNAL_WRITE'
    assert not re.search(r'(?:\.async_read\s*\(|\bnoc_async_read\s*\()',w),'WRITER_READS_EXTERNAL_STATE'
    output,=write_ports;ref=p['io_tensors'][output];pages,page_bytes=footprint(ref)
    assert read_ports|write_ports<=set(range(len(p['io_tensors'])))
    unused_ports=set(range(len(p['io_tensors'])))-(read_ports|write_ports)
    nodes=core_nodes(writer)
    if len(p['io_tensors'])==2:
        from tiled_reshape_scatter_3800 import program as scatter
        a,b=[x['desc']['shape']for x in p['io_tensors']];kind=p['io_tensors'][0]['desc']['layout']['memory_desc']['data_type']
        expected,proof=scatter(a,b,kind)
        assert [k['cpp_source']for k in expected['kernels']]==[r,c,w],'NOT_LITERAL_RAW_TILED_RESHAPE'
        assert read_ports=={0}and output==1 and nodes==set(range(110))
        assert math.prod(a)==math.prod(b)and all(x%32==0 for x in a+b)
        owner='QUALIFIED_RAW_TILED_RESHAPE_BIJECTIVE_FACE_ROW_WRITER'
    elif 'size_t v7 = 'in w:
        values={name:int(re.search(r'size_t '+name+r' = (\d+);',w)[1])for name in ('v7','v8','v9','v10')}
        expected=TTLANG_COMPLETE_WRITER_TEMPLATE
        for name,value in values.items():expected=expected.replace('@'+name+'@',str(value))
        assert expected==w,'UNKNOWN_GENERATED_WRITER_CONTROL_OR_ADDRESS_EXPRESSION'
        assert output==2 and page_bytes==2048 and values['v7']==pages
        assert values['v8']==ref['desc']['local_shape'][-1]//32
        owners=core_nodes(writer,values['v9']);per=values['v10']
        coverage=[node*per+local for node in owners for local in range(per)if node*per+local<pages]
        assert sorted(coverage)==list(range(pages)),'GENERATED_WRITER_HOLE_OR_DUPLICATE'
        owner='QUALIFIED_TTLANG_TILED_BINARY_COMPLETE_WRITER'
    elif w.startswith('// Final BF16 writer for the exact resident RMSNorm forward qualifier.'):

        fields={name:re.search(r'constexpr (?:uint32_t|bool) '+name+r'\s*=\s*(\w+)\s*;',w)[1]for name in (
            'cb_output','output_tiles','published_block_tiles','replicate_scalar','output_stage','token_tiles','tile_bytes')}
        assert fields['replicate_scalar']=='false'and int(fields['output_stage'])!=10
        pos=int(re.search(r'get_common_arg_val<uint32_t>\((\d+)\)',w)[1])
        source=R/'source560-phased-head-schedule-001/source-qualified-001/tt_finetune/kernels/cpp/rmsnorm_forward_writer.cpp'
        expected=source.read_text()
        names={'WRITER_CB_ID':'cb_output','WRITER_TILES':'output_tiles','WRITER_BLOCK_TILES':'published_block_tiles',
            'REPLICATE_SCALAR':'replicate_scalar','OUTPUT_STAGE':'output_stage','TOKEN_TILES':'token_tiles','OUTPUT_TILE_BYTES':'tile_bytes'}
        for marker,key in names.items():expected=expected.replace('@'+marker+'@',fields[key])
        expected=expected.replace('@OUTPUT_POSITION@',str(pos)).replace('@OUTPUT_TENSOR_INDEX@',str(output))
        assert expected==w,'RMS_WRITER_NOT_LITERAL_QUALIFIED_TEMPLATE'
        reader_source=source.with_name('rmsnorm_forward_reader.cpp')
        template=reader_source.read_text();pattern='';position=0;seen=set()
        for match in re.finditer(r'@([A-Z0-9_]+)@',template):
            pattern+=re.escape(template[position:match.start()]);key=match[1]
            pattern+=f'(?P={key})'if key in seen else f'(?P<{key}>[0-9A-Za-z_]+)'
            seen.add(key);position=match.end()
        pattern+=re.escape(template[position:])
        assert re.fullmatch(pattern,r),'RMS_READER_NOT_LITERAL_QUALIFIED_TEMPLATE'

        rows,width=int(fields['token_tiles']),int(fields['output_tiles'])
        assert rows*width==pages and int(fields['tile_bytes'])==page_bytes
        assert set(range(rows))<=nodes,'MISSING_RMS_OUTPUT_ROW_OWNER'
        owner='QUALIFIED_RMSNORM_FORWARD_WRITER_TEMPLATE'
    else:
        from tt_finetune.kernels.tt_lang_projection_epilogue import ProjectionEpiloguePlan
        from tt_finetune.kernels.tt_lang_program_composition import _rebase_tensor_accessor_cta_offsets
        shape=ref['desc']['shape'];assert len(shape)==2 and len(p['io_tensors'])==3
        half=int(re.search(r'constant\[i\]=(\d+)u;',r)[1])
        import struct
        scale=struct.unpack('<f',struct.pack('<I',half<<16))[0]
        generated=ProjectionEpiloguePlan(*shape,scale).program()
        _rebase_tensor_accessor_cta_offsets(generated['kernels'],old_offset=6,new_offset=6)
        assert [k['cpp_source']for k in generated['kernels']]==[r,c,w],'NOT_LITERAL_QUALIFIED_PROJECTION_EPILOGUE'
        assert generated['num_tensors']==3 and output==2 and page_bytes==2048
        per=ProjectionEpiloguePlan(*shape,scale).jobs_per_core
        coverage=[node*per+local for node in nodes for local in range(per)if node*per+local<pages]
        assert sorted(coverage)==list(range(pages)),'PROJECTION_OUTPUT_COVERAGE_OR_DUPLICATE_OWNER'
        owner='QUALIFIED_PROJECTION_EPILOGUE_GENERATED_PROGRAM'
    return dict(owner=owner,reads=sorted(read_ports),writes=[output],unused_ports=sorted(unused_ports),write_only_full_physical_tile_output=True,
        output_global_id=ref['global_id'],output_pages=pages,page_bytes=page_bytes,
        original_sources_sha256=[hashlib.sha256(s.encode()).hexdigest()for s in(r,c,w)],
        no_allocator_alias_or_readonly_permission=True)

def main():
    data=read(M/'DECODER_PREFIX_RETENTION_CENSUS_4060.json');rows=[]
    for row in data['cases']:
        doc=read(row['producer']['metadata']['path']);root=doc['programs'][0];proofs=[];unknown=[]
        for i,op in enumerate(root['operations'][:row['first_distinct_producer_operation']]):
            if op['type_type']!='GenericOp':continue
            try:proofs.append(dict(operation=i,**contract(op)))
            except (AssertionError,KeyError,AttributeError,TypeError,ValueError)as e:unknown.append(dict(operation=i,reason=repr(e)))
        rows.append(dict(checkpoint=row['model'],run=row['run'],verified_Generic_writers=proofs,unknown=unknown,
            all_prefix_Generic_contracts_known=not unknown,retention_accepted=False))
    # Confirm that the old accepted head-retention modules lack the newly
    # discovered optional-output alias case. Do not invalidate old evidence.
    old=M/'adaptive-shared-values-b4-plans-041/scaling-b4-ordinary-run24-001/SHARING_001.json';head=read(old);old_checks=[]
    for variant in head['variants']:
        proof=read(variant['proof']['path']);doc=read(proof['original_metadata']['path'])
        operations=[o for p in doc['programs']for o in p['operations']if o['type_type']in('MatmulOp','LinearOp')]
        assert all(o['type'].get('optional_output_tensor')is None for o in operations)
        old_checks.append(dict(binary_id=variant['binary_id'],metadata=proof['original_metadata'],optional_destination_writes=0))
    save(M/'DECODER_PREFIX_WRITE_CONTRACTS_4063.json',dict(status='SCOPED_QUALIFIED_WRITER_CONTRACT_CENSUS;RETENTION_NOT_ACCEPTED',
        cases=rows,existing_accepted_head_sharing=pin(old),head_optional_output_scope_checks=old_checks,
        producer=pin(Path(__file__)),no_device_compilation_training_or_production_edits=True))
    for r in rows:print(r['checkpoint'],len(r['verified_Generic_writers']),'known',len(r['unknown']),'UNKNOWN',r['unknown'][:2])
if __name__=='__main__':main()

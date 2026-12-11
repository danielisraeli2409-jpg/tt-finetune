"""Reconnect the existing exact range owner to a source-bound Native module.

HOST serialization only. External tensors and all arithmetic/precision remain
literal; four disjoint page ranges reuse three smaller private work tensors.
"""
import copy, hashlib, json, subprocess
from pathlib import Path

R=Path(__file__).resolve().parent
M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text())
def pin(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def main():
    out=M/'opt90-bounded-optimizer-native12268';assert not out.exists();out.mkdir()
    host=M/'opt90-bounded-optimizer-HOST12266'
    plan=read(host/'PLAN.json');assert plan['no_device_opened'] and plan['programs']==16
    raw=read(host/'PROGRAMS.json');proof=read(host/'ADDRESS_PROOF.json')
    assert len(raw)==len(proof)==16 and all(x['compute_CPP_and_CB_metadata_unchanged']for x in proof)
    binding_path=M/'hard30-case01-small-L1-bound12086/RESULT.json'
    binding=read(binding_path);parent_path=Path(binding['program']['path']);program=read(parent_path)
    chosen=[x for x in program['modules']if x['image']['binary_id']==515];assert len(chosen)==1
    old=chosen[0];metadata=read(old['metadata']['path']);source=read(metadata['original_runtime_JSON']['path'])
    p=copy.deepcopy(source['programs'][0]);ops=p['operations'];assert [x['type_type']for x in ops[:8]]==['GetDeviceOp']+['EmptyOp']*3+['GenericOp']*4
    full=plan['plan']['full_rows'];chunk=plan['plan']['chunk_rows'];assert full==4*chunk
    assert p['inputs'][0]['desc']['shape']==[full*3,32]
    originals=copy.deepcopy(p)
    def shrink(value):
        if isinstance(value,list):return [shrink(x)for x in value]
        if not isinstance(value,dict):return value
        result={k:shrink(v)for k,v in value.items()}
        if 'global_id'in result and result['global_id']in(9,10,11) and 'desc'in result:
            rows=chunk*(4 if result['global_id']==9 else 1)
            assert result['desc']['shape']==result['desc']['local_shape']==[rows*4,32]
            result['desc']['shape']=result['desc']['local_shape']=[rows,32]
        return result
    p=shrink(p);ops=p['operations']
    for i in range(1,4):
        shape=ops[i]['type']['out']['desc']['shape'];ops[i]['type']['shape']=shape
        ops[i]['debug_info']='Existing exact AdamW private workspace bounded to one page range'
    phases=[]
    for i,desc in enumerate(raw):
        original=originals['operations'][4+i%4]['type']['program']
        op=copy.deepcopy(ops[4+i%4]);target=op['type']['program']
        assert desc['core_range']==dict(start=[0,0],end=[7,7])
        assert len(target['cbs'])==len(desc['cb_configs']) and not target['semaphores']
        for a,b in zip(target['cbs'],desc['cb_configs']):
            assert a['formats']==[dict(buffer_index=b['buffer_index'],dtype=b['data_format'],page_size=b['page_size'])]
            assert a['total_size']==b['total_size']
        for old_kernel,kernel,new in zip(original['kernels'],target['kernels'],desc['kernels']):
            assert old_kernel['config_type']==new['kernel_config']['type']
            assert old_kernel['config']=={k:v for k,v in new['kernel_config'].items()if k!='type'}
            assert old_kernel['common_rt_args']['args']==[dict(arg_type='KernelArgBufferAddressOfTensor',arg=dict(operand_index=x))for x in new['tensor_indices']]
            assert not kernel['rt_args']
            # All 11 typed TensorAccessor compile arguments and CB indices stay
            # literal. Existing range owner already rewrote only page addresses.
            kernel['source']=new['cpp_source']
        op['debug_info']='Existing exact AdamW range owner: '+json.dumps(proof[i],sort_keys=True)
        op['loc_info']='generic_exact_adamw_range_v1'
        phases.append(op)
    p['operations']=ops[:4]+phases+ops[8:]
    p['name']='generic_exact_adamw_bounded_ranges'
    assert p['inputs']==originals['inputs'] and p['outputs']==originals['outputs']
    doc=read(M/'normalizing-copy-artifacts-001/activation-normalize.json');doc['programs']=[p]
    path=out/'optimizer.json';save(path,doc)
    schema=read(M/'ttnn-opaque-programs-001/SCHEMA_AND_INPUT_BINDING_001.json')
    for key in ('flatc','raw_BFBS'):assert pin(schema[key]['path'])==schema[key]
    argv=[schema['flatc']['path'],'--binary','--strict-json','--size-prefixed','-o',str(out),schema['raw_BFBS']['path'],str(path)]
    done=subprocess.run(argv,capture_output=True,text=True);(out/'serialize.log').write_text(done.stdout+done.stderr)
    assert done.returncode==0,done.stderr
    image=path.with_suffix('.ttnn');assert image.is_file()
    # Metadata is exported by the existing runtime metadata helper next, then
    # this identical descriptor becomes the module's typed interface authority.
    replacement=dict(image=dict(**pin(image),binary_id=515),metadata=pin(path))
    index=program['modules'].index(chosen[0]);program['modules'][index]=replacement
    new_program=out/'PROGRAM.json';save(new_program,program)
    inv=copy.deepcopy(program);inv['modules'][index]=old;assert inv==read(parent_path)
    binding['program']=pin(new_program)
    binding['bounded_optimizer_review']=pin(out/'REVIEW.json') if (out/'REVIEW.json').exists()else None
    before=full*32*(4*2+4+4);after=chunk*32*(4*2+4+4)
    review=dict(status='HOST_SERIALIZED;SILICON_NUMERICAL_AND_PERFORMANCE_PENDING',
        parent_binding=pin(binding_path),parent_program=pin(parent_path),original_module=old,replacement=replacement,
        program=pin(new_program),module_index=index,producer=pin(__file__),HOST_plan=pin(host/'PLAN.json'),
        range_programs=pin(host/'PROGRAMS.json'),address_proof=pin(host/'ADDRESS_PROOF.json'),
        external_inputs_outputs_unchanged=True,all_other_program_fields_inverse_exact=True,
        phases_before=4,phases_after=16,private_workspace_before_bytes=before,private_workspace_after_bytes=after,
        private_workspace_reduction_bytes=before-after,unchanged_original_owner_compute_and_CB_per_range=True,
        no_HOST_dispatch_inside_training=True,physical_peak_savings_NOT_yet_measured=True)
    save(out/'REVIEW.json',review);binding['bounded_optimizer_review']=pin(out/'REVIEW.json');save(out/'RESULT.json',binding)
    print(json.dumps({k:review[k]for k in ['status','private_workspace_before_bytes','private_workspace_after_bytes','private_workspace_reduction_bytes']}))

if __name__=='__main__':main()

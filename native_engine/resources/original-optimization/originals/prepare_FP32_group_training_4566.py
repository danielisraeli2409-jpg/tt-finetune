"""Link only source/geometry-matched group reductions in the existing tail."""
import copy,ctypes,json,math,os,subprocess
from pathlib import Path
from qualify_reporting_followup import save,sha
from prepare_generic_packed_window_701 import signed_json
from compile_variant_completion_liveness_685 import compile_liveness
from plan_streamed_owner_retirement_1678 import simulate
R=Path(__file__).resolve().parent;M=R/'modular-compiled-training-20261028-001'
read=lambda p:json.loads(Path(p).read_text());pin=lambda p:dict(path=str(p),sha256=sha(p))
def main():
 tool_path=M/'FP32-group-linker-4565/BUILD.json';tool=read(tool_path)
 for key in ('source','helper','schema','header','raw_clone'):assert pin(tool[key]['path'])==tool[key]
 exported=M/'FP32-group-reduce-export-4562/RESULT.json';export=read(exported)
 assert export['status']=='EXACT_LONG_FP32_GROUP_H_REDUCE_DESCRIPTORS_EXPORTED;MODEL_PENDING'
 meta_build=read(M/'public-program-metadata-001/PROGRAM_METADATA_BUILD_001.json');lib=ctypes.CDLL(meta_build['helper']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
 lib.tt_modular_program_metadata.argtypes=[ctypes.c_char_p];lib.tt_modular_program_metadata.restype=ctypes.c_int;lib.tt_modular_program_metadata_report.restype=ctypes.c_char_p
 for tag,parent_n,out_n in [('qwen25',4526,4567),('qwen3',4527,4568)]:
  parent=M/f'{tag}-raw-token-DQ-packet-plan-{parent_n}/RESULT.json';prepared=read(parent);assert pin(prepared['program']['path'])==prepared['program']
  original=read(prepared['program']['path']);program=copy.deepcopy(original);out=M/f'{tag}-raw-token-group-handoff-plan-{out_n}';out.mkdir()
  # Source-certified selected device: same public single-mesh operation already
  # present in the actual forward owner, never a physical-card/model name.
  phase=read(prepared['phase_plan']['path']);forward=phase['caller_supplied_source_bound_owner_symbols']['forward']
  forward_module=next(v for v in original['modules']if v['image']['binary_id']==forward)
  forward_doc=read(forward_module['metadata']['path']);device_ops=[v['type']for v in forward_doc['programs'][0]['operations']if v['type_type']=='GetDeviceOp']
  assert device_ops and all(v==device_ops[0]for v in device_ops)
  device_contract=device_ops[0];assert device_contract==dict(chip_ids=[0],mesh=dict(x=1,y=1),offset=dict(x=0,y=0),out=dict(global_id=0))
  changes=[]
  for module in original['modules']:
   doc=read(module['metadata']['path'])
   if len(doc['programs'])!=1:continue
   root=doc['programs'][0];targets=[o for o in root['operations']if o['type_type']=='ReductionOp'and len(o['type']['in']['desc']['shape'])==5 and o['type']['dim_arg']==[2]and not o['type']['keep_dim']]
   if len(targets)!=2 or any(o['type_type']not in ('TypecastOp','ToLayoutOp','ReshapeOp','ReductionOp','DeallocateOp','GetDeviceOp')for o in root['operations']):continue
   assert len(root['inputs'])==len(root['outputs'])==3
   candidates=[]
   for t in targets:
    d=t['type'];b,kv,g,s,w=d['in']['desc']['shape'];assert g>1 and d['out']['desc']['shape']==[b,kv,s,w]
    assert d['type']=='Sum'and d['compute_config']['math_fidelity']=='HiFi4'and d['compute_config']['fp32_dest_acc_en']
    geometry=dict(batch=b,heads=kv*g,kv_heads=kv,tokens=s,dimension=w)
    matches=[r for r in export['cases']if r['geometry']==geometry];assert len(matches)==1;candidates.append(matches[0])
   assert candidates[0]['geometry']==candidates[1]['geometry']
   geometry=candidates[0]['geometry'];assert geometry['batch']==original['geometry']['B']and geometry['tokens']==original['geometry']['S']
   assert all(r['desc']['shape']==[b,kv*g,s,w]and r['desc']['layout']['memory_desc']['data_type']=='Float32'for r in root['inputs'])
   for key in ('image','metadata'):assert pin(module[key]['path'])=={k:module[key][k]for k in ('path','sha256')}
   current=Path(module['image']['path']);prior=doc;steps=[];bid=module['image']['binary_id']
   for ordinal,(old,native)in enumerate(zip(reversed(targets),reversed(candidates),strict=True)):
    for key in ('image','metadata','actual_program','component','execution','source_contract'):assert pin(native[key]['path'])==native[key]
    ops=prior['programs'][0]['operations'];at,= [i for i,v in enumerate(ops)if v==old];t=old['type']
    a=t['in']['desc']['shape'];z=t['out']['desc']['shape'];spec=dict(contract='EXACT_DIRECT_FP32_GROUP_H_REDUCE_V1',operation=at,input_id=t['in']['global_id'],output_id=t['out']['global_id'],collapsed_input=[math.prod(a[:-1]),a[-1]],collapsed_output=[math.prod(z[:-1]),z[-1]],selected_single_mesh_device=dict(mesh=[1,1],offset=[0,0],chip_ids=[0],global_id=0))
    proof=out/f'B{bid}-reduce-{ordinal}.json';save(proof,spec);image=out/f'B{bid}-reduce-{ordinal}.ttnn'
    done=subprocess.run([tool['helper']['path'],tool['schema']['path'],str(current),native['image']['path'],str(proof),str(image)],capture_output=True,text=True)
    log=image.with_suffix('.log');log.write_text(done.stdout+done.stderr);assert done.returncode==0,done.stderr;receipt=json.loads(done.stdout)
    assert receipt['all_original_bytes_preserved']and image.read_bytes()[receipt['original_payload_offset']:]==current.read_bytes()
    assert lib.tt_modular_program_metadata(os.fsencode(image))==0;after=json.loads(lib.tt_modular_program_metadata_report());new=after['programs'][0]
    assert {k:v for k,v in prior['programs'][0].items()if k!='operations'}=={k:v for k,v in new.items()if k!='operations'}
    prefix=0 if any(v['type_type']=='GetDeviceOp'for v in ops[:at])else 1
    if prefix:assert new['operations'][0]['type_type']=='GetDeviceOp'and new['operations'][0]['type']==device_contract
    assert len(new['operations'])==len(ops)+1+prefix
    for i,v in enumerate(ops):
     if i!=at:assert signed_json(v)==signed_json(new['operations'][i+prefix+(i>at)]),('NON_TARGET_CHANGED',i)
    empty,generic=new['operations'][at+prefix:at+prefix+2]
    assert empty['type_type']=='EmptyOp'and empty['type']['out']==t['out']and empty['type']['dtype']=='Float32'and empty['type']['layout']=='Tile'
    assert empty['type']['shape']==z and empty['type']['memcfg']==t['out']['desc']['layout']['memory_desc']['memory_config']
    expected=dict(io_tensors=[t['in'],t['out']],additional_args=[],additional_args_type=[],program_type='ProgramDescriptor',program=native['descriptor'])
    assert generic['type_type']=='GenericOp'and signed_json(generic['type'])==signed_json(expected)
    steps.append(dict(original=old,component=native,proof=pin(proof),receipt=receipt,log=pin(log),all_non_target_ops_signed_exact=True,selected_device_reference_added=bool(prefix)))
    current=image;prior=after
   meta=current.with_suffix('.metadata.json');save(meta,prior);candidate=dict(image=dict(pin(current),binary_id=bid),metadata=pin(meta))
   program['modules']=[candidate if v['image']['binary_id']==bid else v for v in program['modules']]
   changes.append(dict(original=module,candidate=candidate,replacements=steps,geometry=geometry))
  assert len(changes)==1 and len(changes[0]['replacements'])==2
  expected=copy.deepcopy(program);expected['modules']=original['modules'];assert expected==original
  assert compile_liveness(program)==program;simulations=[simulate(program,n)for n in (4,8)]
  save(out/'PROGRAM.json',program)
  files=[Path(__file__),R/'resident_FP32_group_reduce_4557.py',R/'check_resident_FP32_group_reduce_4557.py',R/'resident_FP32_group_control_4558.py',tool_path,exported]
  files.extend(Path(tool[k]['path'])for k in ('source','helper','schema','header','raw_clone'))
  review=dict(status='EXACT_COMPONENT_FP32_GROUP_REDUCTION_LINKED;FULL_MODEL_PENDING',parent=pin(parent),changes=changes,simulations=simulations,source_files={str(f):sha(f)for f in files},
   export=pin(exported),device_contract_source=forward_module,all_external_instructions_state_optimizer_RNG_and_owners_unchanged=True,all_non_target_module_operations_and_root_IO_preserved=True,
   original_FP32_group_FPU_reduce_and_BF16_cast_boundaries_preserved=True,no_model_name_production_dispatch=True,actual_peak_or_final_accuracy_or_clean_performance=False)
  save(out/'GROUP_HANDOFF_REVIEW.json',review);prepared.update(parent=pin(parent),program=pin(out/'PROGRAM.json'),FP32_group_handoff_review=pin(out/'GROUP_HANDOFF_REVIEW.json'),status=review['status'])
  save(out/'RESULT.json',prepared);print('GROUP_HANDOFF_PLAN_READY',tag,'2_SOURCE_MATCHED_GROUP_REDUCTIONS')
if __name__=='__main__':main()

"""Guarded direct GQA group handoff vs the unchanged compiled-TT sum operation."""
import ast,ctypes,hashlib,inspect,os,time,traceback
from pathlib import Path
import resident_statistics_component_3157 as previous
base=previous.base;R=previous.R;M=previous.M;SCRIPT=Path(__file__).resolve();base.SCRIPT=SCRIPT
def inputs(authority,stage,card,phases):
 v=previous.inputs(authority,stage,card,phases);host=M/'FP32-group-reduce-HOST-4557/RESULT.json';h=base.read(host)
 assert h['status']=='DIRECT_FP32_GROUP_H_REDUCE_SOURCE_L1_AND_OUTPUT_OWNERSHIP_HOST_PASS;DEVICE_PENDING'
 selected=h['cases'][:3]if card==0 else h['cases'][3:]
 files=[SCRIPT,R/'resident_FP32_group_allocator_4559.py',R/'resident_FP32_group_reduce_4557.py',R/'check_resident_FP32_group_reduce_4557.py',host]
 files.extend(Path(h[k]['path'])for k in ('source','accepted_compute_source','producer'))
 v['source_files'].update({str(p):base.sha(p)for p in files})
 v.update(cases=[c['geometry']for c in selected],changing_input_generations=2,hardware_job_timeout_seconds=480,
  purpose='DIRECT_BOUNDED_L1_GROUP_H_REDUCTION_WITH_LITERAL_EXISTING_FPU_HELPER;UNCHANGED_COMPILED_TT_SUM_COMPONENT_NOT_CPU_OR_MODEL_REFERENCE_CAMPAIGN',
  no_production_math_or_runtime_default_change=True)
 return v
def child(stage,card):
 base.configure(card);v=base.read(stage/'CONTRACT.json')['inputs'];base.dep.apply_private_root_environment()
 ctypes.CDLL(str(base.PLUGIN),mode=os.RTLD_NOW|os.RTLD_LOCAL)
 import torch,torch_xla
 import torch_xla.runtime as runtime
 from torch_xla.debug import metrics
 from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
 from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
 from tt_finetune.runtime.exported_output_contract import install_tt_exported_output_contract
 from tt_finetune.runtime.dense_projection import DenseDestinations
 from blackhole_training.compare_tensor_bits import compare
 from resident_FP32_group_reduce_4557 import FP32GroupReduce,build
 install_native_semantic_identity();install_tt_exported_output_contract();torch.set_num_threads(2)
 runtime.initialize_cache(str(stage/'xla-cache'));torch_xla.set_custom_compile_options(v['runtime_precision_options']);device=torch_xla.device()
 assert base.dep.loaded_runtime()['qualified'];retire=lambda *xs:_device_data_leaves(tuple(xs),allow_materialized_aliases=True)
 report=dict(status='STARTED',component_only=True,cases=[])
 try:
  metrics.clear_all()
  for index,spec in enumerate(v['cases']):
   g=FP32GroupReduce(**spec);op=build(g);base.save(stage/f'PROGRAM_{index}.json',dict(geometry=spec,program=g.program(),CB_bytes_per_core=g.cb_bytes))
   hashes=[]
   for generation in range(v['changing_input_generations']):
    rng=torch.Generator().manual_seed(4553000+index*13+generation*257+card*1000)
    host=(torch.randn(g.shape,generator=rng)*.125).float()
    # Include signed zero and low mantissa bits, not only BF16-valued inputs.
    host[:32,:]=0.;host[32:64,:]=-0.;host[-32:,:]*=2**-13
    source,=retire(host.to(device));timings={};outputs={}
    begin=time.perf_counter()
    baseline=source.reshape(g.batch,g.kv_heads,g.group,g.tokens,g.dimension).sum(dim=2).reshape(g.output_shape)
    baseline,=retire(baseline);outputs['baseline']=baseline.cpu().contiguous();timings['baseline']=time.perf_counter()-begin
    dst=DenseDestinations(device,namespace=4553000+card*1000+index*100+generation*10)
    target=dst.buffer('group_reduced',g.output_shape,torch.float32)
    begin=time.perf_counter();target,=retire(op(source,target));outputs['candidate']=target.cpu().contiguous();timings['candidate']=time.perf_counter()-begin
    check=compare(outputs['baseline'],outputs['candidate']);digest=hashlib.sha256(memoryview(outputs['candidate'].numpy()).cast('B')).hexdigest();hashes.append(digest)
    row=dict(geometry=spec,generation=generation,comparison=check,output_sha256=digest,CB_bytes_per_core=g.cb_bytes,
     same_device_input=True,existing_FPU_H_reduce=True,component_compile_execute_download_seconds_NOT_clean_performance=timings)
    report['cases'].append(row);base.save(stage/f'CASE_{index}_{generation}.json',row);print('DIRECT_FP32_GROUP_RESULT',spec,generation,check,timings,flush=True)
    if not(check['bit_exact']and check['finite']):
     torch.save(dict(host_input=host,**outputs),stage/f'FAILED_WORDS_{index}_{generation}.pt');raise AssertionError(check)
    del source,baseline,target,dst,outputs,host
   assert len(set(hashes))==v['changing_input_generations']
  fallback={n:metrics.counter_value(n)for n in metrics.counter_names()if n.startswith('aten::')and metrics.counter_value(n)};assert not fallback
  report.update(status='DIRECT_FP32_GROUP_H_REDUCE_COMPONENT_SIGNED_WORD_PASS',ATen_fallback=fallback,full_model_accuracy_and_clean_performance=False)
 except BaseException:report.update(status='FAILED',traceback=traceback.format_exc());raise
 finally:
  base.save(stage/'RESULT.json',report);base.save(stage/'ACTUAL_LOADED_RUNTIME.json',base.dep.loaded_runtime());base.save(stage/'PRIVATE_COMPILE_OBSERVATION.json',base.dep.observe_private_compilation(stage))
base.selected_inputs,base.child=inputs,child
tree=ast.parse(inspect.getsource(base.main))
class Bind(ast.NodeTransformer):
 def visit_Constant(self,node):
  if node.value=='native_clean_allocator_probe_007.py':return ast.copy_location(ast.Constant('resident_FP32_group_allocator_4559.py'),node)
  if type(node.value)is int and node.value==1800:return ast.copy_location(ast.Constant(480),node)
  return node
from new_controller_host_reservation_001 import bind_main
tree.body[0]=bind_main(tree.body[0]);scope=dict(vars(base));exec(compile(ast.fix_missing_locations(Bind().visit(tree)),str(SCRIPT),'exec'),scope)
if __name__=='__main__':scope['main']()

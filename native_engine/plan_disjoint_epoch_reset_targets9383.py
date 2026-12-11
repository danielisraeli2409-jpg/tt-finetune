"""Plan disjoint-epoch compact-reset targets; no numerical alias assumptions."""
import argparse,copy,collections,hashlib,json
from pathlib import Path
CONTRACT='WRAPPER_RETAINED_SOURCE_DEAD_EPOCH_RESET_TARGET_REUSE_V2'


def _compact_reset_layout(creator, desc, *, row_major):
    shape = creator['shape']
    dtype = creator['data_type_enum']
    item = creator['itemsize']
    memory = desc['layout']['memory_desc']
    if (dtype not in (0, 2) or item != (4 if dtype == 0 else 2)
            or len(shape) != 2 or creator['stride'] != [shape[1], 1]
            or shape != desc['shape'] or memory['storage_type'] != 'Device'
            or memory.get('memory_config') != dict(buffer_type='DRAM', tensor_memory_layout='Interleaved')
            or memory['data_type'] != ('Float32' if dtype == 0 else 'BFloat16')):
        return False
    size = creator['bytes']
    if memory['tile_shape'] == dict(x=32, y=32):
        return all(n >= 32 and n % 32 == 0 for n in shape) and size >= 32768 and size % (8 * 1024 * item) == 0
    if not row_major or dtype != 2 or memory['tile_shape'] != dict(x=1, y=1):
        return False
    rows, columns = shape
    row_bytes = columns * item
    return (desc.get('shard_status') == 'Unsharded' and desc.get('mesh_shape') == [1, 1]
            and desc.get('local_shape') == shape and rows > 0 and rows % 8 == 0
            and 64 <= row_bytes < 2**32 and row_bytes % 32 == 0 and size == rows * row_bytes)


def compile_policy(p, *, row_major=False):
 assert p['experimental_compact_streamed_identity_resets']is True
 assert p['all_submit_inputs_MAY_READ_WRITE']and p['no_physical_alias_or_readonly_credit']and not p['trace_replay']
 s=p['variant_schedule'];assert not s['startup']and len(s['cycle'])==1 and s['cycle'][0]['dynamic_scalar'];cycle=s['cycle'][0]
 source_numeric_keep=copy.deepcopy(p['completion_keep_cells']['first'])
 future=set(source_numeric_keep)
 future|={label for op in p['blocks']['initialization']for label in op['outputs']}
 def sources(x):
  if isinstance(x,dict):
   if 'source'in x and type(x['source'])is int:future.add(x['source'])
   for v in x.values():sources(v)
  elif isinstance(x,list):
   for v in x:sources(v)
 for k in ('first_bindings','first_step_final_bindings','final_bindings','steady_bindings'):sources(p.get(k,[]))
 sources(s)
 future|=set(p['bootstrap_cache_input_cells_retained_through_device_close'])
 meta={x['image']['binary_id']:json.loads(Path(x['metadata']['path']).read_text())for x in p['modules']};layouts={x['label']:x for x in p['layouts']}
 def eligible(block):
  creators={}
  for i,op in enumerate(p['blocks'][block]):
   if op['kind']in ('create_owned_host','create_borrowed_host')and 'initializer'in op:creators[op['outputs'][0]]=op
   if op['kind']!='toLayout'or op['inputs'][0]not in creators:continue
   c=creators[op['inputs'][0]];init=p['initializers'][str(c['initializer'])]
   if c.get('dynamic_role')is not None or init['kind']!='source_defined_streamed_identity_v1':continue
   layout=layouts[op['layout']];d=meta[layout['binary_id']]['programs'][layout['program']]['inputs'][layout['port']]['desc']
   if _compact_reset_layout(c,d,row_major=row_major):yield i,op,c,d
 pool=collections.defaultdict(list)
 for i,op,c,d in eligible('first'):
  if op['outputs'][0]in future:continue
  key=json.dumps(d,sort_keys=True);pool[key].append((i,op,c))
 pairs=[]
 for i,op,c,d in eligible(cycle['block']):
  key=json.dumps(d,sort_keys=True)
  if not pool[key]:continue
  j,first,fc=pool[key].pop();pairs.append(dict(first_event=j,cycle_event=i,first_output=first['outputs'][0],cycle_output=op['outputs'][0],first_layout=first['layout'],cycle_layout=op['layout'],bytes=c['bytes'],first_factory=fc['initializer'],cycle_factory=c['initializer'],descriptor_sha256=hashlib.sha256(key.encode()).hexdigest()))
 assert pairs and len({x['first_output']for x in pairs})==len(pairs)and len({x['cycle_output']for x in pairs})==len(pairs)
 return dict(contract=CONTRACT,cycle_block=cycle['block'],pairs=pairs,source_numerical_first_keep_cells=source_numeric_keep,conservative_CPP_wrapper_retention_unchanged=True,no_original_owner_reference_retirement=True,device_data_lifetime_basis='QUALIFIED_SOURCE_NUMERICAL_FUTURE_PLUS_ALL_INITIAL_AND_PHI_ROOTS;NOT_CPP_WRAPPER_DESTRUCTION',source_first_completion_keep_and_all_phi_sources_excluded=True,actual_future_live_physical_overlap_check_required_before_first_recurrent_capture=True,full_original_first_prefix_preserved_until_device_epoch1_completion=True,no_readonly_or_simultaneous_alias_credit=True,no_numerical_kernel_input_RNG_scalar_or_reserve_change=True,predicted_avoided_target_bytes=sum(x['bytes']for x in pairs))
def main():
 from qualify_reporting_followup import save,sha

 a=argparse.ArgumentParser();a.add_argument('--binding',type=Path,required=True);a.add_argument('--output',type=Path,required=True);x=a.parse_args();b=json.loads(x.binding.read_text());assert sha(b['program']['path'])==b['program']['sha256'];p=json.loads(Path(b['program']['path']).read_text());policy=compile_policy(p);x.output.mkdir();save(x.output/'PLAN.json',dict(status='HOST_LOGICAL_LIFETIME_AND_DESCRIPTOR_PLAN_ONLY;HARDWARE_PHYSICAL_ALIAS_GUARD_REQUIRED',source_binding=dict(path=str(x.binding),sha256=sha(x.binding)),source_program=b['program'],policy=policy,producer=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__))));print('DISJOINT_RESET_TARGET_PLAN',len(policy['pairs']),policy['predicted_avoided_target_bytes'],'bytes;HARDWARE_PENDING')
if __name__=='__main__':main()

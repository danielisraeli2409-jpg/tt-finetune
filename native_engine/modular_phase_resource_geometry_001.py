"""Typed interface geometry for retirement scheduling, never admission veto.

Different logical wrappers may alias physical storage. These estimates grant
no physical alias credit and are deliberately not reported as device peaks.
Actual allocator replay remains mandatory for every accepted capacity result.
"""
import json,math
from pathlib import Path
read=lambda p:json.loads(Path(p).read_text())

def device_bytes(ref):
 d=ref['desc'];m=d['layout']['memory_desc']
 if m['storage_type']=='Host':return 0
 assert m['storage_type']=='Device' and m['memory_config']['buffer_type'] in ('DRAM','L1','L1Small')
 if m['memory_config']['buffer_type']!='DRAM':return 0
 item={'BFloat16':2,'Float32':4,'Int32':4,'UInt32':4,'UInt16':2,'UInt8':1}[m['data_type']]
 shape=list(d['local_shape']);tile=m['tile_shape'];assert tile['x']>0 and tile['y']>0
 if len(shape)>=2:
  shape[-1]=math.ceil(shape[-1]/tile['x'])*tile['x'];shape[-2]=math.ceil(shape[-2]/tile['y'])*tile['y']
 return math.prod(shape)*item

def instruction_dram_sizes(program, docs):
 layouts={r['label']:device_bytes(docs[r['binary_id']]['programs'][r['program']]['inputs'][r['port']]) for r in program['layouts']}
 shapes={}
 for block in program['blocks'].values():
  for e in block:
   if e['kind'].startswith('create_') or e['kind']=='to_host':out=[0]*len(e['outputs'])
   elif e['kind']=='toLayout':out=[layouts[e['layout']]]
   else:out=[device_bytes(x) for x in docs[e['binary_id']]['programs'][e['program']]['outputs']]
   assert len(out)==len(e['outputs'])
   for root,n in zip(e['outputs'],out,strict=True):
    assert root not in shapes or shapes[root]==n;shapes[root]=n
 return shapes

def sizes(program, bindings=None):
 docs={m['image']['binary_id']:read(m['metadata']['path']) for m in program['modules']}
 shapes=instruction_dram_sizes(program,docs)
 scalar=program['scalar_module']['definition']['reusable_variant']
 scalar_doc=read(scalar['metadata']['path'])
 scalar_sizes=[device_bytes(x) for x in scalar_doc['programs'][scalar['program']]['outputs']]
 # Iteration formals use the original step2 observed labels; transfer only
 # type/geometry, never inferred physical alias or immutability permission.
 if bindings is None:
  bindings=(program['first_bindings'],program['steady_bindings'],program['final_bindings'],program['first_step_final_bindings'])
 for group in bindings:
  for b in group:
   n=scalar_sizes[b['port']] if b['kind']=='scalar' and b['port']<2 else (0 if b['kind']=='scalar' else shapes[b['source']])
   if b['destination'] in shapes:assert shapes[b['destination']]==n
   shapes[b['destination']]=n
 return shapes

def resource_boundaries(program,original,capacity,*,bodies=('first','body'),bindings=None):
 labels=sizes(program,bindings);limit=capacity//16;assert limit>0
 result={};decisions=[]
 for name in bodies:
  seq=program['blocks'][name];completion=program['completion_indices'][name]
  existing={r['event']:r for r in original[name]}
  live=set(program['completion_keep_cells'][name]);after={completion:set(live)}
  for i in range(completion,-1,-1):
   e=seq[i];live.difference_update(e['outputs']);live.update(e['inputs'])
   if i:after[i-1]=set(live)
  held=set(after[0])  # All original entry dependencies; no extra materialized value.
  chosen=[]
  for i,e in enumerate(seq[:completion]):
   held.update(e['outputs'])
   debt=sum(labels.get(root,0) for root in held-after[i])
   if i in existing:row=existing[i]
   elif debt>=limit and e['kind'] in ('submit','toLayout'):
    row=dict(event=i,keep_cells=sorted(after[i]),source_call=e.get('source_call'),
      original_sync_markers=[],completion='EXPLICIT_SINGLE_QUEUE_SYNCHRONIZE_REQUIRED;TENSOR_WAIT_MAY_BE_NOOP',
      resource_reason='RETIRED_LOGICAL_DEVICE_INTERFACE_BYTE_DEBT_EXCEEDS_CAPACITY_FRACTION',
      estimated_retireable_interface_bytes=debt,retireable_debt_limit_bytes=limit)
    decisions.append(dict(block=name,event=i,estimated_retireable_interface_bytes=debt))
   else:continue
   chosen.append(row);held.intersection_update(row['keep_cells'])
  result[name]=chosen
 return result,dict(actual_allocator_available_bytes=capacity,retireable_debt_limit_bytes=limit,
  fraction_denominator=16,purpose='EARLIER_SAFE_RESOURCE_RETIREMENT_ONLY;NEVER_ESTIMATED_ADMISSION_REJECTION',
  estimate='TYPED_TILE_PADDED_INTERFACE_WORDS;WRAPPERS_MAY_ALIAS;NOT_PHYSICAL_MEMORY_MEASUREMENT',
  internal_module_workspaces='NOT_ESTIMATED_HERE;ACTUAL_ALLOCATOR_REPLAY_REQUIRED',additional_cuts=decisions,
  no_model_rank_sequence_or_batch_dispatch=True)

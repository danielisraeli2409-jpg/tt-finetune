"""Full original frozen-score/logical-head program and typed-plan binding.

Metadata only. Use actual selected live plans, existing original builders,
complete closure identity and emitted CPP/CB/NoC/port tables. No operation-ID
allowlist, numerical execution, replacement kernel or model-family dispatch.
"""
from dataclasses import fields
import json
from pathlib import Path
import struct
from .native_owner_families import fail,identity,sha,implementation_descriptor
from .native_source555_projection_family import _normalized_implementation
from .native_used_owner_census import artifact_programs

ATTENTION='ORIGINAL_SOURCE560_FROZEN_SCORE_FOUR_PHASE_PROGRAMS_V1'
WORDS='ORIGINAL_SOURCE319_FROZEN_LOGICAL_HEAD_WORD_PROGRAMS_V1'
HEAD='ORIGINAL_SOURCE322_COMPILER_ELECTED_FP32_FROZEN_HEAD_PROGRAM_V1'
RESIDUAL='ORIGINAL_SOURCE560_FROZEN_PROFILE_LITERAL_RESIDUAL_PROGRAM_V1'
MODULES={'tt_finetune.kernels.tt_lang_two_axis_frozen_score','tt_finetune.kernels.tt_lang_logical_head_words'}


def reviewed(rule,sources):
 return(rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'and rule.get('independent_numerical_evidence')
  and rule.get('parameterized_source_proof')and rule.get('Source_transport_is_independent_numerical_reference')is False
  and rule.get('implementation_sources')and all(sources.get(k)==v for k,v in rule['implementation_sources'].items()))


def sdk_cpp_dependencies():
 from .._runtime_bootstrap import bundled_site_packages
 root=Path(bundled_site_packages())/'pjrt_plugin_tt/tt-metal'
 names=('tt_metal/hw/inc/api/compute/eltwise_binary_sfpu.h',
  'tt_metal/hw/inc/api/compute/eltwise_unary/binop_with_scalar.h',
  'tt_metal/hw/inc/api/compute/eltwise_unary/typecast.h')
 return{name:sha(root/name)for name in names}


def decode_plan(document):
 from .dense_two_axis_eager_attention import TwoAxisEagerPlan
 from ..kernels.tt_lang_two_axis_frozen_score import FrozenScoreForwardPlan,FrozenScoreBackwardPlan
 from ..kernels.tt_lang_logical_head_words import LogicalHeadWordsPlan
 classes={c.__module__+'.'+c.__qualname__:c for c in(TwoAxisEagerPlan,FrozenScoreForwardPlan,FrozenScoreBackwardPlan,LogicalHeadWordsPlan)}
 def decode(v):
  if isinstance(v,list):return tuple(decode(x)for x in v)
  if not isinstance(v,dict):return v
  if set(v)=={'ieee754_binary64'}:return struct.unpack('>d',bytes.fromhex(v['ieee754_binary64']))[0]
  cls=classes.get(v.get('type'))
  if cls is None or set(v.get('fields',{}))!={f.name for f in fields(cls)}:
   raise ValueError('Actual frozen-score plan constructor roster changed')
  return cls(**{k:decode(x)for k,x in v['fields'].items()})
 p=decode(document)
 if type(p)not in(FrozenScoreForwardPlan,FrozenScoreBackwardPlan,LogicalHeadWordsPlan):
  raise ValueError('Actual frozen numerical root plan missing')
 return p


def typed_ports(p):
 from ..kernels.tt_lang_two_axis_frozen_score import FrozenScoreForwardPlan,bias_shape
 from ..kernels.tt_lang_logical_head_words import LogicalHeadWordsPlan
 if type(p)is LogicalHeadWordsPlan:return[list(p.source_shape),list(p.output_shape)],['bf16']*2,['in','out']
 v,s,b=list(p.vector_shape),list(p.statistics_shape),list(bias_shape(p))
 if type(p)is FrozenScoreForwardPlan:
  return[v,v,v,b,v,s,s],['f32','f32','bf16','f32','bf16','f32','f32'],list(p.arg_roles)
 shapes=[v,v,v,v,b,s,s]+([]if p.phase=='row_correction'else[s])+([s]if p.phase=='row_correction'else[v]if p.phase=='dq'else[v,v])
 dtypes=['f32','f32','bf16','bf16','f32','f32','f32']+([]if p.phase=='row_correction'else['f32'])+(['f32']if p.phase=='row_correction'else['bf16']if p.phase=='dq'else['bf16','bf16'])
 return shapes,dtypes,list(p.arg_roles)


def build_operation(plan):
 from ..kernels.tt_lang_two_axis_frozen_score import build_frozen_score
 from ..kernels.tt_lang_logical_head_words import build_logical_head_words,LogicalHeadWordsPlan
 return(build_logical_head_words if type(plan)is LogicalHeadWordsPlan else build_frozen_score)(plan)


def operation_entry(operation):
 entry=getattr(operation,'_tt_lang_operation_entry',None)
 if entry is not None:return entry
 # Existing raw-word/head guards are ordinary checked closures, not new
 # operations. Bind their exact captured original operation once.
 names=dict(zip(operation.__code__.co_freevars,operation.__closure__ or ()))
 cell=names.get('operation')
 entry=None if cell is None else getattr(cell.cell_contents,'_tt_lang_operation_entry',None)
 if entry is None:raise ValueError('Existing guarded frozen operation lacks its original registry entry')
 return entry


def selected_plan_documents(contexts,family):
 results={}
 for c in contexts:
  if c.get('schema')!='ACTUAL_ORIGINAL_FROZEN_SCORE_DENSE_PROFILE_V1'or c.get('origin')!='LIVE_SOURCE_POST_UPDATE_METADATA':continue
  for layer in c.get('layers',()):
   a=layer['attention'];key='word_plans'if family==WORDS else'plans'
   for phase,document in a.get(key,{}).items():
    p=decode_plan(document)
    expected=('to_physical'if p.to_physical else'to_logical')if family==WORDS else'forward'if not hasattr(p,'phase')else p.phase
    if phase!=expected:raise ValueError('Actual selected frozen phase and plan disagree')
    results[identity(document)]=(document,p)
 return results


def verify_frozen_program(record,rule,*,current_source_files,parent_contexts):
 from .native_source555_children_family import _no_client
 _no_client()
 family=rule.get('family')
 if family not in(ATTENTION,WORDS)or not reviewed(rule,current_source_files):
  fail('NATIVE_OWNER_CAPABILITY_PENDING','Frozen numerical child needs reviewed independent source-family authority')
 seals=rule['implementation_sources'];impl=record['implementation']
 if rule.get('sdk_cpp_dependencies')!=sdk_cpp_dependencies():
  raise ValueError('Frozen numerical SDK header arithmetic identity changed')
 if any(seals.get(k)!=v for k,v in impl.get('source_files',{}).items()):
  raise ValueError('Actual frozen factory/SDK/CPP closure source changed')
 expected_module='tt_finetune.kernels.tt_lang_logical_head_words'if family==WORDS else'tt_finetune.kernels.tt_lang_two_axis_frozen_score'
 if not any(row.get('module')==expected_module for row in impl.get('functions',())):
  raise ValueError('Different actual frozen numerical factory')
 candidates=selected_plan_documents(parent_contexts,family);matched=[]
 import tt_finetune
 root=Path(tt_finetune.__file__).resolve().parent
 for document,p in candidates.values():
  operation=build_operation(p);entry=operation_entry(operation)
  if entry.operation_id!=record['operation_id']or entry.version_tag!=record['version_tag']:continue
  expected=implementation_descriptor(entry,root)
  if _normalized_implementation(impl)!=_normalized_implementation(expected):
   raise ValueError('Actual full frozen factory closure/functions/semantic flags changed')
  matched.append((document,p))
 if len(matched)!=1:raise ValueError('Actual frozen operation lacks one original selected typed-plan identity')
 document,p=matched[0];shapes,dtypes,roles=typed_ports(p);observation=record['observation'];ports=observation['ports'];attrs=observation['attributes']
 if(record['arg_roles']!=roles or attrs.get('arg_roles')!=','.join(roles)
    or attrs.get('kernel_id')!=record['operation_id']or attrs.get('version_tag')!=record['version_tag']
    or attrs.get('shard_spec','')!=''or set(attrs)-{'arg_roles','kernel_id','version_tag','shard_spec'}
    or [row['shape']for row in ports]!=shapes or [row['dtype']for row in ports]!=dtypes):
  raise ValueError('Actual complete frozen phase roles/precision/shape/sharding changed')
 item=record['artifact']
 if sha(item['path'])!=item['sha256']:raise ValueError('Actual frozen program artifact changed')
 actual=json.loads(Path(item['path']).read_text());metadata=actual.get('operand_metadata')
 if metadata is None or metadata.get('shapes')!=shapes or metadata.get('dtypes')!=dtypes or metadata.get('arg_roles')!=','.join(roles)or metadata.get('mesh_shape')!=[1,1]or metadata.get('shard_spec')not in(None,''):
  raise ValueError('Actual frozen artifact lacks its complete actual typed operand metadata')
 expected=dict(format_version=4,external_num_tensors=len(roles),num_tensors=len(roles),programs=[p.program()],internal_tensors=[])
 typed=[dict(shape=shape,dtype='BFloat16'if dt=='bf16'else'Float32',memory='DRAM')for shape,dt in zip(shapes,dtypes,strict=True)]
 if artifact_programs(actual,typed)!=artifact_programs(expected,typed):
  raise ValueError('Actual frozen full CPP/CB/NoC/core/config/port tables differ from original plan')
 if not record.get('used_generic_indices'):raise ValueError('Constructed frozen program is not actual executed coverage')
 from ..kernels.tt_lang_logical_head_words import LogicalHeadWordsPlan
 word=type(p)is LogicalHeadWordsPlan
 phase=('to_physical'if p.to_physical else'to_logical')if word else'forward'if not hasattr(p,'phase')else p.phase
 return dict(family=family,phase=phase,actual_plan=document,operation_id=record['operation_id'],
  observation_identity=identity(observation),artifact_sha256=item['sha256'],
  complete_original_program_and_typed_ports_verified=True,
  source_native_transport_is_NOT_independent_reference=True)


def verify_frozen_head_program(record,rule,*,current_source_files,parent_contexts):
 from .native_source555_children_family import _no_client
 _no_client()
 if rule.get('family')!=HEAD or not reviewed(rule,current_source_files):
  fail('NATIVE_OWNER_CAPABILITY_PENDING','Raw frozen head requires its separately qualified Source322 authority')
 impl=record['implementation'];seals=rule['implementation_sources']
 if any(seals.get(k)!=v for k,v in impl.get('source_files',{}).items()):raise ValueError('Raw head original complete source closure changed')
 from ..kernels.tt_lang_fp32_caller_frozen_head import build_fp32_caller_frozen_head
 import tt_finetune
 matched={}
 for c in parent_contexts:
  if c.get('schema')!='ACTUAL_ORIGINAL_FROZEN_SCORE_DENSE_PROFILE_V1'or c.get('origin')!='LIVE_SOURCE_POST_UPDATE_METADATA':continue
  out=c['output'];weight=out['head'];v,h=weight['shape']
  for key,owner in out['heads'].items():
   rows=int(key);selection=out['compiler_elections'][str(owner['sequence'])]
   if selection.get('caller_dtype')!='f32':continue
   operation=build_fp32_caller_frozen_head(lhs_shape=(rows,h),rhs_shape=(v,h));entry=operation_entry(operation)
   if(entry.operation_id,entry.version_tag)!=(record['operation_id'],record['version_tag']):continue
   if _normalized_implementation(impl)!=_normalized_implementation(implementation_descriptor(entry,Path(tt_finetune.__file__).resolve().parent)):
    raise ValueError('Raw frozen head actual original operation/closure differs')
   matched[(rows,h,v)]=(operation,owner)
 if len(matched)!=1:raise ValueError('Raw frozen head lacks unique actual F32-elected owner')
 (rows,h,v),(operation,owner)=next(iter(matched.items()));shapes=[[rows,h],[v,h],[rows,v]];dtypes=['f32','bf16','bf16'];roles=['in','in','out']
 obs=record['observation'];attrs=obs['attributes']
 if(record['arg_roles']!=roles or attrs.get('arg_roles')!=','.join(roles)
  or attrs.get('kernel_id')!=record['operation_id']or attrs.get('version_tag')!=record['version_tag']
  or [p['shape']for p in obs['ports']]!=shapes or [p['dtype']for p in obs['ports']]!=dtypes):
  raise ValueError('Raw frozen head complete mixed dtype/shape/role boundary changed')
 item=record['artifact']
 if sha(item['path'])!=item['sha256']:raise ValueError('Raw frozen head artifact changed')
 actual=json.loads(Path(item['path']).read_text());meta=actual.get('operand_metadata')
 if meta is None or meta.get('shapes')!=shapes or meta.get('dtypes')!=dtypes or meta.get('arg_roles')!=','.join(roles)or meta.get('mesh_shape')!=[1,1]:
  raise ValueError('Raw frozen head actual operand metadata changed')
 expected=dict(format_version=4,num_tensors=3,external_num_tensors=3,programs=[operation.native_descriptor],internal_tensors=[])
 typed=[dict(shape=shape,dtype='Float32'if dt=='f32'else'BFloat16',memory='DRAM')for shape,dt in zip(shapes,dtypes)]
 # The general GenericOp census intentionally omits SDK literal children;
 # this child IS an actual TTNN matmul, so compare its complete descriptor
 # directly, including every precision/transpose/operand field.
 table={k:v for k,v in actual.items()if k!='operand_metadata'}
 from .native_owner_families import canonical
 if canonical(table)!=canonical(expected):raise ValueError('Raw frozen head original TTNN transpose/compute/typed tables changed')
 if not record.get('used_generic_indices'):raise ValueError('Raw frozen head was not actually selected/executed')
 return dict(family=HEAD,rows=rows,hidden=h,vocabulary=v,operation_id=record['operation_id'],
  observation_identity=identity(obs),artifact_sha256=item['sha256'],
  complete_original_program_and_typed_ports_verified=True)


def verify_frozen_residual_program(record,rule,*,current_source_files,parent_contexts):
 if rule.get('family')!=RESIDUAL or not reviewed(rule,current_source_files):
  fail('NATIVE_OWNER_CAPABILITY_PENDING','Frozen residual needs actual reviewed original fixed-add composition')
 from .native_source555_children_family import(source555_child_constructor,ADD,_factory,_render_original,
  sdk_metadata_dependencies,_canonical_sdk_includes)
 from .native_owner_families import canonical
 module,p=source555_child_constructor(record)
 if module!=ADD:raise ValueError('Frozen residual cannot admit another fixed numerical family')
 shapes=[x['shape']for x in record['observation']['ports']]
 if not any(c.get('schema')=='ACTUAL_ORIGINAL_FROZEN_SCORE_DENSE_PROFILE_V1'and any(
  shapes[0]==[v['rows'],v['hidden']]for v in c['layers'])for c in parent_contexts):
  raise ValueError('Actual fixed-add caller is not the selected frozen decoder geometry')
 seals=rule['implementation_sources'];impl=record['implementation']
 if rule.get('sdk_metadata_dependencies')!=sdk_metadata_dependencies()or any(seals.get(k)!=v for k,v in impl['source_files'].items()):
  raise ValueError('Frozen residual qualified original source/SDK metadata identity changed')
 import tt_finetune
 operation=_factory(module,p);entry=operation_entry(operation)
 if(entry.operation_id,entry.version_tag)!=(record['operation_id'],record['version_tag']):raise ValueError('Actual residual original constructor identity changed')
 if _normalized_implementation(impl)!=_normalized_implementation(implementation_descriptor(entry,Path(tt_finetune.__file__).resolve().parent)):
  raise ValueError('Actual residual original complete closure changed')
 item=record['artifact']
 if sha(item['path'])!=item['sha256']:raise ValueError('Actual frozen residual artifact changed')
 actual=json.loads(Path(item['path']).read_text());metadata=actual.pop('operand_metadata',None)
 ports=record['observation']['ports']
 if metadata is None or metadata.get('shapes')!=shapes or metadata.get('dtypes')!=['bf16']*3 or metadata.get('arg_roles')!='in,in,out'or metadata.get('mesh_shape')!=[1,1]:
  raise ValueError('Actual frozen residual source operands/roles/layout metadata changed')
 expected=_render_original(module,canonical(p).decode(),canonical([dict(shape=x['shape'],dtype=x['dtype'])for x in ports]).decode())
 if canonical(_canonical_sdk_includes(actual,rule.get('sdk_cpp_dependencies')))!=canonical(_canonical_sdk_includes(expected,rule.get('sdk_cpp_dependencies'))):
  raise ValueError('Actual frozen residual complete original CPP/CB/NoC/kernel tables changed')
 if not record.get('used_generic_indices'):raise ValueError('Frozen residual constructed-only program is not actual execution')
 return dict(family=RESIDUAL,rows=p['rows'],columns=p['columns'],operation_id=record['operation_id'],
  observation_identity=identity(record['observation']),artifact_sha256=item['sha256'],
  complete_original_program_and_typed_ports_verified=True)


def verify_frozen_head_native_images(source_modules,rule,*,current_source_files,parent_contexts,lineage_pin):
 """Bind the original SDK literal matmul alternative to actual Source images.

 Artifact-v4's literal TTNN matmul is not a GenericOp. Keep that distinction:
 require the actual typed forward AND dHidden matmuls in immutable recorded
 images; no unused custom-call or a class name supplies executed coverage.
 """
 if rule.get('family')!=HEAD or not reviewed(rule,current_source_files):
  fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual raw-head literal needs reviewed Source322 authority')
 domains=set()
 for c in parent_contexts:
  if c.get('schema')!='ACTUAL_ORIGINAL_FROZEN_SCORE_DENSE_PROFILE_V1'or c.get('origin')!='LIVE_SOURCE_POST_UPDATE_METADATA':continue
  for rows,owner in c['output']['heads'].items():
   if c['output']['compiler_elections'][str(owner['sequence'])]['caller_dtype']=='f32':
    domains.add((int(rows),owner['width'],owner['shape'][1]))
 if not domains:return []
 submitted,lineage_receipt=_successful_source_submits(lineage_pin,source_modules)
 found={domain:{'forward':[],'backward':[]}for domain in domains}
 def port(t,shape,dtype):
  desc=t['desc'];mem=desc['layout']['memory_desc']
  return(desc['shape']==shape and desc.get('local_shape',shape)==shape
   and desc.get('mesh_shape',[1,1])==[1,1]and desc.get('shard_status','Unsharded')=='Unsharded'
   and mem.get('storage_type')=='Device'and mem.get('data_type')==dtype
   and mem.get('tile_shape')==dict(x=32,y=32)
   and mem.get('memory_config')==dict(tensor_memory_layout='Interleaved',buffer_type='DRAM'))
 for module in source_modules:
  for field in('image','metadata'):
   if sha(module[field]['path'])!=module[field]['sha256']:raise ValueError('Actual head Source image/metadata changed')
  doc=json.loads(Path(module['metadata']['path']).read_text())
  for pi,p in enumerate(doc['programs']):
   calls=submitted.get((module['image']['binary_id'],pi),[])
   if not calls:continue  # Compiled images/programs alone are not executed evidence.
   for oi,operation in enumerate(p['operations']):
    if operation['type_type']!='MatmulOp':continue
    op=operation['type']
    for(n,h,v),phases in found.items():
     for phase,shapes,dtypes in(
      ('forward',([n,h],[v,h],[n,v]),('Float32','BFloat16','BFloat16')),
      ('backward',([n,v],[v,h],[n,h]),('BFloat16','BFloat16','BFloat16'))):
      if not all(port(op[k],s,dt)for k,s,dt in zip(('a','b','out'),shapes,dtypes)):continue
      cfg=op.get('compute_config')
      if(op.get('transpose_a')is not False or op.get('transpose_b')is not(phase=='forward')
       or cfg!=dict(math_fidelity='HiFi4',math_approx_mode=True,fp32_dest_acc_en=True,
        packer_l1_acc=False,dst_full_sync_en=False)):
       raise ValueError('Actual raw-head forward/VJP native matmul reduction/precision changed')
      optional=op.get('optional_output_tensor')
      if optional is not None and not port(optional,shapes[2],dtypes[2]):
       raise ValueError('Actual raw-head native destination dtype/layout changed')
      phases[phase].append(dict(image=module['image'],metadata=module['metadata'],program_index=pi,operation_index=oi,
       actual_submit_call_ids=list(calls),actual_operation_identity=identity(operation),original_source_tensor_ids={k:op[k]['global_id']for k in('a','b','out')},
       shapes=shapes,dtypes=dtypes,compute_config=cfg))
 result=[]
 for(n,h,v),phases in found.items():
  if any(not rows for rows in phases.values()):
   raise ValueError('Actual elected raw head lacks its complete typed forward/VJP native-image pair')
  result.append(dict(family=HEAD,rows=n,hidden=h,vocabulary=v,actual_native_matmuls=phases,
   original_literal_matmul_source_semantics_and_actual_typed_image_verified=True,
   literal_TTNN_operation_NOT_GenericOp=True,source_owner_root_binding_required=True,
   actual_successful_submit_lineage=lineage_receipt,successful_submit_is_NOT_device_CQ_completion=True,
   full_signed_SourceNative_physical_padding_CQ_required=True))
 return result


def _successful_source_submits(lineage_pin,source_modules):
 """Read the captured, immutable actual submit ledger, never compiler presence.

 Normal capture validation remains authoritative for payload/value lineage.
 This narrower join only binds each evidence program to its successful real
 runtime submit and original immutable binary. No completion is inferred from
 a successful asynchronous HOST API return.
 """
 if(not isinstance(lineage_pin,dict)or set(lineage_pin)-{'path','sha256','bytes'}
  or not lineage_pin.get('path')or not lineage_pin.get('sha256')
  or sha(lineage_pin['path'])!=lineage_pin['sha256']):
  raise ValueError('Actual raw-head submitted-program lineage pin missing/changed')
 path=Path(lineage_pin['path']).resolve(strict=True);document=json.loads(path.read_text())
 if(document.get('schema')!='experimental_public_HOST_boundary_payload_lineage_v1'
  or document.get('recording_failed')is not False
  or document.get('retains_runtime_tensor_handles')is not False
  or document.get('adds_waits_readbacks_or_numerical_operations')is not False):
  raise ValueError('Actual raw-head submission lineage is incomplete or altered')
 binaries={}
 for row in document['immutable_binaries']:
  bid=row['binary_id']
  if type(bid)is not int or bid<0 or bid in binaries or type(row.get('bytes'))is not int or row['bytes']<=0:
   raise ValueError('Actual raw-head immutable binary identity is ambiguous')
  candidate=(path.parent/'binaries'/row['filename']).resolve(strict=True)
  if not candidate.is_relative_to((path.parent/'binaries').resolve(strict=True)):
   raise ValueError('Actual raw-head immutable image escaped its captured binary root')
  binaries[bid]=(candidate,row['bytes'])
 modules={}
 for module in source_modules:
  image=module['image'];bid=image['binary_id']
  if bid in modules or bid not in binaries:
   raise ValueError('Actual raw-head Source image identity missing/duplicated in submitted lineage')
  candidate,expected_bytes=binaries[bid]
  if(Path(image['path']).resolve(strict=True)!=candidate or candidate.stat().st_size!=expected_bytes
   or sha(candidate)!=image['sha256']):
   raise ValueError('Actual raw-head Source image does not match its submitted lineage binary')
  metadata=module['metadata']
  if sha(metadata['path'])!=metadata['sha256']:raise ValueError('Actual raw-head submitted image metadata changed')
  modules[bid]=len(json.loads(Path(metadata['path']).read_text())['programs'])
 events=document['events'];call_ids=[event['call_id']for event in events]
 if(any(type(i)is not int or i<0 for i in call_ids)or len(set(call_ids))!=len(call_ids)
  or sorted(call_ids)!=list(range(len(call_ids)))):
  raise ValueError('Actual raw-head submission call identity ledger is incomplete/duplicated')
 submitted={}
 for event in events:
  if event['kind']!='submit':continue
  bid,program=event['binary_id'],event['program']
  if(type(bid)is not int or bid not in binaries or type(program)is not int or program<0
   or bid not in modules or program>=modules[bid]):
   raise ValueError('Actual raw-head submit escaped its immutable binary/program roster')
  if event.get('real_exception')is not False:continue  # Failed same-shaped decoys supply no coverage.
  start,end=event.get('start_HOST_steady_ns'),event.get('end_HOST_steady_ns')
  if(type(start)is not int or type(end)is not int or not 0<=start<=end
   or event.get('concurrent_calls_on_entry')!=1):
   raise ValueError('Actual raw-head submit did not finish its recorded single-call HOST boundary')
  submitted.setdefault((bid,program),[]).append(event['call_id'])
 return submitted,dict(path=str(path),sha256=lineage_pin['sha256'],
  actual_successful_submit_calls=sum(map(len,submitted.values())),
  only_exact_binary_id_and_program_index_pairs_supply_executed_evidence=True)

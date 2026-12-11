"""Existing Source311/337/338 parallel FP32-probability attention relation.

BF16 model/caller; internal probability/adjoint precision remains original.
No numerical execution, geometry allowlist, new backend or parent grant.
"""
from dataclasses import fields
import json
import math
from pathlib import Path
import struct
from .native_owner_families import fail,identity,sha
FAMILY='ORIGINAL_SOURCE311_337_TYPED_PARALLEL_ATTENTION_OWNER_V1'
PROGRAM='ORIGINAL_SOURCE311_337_PARALLEL_FP32_PROBABILITY_PROGRAM_V1'
CONTRACT='architecture_safe_compiled_tt_parallel_affine_replay'
ATT=('tt_finetune.runtime.dense_two_axis_compiled_fp32_attention','DenseTwoAxisCompiledFP32Attention')
PAD=('tt_finetune.runtime.dense_two_axis_compiled_fp32_attention','DenseTwoAxisCompiledPaddedFP32Attention')
CLASSES={ATT,PAD}
BF16='torch.bfloat16'


def _kind(x):return type(x).__module__,type(x).__qualname__
def _key(x):return x.get('module'),x.get('qualname')
def _need(value,message):
 if not value:fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
def _reviewed(rule,sources):
 return(rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'and rule.get('independent_numerical_evidence')
  and rule.get('parameterized_source_proof')and rule.get('Source_transport_is_independent_numerical_reference')is False
  and rule.get('implementation_sources')and all(sources.get(k)==v for k,v in rule['implementation_sources'].items()))


def source_parallel_attention_metadata(owner,*,consumer=None):
 if _kind(owner)not in CLASSES:return None
 from .native_owner_families import _metadata
 def tensor(x):return dict(shape=list(x.shape),dtype=str(x.dtype),device_type=x.device.type)
 def position(x):
  if x is None:return None
  inner=getattr(x,'inner',x);rope=inner.rope
  return dict(class_name=list(_kind(x)),inner_class=list(_kind(inner)),rope_class=list(_kind(rope)),
   sequence=rope.sequence,rotary=rope.rotary_dimension,logical=rope.logical_head_dimension,physical=rope.head_dimension,
   tables=[tensor(t)for t in rope.tensors],batch=getattr(x,'batch_size',1),per_example_sequence=getattr(x,'sequence_length',rope.sequence),
   source_semantic_contract=getattr(rope,'contract',None))
 observed=(consumer is not None and _kind(consumer)==('tt_finetune.runtime.dense_ordinary_layer','DenseOrdinaryLayer')
  and consumer.logical_head_attention is owner)
 g=owner.geometry
 return dict(schema='ACTUAL_SOURCE311_337_PARALLEL_ATTENTION_OWNER_V1',device_type=owner.device.type,
  batch=owner.batch_size,sequence=owner.sequence_length,flat_rows=owner.tokens,query_geometry=_metadata(owner.query_geometry),kv_geometry=_metadata(owner.kv_geometry),
  geometry=_metadata(g),scale=owner.scale,root_scale=owner.root_scale,loss_scale=owner.loss_forward_scale,
  loss_forward_contract=owner.loss_forward_contract,replay_position_contract=owner.replay_position_contract,
  resident_terminal=owner.resident_terminal,query_scale_operations=_metadata(owner.query_scale_operations),
  query_position=position(owner.query_position),key_position=position(owner.key_position),
  plans=dict(forward=_metadata(owner.native_forward_plan),**{phase:_metadata(p)for phase,p in owner.native_backward_plans.items()}),
  actual_source_consumer_observed=observed,actual_layer_contract=None if not observed else consumer.numerical_contract,
  actual_source_call=None if not observed else _metadata(consumer.attention_execution_contract),
  actual_source_mask_is_none=None if not observed else consumer.attention_mask_contract is None,
  source_shapes_and_wrapper_ids_are_NOT_physical_alias_completion_evidence=True)


def parallel_attention_relation(owner):
 _need(_key(owner)in CLASSES,'Different parallel attention mathematical owner')
 m=owner.get('actual_parallel_attention')
 if not isinstance(m,dict)or m.get('schema')!='ACTUAL_SOURCE311_337_PARALLEL_ATTENTION_OWNER_V1':raise ValueError('Actual typed parallel attention source metadata missing')
 b,s,n=(m[k]for k in('batch','sequence','flat_rows'));q=m['query_geometry']['fields'];k=m['kv_geometry']['fields']
 h,d,p=q['heads'],q['logical_dimension'],q['physical_dimension']
 if(any(type(v)is not int or v<=0 for v in(b,s,n,h,d,p))or n!=b*s or s%32 or p%32
  or q!=k or m['device_type']!='xla'or m['actual_source_consumer_observed']is not True
  or m['actual_layer_contract']!=CONTRACT or m['actual_source_mask_is_none']is not True
  or m['loss_forward_contract']!='compiled_tt_split_root_scale'
  or m['query_scale_operations']!=[]):raise ValueError('Parallel attention batch/head/position/scale/caller domain changed')
 # The exact bounded implementation stores its inherited constructor label,
 # but forward/backward call the BF16 HeadPosition interface for both labels.
 # Its distinct unrounded original-replay phase raises before any arithmetic.
 # Keep the padded owner's explicitly qualified BF16 constructor separate.
 labels=('bf16_heads','fp32_q_heads_k_tokens')if _key(owner)==ATT else('bf16_heads',)
 if m['replay_position_contract']not in labels:
  raise ValueError('Unknown parallel bounded position constructor contract')
 from .dense_head_geometry import DenseHeadGeometry
 from .dense_compiled_attention import compiled_sdpa_loss_scale,compiled_mha_resident_l1_fits
 if (m['query_geometry']['type']!='tt_finetune.runtime.dense_head_geometry.DenseHeadGeometry'
  or m['kv_geometry']['type']!=m['query_geometry']['type']or q!=vars(DenseHeadGeometry.tiled(heads=h,logical_dimension=d))):
  raise ValueError('Actual logical/physical head geometry no longer follows original typed transport')
 if((_key(owner)==PAD)!=(d==80 and p==96)or _key(owner)==ATT and(d not in(64,128)or d!=p)
  or m['scale']!=d**-.5 or m['root_scale']!=math.sqrt(m['scale'])
  or m['loss_scale']!=compiled_sdpa_loss_scale(m['scale'],contract=m['loss_forward_contract'])
  or m['resident_terminal']is not compiled_mha_resident_l1_fits(tokens=s,dimension=p)):
  raise ValueError('Actual parallel logical scale or resource-selected terminal precision changed')
 call=m['actual_source_call'];f=call.get('fields',{})
 if(call.get('type')!='tt_finetune.runtime.dense_attention_semantics.DenseAttentionExecutionContract'
  or f.get('algorithm')!='sdpa'or f.get('score_operand_dtype')!={'torch_dtype':BF16}
  or f.get('score_scale')!=m['scale']or f.get('score_output_dtype')is not None or f.get('probability_dtype')is not None
  or f.get('query_scale_operations')!=[]or f.get('query_scale_phases')!=[]or f.get('score_scale_operations')!=[]
  or f.get('probability_dropout')is not None or f.get('position_provenance')!=[]):
  raise ValueError('Actual parallel Source SDPA call does not match its qualified reported-forward/remat distinction')
 for position in(m['query_position'],m['key_position']):
  if position is None:continue
  if(position['inner_class']!=['tt_finetune.runtime.dense_head_position','DenseHeadPosition']
   or position['rope_class']!=['tt_finetune.runtime.dense_position','FullWidthPartialRope']
   or position['sequence']!=n or position['logical']!=d or position['physical']!=p
   or type(position['rotary'])is not int or not 0<position['rotary']<=d or position['rotary']%2
   or position['source_semantic_contract']is not None
   or position['batch']!=b or position['per_example_sequence']!=s
   or position['class_name']!=(['tt_finetune.runtime.dense_head_position','DenseHeadPosition']if b==1 else['tt_finetune.runtime.dense_batched_affine_gated_attention','BatchedHeadPosition'])):
   _need(False,'Distinct aligned/promoted/dynamic rotary owner needs its own existing source authority join')
  expected=[([1,1,n,p],BF16),([1,1,n,p],BF16),([1,1,1,p],BF16),([1,1,1,p],'torch.bool')]
  if[(r['shape'],r['dtype'])for r in position['tables']]!=expected or any(r['device_type']!='xla'for r in position['tables']):
   raise ValueError('Actual frozen split-prefix position tables/precision changed')
 if(m['query_position']is None)!=(m['key_position']is None):raise ValueError('Parallel Q/K position owner topology changed')
 return dict(batch=b,sequence=s,heads=h,logical_dimension=d,physical_dimension=p,score_scale=m['scale'],root_scale=m['root_scale'],loss_scale=m['loss_scale'],
  terminal='resident_root_after_final_dK_transpose_BF16'if m['resident_terminal']else'batched_root_before_final_dK_transpose_BF16',
  reported_forward='ORIGINAL_SDK_BF16_CAUSAL_SDPA_SPLIT_ROOT_LOSS_SCALE',replay='FP32_ROOT_Q_K_FP32_P_PV_TO_BF16',
  backward='FP32_P_ADJOINT_THEN_ORIGINAL_RESOURCE_SELECTED_ROOT_SCALE_CAST_TRANSPOSE',
  stored_position_constructor_label=m['replay_position_contract'],executed_position_contract='bf16_heads',
  query_position=m['query_position'],key_position=m['key_position'],actual_source_metadata_identity=identity(m))


def parallel_attention_selector_matches(owner,rule):
 if rule.get('family')!=FAMILY:return False
 try:parallel_attention_relation(owner)
 except(ValueError,RuntimeError,KeyError,TypeError):return False
 return True


def _plan(document):
 from .dense_two_axis_eager_attention import TwoAxisEagerPlan
 from ..kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan
 from ..kernels.tt_lang_two_axis_output_schedule import OutputFP32Forward,OutputFP32Backward
 classes={c.__module__+'.'+c.__qualname__:c for c in(TwoAxisEagerPlan,FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,OutputFP32Forward,OutputFP32Backward)}
 def decode(x):
  if not isinstance(x,dict):return x
  if set(x)=={'ieee754_binary64'}:return struct.unpack('>d',bytes.fromhex(x['ieee754_binary64']))[0]
  cls=classes.get(x.get('type'))
  if cls is None or set(x.get('fields',{}))!={f.name for f in fields(cls)}:raise ValueError('Different parallel native probability constructor')
  return cls(**{k:decode(v)for k,v in x['fields'].items()})
 p=decode(document)
 if type(p)not in(FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,OutputFP32Forward,OutputFP32Backward)or p.mask_operation!='additive':raise ValueError('Parallel attention needs its actual additive all-FP32 probability plan')
 return p


def verify_parallel_attention_program(record,rule,*,current_source_files,owners):
 _need(rule.get('family')==PROGRAM and _reviewed(rule,current_source_files),'Parallel probability programs lack actual reviewed Source310/311 authority')
 impl=record['implementation'];seals=rule['implementation_sources']
 _need(all(seals.get(k)==v for k,v in impl.get('source_files',{}).items()),'Parallel probability captured an unreviewed dependency')
 from .native_source555_projection_family import _normalized_implementation
 from .native_owner_families import implementation_descriptor
 from ..kernels.tt_lang_two_axis_fp32_probability import build_fp32_probability_forward,build_fp32_probability_backward
 import tt_finetune
 matched={};root=Path(tt_finetune.__file__).resolve().parent
 for owner in owners:
  if _key(owner)not in CLASSES:continue
  relation=parallel_attention_relation(owner)
  for phase,document in owner['actual_parallel_attention']['plans'].items():
   p=_plan(document)
   if phase!=getattr(p,'phase','forward'):raise ValueError('Actual parallel probability phase differs from selected owner')
   operation=(build_fp32_probability_forward if phase=='forward'else build_fp32_probability_backward)(p);entry=operation._tt_lang_operation_entry
   if entry.operation_id!=record['operation_id']or entry.version_tag!=record['version_tag']:continue
   expected=implementation_descriptor(entry,root)
   if _normalized_implementation(impl)!=_normalized_implementation(expected):raise ValueError('Actual parallel probability complete Source implementation/closure changed')
   matched[identity(document)]=(document,p,relation)
 if len(matched)!=1:raise ValueError('No unique actual selected parallel probability plan/builder identity')
 document,p,relation=next(iter(matched.values()));phase=getattr(p,'phase','forward')
 v=list(p.vector_shape);st=list(p.statistics_shape);shapes=[v]*4+[st]*2 if phase=='forward'else[v]*4+[st]*2+([]if phase=='row_correction'else[st])+([st]if phase=='row_correction'else[v]if phase=='dq'else[v,v])
 roles=list(p.arg_roles);ports=record['observation']['ports']
 if(record['arg_roles']!=roles or record['observation']['attributes']['arg_roles'].split(',')!=roles
  or[port['shape']for port in ports]!=shapes or any(port['dtype']!='f32'for port in ports)):
  raise ValueError('Actual parallel probability changes FP32 vector/statistic/output ports')
 item=record['artifact']
 if sha(item['path'])!=item['sha256']:raise ValueError('Actual parallel probability artifact changed')
 actual=json.loads(Path(item['path']).read_text());expected=dict(format_version=4,external_num_tensors=len(ports),num_tensors=len(ports),programs=[p.program()],internal_tensors=[])
 from .native_used_owner_census import artifact_programs
 typed=[dict(shape=shape,dtype='Float32',memory='DRAM')for shape in shapes]
 if artifact_programs(actual,typed)!=artifact_programs(expected,typed):raise ValueError('Parallel probability CPP/CB/NoC/config/port tables changed')
 if not record.get('used_generic_indices'):raise ValueError('Unexecuted probability construction is not numerical coverage')
 return dict(family=PROGRAM,phase=phase,actual_plan=document,actual_geometry={k:relation[k]for k in('batch','sequence','heads','physical_dimension')},
  operation_id=record['operation_id'],artifact_sha256=item['sha256'],complete_original_program_and_typed_ports_verified=True)


def verify_parallel_attention_children(owners,rules,*,programs,current_source_files):
 result=[]
 for owner in owners:
  if _key(owner)not in CLASSES:continue
  relation=parallel_attention_relation(owner)
  matched=[r for r in rules if r.get('family')==FAMILY and _reviewed(r,current_source_files)
   and all(owner.get(k)==r.get(k)for k in('module','qualname','source','source_sha256','class_source_sha256','implementation_mro'))]
  _need(matched,'Actual parallel attention class/mathematical source domain awaits review')
  g={k:relation[k]for k in('batch','sequence','heads','physical_dimension')}
  pp=[p for p in programs if p.get('family')==PROGRAM and p.get('actual_geometry')==g and p.get('complete_original_program_and_typed_ports_verified')is True]
  _need({p['phase']for p in pp}=={'forward','row_correction','dq','dkdv'},'Actual parallel owner lacks all four source-qualified bounded probability phases')
  for phase,plan in owner['actual_parallel_attention']['plans'].items():
   _need(any(p['phase']==phase and p['actual_plan']==plan for p in pp),'Actual parallel selected plan differs from reviewed program')
  result.append(dict(actual_owner=owner,relation=relation,matched_families=[r['id']for r in matched],programs=pp))
 return None if not result else dict(schema='REVIEWED_SOURCE311_337_PARALLEL_ATTENTION_CHILDREN_V1',attention=result,
  parent_projection_norm_GELU_RNG_physical_and_instance_gates_still_required=True,exact_physical_peak='UNKNOWN')


def verify_parallel_position_program(record,rule,*,current_source_files,owners):
 """Existing BF16 partial-RoPE word permutation, bound to actual Q/K owners."""
 _need(rule.get('family')==PROGRAM and _reviewed(rule,current_source_files),
  'Parallel position transport lacks its reviewed original position authority')
 from .native_source555_projection_family import _normalized_implementation
 from .native_owner_families import implementation_descriptor,canonical
 from .native_source555_children_family import _no_client,_isolated_function,sdk_metadata_dependencies
 from ..kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation,partial_rotary_channel_order
 if rule.get('position_sdk_metadata_dependencies')!=sdk_metadata_dependencies():
  raise ValueError('Original position transport SDK metadata compiler changed')
 impl=record['implementation'];seals=rule['implementation_sources']
 _need(all(seals.get(k)==v for k,v in impl['source_files'].items()),'Actual position transport source changed')
 import tt_finetune
 root=Path(tt_finetune.__file__).resolve().parent;matches={}
 for owner in owners:
  if _key(owner)not in CLASSES:continue
  r=parallel_attention_relation(owner)
  for position in(r['query_position'],r['key_position']):
   if position is None:continue
   rows=r['batch']*r['heads']*r['sequence'];columns=r['physical_dimension']
   order=partial_rotary_channel_order(columns,position['rotary'])
   op=build_tt_lang_dense_column_permutation(rows=rows,columns=columns,order=order)
   entry=op._tt_lang_operation_entry
   if entry.operation_id==record['operation_id']and entry.version_tag==record['version_tag']:
    matches[(rows,columns,order)]=(entry,implementation_descriptor(entry,root))
 if len(matches)!=1:raise ValueError('Position transport has no unique actual frozen Q/K geometry/order')
 (rows,columns,order),(entry,expected)=next(iter(matches.items()))
 if _normalized_implementation(impl)!=_normalized_implementation(expected):
  raise ValueError('Position transport factory/closure/precision differs from original BF16 owner')
 ports=record['observation']['ports'];attributes=record['observation']['attributes']
 if(record['arg_roles']!=['in','out']or attributes.get('arg_roles')!='in,out'
  or attributes.get('kernel_id')!=entry.operation_id or attributes.get('version_tag')!=entry.version_tag
  or attributes.get('shard_spec','')!=''or len(ports)!=2
  or any(p['shape']!=[rows,columns]or p['dtype']!='bf16'for p in ports)):
  raise ValueError('Position permutation changed its BF16 in/out ABI')
 item=record['artifact']
 if sha(item['path'])!=item['sha256']:raise ValueError('Actual position transport artifact changed')
 actual=json.loads(Path(item['path']).read_text());metadata=actual.pop('operand_metadata',None)
 if(not isinstance(metadata,dict)or metadata.get('shapes')!=[[rows,columns]]*2
  or metadata.get('dtypes')!=['bf16']*2 or metadata.get('arg_roles')!='in,out'
  or metadata.get('mesh_shape')!=[1,1]or metadata.get('shard_spec')not in(None,'')):
  raise ValueError('Position transport physical operand metadata changed')
 _no_client()
 import tempfile
 from contextlib import redirect_stdout,redirect_stderr
 from tt_torch import tt_lang as sdk
 private=sdk.OperationEntry(operation_id=entry.operation_id,version_tag=entry.version_tag,
  arg_roles=entry.arg_roles,impl=_isolated_function(entry.impl))
 before=dict(sdk._RESOLVED_ARTIFACT_CACHE)
 args=sdk._make_deviceless_ttnn_args([[rows,columns]]*2,['bf16']*2,['']*2)
 with tempfile.TemporaryFile(mode='w+')as log,redirect_stdout(log),redirect_stderr(log):
  rebuilt=json.loads(sdk._serialize_compiled_operation(sdk._drive_ttl_compile(private,args)))
 if sdk._RESOLVED_ARTIFACT_CACHE!=before:raise RuntimeError('Position metadata review mutated Source resolver cache')
 _no_client()
 if canonical(actual)!=canonical(rebuilt):raise ValueError('Position complete CPP/CB/NoC/core/port tables differ from original source')
 if not record.get('used_generic_indices'):raise ValueError('Unexecuted position transport is not coverage')
 return dict(family=PROGRAM,phase='position_word_permutation',rows=rows,columns=columns,order=list(order),
  actual_operation_id=entry.operation_id,complete_original_program_and_typed_ports_verified=True,
  dtype='bf16',publish_bits=False,physical_ownership_guards_still_required=True)


def verify_parallel_residual_program(record,rule,*,current_source_files,parent_contexts):
 """Original parallel parent's ordered BF16 adds, through the existing verifier."""
 from copy import deepcopy
 from . import native_source555_children_family as original
 from .native_affine_residual_family import _leaves
 _need(rule.get('family')=='ORIGINAL_SOURCE552_AFFINE_LITERAL_RESIDUAL_ADD_TABLES_V1'
  and rule.get('source232_parallel_literal_residual_ADD_qualified')is True,
  'Parallel literal residual lacks its reviewed original caller authority')
 module,p=original.source555_child_constructor(record)
 if module!=original.ADD:raise ValueError('Parallel residual relation cannot qualify another operation')
 contexts=[]
 for context in parent_contexts:
  if(context.get('schema')!='ACTUAL_SOURCE232_PARALLEL_AFFINE_PARENT_V1'
   or context.get('origin')!='LIVE_SOURCE_POST_UPDATE_METADATA'
   or context.get('replay_bound_to_selected_engine')is not True):continue
  for layer in context['layers']:
   if(layer['tokens'],layer['hidden'])!=(p['rows'],p['columns']):continue
   block=layer['block'];f=block['fields']
   if(layer['numerical_contract']!=CONTRACT or layer['replay_is_selected']is not True
    or layer['parallel']is not True or any(layer[k]is not False for k in('post_norm','residual_dropout',
      'projection_dropout','gated_mlp','activation_expression','partial_QKV','fused_qkv_word_transport_enabled'))
    or block['type']!='tt_finetune.runtime.dense_block_observation.DenseBlockContract'
    or f['dropout_sites']!=[]or f['attention_norm']!='input'or f['mlp_norm']!='post'
    or f['mlp_source_tree']!=['input']or sorted(_leaves(f['output_tree']))!=['attention','input','mlp']
    or layer['batch']*layer['sequence']!=p['rows']):
    raise ValueError('Parallel residual actual ordered BF16 caller tree changed')
   contexts.append(dict(layer=layer['index'],output_tree=f['output_tree'],rows=p['rows'],columns=p['columns']))
 _need(contexts,'No actual original parallel residual caller')
 delegate=deepcopy(rule);delegate['family']=original.FAMILY
 child=original.verify_source555_numerical_child(record,delegate,current_source_files=current_source_files)
 return dict(family=rule['family'],actual_parallel_callers=contexts,source_child=child,
  full_actual_source_factory_tables_and_typed_ports_verified=True,
  parent_and_instance_numerical_physical_RNG_gates_still_required=True)

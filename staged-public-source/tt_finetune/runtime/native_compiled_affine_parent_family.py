"""Source552 sequential affine parent and its original bounded attention child.

Read actual selected metadata and original rendered programs. No training,
reference execution, tensor reads, model-name dispatch or blanket Dense grant.
Parallel/shared/frozen/stochastic/profile parents remain separate obligations.
"""
from dataclasses import fields
import json
from pathlib import Path
import struct
from .native_owner_families import fail,identity,sha

FAMILY='ORIGINAL_SOURCE552_SEQUENTIAL_AFFINE_DENSE_PARENT_V1'
PROGRAM='ORIGINAL_SOURCE552_NATIVE_LOOP_AFFINE_ATTENTION_PROGRAM_V1'
CONTRACT='architecture_safe_compiled_tt_affine_pre_norm_replay'
ENGINE=('tt_finetune.runtime.dense_training_engine','DenseTrainingEngine')
BUCKET=('tt_finetune.runtime.dense_buckets','BucketedDenseTrainingEngine')
CHAIN=('tt_finetune.runtime.dense_layer_chain','DenseLayerChain')
LAYER=('tt_finetune.runtime.dense_ordinary_layer','DenseOrdinaryLayer')
REPLAY=('tt_finetune.runtime.dense_compiled_affine_replay','DenseCompiledAffineReplay')
ATT=('tt_finetune.runtime.dense_two_axis_native_loop_attention','DenseNativeLoopCompiledEagerAttention')
CORE=('tt_finetune.runtime.dense_two_axis_native_loop_attention','NativeLoopTwoAxisEagerAttention')
CLASSES={ENGINE,BUCKET,CHAIN,LAYER,REPLAY,ATT,CORE}
SOURCES=('runtime/dense_training_engine.py','runtime/dense_buckets.py','runtime/dense_layer_chain.py',
 'runtime/dense_ordinary_layer.py','runtime/dense_compiled_replay.py','runtime/dense_compiled_affine_replay.py',
 'runtime/dense_block_observation.py','runtime/dense_two_axis_native_loop_attention.py',
 'runtime/dense_two_axis_compiled_eager_attention.py','runtime/dense_bounded_compiled_eager_attention.py',
 'runtime/dense_compiled_eager_attention.py','runtime/dense_eager_layer_attention.py',
 'runtime/dense_two_axis_eager_attention.py','runtime/native_dense_dispatch_context.py',
 'runtime/native_compiled_affine_parent_family.py','runtime/dense_native_norm_causal_edges.py',
 'runtime/dense_causal_edges.py')
BF16='torch.bfloat16'


def _kind(value):return type(value).__module__,type(value).__qualname__
def _key(row):return row.get('module'),row.get('qualname')
def _need(ok,text):
 if not ok:fail('NATIVE_OWNER_CAPABILITY_PENDING',text)
def _same(a,b):return identity(a)==identity(b)


def _cache_key(key,batch,sequence,maximum_batch):
 return(type(key)is int and key==sequence and batch==maximum_batch)or(
  type(key)is tuple and len(key)==2 and all(type(v)is int for v in key)
  and key==(batch,sequence)and batch!=maximum_batch)


def _source_geometry_cache(executor):
 """Observe actual cached wrappers; object identity is NOT physical alias proof."""
 e=executor.engine;chains=getattr(e,'_chains',None)
 if chains is None:return None  # Preserve the existing direct singleton owner.
 replays=getattr(e,'_geometry_replay_owners',{})
 packed=e.packed;maximum=packed.shape.batch_size
 sequences=tuple(getattr(e,'sequence_buckets',()))
 edge=getattr(getattr(executor,'edges',None),'output_edges',getattr(executor,'edges',None))
 binding=getattr(edge,'compiled_replay_binding',{})
 selected=[key for key,value in chains.items()if value is e.chain]
 entries=[]
 for key,chain in chains.items():
  p=chain.packed;b,s=p.shape.batch_size,p.shape.sequence_length
  replay=replays.get(key);layers=[]
  for index,layer in enumerate(chain.layers):
   attention=layer.eager_attention;core=getattr(attention,'owner',None)
   layers.append(dict(layer=layer.layer.index,batch=layer.batch_size,sequence=layer.sequence_length,
    tokens=layer.tokens,numerical_contract=layer.numerical_contract,
    layer_class=list(_kind(layer)),layer_is_same_canonical_record=(index<len(p.canonical.layers)and layer.layer is p.canonical.layers[index]),
    replay_is_own_cached_replay=layer.compiled_replay_owner is replay,
    attention_classes=[list(_kind(attention)),list(_kind(core))],
    norm_classes={slot:list(_kind(value))for slot,value in layer.native_norms.items()},
    projection_classes={role:list(_kind(value))for role,value in layer.projections.items()},
    all_projection_rows_match_actual_geometry=all(value.tokens==b*s for value in layer.projections.values()),
    same_source_device=(layer.device==e.device and getattr(core,'device',None)==e.device
     and all(value.device==e.device for value in(*layer.projections.values(),*layer.native_norms.values()))),
    instance_method_overrides=[name for name in('forward','backward','_forward','_backward_dropout')if name in vars(layer)]))
  entries.append(dict(key=list(key)if type(key)is tuple else key,key_is_actual_geometry=_cache_key(key,b,s,maximum),
   geometry=dict(batch=b,sequence=s,layers=len(chain.layers)),chain_class=list(_kind(chain)),
   replay_class=list(_kind(replay)),chain_is_selected=chain is e.chain,replay_is_selected=replay is e.compiled_replay_owner,
   packed_ABI=p.abi_version,same_canonical=p.canonical is packed.canonical,
   same_trainable_pages_wrapper=p.trainable_pages is packed.trainable_pages,
   same_gradient_plan_wrapper=p.gradient_plan is packed.gradient_plan,
   same_parameter_order=tuple(p.canonical.parameter_order)==tuple(packed.canonical.parameter_order),
   chain_pending=bool(chain._pending),chain_failed=bool(chain._failed),
   replay_same_engine=getattr(replay,'engine',None)is e,
   replay_ready=getattr(replay,'ready',None),replay_float_top_present=getattr(replay,'float_top',None)is not None,
   replay_norm_contract=getattr(replay,'norm_execution_contract',None),
   replay_deferred_source_retirement=getattr(replay,'defer_forward_affine_source_retirement',None),
   retained_previous_generation_roots={name:getattr(replay,name,None)is not None for name in('input_hidden','parameters','replay_hidden')},
   layers=layers))
 entries.sort(key=lambda row:(row['geometry']['batch'],row['geometry']['sequence']))
 return dict(schema='ACTUAL_SOURCE552_CACHED_GEOMETRY_OWNERS_V1',
  configured_maximum_batch=maximum,configured_sequence_buckets=list(sequences),entries=entries,
  packed_trainable_pages=dict(shape=list(packed.trainable_pages.shape),dtype=str(packed.trainable_pages.dtype)),
  packed_gradient_shape=list(packed.gradient_plan.physical_shape),
  current_optimizer_state=dict(shape=list(e.optimizer_state.shape),dtype=str(e.optimizer_state.dtype)),
  cache_and_replay_key_sets_equal=set(chains)==set(replays),
  unique_chain_wrappers=len({id(value)for value in chains.values()})==len(chains),
  unique_replay_wrappers=len({id(value)for value in replays.values()})==len(replays),
  selected_chain_has_unique_cache_key=len(selected)==1,
  selected_replay_is_same_key=(len(selected)==1 and replays.get(selected[0])is e.compiled_replay_owner),
  engine_pending_shape=e._pending_shape is not None,engine_pending_gradients=e._pending_gradients is not None,
  final_norm_replay_is_selected=binding.get('owner')is e.compiled_replay_owner,
  final_norm_replay_same_engine=getattr(binding.get('owner'),'engine',None)is e,
  old_graphs_are_retained_NOT_retirement_or_active_only_memory_credit=True,
  wrapper_bindings_ARE_NOT_physical_alias_or_completed_CQ_proof=True)


def _geometry_cache_relation(context):
 cache=context.get('geometry_cache')
 if cache is None:
  _need(context['constructed_chains']==1,'Multiple affine geometries require actual cached-chain/replay ownership metadata')
  return None
 _need(cache.get('schema')=='ACTUAL_SOURCE552_CACHED_GEOMETRY_OWNERS_V1',
  'Actual affine cached geometry metadata schema missing')
 maximum=cache.get('configured_maximum_batch');sequences=cache.get('configured_sequence_buckets')
 _need(type(maximum)is int and maximum>0 and isinstance(sequences,list)and sequences
  and all(type(s)is int and s>0 and s%32==0 for s in sequences)and sequences==sorted(set(sequences)),
  'Actual configured affine physical geometry plan changed')
 _need(all(cache.get(k)is True for k in('cache_and_replay_key_sets_equal','unique_chain_wrappers','unique_replay_wrappers',
  'selected_chain_has_unique_cache_key','selected_replay_is_same_key','final_norm_replay_is_selected','final_norm_replay_same_engine',
  'old_graphs_are_retained_NOT_retirement_or_active_only_memory_credit','wrapper_bindings_ARE_NOT_physical_alias_or_completed_CQ_proof'))
  and cache.get('engine_pending_shape')is False and cache.get('engine_pending_gradients')is False,
  'Affine geometry selection lost idle same-engine replay/head/cache ownership')
 roots=cache.get('packed_trainable_pages',{});state=cache.get('current_optimizer_state',{})
 shape=roots.get('shape',[])
 _need(len(shape)==2 and all(type(v)is int and v>0 for v in shape)and shape[0]%32==0 and shape[1]==32
  and roots.get('dtype')==BF16 and state==dict(shape=[3*shape[0],32],dtype=BF16)
  and cache.get('packed_gradient_shape')==shape,'Actual affine cache trainable/gradient/p-m-v root shape or precision differs')
 entries=cache.get('entries');_need(isinstance(entries,list)and len(entries)==context['constructed_chains'],
  'Actual affine cache/replay entry roster is incomplete')
 geometries=[];selected=[]
 for row in entries:
  g=row['geometry'];b,s,n=(g[k]for k in('batch','sequence','layers'))
  key=tuple(row['key'])if isinstance(row['key'],list)else row['key']
  _need(type(b)is int and 0<b<=maximum and s in sequences and n==context['geometry']['layers']
   and row.get('key_is_actual_geometry')is True and _cache_key(key,b,s,maximum),
   'Actual affine cached key/B/S/layer geometry differs from configured plan')
  _need(row.get('chain_class')==list(CHAIN)and row.get('replay_class')==list(REPLAY)
   and row.get('packed_ABI')==context['packed_ABI']and all(row.get(k)is True for k in(
    'same_canonical','same_trainable_pages_wrapper','same_gradient_plan_wrapper','same_parameter_order','replay_same_engine'))
   and row.get('chain_pending')is False and row.get('chain_failed')is False
   and type(row.get('replay_ready'))is bool and row.get('replay_float_top_present')is False
   and row.get('replay_norm_contract')=='recorded_architecture_safe_affine'
   and row.get('replay_deferred_source_retirement')is True,
   'Actual affine cached owner/packed ABI/generation-boundary binding changed')
  _need(isinstance(row.get('retained_previous_generation_roots'),dict)
   and set(row['retained_previous_generation_roots'])=={'input_hidden','parameters','replay_hidden'}
   and all(type(value)is bool for value in row['retained_previous_generation_roots'].values()),
   'Actual inactive affine retained graph scope is unobserved')
  _need(len(row['layers'])==n,'Actual cached affine decoder layer roster incomplete')
  for index,layer in enumerate(row['layers']):
   _need(layer['layer']==index and layer['batch']==b and layer['sequence']==s and layer['tokens']==b*s
    and layer['layer_class']==list(LAYER)and layer['numerical_contract']==CONTRACT
    and layer['layer_is_same_canonical_record']is True and layer['replay_is_own_cached_replay']is True
    and layer['attention_classes']==[list(ATT),list(CORE)]
    and layer['norm_classes']=={slot:['tt_finetune.runtime.dense_compiled_affine_norm','DenseCompiledAffineNorm']for slot in('input','post')}
    and layer['projection_classes']=={role:['tt_finetune.runtime.dense_projection','DenseProjectionOwner']for role in('q','k','v','o','mlp_up','mlp_down')}
    and layer['all_projection_rows_match_actual_geometry']is True and layer['same_source_device']is True
    and layer['instance_method_overrides']==[],
    'Actual inactive affine typed layer/replay/projection/norm/attention constructor binding changed')
  geometries.append((b,s))
  if row.get('chain_is_selected')is True or row.get('replay_is_selected')is True:
   _need(row.get('chain_is_selected')is True and row.get('replay_is_selected')is True,
    'Actual affine selected chain/replay geometries differ')
   selected.append((b,s))
 _need(len(set(geometries))==len(entries)and selected==[(context['geometry']['batch'],context['geometry']['sequence'])],
  'Actual affine selected or cached geometry is missing/ambiguous')
 return dict(configured_maximum_batch=maximum,configured_sequence_buckets=sequences,
  actual_constructed_geometries=[list(v)for v in sorted(geometries)],
  actual_selected_geometry=list(selected[0]),packed_trainable_pages=roots,current_optimizer_state=state,
  packed_gradient_shape=cache['packed_gradient_shape'],same_canonical_parameter_and_replay_wrapper_bindings_verified=True,
  inactive_previous_generation_graphs_preserved_without_memory_credit=True,
  every_executed_geometry_requires_its_own_selected_child_program_and_SourceNative_instance_gates=True,
  physical_alias_retirement_and_peak_acceptance=False)


def _cached_endpoint_domains(endpoints,cache,batch,sequence,hidden):
 inputs=endpoints.get('inputs',[]);final=endpoints.get('output',{}).get('actual_final_norm_domains',[])
 def allowed(row):
  return(type(row.get('batch'))is int and 0<row['batch']<=cache['configured_maximum_batch']
   and row.get('sequence')in cache['configured_sequence_buckets']and row.get('hidden')==hidden)
 return(bool(inputs)and bool(final)and all(allowed(row)for row in inputs+final)
  and any(row['batch']==batch and row['sequence']==sequence for row in inputs)
  and any(row['batch']==batch and row['sequence']==sequence for row in final))


def source_compiled_affine_parent(executor,*,execution_context=None):
 """Live preparation facts only; never synthesize old capture attestation."""
 e=executor.engine
 if _kind(e)not in(ENGINE,BUCKET)or e.numerical_contract!=CONTRACT:return None
 chain=e.chain;replay=e.compiled_replay_owner
 from .native_owner_families import _metadata
 from .native_dense_projection_family import dense_projection_contexts,dense_projection_metadata
 from .native_compiled_affine_child_family import compiled_affine_contexts,source_compiled_affine_metadata
 pc=dense_projection_contexts(executor);nc=compiled_affine_contexts(executor)
 layers=[]
 for layer in chain.layers:
  attention=layer.eager_attention;core=getattr(attention,'owner',None)
  projections=[]
  for role,value in layer.projections.items():
   p=value.projection
   projections.append(dict(role=role,path=p.path,parameter_names=[p.a_parameter_name,p.b_parameter_name],
    owner_class=list(_kind(value)),metadata=dense_projection_metadata(value,pc.get(id(value)))))
  geometry=getattr(core,'plan',None)
  plans=({phase:_metadata(plan)for phase,plan in core.native_backward_plans.items()}
    if _kind(core)==CORE else{})
  if _kind(core)==CORE:plans['forward']=_metadata(core.native_forward_plan)
  layers.append(dict(layer=layer.layer.index,batch=layer.batch_size,sequence=layer.sequence_length,
   tokens=layer.tokens,hidden=layer.descriptor.hidden_size,intermediate=layer.descriptor.intermediate_size,
   heads=layer.query_heads,kv_heads=layer.kv_heads,dimension=layer.head_dimension,
   block=_metadata(layer.contract),post_norm=layer.post_norm,parallel=layer.contract.parallel,
   numerical_contract=layer.numerical_contract,layer_replay_is_selected_replay=layer.compiled_replay_owner is replay,
   residual_dropout=bool(layer.residual_dropout),projection_dropout=bool(layer.output_dropout),
   gated_mlp=layer.gated_mlp is not None,activation_expression=layer.mlp_activation_contract is not None,
   partial_QKV=layer.partial_words is not None,fused_QKV=layer.layout is not None,
   projections=projections,norms={slot:source_compiled_affine_metadata(v,nc.get(id(v)))for slot,v in layer.native_norms.items()},
   attention=dict(wrapper_class=list(_kind(attention)),core_class=list(_kind(core)),
    contract=_metadata(layer.attention_execution_contract),mask=_metadata(layer.attention_mask_contract),
    geometry=None if geometry is None else _metadata(geometry),plans=plans,
    compact_context_present=getattr(core,'batch_attention_context',None)is not None,
    wrapper_contract_is_layer=attention.contract is layer.attention_execution_contract if attention is not None else False,
    core_contract_is_wrapper=getattr(core,'contract',None)is getattr(attention,'contract',None),
    core_contract_retained=hasattr(core,'contract'),
    core_device=None if core is None else core.device.type,
    layer_device=layer.device.type,
    fixed_attention_tile=None if geometry is None else list(geometry.tile_shape))))
 canonical=chain.packed.canonical
 return dict(schema='ACTUAL_SOURCE552_SEQUENTIAL_AFFINE_PARENT_V1',origin='LIVE_SOURCE_POST_UPDATE_METADATA',
  execution_context=execution_context,engine_class=list(_kind(e)),chain_class=list(_kind(chain)),
  replay_class=list(_kind(replay)),replay_bound_to_selected_engine=replay.engine is e,
  packed_ABI=chain.packed.abi_version,parameter_order=list(canonical.parameter_order),
  geometry=dict(batch=chain.packed.shape.batch_size,sequence=chain.packed.shape.sequence_length,layers=len(chain.layers)),
  constructed_chains=len(getattr(e,'_chains',{chain.packed.shape.sequence_length:chain})),
  **(dict(geometry_cache=_source_geometry_cache(executor))if hasattr(e,'_chains')else{}),
  selected_chain_has_canonical_authority=chain.packed.canonical is e.packed.canonical,
  flags=dict(numerical_contract=e.numerical_contract,compiled_backward_recompute=e.compiled_backward_recompute,
   centered_norm_contract=e.centered_norm_contract,global_edges=e.global_edges is not None,
   dropout_controller=e.dropout_controller is not None,forward_input_lifetime=getattr(e,'forward_checkpoint_lifetime',None)is not None,
   chain_forward_input_lifetime=getattr(chain,'forward_checkpoint_lifetime',None)is not None,
   raw_affine=e.raw_affine_norm_profile is not None,four_norm=e.four_norm_profile is not None,
   scaled_rms=e.scaled_rms_profile is not None,shared_affine=e.shared_affine_profile is not None,
   affine_gated=e.affine_gated_selection is not None,cached_precision=e.cached_key_scalar_precision),
  replay=dict(norm_execution_contract=replay.norm_execution_contract,
   defer_forward_affine_source_retirement=replay.defer_forward_affine_source_retirement,
   selected_class_source_owns_generation_checks=True),layers=layers,
  metadata_is_NOT_a_physical_alias_or_runtime_acceptance_proof=True)


def affine_parent_members(executor):
 e=executor.engine
 if _kind(e)not in(ENGINE,BUCKET)or e.numerical_contract!=CONTRACT:return set()
 result={id(e),id(e.chain),id(e.compiled_replay_owner)}
 for layer in e.chain.layers:
  result.update((id(layer),id(layer.eager_attention),id(getattr(layer.eager_attention,'owner',None))))
 return result


def affine_parent_selector_matches(owner,rule):
 if rule.get('family')!=FAMILY or _key(owner)not in CLASSES or owner.get('actual_compiled_affine_parent_member')is not True:return False
 selector=owner.get('selector')
 if _key(owner)in(ENGINE,BUCKET):return selector==dict(numerical_contract=CONTRACT,centered_norm_contract=None)
 if _key(owner)==LAYER:return selector==dict(numerical_contract=CONTRACT)
 if _key(owner)==REPLAY:return selector==dict(numerical_contract=CONTRACT,norm_execution_contract='recorded_architecture_safe_affine',compiled_backward_recompute=True)
 return selector=={}


def _plan(document):
 from .dense_two_axis_eager_attention import TwoAxisEagerPlan
 from ..kernels.tt_lang_two_axis_native_forward import NativeLoopForwardPlan
 from ..kernels.tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
 from ..kernels.tt_lang_two_axis_output_schedule import OutputNativeForward,OutputNativeBackward
 classes={c.__module__+'.'+c.__qualname__:c for c in(TwoAxisEagerPlan,NativeLoopForwardPlan,NativeLoopBackwardPlan,OutputNativeForward,OutputNativeBackward)}
 def decode(value):
  if isinstance(value,list):return tuple(decode(v)for v in value)
  if not isinstance(value,dict):return value
  if set(value)=={'ieee754_binary64'}:return struct.unpack('>d',bytes.fromhex(value['ieee754_binary64']))[0]
  cls=classes.get(value.get('type'))
  if cls is None or set(value.get('fields',{}))!={f.name for f in fields(cls)}:raise ValueError('Different actual native affine attention constructor roster')
  return cls(**{k:decode(v)for k,v in value['fields'].items()})
 p=decode(document)
 if type(p)not in(NativeLoopForwardPlan,NativeLoopBackwardPlan,OutputNativeForward,OutputNativeBackward):raise ValueError('Actual native loop root plan missing')
 return p


def verify_affine_attention_program(record,rule,*,current_source_files,parent_contexts):
 """Full original plan/program/typed-port comparison, not ID membership."""
 _need(rule.get('family')==PROGRAM and _reviewed(rule,current_source_files),
  'Native affine attention lacks reviewed Source552 mathematical/source authority')
 seals=rule['implementation_sources'];impl=record['implementation']
 _need(all(seals.get(k)==v for k,v in impl.get('source_files',{}).items()),'Unreviewed native affine attention closure dependency')
 # These original factories close over rendered program dictionaries, not
 # dataclass plans. Use LIVE selected-owner plan metadata, never manufacture
 # constructor observations in an old callback document.
 candidates={}
 for context in parent_contexts:
  if context.get('schema')!='ACTUAL_SOURCE552_SEQUENTIAL_AFFINE_PARENT_V1'or context.get('origin')!='LIVE_SOURCE_POST_UPDATE_METADATA':continue
  for layer in context.get('layers',()):
   for phase,document in layer.get('attention',{}).get('plans',{}).items():
    plan=_plan(document)
    if phase!=('forward'if not hasattr(plan,'phase')else plan.phase):raise ValueError('Actual selected plan phase changed')
    candidates[identity(document)]=(document,plan)
 if not candidates:fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual selected native affine attention plan context missing')
 from .native_source555_projection_family import _normalized_implementation
 from .native_owner_families import implementation_descriptor
 from ..kernels.tt_lang_two_axis_native_forward import build_native_loop_forward
 from ..kernels.tt_lang_two_axis_native_backward import build_native_loop_backward
 import tt_finetune
 root=Path(tt_finetune.__file__).resolve().parent
 matched=[]
 for document,plan in candidates.values():
  builder=build_native_loop_forward if not hasattr(plan,'phase')else build_native_loop_backward
  operation=builder(plan);entry=operation._tt_lang_operation_entry
  if entry.operation_id!=record['operation_id']or entry.version_tag!=record.get('version_tag'):continue
  expected_implementation=implementation_descriptor(entry,root)
  if _normalized_implementation(impl)!=_normalized_implementation(expected_implementation):raise ValueError('Actual native affine attention complete closure/functions/program literal changed')
  matched.append((document,plan))
 if len(matched)!=1:raise ValueError('Actual native affine attention has no unique original builder/selected-plan identity')
 document,p=matched[0];forward=not hasattr(p,'phase');phase='forward'if forward else p.phase
 module='tt_finetune.kernels.tt_lang_two_axis_native_'+('forward'if forward else'backward')
 source='kernels/tt_lang_two_axis_native_'+('forward'if forward else'backward')+'.py'
 _need(impl.get('source_files',{}).get(source)==seals.get(source)
  and any(row.get('module')==module and row.get('qualname')==
   ('build_native_loop_forward.<locals>.operation'if forward else'build_native_loop_backward.<locals>.entry')
   and row.get('function_source_sha256')in rule.get('entry_function_source_sha256',[])for row in impl.get('functions',[])),
  'Actual native affine attention entry source proof is absent or changed')
 g=p.geometry;v=list(p.vector_shape);s=list(p.statistics_shape)
 shapes=([v,v,v,v,s,s]if forward else[v,v,v,v,s,s]+([]if phase=='row_correction'else[s])+([s]if phase=='row_correction'else[v]if phase=='dq'else[v,v]))
 dtypes=(['f32','f32','bf16','bf16','f32','f32']if forward else['f32','f32','bf16','bf16','f32','f32']+([]if phase=='row_correction'else['f32'])+(['f32']if phase=='row_correction'else['bf16']if phase=='dq'else['bf16','bf16']))
 roles=(['in']*3+['out']*3 if forward else list(p.arg_roles))
 ports=record['observation']['ports']
 if(record['arg_roles']!=roles or record['observation']['attributes']['arg_roles'].split(',')!=roles
  or [r['shape']for r in ports]!=shapes or [r['dtype']for r in ports]!=dtypes):raise ValueError('Actual affine attention typed precision/port grammar changed')
 item=record['artifact']
 if sha(item['path'])!=item['sha256']:raise ValueError('Actual affine attention artifact changed')
 actual=json.loads(Path(item['path']).read_text());expected=dict(format_version=4,external_num_tensors=len(roles),num_tensors=len(roles),programs=[p.program()],internal_tensors=[])
 from .native_used_owner_census import artifact_programs
 metadata=actual.get('operand_metadata')
 if metadata is not None and (metadata.get('shapes')!=shapes or metadata.get('dtypes')!=dtypes
  or metadata.get('arg_roles')!=','.join(roles)or metadata.get('mesh_shape')!=[1,1]):
  raise ValueError('Actual affine attention artifact operand metadata differs from observed typed ports')
 typed=[dict(shape=shape,dtype='BFloat16'if dtype=='bf16'else'Float32',memory='DRAM')for shape,dtype in zip(shapes,dtypes,strict=True)]
 if artifact_programs(actual,typed)!=artifact_programs(expected,typed):raise ValueError('Actual affine attention complete CPP/CB/NoC/config/port tables differ')
 if not record.get('used_generic_indices'):raise ValueError('Constructed-only attention is not executed mathematical coverage')
 return dict(family=PROGRAM,phase=phase,actual_plan=document,actual_geometry=dict(batch=g.batch_size,heads=g.heads,sequence=g.tokens,dimension=g.dimension),
  operation_id=record['operation_id'],observation_identity=identity(record['observation']),artifact_sha256=item['sha256'],
  complete_original_program_and_typed_ports_verified=True,source_native_transport_is_NOT_independent_reference=True)


def _reviewed(rule,sources):
 return(rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'and rule.get('independent_numerical_evidence')
  and rule.get('parameterized_source_proof')and rule.get('Source_transport_is_independent_numerical_reference')is False
  and rule.get('implementation_sources')and all(sources.get(k)==v for k,v in rule['implementation_sources'].items()))


def verify_compiled_affine_parent(owners,rules,*,context,dispatch,source_result,layout,norms,literals,projections,
 projection_programs,endpoints,attention_programs,scheduled_optimizer,legacy_optimizer,clip_identity,reductions,current_source_files):
 if context is None:return None
 _need(context.get('schema')=='ACTUAL_SOURCE552_SEQUENTIAL_AFFINE_PARENT_V1'and context.get('origin')=='LIVE_SOURCE_POST_UPDATE_METADATA',
  'Compiled affine parent requires actual current selected context')
 c=context;g=c['geometry'];b,s,count=(g[k]for k in('batch','sequence','layers'))
 _need(all(type(v)is int and v>0 for v in(b,s,count))and s%32==0,'Compiled affine actual B/S/chain geometry changed')
 _need(c['engine_class']in(list(ENGINE),list(BUCKET))and c['chain_class']==list(CHAIN)and c['replay_class']==list(REPLAY)
  and c['replay_bound_to_selected_engine']is True and c['selected_chain_has_canonical_authority']is True
  and c['packed_ABI']=='dense_adapters_v1','Distinct Dense/typed-mixed profile requires its own actual composition')
 cache_relation=_geometry_cache_relation(c)
 expected={k:False for k in('global_edges','dropout_controller','forward_input_lifetime','chain_forward_input_lifetime','raw_affine','four_norm','scaled_rms','shared_affine','affine_gated')}
 expected.update(numerical_contract=CONTRACT,compiled_backward_recompute=True,centered_norm_contract=None,cached_precision=None)
 _need(c['flags']==expected and c['replay']==dict(norm_execution_contract='recorded_architecture_safe_affine',defer_forward_affine_source_retirement=True,selected_class_source_owns_generation_checks=True),
  'Compiled affine selected stochastic/lifetime/profile or remat contract changed')
 e=c.get('execution_context')
 _need(isinstance(e,dict)and e.get('loss_contract')=='public_logits'and e.get('loss_divisor')==1 and e.get('declared_window_divisor')==1
  and (e.get('input_requirements')==[]or(cache_relation is not None
  and e.get('input_requirements')==['physical_geometry_variants_v1']
  and (len(cache_relation['configured_sequence_buckets'])>1 or len(cache_relation['actual_constructed_geometries'])>1)))
  and source_result.get('gradient_accumulation_steps')==1 and source_result.get('backward_loss_scale')==1.
  and source_result.get('execution',{}).get('fallback')is None,'Actual source loss/G1/data contract needs its distinct existing owner composition')
 _need(isinstance(dispatch,dict)and dispatch.get('schema')=='ACTUAL_GENERIC_DENSE_DISPATCH_COMPOSITION_V1'
  and _same(dispatch.get('execution_context'),e)and dispatch.get('numerical_contract')==CONTRACT
  and dispatch.get('compiled_backward_recompute')is True and dispatch.get('compiled_replay_bound_to_same_engine')is True,
  'Actual compiled affine dispatcher/replay/cold source context changed')
 matched=[];constructor_contract_not_retained_reviewed=False;legacy_named_region_bijection_reviewed=False
 for kind in set(tuple(v)for v in(c['engine_class'],list(CHAIN),list(LAYER),list(REPLAY),list(ATT),list(CORE))):
  actual=[o for o in owners if _key(o)==kind]
  _need(actual and all(o.get('actual_compiled_affine_parent_member')is True for o in actual),'Actual affine selected owner/member roster missing')
  rr=[r for r in rules if _key(r)==kind and r.get('family')==FAMILY and _reviewed(r,current_source_files)and set(SOURCES)<=set(r['implementation_sources'])]
  _need(rr and all(any(affine_parent_selector_matches(o,r)and all(o.get(k)==r.get(k)for k in('module','qualname','source','source_sha256','class_source_sha256','implementation_mro'))for r in rr)for o in actual),
   'Actual affine numerical implementation/parent selector awaits scoped source review: '+'.'.join(kind))
  matched.extend(r['id']for r in rr)
  if kind in(ENGINE,BUCKET)and any(r.get('source552_unclipped_legacy_named_region_bijection_reviewed')is True for r in rr):
   legacy_named_region_bijection_reviewed=True
  if kind==CORE and any(r.get('source552_constructor_validates_contract_without_retention')is True for r in rr):
   constructor_contract_not_retained_reviewed=True
 _need(isinstance(norms,dict)and norms.get('schema')=='REVIEWED_SOURCE552_COMPILED_AFFINE_NORM_CHILDREN_V1','Compiled affine norm children missing')
 _need(isinstance(literals,dict)and literals.get('schema')=='REVIEWED_DENSE_SOURCE181_552_AFFINE_GELU_CHILD_BINDINGS_V1'
  and literals.get('unqualified_distinct_analytic_norms')==[],'Distinct analytic norm cannot inherit compiled affine replay')
 _need(isinstance(projections,dict)and projections.get('schema')=='REVIEWED_SOURCE555_DENSE_BF16_PROJECTION_COMPOSITIONS_V1','Actual BF16 projection child relation missing')
 _need(isinstance(endpoints,dict)and endpoints.get('schema')=='REVIEWED_FROZEN_BF16_DENSE_CAUSAL_ENDPOINT_COMPOSITION_V1'
  and endpoints.get('output',{}).get('norm_kind')=='source552_compiled_affine_paired_head_consumer','Actual paired compiled final norm/head child missing')
 layer_reports=[];parameter_names=[];parameter_shapes={}
 _need(len(c['layers'])==count and len(dispatch['layers'])==count,'Actual compiled affine complete layer roster missing')
 from .native_dense_projection_family import dense_projection_relation,CLASS as PROJECTION
 for index,layer in enumerate(c['layers']):
  selected=dispatch['layers'][index]
  _need(layer['layer']==index and layer['batch']==b and layer['sequence']==s and layer['tokens']==b*s
   and layer['heads']==layer['kv_heads']and layer['hidden']==layer['heads']*layer['dimension']
   and all(type(layer[k])is int and layer[k]>0 and layer[k]%32==0 for k in('hidden','intermediate','dimension')),
   'Actual affine layer/head/row/typed dimensions changed')
  _need(layer['post_norm']is False and layer['parallel']is False and layer['numerical_contract']==CONTRACT
   and layer['layer_replay_is_selected_replay']is True and not any(layer[k]for k in('residual_dropout','projection_dropout','gated_mlp','activation_expression','partial_QKV','fused_QKV')),
   'Distinct affine decoder/activation/residual topology needs its own authority')
  block=layer['block'];f=block.get('fields',{})
  _need(block.get('type')=='tt_finetune.runtime.dense_block_observation.DenseBlockContract'
   and f.get('attention_norm')=='input'and f.get('mlp_norm')=='post'and f.get('dropout_sites')==[]
   and f.get('mlp_source_tree')in(['add',['input'],['attention']],['add',['attention'],['input']])
   and f.get('output_tree')in(['add',f.get('mlp_source_tree'),['mlp']],['add',['mlp'],f.get('mlp_source_tree')]),
   'Actual original affine residual operand order/norm grouping changed')
  _need(selected['ordinal']==index and selected['batch_size']==b and selected['actual_sequence_length']==s
   and selected['projection_rows']==b*s and selected['numerical_contract']==CONTRACT
   and selected['post_norm']is False and selected['parallel_residual']is False
   and selected['activation']['route']=='original_compiled_gelu_new'
   and selected['activation']['actual_kind']=='gelu_new','Actual affine forward activation/selected dispatch differs')
  activation=[r for r in literals['activations']if r['layer']==index]
  _need(len(activation)==1,'Actual original compiled GELU child missing/ambiguous')
  roles={p['role']for p in layer['projections']}
  _need(roles=={'q','k','v','o','mlp_up','mlp_down'}and len(layer['projections'])==6,'Actual complete separate-QKV/ordinary projection roster differs')
  for p in layer['projections']:
   rel=dense_projection_relation(dict(module=PROJECTION[0],qualname=PROJECTION[1],actual_dense_projection=p['metadata']))
   expected_dims=(layer['hidden'],layer['intermediate'])if p['role']=='mlp_up'else(layer['intermediate'],layer['hidden'])if p['role']=='mlp_down'else(layer['hidden'],layer['hidden'])
   _need((rel['inputs'],rel['outputs'])==expected_dims and rel['tokens']==b*s and rel['role']==p['role']
    and rel['source_projection_path']==p['path'],'Actual affine projection root role/hidden/intermediate/caller rows changed')
   hits=[r for r in projections['projections']if r['owner_path']==p['path']and r['projection']==rel]
   _need(len(hits)==1,'Actual selected affine projection missing independently reviewed typed child')
   programs=[r for r in(projection_programs or{}).get('operations',[])if r.get('actual_projection')==rel and r.get('all_literal_and_custom_program_tables_exact')is True]
   _need({r['backward']for r in programs}=={False,True},'Actual affine projection lacks complete original forward/adjoint source tables')
   role=p['role']
   _need(any(r['backward']and r['ordered_accumulation']==(role in('q','k'))and r.get('actual_input_gradient_order',[])[-2:]==['adapter','base']for r in programs)if role in('q','k','v')else any(r['backward']for r in programs),
    'Actual affine V/K/Q source-first accumulated adjoint order is missing')
   parameter_names.extend(p['parameter_names'])
   _need(len(p['parameter_names'])==2,'Actual affine projection lost its canonical A/B root pair')
   parameter_shapes.update({name:p['metadata']['source_roots'][slot]['shape']for name,slot in zip(p['parameter_names'],('a','b'),strict=True)})
  _need(set(layer['norms'])=={'input','post'},'Actual compiled affine decoder norm slots differ')
  for slot,metadata in layer['norms'].items():
   hits=[r for r in norms['norms']if r['actual_owner'].get('actual_compiled_affine_norm')==metadata]
   _need(len(hits)==1 and hits[0]['relation']['location']=='decoder'and hits[0]['relation']['rows']==b*s
    and hits[0]['relation']['hidden']==layer['hidden']and hits[0]['relation']['join_gradient_source_retirement']is True
    and hits[0]['relation']['forward_source_retirement']=='deferred_full_layer','Actual affine same-owner deferred forward/joined adjoint norm child changed')
  a=layer['attention'];geometry=dict(batch=b,heads=layer['heads'],sequence=s,dimension=layer['dimension'])
  _need(a['wrapper_class']==list(ATT)and a['core_class']==list(CORE)and a['compact_context_present']is False
   and a['wrapper_contract_is_layer']is True
   and(a['core_contract_is_wrapper']is True and a.get('core_contract_retained',True)is True
       or a['core_contract_is_wrapper']is False
       and a.get('core_contract_retained',False)is False and constructor_contract_not_retained_reviewed)
   and a['core_device']=='xla'and a['layer_device']=='xla'and a['fixed_attention_tile']==[32,32],
   'Actual affine attention wrapper/core/context/precision domain changed')
  call=a['contract'];mask=a['mask'];actual_geometry=a['geometry']
  f=call.get('fields',{});mf=mask.get('fields',{})
  _need(call.get('type')=='tt_finetune.runtime.dense_attention_semantics.DenseAttentionExecutionContract'
   and f.get('algorithm')=='eager'and f.get('score_scale')==1.
   and f.get('query_scale_phases')==[]and f.get('query_scale_operations')==[]and f.get('score_scale_operations')==[]
   and f.get('probability_dropout')is None and f.get('position_provenance')==[]
   and all(f.get(k)=={'torch_dtype':'torch.float32'}for k in('score_operand_dtype','score_output_dtype','softmax_input_dtype','softmax_output_dtype'))
   and f.get('probability_dtype')=={'torch_dtype':BF16},'Actual Source552 attention precision/scale/softmax contract changed')
  _need(mask.get('type')=='tt_finetune.runtime.dense_eager_mask.DenseEagerMaskContract'
   and mf.get('score_mask_operation')=='where'and mf.get('producer_sha256')is None
   and mf.get('mask_after_phase')is None and mf.get('clamp_min')is None
   and mf.get('mask_dtype')in(None,{'torch_dtype':'torch.bool'},{'torch_dtype':'torch.uint8'})
   and type(mf.get('table_tokens'))is int and mf['table_tokens']>=s
   and isinstance(mf.get('table_sha256'),str)and len(mf['table_sha256'])==64,
   'Actual Source552 Boolean causal/local mask provenance changed')
  _need(actual_geometry.get('type')=='tt_finetune.runtime.dense_two_axis_eager_attention.TwoAxisEagerPlan'
   and actual_geometry['fields']==dict(batch_size=b,heads=layer['heads'],tokens=s,dimension=layer['dimension'],causal=True,window=mf.get('window'),mask_fill=mf.get('mask_fill')),
   'Actual Source552 selected two-axis geometry/mask does not match source consumer')
  programs=[p for p in attention_programs if p.get('family')==PROGRAM and p.get('actual_geometry')==geometry]
  _need({p['phase']for p in programs}=={'forward','row_correction','dq','dkdv'}and all(p.get('complete_original_program_and_typed_ports_verified')is True for p in programs),
   'Actual native-loop affine attention lacks its four source-qualified complete programs')
  for phase,plan in a['plans'].items():_need(any(p['phase']==phase and p['actual_plan']==plan for p in programs),'Actual attention plan is not the reviewed selected child')
  _need(set(a['plans'])=={'forward','row_correction','dq','dkdv'},'Actual attention omitted a successive backward phase')
  _need(endpoints['output'].get('hidden')==layer['hidden']and any(
   row.get('batch')==b and row.get('sequence')==s and row.get('hidden')==layer['hidden']
   for row in endpoints['output'].get('actual_final_norm_domains',[]))
   and (all(row.get('batch')==b and row.get('sequence')==s and row.get('hidden')==layer['hidden']for row in endpoints.get('inputs',[]))
    if cache_relation is None else _cached_endpoint_domains(endpoints,cache_relation,b,s,layer['hidden'])),
   'Actual affine endpoint/input/final norm does not compose with selected/configured decoder B/S/H')
  layer_reports.append(dict(layer=index,batch=b,sequence=s,hidden=layer['hidden'],heads=layer['heads'],dimension=layer['dimension'],
   original_sequential_residual_and_V_K_Q_adjoint_arrival=True,attention_operations=[p['operation_id']for p in programs]))
 _need(len(parameter_names)==len(set(parameter_names))and set(parameter_names)==set(c['parameter_order']),
  'Actual affine six-projection named trainables are not the complete source optimizer roster')
 from .native_scheduled_optimizer_family import _lanes
 source_order,lanes=_lanes(layout)
 if cache_relation is not None:
  _need(cache_relation['current_optimizer_state']==dict(shape=layout['physical_optimizer_shape'],dtype=layout['state_dtype']),
   'Actual affine cached physical optimizer root does not match the complete source typed layout')
 _need(set(parameter_names)==set(source_order)and len(lanes)==1 and lanes[0]['dtype']==BF16,
  'Actual affine named gradients do not bind complete original BF16 typed p/m/v lanes')
 physical_order=[r['parameter_name']for r in lanes[0]['regions']if r['parameter_name']is not None]
 actual_regions={r['parameter_name']:r for r in lanes[0]['regions']if r['parameter_name']is not None}
 _need(set(actual_regions)==set(parameter_shapes)and all(actual_regions[name]['logical_shape']==shape for name,shape in parameter_shapes.items()),
  'Actual named A/B roots do not bind the same complete original physical region shapes')
 distinct_orders=source_order!=c['parameter_order']
 if distinct_orders:
  _need(legacy_named_region_bijection_reviewed and scheduled_optimizer is None
   and 'norm_parameter_order'not in layout and 'source_typed_optimizer_lanes'not in layout
   and isinstance(legacy_optimizer,dict)and legacy_optimizer.get('actual_legacy_optimizer')is True
   and legacy_optimizer.get('original_program_table_verified')is True
   and legacy_optimizer.get('disabled_raw_gradient_identity')is True
   and legacy_optimizer.get('selected_no_clip_owner_required')is True,
   'Different canonical/physical order requires the reviewed unclipped legacy pointwise named-region relation; no source reduction order is inferred')
 if scheduled_optimizer is not None:
  _need(scheduled_optimizer.get('schema')=='REVIEWED_SOURCE_TYPED_SCHEDULED_ADAMW_COMPOSITION_V1'
   and scheduled_optimizer.get('layout_is_complete_original_typed_p_m_v')is True
   and sum(r['parameter_count']for r in scheduled_optimizer['lanes'])==len(source_order),
   'Actual complete source-typed scheduled optimizer/publication child missing')
 else:
  _need(isinstance(legacy_optimizer,dict)and legacy_optimizer.get('actual_legacy_optimizer')is True
   and legacy_optimizer.get('original_program_table_verified')is True
   and legacy_optimizer.get('actual_AdamWScalars_8port_join')is True,
   'Actual original packed optimizer scalar/program/complete state relation missing')
 if clip_identity is not None:
  _need(clip_identity.get('disabled_is_original_raw_passthrough')is True,'Actual disabled source clip must be its original identity')
 elif legacy_optimizer is not None:
  _need(legacy_optimizer.get('disabled_raw_gradient_identity')is True,'Original packed optimizer needs actual unclipped raw-gradient identity')
 else:
  _need(any(row.get('relation',{}).get('state_dtype')==BF16
   and row['relation'].get('original_shape_order_and_region_bijection_verified')is True
   and row['relation'].get('complete_typed_planes_and_nonoverlap_verified')is True for row in(reductions or[])),
   'Actual enabled source clipping reduction/order/region/physical child missing')
 return dict(schema='REVIEWED_SOURCE552_SEQUENTIAL_AFFINE_DENSE_PARENT_COMPOSITION_V1',matched_families=sorted(set(matched)),layers=layer_reports,
  parameter_order=c['parameter_order'],physical_region_parameter_order=physical_order,
  canonical_to_physical_parameter_permutation=[physical_order.index(name)for name in c['parameter_order']],
  declared_source_norm_order=source_order if 'norm_parameter_order'in layout or 'source_typed_optimizer_lanes'in layout else None,
  source_norm_order_is_NOT_inferred_from_physical_pages=True,
  distinct_order_is_only_verified_unclipped_legacy_pointwise_bijection=distinct_orders,
  explicit_original_owner_generation_and_completed_source_lifetimes=True,
  **(dict(actual_cached_geometry_owner_relation=cache_relation)if cache_relation is not None else{}),
  numerical_reference_scope='EXISTING_SOURCE181_ORIGINAL275_SOURCE552_SEPARATE_MATHEMATICAL_AUTHORITY',
  Native_fullstate_loss_data_RNG_CQ_ownership_capacity_and_instance_gates_still_required=True,
  parallel_shared_frozen_stochastic_scaled_or_module_profiles_NOT_granted=True,exact_physical_peak='UNKNOWN')

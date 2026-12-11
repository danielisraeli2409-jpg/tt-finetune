"""Original Source232 parallel parent, composing independently reviewed children.

Only the actual selected source branch is described. No numerical executor,
model/geometry whitelist, shared-affine substitution or whole-library grant.
"""
from .native_owner_families import fail,identity
from .native_compiled_affine_parent_family import _reviewed,_same
CONTRACT='architecture_safe_compiled_tt_parallel_affine_replay'
FAMILY='ORIGINAL_SOURCE232_PARALLEL_AFFINE_DENSE_PARENT_V1'
ENGINE=('tt_finetune.runtime.dense_training_engine','DenseTrainingEngine')
BUCKET=('tt_finetune.runtime.dense_buckets','BucketedDenseTrainingEngine')
CHAIN=('tt_finetune.runtime.dense_layer_chain','DenseLayerChain')
LAYER=('tt_finetune.runtime.dense_ordinary_layer','DenseOrdinaryLayer')
REPLAY=('tt_finetune.runtime.dense_compiled_parallel_replay','DenseCompiledParallelReplay')
CLASSES={ENGINE,BUCKET,CHAIN,LAYER,REPLAY}
SOURCES=('runtime/dense_training_engine.py','runtime/dense_buckets.py','runtime/dense_layer_chain.py',
 'runtime/dense_ordinary_layer.py','runtime/dense_compiled_replay.py','runtime/dense_compiled_parallel_replay.py',
 'runtime/dense_block_observation.py','runtime/dense_qkv.py','runtime/dense_completed_norm_sources.py','runtime/dense_fused_qkv_words.py',
 'runtime/dense_batch_geometry.py','runtime/dense_numerical_contracts.py','runtime/dense_shared_affine_profile.py','runtime/dense_projection.py',
 'runtime/native_parallel_affine_parent_family.py','runtime/native_compiled_affine_parent_family.py','runtime/native_dense_dispatch_context.py')


def _kind(v):return type(v).__module__,type(v).__qualname__
def _key(v):return v.get('module'),v.get('qualname')
def _need(value,message):
 if not value:fail('NATIVE_OWNER_CAPABILITY_PENDING',message)


def _scaled_input_context_metadata(contexts):
 """Encode actual layer ordinals; do not widen the generic metadata grammar."""
 from .native_owner_families import _metadata
 if not isinstance(contexts,dict)or any(type(index)is not int or index<0 for index in contexts):
  raise ValueError('Actual parallel source-group keys must be nonnegative layer ordinals')
 return _metadata({str(index):context for index,context in contexts.items()})


def source_parallel_affine_parent(executor,*,execution_context=None):
 e=executor.engine
 if _kind(e)not in(ENGINE,BUCKET)or e.numerical_contract!=CONTRACT:return None
 from .native_owner_families import _metadata
 from .native_parallel_attention_family import source_parallel_attention_metadata
 from .native_dense_projection_family import dense_projection_contexts,dense_projection_metadata
 from .native_compiled_affine_child_family import compiled_affine_contexts,source_compiled_affine_metadata
 pc=dense_projection_contexts(executor);nc=compiled_affine_contexts(executor);chain=e.chain;replay=e.compiled_replay_owner;layers=[]
 for layer in chain.layers:
  pp=[]
  for role,owner in layer.projections.items():
   p=owner.projection
   pp.append(dict(role=role,path=p.path,parameter_names=[p.a_parameter_name,p.b_parameter_name],
    metadata=dense_projection_metadata(owner,pc.get(id(owner))),typed_checkpoint=getattr(owner,'typed_projection_checkpoint',False)))
  layers.append(dict(index=layer.layer.index,batch=layer.batch_size,sequence=layer.sequence_length,tokens=layer.tokens,
   hidden=layer.descriptor.hidden_size,intermediate=layer.descriptor.intermediate_size,
   numerical_contract=layer.numerical_contract,block=_metadata(layer.contract),layout=_metadata(layer.layout),
   post_norm=layer.post_norm,parallel=layer.contract.parallel,partial_QKV=layer.partial_words is not None,
   residual_dropout=bool(layer.residual_dropout),projection_dropout=bool(layer.output_dropout),
   gated_mlp=layer.gated_mlp is not None,activation_expression=layer.mlp_activation_contract is not None,
   fused_qkv_word_transport_enabled=getattr(layer,'fused_qkv_word_transport_enabled',False),
   replay_is_selected=layer.compiled_replay_owner is replay,
   actual_instance_method_overrides=[name for name in('forward','_forward','backward','_expression','_add')if name in vars(layer)],projections=pp,
   norms={slot:source_compiled_affine_metadata(v,nc.get(id(v)))for slot,v in layer.native_norms.items()},
   attention=source_parallel_attention_metadata(layer.logical_head_attention,consumer=layer)))
 return dict(schema='ACTUAL_SOURCE232_PARALLEL_AFFINE_PARENT_V1',origin='LIVE_SOURCE_POST_UPDATE_METADATA',
  execution_context=execution_context,engine_class=list(_kind(e)),chain_class=list(_kind(chain)),replay_class=list(_kind(replay)),
  replay_bound_to_selected_engine=replay.engine is e,packed_ABI=chain.packed.abi_version,
  parameter_order=list(chain.packed.canonical.parameter_order),
  geometry=dict(batch=chain.packed.shape.batch_size,sequence=chain.packed.shape.sequence_length,layers=len(chain.layers)),
  constructed_chains=len(getattr(e,'_chains',{chain.packed.shape.sequence_length:chain})),
  selected_chain_has_canonical_authority=chain.packed.canonical is e.packed.canonical,
  flags=dict(numerical_contract=e.numerical_contract,compiled_backward_recompute=e.compiled_backward_recompute,
   centered_norm_contract=e.centered_norm_contract,global_edges=e.global_edges is not None,dropout_controller=e.dropout_controller is not None,
   raw_affine=e.raw_affine_norm_profile is not None,four_norm=e.four_norm_profile is not None,scaled_rms=e.scaled_rms_profile is not None,
   shared_affine=e.shared_affine_profile is not None,affine_gated=e.affine_gated_selection is not None,cached_precision=e.cached_key_scalar_precision,
   forward_lifetime=getattr(e,'forward_checkpoint_lifetime',None)is not None,chain_forward_lifetime=getattr(chain,'forward_checkpoint_lifetime',None)is not None),
  actual_instance_method_overrides=dict(
   engine=[name for name in('forward_hidden','recompute_hidden','backward_raw','step','step_tokens','clip_adamw')if name in vars(e)],
   chain=[name for name in('forward_hidden','backward_raw')if name in vars(chain)],
   replay=[name for name in('forward_hidden','recompute_hidden','backward_layer')if name in vars(replay)]),
  replay_capability=dict(norm_execution_contract=replay.norm_execution_contract,completed_forward_norm_sources=replay.completed_forward_norm_sources),
  actual_completed_branch_arrivals=_metadata(replay.branch_arrivals),
  actual_scaled_projection_input_contexts=_scaled_input_context_metadata(getattr(replay,'scaled_projection_input_contexts',{})),layers=layers,
  metadata_does_NOT_attest_physical_alias_or_runtime_completion=True)


def parallel_parent_members(executor):
 e=executor.engine
 if _kind(e)not in(ENGINE,BUCKET)or e.numerical_contract!=CONTRACT:return set()
 return{id(v)for v in(e,e.chain,e.compiled_replay_owner,*e.chain.layers)}


def parallel_parent_selector_matches(owner,rule):
 if(rule.get('family')!=FAMILY or _key(owner)not in CLASSES or owner.get('actual_parallel_affine_parent_member')is not True):return False
 s=owner.get('selector')
 if _key(owner)in(ENGINE,BUCKET):return s==dict(numerical_contract=CONTRACT,centered_norm_contract=None)
 if _key(owner)==LAYER:return s==dict(numerical_contract=CONTRACT)
 if _key(owner)==REPLAY:return s==dict(numerical_contract=CONTRACT,norm_execution_contract='recorded_architecture_safe_affine',compiled_backward_recompute=True)
 return s=={}


def verify_parallel_affine_parent(owners,rules,*,context,dispatch,source_result,layout,norms,gelu,attention,
 projections,projection_programs,endpoints,scheduled_optimizer,legacy_optimizer,clip_identity,reductions,current_source_files):
 if context is None:return None
 c=context;g=c['geometry'];b,s,count=(g[k]for k in('batch','sequence','layers'))
 _need(c.get('schema')=='ACTUAL_SOURCE232_PARALLEL_AFFINE_PARENT_V1'and c.get('origin')=='LIVE_SOURCE_POST_UPDATE_METADATA'
  and all(type(v)is int and v>0 for v in(b,s,count))and s%32==0,'Actual live parallel affine source/geometry context missing')
 _need(c['engine_class']in(list(ENGINE),list(BUCKET))and c['chain_class']==list(CHAIN)and c['replay_class']==list(REPLAY)
  and c['replay_bound_to_selected_engine']is True and c['constructed_chains']==1 and c['selected_chain_has_canonical_authority']is True
  and c['packed_ABI']=='dense_adapters_v1','Different parallel typed-mixed/multichain source requires its distinct composed owner')
 expected={k:False for k in('global_edges','dropout_controller','raw_affine','four_norm','scaled_rms','shared_affine','affine_gated','forward_lifetime','chain_forward_lifetime')};expected.update(numerical_contract=CONTRACT,compiled_backward_recompute=True,centered_norm_contract=None,cached_precision=None)
 _need(c['flags']==expected and c['replay_capability']==dict(norm_execution_contract='recorded_architecture_safe_affine',completed_forward_norm_sources=True),
  'Actual parallel numerical/lifetime/replay/profile branch differs')
 _need(c.get('actual_instance_method_overrides')==dict(engine=[],chain=[],replay=[]),'Actual parallel instance numerical callable override needs its own source authority')
 execution=c.get('execution_context')
 _need(isinstance(execution,dict)and execution.get('loss_contract')=='public_logits'
  and type(execution.get('loss_divisor'))is int and execution['loss_divisor']>0
  and source_result.get('execution',{}).get('fallback')is None,'Parallel source loss/scalar/fallback contract changed')
 _need(isinstance(dispatch,dict)and dispatch.get('schema')=='ACTUAL_GENERIC_DENSE_DISPATCH_COMPOSITION_V1'
  and _same(dispatch.get('execution_context'),execution)and dispatch.get('numerical_contract')==CONTRACT
  and dispatch.get('compiled_backward_recompute')is True and dispatch.get('compiled_replay_bound_to_same_engine')is True,
  'Actual parallel parent/selected dispatcher context changed')
 matches=[];reviewed_nonunity=set();reviewed_scalar_groups=set()
 for kind in(tuple(c['engine_class']),CHAIN,LAYER,REPLAY):
  actual=[o for o in owners if _key(o)==kind]
  rr=[r for r in rules if _key(r)==kind and r.get('family')==FAMILY and _reviewed(r,current_source_files)
   and set(SOURCES)<=set(r['implementation_sources'])and r.get('original_232_combined_adjoint_source_AST_verified')is True]
  _need(actual and rr and all(any(parallel_parent_selector_matches(o,r)and all(o.get(k)==r.get(k)for k in('module','qualname','source','source_sha256','class_source_sha256','implementation_mro'))for r in rr)for o in actual),
   'Actual parallel Dense engine/chain/layer/replay mathematical composition awaits reviewed source')
  matches.extend(r['id']for r in rr)
  if any(r.get('original_14546_3D_B1_nonunity_O_down_per_role_verified')is True for r in rr):reviewed_nonunity.add(kind)
  if any(r.get('original_B1_BF16_scalar_partitioned_source_group_verified')is True for r in rr):reviewed_scalar_groups.add(kind)
 _need(isinstance(norms,dict)and norms.get('schema')=='REVIEWED_SOURCE552_COMPILED_AFFINE_NORM_CHILDREN_V1','Actual parallel completed-source norm child missing')
 _need(isinstance(gelu,dict)and gelu.get('schema')=='REVIEWED_SOURCE232_PARALLEL_ERF_GELU_CHILDREN_V1','Actual ordinary erf GELU child missing')
 _need(isinstance(attention,dict)and attention.get('schema')=='REVIEWED_SOURCE311_337_PARALLEL_ATTENTION_CHILDREN_V1','Actual parallel reported/remat/adjoint attention children missing')
 _need(isinstance(projections,dict)and projections.get('schema')=='REVIEWED_SOURCE555_DENSE_BF16_PROJECTION_COMPOSITIONS_V1','Actual parallel BF16 projection child missing')
 _need(isinstance(endpoints,dict)and endpoints.get('schema')=='REVIEWED_FROZEN_BF16_DENSE_CAUSAL_ENDPOINT_COMPOSITION_V1'
  and endpoints.get('output',{}).get('norm_kind')=='source232_parallel_compiled_affine_paired_head_consumer'
  and endpoints.get('loss_divisor')==execution['loss_divisor'],'Actual parallel paired final-norm/head/loss child missing')
 _need(len(c['layers'])==count and len(dispatch['layers'])==count,'Actual complete parallel decoder roster missing')
 arrivals=c['actual_completed_branch_arrivals'];_need(len(arrivals)>=count,'Actual completed parallel backward branch evidence missing')
 latest=arrivals[-count:];_need([r['layer']for r in latest]==list(reversed(range(count))),'Actual parallel reverse layer traversal/branch completion changed')
 from .native_dense_projection_family import CLASS,dense_projection_relation
 names=[];reports=[]
 for index,layer in enumerate(c['layers']):
  selected=dispatch['layers'][index];h,i=layer['hidden'],layer['intermediate'];att=layer['attention']
  _need(layer['index']==index and (layer['batch'],layer['sequence'],layer['tokens'])==(b,s,b*s)
   and all(type(v)is int and v>0 and v%32==0 for v in(h,i))and layer['parallel']is True and layer['post_norm']is False
   and layer['numerical_contract']==CONTRACT and layer['replay_is_selected']is True and layer.get('actual_instance_method_overrides')==[]
   and not any(layer[k]for k in('partial_QKV','residual_dropout','projection_dropout','gated_mlp','activation_expression','fused_qkv_word_transport_enabled')),
   'Actual parallel selected topology/dropout/fused codec owner changed')
  f=layer['block'].get('fields',{});tree=f.get('output_tree')
  leaves=[]
  def visit(node):
   if not isinstance(node,list)or not node:raise ValueError('Actual parallel residual tree is not explicit')
   if len(node)==1 and node[0]in('input','attention','mlp'):leaves.append(node[0]);return
   if len(node)==3 and node[0]=='add':visit(node[1]);visit(node[2]);return
   raise ValueError('Actual parallel residual contains an unqualified operation')
  visit(tree)
  _need(layer['block'].get('type')=='tt_finetune.runtime.dense_block_observation.DenseBlockContract'
   and sorted(leaves)==['attention','input','mlp']and f.get('mlp_source_tree')==['input']
   and f.get('attention_norm')in('input','post')and f.get('mlp_norm')in('input','post')
   and f['attention_norm']!=f['mlp_norm']and f.get('dropout_sites')==[],
   'Actual distinct parallel norm/residual source operand order changed')
  _need(selected['ordinal']==index and selected['batch_size']==b and selected['actual_sequence_length']==s
   and selected['projection_rows']==b*s and selected['parallel_residual']is True and selected['numerical_contract']==CONTRACT,
   'Actual selected parallel dispatcher did not bind complete B/S rows')
  gg=[r for r in gelu['activations']if r['layer']==index];_need(len(gg)==1 and gg[0]['relation']['hidden']==h and gg[0]['relation']['intermediate']==i,'Actual parallel GELU does not compose with decoder')
  aa=[r for r in attention['attention']if r['relation']['actual_source_metadata_identity']==identity(att)]
  _need(len(aa)==1 and aa[0]['relation']['batch']==b and aa[0]['relation']['sequence']==s
   and aa[0]['relation']['heads']*aa[0]['relation']['logical_dimension']==h,'Actual parallel attention does not compose with fused source QKV')
  from .dense_qkv import FusedQKVLayout
  codec=layer['layout']
  _need(isinstance(codec,dict)and codec.get('type')=='tt_finetune.runtime.dense_qkv.FusedQKVLayout',
   'Actual observed fused QKV codec metadata missing')
  source_codec=FusedQKVLayout(**codec['fields'])
  _need(source_codec.query_heads==source_codec.kv_heads==aa[0]['relation']['heads']
   and source_codec.head_dimension==aa[0]['relation']['logical_dimension']and source_codec.output_width==3*h,
   'Actual source fused QKV head/role codec does not match selected attention')
  _need(set(layer['norms'])=={'input','post'},'Actual parallel norm slots changed')
  for metadata in layer['norms'].values():
   nn=[r for r in norms['norms']if r['actual_owner'].get('actual_compiled_affine_norm')==metadata]
   _need(len(nn)==1 and nn[0]['relation']['location']=='decoder'and nn[0]['relation']['rows']==b*s
    and nn[0]['relation']['hidden']==h and nn[0]['relation']['forward_source_retirement']=='completed_source_borrow'
    and nn[0]['relation']['join_gradient_source_retirement']is False,'Actual parallel distinct-owner completed norm source child changed')
  _need({p['role']for p in layer['projections']}=={'qkv','o','mlp_up','mlp_down'}and len(layer['projections'])==4,'Actual parallel projection topology changed')
  pp={}
  for p in layer['projections']:
   _need(p['typed_checkpoint']is False,'DoRA/full-module parallel adjoints need their own source-expression composition')
   rel=dense_projection_relation(dict(module=CLASS[0],qualname=CLASS[1],actual_dense_projection=p['metadata']))
   dims=(h,3*h)if p['role']=='qkv'else(h,i)if p['role']=='mlp_up'else(i,h)if p['role']=='mlp_down'else(h,h)
   _need((rel['inputs'],rel['outputs'])==dims and rel['tokens']==b*s and rel['role']==p['role'],'Actual parallel projection/hidden/QKV rows changed')
   _need(any(r['projection']==rel and r['owner_path']==p['path']for r in projections['projections']),'Actual parallel selected projection typed child missing')
   progs=[r for r in(projection_programs or{}).get('operations',[])if r.get('actual_projection')==rel and r.get('all_literal_and_custom_program_tables_exact')is True]
   _need({r['backward']for r in progs}=={False,True},'Actual parallel source projection forward/dB/original adjoint literal tables missing')
   pp[p['role']]=rel;names.extend(p['parameter_names'])
  branch=latest[count-1-index];widths=None
  if all(p['source_scale']==1. for p in pp.values()):
   widths=[pp['o']['inputs'],pp['mlp_down']['inputs'],pp['mlp_down']['logical_rank'],pp['o']['logical_rank']]
   _need(branch==dict(layer=index,widths=widths,column_order=['o.weight','mlp_down.weight','mlp_down.lora_b','o.lora_b'],A_gradient_order='(saved.source.T @ joint_rank).T.contiguous()',projection_input_arrival='rank_dX + base_dX',actual_shared_upstream=True),
    'Actual consumed identical-upstream combined O/down helper branch differs from independently qualified Original232 grammar')
   adjoint='original_232_unity_combined'
  else:
   import torch
   _need(b==1 and len(reviewed_nonunity)>=4,'Nonunity parallel source-group capability awaits reviewed independent B1 authority; old B2 physical failures remain unwaived')
   contexts=c.get('actual_scaled_projection_input_contexts')
   _need(isinstance(contexts,dict),'Actual initial source-group binding metadata missing')
   actual=contexts.get(str(index),contexts.get(index))
   _need(isinstance(actual,dict)and actual.get('same_actual_parallel_residual_upstream')is True
    and actual.get('source_roles')==['o','mlp_down'], 'Actual O/down source upstream relation missing')
   from types import SimpleNamespace
   from .dense_shared_affine_profile import _scaled_shared_output_gradient_group
   peers=tuple(SimpleNamespace(weight_out_in=SimpleNamespace(shape=(pp[role]['outputs'],pp[role]['inputs'])),
       logical_rank=pp[role]['logical_rank'],lora_scale=pp[role]['source_scale'])for role in('o','mlp_down'))
   expected_group=_scaled_shared_output_gradient_group(peers,('o','mlp_down'),b*s,b)
   if expected_group['unscaled_group_selected']:
    _need(len(reviewed_scalar_groups)>=4,'Mixed-unity/BF16-rounded-unity actual source group awaits its independent component authority')
   _need(_same(actual.get('group'),expected_group), 'Actual source BF16 scalar identities/ranks/widths differ from original shared-dY compiler relation')
   expected_names={p['role']:p['parameter_names']for p in layer['projections']if p['role']in('o','mlp_down')}
   _need(actual.get('per_role_parameter_names')==expected_names,'Actual shared-dY source context lost canonical O/down parameter roots')
   changed=[member['role']for member in expected_group['members']
       if member['isolated_k_phase']!=member['selected_k_phase']or member['isolated_rank_gradient_k_phase']!=member['selected_rank_gradient_k_phase']]
   _need(actual.get('bound_phase_changed_roles')==changed,'Actual source-group phase binding roster changed')
   from ..kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
   for member in expected_group['members']:
    role=member['role'];p=pp[role];phase=lambda columns:interleaved_matmul_k_phase(rows=b*s,reduction=p['outputs'],columns=columns)
    options={}
    if role in changed:
     if phase(member['base_gradient_reference_columns'])!=phase(p['inputs']):options['input_gradient_reference_columns']=member['base_gradient_reference_columns']
     if member['source_BF16_scale']==1. and phase(member['rank_gradient_reference_columns'])!=phase(p['logical_rank']):options['rank_gradient_reference_columns']=member['rank_gradient_reference_columns']
    _need(p['actual_input_adjoint_group_options']==options,'Actual completed O/down literal owner did not use its real source group Kphase')
   _need(branch==dict(layer=index,projection_adjoint='existing_native_scaled_projection_per_role',scales={role:p['source_scale']for role,p in pp.items()},original_unity_combined_handoff=False,A_gradient_order='(saved.source.T @ scaled_rank).T.contiguous()',projection_input_arrival='unscaled_base_dX + scaled_rank_dX',actual_shared_upstream=True),
    'Actual completed Source511 per-role source-first A and unscaled-base/scaled-rank branch differs')
   adjoint='original_B1_BF16_scalar_partitioned_existing_per_role'

  _need(endpoints['output'].get('hidden')==h and any(r.get('batch')==b and r.get('sequence')==s and r.get('hidden')==h for r in endpoints['output'].get('actual_final_norm_domains',[])),
   'Actual parallel endpoint/current final norm B/S/H does not match decoder')
  reports.append(dict(layer=index,batch=b,sequence=s,hidden=h,intermediate=i,actual_original_combined_widths=widths,actual_adjoint=adjoint,source_residual_operand_tree=tree))
 from .native_scheduled_optimizer_family import _lanes
 source_order,lanes=_lanes(layout)
 _need(len(names)==len(set(names))and set(names)==set(source_order)and source_order==c['parameter_order']and len(lanes)==1 and lanes[0]['dtype']=='torch.bfloat16','Actual complete parallel named p/m/v/gradient source order missing')
 if scheduled_optimizer is not None:
  _need(scheduled_optimizer.get('schema')=='REVIEWED_SOURCE_TYPED_SCHEDULED_ADAMW_COMPOSITION_V1'and scheduled_optimizer.get('layout_is_complete_original_typed_p_m_v')is True
   and sum(r['parameter_count']for r in scheduled_optimizer['lanes'])==len(names),'Actual parallel typed scheduled optimizer/publisher child missing')
 else:_need(isinstance(legacy_optimizer,dict)and legacy_optimizer.get('actual_legacy_optimizer')is True and legacy_optimizer.get('original_program_table_verified')is True,'Actual parallel original packed optimizer/source scalar relation missing')
 _need(clip_identity is not None and clip_identity.get('disabled_is_original_raw_passthrough')is True
  or legacy_optimizer is not None and legacy_optimizer.get('disabled_raw_gradient_identity')is True
  or any(r.get('relation',{}).get('state_dtype')=='torch.bfloat16'and r['relation'].get('original_shape_order_and_region_bijection_verified')is True
   and r['relation'].get('complete_typed_planes_and_nonoverlap_verified')is True for r in(reductions or[])),
  'Actual parallel source clip enabled/disabled reduction region relation missing')
 return dict(schema='REVIEWED_SOURCE232_PARALLEL_AFFINE_DENSE_PARENT_COMPOSITION_V1',matched_families=sorted(set(matches)),layers=reports,
  one_original_optimizer_authority=True,actual_original_combined_O_down_source_first_A_and_rank_plus_base_arrivals_verified=all(r['actual_adjoint']=='original_232_unity_combined'for r in reports),
  actual_source_typed_O_down_adjoint_arrivals_verified=True,
  Native_loss_fullstate_data_RNG_CQ_lifetime_capacity_and_instance_gates_still_required=True,
  CodeGen_shared_affine_B2_nonunity_typed_module_or_stochastic_profile_NOT_granted=True,
  old_Source511_physical_failures='PRESERVED_UNWAIVED',exact_physical_peak='UNKNOWN')

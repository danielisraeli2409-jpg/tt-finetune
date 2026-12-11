"""Source228/229/557 shared-affine composition, never ordinary parallel.

Metadata and reviewed-child composition only. No tensor values, model loads,
kernel builders, device operations, source replacement or authority activation.
"""
import math
import re

from .native_owner_families import fail,identity
from .native_compiled_affine_parent_family import _reviewed
from .native_shared_affine_norm_context import CONTRACT,ARRIVALS

FAMILY='ORIGINAL_SOURCE228_557_SHARED_AFFINE_PARENT_AND_BF16_ELECTED_HEAD_V1'
ENDPOINT_FAMILY='ORIGINAL_SOURCE557_BF16_ELECTED_SHARED_BIASED_ENDPOINT_V1'
ENGINE=('tt_finetune.runtime.dense_training_engine','DenseTrainingEngine')
BUCKET=('tt_finetune.runtime.dense_buckets','BucketedDenseTrainingEngine')
CHAIN=('tt_finetune.runtime.dense_layer_chain','DenseLayerChain')
LAYER=('tt_finetune.runtime.dense_ordinary_layer','DenseOrdinaryLayer')
RUNTIME=('tt_finetune.runtime.dense_shared_affine_replay','SharedAffineRuntime')
OUTPUT=('tt_finetune.runtime.dense_shared_affine_replay','SharedAffineDeviceEdges')
FINAL=('tt_finetune.runtime.dense_shared_affine_replay','_FinalNormOwner')
BIASED=('tt_finetune.runtime.dense_biased_causal_edges','DenseBiasedDeviceEdges')
ALIGNED=('tt_finetune.runtime.dense_interleaved_eager_attention','DenseInterleavedEagerAttention')
PADDED=('tt_finetune.runtime.dense_padded_interleaved_eager_attention','DensePaddedInterleavedEagerAttention')
CORE=('tt_finetune.runtime.dense_two_axis_canonical_eager_attention','CanonicalTwoAxisEagerAttention')
ROPE=('tt_finetune.runtime.dense_interleaved_rope','DenseInterleavedMixedRope')
CLASSES={ENGINE,BUCKET,CHAIN,LAYER,RUNTIME,OUTPUT,FINAL,BIASED,ALIGNED,PADDED,CORE,ROPE}
ENDPOINT_CLASSES={OUTPUT,FINAL,BIASED}
SOURCES=('runtime/dense_shared_affine_replay.py','runtime/dense_shared_affine_profile.py',
 'runtime/dense_ordinary_layer.py','runtime/dense_training_engine.py','runtime/dense_buckets.py',
 'runtime/dense_layer_chain.py','runtime/dense_biased_causal_edges.py',
 'runtime/dense_compiled_biased_head_contract.py','runtime/dense_compiled_affine_norm.py',
 'runtime/compiled_rms_norm_composite.py','runtime/dense_interleaved_eager_attention.py',
 'runtime/dense_padded_interleaved_eager_attention.py','runtime/dense_interleaved_rope.py',
 'runtime/dense_eager_layer_attention.py','runtime/dense_two_axis_canonical_eager_attention.py',
 'runtime/native_shared_affine_parent_family.py','runtime/native_shared_affine_norm_context.py',
 'runtime/native_compiled_affine_child_family.py','runtime/loss_backward.py',
 'runtime/dense_native_norm_causal_edges.py','runtime/causal_lm.py')
BF16='torch.bfloat16'
PARENT_SOURCES=(*SOURCES,'runtime/native_shared_affine_programs.py',
 'runtime/dense_activation.py','runtime/dense_shared_affine_profile.py')


def _kind(v):return type(v).__module__,type(v).__qualname__
def _key(v):return v.get('module'),v.get('qualname')
def _need(v,message):
 if not v:fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
def _tensor(v):return None if v is None else dict(shape=list(v.shape),dtype=str(v.dtype),requires_grad=v.requires_grad,device_type=v.device.type)


def shared_runtime_metadata(runtime):
 """Only bounded known integer-index maps become portable JSON object keys."""
 result=runtime.provenance()
 for key in('per_layer_backward_calls','last_generations','actual_head_caller_elections'):
  value=result[key]
  if(not isinstance(value,dict)or any(type(index)is not int or index<0 for index in value)):
   raise ValueError('Actual shared runtime index map changed: '+key)
  result[key]={str(index):item for index,item in value.items()}
 return result


def _selected(executor):
 e=executor.engine;r=getattr(e,'shared_affine_profile',None)
 return r if _kind(e)in(ENGINE,BUCKET)and _kind(r)==RUNTIME else None


def shared_affine_members(executor):
 r=_selected(executor)
 if r is None:return set()
 e=executor.engine;out=getattr(executor.edges,'output_edges',executor.edges)
 members={id(e),id(e.chain),id(r),id(out),id(getattr(out,'base',None))}
 base=getattr(out,'base',None)
 for v in getattr(base,'norm_owners',{}).values():members.add(id(v))
 for layer in e.chain.layers:
  a=layer.eager_attention
  members.update(id(v)for v in(layer,a,getattr(a,'owner',None),getattr(a,'position',None)))
 return members


def source_shared_affine_context(executor,*,execution_context=None):
 r=_selected(executor)
 if r is None:return None
 from .native_owner_families import _metadata
 from .native_dense_projection_family import dense_projection_contexts,dense_projection_metadata
 from .native_compiled_affine_child_family import (compiled_affine_contexts,
     source_compiled_affine_metadata,source_compiled_affine_base_metadata)
 from .native_dense_endpoint_family import source_dense_endpoint_metadata
 from .dense_shared_affine_profile import shared_input_projection_group,shared_output_gradient_group
 from .native_shared_affine_programs import source_shared_program_metadata
 e=executor.engine;c=e.chain;pc=dense_projection_contexts(executor);nc=compiled_affine_contexts(executor)
 layers=[]
 for layer in c.layers:
  a=layer.eager_attention
  layers.append(dict(index=layer.layer.index,batch=layer.batch_size,sequence=layer.sequence_length,
   rows=layer.tokens,hidden=layer.descriptor.hidden_size,intermediate=layer.descriptor.intermediate_size,
   block=_metadata(layer.contract),numerical_contract=layer.numerical_contract,
   activation_kind=layer.descriptor.mlp_activation,
   instance_method_overrides=[name for name in('forward','_forward','backward','_add','_expression')if name in vars(layer)],
   module_bucket_absent=layer.module_causal_bucket is None,post_norm=layer.post_norm,
   partial_absent=layer.partial_words is None,gated_absent=layer.gated_mlp is None,
   mapped_activation_absent=layer.mlp_activation_contract is None,
   dropout_absent=not layer.residual_dropout and not layer.output_dropout and layer.dropout_controller is None,
   same_runtime=layer.compiled_replay_owner is r and r.layers.get(layer.layer.index)is layer,
   idle=layer.pending is None,generation=layer.generation,
   projections=[dict(role=role,path=p.projection.path,parameter_names=[p.projection.a_parameter_name,p.projection.b_parameter_name],
    metadata=dense_projection_metadata(p,pc.get(id(p))))for role,p in layer.projections.items()],
   input_group=shared_input_projection_group(layer.layer,layer.tokens,batch_size=layer.batch_size),
   output_group=shared_output_gradient_group(layer.layer,layer.tokens,batch_size=layer.batch_size),
   norm=source_compiled_affine_metadata(layer.native_norms['input'],nc.get(id(layer.native_norms['input']))),
   attention=dict(bridge=list(_kind(a)),core=list(_kind(a.owner)),rope=list(_kind(a.position)),
    plan=_metadata(a.plan),contract=a.contract.provenance(),mask=a.mask_contract.provenance(),
    position=a.position_contract.provenance(),provenance=a.provenance(),core_provenance=a.owner.provenance(),
    logical_dimension=layer.head_dimension,query_heads=layer.query_heads,kv_heads=layer.kv_heads,
    program_metadata=source_shared_program_metadata(layer))))
 root=executor.edges;out=getattr(root,'output_edges',root);base=getattr(out,'base',None)
 inputs=([root.input_edges]if hasattr(root,'input_edges')else list(getattr(root,'inputs',{}).values()))
 norms=[]
 for sequence,owner in getattr(base,'norm_owners',{}).items():
  ctx=dict(location='final',batch_size=e.packed.shape.batch_size,actual_sequence_length=sequence,
      forward_source_retirement='separate',backward_used=True)
  norms.append(dict(sequence=sequence,owner=list(_kind(owner)),same_profile=getattr(owner,'shared_profile',None)is r,
   source_roots_are_final=owner.norm.weight is base.final_norm_weight and owner.norm.bias is base.final_norm_bias,
   base_expression=source_compiled_affine_base_metadata(owner,ctx)))
 return dict(schema='ACTUAL_SOURCE228_SHARED_AFFINE_POST_UPDATE_V1',origin='LIVE_SOURCE_POST_UPDATE_METADATA',
  execution_context=execution_context,engine=list(_kind(e)),chain=list(_kind(c)),runtime=list(_kind(r)),
  same_runtime_engine=r.engine is e,selected_canonical=r.selection.canonical is e.packed.canonical,
  selected_chain_canonical=c.packed.canonical is e.packed.canonical,packed_ABI=c.packed.abi_version,
  parameter_order=list(c.packed.canonical.parameter_order),
  geometry=dict(batch=e.packed.shape.batch_size,sequence=e.packed.shape.sequence_length,
   hidden=e.packed.shape.hidden_features,layers=len(c.layers)),
  chains=len(getattr(e,'_chains',{e.packed.shape.sequence_length:c})),
  flags=dict(numerical_contract=e.numerical_contract,compiled_replay=e.compiled_replay_owner is not None,
   compiled_backward_recompute=e.compiled_backward_recompute,global_edges=e.global_edges is not None,
   dropout=e.dropout_controller is not None,centered=e.centered_norm_contract,raw_affine=e.raw_affine_norm_profile is not None,
   four_norm=e.four_norm_profile is not None,scaled=e.scaled_rms_profile is not None,affine_gated=e.affine_gated_selection is not None,
   checkpoint_lifetime=getattr(e,'forward_checkpoint_lifetime',None)is not None),
  actual_selected_profile=r.selection.provenance(),actual_runtime=shared_runtime_metadata(r),layers=layers,
  inputs=[source_dense_endpoint_metadata(value)for value in inputs],
  output=dict(wrapper=list(_kind(out)),base=list(_kind(base)),same_profile=getattr(base,'shared_profile',None)is r,
   contract=out.contract.provenance(),weight=_tensor(base.lm_head_weight),bias=_tensor(out.bias),
   final_weight=_tensor(base.final_norm_weight),final_bias=_tensor(base.final_norm_bias),epsilon=base.final_norm_epsilon,
   norm_kind=base.final_norm_kind,compiler_elections={str(k):dict(v)for k,v in base.head_contracts.items()},
   norms=norms,unrounded_head_owner_count=len(base.head_owners)),
  wrapper_identity_is_NOT_physical_alias_or_completion_proof=True)


def shared_affine_selector_matches(owner,rule):
 return(rule.get('family')in(ENDPOINT_FAMILY,FAMILY)and _key(owner)in(ENDPOINT_CLASSES if rule.get('family')==ENDPOINT_FAMILY else CLASSES)
  and owner.get('actual_shared_affine_parent_member')is True)


def bf16_elected_endpoint_relation(output,*,batch,sequence,hidden,inputs,compiled_affine,execution):
 from .native_dense_endpoint_family import _input_relation
 from .native_compiled_affine_child_family import compiled_affine_metadata_relation
 _need(all(type(v)is int and v>0 for v in(batch,sequence,hidden))and sequence%32==hidden%32==0
  and execution.get('loss_contract')=='public_logits'and type(execution.get('loss_divisor'))is int
  and execution['loss_divisor']>0 and execution.get('declared_window_divisor')==execution['loss_divisor'],
  'Actual biased endpoint B/S/H or public loss/window divisor changed')
 _need(output['wrapper']==list(BIASED)and output['base']==list(OUTPUT)and output['same_profile']is True,
  'Shared biased endpoint must retain its exact selected wrapper/profile')
 w,bias=output['weight'],output['bias'];v=w['shape'][0]
 _need(w==dict(shape=[v,hidden],dtype=BF16,requires_grad=False,device_type='xla')
  and bias==dict(shape=[v],dtype=BF16,requires_grad=False,device_type='xla')
  and output['norm_kind']=='layer_norm'and output['contract']['output_dtype']=='torch.float32'
  and output['contract']['hidden_features']==hidden and output['contract']['vocabulary_size']==v,
  'Shared biased output roots/cast/geometry changed')
 election=output['compiler_elections'].get(str(sequence))
 _need(isinstance(election,dict)and election.get('contract')=='actual_compiler_affine_biased_head_caller_election_v1',
  'Actual graph-bound compiler head election is absent')
 if election.get('caller_dtype')=='f32':
  _need(False,'BF16-elected Source557 did NOT execute the unrounded F32 biased-head branch; separate exercised authority remains required')
 _need(election.get('caller_dtype')=='bf16'and election.get('head_operation')=='ttnn.linear'
  and election.get('frozen_bias_dtype')=='bf16'and election.get('head_probe_executed')is False
  and election.get('shared_BF16_frozen_head_and_bias')is True
  and election.get('FP32_weight_duplicate_bytes')==0
  and(election.get('physical_rows'),election.get('physical_batch_size'),election.get('physical_sequence'),
      election.get('hidden_width'),election.get('vocabulary'))==(batch*sequence,batch,sequence,hidden,v),
  'Actual BF16 affine/head election precision or physical context changed')
 # Reuse the original strict parser against the exact saved lines, without
 # compiling/loading its executable or treating text as numerical evidence.
 lines=election['affine_caller_chain'];head=election['head_line']
 _need(len(lines)==2 and all(isinstance(x,str)for x in[*lines,head]),'Actual BF16 head caller grammar changed')
 typed=(r': \(tensor<'+str(batch*sequence)+'x'+str(hidden)+r'xbf16, [^>]+>, '
  +r'tensor<'+str(v)+'x'+str(hidden)+r'xbf16, [^>]+>, tensor<'+str(v)+r'xbf16, [^>]+>\) -> '
  +r'tensor<'+str(batch*sequence)+'x'+str(v)+r'xbf16, [^>]+>')
 cast=re.match(r'\s*(%\w+) = "ttnn.typecast"\((%\w+)\)',lines[0])
 add=re.match(r'\s*(%\w+) = "ttnn.add"\(',lines[1])
 call=re.match(r'\s*%\w+ = "ttnn.linear"\((%\w+), %\w+, %\w+\)',head)
 _need(cast is not None and add is not None and call is not None
  and cast[2]==add[1]and call[1]==cast[1]and re.search(typed,head)is not None
  and '-> tensor<'+str(batch*sequence)+'x'+str(hidden)+'xf32, 'in lines[1]
  and '-> tensor<'+str(batch*sequence)+'x'+str(hidden)+'xbf16, 'in lines[0]
  and'transpose_a = false, transpose_b = true'in head
  and'math_fidelity = hifi4, fp32_dest_acc_en = true'in head,
  'Actual head must preserve exact typed BF16 narrowing then original biased linear epilogue')
 _need(output['unrounded_head_owner_count']==0,'BF16 election cannot borrow a retained F32 head owner')
 own=[n for n in output['norms']if n['sequence']==sequence]
 _need(len(own)==1 and own[0]['owner']==list(FINAL)and own[0]['same_profile']is True
  and own[0]['source_roots_are_final']is True,'Actual elected final norm is not the source-bound override')
 n=own[0];norm=compiled_affine_metadata_relation(n['base_expression'])
 _need((norm['batch'],norm['sequence'],norm['hidden'])==(batch,sequence,hidden)
  and norm['location']=='final'and norm['backward_used']is True
  and norm['epsilon']==output['epsilon']and norm['forward_source_retirement']=='separate'
  and n['base_expression']['current_roots']['weight']==output['final_weight']
  and n['base_expression']['current_roots']['bias']==output['final_bias'],
  'Actual final norm base expression and output affine roots differ')
 inp=[_input_relation(m,compiled_affine=compiled_affine)for m in inputs]
 _need(bool(inp)and all((x['batch'],x['sequence'],x['hidden'])==(batch,sequence,hidden)for x in inp),
  'Shared endpoint input source tree has not reached the same B/S/H')
 return dict(kind='original_BF16_elected_shared_affine_biased_linear_then_public_F32_CE',
  batch=batch,sequence=sequence,hidden=hidden,vocabulary=v,inputs=inp,final_norm=norm,
  loss_divisor=execution['loss_divisor'],ignore_index=execution.get('ignore_index',-100),
  BF16_bias_epilogue_before_result_rounding=True,F32_elected_branch_NOT_qualified=True,
  metadata_is_NOT_executable_or_physical_peak_acceptance=True)


def verify_shared_bf16_endpoint(owners,rules,*,context,compiled_affine,current_source_files):
 """A real separate endpoint consumer; never an engine/attention approval."""
 if context is None:return None
 g=context['geometry'];execution=context['execution_context'];matched=[]
 expected=identity(context)
 for kind in ENDPOINT_CLASSES:
  actual=[o for o in owners if _key(o)==kind and o.get('actual_shared_affine_parent_member')is True]
  rr=[r for r in rules if _key(r)==kind and r.get('family')==ENDPOINT_FAMILY
   and _reviewed(r,current_source_files)and set(SOURCES)<=set(r['implementation_sources'])
   and r.get('source557_BF16_head_election_actually_exercised')is True]
  _need(actual and rr and all(o.get('actual_shared_affine_profile_identity')==expected
   and any(shared_affine_selector_matches(o,r)and all(o.get(k)==r.get(k)for k in
    ('module','qualname','source','source_sha256','class_source_sha256','implementation_mro'))for r in rr)for o in actual),
   'Actual shared BF16-elected endpoint owner/source/evidence join is incomplete')
  matched.extend(r['id']for r in rr)
 result=bf16_elected_endpoint_relation(context['output'],batch=g['batch'],sequence=g['sequence'],hidden=g['hidden'],
  inputs=context['inputs'],compiled_affine=compiled_affine,execution=execution)
 return dict(schema='REVIEWED_SOURCE557_BF16_SHARED_BIASED_ENDPOINT_V1',endpoint=result,
  matched_families=sorted(set(matched)),shared_decoder_attention_optimizer_parent_NOT_qualified=True)


def verify_shared_parent(owners,rules,*,context,source_result,layout,compiled_affine,
 projections,projection_programs,endpoint,programs,scheduled_optimizer,legacy_optimizer,
 clip_identity,reductions,current_source_files):
 """Original shared runtime composed from real independently reviewed children."""
 if context is None:return None
 from .native_shared_affine_programs import ATTENTION,WORDS,RESIDUAL,_candidates,shared_layer_relation,shared_projection_group_relation
 from .native_dense_projection_family import dense_projection_relation,CLASS as PROJECTION
 from .native_scheduled_optimizer_family import _lanes
 c=context;g=c['geometry'];b,s,h,count=[g[key]for key in('batch','sequence','hidden','layers')]
 _need(c['schema']=='ACTUAL_SOURCE228_SHARED_AFFINE_POST_UPDATE_V1'and c['origin']=='LIVE_SOURCE_POST_UPDATE_METADATA'
  and all(type(value)is int and value>0 for value in(b,s,h,count))and s%32==h%32==0
  and c['engine']in(list(ENGINE),list(BUCKET))and c['chain']==list(CHAIN)and c['runtime']==list(RUNTIME)
  and c['same_runtime_engine']is True and c['selected_canonical']is True and c['selected_chain_canonical']is True
  and c['packed_ABI']=='dense_adapters_v1'and c['chains']==1,
  'Actual shared source engine/canonical/chain/ABI or single-bucket binding changed')
 flags=c['flags']
 _need(flags['numerical_contract']is None and flags['compiled_replay']is False
  and flags['compiled_backward_recompute']is False and flags['centered']is None
  and not any(flags[key]for key in('global_edges','dropout','raw_affine','four_norm','scaled','affine_gated','checkpoint_lifetime')),
  'Actual shared root cannot borrow parallel/sequential/recompute/stochastic authority')
 _need(source_result.get('execution',{}).get('fallback')is None
  and source_result.get('gradient_accumulation_steps')==1 and source_result.get('backward_loss_scale')==1.,
  'Original shared parent currently requires its exercised G1 no-fallback update contract')
 _need(endpoint and endpoint.get('schema')=='REVIEWED_SOURCE557_BF16_SHARED_BIASED_ENDPOINT_V1',
  'Actual Source557 BF16-elected final endpoint child is missing')
 _need(len(c['layers'])==count and [row['index']for row in c['layers']]==list(range(count)),
  'Actual shared decoder layer roster/order changed')
 required={tuple(c['engine']),CHAIN,RUNTIME,LAYER,OUTPUT,FINAL,BIASED,CORE,ROPE}
 required.update(tuple(row['attention']['bridge'])for row in c['layers'])
 matches=[];context_id=identity(c)
 for kind in required:
  actual=[owner for owner in owners if _key(owner)==kind and owner.get('actual_shared_affine_parent_member')is True]
  rr=[rule for rule in rules if _key(rule)==kind and rule.get('family')==FAMILY and _reviewed(rule,current_source_files)and set(PARENT_SOURCES)<=set(rule['implementation_sources'])]
  _need(actual and rr and all(owner.get('actual_shared_affine_profile_identity')==context_id
   and any(shared_affine_selector_matches(owner,rule)and all(owner.get(key)==rule.get(key)for key in
    ('module','qualname','source','source_sha256','class_source_sha256','implementation_mro'))for rule in rr)for owner in actual),
   'Actual shared runtime/attention/position wrapper requires its own reviewed source rule')
  matches.extend(rule['id']for rule in rr)
 _need(projections and projections.get('schema')=='REVIEWED_SOURCE555_DENSE_BF16_PROJECTION_COMPOSITIONS_V1'
  and projection_programs and projection_programs.get('schema')=='REVIEWED_SOURCE555_NO_DROPOUT_LITERAL_PROJECTION_COMPOSITIONS_V1',
  'Actual shared native projection/parameter-VJP complete tables are missing')
 names=[];layers=[]
 for layer in c['layers']:
  relation=shared_layer_relation(layer)
  _need((layer['batch'],layer['sequence'],layer['rows'],layer['hidden'])==(b,s,b*s,h)
   and layer['same_runtime']is True and layer['idle']is True and layer['generation']>0
   and layer['numerical_contract']is None and layer['activation_kind']=='gelu_new'
   and layer['instance_method_overrides']==[]and layer['post_norm']is False
   and all(layer[key]is True for key in('module_bucket_absent','partial_absent','gated_absent','mapped_activation_absent','dropout_absent')),
   'Actual shared frozen GELU_new block/source generation/topology changed')
  _need(compiled_affine and any(row['actual_owner'].get('actual_compiled_affine_norm')==layer['norm']
   and row['relation'].get('shared_affine_decoder_child_only')is True for row in compiled_affine['norms']),
   'Actual shared same-owner decoder norm child missing')
  for spec,_ in _candidates([dict(c,layers=[layer])],ATTENTION):
   _need(any(row.get('family')==ATTENTION and row.get('actual_constructor')==spec
    and row.get('complete_original_program_and_typed_ports_verified')is True for row in programs),
    'Actual shared canonical four-phase plan has no independently reviewed full typed table')
  for family in(WORDS,RESIDUAL):
   for spec,_ in _candidates([dict(c,layers=[layer])],family):
    _need(any(row.get('family')==family and row.get('complete_original_program_and_typed_ports_verified')is True
     and any(call['spec']==spec for call in row.get('actual_source_callers',[]))for row in programs),
     'Actual shared word/pair/prefix/ordered residual site lacks its real typed table')
  grouping=shared_projection_group_relation(layer)
  pp={row['role']:row for row in layer['projections']}
  _need(set(pp)=={'qkv','o','mlp_up','mlp_down'}and len(layer['projections'])==4,
   'Actual shared source projection roster changed')
  for role,row in pp.items():
   p=dense_projection_relation(dict(module=PROJECTION[0],qualname=PROJECTION[1],actual_dense_projection=row['metadata']))
   _need(p['source_scale']==1.,'Shared nonunity source grouping needs its separate exercised authority')
   _need(any(item.get('owner_path')==p['source_projection_path']and item.get('projection')==p for item in projections['projections']),
    'Actual shared source projection did not join its independent typed child')
   names.extend(row['parameter_names'])
  layers.append(dict(layer=layer['index'],attention=relation,activation='original_source228_gelu_new_autodiff',
   shared_arrivals=ARRIVALS,actual_typed_word_and_ordered_residual_sites_verified=True))
 source_order,lanes=_lanes(layout)
 _need(len(names)==len(set(names))and set(names)==set(source_order)and source_order==c['parameter_order']
  and len(lanes)==1 and lanes[0]['dtype']==BF16,'Actual shared complete BF16 parameter/moment/source order changed')
 if scheduled_optimizer is not None:
  _need(scheduled_optimizer.get('schema')=='REVIEWED_SOURCE_TYPED_SCHEDULED_ADAMW_COMPOSITION_V1'
   and scheduled_optimizer.get('layout_is_complete_original_typed_p_m_v')is True
   and sum(row['parameter_count']for row in scheduled_optimizer['lanes'])==len(names),
   'Actual shared source typed scheduled optimizer/publisher child missing')
 else:
  _need(legacy_optimizer and legacy_optimizer.get('actual_legacy_optimizer')is True
   and legacy_optimizer.get('original_program_table_verified')is True,'Actual shared original packed optimizer child missing')
 _need(clip_identity and clip_identity.get('disabled_is_original_raw_passthrough')is True
  or legacy_optimizer and legacy_optimizer.get('disabled_raw_gradient_identity')is True
  or any(row.get('relation',{}).get('state_dtype')==BF16
   and row['relation'].get('original_shape_order_and_region_bijection_verified')is True
   and row['relation'].get('complete_typed_planes_and_nonoverlap_verified')is True for row in(reductions or[])),
  'Actual shared source clip enabled/disabled region relation missing')
 return dict(schema='REVIEWED_SOURCE228_229_557_SHARED_AFFINE_PARENT_COMPOSITION_V1',
  matched_families=sorted(set(matches)),layers=layers,
  Native_loss_fullstate_data_RNG_CQ_lifetime_capacity_and_instance_gates_still_required=True,
  F32_elected_head_nonunity_G2_multibucket_stochastic_or_trainable_modules_NOT_granted=True,
  exact_physical_peak='UNKNOWN')


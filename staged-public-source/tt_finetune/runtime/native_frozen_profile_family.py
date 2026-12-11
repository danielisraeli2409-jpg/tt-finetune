"""Actual frozen-score Dense composition over original qualified children.

Read source-bound owners and typed metadata only. Static model names, class
membership or successful Source replay do not supply numerical authority.
"""
import math
from pathlib import Path
from .native_owner_families import fail,identity,sha
from .native_frozen_profile_programs import reviewed

FAMILY='ORIGINAL_SOURCE560_FROZEN_SCORE_DENSE_PROFILE_COMPOSITION_V1'
ENDPOINT='ORIGINAL_SOURCE288_322_FROZEN_ADJACENT_AND_ELECTED_HEAD_V1'
ACTIVATION='ORIGINAL_SOURCE560_COMPILED_FORWARD_AUTODIFF_BF16_UNARY_V1'
ENGINE=('tt_finetune.runtime.dense_training_engine','DenseTrainingEngine')
BUCKET=('tt_finetune.runtime.dense_buckets','BucketedDenseTrainingEngine')
CHAIN=('tt_finetune.runtime.dense_layer_chain','DenseLayerChain')
LAYER=('tt_finetune.runtime.dense_ordinary_layer','DenseOrdinaryLayer')
BRIDGE=('tt_finetune.runtime.dense_baddbmm_layer_attention','DenseFrozenBaddbmmLayerAttention')
ATTENTION=('tt_finetune.runtime.dense_two_axis_frozen_score_attention','DenseTwoAxisFrozenScoreAttention')
EDGES=('tt_finetune.runtime.dense_adjacent_input_affine','DenseAdjacentInputDeviceEdges')
BUCKET_EDGES=('tt_finetune.runtime.dense_causal_edges','DenseBucketedCausalDeviceEdges')
INPUT=('tt_finetune.runtime.dense_input_edges','DenseInputDeviceEdges')
PRODUCER=('tt_finetune.runtime.dense_adjacent_input_affine','DenseAdjacentInputAffineProducer')
CONSUMER=('tt_finetune.runtime.dense_adjacent_input_affine','DenseAdjacentInputAffineConsumer')
HANDOFF=('tt_finetune.runtime.dense_adjacent_input_affine','DenseAdjacentAffineHandoff')
FINAL=('tt_finetune.runtime.dense_compiled_frozen_profile','DenseCompiledFrozenDeviceEdges')
CALLER=('tt_finetune.runtime.dense_compiled_affine_caller','DenseCompiledAffineCallerNorm')
HEAD=('tt_finetune.runtime.dense_compiled_frozen_head','DenseCompiledFrozenHead')
EXPRESSION=('tt_finetune.runtime.dense_compiled_forward_autodiff_expression','DenseCompiledForwardAutodiffExpression')
MAPPED=('tt_finetune.runtime.dense_mlp_activation_observation','DenseMappedActivationObservation')
PARENT_CLASSES={ENGINE,BUCKET,CHAIN,LAYER,BRIDGE,ATTENTION}
ENDPOINT_CLASSES={EDGES,BUCKET_EDGES,INPUT,PRODUCER,CONSUMER,HANDOFF,FINAL,CALLER,HEAD}
SOURCES=('runtime/dense_training_engine.py','runtime/dense_buckets.py','runtime/dense_layer_chain.py',
 'runtime/dense_ordinary_layer.py','runtime/dense_baddbmm_layer_attention.py','runtime/dense_two_axis_frozen_score_attention.py',
 'runtime/dense_compiled_frozen_profile.py','runtime/dense_compiled_affine_norm.py','runtime/dense_compiled_affine_caller.py',
 'runtime/dense_adjacent_input_affine.py','runtime/dense_compiled_unrounded_affine_norm.py',
 'runtime/dense_compiled_frozen_head.py','runtime/dense_compiled_head_contract.py',
 'runtime/dense_frozen_training_memory.py','runtime/dense_frozen_score_memory.py',
 'runtime/dense_compiled_forward_autodiff_expression.py','runtime/dense_compiled_activation_expression.py',
 'runtime/native_frozen_profile_family.py','runtime/native_frozen_profile_programs.py')
BF16='torch.bfloat16'

def kind(v):return type(v).__module__,type(v).__qualname__
def key(v):return v.get('module'),v.get('qualname')
def need(ok,s):
 if not ok:fail('NATIVE_OWNER_CAPABILITY_PENDING',s)
def tensor(v):return None if v is None else dict(shape=list(v.shape),dtype=str(v.dtype),requires_grad=v.requires_grad,device_type=v.device.type)
def norm_metadata(v):
 return dict(owner=list(kind(v)),rows=v.rows,width=v.width,source_path=v.norm.path,epsilon=v.norm.epsilon,
  source_kind=v.norm.kind,source_native_caller_absent=v.norm.native_caller is None,
  source_weight=tensor(v.norm.weight),source_bias=tensor(v.norm.bias),weight=tensor(v.weight),bias=tensor(v.bias),
  adjoint_boundary=v.adjoint_boundary,join_gradient_source_retirement=v.join_gradient_source_retirement,
  linear_caller_idle=getattr(v,'_linear_caller',None)is None)


def frozen_observation_metadata(o):
 # Reuse immutable identities already validated by the original constructor.
 # Calling FrozenFP32Product.identity() would re-read/recompute CPU tensors.
 product=o.compiled_frozen_product;static=None
 if product is not None:
  power=product.left_power
  static=dict(owner=list(kind(product)),left_shape=list(product.left.shape),left_dtype=str(product.left.dtype),
   left_sha256=product.left_sha256,right_shape=list(product.right.shape),right_dtype=str(product.right.dtype),
   right_sha256=product.right_sha256,output_shape=list(product.output_shape),public_sha256=product.public_sha256,
   power=None if power is None else dict(owner=list(kind(power)),base_shape=list(power.base.shape),
    base_sha256=power.base_sha256,exponents_shape=list(power.exponents.shape),
    exponents_dtype=str(power.exponents.dtype),exponents_sha256=power.exponents_sha256))
 return dict(contract='actual_frozen_baddbmm_attention_consumer_v1',physical_tokens=o.physical_tokens,
  query_heads=o.query_heads,kv_heads=o.kv_heads,logical_head_dimension=o.head_dimension,
  alpha=o.alpha,beta=o.beta,bias_shape=list(o.bias.shape),bias_dtype=str(o.bias.dtype),
  bias_sha256=o.bias_sha256,producer_sha256=o.producer_sha256,
  post_score_arithmetic=o.arithmetic.provenance(),mask=o.mask_contract.provenance(),
  score_construction='actual_baddbmm_not_post_qk_scalar_phase',static_product=static,
  frozen_word_identities_from_original_constructor_NOT_reread=True)


def frozen_members(executor):
 e=executor.engine;members={id(e),id(e.chain)}
 for chain in getattr(e,'_chains',{0:e.chain}).values():
  members.add(id(chain))
  for layer in chain.layers:
   members.update((id(layer),id(layer.eager_attention),id(layer.eager_attention.owner)))
   members.update(id(v)for v in layer.native_norms.values())
   observed=getattr(layer,'mlp_activation_contract',None)
   if observed is not None:members.update((id(observed),id(observed.expression)))
 root=executor.edges;members.add(id(root));out=getattr(root,'output_edges',root);members.add(id(out))
 for value in getattr(root,'inputs',{}).values():
  members.add(id(value));members.update(id(v)for v in value.native_norm_owners if v is not None)
 for value in getattr(root,'bindings',{}).values():members.add(id(value))
 for mapping in(getattr(out,'norm_owners',{}),getattr(out,'head_owners',{})):
  members.update(id(v)for v in mapping.values())
 return members


def source_frozen_profile_context(executor,*,execution_context=None):
 from .native_owner_families import _metadata
 e=executor.engine;chain=e.chain
 if kind(e)not in(ENGINE,BUCKET)or not chain.layers or not all(getattr(v,'compiled_frozen_frontend',False)for v in chain.layers):return None
 root=executor.edges;out=getattr(root,'output_edges',root);packed=chain.packed
 layers=[]
 from .native_dense_projection_family import dense_projection_contexts,dense_projection_metadata
 pc=dense_projection_contexts(executor)
 from .native_compiled_affine_child_family import compiled_affine_contexts,source_compiled_affine_metadata
 nc=compiled_affine_contexts(executor)
 from ..kernels.tt_lang_logical_head_words import LogicalHeadWordsPlan
 for v in chain.layers:
  bridge=v.eager_attention;a=bridge.owner;obs=bridge.observation
  plans=dict(forward=_metadata(a.native_forward_plan),**{k:_metadata(p)for k,p in a.native_backward_plans.items()})
  words={}
  if a.plan.dimension!=a.geometry.dimension:
   for direction in(True,False):
    p=LogicalHeadWordsPlan(a.geometry.batch_size,a.plan.query_heads,a.plan.tokens,a.plan.dimension,direction)
    words['to_physical'if direction else'to_logical']=_metadata(p)
  observed=v.mlp_activation_contract
  layers.append(dict(index=v.layer.index,owner=list(kind(v)),batch=v.batch_size,sequence=v.sequence_length,
   rows=v.tokens,parallel=v.contract.parallel,hidden=v.descriptor.hidden_size,intermediate=v.descriptor.intermediate_size,
   heads=v.query_heads,kv_heads=v.kv_heads,dimension=v.head_dimension,
   generation=v.generation,idle=v.pending is None,compiled_frozen_frontend=v.compiled_frozen_frontend,
   module_causal_bucket_absent=v.module_causal_bucket is None,compiled_replay_absent=getattr(v,'compiled_replay_owner',None)is None,
   partial_projection_absent=v.partial_words is None,gated_mlp_absent=v.gated_mlp is None,
   rotary_absent=v.cosine is None and v.sine is None,logical_head_attention_absent=v.logical_head_attention is None,
   fused_layout=_metadata(v.layout),
   fused_word_transport_absent=not getattr(v,'fused_qkv_word_transport_enabled',False),
   numerical_contract=v.numerical_contract,post_norm=v.post_norm,block=_metadata(v.contract),
   stochastic_absent=v.dropout_controller is None and not v.residual_dropout and not v.output_dropout,
   projections=[dict(role=role,path=p.projection.path,owner=list(kind(p)),
    parameter_names=[p.projection.a_parameter_name,p.projection.b_parameter_name],
    typed_checkpoint=getattr(p,'typed_projection_checkpoint',False),metadata=dense_projection_metadata(p,pc.get(id(p))))for role,p in v.projections.items()],
   norms={slot:dict(metadata=norm_metadata(n),plain_child=source_compiled_affine_metadata(n,nc.get(id(n))))for slot,n in v.native_norms.items()},
   activation=None if observed is None else dict(owner=list(kind(observed)),expression_owner=list(kind(observed.expression)),
    provenance=observed.expression.provenance(),up_path=observed.up_path,down_path=observed.down_path,
    hidden=observed.hidden_features,intermediate=observed.intermediate_features),
   attention=dict(bridge=list(kind(bridge)),owner=list(kind(a)),observed_consumer=frozen_observation_metadata(obs),
    exact_same_observation=a.observation is obs,plans=plans,word_plans=words,geometry=_metadata(a.geometry),
    logical_dimension=a.plan.dimension,pending_absent=a.pending is None,forward_calls=a.forward_calls,
    backward_calls=a.backward_calls,fixed_tile=a.fixed_attention_tile_tokens)))
 inputs=[]
 for cache_key,v in getattr(root,'inputs',{}).items():
  p=v.plan
  inputs.append(dict(owner=list(kind(v)),cache_key=_metadata(cache_key),batch=p.batch_size,sequence=p.sequence_length,
   hidden=p.hidden_size,tree=_metadata(p.tree),norm_slots=[dict(path=x[0],weight=tensor(x[1]),bias=tensor(x[2]),epsilon=x[3],kind=x[4])for x in p.norms],
   native_norms=[None if n is None else norm_metadata(n)for n in v.native_norm_owners],
   lookups=[dict(path=path,weight=tensor(w),fixed_indices=tensor(ids))for path,w,ids in p.lookups],
   dropout_sites=len(p.dropout_sites),numerical_contract=v.numerical_contract,native_affine_contract=v.native_affine_contract,
   actual_runtime_lookup_is_canonical=any(ids is None and w is packed.canonical.embedding_weight for path,w,ids in p.lookups)))
 handoffs=[]
 for s,h in getattr(root,'bindings',{}).items():
  input_owner=root.inputs[s];index=dict(root.selected_roots)[s];producer=input_owner.native_norm_owners[index]
  selected=[c for c in e._chains.values()if c.packed.shape.sequence_length==s and c.packed.shape.batch_size==h.batch_size]
  consumer=h.layer.native_norms[h.layer.contract.attention_norm]
  handoffs.append(dict(sequence=s,batch=h.batch_size,rows=h.rows,width=h.width,owner=list(kind(h)),
   producer=norm_metadata(producer),consumer=norm_metadata(consumer),slot=index,
   producer_handoff_same=producer.adjacent_handoff is h,consumer_handoff_same=consumer.adjacent_handoff is h,
   producer_source_is_plan_slot=(producer.norm.weight is input_owner.plan.norms[index][1]
    and producer.norm.bias is input_owner.plan.norms[index][2]),
   consumer_source_is_canonical=(consumer.norm is h.layer.layer.input_norm),
   original_same_layer_in_cache=len(selected)==1 and h.layer is selected[0].layers[0],
   raw_absent=h.raw is None,generation=h.generation,layer_generation=h.layer.generation,
   history=list(h.history)))
 output=dict(owner=list(kind(out)),head=tensor(out.lm_head_weight),final_weight=tensor(out.final_norm_weight),
  final_bias=tensor(out.final_norm_bias),epsilon=out.final_norm_epsilon,kind=out.final_norm_kind,
  physical_batch=out.physical_batch_size,admitted_buckets=sorted(out.admitted_buckets),
  compiler_elections={str(s):dict(v)for s,v in out.head_contracts.items()},
  norms={str(rows):dict(norm_metadata(v),source_roots_are_final=
   v.norm.weight is out.final_norm_weight and v.norm.bias is out.final_norm_bias)for rows,v in out.norm_owners.items()},
  heads={str(rows):dict(owner=list(kind(v)),rows=v.rows,width=v.width,shape=list(v.shape),
   batch=v.batch_size,sequence=v.sequence_length,weight_is_output_head=v.weight is out.lm_head_weight,
   norm_is_cached=out.norm_owners.get(rows)is v.normalizer,pending_absent=v.pending is None,
   failed=v.failed,generation=v.generation,record=dict(v.record))for rows,v in out.head_owners.items()})
 return dict(schema='ACTUAL_ORIGINAL_FROZEN_SCORE_DENSE_PROFILE_V1',origin='LIVE_SOURCE_POST_UPDATE_METADATA',
  execution_context=execution_context,engine=list(kind(e)),chain=list(kind(chain)),edges=list(kind(root)),
  geometry=dict(batch=packed.shape.batch_size,sequence=packed.shape.sequence_length,hidden=packed.shape.hidden_features,layers=len(layers)),
  packed_ABI=packed.abi_version,parameter_order=list(packed.norm_parameter_order),
  optimizer_owner_same=e.update_engine.packed is e.packed,
  selected_chain_shares_master=chain.packed.trainable_pages is e.packed.trainable_pages and chain.packed.gradient_plan is e.packed.gradient_plan,
  all_chains_idle=all(not(c._pending or c._failed)for c in getattr(e,'_chains',{0:chain}).values()),
  pending_shape_absent=e._pending_shape is None,pending_gradient_absent=e._pending_gradients is None,
  compiled_replay_absent=e.compiled_replay_owner is None,global_edges_absent=e.global_edges is None,
  dropout_absent=e.dropout_controller is None,layers=layers,inputs=inputs,handoffs=handoffs,output=output,
  adjacent_edge_bound_to_same_engine=getattr(root,'engine',None)is e,
  member_wrapper_ids_are_NOT_physical_alias_or_CQ_proof=True)


def member_metadata(value,context):
 k=kind(value)
 if k in PARENT_CLASSES:return dict(schema='ACTUAL_FROZEN_PROFILE_PARENT_MEMBER_V1',owner=list(k),selected_profile_identity=identity(context))
 if k in ENDPOINT_CLASSES:return dict(schema='ACTUAL_FROZEN_PROFILE_ENDPOINT_MEMBER_V1',owner=list(k),selected_profile_identity=identity(context))
 if k in(EXPRESSION,MAPPED):return dict(schema='ACTUAL_FROZEN_PROFILE_ACTIVATION_MEMBER_V1',owner=list(k),selected_profile_identity=identity(context))
 return None


def complete_saved_adjacent_consumer_metadata(document):
 """Join a previously omitted member to its recorded live canonical handoff.

 The original capture is never edited. This derived annotation neither grants
 class approval nor replaces the complete endpoint/program/parent relations.
 """
 from copy import deepcopy
 result=deepcopy(document);derived=[]
 for index,selection in enumerate(result['python_owner_selections']):
  context=selection.get('actual_frozen_score_profile_context')
  if not isinstance(context,dict):continue
  missing=[v for v in selection['owners']if key(v)==CONSUMER and 'actual_frozen_profile_member'not in v]
  if not missing:continue
  need(context.get('schema')=='ACTUAL_ORIGINAL_FROZEN_SCORE_DENSE_PROFILE_V1'
   and context.get('origin')=='LIVE_SOURCE_POST_UPDATE_METADATA'and len(missing)==1,
   'Saved adjacent consumer lacks a unique live frozen-profile context')
  matches=[]
  for handoff in context['handoffs']:
   consumer=handoff['consumer']
   if consumer['owner']!=list(CONSUMER):continue
   need(all(handoff[k]is True for k in('producer_handoff_same','consumer_handoff_same',
    'producer_source_is_plan_slot','consumer_source_is_canonical','original_same_layer_in_cache')),
    'Saved adjacent consumer no longer has its actual canonical producer/consumer join')
   norms=[n['metadata']for n in context['layers'][0]['norms'].values()if n['metadata']==consumer]
   need(len(norms)==1,'Saved adjacent consumer differs from its recorded first-layer norm')
   norm_relation(consumer,kind_=CONSUMER,rows=handoff['rows'],width=handoff['width'],boundary='caller')
   matches.append(handoff)
  need(bool(matches),'Saved adjacent consumer has no recorded live canonical handoff')
  missing[0]['actual_frozen_profile_member']=dict(schema='ACTUAL_FROZEN_PROFILE_ENDPOINT_MEMBER_V1',
   owner=list(CONSUMER),selected_profile_identity=identity(context))
  derived.append(dict(selection=index,owner=list(CONSUMER),context_sha256=identity(context),
   origin='DERIVED_FROM_SAVED_LIVE_HANDOFF_AND_FIRST_LAYER_NORM',original_capture_unchanged=True))
 return result,derived


def selector(owner,rule):
 k=key(owner);m=owner.get('actual_frozen_profile_member')
 expected=FAMILY if k in PARENT_CLASSES else ENDPOINT if k in ENDPOINT_CLASSES else ACTIVATION if k in(EXPRESSION,MAPPED)else None
 return(rule.get('family')==expected and isinstance(m,dict)and m.get('owner')==list(k)
  and isinstance(m.get('selected_profile_identity'),str)and len(m['selected_profile_identity'])==64)


def norm_relation(m,*,kind_,rows,width,boundary):
 need(m['owner']==list(kind_)and m['rows']==rows and m['width']==width
  and m['source_kind']=='layer_norm'and m['source_native_caller_absent']is True
  and type(m['epsilon'])in(int,float)and math.isfinite(m['epsilon'])and m['epsilon']>0
  and m['adjoint_boundary']==boundary and m['join_gradient_source_retirement']is False
  and m['linear_caller_idle']is True,'Frozen endpoint actual affine dtype/caller/lifetime changed')
 for name in('weight','bias'):
  source=m['source_'+name];bound=m[name]
  need(source['shape']==[width]and source['dtype']==BF16 and source['requires_grad']is False
   and bound==dict(shape=[width],dtype=BF16,requires_grad=False,device_type='xla'),
   'Frozen endpoint must retain actual original BF16 frozen affine source/bound roots')
 return True


def verify_head_election(record,*,rows,width,vocabulary):
 from .dense_compiled_head_contract import inspect_head_executable,CONTRACT
 need(record.get('contract')==CONTRACT and record.get('physical_rows')==rows
  and record.get('hidden_width')==width and record.get('vocabulary')==vocabulary
  and record.get('caller_dtype')in('bf16','f32')and record.get('head_probe_executed')is False
  and record.get('shared_BF16_frozen_head')is True and record.get('FP32_weight_duplicate_bytes')==0,
  'Actual graph-keyed frozen head election missing or replaced by guessed dtype')
 path=Path(record['executable_path'])
 need(sha(path)==record.get('executable_sha256'),'Actual graph-keyed head election executable changed')
 graph=record.get('graph_hash_hex')
 need(isinstance(graph,str)and len(graph)==32 and path.name==str(int.from_bytes(bytes.fromhex(graph),'little')),
  'Head election no longer binds its actual compiled graph cache key')
 actual=inspect_head_executable(path,rows=rows,width=width,vocabulary=vocabulary)
 need(all(actual[k]==record[k]for k in('caller_dtype','head_line','affine_caller_chain','ttnn_sha256','executable_sha256')),
  'Actual frozen head compiler def-use/precision election differs from saved exact executable')
 return dict(rows=rows,width=width,vocabulary=vocabulary,caller_dtype=record['caller_dtype'],
  graph_hash=graph,executable_sha256=record['executable_sha256'],actual_def_use_verified=True)


def verify_endpoint_context(c):
 need(c.get('schema')=='ACTUAL_ORIGINAL_FROZEN_SCORE_DENSE_PROFILE_V1'and c.get('origin')=='LIVE_SOURCE_POST_UPDATE_METADATA',
  'Frozen endpoint requires actual live selected context')
 b,s,h=(c['geometry'][k]for k in('batch','sequence','hidden'))
 need(all(type(x)is int and x>0 for x in(b,s,h))and s%32==0 and h%32==0,'Frozen endpoint actual B/S/H changed')
 need(c['edges']in(list(EDGES),list(BUCKET_EDGES))and c['output']['owner']==list(FINAL),
  'Distinct source/module/input/head wrapper needs its actual numerical child')
 output=c['output'];w=output['head'];v=w['shape'][0]
 need(w==dict(shape=[v,h],dtype=BF16,requires_grad=False,device_type='xla')and output['kind']=='layer_norm'
  and output['physical_batch']==b and s in output['admitted_buckets'],
  'Frozen output head dtype/storage/actual bucket ownership changed')
 elections=[]
 for seq in output['admitted_buckets']:
  record=output['compiler_elections'][str(seq)]
  elections.append(verify_head_election(record,rows=b*seq,width=h,vocabulary=v))
 for rows,m in output['norms'].items():
  norm_relation(m,kind_=CALLER,rows=int(rows),width=h,boundary='consumer')
  need(m['source_roots_are_final']is True,'Actual final norm must own the frozen output source pair')
 for seq in output['admitted_buckets']:
  rows=b*seq;record=output['compiler_elections'][str(seq)];head=output['heads'].get(str(rows))
  if record['caller_dtype']=='bf16':need(head is None,'BF16 election cannot borrow a raw FP32 head owner')
  elif str(rows)in output['norms']:
   need(head is not None and head['owner']==list(HEAD)and head['rows']==rows and head['width']==h
    and head['shape']==[rows,v]and head['batch']==b and head['sequence']==seq
    and head['weight_is_output_head']is True and head['norm_is_cached']is True
    and head['pending_absent']is True and head['failed']is False and head['generation']>0
    and head['record']['caller_dtype']=='torch.float32'and head['record']['frozen_dtype']==BF16
    and head['record']['result_dtype']==BF16 and head['record']['forward_completed']>=head['record']['backward_completed']>0,
    'Raw FP32 head must be actual same-normalizer shared-BF16 head with completed generations')
 if c['edges']==list(EDGES):
  need(c['adjacent_edge_bound_to_same_engine']is True and c['handoffs'],'Actual adjacent input binding missing')
  for x in c['handoffs']:
   rows=x['batch']*x['sequence'];width=x['width']
   need(x['owner']==list(HANDOFF)and rows==x['rows']and width==h and x['batch']==b
    and x['producer_handoff_same']is True and x['consumer_handoff_same']is True
    and x['producer_source_is_plan_slot']is True and x['consumer_source_is_canonical']is True
    and x['original_same_layer_in_cache']is True and x['raw_absent']is True
    and x['generation']==x['layer_generation']and x['generation']>0 and x['history']
    and x['history'][-1].get('layer_generation')==x['generation'],
    'Actual adjacent FP32 source/consumer single-generation handoff changed')
   norm_relation(x['producer'],kind_=PRODUCER,rows=rows,width=width,boundary='caller')
   norm_relation(x['consumer'],kind_=CONSUMER,rows=rows,width=width,boundary='caller')
   need(all(row.get('producer_consumed_once')is True and row['physical_sequence']==x['sequence']
    and row['hidden_width']==width and row['raw_dtype']=='torch.float32'and row['residual_dtype']==BF16
    for row in x['history']),'Actual FP32 adjacent input history/precision contract changed')
   inputs=[v for v in c['inputs']if(v['batch'],v['sequence'])==(x['batch'],x['sequence'])]
   need(len(inputs)==1,'Actual adjacent input owner missing/ambiguous')
   inp=inputs[0];slot=x['slot'];node=inp['tree']
   while node[0]=='reshape':node=node[1]
   need(node[0]=='norm'and node[1]==slot and type(slot)is int and 0<=slot<len(inp['native_norms'])
    and inp['native_norms'][slot]==x['producer']
    and inp['norm_slots'][slot]['kind']=='native'and inp['dropout_sites']==0
    and inp['native_affine_contract']=='architecture_safe_compiled_tt_input_affine_norm_v1',
    'Source input norm probe cannot substitute actual owned adjacent producer/consumer')
   source=node[2]
   while source[0]=='reshape':source=source[1]
   need(source[0]=='lookup'and len(source)==2 and type(source[1])is int
    and 0<=source[1]<len(inp['lookups'])and inp['lookups'][source[1]]['fixed_indices']is None
    and inp['actual_runtime_lookup_is_canonical']is True,
    'Actual adjacent input has unqualified arithmetic or a foreign/fixed token source')
 return dict(schema='REVIEWED_ORIGINAL_FROZEN_ADJACENT_AND_ELECTED_HEAD_V1',
  compiler_elections=elections,actual_adjacent_handoffs=len(c['handoffs']),selected_profile_identity=identity(c),
  actual_source_bindings_verified=True,physical_alias_CQ_fullstate_lifecycle_required=True)


def _matching_owners(owners,rules,c,classes,family,sources,required=()):
 result=[];context_id=identity(c)
 for k in classes:
  actual=[o for o in owners if key(o)==k and o.get('actual_frozen_profile_member',{}).get('selected_profile_identity')==context_id]
  if not actual:
   need(k not in required,'Actual selected frozen numerical member absent from census: '+'.'.join(k))
   continue
  matches=[r for r in rules if key(r)==k and r.get('family')==family and reviewed(r,sources)
   and set(SOURCES)<=set(r['implementation_sources'])]
  need(matches,'Actual frozen member lacks its scoped original source rule: '+'.'.join(k))
  for o in actual:
   need(any(selector(o,r)and all(o.get(v)==r.get(v)for v in('module','qualname','source','source_sha256','class_source_sha256','implementation_mro'))for r in matches),
    'Actual frozen member source/MRO/domain no longer matches independent authority')
  result.extend(r['id']for r in matches)
 return sorted(set(result))


def verify_frozen_endpoints(owners,rules,*,context,current_source_files,programs):
 if context is None:return None
 report=verify_endpoint_context(context)
 required={tuple(context['edges']),FINAL,INPUT}
 if context['output']['norms']:required.add(CALLER)
 if context['output']['heads']:required.add(HEAD)
 if context['handoffs']:required.update((PRODUCER,CONSUMER,HANDOFF))
 matched=_matching_owners(owners,rules,context,ENDPOINT_CLASSES,ENDPOINT,current_source_files,required)
 need(matched,'Actual frozen endpoint member evidence absent')
 from .native_frozen_profile_programs import HEAD as PROGRAM
 for key,h in context['output']['heads'].items():
  need(any(p.get('family')==PROGRAM and p.get('rows')==int(key)and p.get('hidden')==h['width']
   and p.get('vocabulary')==h['shape'][1]and(p.get('complete_original_program_and_typed_ports_verified')is True
   or p.get('original_literal_matmul_source_semantics_and_actual_typed_image_verified')is True)for p in programs),
   'Actually executed FP32 frozen head needs exact original mixed-type matmul table binding')
 return dict(report,matched_families=matched)


def verify_frozen_activations(owners,rules,*,context,current_source_files):
 if context is None:return None
 matches=_matching_owners(owners,rules,context,{EXPRESSION,MAPPED},ACTIVATION,current_source_files,{EXPRESSION,MAPPED})
 need(matches,'Actual source-bound frozen activation owner missing')
 results=[]
 for layer in context['layers']:
  a=layer['activation']
  need(a is not None and a['owner']==list(MAPPED)and a['expression_owner']==list(EXPRESSION)
   and a['hidden']==layer['hidden']and a['intermediate']==layer['intermediate'],
   'Different frozen activation source/forward autodiff/typed caller needs independent authority')
  candidates=[r for r in rules if r.get('family')==ACTIVATION and reviewed(r,current_source_files)
   and r.get('qualified_activation_provenance')==a['provenance']]
  need(candidates,'Actual full frozen BF16 forward/autodiff DAG, scalars, saved indices or precision changed')
  p={p['role']:p for p in layer['projections']}
  need(a['up_path']==p['mlp_up']['path']and a['down_path']==p['mlp_down']['path'],
   'Actual frozen unary source is not the selected same up/down producer-consumer')
  results.append(dict(layer=layer['index'],rows=layer['rows'],intermediate=a['intermediate'],
   provenance_identity=identity(a['provenance']),matched_families=[r['id']for r in candidates]))
 return dict(schema='REVIEWED_ORIGINAL_FROZEN_BF16_FORWARD_AUTODIFF_UNARY_V1',activations=results,selected_profile_identity=identity(context),
  whole_parent_physical_or_lifecycle_acceptance_NOT_granted=True)


def verify_frozen_profile(owners,rules,*,context,source_result,layout,plain_norms,projections,
 projection_programs,endpoints,activations,programs,scheduled_optimizer,legacy_optimizer,
 clip_identity,current_source_files,reductions=None):
 if context is None:return None
 c=context;g=c['geometry'];b,s,h,count=(g[k]for k in('batch','sequence','hidden','layers'))
 need(all(type(v)is int and v>0 for v in(b,s,h,count))and s%32==0 and h%32==0,
  'Actual frozen profile B/S/H/layers changed')
 need(c['schema']=='ACTUAL_ORIGINAL_FROZEN_SCORE_DENSE_PROFILE_V1'and c['origin']=='LIVE_SOURCE_POST_UPDATE_METADATA'
  and c['engine']in(list(ENGINE),list(BUCKET))and c['chain']==list(CHAIN)
  and c['packed_ABI']=='dense_adapters_v1'and c['optimizer_owner_same']is True
  and c['selected_chain_shares_master']is True and c['all_chains_idle']is True
  and c['pending_shape_absent']is True and c['pending_gradient_absent']is True
  and c['compiled_replay_absent']is True and c['global_edges_absent']is True and c['dropout_absent']is True,
  'Actual frozen profile optimizer/generation/chain/ABI/stochastic ownership changed')
 need(source_result.get('execution',{}).get('fallback')is None,'Source frozen profile used fallback')
 execution=c.get('execution_context');accumulation=source_result.get('gradient_accumulation_steps')
 need(isinstance(execution,dict)and execution.get('loss_contract')=='public_logits'
  and type(accumulation)is int and accumulation>0
  and execution.get('loss_divisor')==execution.get('declared_window_divisor')==accumulation
  and source_result.get('backward_loss_scale')==1./accumulation,
  'Actual frozen source loss/window division must preserve its original accumulation contract')
 need(endpoints and endpoints.get('actual_source_bindings_verified')is True
  and endpoints.get('selected_profile_identity')==identity(c)
  and activations and activations.get('schema')=='REVIEWED_ORIGINAL_FROZEN_BF16_FORWARD_AUTODIFF_UNARY_V1'
  and activations.get('selected_profile_identity')==identity(c),
  'Frozen profile actual endpoint/activation children missing')
 matched=_matching_owners(owners,rules,c,PARENT_CLASSES,FAMILY,current_source_files,{tuple(c['engine']),CHAIN,LAYER,BRIDGE,ATTENTION})
 need(matched,'Actual frozen Dense parent/source member rule missing')
 need(len(c['layers'])==count and [v['index']for v in c['layers']]==list(range(count)),
  'Actual frozen layer count/order changed')
 need(projections and projections.get('schema')=='REVIEWED_SOURCE555_DENSE_BF16_PROJECTION_COMPOSITIONS_V1',
  'Frozen source projections need their actual independent original typed children')
 from .native_dense_projection_family import dense_projection_relation,CLASS
 from .native_frozen_profile_programs import ATTENTION as ATTENTION_PROGRAM,WORDS as WORDS_PROGRAM,RESIDUAL as RESIDUAL_PROGRAM
 names=[]
 for layer in c['layers']:
  need(layer['owner']==list(LAYER)and layer['batch']==b and layer['sequence']==s and layer['rows']==b*s
   and layer['hidden']==h and layer['compiled_frozen_frontend']is True and layer['numerical_contract']is None
   and layer['post_norm']is False and layer['stochastic_absent']is True
   and layer['generation']>0 and layer['idle']is True
   and all(layer[k]is True for k in('module_causal_bucket_absent','compiled_replay_absent','partial_projection_absent',
    'gated_mlp_absent','rotary_absent','logical_head_attention_absent','fused_word_transport_absent')),'Actual frozen decoder shape/selected profile/generation changed')
  block=layer['block'];fields=block.get('fields',{})
  need(block.get('type')=='tt_finetune.runtime.dense_block_observation.DenseBlockContract'
   and layer['parallel']is False and fields.get('attention_norm')=='input'and fields.get('mlp_norm')=='post'
   and fields.get('dropout_sites')==[]and fields.get('mlp_source_tree')in(['add',['input'],['attention']],['add',['attention'],['input']])
   and fields.get('output_tree')in(['add',fields.get('mlp_source_tree'),['mlp']],['add',['mlp'],fields.get('mlp_source_tree')]),
   'Actual frozen sequential source residual arrival order changed')
  ps={p['role']:p for p in layer['projections']}
  need(set(ps)=={'qkv','o','mlp_up','mlp_down'}and len(layer['projections'])==4,'Frozen source actual fused-QKV/MLP roster changed')
  fused=layer['fused_layout'];ff={}if fused is None else fused.get('fields',{})
  need(fused is not None and fused.get('type')=='tt_finetune.runtime.dense_qkv.FusedQKVLayout'
   and ff.get('query_heads')==layer['heads']and ff.get('kv_heads')==layer['kv_heads']
   and ff.get('head_dimension')==layer['dimension']
   and ff.get('ordering')in('concat_qkv','kv_grouped_qkv','partitioned_qvk')
   and type(ff.get('partitions'))is int and ff['partitions']>0
   and layer['heads']%ff['partitions']==0 and layer['kv_heads']%ff['partitions']==0
   and (ff['ordering']=='partitioned_qvk'or ff['partitions']==1),
   'Actual fused-QKV source split/join geometry changed')
  for role,p in ps.items():
   need(p['typed_checkpoint']is False,'Typed/extra-trainable projection cannot borrow frozen LoRA source rebind')
   rel=dense_projection_relation(dict(module=CLASS[0],qualname=CLASS[1],actual_dense_projection=p['metadata']))
   dims=(h,3*h)if role=='qkv'else(h,layer['intermediate'])if role=='mlp_up'else(layer['intermediate'],h)if role=='mlp_down'else(h,h)
   need((rel['inputs'],rel['outputs'])==dims and rel['tokens']==b*s and rel['role']==role,
    'Frozen projection role/source geometry changed')
   need(any(x['owner_path']==p['path']and x['projection']==rel for x in projections['projections']),
    'Frozen actual projection lacks reviewed independent child')
   pg=[x for x in(projection_programs or{}).get('operations',())if x.get('actual_projection')==rel and x.get('all_literal_and_custom_program_tables_exact')is True]
   need({x['backward']for x in pg}=={False,True},'Frozen actual projection lacks complete source forward/VJP tables')
   names.extend(p['parameter_names'])
  need(set(layer['norms'])=={'input','post'},'Actual frozen decoder affine slot roster changed')
  for slot,n in layer['norms'].items():
   if n['metadata']['owner']==['tt_finetune.runtime.dense_compiled_affine_norm','DenseCompiledAffineNorm']:
    need(any(x['actual_owner'].get('actual_compiled_affine_norm')==n['plain_child']for x in(plain_norms or{}).get('norms',())),
     'Actual frozen decoder plain affine child missing')
   else:
    need(layer['index']==0 and slot=='input'and n['metadata']['owner']==list(CONSUMER)
     and any(x['consumer']==n['metadata']and x['sequence']==s and x['batch']==b for x in c['handoffs']),
     'Distinct unrounded norm cannot inherit ordinary frozen affine child')
  need(any(x.get('family')==RESIDUAL_PROGRAM and x.get('rows')==b*s and x.get('columns')==h
   and x.get('complete_original_program_and_typed_ports_verified')is True for x in programs),
   'Actual source residual must retain the qualified fixed-add kernel/operand order')
  a=layer['attention'];need(a['bridge']==list(BRIDGE)and a['owner']==list(ATTENTION)
   and a['exact_same_observation']is True and a['pending_absent']is True
   and a['forward_calls']>=a['backward_calls']>0 and a['fixed_tile']==32,
   'Actual frozen-score bounded attention generation/owner changed')
  obs=a['observed_consumer'];need(obs.get('contract')=='actual_frozen_baddbmm_attention_consumer_v1'
   and obs['physical_tokens']==s and obs['query_heads']==layer['heads']==layer['kv_heads']==obs['kv_heads']
   and obs['logical_head_dimension']==layer['dimension']and obs['bias_dtype']==BF16
   and obs['bias_shape']==[b*layer['heads'],1,s]
   and obs['beta']==1 and obs['score_construction']=='actual_baddbmm_not_post_qk_scalar_phase',
   'Actual frozen baddbmm alpha/bias/mask consumer changed')
  ar=obs['post_score_arithmetic'];mask=obs['mask']
  need(ar.get('algorithm')=='eager'and ar.get('query_scale_operations')in((),[])and ar.get('query_scale_phases')in((),[])
   and ar.get('score_scale_operations')in((),[])and 'position'not in ar and 'probability_dropout'not in ar
   and ar.get('score_operand_dtype')==BF16 and ar.get('score_output_dtype')==BF16
   and ar.get('softmax_input_dtype')=='torch.float32'and ar.get('softmax_output_dtype')=='torch.float32'
   and ar.get('probability_dtype')==BF16,'Frozen score arithmetic/dropout/position precision changed')
  need(mask.get('kind')=='causal'and mask.get('window')is None and mask.get('table_tokens')==s
   and mask.get('score_mask_operation')=='additive'and mask.get('mask_dtype')==BF16
   and mask.get('mask_after_phase')==0 and mask.get('clamp_min')is None
   and mask.get('mask_fill')==-3.3895313892515355e38,
   'Actual frozen additive BF16 causal mask placement/fill changed')
  for name in('bias_sha256','producer_sha256'):
   value=obs.get(name)
   need(isinstance(value,str)and len(value)==64 and all(x in'0123456789abcdef'for x in value),
    'Actual frozen bias/producer identity absent')
  product=obs['static_product']
  if product is not None:
   need(product['owner']==['tt_finetune.runtime.dense_compiled_frozen_bias','FrozenFP32Product']
    and product['left_dtype']=='torch.float32'and product['right_dtype']in('torch.float32','torch.int32','torch.int64')
    and product['output_shape']==[b*layer['heads'],1,s]and product['public_sha256']==obs['bias_sha256'],
    'Actual unrounded static product must retain its FP32/source-integer operand lineage and public BF16 identity')
  from .native_frozen_profile_programs import decode_plan
  for phase,document in a['plans'].items():
   actual=decode_plan(document);geometry=actual.geometry
   need((geometry.batch_size,geometry.heads,geometry.tokens,geometry.dimension)==(b,layer['heads'],s,(layer['dimension']+31)//32*32)
    and actual.alpha==obs['alpha']and geometry.window is None and geometry.causal is True
    and geometry.mask_fill==mask['mask_fill'],
    'Actual selected frozen phase plan no longer binds the source B/H/S/D/alpha')
  need(set(a['plans'])=={'forward','row_correction','dq','dkdv'},'Frozen backward phase omitted')
  for phase,document in a['plans'].items():
   need(any(x.get('family')==ATTENTION_PROGRAM and x.get('phase')==phase and x.get('actual_plan')==document
    and x.get('complete_original_program_and_typed_ports_verified')is True for x in programs),
    'Actual frozen phase lacks full typed original CPP/CB/NoC/program binding')
  for phase,document in a['word_plans'].items():
   need(any(x.get('family')==WORDS_PROGRAM and x.get('phase')==phase and x.get('actual_plan')==document
    and x.get('complete_original_program_and_typed_ports_verified')is True for x in programs),
    'Actual frozen logical-head padding/copy program child missing')
 need(len(names)==len(set(names))and set(names)==set(c['parameter_order']),
  'Frozen Dense source parameter roster has omitted/duplicate roots')
 from .native_scheduled_optimizer_family import _lanes
 source_order,lanes=_lanes(layout)
 need(source_order==c['parameter_order']and set(source_order)==set(names)
  and len(lanes)==1 and lanes[0]['dtype']==BF16,
  'Frozen named gradients must bind the complete original typed source p/m/v layout')
 need(scheduled_optimizer is not None or legacy_optimizer is not None,
  'Actual frozen optimizer needs its independent scheduled or original8port child')
 if legacy_optimizer is not None:
  need(legacy_optimizer.get('actual_legacy_optimizer')is True
   and legacy_optimizer.get('actual_AdamWScalars_8port_join')is True
   and legacy_optimizer.get('disabled_raw_gradient_identity')is True,
   'Frozen original optimizer cannot borrow a scheduled or active-clipping scope')
 else:
  need(scheduled_optimizer.get('schema')=='REVIEWED_SOURCE_TYPED_SCHEDULED_ADAMW_COMPOSITION_V1'
   and scheduled_optimizer.get('layout_is_complete_original_typed_p_m_v')is True
   and sum(x['parameter_count']for x in scheduled_optimizer['lanes'])==len(source_order),
   'Actual frozen scheduled optimizer needs complete original typed state/publication')
 if clip_identity is not None:
  need(clip_identity.get('disabled_is_original_raw_passthrough')is True,'Frozen disabled clipping is not actual original raw identity')
 elif legacy_optimizer is None:
  need(any(x.get('relation',{}).get('state_dtype')==BF16
   and x['relation'].get('original_shape_order_and_region_bijection_verified')is True
   and x['relation'].get('complete_typed_planes_and_nonoverlap_verified')is True for x in(reductions or())),
   'Actual frozen active clipping needs independent typed reduction/order/complete physical-region child')
 # Source/native final full physical arenas, input/RNG trajectory and actual
 # CQ/resource qualifications remain outside this compositional source proof.
 return dict(schema='REVIEWED_ORIGINAL_FROZEN_SCORE_DENSE_PROFILE_V1',geometry=g,
  matched_families=matched,actual_parameter_roster_complete=True,
  actual_original_math_children_and_source_owner_joins_verified=True,
  independent_FULL_model_Resident_lifecycle_or_physical_peak_NOT_granted=True,
  separate_full_SourceNative_physical_CQ_required=True,actual_peak='UNKNOWN')

"""Fixed ordinary frozen-endpoint RMS source composition, never a backend.

The source body is the existing Dense pipeline. This reader joins its actual
selected children, precision, shared inputs, residual DAG and arrival order.
It cannot approve another Dense profile, stochastic inputs, trainable base
modules, or a model family by name. Physical/RNG/Native lifecycle gates remain.
"""
import json

from .native_owner_families import fail,identity

FAMILY='ORIGINAL_ORDINARY_FROZEN_BF16_UNSCALED_RMS_DENSE_PARENT_V1'
ENGINE=('tt_finetune.runtime.dense_training_engine','DenseTrainingEngine')
BUCKET=('tt_finetune.runtime.dense_buckets','BucketedDenseTrainingEngine')
CHAIN=('tt_finetune.runtime.dense_layer_chain','DenseLayerChain')
LAYER=('tt_finetune.runtime.dense_ordinary_layer','DenseOrdinaryLayer')
EDGES={('tt_finetune.runtime.dense_causal_edges','DenseCausalDeviceEdges'),
    ('tt_finetune.runtime.dense_causal_edges','DenseBucketedCausalDeviceEdges'),
    ('tt_finetune.runtime.dense_native_norm_causal_edges','DenseNativeNormDeviceEdges')}
CLASSES={ENGINE,BUCKET,CHAIN,LAYER,*EDGES}
SOURCES=('runtime/dense_training_engine.py','runtime/dense_buckets.py','runtime/dense_layer_chain.py',
    'runtime/dense_ordinary_layer.py','runtime/dense_unscaled_rms_block.py','runtime/dense_block_observation.py',
    'runtime/dense_source_modules.py','runtime/dense_causal_edges.py','runtime/dense_native_norm_causal_edges.py',
    'runtime/dense_input_edges.py','runtime/causal_lm.py','runtime/dense_packed_state.py',
    'runtime/native_dense_dispatch_context.py',
    'runtime/dense_typed_state.py','runtime/dense_mixed_packed_state.py')
BF16='torch.bfloat16'


def _kind(value):return type(value).__module__,type(value).__qualname__
def _key(row):return row.get('module'),row.get('qualname')
def _same(a,b):return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)
def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
def _need(value,message):
    if not value:_pending(message)


def _projection_metadata(owner):
    p=owner.projection
    names=[getattr(p,k,None)for k in('a_parameter_name','b_parameter_name','ia3_parameter_name')]
    return dict(role=p.role,path=p.path,owner=list(_kind(owner)),tokens=owner.tokens,
        inputs=p.weight_out_in.shape[1],outputs=p.weight_out_in.shape[0],
        weight_dtype=str(p.weight_out_in.dtype),storage=p.source_storage_layout,
        has_bias=p.bias is not None,parameter_names=[n for n in names if n is not None],
        full_module_selected=p.trainable_source_module is not None,
        trainable_bias=p.trainable_bias_parameter_name is not None,
        stochastic_probability=(0. if p.lora_dropout_source_module is None else p.lora_dropout_source_module.p))


def _layer_metadata(layer,projection_contexts):
    from .native_unscaled_rms_family import source_unscaled_math_metadata
    from .native_owner_families import _metadata
    from .native_dense_projection_family import dense_projection_metadata
    from .dense_source_modules import source_module_norm_owners
    from .native_dense_gated_mlp_family import dense_gated_mlp_metadata
    d=layer.descriptor;mlp=layer.gated_mlp
    groups=[getattr(layer,'projections',{})]
    if mlp is not None:groups.append(mlp.projections)
    projections=[]
    for group in groups:
        for owner in group.values():
            row=_projection_metadata(owner)
            dense=dense_projection_metadata(owner,projection_contexts.get(id(owner)))
            if dense is not None:row['actual_dense_projection']=dense
            expression=getattr(owner,'expression',None)
            if expression is not None:row['actual_expression']=_metadata(expression.provenance())
            projections.append(row)
    attention=layer.logical_head_attention
    norms={slot:source_unscaled_math_metadata(owner)for slot,owner in layer.native_norms.items()}
    return dict(layer=layer.layer.index,batch=layer.batch_size,sequence=layer.sequence_length,tokens=layer.tokens,
        descriptor=dict(hidden=d.hidden_size,intermediate=d.intermediate_size,query_heads=d.attention_heads,
            kv_heads=d.kv_heads,head_dimension=d.head_dimension,norm_kind=d.norm_kind,
            placement=d.block_norm_placement,mlp_kind=d.mlp_kind,mlp_activation=d.mlp_activation,
            gate_up_layout=d.gate_up_layout,attention_qk_norm=d.attention_qk_norm,
            attention_window=d.attention_window,rotary_dimension=d.rope.rotary_dimension,
            uses_rope=d.rope.uses_rope),
        block_class=list(_kind(layer.contract)),block=layer.contract.provenance(),
        flags=dict(post_norm=layer.post_norm,residual_dropout=bool(layer.residual_dropout),
            output_dropout=bool(layer.output_dropout),eager_attention=layer.eager_attention is not None,
            partial_words=layer.partial_words is not None,fused_layout=layer.layout is not None,
            numerical_contract=layer.numerical_contract,
            compiled_replay=getattr(layer,'compiled_replay_owner',None)is not None,
            raw_projection_backward=getattr(layer,'raw_projection_backward',None)is not None,
            source_trainable_norms=bool(source_module_norm_owners(layer)),
            compiled_frozen_frontend=layer.compiled_frozen_frontend),
        norms=norms,attention_class=None if attention is None else list(_kind(attention)),
        attention=None if attention is None else source_unscaled_math_metadata(attention,consumer=layer),
        mlp_class=None if mlp is None else list(_kind(mlp)),
        mlp_metadata_identity=None if mlp is None else identity(dense_gated_mlp_metadata(mlp)),
        mlp_projection_paths=[]if mlp is None else[p.projection.path for p in mlp.projections.values()],
        projections=projections,
        instance_method_overrides=[name for name in('forward','backward','_forward','_backward_dropout','_add')
            if name in vars(layer)])


def source_ordinary_rms_parent(executor,*,execution_context=None):
    """One actual active source composition, never a reconstructed old field."""
    e=executor.engine
    if _kind(e)not in(ENGINE,BUCKET):return None
    chain=e.chain
    if _kind(chain)!=CHAIN:return None
    from .dense_unscaled_rms_block import DenseUnscaledRMSBlockContract
    if not chain.layers or not all(_kind(layer)==LAYER and type(layer.contract)is DenseUnscaledRMSBlockContract
            for layer in chain.layers):return None
    from .native_dense_projection_family import dense_projection_contexts
    contexts=dense_projection_contexts(executor)
    actual_chains=getattr(e,'_chains',{chain.packed.shape.sequence_length:chain})
    p=chain.packed;canonical=p.canonical
    return dict(schema='ACTUAL_ORDINARY_UNSCALED_RMS_PARENT_CONTEXT_V1',origin='LIVE_SOURCE_POST_UPDATE_METADATA',
        execution_context=execution_context,engine_class=list(_kind(e)),chain_class=list(_kind(chain)),
        edge_class=list(_kind(executor.edges)),packed_ABI=p.abi_version,
        geometry=dict(batch=p.shape.batch_size,sequence=p.shape.sequence_length,layers=p.shape.layers),
        active_chain_is_actual_constructed_chain=any(value is chain for value in actual_chains.values()),
        constructed_chain_count=len(actual_chains),same_canonical_authority=p.canonical is e.packed.canonical,
        canonical_parameter_order=list(canonical.parameter_order),
        flags=dict(numerical_contract=e.numerical_contract,centered_norm_contract=e.centered_norm_contract,
            compiled_backward_recompute=e.compiled_backward_recompute,
            compiled_replay=e.compiled_replay_owner is not None,
            forward_input_lifetime=e.forward_checkpoint_lifetime is not None,
            global_edges=e.global_edges is not None,dropout_controller=e.dropout_controller is not None,
            raw_affine_profile=e.raw_affine_norm_profile is not None,four_norm_profile=e.four_norm_profile is not None,
            scaled_rms_profile=e.scaled_rms_profile is not None,shared_affine_profile=e.shared_affine_profile is not None,
            affine_gated_profile=e.affine_gated_selection is not None,
            cached_key_scalar_precision=e.cached_key_scalar_precision,
            chain_source_global_edges=chain.global_edges is not None,
            chain_forward_input_lifetime=chain.forward_checkpoint_lifetime is not None,
            unscaled_batch_selection=e.unscaled_rms_batch_selection is not None),
        layers=[_layer_metadata(layer,contexts)for layer in chain.layers],
        parameter_values_or_gradients_read=False,wrapper_bindings_ARE_NOT_physical_alias_or_completion_proof=True)


def ordinary_parent_members(executor):
    """Exact Python source binding membership; never a physical alias proof."""
    engine=executor.engine;chain=engine.chain;edges=executor.edges
    result={id(engine),id(chain),id(edges),*(id(layer)for layer in chain.layers)}
    output=getattr(edges,'output_edges',None)
    if output is not None:result.add(id(output))
    return result


def ordinary_rms_parent_selector_matches(owner,rule):
    if(rule.get('family')!=FAMILY or _key(owner)not in CLASSES or _key(rule)!=_key(owner)
            or rule.get('requires_actual_complete_reviewed_children')is not True
            or owner.get('actual_ordinary_parent_member')is not True):return False
    if _key(owner)in(ENGINE,BUCKET):
        return owner.get('role')=='training_composition'and owner.get('selector')==dict(numerical_contract=None,centered_norm_contract=None)
    if _key(owner)==LAYER:return owner.get('role')=='decoder_composition'and owner.get('selector')==dict(numerical_contract=None)
    return owner.get('actual_ordinary_parent_member')is True and owner.get('actual_expression')is None


def _report(report,schema,key):
    _need(isinstance(report,dict)and report.get('schema')==schema and report.get(key),
        'Ordinary RMS parent missing reviewed child: '+schema)
    return report[key]


def _leaf(norm,leaves,kind):
    from .native_unscaled_rms_family import unscaled_leaf_relation,RMS,ATT
    k=RMS if kind=='norm'else ATT
    row=dict(module=k[0],qualname=k[1],selector={},actual_unscaled_source_math=norm)
    if kind=='norm':row['actual_caller_graph']=norm['actual_literal_caller_graph']
    relation=unscaled_leaf_relation(row)
    _need(any(_same(r.get('relation'),relation)and r.get('matched_family')for r in leaves),
        'Ordinary RMS parent actual typed norm/GQA child was not reviewed')
    return relation


def verify_ordinary_rms_parent(owners,rules,*,context,source_result,layout,unscaled_leaves,
        dense_projections,projection_programs,single_path_projections,mlp_children,endpoints,
        scheduled_optimizer,legacy_optimizer,mixed_clip,reductions,clip_identity,current_source_files,dispatch_context):
    roots=[o for o in owners if _key(o)in(ENGINE,BUCKET)]
    if not roots:return None
    _need(len(roots)==1 and isinstance(context,dict)
        and context.get('schema')=='ACTUAL_ORDINARY_UNSCALED_RMS_PARENT_CONTEXT_V1'
        and context.get('origin')=='LIVE_SOURCE_POST_UPDATE_METADATA','Ordinary RMS parent requires actual live source context')
    classes={_key(roots[0]),CHAIN,LAYER,*[tuple(context['edge_class'])]}
    _need(all(owner.get('actual_ordinary_parent_member')is True for owner in owners
        if _key(owner)in classes),'Ordinary RMS actual parent membership metadata missing')
    matched=[]
    for kind in classes:
        candidates=[r for r in rules if(r.get('module'),r.get('qualname'))==kind and r.get('family')==FAMILY
            and r.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER']
        _need(candidates,'Ordinary RMS parent class/source composition review pending: '+'.'.join(kind))
        r=candidates[0];seals=r.get('implementation_sources',{})
        _need(set(SOURCES)<=set(seals)and all(current_source_files.get(k)==v for k,v in seals.items())
            and r.get('independent_numerical_evidence')and r.get('parameterized_source_proof')
            and r.get('Source_transport_is_independent_numerical_reference')is False,
            'Ordinary RMS parent source/body/independent child authority changed')
        matched.append(r['id'])

    dispatch=dispatch_context
    _need(isinstance(dispatch,dict)and dispatch.get('schema')=='ACTUAL_GENERIC_DENSE_DISPATCH_COMPOSITION_V1'
        and dispatch.get('origin')=='LIVE_SOURCE_SELECTED_OBJECTS_METADATA'
        and _same(dispatch.get('execution_context'),context.get('execution_context')),
        'Ordinary RMS actual selected Dense dispatch/source callable context missing')
    _need((dispatch['engine']['module'],dispatch['engine']['qualname'])==_key(roots[0])
        and(dispatch['chain']['module'],dispatch['chain']['qualname'])==CHAIN
        and dispatch.get('numerical_contract')is None and dispatch.get('compiled_replay')is None
        and dispatch.get('compiled_backward_recompute')is False,
        'Ordinary RMS actual Dense engine/chain/replay dispatch differs')
    c=context;g=c['geometry'];b,s,n=[g[k]for k in('batch','sequence','layers')]
    _need(all(type(v)is int and v>0 for v in(b,s,n))and s%32==0,'Ordinary RMS actual B/S/layer geometry changed')
    _need(c['constructed_chain_count']==1 and c['active_chain_is_actual_constructed_chain']is True
        and c['same_canonical_authority']is True and c['chain_class']==list(CHAIN),
        'Ordinary RMS parent multi-chain context/authority requires its separate complete census')
    flags=c['flags'];wanted={key:False for key in('compiled_backward_recompute','compiled_replay','forward_input_lifetime',
        'global_edges','dropout_controller','raw_affine_profile','four_norm_profile','scaled_rms_profile',
        'shared_affine_profile','affine_gated_profile','chain_source_global_edges','chain_forward_input_lifetime')}
    wanted.update(numerical_contract=None,centered_norm_contract=None,cached_key_scalar_precision=None,unscaled_batch_selection=b>1)
    _need(flags==wanted,'Ordinary RMS selected another numerical/stochastic/replay/global profile')
    e=c.get('execution_context')
    _need(isinstance(e,dict)and e.get('loss_contract')=='public_logits'and e.get('loss_divisor')==1
        and e.get('declared_window_divisor')==1 and e.get('input_requirements')==[],
        'Ordinary frozen RMS first scope requires actual plain G1 inputs and public-logit loss')
    _need(source_result.get('gradient_accumulation_steps')==1 and source_result.get('backward_loss_scale')==1.
        and source_result['execution'].get('fallback')is None,'Ordinary RMS Source loss/update/fallback contract changed')
    leaves=_report(unscaled_leaves,'REVIEWED_ORIGINAL_UNSCALED_RMS_GQA_LEAVES_V1','leaves')
    mlps=_report(mlp_children,'REVIEWED_SOURCE555_DENSE_GATED_MLP_RESIDUAL_CHILDREN_V1','mlps')
    residuals=mlp_children.get('residuals',[])
    dense=[]if dense_projections is None else _report(dense_projections,'REVIEWED_SOURCE555_DENSE_BF16_PROJECTION_COMPOSITIONS_V1','projections')
    literals=[]if projection_programs is None else projection_programs.get('operations',[])
    single=[]if single_path_projections is None else single_path_projections.get('projections',[])
    actual_names=[];layer_reports=[]
    _need(len(c['layers'])==n and [r['layer']for r in c['layers']]==list(range(n)), 'Ordinary RMS actual complete layer order changed')
    _need(len(dispatch['layers'])==n,'Ordinary RMS selected dispatch layer roster differs')
    for layer in c['layers']:
        selected=dispatch['layers'][layer['layer']]
        _need(selected['ordinal']==layer['layer']and selected['batch_size']==b
            and selected['actual_sequence_length']==s and selected['projection_rows']==b*s
            and selected['numerical_contract']is None and selected['post_norm']is False
            and selected['parallel_residual']is False and selected['partial_QKV_selected']is False
            and selected['fused_QKV_layout']is None and selected['activation']['route']=='gated_mlp_child'
            and selected['residual_dropout_present']is False and selected['projection_dropout_present']is False,
            'Ordinary RMS actual callable/norm/activation/residual selected dispatch changed')
        d=layer['descriptor'];h,i,hq,hk,dim=[d[k]for k in('hidden','intermediate','query_heads','kv_heads','head_dimension')]
        _need(layer['batch']==b and layer['sequence']==s and layer['tokens']==b*s
            and all(type(v)is int and v>0 for v in(h,i,hq,hk,dim))and h==c['layers'][0]['descriptor']['hidden']
            and d['norm_kind']=='rms_norm'and d['placement']=='sequential_pre_norm'
            and d['mlp_kind']=='swiglu'and d['mlp_activation']=='silu'and d['gate_up_layout']=='separate'
            and d['attention_qk_norm']is None and d['attention_window']is None
            and d['uses_rope']is True and d['rotary_dimension']==dim,
            'Ordinary unscaled RMS source architecture/geometry domain differs')
        _need(layer['instance_method_overrides']==[]and layer['flags']==dict(post_norm=False,residual_dropout=False,
            output_dropout=False,eager_attention=False,partial_words=False,fused_layout=False,numerical_contract=None,
            compiled_replay=False,raw_projection_backward=False,source_trainable_norms=False,compiled_frozen_frontend=False),
            'Ordinary RMS actual layer selected an unreviewed alternate caller/adjoint path')
        block=layer['block'];shared=['add',['input'],['attention']]
        _need(layer['block_class']==['tt_finetune.runtime.dense_unscaled_rms_block','DenseUnscaledRMSBlockContract']
            and block['attention_norm']=='input'and block['mlp_norm']=='post'
            and _same(block['mlp_source_tree'],shared)
            and (_same(block['output_tree'],['add',shared,['mlp']])or _same(block['output_tree'],['add',['mlp'],shared]))
            and block.get('actual_residual_cpu_adjoint_observed')is True
            and block.get('actual_shared_residual_identity_observed')is True,
            'Ordinary RMS source shared-residual DAG/input-adjoint contract changed')
        _need(set(layer['norms'])=={'input','post'},'Ordinary RMS source norm slot roster changed')
        norms=[_leaf(value,leaves,'norm')for value in layer['norms'].values()]
        _need(all(r['batch']==b and r['sequence']==s and r['hidden']==h for r in norms), 'Ordinary RMS norm reduction geometry changed')
        att=_leaf(layer['attention'],leaves,'attention')
        _need(all(att[k]==v for k,v in dict(batch=b,sequence=s,heads=hq,kv_heads=hk,dimension=dim).items()),
            'Ordinary RMS attention/projection/GQA geometry differs')
        paths=layer['mlp_projection_paths']
        _need(layer['mlp_class']==['tt_finetune.runtime.dense_gated_mlp','DenseGatedMLP']
            and layer['attention_class']in(['tt_finetune.runtime.dense_unscaled_rms_batch','DenseBatchedUnscaledRMSAttention'],
                ['tt_finetune.runtime.dense_source_math_gqa_attention','DenseSourceMathGQAAttention']),
            'Ordinary RMS actual MLP/attention wrapper class changed')
        mlp=next((row for row in mlps if row['relation']['projection_paths']==paths
            and row['relation']['parent_metadata_identity']==layer['mlp_metadata_identity']),None)
        _need(mlp is not None and mlp['relation']['tokens']==b*s and mlp['relation']['hidden']==h
            and mlp['relation']['intermediate']==i,'Ordinary RMS missing actual same-shape gated-MLP child')
        _need(any(row['relation']['tokens']==b*s and row['relation']['hidden']==h
            and _same(row['relation']['output_tree'],block['output_tree'])
            and _same(row['relation']['mlp_source_tree'],shared)
            and row['relation']['mlp_parent_metadata_identity']==mlp['relation']['parent_metadata_identity'] for row in residuals),
            'Ordinary RMS actual residual and MLP caller identity/DAG is unreviewed')
        expected={'q':(h,hq*dim),'k':(h,hk*dim),'v':(h,hk*dim),'o':(hq*dim,h),
            'gate':(h,i),'up':(h,i),'down':(i,h)}
        _need({p['role']for p in layer['projections']}==set(expected),'Ordinary RMS complete projection-role roster changed')
        for p in layer['projections']:
            _need((p['inputs'],p['outputs'])==expected[p['role']]and p['tokens']==b*s
                and p['weight_dtype']==BF16 and p['storage']=='out_in'and not p['full_module_selected']
                and not p['trainable_bias']and p['stochastic_probability']==0.,
                'Ordinary RMS projection source dtype/shape/module/stochastic domain differs')
            actual_names.extend(p['parameter_names'])
            if p['owner']==['tt_finetune.runtime.dense_projection','DenseProjectionOwner']:
                from .native_dense_projection_family import dense_projection_relation
                row=dict(module=p['owner'][0],qualname=p['owner'][1],actual_dense_projection=p['actual_dense_projection'])
                relation=dense_projection_relation(row)
                _need(any(_same(child.get('projection'),relation)and child.get('matched_families')for child in dense),
                    'Ordinary RMS actual dense projection child is unreviewed')
                accumulated=p['role']in('k','q','gate')
                candidates=[v for v in literals if _same(v.get('actual_projection'),relation)
                    and v.get('all_literal_and_custom_program_tables_exact')is True]
                _need(any(v.get('backward')is False for v in candidates)
                    and any(v.get('backward')is True and v.get('ordered_accumulation')is accumulated
                        and v.get('actual_input_gradient_order')==['base','adapter']for v in candidates),
                    'Ordinary RMS actual full projection programs/input-arrival order missing')
                group=relation['actual_source_group'];roles=('q','k','v')if p['role']in('q','k','v')else('gate','up')if p['role']in('gate','up')else(p['role'],)
                _need(group['batch_size']==b and group['actual_sequence_length']==s
                    and [member['role']for member in group['source_lhs_members']]==list(roles)
                    and all(member['path']==next(x['path']for x in layer['projections']if x['role']==member['role'])
                        for member in group['source_lhs_members']),
                    'Ordinary RMS shared-LHS binding is not its original complete source peer group')
            elif p['owner']==['tt_finetune.runtime.dense_single_path_projection','DenseSinglePathProjection']:
                from .native_ia3_projection_family import frozen_expression_relation,ia3_expression_relation
                graph=p['actual_expression']
                relation=(ia3_expression_relation if any(r['name']=='ia3'for r in graph['roots'])else frozen_expression_relation)(graph)
                _need(any(_same(child.get('relation'),relation)and child.get('matched_families')for child in single),
                    'Ordinary RMS frozen/IA3 exact source projection child is unreviewed')
            else:_pending('Ordinary RMS first parent scope needs a separate selected projection-family join')
        layer_reports.append(dict(layer=layer['layer'],norms=norms,attention=att,mlp_parent=mlp['relation']['parent_metadata_identity']))
    _need(isinstance(endpoints,dict)and endpoints.get('schema')=='REVIEWED_FROZEN_BF16_DENSE_CAUSAL_ENDPOINT_COMPOSITION_V1'
        and endpoints.get('exact_existing_causal_head_loss_source_spelling_and_typed_children_verified')is True
        and endpoints.get('loss_divisor')==1,'Ordinary RMS frozen input/finalnorm/head/loss child relation missing')
    output=endpoints['output'];h=c['layers'][0]['descriptor']['hidden']
    architecture=source_result.get('architecture',{}).get('architecture',{})
    _need(architecture.get('hidden_size')==h and architecture.get('layer_count')==n
        and architecture.get('vocabulary_size')==output['vocabulary']
        and source_result.get('batch_size')==b,'Ordinary RMS actual checkpoint architecture/endpoint/geometry changed')
    _need(output['hidden']==h and any(r['batch']==b and r['sequence']==s and r['hidden']==h for r in endpoints['inputs'])
        and any(r['batch']==b and r['sequence']==s and r['hidden']==h and r['epsilon']==output['epsilon']
            for r in output.get('actual_final_norm_domains',[])),'Ordinary RMS endpoint and decoder/norm geometry differ')
    from .native_scheduled_optimizer_family import _lanes
    source_order,lanes=_lanes(layout)
    _need(len(actual_names)==len(set(actual_names))and set(actual_names)==set(source_order)==set(c['canonical_parameter_order']),
        'Ordinary RMS source named gradients/typed optimizer parameters are incomplete or duplicated')
    if scheduled_optimizer is not None:
        _need(scheduled_optimizer.get('schema')=='REVIEWED_SOURCE_TYPED_SCHEDULED_ADAMW_COMPOSITION_V1'
            and scheduled_optimizer.get('layout_is_complete_original_typed_p_m_v')is True
            and sum(r['parameter_count']for r in scheduled_optimizer['lanes'])==len(source_order),
            'Ordinary RMS actual typed scheduled optimizer child missing')
        if mixed_clip is not None:
            from .native_ordinal_engine_family import _actual_mixed_clip_scope
            clip=_actual_mixed_clip_scope(mixed_clip,reductions,scheduled_optimizer['lanes'])
        elif clip_identity is not None:
            _need(clip_identity.get('disabled_is_original_raw_passthrough')is True,'Ordinary RMS original raw gradient identity missing')
            clip=clip_identity
        else:
            _need(len(lanes)==1 and any(row.get('relation',{}).get('state_dtype')==lanes[0]['dtype']
                and row['relation'].get('original_shape_order_and_region_bijection_verified')is True
                and row['relation'].get('complete_typed_planes_and_nonoverlap_verified')is True
                for row in reductions),'Ordinary RMS actual source-ordered typed clipping reduction child missing')
            clip=reductions
    else:
        _need(isinstance(legacy_optimizer,dict)and legacy_optimizer.get('schema')=='REVIEWED_SOURCE555_PACKED_ADAMW_RAW_IDENTITY_COMPOSITION_V1'
            and legacy_optimizer.get('original_program_table_verified')is True
            and legacy_optimizer.get('disabled_raw_gradient_identity')is True,'Ordinary RMS original eight-port AdamW child missing')
        clip=legacy_optimizer
    return dict(schema='REVIEWED_ORDINARY_FROZEN_BF16_UNSCALED_RMS_DENSE_PARENT_V1',matched_families=matched,
        geometry=g,layers=layer_reports,complete_source_parameter_count=len(source_order),actual_clip_scope=clip,
        all_actual_child_numerical_relations_required=True,Source_transport_is_independent_OriginalTT_reference=False,
        required_actual_Source_Native_signed_state_loss_padding_RNG_capacity_CQ_and_lifecycle_gates=True,
        ongoing_unrestricted_training_or_zero_HOST_input_preparation_claimed=False,
        other_Dense_profiles_stochastic_trainable_modules_or_multiple_buckets_granted=False,
        physical_peak='UNKNOWN',production_or_FULL_acceptance=False)

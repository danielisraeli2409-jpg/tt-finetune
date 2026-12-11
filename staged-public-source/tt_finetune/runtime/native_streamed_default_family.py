"""Fixed Source555/556 parent composition over separately reviewed children.

This is a metadata reader, never a numerical owner or device scheduler. The
actual original image, evolving signed state/losses, input RNG, allocator and
completion/lifetime gates remain mandatory. A short diagnostic is no FULL gate.
"""
from dataclasses import asdict
import json
import math
import os

from .native_owner_families import fail
from .native_streamed_projection_family import CLASS as LAYER,streamed_projection_relation,_shape
from .streamed_compiled_replay import CONTRACT,HEAD_RMS_CONTRACT,original_contract_norms

FAMILY='ORIGINAL_SOURCE555_STREAMED_DEFAULT_PARENT_COMPOSITION_V1'
ENGINE=('tt_finetune.runtime.streamed_training_engine','StreamedTrainingEngine')
BUCKETED=('tt_finetune.runtime.streamed_buckets','BucketedStreamedTrainingEngine')
REPLAY=('tt_finetune.runtime.streamed_compiled_replay','StreamedCompiledReplay')
ATTENTION=('tt_finetune.runtime.streamed_compiled_replay','StreamedCompiledAttention')
TWOAXIS=('tt_finetune.runtime.streamed_two_axis_compiled_attention','StreamedTwoAxisCompiledAttention')
PACKED_UPDATE=('tt_finetune.runtime.resident_engine','PackedUpdateEngine')
EDGES=('tt_finetune.runtime.causal_lm','CausalLMDeviceEdges')
CLASSES={ENGINE,BUCKETED,REPLAY,ATTENTION,TWOAXIS,EDGES}
CONTRACTS=(CONTRACT,HEAD_RMS_CONTRACT)
BF16='torch.bfloat16'
CHILD_MODULES=('tt_finetune.kernels.tt_lang_rmsnorm_forward','tt_finetune.kernels.tt_lang_rmsnorm_backward',
    'tt_finetune.kernels.tt_lang_swiglu','tt_finetune.kernels.tt_lang_exact_residual_add')
RMS_FLAGS=('EPOCH_RESET','DST_FULL_SYNC','REDUCE_UNINIT','CLEAR_DEST','ACCURATE_REDUCE','PRE_REDUCE_UNINIT','ZEROACC_ALL')


def _key(row):return row.get('module'),row.get('qualname')
def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
def _same(a,b):return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
def _tensor_meta(value):
    return None if value is None else dict(shape=list(value.shape),dtype=str(value.dtype),requires_grad=value.requires_grad)


def source_default_streamed_context(executor,*,execution_context=None):
    """Actual post-update selectors/operand metadata; no tensor bytes/ops.

    Wrapper identity records only the selected Python binding, never physical
    aliasing or device completion. Late environment is observed in-process;
    /proc startup environment cannot substitute for this observation.
    """
    e=executor.engine
    if(type(e).__module__,type(e).__qualname__)not in(ENGINE,BUCKETED):return None
    chain=e.chain;replay=getattr(e,'_streamed_compiled_replay_owner',None);edges=executor.edges
    if(type(edges).__module__,type(edges).__qualname__)!=EDGES:return None
    optimizer=e.optimizer_state
    return dict(schema='ACTUAL_SOURCE_DEFAULT_STREAMED_POST_UPDATE_CONTEXT_V1',
        origin='LIVE_SOURCE_POST_UPDATE_METADATA',execution_context=execution_context,
        actual_chain_class=type(chain).__module__+'.'+type(chain).__qualname__,
        actual_chain_geometry=asdict(chain.packed.shape),packed_ABI=chain.packed.abi_version,
        selected_engine_chain_replay_wrapper_binding=(replay is not None and replay.chain is chain
            and replay._engine_ref()is e and e._streamed_compiled_replay_owner is replay),
        wrapper_binding_IS_NOT_physical_alias_or_completion_proof=True,
        activation_dtype=str(e.activation_dtype),optimizer_dtype=str(optimizer.dtype)if hasattr(optimizer,'dtype')else None,
        optimizer_shape=list(optimizer.shape)if hasattr(optimizer,'shape')else None,compiled_backward_recompute=e.compiled_backward_recompute,
        actual_norm_derivative_roles=sorted(chain.tensor_power_norms),
        compact_attention_context_bound=bool(getattr(e,'_native_compact_inputs_bound',False)),
        private_loss_binding_selected=(getattr(e,'public_bf16_nll_binding',None)is not None
            or getattr(edges,'_public_bf16_nll_binding',None)is not None),
        coupled_head_selected=any(getattr(edges,name,None)is not None for name in('_coupled_norm_head_logits','_select_coupled_norm_head')),
        diagnostic_norm=os.environ.get('TT_FINETUNE_DIAGNOSTIC_COMPILED_NORM'),
        diagnostic_head_fence=os.environ.get('TT_FINETUNE_DIAGNOSTIC_HEAD_FENCE')=='1',
        compiled_attention_memory_policy=os.environ.get('TT_FINETUNE_STREAMED_COMPILED_ATTENTION_MEMORY_POLICY','legacy'),
        actual_RMS_experimental_flags={name:os.environ.get('TT_FINETUNE_RMS_'+name)=='1'for name in RMS_FLAGS},
        input_output=dict(roots={name:_tensor_meta(getattr(edges,name))for name in(
            'embedding_weight','lm_head_weight','lm_head_weight_t','final_norm_weight')},
            final_norm_kind=edges.final_norm_kind,final_norm_bias=_tensor_meta(edges.final_norm_bias),
            final_norm_epsilon=edges.final_norm_epsilon,ignored_index=edges.ignored_index),
        layer_bindings=[dict(layer=layer.state.layer,position_mode=layer.position_mode,
            actual_attention_class=type(layer.compiled_attention).__module__+'.'+type(layer.compiled_attention).__qualname__,
            cosine=_tensor_meta(layer.cosine),sine=_tensor_meta(layer.sine))for layer in chain.layers],
        no_tensor_values_gradients_masks_or_parameter_copies_read=True)


def streamed_default_selector_matches(owner,rule):
    kind=_key(owner);s=owner.get('selector',{})
    if(rule.get('family')!=FAMILY or kind not in CLASSES
            or rule.get('requires_actual_child_composition_and_late_source_context')is not True
            or owner.get('actual_expression')is not None or owner.get('actual_caller_graph')is not None):return False
    if kind in(ENGINE,BUCKETED):
        return owner.get('role')=='training_composition'and s in[
            dict(numerical_contract=c,centered_norm_contract=None)for c in CONTRACTS]
    if kind==REPLAY:
        return owner.get('role')=='training_replay'and s in[
            dict(contract=c,layerwise_local_replay=False,compact_reported_forward=False)for c in CONTRACTS]
    return s=={}and owner.get('role')==('compiled_attention'if kind in(ATTENTION,TWOAXIS)else'input_output_composition')


def _require(report,schema,key):
    if not isinstance(report,dict)or report.get('schema')!=schema or not report.get(key):
        _pending('Default source parent lacks actual reviewed child relation: '+schema)
    return report[key]


def _check_context(context,p,contract,architecture,layout):
    if (not isinstance(context,dict)or context.get('schema')!='ACTUAL_SOURCE_DEFAULT_STREAMED_POST_UPDATE_CONTEXT_V1'
            or context.get('origin')!='LIVE_SOURCE_POST_UPDATE_METADATA'):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual late Source default selectors/edge operands missing; startup ENV is insufficient')
    c=context.get('execution_context')
    if (not isinstance(c,dict)or type(c.get('loss_divisor'))is not int or c['loss_divisor']!=1
            or type(c.get('declared_window_divisor'))is not int or c['declared_window_divisor']!=1
            or c.get('loss_contract')!='public_logits'
            or not isinstance(c.get('input_requirements'),list)
            or not set(c['input_requirements'])<={'dynamic_position_ids_v1','physical_geometry_variants_v1'}):
        _pending('Default Source555 loss-divisor/input-mask domain changed')
    if (context.get('actual_chain_class')!='tt_finetune.runtime.streamed_layer_chain.StreamedLayerChain'
            or not _same(context.get('actual_chain_geometry'),json.loads(json.dumps(asdict(p))))):
        raise ValueError('Actual default selected-chain shape/constructor changed')
    if (context.get('packed_ABI')!='streamed_v2'or context.get('activation_dtype')!=BF16
            or context.get('optimizer_dtype')!=BF16 or context.get('optimizer_shape')!=layout['physical_optimizer_shape']
            or context.get('selected_engine_chain_replay_wrapper_binding')is not True
            or context.get('compiled_backward_recompute')is not True
            or context.get('actual_norm_derivative_roles')!=sorted(original_contract_norms(contract))
            or context.get('compact_attention_context_bound')is not False
            or context.get('private_loss_binding_selected')is not False or context.get('coupled_head_selected')is not False
            or context.get('diagnostic_norm')is not None or context.get('diagnostic_head_fence')is not False
            or context.get('actual_RMS_experimental_flags')!={name:False for name in RMS_FLAGS}):
        _pending('Default Source numerical caller/precision/loss/replay/experimental selection changed')
    edge=context['input_output'];v=architecture['vocabulary_size'];h=p.hidden_features
    wanted={'embedding_weight':[v,h],'lm_head_weight':[v,h],'lm_head_weight_t':[h,v],'final_norm_weight':[h]}
    if (edge.get('roots')!={name:dict(shape=shape,dtype=BF16,requires_grad=False)for name,shape in wanted.items()}
            or edge.get('final_norm_kind')!='rms_norm'or edge.get('final_norm_bias')is not None
            or type(edge.get('final_norm_epsilon'))not in(int,float)or not math.isfinite(edge['final_norm_epsilon'])
            or edge['final_norm_epsilon']<=0 or type(edge.get('ignored_index'))is not int):
        raise ValueError('Actual frozen embedding/final RMS/head operand domain changed')
    bindings=context.get('layer_bindings',[])
    if len(bindings)!=p.layers or [b['layer']for b in bindings]!=list(range(p.layers)):
        raise ValueError('Actual default layer/attention parent roster differs')
    for i,b in enumerate(bindings):
        if b.get('actual_attention_class')not in('.'.join(ATTENTION),'.'.join(TWOAXIS))or b.get('position_mode')!=p.position_mode(i):
            _pending('Default parent requires its actual original B1 causal split-root attention child')
        if b['position_mode']=='none':
            if b['cosine']is not None or b['sine']is not None:raise ValueError('NoPE cannot hide synthetic RoPE operands')
        else:
            if (b['cosine']!=b['sine']or b['cosine']['dtype']!=BF16 or b['cosine']['requires_grad']is not False
                    or b['cosine']['shape']not in([p.sequence_length,p.head_dim],[1,p.sequence_length,p.head_dim])):
                raise ValueError('Actual full-width split-half BF16 RoPE operands differ')
    return dict(loss_divisor=1,loss_contract='public_logits',frozen_endpoint_shapes= wanted,
        final_norm_epsilon=edge['final_norm_epsilon'],ignored_index=edge['ignored_index'],
        actual_late_caller_selectors_and_operand_metadata_verified=True)


def _attention_parent_relations(attention,profile,p):
    typed=profile.get('attention_owners')
    if any(_key(row)==TWOAXIS for row in attention):
        if not isinstance(typed,list)or len(typed)!=p.layers:
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual typed two-axis attention instance profiles missing')
    result=[]
    for index,row in enumerate(attention):
        if _key(row)==ATTENTION:
            result.append(dict(layer=index,kind='legacy_full_probability_source555_AST_scope'))
            continue
        owner=typed[index]
        expected=dict(contract='original_streamed_split_root_two_axis_compact_replay_candidate_v1',
            owner_class='.'.join(TWOAXIS),attention_tile=[32,32],full_probability_bytes=0,full_mask_bytes=0,
            saved_replay='FP32_qs_ks_BF16_original_K_V_FP32_maximum_inverse_and_linear_position',
            BF16_expand_before_FP32_root=True,distinct_compact_FP32_dQ_key=True,
            BF16_per_head_root_terminal_before_one_pack_GQA=True,
            reported_primal='unchanged_SDK_compiled_split_root_scale',
            rematerialized_primal='FP32_probability_times_BF16_value_then_terminal_BF16')
        if any(owner.get(k)!=v for k,v in expected.items()):
            raise ValueError('Actual source two-axis precision/root/GQA/mask contract changed')
        from types import SimpleNamespace
        from .dense_two_axis_eager_attention import TwoAxisEagerPlan
        from ..kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,PHASES
        from ..kernels.tt_lang_two_axis_output_schedule import output_scheduled_plan
        from .streamed_two_axis_compiled_attention import StreamedTwoAxisCompiledAttention
        geometry=TwoAxisEagerPlan(1,p.query_heads,p.sequence_length,p.head_dim)
        plans=SimpleNamespace(forward_plan=output_scheduled_plan(FP32ProbabilityForwardPlan(geometry,'additive')),
            backward_plans={phase:output_scheduled_plan(FP32ProbabilityBackwardPlan(geometry,phase,'additive'))for phase in PHASES})
        expected_schedule=StreamedTwoAxisCompiledAttention._output_row_schedule_provenance(plans)
        submission=owner.get('backward_submission',{})
        if(not _same(owner.get('output_row_scheduling'),expected_schedule)
                or submission.get('contract')!='unchanged_split_root_three_phase_backward_sequence_v1'
                or submission.get('physical_programs')!=3 or submission.get('public_custom_calls')!=1
                or submission.get('compact_program_local_tensor_tables')is not True
                or submission.get('literal_CPP_CB_and_ordered_FP32_phases_unchanged')is not True
                or submission.get('explicit_linear_correction_no_private_tensors')is not True):
            raise ValueError('Actual source two-axis complete-row/phase/CB constructor metadata differs')
        result.append(dict(layer=index,kind='source553_555_original_two_axis_complete_output_rows',
            actual_plan_geometry_and_complete_row_metadata_verified=True,
            numerical_source_files_and_SDK_identity_still_separately_required=True))
    return result


def _require_actual_child_geometry(children,p):
    """Join fixed verified child programs to THIS actual source parent shape."""
    chunk=lambda count,size:[min(size,count-start)for start in range(0,count,size)]
    norm_specs={(rows,p.hidden_features,p.rmsnorm_epsilon)for rows in chunk(p.batch_size*p.sequence_length,110*32)}
    if p.qk_norm_epsilons is not None:
        for heads,epsilon in zip((p.query_heads,p.kv_heads),p.qk_norm_epsilons,strict=True):
            norm_specs.update((rows,p.head_dim,epsilon)for rows in chunk(p.batch_size*p.sequence_length*heads,110*32))
    sw_chunk=(110*32//(p.intermediate_features//32))*32
    if sw_chunk<32:raise ValueError('Actual source bounded SwiGLU row chunk does not fit')
    sw_rows=set(chunk(p.batch_size*p.sequence_length,sw_chunk))
    grouped={module:[row['constructor_parameters']for row in children if row['source_module']==module]for module in CHILD_MODULES}
    fw=grouped[CHILD_MODULES[0]];bw=grouped[CHILD_MODULES[1]]
    for rows,width,epsilon in norm_specs:
        for stage in('ttnn_fused_final','backward_rstd_expanded_fp32'):
            if not any(c.get('sequence_length')==rows and c.get('hidden_size')==width
                    and c.get('epsilon')==epsilon and c.get('stage')==stage for c in fw):
                _pending('Actual parent RMS forward/rstd shape/epsilon/stage lacks its reviewed child')
        if not any(c.get('sequence_length')==rows and c.get('hidden_size')==width
                and c.get('stage')=='final'and c.get('compact_l1')is True
                and c.get('tensor_power_derivative')is True
                and c.get('output_columns',width)in(None,width)and c.get('output_column_offset',0)==0 for c in bw):
            _pending('Actual parent RMS source tensor-power VJP geometry lacks its reviewed child')
    sw=grouped[CHILD_MODULES[2]]
    for rows in sw_rows:
        candidates=[c for c in sw if c.get('tokens')==rows and c.get('intermediate_features')==p.intermediate_features]
        if not any(c.get('diagnostic_stage')=='full_builtin'and c.get('fp32_dest_acc_en')is False
                and c.get('packed_gate_up_arena')is False for c in candidates):
            _pending('Actual parent SwiGLU reported forward lacks the fixed same-geometry child')
        if not any(c.get('diagnostic_stage')=='dgate'and c.get('math_approx_mode')is False
                and c.get('preserve_fp32_unpack')is True and c.get('exact_bf16_multiply')is True for c in candidates):
            _pending('Actual parent paired SwiGLU VJP lacks its fixed same-geometry child')
    if not any(c.get('rows')==p.batch_size*p.sequence_length and c.get('columns')==p.hidden_features
            and c.get('owner_aligned')is False for c in grouped[CHILD_MODULES[3]]):
        _pending('Actual parent residual join lacks its original same-geometry child')
    return dict(norm_chunk_shapes=[list(v)for v in sorted(norm_specs)],swiglu_chunk_rows=sorted(sw_rows),
        residual_shape=[p.batch_size*p.sequence_length,p.hidden_features],
        unrelated_child_geometry_cannot_satisfy_the_parent=True)


def verify_source555_default_composition(owners,rules,*,source_result,layout,context,
        projections,projection_programs,numerical_children,optimizers,reductions,clip_identity,current_source_files,legacy_optimizer=None):
    engine=[r for r in owners if _key(r)in(ENGINE,BUCKETED)]
    if not engine:return None
    replay=[r for r in owners if _key(r)==REPLAY];edges=[r for r in owners if _key(r)==EDGES]
    layers=[r for r in owners if _key(r)==LAYER];attention=[r for r in owners if _key(r)in(ATTENTION,TWOAXIS)]
    if len(engine)!=1 or len(replay)!=1 or len(edges)!=1 or not layers or len(attention)!=len(layers):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Default Source engine/replay/edges/layer/attention child roster incomplete')
    matched=[]
    for owner in(*engine,*replay,*edges,*attention):
        matches=[r for r in rules if r.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            and(r.get('module'),r.get('qualname'))==_key(owner)and streamed_default_selector_matches(owner,r)]
        if not matches:_pending('Default Source555/556 parent needs fixed source composition review')
        r=matches[0];seals=r.get('implementation_sources',{})
        if (not seals or not r.get('independent_numerical_evidence')or not r.get('parameterized_source_proof')
                or r.get('Source_transport_is_independent_numerical_reference')is not False
                or any(current_source_files.get(k)!=v for k,v in seals.items())
                or any(seals.get(b['source'])!=b['source_sha256']for b in owner['implementation_mro'])):
            _pending('Default parent numerical/dependency source or independent authority changed')
        matched.append(r['id'])
    p,_,contract=_shape(layers[0]);arch=source_result['architecture']['architecture']
    if (p.batch_size!=1 or p.norm_kind!='rms_norm'or p.rotary_dimension not in(None,p.head_dim)
            or engine[0]['selector']['numerical_contract']!=contract or replay[0]['selector']['contract']!=contract
            or len(layers)!=p.layers or layout.get('state_dtype')!=BF16 or'source_typed_optimizer_lanes'in layout
            or source_result['execution'].get('fallback')is not None
            or source_result.get('gradient_accumulation_steps')!=1 or source_result.get('backward_loss_scale')!=1.0
            or type(source_result.get('global_steps'))is not int or source_result['global_steps']<1):
        _pending('Actual default source geometry, homogeneous BF16 state or original G1 loss/replay domain changed')
    # B1 is this actual child implementation's literal [1,H,S,D] ABI, not a
    # model-size or arbitrary benchmark geometry limit. B>1 has another owner.
    if (arch.get('norm_kind')!='rms_norm'or arch.get('mlp_kind')not in('swiglu','gated')
            or arch.get('mlp_activation')not in('silu','swiglu')or arch.get('qkv_projection_layout')!='separate'
            or arch.get('block_norm_placement')!='sequential_pre_norm'or arch.get('gate_up_layout')!='separate'
            or arch.get('norm_epsilon')!=p.rmsnorm_epsilon
            or arch.get('attention_qk_norm')!=('rms_norm'if p.qk_norm_epsilons is not None else None)
            or any(arch.get('biases',{}).get(role)is not p.has_bias for role in('query','key','value'))
            or any(arch.get('biases',{}).get(role)is not False for role in('output','mlp_input','mlp_output'))
            or arch.get('decoder_only')is not True or arch.get('causal')is not True
            or arch.get('attention_window')is not None or arch.get('dtype')!='bfloat16'
            or any(arch.get(k)!=v for k,v in dict(hidden_size=p.hidden_features,intermediate_size=p.intermediate_features,
                layer_count=p.layers,attention_heads=p.query_heads,kv_heads=p.kv_heads,head_dimension=p.head_dim).items())):
        raise ValueError('Actual default original sequential RMS/GQA/SwiGLU architectural composition differs')
    late=_check_context(context,p,contract,arch,layout)
    actual_replay=source_result['execution'].get('streamed_compiled_replay',{})
    if (actual_replay.get('contract')!=contract or actual_replay.get('CPU_activation_roundtrip')is not False
            or actual_replay.get('SDK_backward_used')is not False or actual_replay.get('BF16_repeat_before_widen')is not True
            or actual_replay.get('BF16_per_head_before_GQA_sum')is not True
            or actual_replay.get('reporting_and_replay_DPS_banks_distinct')is not True
            or any(type(actual_replay.get(k))is not int or actual_replay[k]<1
                for k in('sdk_forward_calls','replay_forward_calls','replay_backward_calls'))):
        raise ValueError('Actual original reported-forward/replay/attention precision contract changed')
    attention_relations=_attention_parent_relations(attention,actual_replay,p)
    prows=_require(projections,'REVIEWED_ORIGINAL_STREAMED_NO_DROPOUT_PROJECTION_COMPOSITION_V1','owners')
    programs=_require(projection_programs,'REVIEWED_SOURCE555_NO_DROPOUT_LITERAL_PROJECTION_COMPOSITIONS_V1','operations')
    children=_require(numerical_children,'REVIEWED_SOURCE555_NUMERICAL_CHILD_COMPOSITIONS_V1','operations')
    if len(prows)!=len(layers):_pending('Default parent omitted actual per-layer projection relation')
    for index,layer in enumerate(layers):
        selected,active,selected_contract=_shape(layer)
        if selected!=p or tuple(active)!=p.roles_for_layer(index)or selected_contract!=contract:
            raise ValueError('Default source layers do not share their actual packed geometry and role order')
        relation=streamed_projection_relation(layer)
        if not any(row.get('relation')==relation and row.get('matched_families')for row in prows):
            _pending('Default source layer projection context was not independently reviewed')
        for projection in relation['projections']:
            keys=('tokens','inputs','outputs','logical_rank','physical_rank','source_scale','active','has_bias',
                'rank_k_tiles_per_phase','base_reduction_reference_width')
            matches=[op for op in programs if op.get('all_literal_and_custom_program_tables_exact')is True
                and op.get('actual_Source555_factory_and_typed_context_joined')is True
                and all(op.get('actual_projection',{}).get(k)==projection.get(k)for k in keys)]
            if not any(op.get('backward')is False for op in matches)or(projection['active']and not any(op.get('backward')is True for op in matches)):
                _pending('Actual source projection contraction/epilogue/VJP child program missing')
        frozen=layer['actual_state_operand_metadata']['frozen']
        for name,width in(('input_gamma',p.hidden_features),('post_gamma',p.hidden_features),
                *( (('q_gamma',p.head_dim),('k_gamma',p.head_dim))if p.qk_norm_epsilons is not None else())):
            if frozen.get(name)!=dict(shape=[32,width],dtype=BF16):raise ValueError('Default decoder RMS affine operand changed')
    for module in CHILD_MODULES:
        rows=[row for row in children if row.get('source_module')==module]
        if not rows or any(row.get('full_actual_source_factory_tables_and_typed_ports_verified')is not True
                or row.get('source_census_classification')not in('used_operations','unused_construction_observations')
                or not row.get('actual_operation_id')or not isinstance(row.get('constructor_parameters'),dict)for row in rows):
            _pending('Default source parent lacks full independently reviewed numerical child: '+module)
    child_geometry=_require_actual_child_geometry(children,p)
    packed_updates=[r for r in owners if _key(r)==PACKED_UPDATE and r.get('role')=='optimizer']
    active_original_clip=False
    if packed_updates:
        from .native_original_packed_clip_family import ACTIVE_SCHEMA,require_active_original_parent_clip
        active_original_clip=isinstance(legacy_optimizer,dict)and legacy_optimizer.get('schema')==ACTIVE_SCHEMA
        if active_original_clip:
            if len(packed_updates)!=1 or packed_updates[0].get('selector')!=dict(source_typed_state_policy=None):
                raise ValueError('Default active original packed owner roster changed')
            require_active_original_parent_clip(legacy_optimizer,source_result)
        elif(len(packed_updates)!=1 or packed_updates[0].get('selector')!=dict(source_typed_state_policy=None)
                or not isinstance(legacy_optimizer,dict)
                or legacy_optimizer.get('schema')!='REVIEWED_SOURCE555_PACKED_ADAMW_RAW_IDENTITY_COMPOSITION_V1'
                or legacy_optimizer.get('actual_legacy_optimizer')is not True
                or legacy_optimizer.get('actual_AdamWScalars_8port_join')is not True
                or legacy_optimizer.get('disabled_raw_gradient_identity')is not True
                or legacy_optimizer.get('original_program_table_verified')is not True
                or legacy_optimizer.get('separate_full_SourceNative_physical_CQ_required')is not True):
            _pending('Actual original PackedUpdate/AdamWScalars/raw-identity program lacks fixed legacy authority')
        optimizer_kind=('original_legacy_AdamWScalars_8port_with_reviewed_active_clip'if active_original_clip
                        else'original_legacy_AdamWScalars_8port')
        lanes=None
    else:
        lanes=_require(optimizers,'REVIEWED_SOURCE_TYPED_SCHEDULED_ADAMW_COMPOSITION_V1','lanes')
        if(len(lanes)!=1 or lanes[0]['dtype']!=BF16 or optimizers.get('layout_is_complete_original_typed_p_m_v')is not True
                or optimizers.get('original_scalar_contract')!=dict(step_dtype='torch.float32',step_shape=[],
                    learning_rate_dtype='torch.float32',learning_rate_field_shape=[32,32],original_group_multiply_then_1x1_slice=True)):
            _pending('Default source sole homogeneous optimizer/LR/clock child changed')
        optimizer_kind='reviewed_source_typed_scheduled_scalar_inputs'
    expected_parameters={}
    for index in range(p.layers):
        for projection in streamed_projection_relation(layers[index])['projections']:
            if projection['active']:
                expected_parameters[(index,projection['role']+'_a')]=[p.logical_rank,projection['inputs']]
                expected_parameters[(index,projection['role']+'_b')]=[projection['outputs'],p.logical_rank]
    actual_parameters={}
    for region in layout['regions']:
        if region['parameter_name']is None:continue
        key=region['layer'],region['short_name']
        if key in actual_parameters:raise ValueError('Default parameter role is duplicated')
        actual_parameters[key]=region.get('parameter_shape',region['logical_shape'])
    if actual_parameters!=expected_parameters or(lanes is not None and lanes[0].get('parameter_count')!=len(expected_parameters)):
        raise ValueError('Actual sole typed optimizer omits/adds/reshapes source-selected LoRA parameters')
    if packed_updates and active_original_clip:
        require_active_original_parent_clip(legacy_optimizer,source_result)
    elif packed_updates:
        selected_clip=source_result['execution'].get('selected_gradient_processing',{})
        if(selected_clip.get('mode')!='disabled_raw_passthrough'or selected_clip.get('maximum')is not None
                or selected_clip.get('clipping_programs')!=0):
            _pending('Actual legacy clipping must use its separately reviewed disabled raw identity')
    else:
        clip=[r for r in owners if r.get('role')=='gradient_processing']
        if len(clip)!=1:raise ValueError('Default source requires its sole actual gradient owner')
        if clip[0].get('actual_clipping_maximum')is None:
            if (not isinstance(clip_identity,dict)or clip_identity.get('schema')!='REVIEWED_SOURCE_TYPED_DISABLED_CLIP_IDENTITY_V1'
                    or clip_identity.get('disabled_is_original_raw_passthrough')is not True
                    or clip_identity.get('original_gradient_tensor_identity_preserved')is not True):
                _pending('Default disabled clipping needs actual reviewed raw identity')
        elif not any(row.get('relation',{}).get('state_dtype')==BF16
                and row['relation'].get('original_shape_order_and_region_bijection_verified')is True
                and row['relation'].get('complete_typed_planes_and_nonoverlap_verified')is True for row in reductions):
            _pending('Default active clipping needs its actual source-ordered typed reduction relation')
    return dict(schema='REVIEWED_SOURCE555_DEFAULT_STREAMED_PARENT_COMPOSITION_V1',families=matched,
        actual_layers=p.layers,actual_geometry=dict(batch=p.batch_size,sequence=p.sequence_length,
            hidden=p.hidden_features,query_heads=p.query_heads,kv_heads=p.kv_heads,head_dimension=p.head_dim),
        actual_late_source_context=late,actual_attention_parent_relations=attention_relations,actual_optimizer_kind=optimizer_kind,actual_child_geometry_relation=child_geometry,source_attention_domain='original_B1_causal_None_mask_split_root_F32_replay_BF16_GQA_packs',
        independent_Source555_reference_shares_attention_kernel=True,
        actual_complete_projection_attention_RMS_SwiGLU_residual_loss_clip_and_optimizer_children_required=True,
        zero_Generic_callbacks_remain_constructor_scope_not_an_execution_claim=True,
        Source_payload_full_signed_state_RNG_capacity_completion_and_lifecycle_gates_still_required=True,
        new_numerical_physical_FULL_or_performance_acceptance=False,exact_peak_memory='UNKNOWN',
        model_names_graph_SHA_or_benchmark_geometry_whitelists_used=False)

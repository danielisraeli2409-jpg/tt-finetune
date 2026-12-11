"""Source226 matrix/two-branch RMS and ordered scaled residual child joins.

Actual source metadata and existing original factory tables only. This distinct
contract never substitutes unscaled single-cast RMS, never grants bounded
attention's live-FP32 Query roots from the older quadratic Source226 witness,
and never turns logical strict20 evidence into a physical/lifecycle PASS.
"""
from copy import deepcopy
import math

from .native_owner_families import canonical, fail, identity

FAMILY = 'ORIGINAL_SOURCE226_BRANCH_ROUNDED_MATRIX_RMS_CHILD_V1'
RESIDUAL = 'ORIGINAL_SOURCE226_ORDERED_SCALED_RESIDUAL_ADD_TABLES_V1'
CONTRACT = 'original_compiled_tt_scaled_sequential_rms_gqa_v1'
CONTEXT = 'ACTUAL_SOURCE226_SCALED_RMS_PROFILE_CONTEXT_V1'
NORM = ('tt_finetune.runtime.dense_scaled_rms_norm', 'MatrixScaledRMS')
PROFILE = ('tt_finetune.runtime.dense_scaled_rms_profile', 'ScaledRMSProfile')
REPLAY = ('tt_finetune.runtime.dense_scaled_rms_replay', 'ScaledRMSReplay')
LAYER = ('tt_finetune.runtime.dense_ordinary_layer', 'DenseOrdinaryLayer')
BLOCK = ('tt_finetune.runtime.dense_scaled_block', 'DenseScaledBlockContract')
BF16, FP32 = 'torch.bfloat16', 'torch.float32'
FRONTEND = dict(tt_legacy_compile=True, tt_use_aot_autograd=False, tt_enable_torch_fx_fusion_pass=False)
SOURCES = ('runtime/dense_scaled_rms_norm.py', 'runtime/dense_literal_norm.py',
    'runtime/dense_rms_norm_caller.py', 'runtime/dense_native_rms_norm.py',
    'runtime/dense_native_layer_norm.py', 'runtime/native_source555_children_family.py',
    'kernels/tt_lang_exact_residual_add.py',
    'runtime/dense_scaled_rms_replay.py', 'runtime/dense_scaled_rms_profile.py',
    'runtime/dense_scaled_block.py', 'runtime/dense_projection.py',
    'runtime/native_scaled_rms_family.py')


def _kind(value): return type(value).__module__, type(value).__qualname__
def _key(row): return row.get('module'), row.get('qualname')
def _same(a, b): return canonical(a) == canonical(b)
def _need(value, message):
    if not value: raise ValueError(message)
def _tensor(value):
    return dict(shape=list(value.shape), dtype=str(value.dtype), device_type=value.device.type,
        requires_grad=value.requires_grad)


def fixed_scaled_caller(width, epsilon):
    """Entire independently exercised caller, with only H/epsilon variables.

    Two separately rounded BF16 VJP branches and the exact gamma/input root
    identities are part of the grammar, not a mathematical equivalence test.
    """
    t=lambda n:['tensor', n]
    l=lambda value:['literal', value]
    nodes=[]
    def n(index, op, args, dtype, kwargs=None):
        nodes.append(dict(output=index, operator='aten.'+op, args=args,
            kwargs=kwargs or {}, dtype=dtype))
    n(3,'_to_copy.default',[t(0)],FP32,{'dtype':l(FP32)})
    n(4,'pow.Tensor_Scalar',[t(3),l(2)],FP32)
    n(5,'mean.dim',[t(4),['sequence',[l(-1)]],l(True)],FP32)
    n(6,'add.Tensor',[t(5),l(epsilon)],FP32)
    n(7,'rsqrt.default',[t(6)],FP32);n(8,'detach.default',[t(7)],FP32)
    n(9,'mul.Tensor',[t(0),t(7)],FP32)
    n(10,'_to_copy.default',[t(9)],BF16,{'dtype':l(BF16)})
    n(11,'mul.Tensor',[t(10),t(1)],BF16)
    forward=nodes;nodes=[]
    n(12,'mul.Tensor',[t(2),t(1)],BF16)
    n(13,'_to_copy.default',[t(12)],FP32,{'dtype':l(FP32)})
    n(14,'mul.Tensor',[t(13),t(0)],FP32);n(15,'mul.Tensor',[t(13),t(7)],FP32)
    n(16,'_to_copy.default',[t(15)],BF16,{'dtype':l(BF16)})
    n(17,'sum.dim_IntList',[t(14),['sequence',[l(2)]],l(True)],FP32)
    n(18,'detach.default',[t(8)],FP32);n(19,'pow.Tensor_Scalar',[t(18),l(3)],FP32)
    n(20,'mul.Scalar',[t(17),l(-.5)],FP32);n(21,'mul.Tensor',[t(20),t(19)],FP32)
    n(22,'expand.default',[t(21),['source_shape',None]],FP32)
    n(23,'div.Scalar',[t(22),l(width)],FP32)
    n(24,'pow.Tensor_Scalar',[t(3),l(1.)],FP32);n(25,'mul.Scalar',[t(24),l(2.)],FP32)
    n(26,'mul.Tensor',[t(23),t(25)],FP32)
    n(27,'_to_copy.default',[t(26)],BF16,{'dtype':l(BF16)})
    n(28,'add.Tensor',[t(16),t(27)],BF16)
    return dict(contract='actual_fp32_single_axis_rms_caller_and_adjoint_v1', hidden_width=width,
        forward=forward, backward=nodes, output_index=11, gradient_index=28,
        native_owner_implemented=False, numerical_native_accepted=False, public_model_accepted=False)


def source_scaled_rms_observations(executor, *, execution_context=None):
    """Same selected objects, typed leaves and method bindings; no value reads."""
    engine=executor.engine; profile=getattr(engine,'scaled_rms_profile',None)
    if profile is None:return None, {}
    _need(_kind(profile)==PROFILE, 'Different actual scaled numerical profile owner')
    replay=getattr(engine,'compiled_replay_owner',None);chain=engine.chain
    _need(_kind(replay)==REPLAY and replay.engine is engine and replay.profile is profile
        and profile.engine is engine and profile.replay is replay and profile.canonical is engine.packed.canonical
        and profile.phase=='reported' and chain.layers,
        'Scaled metadata requires the same actual profile/replay/canonical authority')
    rows=[];norms={};shape=engine.packed.shape
    def bind(owner,context):
        _need(_kind(owner)==NORM and owner.profile is profile,
            'Scaled source norm is not bound to its actual selected profile')
        _need(id(owner) not in norms,'Private scaled RMS owner reused across numerical callsites')
        norms[id(owner)]=dict(schema='ACTUAL_SOURCE226_BRANCH_ROUNDED_MATRIX_RMS_V1',
            caller_context=context, profile_class=list(_kind(profile)), replay_class=list(_kind(replay)),
            same_profile_replay_and_optimizer_authority=True, profile_phase=profile.phase,
            rows=owner.rows,width=owner.width,caller_shape=list(owner.caller_shape),
            epsilon=owner.caller.epsilon,caller_sha256=owner.caller.sha256,
            actual_literal_caller_graph=owner.caller.provenance(),saved_indices=list(owner.saved_indices),
            source_device_type=owner.device.type,raw_gamma=_tensor(owner.raw_gamma),
            tensor_one=_tensor(owner.tensor_one),power_output=owner.power_node.output,
            generation=owner.generation,consumed=owner.consumed,final=owner.final,
            adjoint_boundary=owner.adjoint_boundary,frontend=FRONTEND,
            sdk_primal_class=['tt_finetune.runtime.dense_scaled_rms_norm','_SDKRMS'],
            parameter_values_or_gradients_read=False,physical_alias_or_completion_proof=False)
    for ordinal,layer in enumerate(chain.layers):
        _need(_kind(layer)==LAYER and layer.compiled_replay_owner is replay
            and _kind(layer.contract)==BLOCK and set(layer.native_norms)=={'input','post'},
            'Scaled source decoder/profile/norm membership changed')
        b,s=layer.batch_size,layer.sequence_length
        entry=dict(layer=ordinal,owner=list(_kind(layer)),batch=b,sequence=s,tokens=layer.tokens,
            hidden=layer.descriptor.hidden_size,numerical_contract=layer.numerical_contract,
            actual_replay_binding=True,pending_absent=layer.pending is None,
            block_class=list(_kind(layer.contract)),block=layer.contract.provenance(),
            logical_attention_class=list(_kind(layer.logical_head_attention)),
            norms={})
        for slot,owner in layer.native_norms.items():
            bind(owner,dict(location='decoder',slot=slot,layer=ordinal,batch=b,sequence=s,
                rows=layer.tokens,numerical_contract=CONTRACT,actual_layer_numerical_contract=layer.numerical_contract,
                residual_arrival='(residual + BF16_direct) + BF16_variance'))
            entry['norms'][slot]=identity(norms[id(owner)])
        rows.append(entry)
    final=profile.final_owner
    _need(final is not None and profile.head_edges is not None,
        'Actual scaled final head has not executed/prepared its own norm owner')
    bind(final,dict(location='final',slot='final',batch=shape.batch_size,sequence=shape.sequence_length,
        rows=shape.batch_size*shape.sequence_length,numerical_contract=CONTRACT,
        residual_arrival=None))
    context=dict(schema=CONTEXT,origin='LIVE_SOURCE_POST_UPDATE_METADATA',contract=CONTRACT,
        profile_class=list(PROFILE),replay_class=list(REPLAY),phase=profile.phase,
        same_engine_profile_replay_canonical=True,batch=shape.batch_size,sequence=shape.sequence_length,
        sequence_buckets=list(profile.selection.sequence_buckets),
        attention_memory_policy=profile.selection.attention_memory_policy,
        actual_frontend=FRONTEND,layers=rows,final_norm=identity(norms[id(final)]),
        execution_context=execution_context,
        actual_numerical_children_NOT_parent_or_full_physical_acceptance=True)
    return context,norms


def scaled_norm_relation(owner):
    _need(_key(owner)==NORM and owner.get('selector')=={}, 'Different scaled RMS class/selector')
    m=owner.get('actual_scaled_rms_norm');_need(isinstance(m,dict)
        and m.get('schema')=='ACTUAL_SOURCE226_BRANCH_ROUNDED_MATRIX_RMS_V1',
        'Actual scaled matrix RMS source observation missing')
    rows,width=m['rows'],m['width'];epsilon=m['epsilon'];context=m['caller_context']
    _need(all(type(v)is int and v>0 and v%32==0 for v in(rows,width))
        and type(epsilon)in(int,float)and math.isfinite(epsilon)and epsilon>0,
        'Scaled matrix RMS geometry/epsilon is not represented')
    expected=fixed_scaled_caller(width,epsilon)
    import hashlib,json
    caller_hash=hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
    _need(_same(m['actual_literal_caller_graph'],expected)
        and _same(owner.get('actual_caller_graph'),expected)and m['caller_sha256']==caller_hash,
        'Scaled RMS complete source graph/rounding/reduction/root identity changed')
    _need(m['caller_shape']==[1,rows,width]and m['saved_indices']==[0,1,3,7,8]
        and m['power_output']==24 and m['source_device_type']=='xla'
        and m['raw_gamma']==dict(shape=[width],dtype=BF16,device_type='xla',requires_grad=False)
        and m['tensor_one']==dict(shape=[1,1],dtype=FP32,device_type='xla',requires_grad=False)
        and m['adjoint_boundary']=='consumer'and m['frontend']==FRONTEND
        and m['sdk_primal_class']==['tt_finetune.runtime.dense_scaled_rms_norm','_SDKRMS']
        and m['profile_class']==list(PROFILE)and m['replay_class']==list(REPLAY)
        and m['same_profile_replay_and_optimizer_authority']is True and m['profile_phase']=='reported'
        and type(m['generation'])is int and m['generation']>0 and m['consumed']==m['generation']
        and m['parameter_values_or_gradients_read']is False,
        'Scaled RMS actual typed roots/owner/generation/statistics/frontend differ')
    b,s=context['batch'],context['sequence'];final=context['location']=='final'
    _need(type(b)is int and b>0 and type(s)is int and s>0 and s%32==0 and b*s==rows
        and context['rows']==rows and context['numerical_contract']==CONTRACT
        and m['final']is final and ((final and context['slot']=='final'and context['residual_arrival']is None)
        or (context['location']=='decoder'and context['slot']in('input','post')
            and context.get('actual_layer_numerical_contract')is None
            and type(context['layer'])is int and context['layer']>=0
            and context['residual_arrival']=='(residual + BF16_direct) + BF16_variance')),
        'Scaled RMS actual decoder/final/residual caller binding differs')
    return dict(kind='Source226_2D_SDK_primal_two_separately_rounded_BF16_VJP_branches',
        rows=rows,hidden=width,epsilon=epsilon,batch=b,sequence=s,caller=context,
        literal_final_joint_primal=final,source_tensor_power_one_output=24,
        direct_BF16_branch=16,variance_BF16_branch=27,
        residual_arrival=context['residual_arrival'],actual_source_metadata_identity=identity(m))


def scaled_selector_matches(owner,rule):
    if (rule.get('family')!=FAMILY or _key(rule)!=NORM or _key(owner)!=NORM
            or rule.get('requires_actual_source226_typed_norm_and_caller')is not True):return False
    try:scaled_norm_relation(owner)
    except(KeyError,TypeError,ValueError):return False
    return True


def _rule(rule,family,current_source_files):
    from .native_compiled_affine_child_family import sdk_composite_dependencies
    seals=rule.get('implementation_sources',{})
    if (rule.get('family')!=family or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            or not set(SOURCES)<=set(seals)or any(current_source_files.get(k)!=v for k,v in seals.items())
            or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False
            or rule.get('sdk_composite_dependencies')!=sdk_composite_dependencies()):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Source226 scaled source/independent authority requires explicit review')


def verify_scaled_norm_children(owners,rules,*,current_source_files):
    rows=[]
    for owner in owners:
        if _key(owner)!=NORM:continue
        relation=scaled_norm_relation(owner)
        matched=[r for r in rules if scaled_selector_matches(owner,r)]
        _need(matched,'Actual scaled norm has no exact typed source-family rule')
        for rule in matched:_rule(rule,FAMILY,current_source_files)
        rows.append(dict(actual_owner=owner,relation=relation,matched_family=[r['id']for r in matched]))
    if not rows:return None
    return dict(schema='REVIEWED_SOURCE226_SCALED_MATRIX_RMS_CHILDREN_V1',norms=rows,
        independent_evidence_scope='20_steps_logical_raw_clipped_p_m_v_and_loss_signed_exact',
        enclosing_attention_parent_head_and_current_full_physical_SourceNative_still_required=True,
        historical_padding_lifecycle_and_current_peak_acceptance_NOT_inferred=True)


def scaled_residual_contexts(record,parent_contexts):
    from . import native_source555_children_family as original
    module,parameters=original.source555_child_constructor(record)
    _need(module==original.ADD,'Scaled residual cannot qualify another numerical child')
    matches=[]
    for context in parent_contexts:
        _need(context.get('schema')==CONTEXT and context.get('origin')=='LIVE_SOURCE_POST_UPDATE_METADATA'
            and context.get('contract')==CONTRACT and context.get('same_engine_profile_replay_canonical')is True
            and context.get('actual_frontend')==FRONTEND,'Invalid relevant scaled parent source context')
        for row in context['layers']:
            if (row['tokens'],row['hidden'])!=(parameters['rows'],parameters['columns']):continue
            block=row['block']; b,s=row['batch'],row['sequence']
            from .dense_scaled_block import DenseScaledBlockContract
            # The original source constructor checks the complete ordered DAG,
            # shared subtree and that scalars consume individual real branches.
            tree=block['output_tree'];source=block['mlp_source_tree']
            def tuples(value):return tuple(tuples(v)for v in value)if isinstance(value,list)else value
            contract=DenseScaledBlockContract(tuples(tree),block['attention_norm'],block['mlp_norm'],
                tuples(source),())
            _need(_same(block,contract.provenance())and row['block_class']==list(BLOCK)
                and row['owner']==list(LAYER)and row['numerical_contract']is None
                and row['actual_replay_binding']is True and row['pending_absent']is True
                and type(b)is int and b>0 and type(s)is int and s>0 and s%32==0 and b*s==row['tokens'],
                'Actual scaled residual source DAG/geometry/owner binding changed')
            _need(all(phase[0]=='mul'for phase in contract.phases),
                'Source226 realized residual authority is positive MUL only')
            matches.append(dict(layer=row['layer'],batch=b,sequence=s,rows=row['tokens'],hidden=row['hidden'],
                output_tree=tree,mlp_source_tree=source,
                residual_arrival='(residual + BF16_direct) + BF16_variance',
                branch_multipliers_precede_projection_adjoints=True,
                complete_branch_multiplier_kernels_NOT_granted_by_ADD_table=True))
    return matches


def verify_scaled_residual_program(record,rule,*,current_source_files,parent_contexts):
    from . import native_source555_children_family as original
    _rule(rule,RESIDUAL,current_source_files)
    contexts=scaled_residual_contexts(record,parent_contexts)
    _need(contexts,'Actual scaled typed residual source context is absent')
    _need(record.get('used_generic_indices'),'Unsubmitted scaled residual image cannot qualify')
    delegated=deepcopy(rule);delegated['family']=original.FAMILY
    source=original.verify_source555_numerical_child(record,delegated,current_source_files=current_source_files)
    return dict(family=RESIDUAL,actual_scaled_callers=contexts,source_child=source,
        full_actual_source_factory_tables_and_typed_ports_verified=True,
        parent_child_gradient_RNG_capacity_physical_lifetimes_and_SourceNative_gates_still_required=True)

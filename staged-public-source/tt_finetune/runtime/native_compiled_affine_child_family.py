"""Actual Source181/541/552 compiled affine/GELU children, not Dense parents.

No numerical execution. The distinct analytic frozen LayerNorm and ordinary
GELU variants cannot inherit the emitted compiled-TT contracts below.
"""
import math
from pathlib import Path

from .native_owner_families import canonical,fail,identity,sha

NORM_FAMILY='ORIGINAL_SOURCE552_COMPILED_AFFINE_NORM_TYPED_CHILD_V1'
GELU_FAMILY='ORIGINAL_SOURCE181_COMPILED_GELU_TYPED_FUNCTION_CHILD_V1'
PARALLEL_NORM_FAMILY='ORIGINAL_SOURCE547_PARALLEL_COMPLETED_AFFINE_NORM_CHILD_V1'
PARALLEL_CONTRACT='architecture_safe_compiled_tt_parallel_affine_replay'
NORM=('tt_finetune.runtime.dense_compiled_affine_norm','DenseCompiledAffineNorm')
CONTRACT='architecture_safe_compiled_tt_affine_pre_norm_replay'
BF16='torch.bfloat16'


def sdk_composite_dependencies():
    from .._runtime_bootstrap import bundled_site_packages
    return {'tt_torch/composite_ops.py':sha(Path(bundled_site_packages())/'tt_torch/composite_ops.py')}


def _kind(value):return type(value).__module__,type(value).__qualname__
def _tensor(value):
    return dict(shape=list(value.shape),dtype=str(value.dtype),requires_grad=value.requires_grad,
        device_type=value.device.type)


def decoder_compiled_affine_context(layer,slot):
    replay=getattr(layer,'compiled_replay_owner',None)
    from .native_shared_affine_norm_context import shared_affine_decoder_norm_context
    shared=shared_affine_decoder_norm_context(layer,slot)
    if shared is not None:return shared
    result=dict(location='decoder',slot=slot,batch_size=layer.batch_size,
        actual_sequence_length=layer.sequence_length,numerical_contract=layer.numerical_contract,
        forward_source_retirement=('deferred_full_layer'if getattr(replay,
            'defer_forward_affine_source_retirement',False)else
            'completed_source_borrow'if getattr(replay,'completed_forward_norm_sources',False)else'separate'),
        backward_used=True)
    if getattr(replay,'completed_forward_norm_sources',False):
        owners=tuple(layer.native_norms.values())
        result['completed_source_scope']=dict(replay_class=list(_kind(replay)),
            distinct_actual_norm_owners=len({id(n)for n in owners})==len(owners),
            owner_count=len(owners),lifetime='FORWARD_LOCAL_IDENTICAL_SOURCE_OBJECT_WITH_ORIGINAL_WAIT_TRUE_SEAMS')
    if getattr(layer,'compiled_frozen_frontend',False):
        from .native_frozen_affine_context import source_frozen_decoder_norm_context
        result['frozen_score_scope']=source_frozen_decoder_norm_context(layer,slot)
    return result


def compiled_affine_contexts(executor):
    result={}
    for layer in getattr(getattr(executor.engine,'chain',None),'layers',()):
        for slot,owner in (getattr(layer,'native_norms',{})or{}).items():
            if _kind(owner)==NORM:result[id(owner)]=decoder_compiled_affine_context(layer,slot)
    return result


def source_compiled_affine_metadata(owner,context):
    """Actual selected typed roots/flags; no values, gradients or device reads."""
    if _kind(owner)!=NORM or context is None:return None
    return source_compiled_affine_base_metadata(owner,context)


def source_compiled_affine_base_metadata(owner,context):
    """Base-expression facts; a subclass caller MUST separately prove its override."""
    source=owner.norm;composite=owner._compiled_rms_norm
    return dict(schema='ACTUAL_SOURCE552_COMPILED_AFFINE_NORM_V1',
        rows=owner.rows,width=owner.width,device_type=owner.device.type,
        source_norm=dict(kind=source.kind,path=source.path,epsilon=source.epsilon,
            native_caller_none=source.native_caller is None,
            weight=_tensor(source.weight),bias=_tensor(source.bias)),
        current_roots=dict(weight=_tensor(owner.weight),bias=_tensor(owner.bias)),
        adjoint_boundary=owner.adjoint_boundary,
        join_gradient_source_retirement=owner.join_gradient_source_retirement,
        composite=dict(owner=list(_kind(composite)),normalized_shape=list(composite._shape),
            epsilon=composite._epsilon,provenance=composite.provenance()),
        caller_context=context,metadata_is_NOT_execution_or_physical_alias_proof=True)


def compiled_affine_norm_relation(owner):
    if(owner.get('module'),owner.get('qualname'))!=NORM:raise ValueError('Different norm math owner')
    m=owner.get('actual_compiled_affine_norm')
    if not isinstance(m,dict)or m.get('schema')!='ACTUAL_SOURCE552_COMPILED_AFFINE_NORM_V1':
        raise ValueError('Actual compiled-affine typed owner/caller metadata is absent')
    return compiled_affine_metadata_relation(m)


def compiled_affine_metadata_relation(m):
    """Qualified base expression only; this supplies no Python class approval."""
    if not isinstance(m,dict)or m.get('schema')!='ACTUAL_SOURCE552_COMPILED_AFFINE_NORM_V1':
        raise ValueError('Actual compiled affine base metadata is absent')
    n,h=m['rows'],m['width'];source=m['source_norm'];ctx=m['caller_context'];epsilon=source['epsilon']
    if (any(type(v)is not int or v<=0 or v%32 for v in(n,h))or m['device_type']!='xla'
            or type(epsilon)not in(int,float)or not math.isfinite(epsilon)or epsilon<=0
            or source['kind']!='layer_norm'or source['native_caller_none']is not True
            or not isinstance(source['path'],str)or not source['path']
            or m['adjoint_boundary']not in('caller','consumer')
            or type(m['join_gradient_source_retirement'])is not bool):
        raise ValueError('Compiled norm precision/shape/frozen-owner contract changed')
    for name in('weight','bias'):
        a,b=source[name],m['current_roots'][name]
        if (a['shape']!=[h]or a['dtype']!=BF16 or a['requires_grad']is not False
                or b!=dict(shape=[h],dtype=BF16,requires_grad=False,device_type='xla')):
            raise ValueError('Actual frozen source/bound affine roots changed')
    frozen=ctx.get('frozen_score_scope')is not None
    shared=ctx.get('shared_affine_scope')is not None
    if shared:
        from .native_shared_affine_norm_context import require_shared_affine_decoder_norm_context
        require_shared_affine_decoder_norm_context(m)
    if frozen:
        from .native_frozen_affine_context import require_frozen_decoder_norm_context
        require_frozen_decoder_norm_context(m)
    if (any(type(ctx.get(k))is not int or ctx[k]<=0 for k in('batch_size','actual_sequence_length'))
            or ctx['batch_size']*ctx['actual_sequence_length']!=n
            or ctx.get('location')not in('decoder','input','final')or type(ctx.get('backward_used'))is not bool
            or ctx.get('forward_source_retirement')not in('separate','deferred_full_layer','completed_source_borrow')
            or ctx['location']=='input'and ctx['backward_used']is not False
            or ctx['location']=='decoder'and(ctx.get('numerical_contract')not in(CONTRACT,PARALLEL_CONTRACT)and not frozen and not shared
                or m['adjoint_boundary']!='caller'or ctx['backward_used']is not True)
            or (ctx.get('forward_source_retirement')=='completed_source_borrow') !=
                (ctx['location']=='decoder'and ctx.get('numerical_contract')==PARALLEL_CONTRACT)
            or ctx.get('numerical_contract')==PARALLEL_CONTRACT and m['join_gradient_source_retirement']is not False):
        raise ValueError('Actual flat/B/S caller or completed/deferred source policy differs')
    if ctx.get('numerical_contract')==PARALLEL_CONTRACT:
        if ctx.get('completed_source_scope')!=dict(replay_class=['tt_finetune.runtime.dense_compiled_parallel_replay','DenseCompiledParallelReplay'],
                distinct_actual_norm_owners=True,owner_count=2,
                lifetime='FORWARD_LOCAL_IDENTICAL_SOURCE_OBJECT_WITH_ORIGINAL_WAIT_TRUE_SEAMS'):
            raise ValueError('Actual completed norm sources require the distinct forward-local parallel replay owners')
    c=m['composite'];p=c['provenance']
    if (c['owner']!=['tt_finetune.runtime.compiled_rms_norm_composite','CompiledRMSNormComposite']
            or c['normalized_shape']!=[h]or c['epsilon']!=epsilon
            or p.get('contract')!='same_materialized_owner_stable_RMSNorm_composite_marker_v1'
            or p.get('arithmetic')!='qualified_vendor_composite_RMSNorm_unchanged'
            or p.get('shared_across_owners')is not False or p.get('retained_tensor_state')is not False):
        raise ValueError('Actual stable composite marker is not the qualified original arithmetic')
    return dict(rows=n,hidden=h,batch=ctx['batch_size'],sequence=ctx['actual_sequence_length'],
        epsilon=epsilon,source_path=source['path'],location=ctx['location'],
        caller_input_output_dtype=BF16,caller_guard_shape=[n,h],
        saved_centered_shape=[1,n,h],saved_rstd_shape=[1,n,1],saved_statistics_dtype='torch.float32',
        forward='FP32_center_then_BF16_centered_original_RMSNorm_gamma_then_FP32_bias_then_BF16',
        backward='flat_FP32_weighted_then_3D_direct_and_two_separate_variance_arrivals_then_mean_then_BF16',
        backward_used=ctx['backward_used'],adjoint_boundary=m['adjoint_boundary'],
        join_gradient_source_retirement=m['join_gradient_source_retirement'],
        forward_source_retirement=ctx['forward_source_retirement'],
        current_metadata_identity=identity(m),analytic_normalized_input_LayerNorm_NOT_substituted=True,
        **(dict(shared_affine_decoder_child_only=True,shared_runtime_parent_NOT_qualified=True)if shared else{}))


def compiled_affine_selector_matches(owner,rule):
    context=owner.get('actual_compiled_affine_norm',{}).get('caller_context',{})
    from .native_frozen_affine_context import FAMILY as FROZEN_NORM_FAMILY
    from .native_shared_affine_norm_context import FAMILY as SHARED_NORM_FAMILY
    expected=(SHARED_NORM_FAMILY if context.get('shared_affine_scope')is not None else
        FROZEN_NORM_FAMILY if context.get('frozen_score_scope')is not None else
        PARALLEL_NORM_FAMILY if context.get('numerical_contract')==PARALLEL_CONTRACT else NORM_FAMILY)
    if rule.get('family')!=expected:return False
    try:compiled_affine_norm_relation(owner)
    except(ValueError,TypeError,KeyError,AttributeError):return False
    return True


def _reviewed(rule,sources):
    return (rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
        and rule.get('independent_numerical_evidence')and rule.get('parameterized_source_proof')
        and rule.get('Source_transport_is_independent_numerical_reference')is False
        and rule.get('implementation_sources')
        and all(sources.get(k)==v for k,v in rule['implementation_sources'].items())
        and rule.get('sdk_frontend_dependencies')==sdk_composite_dependencies())


def verify_compiled_affine_norm_composition(owners,rules,*,current_source_files):
    selected=[o for o in owners if(o.get('module'),o.get('qualname'))==NORM
        and o.get('actual_compiled_affine_norm')is not None]
    if not selected:return None
    rows=[]
    for owner in selected:
        relation=compiled_affine_norm_relation(owner)
        from .native_frozen_affine_context import FAMILY as FROZEN_NORM_FAMILY
        context=owner['actual_compiled_affine_norm']['caller_context']
        frozen=context.get('frozen_score_scope')is not None
        shared=context.get('shared_affine_scope')is not None
        from .native_shared_affine_norm_context import FAMILY as SHARED_NORM_FAMILY
        expected=(SHARED_NORM_FAMILY if shared else FROZEN_NORM_FAMILY if frozen else
            PARALLEL_NORM_FAMILY if relation['forward_source_retirement']=='completed_source_borrow'else NORM_FAMILY)
        matches=[r for r in rules if r.get('family')==expected and _reviewed(r,current_source_files)
            and all(owner.get(k)==r.get(k)for k in('module','qualname','source','source_sha256','class_source_sha256','implementation_mro'))
            and owner.get('implementation_mro')and all(current_source_files.get(v['source'])==v['source_sha256']
                for v in owner['implementation_mro'])]
        if expected==PARALLEL_NORM_FAMILY:
            required={'runtime/dense_completed_norm_sources.py','runtime/dense_compiled_affine_norm.py',
                'runtime/dense_compiled_parallel_replay.py','runtime/dense_ordinary_layer.py',
                'runtime/compiled_rms_norm_composite.py','runtime/native_compiled_affine_child_family.py'}
            matches=[r for r in matches if required<=set(r['implementation_sources'])
                and r.get('independent_reference_scope')=='SOURCE547_COMPLETED_FORWARD_SOURCE_PARALLEL_AFFINE_NORM']
        if shared:
            required={'runtime/dense_shared_affine_replay.py','runtime/dense_shared_affine_profile.py',
                'runtime/dense_compiled_affine_norm.py','runtime/compiled_rms_norm_composite.py',
                'runtime/dense_ordinary_layer.py','runtime/native_shared_affine_norm_context.py',
                'runtime/native_compiled_affine_child_family.py'}
            matches=[r for r in matches if required<=set(r['implementation_sources'])
                and r.get('independent_reference_scope')=='SOURCE228_SHARED_DECODER_CALLER_WITH_SOURCE552_COMPILED_AFFINE_MATH']
        if frozen:
            required={'runtime/dense_compiled_frozen_profile.py','runtime/dense_baddbmm_layer_attention.py',
                'runtime/dense_two_axis_frozen_score_attention.py','runtime/dense_compiled_affine_norm.py',
                'runtime/dense_ordinary_layer.py','runtime/compiled_rms_norm_composite.py',
                'runtime/native_frozen_affine_context.py','runtime/native_compiled_affine_child_family.py'}
            matches=[r for r in matches if required<=set(r['implementation_sources'])
                and r.get('independent_reference_scope')=='SOURCE560_ORIGINAL_FROZEN_SCORE_DECODER_PLAIN_AFFINE_NORM']
        if not matches:fail('NATIVE_OWNER_CAPABILITY_PENDING','Compiled-affine child awaits its reviewed Source552, shared Source228 caller, or parallel completed-source547 binding')
        rows.append(dict(actual_owner=owner,relation=relation,matched_families=[r['id']for r in matches]))
    return dict(schema='REVIEWED_SOURCE552_COMPILED_AFFINE_NORM_CHILDREN_V1',norms=rows,
        SourceNative_fullstate_padding_CQ_ownership_lifecycle_and_parent_gates_still_required=True,
        exact_physical_peak='UNKNOWN')


def compiled_gelu_relation(layer):
    a=layer['activation'];caller=a.get('actual_compiled_GELU_caller')
    if (a.get('route')!='original_compiled_gelu_new'or a.get('actual_kind')!='gelu_new'
            or a.get('ordinary_activation_executed')is not True
            or layer.get('numerical_contract')!=CONTRACT or not isinstance(caller,dict)):
        raise ValueError('Distinct ordinary GELU/observed activation cannot inherit compiled GELU')
    b,s,n,h,i=(caller[k]for k in('batch_size','sequence_length','tokens','hidden','intermediate'))
    if (any(type(v)is not int or v<=0 for v in(b,s,n,h,i))or b*s!=n or n%32 or h%32 or i%32
            or b!=layer['batch_size']or s!=layer['actual_sequence_length']or n!=layer['projection_rows']
            or caller.get('input_dtype_guard')!=BF16 or caller.get('forward_input_shape')!=[n,i]
            or caller.get('backward_gradient_shape')!=[n,i]
            or caller.get('source_guard_origin')!='ACTUAL_SELECTED_COMPILED_GELU_RUNTIME_CHECKS'
            or caller.get('projection_roles')!=['mlp_up','mlp_down']
            or caller.get('projection_weight_shapes')!=[[i,h],[h,i]]
            or len(set(caller['projection_paths']))!=2
            or any(not isinstance(p,str)or not p for p in caller['projection_paths'])):
        raise ValueError('Actual GELU source caller/typed projection geometry changed')
    return dict(batch=b,sequence=s,rows=n,hidden=h,intermediate=i,
        source_projection_paths=caller['projection_paths'],input_output_dtype=BF16,
        forward='fused_original_TTNN_GELU_erf',
        saved_backward='separate_BF16_tanh_expression_with_original_BF16_literal_constants',
        backward='original_BF16_pow2_cubic_then_(direct_inner+cubic)+direct',
        fused_tanh_GELU_erf_autograd_or_ordinary_gelu_new_NOT_substituted=True)


def verify_dense_affine_literal_children(selection,rules,*,current_source_files,norms):
    context=selection.get('actual_generic_dense_dispatch')
    if context is None:return None
    if context.get('schema')!='ACTUAL_GENERIC_DENSE_DISPATCH_COMPOSITION_V1':
        raise ValueError('Actual Dense dispatch metadata is not the selected source')
    output=[];unqualified=[];bound_norms=[]
    for layer in context['layers']:
        for norm in layer['norm_roster']:
            if norm['route']=='literal_frozen_layer_norm_functions':
                unqualified.append(dict(layer=layer['ordinal'],slot=norm['slot'],
                    status='DIFFERENT_ANALYTIC_LAYER_NORM_NO_EXERCISED_REFERENCE_IN_THIS_FAMILY'))
            actual=norm.get('actual_compiled_affine_norm')
            if actual is None:continue
            matched=[r for r in(norms or{}).get('norms',())if r['relation']['current_metadata_identity']==identity(actual)]
            if len(matched)!=1:fail('NATIVE_OWNER_CAPABILITY_PENDING','Dense norm slot is not its actual reviewed typed owner')
            bound_norms.append(dict(layer=layer['ordinal'],slot=norm['slot'],child=matched[0]))
        if layer['activation']['route']!='original_compiled_gelu_new':continue
        relation=compiled_gelu_relation(layer)
        matched=[r for r in rules if r.get('family')==GELU_FAMILY and _reviewed(r,current_source_files)
            and r.get('source_literal_composition_only')is True
            and all(layer['activation'][name]==r.get('actual_function_contract',{}).get(name)for name in('forward','backward'))]
        if not matched:fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual compiled GELU source/precision awaits existing independent child review')
        output.append(dict(layer=layer['ordinal'],relation=relation,matched_families=[r['id']for r in matched]))
    return dict(schema='REVIEWED_DENSE_SOURCE181_552_AFFINE_GELU_CHILD_BINDINGS_V1',
        norm_slots=bound_norms,activations=output,unqualified_distinct_analytic_norms=unqualified,
        other_activation_contracts_NOT_granted=True,
        full_Dense_parent_parameter_gradients_lifecycle_and_instance_acceptance_NOT_granted=True)

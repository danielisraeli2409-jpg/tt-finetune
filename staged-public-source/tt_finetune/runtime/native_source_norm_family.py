"""Original high-level Source LayerNorm and unchanged rematerialized VJP family.

FP32 here is the internal caller of an ordinary BF16 model, never permission
for user-selected full-model FP32 execution. Exact source/repair/runtime and
instance transport/ownership gates remain independent.
"""
import math

from .native_owner_families import fail

FAMILY='ORIGINAL_HIGHLEVEL_SOURCE_LAYERNORM_AND_JOINT_VJP_V1'
CLASSES={('tt_finetune.runtime.dense_trainable_layer_norm','SourceTTTrainableLayerNormBinding'),
    ('tt_finetune.runtime.dense_source_norms','DenseSourceLayerNormBinding')}


def source_norm_selector_matches(owner,rule):
    # Fixed source-family relation, not hierarchy/stage/name or a policy DSL.
    # Both affine precision cases have actual OriginalTT14405/14418 evidence.
    if (rule.get('selector_contract')!='ORIGINAL_HIGHLEVEL_F32_CALLER_LAYERNORM_SOURCE_DOMAIN_V1'
            or rule.get('qualified_affine_dtypes')!=['torch.bfloat16','torch.float32']):return False
    selector=owner.get('selector',{})
    if set(selector)!={'actual_precision','trainable_affine','owned_BF16_literal_statistics',
            'original_source_compiler_private_statistics'}:return False
    precision=selector['actual_precision'];affine=precision.get('affine',{})
    local=selector['trainable_affine']
    return(bool(set(precision)=={'input_dtype','affine'}and precision['input_dtype']=='torch.float32'
        and set(affine)=={'weight','bias'}and len(set(affine.values()))==1
        and next(iter(affine.values()))in rule['qualified_affine_dtypes']
        and isinstance(local,list)and local==[name for name in('weight','bias')if name in local]
        and selector['owned_BF16_literal_statistics']is False
        and selector['original_source_compiler_private_statistics']is True))


def verify_highlevel_source_norm_composition(owners,rules,*,layout,current_source_files):
    selected=[row for row in owners if(row.get('module'),row.get('qualname'))in CLASSES]
    if not selected:return None
    if 'source_typed_optimizer_lanes'in layout:
        from .native_typed_state_layout import SerializedMixedLaneTerminalLayout
        manifest=layout['source_typed_optimizer_lanes'];SerializedMixedLaneTerminalLayout(manifest)
        parameters={region['parameter_name']:(lane['dtype'],region)for lane in manifest['lanes']
            for region in lane['regions']if region['parameter_name']is not None}
    else:
        parameters={region['parameter_name']:(layout.get('state_dtype'),region)
            for region in layout['regions']if region['parameter_name']is not None}
    accepted=[]
    for owner in selected:
        matches=[rule for rule in rules if rule.get('family')==FAMILY
            and rule.get('module')==owner['module']and rule.get('qualname')==owner['qualname']
            and source_norm_selector_matches(owner,rule)and rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER']
        if not matches:fail('NATIVE_OWNER_CAPABILITY_PENDING','Original high-level Source norm family awaits review')
        rule=matches[0];meta=owner.get('actual_source_norm');shapes=owner.get('actual_source_norm_affine_shapes')
        if not isinstance(meta,dict)or not isinstance(shapes,dict):
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual high-level norm shape/scalar/affine observation missing')
        seals=rule.get('implementation_sources',{});base='runtime/dense_trainable_layer_norm.py'
        if (not seals or base not in seals or not rule.get('independent_numerical_evidence')
                or not rule.get('parameterized_source_proof')
                or rule.get('Source_transport_is_independent_numerical_reference')is not False
                or any(current_source_files.get(name)!=value for name,value in seals.items())):
            fail('NATIVE_OWNER_CAPABILITY_PENDING','High-level norm independent math/source authority changed')
        for cls in owner['implementation_mro']:
            if seals.get(cls['source'])!=cls['source_sha256']:
                fail('NATIVE_OWNER_CAPABILITY_PENDING','High-level norm inherited numerical implementation is unreviewed')
        if (meta.get('contract')!='actual_source_TT_trainable_LayerNorm_same_generation_remat_v1'
                or meta.get('input_dtype')!='torch.float32'
                or meta.get('forward_owner')!='original_highlevel_F.layer_norm'
                or meta.get('backward_owner')!='original_TT_highlevel_LayerNorm_input_bias_VJP_in_cold_preparation'
                or meta.get('gamma_owner')!='original_TT_highlevel_LayerNorm_actual_affine_VJP_in_cold_preparation'
                or meta.get('private_statistics')is not None
                or meta.get('owned_normalization_identity')is not False
                or meta.get('checkpoint')!='original_source_and_current_affine_aliases_with_generation_and_version_guards'
                or meta.get('rematerialization')!='one_deterministic_norm_forward_per_backward; no_saved_opaque_graph'
                or meta.get('steady_Native_HOST_autograd_allowed')is not False):
            fail('NATIVE_OWNER_CAPABILITY_PENDING','Norm changed high-level operation/VJP/private-statistics/rematerialization semantics')
        shape=meta['input_shape'];epsilon=meta['epsilon'];affine=meta['affine_dtypes'];trainable=meta['trainable_affine'];names=meta['parameter_names']
        if (not isinstance(shape,list)or len(shape)<2 or any(type(n)is not int or n<=0 for n in shape)
                or type(epsilon)not in(int,float)or not math.isfinite(epsilon)or epsilon<=0
                or set(affine)!={'weight','bias'}or set(shapes)!=set(affine)
                or any(shapes[name]!=[shape[-1]]for name in affine)
                or len(set(affine.values()))!=1 or next(iter(affine.values()))not in('torch.bfloat16','torch.float32')
                or len(trainable)!=len(set(trainable))or not set(trainable)<=set(affine)
                or len(names)!=len(trainable)or len(names)!=len(set(names))):
            raise ValueError('Original one-hidden-axis norm geometry/affine parameter relations changed')
        selector=owner['selector']
        if (selector.get('actual_precision')!=dict(input_dtype=meta['input_dtype'],affine=affine)
                or selector.get('trainable_affine')!=trainable
                or selector.get('owned_BF16_literal_statistics')is not False
                or selector.get('original_source_compiler_private_statistics')is not True
                or meta['frozen_only_explicitly_selected']is not(not trainable)):
            raise ValueError('Actual norm selected precision/trainability differs from source geometry observation')
        compiler=meta.get('compiler_statistics_ownership',{})
        if (compiler.get('source_callable_unchanged')is not True
                or compiler.get('source_dtype_or_arithmetic_changed')is not False
                or compiler.get('pass_sha256')!=rule.get('compiler_statistics_repair_sha256')
                or compiler.get('compiler_sha256')!=rule.get('source_compiler_sha256')
                or compiler.get('loader_mode')!='TORCH_XLA_THEN_LOCAL_COMPILER_GROUP_THEN_TTL_THEN_PJRT_V1'):
            fail('NATIVE_OWNER_CAPABILITY_PENDING','Norm private-statistics compiler owner differs from reviewed repair')
        for local,name in zip(trainable,names):
            if name not in parameters:raise ValueError('Trainable norm affine root omitted from original typed optimizer layout')
            dtype,region=parameters[name]
            if dtype!=affine[local]or region.get('parameter_shape',region['logical_shape'])!=[shape[-1]]:
                raise ValueError('Trainable norm affine parameter changed original precision/shape')
        accepted.append(dict(role=owner['role'],family=rule['id'],actual_input_shape=shape,actual_epsilon=epsilon,
            affine_dtypes=affine,trainable_affine=trainable,actual_parameter_names=names,
            same_original_hidden_axis_source_callable_and_VJP=True,
            parameterized_geometry_requires_original_constructor_and_physical_resource_admission=True))
    return dict(schema='REVIEWED_ORIGINAL_HIGHLEVEL_SOURCE_NORM_COMPOSITION_V1',owners=accepted,
        numerical_component_evidence_is_independent_of_Source_native_transport=True,
        full_model_FP32_capability_NOT_granted=True,unchanged_BF16_literal_statistics_owner_NOT_reclassified=True,
        exact_peak_memory='UNKNOWN',actual_Source_native_full_state_loss_and_CQ_ownership_still_required=True)

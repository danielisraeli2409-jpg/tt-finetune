"""Actual no-drop streamed projection/reduction context, without model tables.

This is a compositional check.  The unchanged Source555 projection generators,
literal SDK primitives, and independently reviewed attention/norm/activation
children remain separate authorities.  It neither approves the whole layer
from its Python class nor grants numerical authority to a contract string.
"""
import math

from .native_owner_families import fail

FAMILY='ORIGINAL_COMPILED_TT_STREAMED_NO_DROPOUT_PROJECTION_COMPOSITION_V1'
SCHEMA='REVIEWED_ORIGINAL_STREAMED_NO_DROPOUT_PROJECTION_COMPOSITION_V1'
CLASS=('tt_finetune.runtime.streamed_layer','StreamedLayerForward')
ROLES=('q','k','v','o','gate','up','down')
BF16='torch.bfloat16'


def _shape(owner):
    value=owner.get('actual_resident_shape')
    if not isinstance(value,dict)or value.get('type')!='tt_finetune.runtime.packed_state.ResidentModelShape':
        raise ValueError('Actual packed source projection geometry is missing')
    fields=dict(value['fields'])
    # These are the original dataclass's tuples, serialized as metadata lists.
    for name in('active_lora_roles','layer_active_lora_roles','layer_position_modes','qk_norm_epsilons'):
        if fields.get(name)is not None:
            fields[name]=tuple(tuple(x)if isinstance(x,list)else x for x in fields[name])
    from .packed_state import ResidentModelShape
    from .streamed_compiled_replay import represented_shape,bounded_streamed_batch_contract
    p=ResidentModelShape(**fields)
    contract=owner.get('selector',{}).get('numerical_contract')
    if not represented_shape(p,contract=contract,allow_wide_rank=True,allow_tiled_sequence=True,
            allow_batch=(p.batch_size==1 or bounded_streamed_batch_contract(contract)),
            allow_nonunit_scale=True,allow_partial_targets=True):
        raise ValueError('Source projection does not satisfy its existing geometry/precision contract')
    # The existing represented_shape check owns its historical attention
    # bounds. Projection extent and physical rank are checked independently.
    if (any(type(v)is not int or v<=0 or v%32 for v in(p.hidden_features,p.intermediate_features,p.kv_features))
            or p.kv_features!=p.kv_heads*p.head_dim
            or not math.isfinite(p.rmsnorm_epsilon)or p.rmsnorm_epsilon<=0):
        raise ValueError('Actual projection extents differ from the source head/feature geometry')
    active=owner.get('actual_active_lora_roles')
    if (not isinstance(active,list)or active!=[role for role in ROLES if role in active]
            or tuple(active)not in tuple(p.roles_for_layer(i)for i in range(p.layers))):
        raise ValueError('Actual selected LoRA roles differ from the source layer topology')
    return p,tuple(active),contract


def streamed_projection_relation(owner):
    """Validate every actual W/A/B shape and original shared-LHS K phase.

    No operation or tensor method is invoked. Inputs are the existing Source
    callback's actual operand metadata; no requested rank, name, or model ID
    substitutes for a live root. Inactive adapters retain physical ABI slots
    but add neither a derivative nor an invented zero arithmetic branch.
    """
    if(owner.get('module'),owner.get('qualname'))!=CLASS:
        raise ValueError('Not an actual streamed source projection caller')
    p,active,contract=_shape(owner)
    roots=owner.get('actual_state_operand_metadata')
    if not isinstance(roots,dict)or set(roots)!= {'frozen','trainable'}:
        raise ValueError('Actual packed projection input roots missing')
    expected_trainables={role+suffix for role in ROLES for suffix in('_a','_b')}
    if set(roots['trainable'])!=expected_trainables:
        raise ValueError('Source packed trainable projection roster changed')
    from ..kernels.interleaved_matmul_contract import shared_lhs_projection_widths,interleaved_matmul_k_phase
    def extent(role):
        return((p.intermediate_features,p.hidden_features)if role=='down'else
            (p.hidden_features,p.intermediate_features)if role in('gate','up')else
            (p.query_features,p.hidden_features)if role=='o'else
            (p.hidden_features,p.query_features if role=='q'else p.kv_features))
    result=[]
    for role in ROLES:
        inputs,outputs=extent(role)
        expected={'frozen':{role+'_weight':[outputs,inputs]},
            'trainable':{role+'_a':[p.physical_rank,inputs],role+'_b':[outputs,p.physical_rank]}}
        bias=p.has_bias and role in('q','k','v')
        if bias:expected['frozen'][role+'_bias']=[32,outputs]
        for kind,values in expected.items():
            for name,shape in values.items():
                if roots[kind].get(name)!=dict(shape=shape,dtype=BF16):
                    raise ValueError('Actual Source projection root shape/dtype changed: '+name)
        group=('q','k','v')if role in('q','k','v')else('gate','up')if role in('gate','up')else(role,)
        widths=shared_lhs_projection_widths(output_features=tuple(extent(member)[1]for member in group),
            logical_rank=p.logical_rank,scale=p.lora_scale,base_has_bias=bias,
            outer_result_reshape=p.batch_size>1,adapter_active=tuple(member in active for member in group))
        base_width,rank_width=widths[group.index(role)]
        tokens=p.batch_size*p.sequence_length
        result.append(dict(role=role,tokens=tokens,inputs=inputs,outputs=outputs,
            logical_rank=p.logical_rank,physical_rank=p.physical_rank,source_scale=p.lora_scale,
            active=role in active,has_bias=bias,actual_shared_LHS_group=list(group),
            actual_shared_LHS_adapter_activity=[member in active for member in group],
            base_reduction_reference_width=base_width,rank_reduction_reference_width=rank_width,
            base_k_tiles_per_phase=interleaved_matmul_k_phase(rows=tokens,reduction=inputs,columns=base_width),
            rank_k_tiles_per_phase=interleaved_matmul_k_phase(rows=tokens,reduction=inputs,columns=rank_width),
            inactive_backward=('literal_source_SDK_matmul_then_original_arrival_add'if role not in active else None)))
    return dict(contract='ACTUAL_STREAMED_NO_COEFFICIENT_DROPOUT_PROJECTION_RELATION_V1',
        numerical_contract=contract,projections=result,all_actual_roots_BF16=True,
        parameterized_existing_source_constructor_and_reduction_context=True,
        inactive_physical_slots_are_NOT_logical_optimizer_parameters=True,
        attention_norm_activation_optimizer_and_instance_acceptance_NOT_granted=True)


def streamed_projection_selector_matches(owner,rule):
    if(rule.get('family')!=FAMILY or rule.get('selector_contract')!='ACTUAL_STREAMED_BF16_PROJECTION_CONTEXT_V1'
            or(owner.get('module'),owner.get('qualname'))!=CLASS):return False
    try:streamed_projection_relation(owner)
    except(ValueError,TypeError,KeyError,AttributeError):return False
    return True


def verify_streamed_projection_composition(owners,rules,*,current_source_files):
    selected=[row for row in owners if(row.get('module'),row.get('qualname'))==CLASS]
    if not selected:return None
    results=[]
    for owner in selected:
        matched=[r for r in rules if r.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            and streamed_projection_selector_matches(owner,r)]
        if not matched:fail('NATIVE_OWNER_CAPABILITY_PENDING','Original no-drop streamed projection context awaits review')
        for rule in matched:
            seals=rule.get('implementation_sources',{})
            if(not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                    or rule.get('Source_transport_is_independent_numerical_reference')is not False
                    or any(current_source_files.get(k)!=v for k,v in seals.items())
                    or any(seals.get(b['source'])!=b['source_sha256']for b in owner['implementation_mro'])):
                fail('NATIVE_OWNER_CAPABILITY_PENDING','Original streamed projection source authority changed')
        results.append(dict(actual_owner_module=owner['module'],actual_owner_class=owner['qualname'],
            matched_families=[rule['id']for rule in matched],relation=streamed_projection_relation(owner)))
    return dict(schema=SCHEMA,owners=results,no_model_name_R_B_S_or_graph_hash_allowlist=True,
        original_Source555_independent_scope_is_preserved=True,
        actual_custom_program_attention_norm_activation_optimizer_and_fullstate_guards_still_required=True,
        exact_peak_memory='UNKNOWN')

"""Source-sealed composition review over independently reviewed child owners.

This grants no physical instance or whole-training acceptance. The existing
Native promotion/launch gates remain mandatory and are source-sealed here;
the full-state/loss transport proof cannot substitute for independent math.
"""
import json
import math

from .native_owner_families import fail

FAMILY='ORIGINAL_ORDINAL_AFFINE_TRAINING_SOURCE_COMPOSITION_V1'
ENGINE=('tt_finetune.runtime.dense_ordinal_affine_engine','OrdinalAffineTrainingEngine')
BLOCK=('tt_finetune.runtime.dense_ordinal_affine_block','OrdinalAffineBlock')
EDGES=('tt_finetune.runtime.dense_trainable_bridge','DenseModuleCausalDeviceEdges')
CLASSES={ENGINE,BLOCK,EDGES}
REQUIRED_INSTANCE_GATES=(
    'CURRENT_REVIEWED_RUNTIME_SDK_SOURCE_AND_INHERITED_CARD_RESET_LEASE',
    'ACTUAL_ALLOCATION_CAPACITY_L1_CB_CQ_COMPLETION_RETIREMENT_AND_OWNER_SAMPLES',
    'ORIGINAL_ORDINAL_INPUT_PORTS_DEVICE_PRODUCER_ABSOLUTE_MICROBATCH_CLOCK_AND_RESUME',
    'ALL_EVOLVING_SIGNED_LOSSES_FULL_PHYSICAL_P_M_V_AND_PADDING_EXACT',
    'ORIGINAL_NUMERICAL_MODULE_PAYLOAD_OR_VERIFIED_LITERAL_INTERFACE_RELOCATION',
    'ZERO_DEVICE_NUMERICAL_HOST_SUBMISSIONS_NO_FALLBACK_COMPLETE_UPDATES')
GATE_SOURCES=(
    'runtime/native_public_admission.py','runtime/native_compiler.py',
    'runtime/native_ordinal_inputs.py','runtime/native_ordinal_producer.py',
    'runtime/native_checkpoint_policy.py','runtime/native_typed_checkpoint.py',
    'runtime/native_runtime_artifact.py','runtime/native_capture_owner_families.py')


def _key(owner):return owner.get('module'),owner.get('qualname')
def _same(left,right):
    return json.dumps(left,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(
        right,sort_keys=True,separators=(',',':'),allow_nan=False)


def ordinal_engine_selector_matches(owner,rule):
    expected={ENGINE:dict(numerical_contract=None,centered_norm_contract=None),
        BLOCK:dict(numerical_contract=None),EDGES:{}}
    roles={ENGINE:'training_composition',BLOCK:'decoder_composition',EDGES:'input_output_composition'}
    return(rule.get('family')==FAMILY and _key(owner)in CLASSES
        and owner.get('role')==roles[_key(owner)]
        and _same(owner.get('selector'),expected[_key(owner)])
        and owner.get('actual_expression')is None and owner.get('actual_caller_graph')is None
        and rule.get('requires_actual_independently_reviewed_child_composition')is True
        and tuple(rule.get('required_instance_gates',()))==REQUIRED_INSTANCE_GATES)


def _required(report,schema,key):
    if not isinstance(report,dict)or report.get('schema')!=schema or not report.get(key):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Missing actual child composition: '+schema)
    return report[key]


def _ordinal_frames(document,*,batch,buckets,controller):
    if document.get('schema')!='NATIVE_OBSERVED_ORDINAL_INPUTS_V1'or not document.get('frames'):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual original ordinal input frames missing')
    previous=None
    for frame in document['frames']:
        if (frame.get('schema')!='NATIVE_OBSERVED_ORDINAL_INPUT_FRAME_V1'
                or frame.get('actual_B')!=batch or frame.get('actual_S')not in buckets
                or not _same(frame.get('controller'),controller)):
            raise ValueError('Engine source ordinal controller/batch/bucket changed')
        clock=frame.get('absolute_completed_microsteps');update=frame.get('update');micro=frame.get('micro')
        if any(type(n)is not int for n in(clock,update,micro))or min(clock,micro)<0 or update<1:
            raise ValueError('Engine requires actual absolute source microbatch clocks')
        if previous is not None:
            old_clock,old_update,old_micro=previous
            if (clock!=old_clock+1 or (update,micro)not in
                    ((old_update,old_micro+1),(old_update+1,0))):
                raise ValueError('Source update/microbatch/RNG clocks were omitted or repeated')
        previous=clock,update,micro
        rows=controller['buckets'][str(frame['actual_S'])]
        if len(frame['sites'])!=len(rows):raise ValueError('Original ordinal consumer roster changed')
        for ordinal,(site,row)in enumerate(zip(frame['sites'],rows,strict=True)):
            if (site['ordinal']!=ordinal or site['source_path']!=row['path']
                    or site['probability']!=row['probability']
                    or site['coefficient_shape']!=list(row['shape'])):
                raise ValueError('Source original site order/shape/probability differs')
    return dict(frames=len(document['frames']),initial_absolute_microstep=document['frames'][0]['absolute_completed_microsteps'],
        terminal_absolute_microstep=document['frames'][-1]['absolute_completed_microsteps']+1,
        original_controller_and_all_source_ordinal_sites_verified=True,
        device_producer_or_resume_execution_NOT_proven_by_metadata=True)


def _actual_mixed_clip_scope(mixed_clip,reductions,optimizer_rows):
    """Consume the already fixed-verified clip relation; never invent work.

    Disabled clipping is the exact original typed raw tuple identity. It has
    no norm/coefficient/raw publisher. Active clipping retains every existing
    independent scalar/reduction/publication requirement in its own verifier.
    """
    disabled=isinstance(mixed_clip,dict)and mixed_clip.get('disabled_is_original_raw_passthrough')is True
    if disabled:
        relation=mixed_clip.get('original_logical_order_and_typed_regions',{})
        lanes=mixed_clip.get('lanes',[])
        if (mixed_clip.get('schema')!='REVIEWED_SOURCE_MIXED_LOGICAL_CLIP_COMPOSITION_V1'
                or not mixed_clip.get('matched_owner_family')
                or 'actual_live_maximum'not in mixed_clip or mixed_clip['actual_live_maximum']is not None
                or mixed_clip.get('independent_reference_scope')!='SOURCE_EXACT_DISABLED_RAW_GRADIENT_TUPLE_IDENTITY_ONLY'
                or mixed_clip.get('actual_typed_observation_and_artifact_qualification_bound')is not True
                or mixed_clip.get('historical_14202_full_physical_failure_UNWAIVED')is not True
                or mixed_clip.get('actual_Source_native_full_physical_words_loss_CQ_ownership_still_required')is not True
                or mixed_clip.get('whole_model_optimizer_lifecycle_or_physical_peak_acceptance')is not False
                or relation.get('contract')!='SOURCE_EXACT_DISABLED_RAW_GRADIENT_TUPLE_IDENTITY_V1'
                or relation.get('original_parameter_order_and_typed_region_bijection_verified')is not True
                or relation.get('no_norm_coefficient_or_publication_executed')is not True
                or relation.get('actual_Source_native_full_physical_state_gates_still_required')is not True
                or not lanes or {row.get('dtype')for row in lanes}!={row['dtype']for row in optimizer_rows}
                or any(row.get('raw_publication_operations')!=[]for row in lanes)):
            fail('NATIVE_OWNER_CAPABILITY_PENDING','Disabled mixed clipping lacks its actual fixed typed identity relation')
        return dict(contract='SOURCE_EXACT_DISABLED_RAW_GRADIENT_TUPLE_IDENTITY_V1',
            actual_live_maximum=None,no_norm_coefficient_or_raw_publisher_required=True,
            historical_14202_full_physical_failure_UNWAIVED=True)
    # An observed disabled selection may not fall through to an unrelated
    # active reduction receipt from another owner in the same program.
    if isinstance(mixed_clip,dict)and mixed_clip.get('actual_live_maximum','MISSING')is None:
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual disabled clip identity certificate missing')
    if not reductions or not any(row.get('relation',{}).get(
            'original_scalar_order_and_typed_region_bijection_verified')is True for row in reductions):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual active mixed clipping reduction relation missing')
    return dict(contract='ORIGINAL_ACTIVE_SOURCE_TYPED_MIXED_CLIPPING_WITH_REVIEWED_REDUCTION_AND_PUBLISHERS',
        actual_fixed_clip_family_and_physical_state_gates_still_required=True)


def _endpoint_children(endpoints,trainable_endpoints):
    frozen=[]if endpoints is None else _required(endpoints,'REVIEWED_LITERAL_BF16_SOURCE_MODULE_COMPOSITION_V1','compositions')
    typed=[]
    if trainable_endpoints is not None:
        typed=_required(trainable_endpoints,'REVIEWED_BF16_TRAINABLE_MODULE_COMPOSITION_V1','modules')
        if (trainable_endpoints.get('all_gradients_keep_source_names_shapes_dtypes')is not True
                or trainable_endpoints.get('Source_transport_is_independent_math')is not False
                or trainable_endpoints.get('FP32_base_qualification_granted')is not False
                or trainable_endpoints.get('physical_and_final_full_state_lifecycle_guards_still_required')is not True):
            fail('NATIVE_OWNER_CAPABILITY_PENDING','Typed endpoint requires its actual source-parameter/physical-instance relation')
        for row in typed:
            if (row.get('actual_named_parameter_and_dtype_layout_verified')is not True
                    or not row.get('parameter_name')or not row.get('owner_families')
                    or row.get('relation',{}).get('full_graph_verified')is not True
                    or row['relation'].get('model_or_graphSHA_or_geometry_allowlists')is not False):
                fail('NATIVE_OWNER_CAPABILITY_PENDING','Typed endpoint is not an actual complete graph/parameter/child proof')
    if not frozen and not typed:fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual input/output child composition missing')
    return frozen,typed


def _qualified_endpoint(kind,*,batch,bucket,hidden,epsilon,frozen,typed,hidden_dtype):
    for row in frozen:
        relation=row['relation']
        if (relation['kind']==kind and relation['batch']==batch and relation['sequence']==bucket
                and relation['hidden']==hidden and row.get('owner_families')
                and row.get('actual_complete_parent_child_math_relation_verified')is True
                and (kind!='norm_head'or relation['epsilon']==epsilon)):
            return dict(schema='REVIEWED_LITERAL_BF16_SOURCE_MODULE_COMPOSITION_V1',kind=kind)
    expected_role='input_output.inputs'if kind=='frozen_prefix'else'input_output.outputs'
    for row in typed:
        relation=row['relation'];actual=relation['kind']
        eligible=(actual=='trainable_embedding'if kind=='frozen_prefix'else actual in(
            'trainable_BF16_linear_FP32_caller','highlevel_source_norm_trainable_mixed_head_metadata'))
        if (not eligible or row['role']!=expected_role or relation['batch']!=batch
                or relation['sequence']!=bucket or relation['hidden']!=hidden):continue
        # A BF16 embedding alone is not a promoted FP32 input boundary.
        # Only an independently reviewed actual dtype-producing graph may
        # satisfy the engine; never manufacture a cast or relabel a report.
        required_dtype=hidden_dtype if kind=='frozen_prefix'else'torch.float32'
        if relation.get('actual_output_dtype')!=required_dtype:continue
        if kind=='norm_head'and relation.get('epsilon')!=epsilon:continue
        return dict(schema='REVIEWED_BF16_TRAINABLE_MODULE_COMPOSITION_V1',kind=actual,role=row['role'],
            parameter_name=row['parameter_name'],actual_output_dtype=required_dtype,
            actual_typed_parameter_and_complete_child_graph_join=True)
    fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual bucket prefix/head typed graph/precision/child family missing')


def verify_ordinal_engine_composition(owners,rules,*,source_result,ordinal_document,
        norms,projections,attention,optimizers,endpoints,reductions,current_source_files,mixed_clip=None,trainable_endpoints=None):
    selected=[row for row in owners if _key(row)in CLASSES]
    if not selected:return None
    engines=[row for row in selected if _key(row)==ENGINE]
    blocks=[row for row in selected if _key(row)==BLOCK]
    edges=[row for row in selected if _key(row)==EDGES]
    if len(engines)!=1 or len(edges)!=1 or not blocks:
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual unique engine/edges and decoder blocks missing')
    matched=[]
    for owner in selected:
        candidates=[rule for rule in rules if rule.get('module')==owner['module']
            and rule.get('qualname')==owner['qualname']and ordinal_engine_selector_matches(owner,rule)
            and rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER']
        if not candidates:fail('NATIVE_OWNER_CAPABILITY_PENDING','Original ordinal source composition awaits review')
        rule=candidates[0];seals=rule.get('implementation_sources',{});gates=rule.get('instance_gate_sources',{})
        if (not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                or rule.get('Source_transport_is_independent_numerical_reference')is not False
                or any(current_source_files.get(name)!=value for name,value in seals.items())
                or set(gates)!=set(GATE_SOURCES)
                or any(current_source_files.get(name)!=value for name,value in gates.items())
                or any(seals.get(base['source'])!=base['source_sha256']for base in owner['implementation_mro'])):
            fail('NATIVE_OWNER_CAPABILITY_PENDING','Engine source/child dispatch or mandatory instance gate changed')
        matched.append(rule['id'])
    execution=source_result['execution'];profile=execution['native_owner_provenance']
    if (execution.get('fallback')is not None or profile.get('decoder_autograd')is not False
            or profile.get('hidden_dtype')!='torch.float32'
            or profile.get('optimizer_authority')!='one_packed_SOURCE_TYPED_PLURAL_p_m_v'):
        raise ValueError('Ordinal engine changed fallback/decoder precision/sole optimizer authority')
    output=profile.get('actual_output',{})
    if output.get('full_raw_fp32_logits')is not True or output.get('actual_outer_scalar_phases')!=[]:
        raise ValueError('Module loss must consume the original untransformed full FP32 logits')
    layers=profile['layers'];batch=profile['batch_size']
    if type(batch)is not int or batch<1 or len(layers)!=len(blocks)or not layers:
        raise ValueError('Actual decoder source layer/block roster changed')
    if [row['layer']for row in layers]!=list(range(len(layers))):
        raise ValueError('Actual source decoder order changed')
    bucket_census=profile['projection_destination_census']['constructed_buckets']
    buckets={int(key)for key in bucket_census}
    norm_rows=_required(norms,'REVIEWED_ORIGINAL_HIGHLEVEL_SOURCE_NORM_COMPOSITION_V1','owners')
    projection_rows=_required(projections,'REVIEWED_ORIGINAL_CONV1D_SOURCE_PROJECTION_COMPOSITION_V1','projections')
    attention_rows=_required(attention,'REVIEWED_ORIGINAL_ORDINAL_ATTENTION_PARENT_COMPOSITION_V1','owners')
    optimizer_rows=_required(optimizers,'REVIEWED_SOURCE_TYPED_SCHEDULED_ADAMW_COMPOSITION_V1','lanes')
    endpoint_rows,typed_endpoint_rows=_endpoint_children(endpoints,trainable_endpoints)
    if (sum(row.get('role')=='gradient_processing'for row in owners)!=1
            or sum(row.get('role')=='optimizer'for row in owners)!=len(optimizer_rows)):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Current actual selection omits its clipping/optimizer child owners')
    if ({row['dtype']for row in optimizer_rows}!={'torch.bfloat16','torch.float32'}
            or optimizers.get('layout_is_complete_original_typed_p_m_v')is not True):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual complete mixed typed optimizer children missing')
    clip_scope=_actual_mixed_clip_scope(mixed_clip,reductions,optimizer_rows)
    controller=profile['dropout']
    if (controller.get('rng_contract')!='original-tt-lifted-ordinal-fp32-inputs-v1'
            or set(map(int,controller.get('buckets',{})))!=buckets):
        raise ValueError('Engine source ordinal RNG/bucket authority changed')
    ordinal=_ordinal_frames(ordinal_document,batch=batch,buckets=buckets,controller=controller)
    joined=[]
    for bucket in sorted(buckets):
        if type(bucket)is not int or bucket<=0:raise ValueError('Invalid actual physical bucket')
        if len(bucket_census[str(bucket)])!=len(layers):raise ValueError('Bucket decoder roster differs')
        first_hidden=last_hidden=None
        for layer in layers:
            index=layer['layer'];layout=layer['layout'];heads=layout['query_heads'];dimension=layout['head_dimension'];hidden=heads*dimension
            if (layout.get('ordering')!='concat_qkv'or layout.get('kv_heads')!=heads
                    or layout.get('partitions')!=1
                    or layer['residual_tree']!=['add',['add',['attention'],['input']],['mlp']]
                    or set(layer['norm_epsilon'])!={'input','post'}
                    or layer['norm_epsilon']['input']!=layer['norm_epsilon']['post']
                    or not math.isfinite(layer['norm_epsilon']['input'])or layer['norm_epsilon']['input']<=0):
                raise ValueError('Fused-QKV source residual/norm/layout semantics changed')
            if last_hidden is not None and hidden!=last_hidden:
                raise ValueError('Actual consecutive decoder source feature dimensions differ')
            if first_hidden is None:first_hidden=hidden
            last_hidden=hidden
            expected=bucket_census[str(bucket)][index]['projections']
            if set(expected)!={'qkv','o','up','down'}:raise ValueError('Original source projection roles differ')
            shaped=[]
            for role in('qkv','o','up','down'):
                port=expected[role]
                options=[row for row in projection_rows if row['relation']['batch_size']==batch
                    and row['relation']['sequence']==bucket and row['relation']['inputs']==port['inputs']
                    and row['relation']['outputs']==port['outputs']and row['relation']['rank']==port['logical_rank']
                    and row.get('families')and row.get('actual_original_owner_and_replay_child_records_required')is True]
                if not options:fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual bucket projection lacks reviewed full source graph')
                shaped.append((port['inputs'],port['outputs']))
            if (shaped[0]!=(hidden,3*hidden)or shaped[1]!=(hidden,hidden)
                    or shaped[2][0]!=hidden or shaped[3][1]!=hidden or shaped[2][1]!=shaped[3][0]):
                raise ValueError('Original Q/K/V/MLP source dimensions no longer compose')
            parents=[instance for row in attention_rows for instance in row['actual_parent_instances']
                if instance['bucket']==bucket and instance['layer']==index]
            if (len(parents)!=1 or parents[0]['source_geometry']['batch_size']!=batch
                    or parents[0]['source_geometry']['heads']!=heads
                    or parents[0]['source_geometry']['tokens']!=bucket
                    or parents[0]['source_geometry']['dimension']!=dimension):
                fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual block attention lacks same-geometry independent phase families')
            phases=parents[0]['actual_phase_programs']
            if (len(phases)!=4 or {row['phase']for row in phases}!={'forward','row_correction','dq','dkdv'}
                    or any(not row['actual_operations']for row in phases)):
                fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual attention four-phase owner closure missing')
            joined.append(dict(bucket=bucket,layer=index,hidden=hidden,heads=heads,dimension=dimension,
                intermediate=shaped[2][1],actual_attention_phase_programs=parents[0]['actual_phase_programs']))
        for kind in('frozen_prefix','norm_head'):
            _qualified_endpoint(kind,batch=batch,bucket=bucket,
                hidden=first_hidden if kind=='frozen_prefix'else last_hidden,
                epsilon=output['actual_final_norm_epsilon'],frozen=endpoint_rows,typed=typed_endpoint_rows,
                hidden_dtype=profile['hidden_dtype'])
    for rows in profile.get('actual_source_trainable_ordinal_norms',{}).values():
        for source_norm in rows:
            if not any(row['actual_parameter_names']==source_norm['parameter_names']
                    and row['actual_input_shape']==source_norm['input_shape']
                    and row['actual_epsilon']==source_norm['epsilon']for row in norm_rows):
                fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual trainable decoder norm missing independent joint VJP family')
    return dict(schema='REVIEWED_ORIGINAL_ORDINAL_ENGINE_SOURCE_COMPOSITION_V1',
        status='MATHEMATICAL_CHILD_COMPOSITION_REVIEWED_INSTANCE_GATES_REQUIRED',families=matched,
        actual_bucket_layers=joined,source_ordinal_metadata=ordinal,actual_gradient_processing_relation=clip_scope,
        independently_verified_typed_endpoint_compositions=typed_endpoint_rows,
        independent_child_families_required=['Norm','Projection','Attention','Clip','AdamW','Prefix','Head'],
        required_instance_gates=list(REQUIRED_INSTANCE_GATES),
        source_payload_continuity_must_pass_existing_verify_prepared_source_numerics=True,
        physical_RNG_full_signed_state_and_completion_must_pass_existing_Native_promotion_and_launch=True,
        physical_or_instance_or_FULL_acceptance_granted=False,exact_peak_memory='UNKNOWN',
        model_architecture_names_and_R_B_S_whitelists_used=False)

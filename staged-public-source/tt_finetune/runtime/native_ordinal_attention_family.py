"""Join unchanged ordinal attention parents to actual qualified phase programs."""
from dataclasses import replace
from types import SimpleNamespace

from .native_owner_families import _metadata,fail

FAMILY='ORIGINAL_ORDINAL_FP32_ATTENTION_PARENT_COMPOSITION_V1'
SCHEMA='REVIEWED_ORIGINAL_ORDINAL_ATTENTION_PARENT_COMPOSITION_V1'
CLASSES={('tt_finetune.runtime.dense_ordinal_mha_attention','DenseOrdinalMHAAttention'):'MHA',
    ('tt_finetune.runtime.dense_ordinal_mqa_attention','DenseOrdinalMQAAttention'):'MQA'}
RNG='original-tt-lifted-ordinal-fp32-inputs-v1'


def ordinal_attention_selector_matches(owner,rule):
    return((owner.get('module'),owner.get('qualname'))in CLASSES
        and rule.get('selector_contract')=='ORIGINAL_FP32_ORDINAL_MHA_OR_MQA_PARENT_V1'
        and owner.get('selector')=={})


def verify_ordinal_attention_parent_composition(owners,rules,*,source_result,census,
        reviewed_custom,ordinal_document,current_source_files):
    selected=[row for row in owners if(row.get('module'),row.get('qualname'))in CLASSES]
    if not selected:return None
    from .dense_ordinal_mha_attention import OrdinalMHAPlan
    from .dense_ordinal_mqa_attention import OrdinalMQAPlan
    from .training_dropout import DropoutMaskController
    from .dense_promoted_dropout import SEED_OFFSET
    from ..kernels.tt_lang_two_axis_ordinal_mqa import OrdinalMQABackwardPlan
    from ..kernels.tt_lang_compact_ordinal_attention_mask import CompactOrdinalAttentionMaskPlan
    provenance=source_result['execution']['native_owner_provenance']
    typed=provenance['two_axis_typed_attention'];dropout=provenance['dropout']
    if(typed.get('selected_memory_policy')!='two_axis_ordinal_candidate'
            or dropout.get('rng_contract')!=RNG or dropout.get('dtype')!='torch.float32'
            or dropout.get('seed_offset')!=SEED_OFFSET
            or ordinal_document.get('schema')!='NATIVE_OBSERVED_ORDINAL_INPUTS_V1'):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Original ordinal parent input/precision policy differs')
    reviewed={row['operation_id']:row['families']for row in reviewed_custom}
    phases=[]
    for op in census['used_operations']:
        if not any(r.get('family')=='ORIGINAL_ORDINAL_COMPACT_MASK_MHA_MQA_V1'for r in reviewed.get(op['operation_id'],())):continue
        for plan in op['implementation']['constructor_plans']:
            if plan['type']=='tt_finetune.kernels.tt_lang_compact_ordinal_attention_mask.CompactOrdinalAttentionMaskPlan':
                phases.append((plan['fields'],op['operation_id']))
    results=[]
    observed_layers={row['layer']:row for row in provenance['layers']}
    for owner in selected:
        kind=CLASSES[(owner['module'],owner['qualname'])]
        matching=[r for r in rules if r.get('family')==FAMILY and r.get('module')==owner['module']
            and r.get('qualname')==owner['qualname']and ordinal_attention_selector_matches(owner,r)
            and r.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER']
        if not matching:fail('NATIVE_OWNER_CAPABILITY_PENDING','Original ordinal attention parent source family awaits review')
        rule=matching[0];seals=rule.get('implementation_sources',{})
        if(not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                or rule.get('Source_transport_is_independent_numerical_reference')is not False
                or any(current_source_files.get(k)!=v for k,v in seals.items())
                or any(seals.get(b['source'])!=b['source_sha256']for b in owner['implementation_mro'])
                or dropout.get('original_seed_code_sha256')!=rule.get('original_seed_code_sha256')):
            fail('NATIVE_OWNER_CAPABILITY_PENDING','Original ordinal parent inherited source/RNG authority changed')
        matched=[]
        for sequence,bucket in typed['buckets'].items():
            if len(bucket['layers'])!=len(provenance['layers']):raise ValueError('Original source attention layer order changed')
            for source_layer_index,layer in enumerate(bucket['layers']):
                actual=layer['attention'];wanted=('original_ordinal_FP32_headwise_MHA_two_axis_v1'if kind=='MHA'
                    else'original_ordinal_FP32_flattened_MQA_two_axis_v1')
                if actual.get('contract')!=wanted:continue
                geometry=dict(actual['geometry']);geometry.setdefault('batch_size',1)
                plan=(OrdinalMHAPlan if kind=='MHA'else OrdinalMQAPlan)(**geometry)
                if int(sequence)!=plan.tokens or actual.get('original_stochastic_input_contract')!=RNG:
                    raise ValueError('Actual ordinal parent geometry/RNG source changed')
                if kind=='MHA'and(actual.get('independent_example_head_groups')!=plan.batch_size*plan.heads
                        or actual.get('KV_reduction')!='one_S_reduction_per_example_per_head'
                        or actual.get('KV_shared_between_heads')is not False):
                    raise ValueError('MHA independent head grouping changed its K/V reduction')
                source_layer=provenance['layers'][source_layer_index]
                observed=source_layer['attention'];probability=observed.get('probability_dropout',{})
                if(observed.get('score_scale_operations')!=[['div',plan.divisor,'torch.float32']]
                        or observed.get('query_scale_operations')!=[]
                        or any(observed.get(key)!='torch.float32'for key in('score_operand_dtype','score_output_dtype',
                            'probability_dtype','softmax_input_dtype','softmax_output_dtype'))
                        or probability.get('probability')!=plan.probability or probability.get('dtype')!='torch.float32'
                        or probability.get('boundary')!='fp32_coefficient_then_product' or probability.get('rng_contract')!=RNG):
                    raise ValueError('Original source scalar/order/precision/probability consumer differs')
                site=dropout['buckets'][sequence][plan.ordinal]
                if(site['path']!=plan.path or site['shape']!=[plan.batch_size,plan.heads,plan.tokens,plan.tokens]
                        or site['probability']!=plan.probability):
                    raise ValueError('Ordinal parent does not bind its exact original consumer roster')
                expected=[CompactOrdinalAttentionMaskPlan(plan.forward_plan,plan.batch_size,plan.heads)]
                expected.extend(CompactOrdinalAttentionMaskPlan(OrdinalMQABackwardPlan(plan.geometry,phase,
                    plan.forward_plan.qkv_dtype,plan.probability,plan.divisor),plan.batch_size,plan.heads)
                    for phase in('row_correction','dq','dkdv'))
                operations=[]
                for value in expected:
                    fields=_metadata(value)['fields']
                    matches=[operation for actual_fields,operation in phases if actual_fields==fields]
                    if not matches:raise ValueError('Original ordinal parent lacks an actually-used qualified phase program')
                    operations.append(dict(phase=value.phase,actual_operations=sorted(set(matches))))
                frames=[]
                for frame in ordinal_document['frames']:
                    if(frame['actual_B'],frame['actual_S'])!=(plan.batch_size,plan.tokens):continue
                    controller=frame['controller']
                    if any(controller.get(k)!=dropout.get(k)for k in('rng_contract','seed','seed_offset','torch_version',
                            'original_seed_code_sha256','consumer_signature')):
                        raise ValueError('Actual original ordinal frame controller changed')
                    matches=[s for s in frame['sites']if s['ordinal']==plan.ordinal and s['source_path']==plan.path]
                    if len(matches)!=1:raise ValueError('Actual MT input has ambiguous original ordinal consumer')
                    source=matches[0];state=source['input'];clock=state['frame']
                    seed=DropoutMaskController._seed_for(SimpleNamespace(seed=clock['seed']+SEED_OFFSET,
                        micro_step=clock['microstep']),plan.ordinal)
                    if(source.get('role')!='probability'or source.get('semantic')!='ATTENTION_PROBABILITY_MT_STATE_PAGES'
                            or source['coefficient_shape']!=site['shape']or source['probability']!=plan.probability
                            or state.get('original_rng_contract')!=RNG or clock.get('training')is not True
                            or clock['seed']!=dropout['seed']or clock['microstep']!=frame['absolute_completed_microsteps']
                            or state.get('consumer_signature')!=dropout['consumer_signature']
                            or state.get('original_site_seed')!=seed):
                        raise ValueError('Ordinal MT source seed/microstep/consumer input differs')
                    frames.append(dict(update=frame['update'],micro=frame['micro'],original_microstep=clock['microstep']))
                if not frames:raise ValueError('Parent attention has no actual evolving original MT input frame')
                matched.append(dict(bucket=int(sequence),layer=source_layer['layer'],source_geometry=geometry,
                    actual_phase_programs=operations,original_input_frames=frames))
        if not matched:raise ValueError('Selected ordinal Python parent has no complete actual source/program relation')
        results.append(dict(actual_owner_module=owner['module'],actual_owner_class=owner['qualname'],
            matched_family=rule['id'],actual_parent_instances=matched))
    return dict(schema=SCHEMA,owners=results,
        original_scalar_precision_reduction_and_MT_input_relations_verified=True,
        actual_completed_context_and_saved_generation_guards_unchanged=True,
        component_evidence_is_NOT_Source_native_transport=True,
        actual_Source_native_full_state_loss_and_CQ_ownership_still_required=True,
        no_model_name_R_B_S_or_path_allowlist=True,exact_peak_memory='UNKNOWN')

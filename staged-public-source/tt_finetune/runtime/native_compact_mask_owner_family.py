"""Current original-ordinal compact-mask family, not a geometry allowlist."""
from dataclasses import fields
import json
from pathlib import Path

from .native_owner_families import fail,sha
from .native_used_owner_census import artifact_programs


def _plan(document):
    import torch
    from ..kernels.tt_lang_compact_ordinal_attention_mask import CompactOrdinalAttentionMaskPlan
    from ..kernels.tt_lang_two_axis_ordinal_mqa import OrdinalMQAForwardPlan,OrdinalMQABackwardPlan
    from ..kernels.tt_lang_two_axis_flattened_mqa import FlattenedMQAGeometry
    types={cls.__module__+'.'+cls.__qualname__:cls for cls in(
        CompactOrdinalAttentionMaskPlan,OrdinalMQAForwardPlan,OrdinalMQABackwardPlan,FlattenedMQAGeometry)}
    def decode(value):
        if isinstance(value,dict):
            if set(value)=={'torch_dtype'}:
                if value['torch_dtype']!='torch.float32':raise ValueError('Ordinal parent requires its actual internal FP32 inputs')
                return torch.float32
            if 'type'in value and'fields'in value:
                cls=types.get(value['type'])
                if cls is None or set(value['fields'])!={item.name for item in fields(cls)}:
                    raise ValueError('Ordinal compact mask has a different constructor/type roster')
                return cls(**{key:decode(item)for key,item in value['fields'].items()})
            raise ValueError('Unrepresented ordinal parent constructor metadata')
        if isinstance(value,list):return tuple(decode(item)for item in value)
        return value
    result=decode(document)
    if type(result)is not CompactOrdinalAttentionMaskPlan:raise ValueError('Actual compact-mask root constructor missing')
    return result


def verify_compact_mask_owner(record,rule,*,current_source_files):
    if (rule.get('family')!='ORIGINAL_ORDINAL_COMPACT_MASK_MHA_MQA_V1'
            or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Compact mask lacks its independently reviewed MHA/MQA source family')
    seals=rule['implementation_sources']
    if not seals or any(current_source_files.get(name)!=value for name,value in seals.items()):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Compact mask numerical-generator dependency changed')
    impl=record['implementation']
    if any(name not in seals or seals[name]!=value for name,value in impl.get('source_files',{}).items()):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Compact mask captured an unreviewed source helper')
    module='tt_finetune.kernels.tt_lang_compact_ordinal_attention_mask'
    plans=[value for value in impl['constructor_plans']if value['type']==module+'.CompactOrdinalAttentionMaskPlan']
    if len(plans)!=1 or not plans[0].get('existing_constructor_validation_passed'):
        raise ValueError('Actual compact mask omitted its original typed parent/phase constructor')
    if plans[0]['source_sha256']!=seals.get('kernels/tt_lang_compact_ordinal_attention_mask.py'):
        raise ValueError('Actual compact-mask constructor source differs')
    plan=_plan(plans[0]);parent=plan.parent
    if not any(row['module']==module and row['qualname']=='build_compact_ordinal_attention_mask.<locals>.entry'
               and row['function_source_sha256']in rule['entry_function_source_sha256']for row in impl['functions']):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual compact-mask registry entry differs')
    if plan.forward:
        shapes=[parent.vector_shape,parent.kv_shape,parent.kv_shape,parent.seed_shape,plan.context_shape,
            parent.vector_shape,parent.statistics_shape,parent.statistics_shape]
        dtypes=['f32']*3+['i32']+['f32']*4
    else:
        shapes=[parent.vector_shape,parent.kv_shape,parent.kv_shape,parent.vector_shape,parent.statistics_shape,
            parent.statistics_shape,parent.seed_shape]
        if plan.phase!='row_correction':shapes.append(parent.statistics_shape)
        shapes.append(plan.context_shape)
        shapes.extend([parent.statistics_shape]if plan.phase=='row_correction'else[parent.vector_shape]if plan.phase=='dq'else[parent.kv_shape,parent.kv_shape])
        dtypes=['f32']*6+['i32']+['f32']*(len(shapes)-7)
    ports=record['observation']['ports'];roles=list(plan.arg_roles)
    if (record['arg_roles']!=roles or record['observation']['attributes']['arg_roles'].split(',')!=roles
            or [port['shape']for port in ports]!=[list(value)for value in shapes]
            or [port['dtype']for port in ports]!=dtypes):
        raise ValueError('Compact ordinal mask changed typed Q/K/V/statistic/MT/context/output ports')
    item=record['artifact']
    if sha(item['path'])!=item['sha256']:raise ValueError('Actual compact-mask SDK artifact changed')
    actual=json.loads(Path(item['path']).read_text())
    typed=[dict(shape=port['shape'],dtype='Int32'if port['dtype']=='i32'else'Float32',memory='DRAM')for port in ports]
    expected=artifact_programs(plan.program(),typed)
    if artifact_programs(actual,typed)!=expected:raise ValueError('Compact mask changed the original constructor-rendered numerical program')
    if not record.get('used_generic_indices'):raise ValueError('Unexecuted compact-mask construction is not coverage')
    return dict(family=rule['family'],phase=plan.phase,actual_batch=plan.batch_size,actual_heads=plan.heads,
        actual_physical_tokens=plan.geometry.tokens,actual_head_dimension=plan.geometry.dimension,
        original_causal_WHERE_then_additive_padding_segment_mask_and_causal_only_VJP=True,
        original_parent_and_reduction_constructor_validated=True,full_rendered_program_and_typed_ports_exact=True,
        original_ordinal_RNG_input_and_completed_context_lifetime_require_separate_owners=True,
        no_model_name_or_R_B_S_allowlist=True,physical_peak_unknown=True,independent_OriginalTT_FULL_claimed=False)

"""Exact source HOST row-arange recipe for existing Native initialization.

The observed literal is verified in full. Its original creator/conversion,
per-update reset, mutation/effects and completion lifetimes are unchanged.
The generator runs only in existing HOST preparation; device-owned reset
copies restore its private target between updates without HOST dispatch.
"""
from .native_compiler_plan import _literal_source_row_index

CONTRACT='SOURCE_HOST_INT64_ROW_ARANGE_PORTS_V1'
KIND='source_declared_host_int64_row_arange_v1'


def recipe(plan,event,payload,raw,receipt):
    original=plan['original_literal_integer_initializers'][str(event['call_id'])]
    verified=_literal_source_row_index(payload,raw,shape=tuple(original['shape']))
    if verified!={key:value for key,value in receipt.items()if key not in('step','micro','creator_call','phase')}:
        raise ValueError('Source row-index generator lost its original literal authority')
    if (receipt['step']!=original['step']or event['call_id']!=original['creator_call']
            or event['call_id']!=receipt['creator_call']or event['data_type_enum']!=14
            or len(event['outputs'])!=1 or event['inputs']):
        raise ValueError('Source row-index generator changed its actual creator')
    return dict(kind=KIND,bytes=len(raw),offset=0,sha256=verified['sha256'],
        origin='EXACT_SOURCE_HOST_INT64_ROW_ARANGE;NO_CAPTURED_TRAINING_VALUES',
        source_protocol=CONTRACT,data_type_enum=14,itemsize=8,shape=payload['shape'],stride=payload['stride'],
        start=0,step=1,repeat_rows=payload['shape'][0],columns=payload['shape'][1],
        source_producer=dict(contract=verified['role'],source_capture=plan['original_capture'],
            source_module_input=plan['source_evolving_module_input']['identity'],
            source_call=event['call_id'],observed_step=receipt['step'],observed_micro=original['micro'],
            source_HOST_words_sha256=verified['sha256'],all_original_HOST_bytes_verified=True),
        original_creator_conversion_reset_and_retirement_unchanged=True,
        no_alias_or_readonly_credit=True,
        existing_prelaunch_initializer_and_device_reset_owner=True,
        no_new_HOST_training_critical_path_work=True)

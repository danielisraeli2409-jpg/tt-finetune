"""Completed model-only export recovery; never optimizer resume authority."""
from pathlib import Path
import hashlib
import json
import re

_SCHEMA='NATIVE_COMPLETED_MODEL_EXPORT_BOUNDARY_V1'
_KEY='native_completed_model_export_boundary'
_DERIVED_DATA_FIELDS={'native_resume_identity','native_input_requirements',
    'native_geometry_cadence','native_update_cadence','native_evaluation_descriptor'}


def _hash_document(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _model_words(state):
    import torch
    if not isinstance(state,dict)or not state:
        raise ValueError('Completed export has no saved model parameter roster')
    result=[]
    for name,value in state.items():
        if (not isinstance(name,str)or not name or not isinstance(value,torch.Tensor)
                or value.device.type!='cpu'or value.dtype not in(torch.bfloat16,torch.float32)
                or value.numel()==0):
            raise ValueError('Completed export model parameter type/shape differs')
        flat=value.detach().contiguous().reshape(-1)
        for offset in range(0,flat.numel(),1<<20):
            if not bool(torch.isfinite(flat[offset:offset+(1<<20)]).all()):
                raise ValueError('Completed export model parameter is nonfinite: '+name)
        raw=memoryview(flat.view(torch.uint8).numpy());digest=hashlib.sha256()
        for offset in range(0,len(raw),8<<20):digest.update(raw[offset:offset+(8<<20)])
        result.append(dict(name=name,dtype=str(value.dtype),shape=list(value.shape),sha256=digest.hexdigest()))
    return result


def model_export_seal(payload,*,layout,kind):
    """Called only after the existing completed-state writer copied CPU words."""
    if payload.get('optimizer_state_dict')is not None or kind not in('dense','typed'):
        raise ValueError('Model-only export seal cannot replace optimizer resume authority')
    return _seal_fields(payload,layout=layout,kind=kind,words=_model_words(payload['model_state_dict']))


def _seal_fields(payload,*,layout,kind,words):
    trainer=payload['metrics']['trainer_state'];execution=payload['metrics']['execution_metadata']
    value=dict(schema=_SCHEMA,optimizer_resume_allowed=False,kind=kind,
        step=payload['step'],epoch=payload['epoch'],micro_step=trainer['micro_step'],
        source_layout_sha256=_hash_document(layout),trainer_boundary_sha256=_hash_document(trainer),
        execution_sha256=_hash_document(execution),model_words=words)
    return dict(value,sha256=_hash_document(value))


def is_model_only_checkpoint(path):
    """Dispatch only; this metadata probe grants no completion or resume proof."""
    import torch
    import zipfile
    # Preserve the original trusted legacy stateful reader's formats/types.
    # Native ZIP files need only metadata pages for this dispatch decision.
    payload=torch.load(Path(path),map_location='cpu',weights_only=False,
                       mmap=zipfile.is_zipfile(path))
    return isinstance(payload,dict)and payload.get('optimizer_state_dict')is None


def _source_roster(layout):
    if 'source_typed_optimizer_lanes'in layout:
        from .native_typed_state_layout import SerializedMixedLaneTerminalLayout
        terminal=SerializedMixedLaneTerminalLayout(layout['source_typed_optimizer_lanes']).document()
        result={}
        for lane in terminal['lanes']:
            for region in lane['regions']:
                name=region['parameter_name']
                if name is not None:result[name]=(lane['dtype'],region.get('parameter_shape',region['logical_shape']))
        return [(name,*result[name])for name in terminal['source_global_parameter_order']],terminal,'typed'
    from .native_state_dtype import source_state_precision
    dtype=source_state_precision(layout)['dtype'];result=[]
    for region in layout['regions']:
        name=region['parameter_name']
        if name is not None:result.append((name,dtype,region.get('parameter_shape',region['logical_shape'])))
    if not result or len({name for name,_,_ in result})!=len(result):
        raise ValueError('Completed export source roster omits or duplicates parameters')
    return result,layout,'dense'


def _comparable_request(request):
    from copy import deepcopy
    result=deepcopy(request)
    for name in _DERIVED_DATA_FIELDS:result['data'].pop(name,None)
    return result


def _completed_export_identity(path,*,horizon,expected_request,data_plan,model_only):
    """Validate the shared exact final source/data/execution export boundary.

    Model-only callers additionally require their durable model-word seal.
    Stateful callers first pass unchanged strict optimizer/RNG resume gates.
    Neither result authorizes new training updates.
    """
    import torch
    from .native_input_tape import digest
    from ..native_public import NativePublicBinding
    path=Path(path).expanduser().absolute()
    if path.is_symlink()or not path.is_file():raise ValueError('Completed export checkpoint is absent or redirected')
    before=digest(path);payload=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if (not isinstance(payload,dict) or
            (payload.get('optimizer_state_dict') is None) != model_only):
        raise ValueError('Completed export checkpoint optimizer-presence contract differs')
    step=payload.get('step');epoch=payload.get('epoch');metrics=payload.get('metrics',{})
    trainer=metrics.get('trainer_state',{});execution=metrics.get('execution_metadata',{})
    micro=trainer.get('micro_step');data=trainer.get('prepared_data',{})
    if (type(horizon)is not int or horizon<=0 or type(step)is not int or step!=horizon
            or type(epoch)is not int or epoch<0 or type(micro)is not int or micro<step
            or type(trainer.get('resident_optimizer_step'))is not int or trainer['resident_optimizer_step']!=step
            or data.get('schema')!='tt-native-prepared-data-v1'
            or type(data.get('completed_optimizer_updates'))is not int or data['completed_optimizer_updates']!=step
            or type(data.get('completed_microbatches'))is not int or data['completed_microbatches']!=micro
            or not isinstance(data_plan,str)or re.fullmatch('[0-9a-f]{64}',data_plan)is None
            or data.get('data_plan')!=data_plan or type(data.get('cursor',{}).get('epoch'))is not int
            or data['cursor']['epoch']!=epoch):
        raise ValueError('Model-only export is not the exact completed terminal horizon/data boundary')
    if (execution.get('actual_executor')not in('native_device_owned','native_bounded_resident_regions')
            or execution.get('fallback')is not None or execution.get('all_evolving_updates_complete')is not True):
        raise ValueError('Model-only export lacks completed Native execution metadata')
    binding_path=Path(execution['binding']);binding_raw=binding_path.read_bytes()
    manifest=json.loads(binding_raw)
    if execution.get('numerical_acceptance')!=manifest.get('status'):
        raise ValueError('Completed export numerical source authority differs')
    # Reading an existing candidate's words is not permission to launch it.
    binding=NativePublicBinding(binding_path,manifest,allow_candidate=True);binding.verify()
    if _comparable_request(manifest['request'])!=_comparable_request(expected_request):
        raise ValueError('Completed export model/training/data request changed')
    program_identity=execution.get('program',{})
    if (type(manifest.get('initial_optimizer_step',0))is not int or manifest.get('initial_optimizer_step',0)<0
            or execution.get('runtime')!=manifest['runtime']or program_identity.get('template')!=manifest['template']
            or type(program_identity.get('steps'))is not int or program_identity['steps']<=0
            or manifest.get('initial_optimizer_step',0)+program_identity['steps']!=step
            or program_identity.get('numerical_instruction_or_initializer_or_state_binding_changes')is not False
            or digest(program_identity['path'])!=program_identity['sha256']):
        raise ValueError('Completed export runtime/program/terminal generation differs')
    layout=json.loads(Path(manifest['state_layout']['path']).read_text())
    roster,sealed_layout,kind=_source_roster(layout)
    words=_model_words(payload.get('model_state_dict'))
    if [(r['name'],r['dtype'],r['shape'])for r in words]!=roster:
        raise ValueError('Completed export saved model differs from the actual source roster')
    if kind=='typed'and payload.get('native_typed_terminal_layout')!=sealed_layout:
        raise ValueError('Completed export original precision layout changed')
    expected_seal=_seal_fields(payload,layout=sealed_layout,kind=kind,words=words)
    if model_only and payload.get(_KEY)!=expected_seal:
        raise ValueError('Completed export model words or saved source boundary seal changed')
    from .native_prepared_data import NativeDataContract
    program=json.loads(Path(program_identity['path']).read_text())
    semantics=manifest['input_semantics']
    contract=NativeDataContract.from_program(program,attention_mask=semantics['attention_mask'],
        capabilities=semantics.get('capabilities',()))
    if data.get('input_contract')!=contract.fingerprint:
        raise ValueError('Completed export prepared input/source contract differs')
    if digest(path)!=before or binding_path.read_bytes()!=binding_raw:
        raise ValueError('Completed export checkpoint/source changed during validation')
    return dict(checkpoint=dict(path=str(path),sha256=before),initial_optimizer_step=step,
        initial_micro_step=micro,prepared_data=data,export_only=True,optimizer_resume_allowed=False,
        **({'saved_model_boundary_sha256':expected_seal['sha256']} if model_only else
           {'completed_export_contract_sha256':expected_seal['sha256']}))


def completed_model_export_identity(path,*,horizon,expected_request,data_plan):
    """Validate the actual sealed model-only final boundary, never resume."""
    return _completed_export_identity(path,horizon=horizon,expected_request=expected_request,
        data_plan=data_plan,model_only=True)


def completed_stateful_export_identity(path,*,horizon,expected_request,data_plan,accumulation):
    """Exact completed-stage export recovery, with unchanged strict AdamW gates.

    A stateful checkpoint's internal clocks alone do not prove that it belongs
    to the current trainer request or prepared dataset. Validate both before
    re-exporting an interrupted final stage. No new updates are authorized.
    """
    from .native_resume import checkpoint_identity
    state = checkpoint_identity(path,accumulation=accumulation)
    boundary = _completed_export_identity(path,horizon=horizon,expected_request=expected_request,
        data_plan=data_plan,model_only=False)
    if (state['checkpoint']!=boundary['checkpoint']
            or state['initial_optimizer_step']!=boundary['initial_optimizer_step']
            or state['initial_micro_step']!=boundary['initial_micro_step']
            or state['prepared_data']!=boundary['prepared_data']):
        raise ValueError('Completed stateful export checkpoint changed during validation')
    return dict(state,export_only=True,optimizer_resume_allowed=False,
        completed_export_contract_sha256=boundary['completed_export_contract_sha256'])


def completed_export_paths(output,adapter):
    """Preserve a partial/stale generated adapter before exact re-export."""
    import os
    import uuid
    output,adapter=Path(output),Path(adapter)
    tag=uuid.uuid4().hex
    archive=None
    if adapter.is_symlink()or(adapter.exists()and not adapter.is_dir()):
        raise ValueError('Completed export target is not an owned generated adapter directory')
    if adapter.exists():
        archive=output/('.preserved-incomplete-export-'+tag)
        os.rename(adapter,archive)
    return output/('export-recovery-'+tag+'.log'),archive

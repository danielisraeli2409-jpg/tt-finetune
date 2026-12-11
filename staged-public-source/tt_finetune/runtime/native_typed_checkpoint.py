"""Plural original-precision optimizer checkpoint transport.

This extends storage/receipt plumbing only. It does not grant the Native C++
writer, restore binding, numerical kernels or a model qualification. Every
original dtype keeps its own physical p/m/v arena, including all padding.
"""
from copy import deepcopy
import hashlib
import math
import os
from pathlib import Path
import uuid

import torch

from .dense_mixed_lane_update import MixedLaneTerminalLayout


CONTRACT='COMPLETE_SOURCE_TYPED_OPTIMIZER_LANES_V1'


def _layout(value):
    from .native_typed_state_layout import SerializedMixedLaneTerminalLayout
    if not isinstance(value,(MixedLaneTerminalLayout,SerializedMixedLaneTerminalLayout)):
        raise ValueError('Plural state transport needs the actual source-typed terminal layout')
    return value.document()


def _signed_equal(left,right):
    return (left.shape==right.shape and left.dtype==right.dtype and
        torch.equal(left.detach().contiguous().reshape(-1).view(torch.uint8),
                    right.detach().contiguous().reshape(-1).view(torch.uint8)))


def _word_hash(value):
    return hashlib.sha256(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _cpu_states(layout,states):
    layout.tensor_payload(states)
    if any(value.device.type!='cpu' or not bool(value.isfinite().all())for value in states):
        raise ValueError('Checkpoint serialization needs already-completed finite CPU physical states; it never transfers live device state')


def decode_completed_typed_state(directory,report,*,terminal_layout):
    """Read actual CQ-completed plural exports through the old word decoder.

    The C++ owner must independently implement this receipt and all real
    state exports. A Python-created document is not hardware completion proof.
    No lane may be omitted, cast, replaced by logical-only data or mixed with
    a stale update generation.
    """
    from .native_checkpoint import _decode_state_words
    from .native_loss_ledger import decode_completed_losses
    manifest=_layout(terminal_layout)
    count=report.get('model_training_steps');record=report.get('terminal_state_exports')
    if (report.get('worker_status')!='completed' or report.get('device_closed')is not True
            or type(count)is not int or count<=0 or report.get('device_epoch_counter_after_execution')!=count
            or report.get('terminal_state_export')is not None
            or not isinstance(record,dict)or record.get('contract')!=CONTRACT
            or record.get('source_identity')!=manifest['source_identity']
            or record.get('terminal_layout_sha256')!=manifest['sha256']
            or record.get('observed_after_real_terminal_CQ_completion')is not True):
        raise ValueError('Typed Native checkpoint needs one actual completed source generation and exact plural layout')
    records=record.get('lanes')
    if not isinstance(records,list)or len(records)!=len(manifest['lanes']):
        raise ValueError('Typed terminal export omits or adds an original precision lane')
    root=Path(directory)
    states=[];evidence=[]
    formats={'torch.bfloat16':(torch.bfloat16,torch.int16,2,2,'TILE32_FACE16_BF16_WORDS'),
             'torch.float32':(torch.float32,torch.int32,4,0,'TILE32_FACE16_FP32_WORDS')}
    for expected,actual in zip(manifest['lanes'],records,strict=True):
        dtype,word_dtype,width,code,physical_layout=formats[expected['dtype']]
        filename=f"NATIVE_STEP_WORDS.bin.TERMINAL_STATE.lane_{expected['lane']}.bin"
        if (not isinstance(actual,dict)or actual.get('lane')!=expected['lane']
                or actual.get('parameter_names')!=expected['parameter_names']
                or actual.get('shape')!=expected['shape']or actual.get('dtype')!=expected['dtype']
                or actual.get('file')!=filename or actual.get('layout')!=physical_layout
                or actual.get('data_type_enum')!=code or actual.get('itemsize')!=width
                or actual.get('physical_page_bytes')!=1024*width
                or actual.get('bytes')!=math.prod(expected['shape'])*width
                or actual.get('steps')!=count or actual.get('all_physical_words_finite')is not True
                or actual.get('observed_after_real_terminal_CQ_completion')is not True):
            raise ValueError('Typed terminal lane differs from its original precision, physical layout or completed generation')
        path=root/filename
        if path.is_symlink()or path.stat().st_size!=actual['bytes']:
            raise ValueError('Typed terminal lane physical words are truncated or redirected')
        value=_decode_state_words(path,expected['shape'],dtype,word_dtype)
        with path.open('rb')as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        states.append(value);evidence.append(dict(path=str(path),sha256=digest,receipt=deepcopy(actual)))
    states=tuple(states);_cpu_states(terminal_layout,states)
    boundaries=report.get('boundary_checks',[])
    if len(boundaries)!=count:raise ValueError('Typed Native loss ledger has an incomplete update count')
    with(root/'NATIVE_STEP_WORDS.bin').open('rb')as stream:
        losses=decode_completed_losses(stream,boundaries,count=count)
    return states,losses,dict(contract=CONTRACT,terminal_layout=manifest,lanes=evidence,
        Native_writer_reader_resume_qualified=False)


def save_typed_checkpoint(path,*,optimizer_states,terminal_layout,step,epoch,
                          trainer_state,execution,optimizer_metadata=None,save_optimizer_state=True):
    """Publish one original-compatible model dict plus plural physical state.

    The caller owns completed-device/RNG/data-plan boundary validation. This
    function cannot synchronize devices and never reads a live device tensor.
    Both model and optimizer planes are copied as words without conversion.
    """
    manifest=_layout(terminal_layout)
    if (type(step)is not int or step<=0 or type(epoch)is not int or epoch<0
            or not isinstance(trainer_state,dict)or type(trainer_state.get('micro_step'))is not int
            or trainer_state['micro_step']<step or type(save_optimizer_state)is not bool):
        raise ValueError('Typed checkpoint needs completed update and microbatch clocks')
    _cpu_states(terminal_layout,optimizer_states)
    parameters=terminal_layout.logical_planes(optimizer_states)[0]
    model_state={name:value.contiguous().clone()for name,value in parameters.items()}
    metadata=None
    if save_optimizer_state:
        metadata=deepcopy({}if optimizer_metadata is None else optimizer_metadata)
        if not isinstance(metadata,dict):raise ValueError('Typed optimizer metadata must be a source document')
        if any(name in metadata for name in('optimizer_state','optimizer_state_lanes','optimizer_state_lane_sha256','native_typed_terminal_layout')):
            raise ValueError('Source metadata cannot replace plural physical state authority')
        if 'dense_dropout_state'in metadata:
            if not isinstance(metadata['dense_dropout_state'],dict):
                raise ValueError('Typed checkpoint source RNG state must retain its original document')
            metadata['dense_dropout_state']['microstep']=trainer_state['micro_step']
        metadata.update(native_typed_terminal_layout=manifest,
            optimizer_state_lanes={key:value.contiguous().clone()
                for key,value in terminal_layout.tensor_payload(optimizer_states).items()},
            optimizer_state_lane_sha256={key:_word_hash(value)
                for key,value in terminal_layout.tensor_payload(optimizer_states).items()},
            optimizer_step=step,learning_rate_index=step,completed_micro_steps=trainer_state['micro_step'])
    payload=dict(step=step,epoch=epoch,model_state_dict=model_state,optimizer_state_dict=metadata,
        metrics=dict(trainer_state=deepcopy(trainer_state),execution_metadata=deepcopy(execution)),
        native_typed_terminal_layout=manifest)
    if not save_optimizer_state:
        from .native_model_export_boundary import model_export_seal
        payload['native_completed_model_export_boundary']=model_export_seal(payload,layout=manifest,kind='typed')
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name('.pending-'+uuid.uuid4().hex)
    try:
        with temporary.open('xb')as stream:
            torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
        os.link(temporary,target)
        fd=os.open(target.parent,os.O_DIRECTORY|os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:temporary.unlink(missing_ok=True)
    return payload


def restore_typed_checkpoint(path,*,terminal_layout):
    """Validate all stored physical arenas before exposing any resume state."""
    target=Path(path)
    if target.is_symlink():raise ValueError('Typed resume checkpoint cannot redirect to a different authority')
    payload=torch.load(target,map_location='cpu',weights_only=True)
    return validate_typed_checkpoint(payload,terminal_layout=terminal_layout)


def validate_typed_checkpoint(payload,*,terminal_layout):
    """Validate an already-loaded payload without duplicating its full arenas."""
    manifest=_layout(terminal_layout)
    if not isinstance(payload,dict)or payload.get('native_typed_terminal_layout')!=manifest:
        raise ValueError('Typed resume source, original precision or physical layout differs')
    step=payload.get('step');epoch=payload.get('epoch')
    metadata=payload.get('optimizer_state_dict');metrics=payload.get('metrics')
    if not isinstance(metrics,dict)or not isinstance(metrics.get('trainer_state'),dict):
        raise ValueError('Typed resume lacks the original trainer boundary')
    micro=metrics['trainer_state'].get('micro_step')
    if (type(step)is not int or step<=0 or type(epoch)is not int or epoch<0
            or type(micro)is not int or micro<step or not isinstance(metadata,dict)
            or metadata.get('native_typed_terminal_layout')!=manifest
            or metadata.get('optimizer_step')!=step or metadata.get('learning_rate_index')!=step
            or metadata.get('completed_micro_steps')!=micro or 'optimizer_state'in metadata):
        raise ValueError('Typed resume needs all original optimizer planes and completed clocks')
    dropout=metadata.get('dense_dropout_state')
    if dropout is not None and(not isinstance(dropout,dict)or type(dropout.get('microstep'))is not int
            or dropout['microstep']!=micro):
        raise ValueError('Typed resume source RNG and completed microbatch clocks differ')
    values=metadata.get('optimizer_state_lanes')
    if not isinstance(values,dict):raise ValueError('Typed resume lacks plural physical arenas')
    states=terminal_layout.restore_payload(values,saved_manifest=manifest)
    _cpu_states(terminal_layout,states)
    if metadata.get('optimizer_state_lane_sha256')!={key:_word_hash(value)for key,value in values.items()}:
        raise ValueError('Typed resume physical words, signed zeros or padding changed')
    model_state=payload.get('model_state_dict')
    expected=terminal_layout.logical_planes(states)[0]
    if not isinstance(model_state,dict)or tuple(model_state)!=tuple(expected):
        raise ValueError('Typed resume model roster differs from original source order')
    if any(not isinstance(model_state[name],torch.Tensor)or not _signed_equal(value,model_state[name])
            for name,value in expected.items()):
        raise ValueError('Typed resume model words differ from its physical parameter authority')
    return states,payload

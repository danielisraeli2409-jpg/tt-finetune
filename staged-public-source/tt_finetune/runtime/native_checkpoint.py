"""Serialize real completed Native state using the existing checkpoint ABI.

Only integer-word permutation, state copies and serialization run on HOST.
There is no optimizer arithmetic, reference state or padding elision here.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import struct
import uuid


def completed_state(directory, report):
    """Decode TILE32/FACE16 words into the existing dense packed page tensor."""
    import torch

    count = report.get("model_training_steps")
    state = report.get("terminal_state_export") or {}
    formats={"COMPLETE_TILED_BF16_OPTIMIZER_STATE_V1":("TILE32_FACE16_BF16_WORDS",torch.bfloat16,torch.int16,2,2),
             "COMPLETE_TILED_FP32_OPTIMIZER_STATE_V1":("TILE32_FACE16_FP32_WORDS",torch.float32,torch.int32,4,0)}
    selected=formats.get(state.get('contract'))
    if selected is None:raise ValueError('Native checkpoint has an unknown source state precision contract')
    layout,dtype,word_dtype,width,code=selected
    if (report.get("worker_status") != "completed" or report.get("device_closed") is not True
            or type(count) is not int or count <= 0
            or report.get("device_epoch_counter_after_execution") != count
            or state.get("layout") != layout
            or state.get('itemsize',2 if width==2 else None)!=width
            or state.get('data_type_enum',2 if width==2 else None)!=code
            or state.get('physical_page_bytes',2048 if width==2 else None)!=width*1024
            or state.get("steps") != count or state.get("all_physical_words_finite") is not True
            or state.get("observed_after_real_terminal_CQ_completion") is not True):
        raise ValueError("Native checkpoint needs a completed physical state generation")
    shape = state.get("shape")
    if (not isinstance(shape, list) or len(shape) != 2 or type(shape[0]) is not int
            or shape[0] <= 0 or shape[0] % 32 or shape[1] != 32
            or state.get("bytes") != math.prod(shape) * width):
        raise ValueError("Native physical optimizer layout differs from its receipt")
    path = Path(directory) / "NATIVE_STEP_WORDS.bin.TERMINAL_STATE.bin"
    if path.stat().st_size != state["bytes"]:
        raise ValueError("Native terminal state is truncated or has trailing bytes")
    output = _decode_state_words(path,shape,dtype,word_dtype)
    boundaries = report.get("boundary_checks", [])
    if len(boundaries) != count:
        raise ValueError("Native loss ledger has an incomplete update count")
    from .native_loss_ledger import decode_completed_losses
    with (Path(directory) / "NATIVE_STEP_WORDS.bin").open("rb") as stream:
        losses=decode_completed_losses(stream,boundaries,count=count)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return output, losses, {"path": str(path), "sha256": digest, "receipt": state}


def _decode_state_words(path,shape,dtype,word_dtype):
    import torch
    raw = torch.from_file(str(path), shared=False, size=math.prod(shape), dtype=word_dtype)
    output = torch.empty(tuple(shape), dtype=dtype)
    words = output.view(word_dtype)
    # Each physical 32x32 page is stored as four row-major 16x16 faces.
    # The tensor has one tile column; no arithmetic or floating conversion.
    tiles_per_chunk = 4096
    for tile in range(0, raw.numel() // 1024, tiles_per_chunk):
        stop = min(tile + tiles_per_chunk, raw.numel() // 1024)
        pages = raw[tile * 1024:stop * 1024].reshape(-1, 2, 2, 16, 16)
        words[tile * 32:stop * 32] = pages.permute(0, 1, 3, 2, 4).reshape(-1, 32)
    if not bool(output.isfinite().all()):
        raise ValueError("Native completed physical parameters or moments are nonfinite")
    return output


def completed_boundary_state(directory,receipt,event):
    """Decode an explicit CQ-completed I/O boundary, never claim device closure."""
    import torch
    from .native_checkpoint_policy import CONTRACT
    if (receipt.get('contract')!=CONTRACT or receipt.get('device_closed')is not False
            or receipt.get('observed_after_real_CQ_completion')is not True
            or receipt.get('all_numerical_owners_retained')is not True
            or receipt.get('all_physical_words_finite')is not True
            or receipt.get('device_epoch_counter')!=event['after_local_updates']
            or receipt.get('event')!=event):
        raise ValueError('Checkpoint boundary needs its exact completed device generation')
    from .native_checkpoint_policy import validate_boundary_microclock
    validate_boundary_microclock(receipt,event)
    formats={2:(torch.bfloat16,torch.int16,2),0:(torch.float32,torch.int32,4)}
    typed=formats.get(receipt.get('data_type_enum'))
    if typed is None:raise ValueError('Checkpoint boundary source precision is unknown')
    dtype,word_dtype,width=typed
    shape=receipt.get('shape')
    if (not isinstance(shape,list)or len(shape)!=2 or type(shape[0])is not int
            or shape[0]<=0 or shape[0]%32 or shape[1]!=32
            or receipt.get('bytes')!=math.prod(shape)*width
            or receipt.get('itemsize')!=width or receipt.get('physical_page_bytes')!=1024*width):
        raise ValueError('Checkpoint boundary physical state layout differs')
    name=f"NATIVE_STEP_WORDS.bin.CHECKPOINT_{event['after_local_updates']}.bin"
    if receipt.get('file')!=name:
        raise ValueError('Checkpoint boundary raw file does not belong to this update')
    path=Path(directory)/name
    if path.is_symlink()or path.stat().st_size!=receipt['bytes']:
        raise ValueError('Checkpoint boundary bytes are truncated or redirected')
    output=_decode_state_words(path,shape,dtype,word_dtype)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return output,{"path":str(path),"sha256":digest,"receipt":receipt}


def logical_adapter_state(optimizer_state, regions):
    """The existing DensePackedAdapters.logical_state page permutation."""
    import torch

    if (optimizer_state.dtype not in(torch.bfloat16,torch.float32) or optimizer_state.ndim != 2
            or optimizer_state.shape[1] != 32 or optimizer_state.shape[0] % 96):
        raise ValueError("Native dense optimizer tensor does not contain three full arenas")
    parameter_rows = optimizer_state.shape[0] // 3
    pages = optimizer_state[:parameter_rows]
    cursor, output = 0, {}
    for region in regions:
        name = region["parameter_name"]
        rows, columns = region["physical_shape"]
        logical_rows, logical_columns = region["logical_shape"]
        count = region["page_count"]
        if ((name is not None and name in output) or region["page_offset"] != cursor or rows % 32 or columns % 32
                or count != rows * columns // 1024 or not 0 < logical_rows <= rows
                or not 0 < logical_columns <= columns):
            raise ValueError("Native parameter regions do not cover their exact physical pages")
        tiles = pages[cursor * 32:(cursor + count) * 32]
        matrix = tiles.reshape(rows // 32, columns // 32, 32, 32).permute(0, 2, 1, 3).reshape(rows, columns)
        if name is not None:
            value=matrix[:logical_rows, :logical_columns]
            if 'parameter_shape'in region:
                shape=region['parameter_shape']
                vector=(isinstance(shape,(list,tuple))and len(shape)==1 and type(shape[0])is int
                        and logical_rows==1 and shape[0]==logical_columns
                        and region.get('semantic_role')in('projection_bias','dora_magnitude','module_parameter'))
                ia3=(isinstance(shape,(list,tuple))and tuple(shape)==(logical_rows,logical_columns)
                     and region.get('semantic_role')=='ia3_scale'and optimizer_state.dtype==torch.float32)
                if not(vector or ia3):
                    raise ValueError('Native typed vector region differs from its source shape/role')
                value=value.reshape(tuple(shape))
            output[name] = value.contiguous().clone()
        cursor += count
    if cursor * 32 != parameter_rows:
        raise ValueError("Native packed parameter padding is unrepresented")
    return output


def save_checkpoint(path, *, optimizer_state, layout, step, epoch, trainer_state, execution,
                    save_optimizer_state=True):
    """Atomically publish the historical model/optimizer checkpoint structure."""
    import torch

    if type(save_optimizer_state)is not bool:
        raise ValueError('Checkpoint optimizer-state storage policy must be an explicit boolean')
    if type(step) is not int or step <= 0 or type(epoch) is not int or epoch < 0:
        raise ValueError("Native checkpoint needs its completed step and epoch")
    if list(optimizer_state.shape) != list(layout["physical_optimizer_shape"]):
        raise ValueError("Native checkpoint state differs from its source-bound layout")
    from .native_state_dtype import source_state_precision
    precision=source_state_precision(layout)
    if str(optimizer_state.dtype)!=precision['dtype']:
        raise ValueError('Native checkpoint state precision differs from its source-bound layout')
    from copy import deepcopy
    micro=trainer_state["micro_step"]
    if type(micro)is not int or micro<step:raise ValueError("Checkpoint microbatch clock differs from completed updates")
    metadata=None
    if save_optimizer_state:
        metadata = deepcopy(layout["optimizer_metadata"])
        if optimizer_state.dtype==torch.float32:metadata['native_state_precision']=precision
        metadata["completed_micro_steps"]=micro
        if "dense_dropout_state"in metadata:metadata["dense_dropout_state"]["microstep"]=micro
        metadata.update(optimizer_state=optimizer_state.contiguous().clone(),
                        optimizer_step=step, learning_rate_index=step)
    payload = dict(step=step, epoch=epoch,
        model_state_dict=logical_adapter_state(optimizer_state, layout["regions"]),
        optimizer_state_dict=metadata,
        metrics=dict(trainer_state=trainer_state, execution_metadata=execution))
    if not save_optimizer_state:
        from .native_model_export_boundary import model_export_seal
        payload['native_completed_model_export_boundary']=model_export_seal(payload,layout=layout,kind='dense')
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(".pending-" + uuid.uuid4().hex)
    try:
        with temporary.open("xb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, target)
        directory = os.open(target.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
    return payload

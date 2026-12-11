"""Decode plural source-typed state at an actual completed update I/O cut.

The C++ callback owns device completion and owner retention. This reader does
not transfer live device state, execute optimizer arithmetic, cast precision,
or manufacture a successful terminal report for an intermediate boundary.
"""
from copy import deepcopy
import hashlib
import math
from pathlib import Path


def completed_boundary_typed_state(directory, receipt, event, *, terminal_layout):
    import torch
    from .native_checkpoint import _decode_state_words
    from .native_checkpoint_policy import CONTRACT, validate_boundary_microclock
    from .native_typed_checkpoint import _cpu_states
    manifest = terminal_layout.document()
    if (receipt.get('contract') != CONTRACT or receipt.get('device_closed') is not False
            or receipt.get('observed_after_real_CQ_completion') is not True
            or receipt.get('all_numerical_owners_retained') is not True
            or receipt.get('all_physical_words_finite') is not True
            or receipt.get('device_epoch_counter') != event['after_local_updates']
            or receipt.get('event') != event
            or receipt.get('source_identity') != manifest['source_identity']
            or receipt.get('terminal_layout_sha256') != manifest['sha256']
            or event.get('source_identity') != manifest['source_identity']
            or event.get('terminal_layout_sha256') != manifest['sha256']
            or 'file' in receipt or 'state_label' in event):
        raise ValueError('Typed checkpoint boundary needs its actual completed source generation')
    validate_boundary_microclock(receipt, event)
    actual, owners, expected = receipt.get('lanes'), event.get('state_lanes'), manifest['lanes']
    if (not isinstance(actual, list) or not isinstance(owners, list)
            or len(actual) != len(expected) or len(owners) != len(expected)):
        raise ValueError('Typed checkpoint boundary omits an original precision lane')
    formats = {'torch.bfloat16': (torch.bfloat16, torch.int16, 2, 2, 'TILE32_FACE16_BF16_WORDS'),
               'torch.float32': (torch.float32, torch.int32, 4, 0, 'TILE32_FACE16_FP32_WORDS')}
    count=event['after_local_updates']; states=[]; evidence=[]; labels=set()
    for source, owner, row in zip(expected, owners, actual, strict=True):
        dtype, word_dtype, itemsize, code, layout = formats[source['dtype']]
        name=f"NATIVE_STEP_WORDS.bin.CHECKPOINT_{count}.lane_{source['lane']}.bin"
        label=owner.get('state_label') if isinstance(owner,dict) else None
        if (not isinstance(row,dict) or not isinstance(owner,dict)
                or owner.get('lane') != source['lane'] or owner.get('tensor_key') != source['tensor_key']
                or type(label) is not int or not 0 <= label < 2**64 or label in labels
                or row.get('lane') != source['lane'] or row.get('tensor_key') != source['tensor_key']
                or row.get('state_label') != label or row.get('parameter_names') != source['parameter_names']
                or row.get('dtype') != source['dtype'] or row.get('shape') != source['shape']
                or row.get('file') != name or row.get('layout') != layout
                or row.get('itemsize') != itemsize or row.get('data_type_enum') != code
                or row.get('physical_page_bytes') != 1024*itemsize
                or row.get('bytes') != math.prod(source['shape'])*itemsize
                or row.get('steps') != count or row.get('all_physical_words_finite') is not True
                or row.get('observed_after_real_CQ_completion') is not True):
            raise ValueError('Typed checkpoint boundary lane layout or source generation differs')
        labels.add(label);path=Path(directory)/name
        if path.is_symlink() or path.stat().st_size != row['bytes']:
            raise ValueError('Typed checkpoint boundary words are truncated or redirected')
        value=_decode_state_words(path,source['shape'],dtype,word_dtype)
        with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        states.append(value);evidence.append(dict(path=str(path),sha256=digest,receipt=deepcopy(row)))
    states=tuple(states);_cpu_states(terminal_layout,states)
    return states,dict(contract=CONTRACT,source_identity=manifest['source_identity'],
        terminal_layout_sha256=manifest['sha256'],lanes=evidence,receipt=deepcopy(receipt),
        hardware_completion_produced_by_this_reader=False)

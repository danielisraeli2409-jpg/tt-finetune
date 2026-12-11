"""Optional initialized-device state observations; bounded word-only HOST IO.

The runtime must genuinely finish initialization before writing this receipt.
Metadata and hashes are not independent numerical or physical qualification.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path

CONTRACT = 'SOURCE_COMPLETED_INITIAL_OPTIMIZER_WORDS_V1'
MAXIMUM_CHUNK = 8 * 1024 * 1024


def _pin(program):
    owner = program.get('public_typed_optimizer_terminal_owners')
    return (owner['state_layout'] if owner is not None else
            program['source_initial_optimizer_owner_proof']['source_state_layout'])


def _source_layout(program):
    pin = _pin(program)
    path = Path(pin['path'])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin['sha256']:
        raise ValueError('Initial audit original state layout identity changed')
    return json.loads(raw)


def _clock(program):
    step = program.get('initial_optimizer_step', 0)
    if type(step) is not int or step < 0:
        raise ValueError('Initial audit requires actual source optimizer clock')
    micro = 0
    if step:
        resume = program.get('resume_identity', {})
        micro = resume.get('initial_micro_step')
        if resume.get('initial_optimizer_step') != step or type(micro) is not int or micro < step:
            raise ValueError('Initial audit requires matched source resume optimizer/micro clocks')
    return step, micro


def bind_initial_state_audit(program):
    """Opt-in export policy, no new numerical operations or source bindings."""
    _source_layout(program)
    step, micro = _clock(program)
    plural = 'public_typed_optimizer_terminal_owners' in program
    proofs = (program.get('source_initial_optimizer_owner_proofs_by_lane') if plural else
              [program.get('source_initial_optimizer_owner_proof')])
    if not isinstance(proofs, list) or not proofs or any(not isinstance(p, dict) for p in proofs):
        raise ValueError('Initial audit needs original initialized-owner proofs')
    for proof in proofs:
        if proof.get('future_output_alias_credit') is not False:
            raise ValueError('Initial audit cannot claim future output alias credit')
        from .native_initialized_inplace_state import CONTRACT as INPLACE,validate_initialized_inplace_state_owner
        if proof.get('contract')==INPLACE:validate_initialized_inplace_state_owner(program,proof)
    policy = dict(contract=CONTRACT, maximum_chunk_bytes=MAXIMUM_CHUNK,
                  initial_optimizer_step=step, initial_micro_step=micro,
                  invocation_generation=0, state_layout=deepcopy(_pin(program)))
    if 'public_initial_state_audit' in program and program['public_initial_state_audit'] != policy:
        raise ValueError('Initial audit cannot overwrite a different observation contract')
    program['public_initial_state_audit'] = policy
    return policy


def _lanes(program, layout):
    if 'source_typed_optimizer_lanes' in layout:
        manifest = layout['source_typed_optimizer_lanes']
        owner = program['public_typed_optimizer_terminal_owners']
        if (manifest['source_identity'] != owner['source_identity'] or
                manifest['sha256'] != owner['terminal_layout_sha256']):
            raise ValueError('Initial audit original typed layout identity differs')
        return manifest['lanes'], program['source_initial_optimizer_owner_proofs_by_lane']
    from .native_state_dtype import source_state_precision
    precision = source_state_precision(layout)
    names = [r['parameter_name'] for r in layout['regions'] if r['parameter_name'] is not None]
    return [dict(lane=0, tensor_key='optimizer_state', dtype=precision['dtype'],
                 shape=layout['physical_optimizer_shape'], parameter_names=names)], [program['source_initial_optimizer_owner_proof']]


def stream_initial_state_digests(directory, program, *, chunk_bytes=MAXIMUM_CHUNK):
    """Stream full physical words and p/m/v digests without full arena tensors.

    Face-to-row permutation is integer byte transport. A valid receipt may
    survive a later training failure; it does not imply training completion.
    """
    import numpy as np

    if type(chunk_bytes) is not int or not 4096 <= chunk_bytes <= MAXIMUM_CHUNK or chunk_bytes % 4096:
        raise ValueError('Initial audit reader needs full source tiles within the bounded chunk limit')
    policy = program.get('public_initial_state_audit')
    expected_program = deepcopy(program)
    if policy is None or bind_initial_state_audit(expected_program) != policy:
        raise ValueError('Initial audit was not explicitly requested by this invocation')
    root = Path(directory)
    path = root / 'NATIVE_STEP_WORDS.bin.INITIAL_STATES.json'
    if path.is_symlink():
        raise ValueError('Initial audit receipt cannot redirect to another authority')
    with path.open('rb') as stream:
        if os.fstat(stream.fileno()).st_size > 4 * 1024 * 1024:
            raise ValueError('Initial audit receipt is unexpectedly large')
        receipt = json.load(stream)
    if (receipt.get('contract') != CONTRACT or receipt.get('state_layout') != _pin(program) or
            receipt.get('invocation_generation') != 0 or
            receipt.get('initial_optimizer_step') != policy['initial_optimizer_step'] or
            receipt.get('initial_micro_step') != policy['initial_micro_step'] or
            receipt.get('observed_after_real_initialization_CQ_completion') is not True or
            receipt.get('observed_before_metadata_preparation_and_forward') is not True or
            receipt.get('all_numerical_owners_retained') is not True):
        raise ValueError('Initial audit receipt does not describe its completed initial generation')
    lanes, proofs = _lanes(program, _source_layout(program))
    records = receipt.get('lanes')
    if not isinstance(records, list) or len(records) != len(lanes) or len(proofs) != len(lanes):
        raise ValueError('Initial audit must export all original precision lanes')
    result = []
    for lane, proof, record in zip(lanes, proofs, records, strict=True):
        width, code, layout = {'torch.bfloat16': (2, 2, 'TILE32_FACE16_BF16_WORDS'),
                               'torch.float32': (4, 0, 'TILE32_FACE16_FP32_WORDS')}[lane['dtype']]
        shape = lane['shape']
        if (len(shape) != 2 or any(type(n) is not int for n in shape) or
                shape[0] <= 0 or shape[0] % 768 or shape[1] != 32):
            raise ValueError('Initial audit physical p/m/v layout differs')
        extent = math.prod(shape) * width
        filename = f"NATIVE_STEP_WORDS.bin.INITIAL_STATE.lane_{lane['lane']}.bin"
        if (record.get('lane') != lane['lane'] or record.get('tensor_key') != lane['tensor_key'] or
                record.get('parameter_names') != lane['parameter_names'] or
                record.get('shape') != shape or record.get('dtype') != lane['dtype'] or
                record.get('itemsize') != width or record.get('data_type_enum') != code or
                record.get('physical_page_bytes') != 1024 * width or record.get('layout') != layout or
                record.get('bytes') != extent or record.get('file') != filename or
                record.get('initialized_source_root') != proof['original_initialized_owner'] or
                record.get('invocation_generation') != 0 or
                record.get('initial_optimizer_step') != policy['initial_optimizer_step'] or
                record.get('initial_micro_step') != policy['initial_micro_step'] or
                record.get('all_physical_words_finite') is not True or
                record.get('observed_after_real_CQ_completion') is not True or
                record.get('includes_internal_rank_parameter_and_moment_padding') is not True):
            raise ValueError('Initial audit lane differs from original source physical state')
        initialized = {out for op in program['blocks']['initialization'] for out in op['outputs']}
        allowed = set(proof['retained_conversion_owners']) | {proof['original_initialized_owner']}
        if record.get('state_label') not in initialized.intersection(allowed):
            raise ValueError('Initial audit cannot use an uninitialized or future state owner')
        file = root / filename
        if file.is_symlink():
            raise ValueError('Initial audit lane cannot redirect to another authority')
        raw_hash = hashlib.sha256(); canonical_hash = hashlib.sha256()
        plane_hashes = [hashlib.sha256() for _ in range(3)]
        plane_bytes = extent // 3
        with file.open('rb') as stream:
            before = os.fstat(stream.fileno())
            if before.st_size != extent:
                raise ValueError('Initial audit physical words are truncated or have trailing bytes')
            at = 0
            while at < extent:
                count = min(chunk_bytes, plane_bytes - at % plane_bytes, extent - at)
                raw = stream.read(count)
                if len(raw) != count:
                    raise ValueError('Initial audit physical words changed during read')
                raw_hash.update(raw)
                words = np.frombuffer(raw, dtype='<u2' if width == 2 else '<u4')
                exponent = 0x7f80 if width == 2 else 0x7f800000
                if np.any((words & exponent) == exponent):
                    raise ValueError('Initial audit contains nonfinite physical state words')
                canonical = words.reshape(-1, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 32)
                payload = memoryview(canonical).cast('B')
                canonical_hash.update(payload); plane_hashes[at // plane_bytes].update(payload)
                at += count
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
                raise ValueError('Initial audit file changed during streamed digest')
        result.append(dict(lane=lane['lane'], tensor_key=lane['tensor_key'], dtype=lane['dtype'],
                           shape=shape, physical_bytes=extent, raw_sha256=raw_hash.hexdigest(),
                           source_packed_word_sha256=canonical_hash.hexdigest(),
                           plane_sha256=dict(zip(('parameter','first_moment','second_moment'),
                                                 (h.hexdigest() for h in plane_hashes), strict=True))))
    return dict(contract=CONTRACT, initial_optimizer_step=policy['initial_optimizer_step'],
                initial_micro_step=policy['initial_micro_step'], invocation_generation=0,
                lanes=result, maximum_read_chunk_bytes=chunk_bytes,
                full_state_tensor_materialized=False, independent_numerical_acceptance=False)


def source_packed_word_digests(states, *, lanes):
    """Hash already-saved CPU Source arenas with the same bounded p/m/v order.

    The caller supplies existing tensors; this never loads a model, downloads
    device state, clones an arena or casts a source precision.
    """
    import torch
    if not isinstance(states, tuple) or len(states) != len(lanes):
        raise ValueError('Source digest needs every original physical state lane')
    result = []
    for state, lane in zip(states, lanes, strict=True):
        if (not isinstance(state, torch.Tensor) or state.device.type != 'cpu' or
                not state.is_contiguous() or list(state.shape) != lane['shape'] or
                str(state.dtype) != lane['dtype'] or state.ndim != 2 or
                state.shape[0] % 768 or state.shape[1] != 32):
            raise ValueError('Source digest requires unchanged contiguous original-precision CPU pages')
        raw = memoryview(state.reshape(-1).view(torch.uint8).numpy()).cast('B')
        plane_bytes = len(raw) // 3;whole = hashlib.sha256();planes = []
        for plane in range(3):
            digest = hashlib.sha256();begin = plane * plane_bytes
            for at in range(begin, begin + plane_bytes, MAXIMUM_CHUNK):
                view = raw[at:min(begin + plane_bytes, at + MAXIMUM_CHUNK)]
                whole.update(view);digest.update(view)
            planes.append(digest.hexdigest())
        result.append(dict(lane=lane['lane'], tensor_key=lane['tensor_key'], dtype=lane['dtype'],
                           shape=lane['shape'], source_packed_word_sha256=whole.hexdigest(),
                           plane_sha256=dict(zip(('parameter','first_moment','second_moment'),planes,strict=True))))
    return result

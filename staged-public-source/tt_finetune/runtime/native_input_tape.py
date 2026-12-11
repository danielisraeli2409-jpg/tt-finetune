"""Typed, bounded input transport across the Native worker process boundary.

PreparedData remains the only tokenizer, batching and cursor owner. This file
serializes its already validated ABI frames; it does not tokenize, shift labels,
pack records, advance model RNG or acknowledge optimizer updates.
"""

from __future__ import annotations

from copy import deepcopy
import ctypes
import hashlib
import json
import os
from pathlib import Path

from .native_input_provider import NativeHostFrame, SequentialHostInputProvider, prepare_host_frame
from .native_prepared_data import NativeDataContract,NativeGeometryContracts,PreparedNativeInputs
from .native_update_contract import NativeUpdateContracts, split_microbatch_role


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def auxiliary_input_preparer(program,contract):
    """One geometry/clock-aware auxiliary owner for all public entry points."""
    import torch
    auxiliary = {}
    if "experimental_device_frozen_lookup" in program and isinstance(contract,NativeDataContract):
        for role, code, width, shape, stride, size in contract.ports:
            if role == "token_lookup_rows":
                # The existing device gather replaces this legacy ABI port.
                auxiliary[role] = torch.zeros(shape, dtype=torch.bfloat16)
    from .native_position_inputs import auxiliary_preparer
    prepare_auxiliary=auxiliary_preparer(program,auxiliary)
    if isinstance(contract,(NativeGeometryContracts,NativeUpdateContracts)):
        original_auxiliary=prepare_auxiliary
        def prepare_auxiliary(batch,active=None):
            values=original_auxiliary(batch)
            if active is None:
                if isinstance(contract,NativeUpdateContracts):
                    raise ValueError('Native window auxiliary input requires its selected microbatch contract')
                active=contract.for_batch(batch)
            if 'experimental_device_frozen_lookup'in program:
                for role,code,width,shape,stride,size in active.ports:
                    if role=='token_lookup_rows':values[role]=torch.zeros(shape,dtype=torch.bfloat16)
            return values
        # Bind this exact geometry function now. A closure over the variable
        # would call a later ordinal wrapper with the wrong two-argument ABI.
        prepare_auxiliary.for_contract=prepare_auxiliary
    from .native_ordinal_inputs import attach_ordinal_auxiliary
    prepare_auxiliary=attach_ordinal_auxiliary(program,prepare_auxiliary,contract)
    from .native_optimizer_inputs import attach_optimizer_auxiliary
    prepare_auxiliary=attach_optimizer_auxiliary(program,prepare_auxiliary)
    from .native_threefry_inputs import attach_threefry_auxiliary
    prepare_auxiliary=attach_threefry_auxiliary(program,prepare_auxiliary,contract)
    from .native_splitmix_inputs import attach_auxiliary as attach_splitmix_auxiliary
    return attach_splitmix_auxiliary(program,prepare_auxiliary)


def write_input_tape(plan, program, semantics, *, steps, directory,state=None,checkpoint_policy=None,
                     original_ordinal=None):
    """Prepare a finite invocation without publishing its speculative cursor."""
    import torch

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    contract = NativeDataContract.from_program(program, **semantics)
    if original_ordinal is None:
        prepare_auxiliary=auxiliary_input_preparer(program,contract)
    else:
        from native_engine.original_ordinal_prelaunch import auxiliary_factory
        prepare_auxiliary=auxiliary_factory(program,contract,original_ordinal)
    frames=[];update_epochs=[];epoch_ends=[];checkpoint_updates=[]
    evaluation_policy = (
        (program.get("evaluation_schedule") or {}).get("policy")
        or (program.get("terminal_evaluation") or {}).get("periodic_policy")
        or {}
    )
    need_epoch_boundaries = (evaluation_policy.get("strategy") == "epoch"
                             or checkpoint_policy is not None and checkpoint_policy["strategy"] == "epoch")
    if checkpoint_policy is not None:
        strategy=checkpoint_policy['strategy'];interval=checkpoint_policy['steps']
        if strategy not in ('none','steps','epoch') or type(interval)is not int or interval<1:
            raise ValueError('Invalid Native checkpoint cadence')
    path = directory / "frames.bin"
    with plan.native_inputs(contract, steps=steps,state=state,
                            auxiliary_inputs=prepare_auxiliary) as inputs:
        initial = inputs.state_dict()
        with path.open("xb") as stream:
            for step in range(1, steps + 1):
                frame = NativeHostFrame()
                if inputs.provider.callback(step, None, ctypes.byref(frame)):
                    raise ValueError(inputs.provider.error)
                update_epochs.append(inputs.cursor.epoch)
                if need_epoch_boundaries:
                    from .native_epoch_boundaries import observed_epoch_end
                    epoch_ends.append(observed_epoch_end(inputs.cursor))
                if checkpoint_policy is not None and strategy!='none':
                    snapshot=inputs.speculative_state_dict()
                    absolute=snapshot['completed_optimizer_updates']
                    save=(absolute%interval==0 if strategy=='steps' else epoch_ends[-1])
                    if save:
                        checkpoint_updates.append(dict(after_local_updates=step,
                            absolute_optimizer_step=absolute,
                            absolute_micro_step=snapshot['completed_microbatches'],
                            reason=strategy,prepared_data=snapshot,
                            token_counts=dict(inputs._token_counts)))
                offset=stream.tell()
                if isinstance(contract,NativeUpdateContracts):
                    shapes=[tuple(port.shape[:port.rank])for port in frame.ports[:frame.port_count]
                        if split_microbatch_role(bytes(port.role).decode())[1]=='input_ids']
                    active=contract.for_geometries(shapes)
                    frames.append(dict(geometries=[list(shape)for shape in shapes],offset=offset,
                        bytes=sum(port.bytes for port in frame.ports[:frame.port_count]),contract=active.fingerprint))
                elif isinstance(contract,NativeGeometryContracts):
                    shape=next(tuple(port.shape[:port.rank])for port in frame.ports[:frame.port_count]
                               if bytes(port.role)==b'input_ids')
                    active=contract.for_geometry(*shape)
                    frames.append(dict(geometry=list(shape),offset=offset,
                        bytes=sum(port.bytes for port in frame.ports[:frame.port_count]),contract=active.fingerprint))
                for port in frame.ports[:frame.port_count]:
                    stream.write(ctypes.string_at(port.data, port.bytes))
            stream.flush()
            os.fsync(stream.fileno())
        inputs.provider.require_all_inputs_prepared()
        terminal = inputs.speculative_state_dict()
        counts = dict(inputs._token_counts)
    metadata = dict(
        schema="tt-native-input-tape-v1", steps=steps, contract=contract.fingerprint,
        input_semantics=semantics, initial_state=initial,
        speculative_terminal_state=terminal, token_counts=counts,
        payload=dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size),
        preparation_is_not_optimizer_completion=True,
        optimizer_update_epochs=update_epochs,
    )
    if need_epoch_boundaries:
        from .native_epoch_boundaries import document as epoch_document
        metadata['epoch_boundaries']=epoch_document(epoch_ends)
    if isinstance(contract,(NativeGeometryContracts,NativeUpdateContracts)):
        metadata['framing']=('VARIABLE_TYPED_NATIVE_UPDATE_FRAMES_V1'if isinstance(contract,NativeUpdateContracts)
                             else'VARIABLE_TYPED_NATIVE_FRAMES_V1')
        metadata['frames']=frames
    if checkpoint_policy is not None:
        metadata['checkpoint_updates']=checkpoint_updates
        metadata['checkpoint_policy']=dict(checkpoint_policy)
    if original_ordinal is not None:
        metadata['original_prelaunch_ordinal']=original_ordinal
    meta = directory / "tape.json"
    with meta.open("x") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    return dict(path=str(meta), sha256=digest(meta))


class NativeInputTape:
    def __init__(self, identity):
        if digest(identity["path"]) != identity["sha256"]:
            raise ValueError("Native input metadata changed before worker launch")
        self.metadata = json.loads(Path(identity["path"]).read_text())
        payload = self.metadata["payload"]
        if (self.metadata.get("schema") != "tt-native-input-tape-v1"
                or Path(payload["path"]).stat().st_size != payload["bytes"]
                or digest(payload["path"]) != payload["sha256"]):
            raise ValueError("Native prepared input bytes changed before worker launch")
        if self.metadata.get('framing')in('VARIABLE_TYPED_NATIVE_FRAMES_V1','VARIABLE_TYPED_NATIVE_UPDATE_FRAMES_V1'):
            frames=self.metadata.get('frames',[]);offset=0
            if len(frames)!=self.metadata['steps']:raise ValueError('Native variant tape frame count differs')
            for row in frames:
                geometries=(row.get('geometries')if self.metadata['framing']=='VARIABLE_TYPED_NATIVE_UPDATE_FRAMES_V1'
                            else[row.get('geometry')])
                if (type(row.get('offset'))is not int or row['offset']!=offset
                        or type(row.get('bytes'))is not int or row['bytes']<=0
                        or not isinstance(geometries,list)or not geometries
                        or any(not isinstance(shape,list)or len(shape)!=2
                               or any(type(n)is not int or n<1 for n in shape)for shape in geometries)
                        or not isinstance(row.get('contract'),str)or len(row['contract'])!=64):
                    raise ValueError('Native variant tape has an invalid frame extent/geometry')
                offset+=row['bytes']
            if offset!=payload['bytes']:raise ValueError('Native variant tape has trailing or missing bytes')

    def native_inputs(self, contract, *, steps, auxiliary_inputs=None, **kwargs):
        if (kwargs or steps != self.metadata["steps"]
                or contract.fingerprint != self.metadata["contract"]):
            raise ValueError("Native input tape differs from the actual loaded program")
        return _TapeInputs(contract, self.metadata)


class _TapeInputs(PreparedNativeInputs):
    """Same completion protocol as PreparedNativeInputs, with owned byte frames."""

    def __init__(self, contract, metadata):
        self.contract, self.metadata = contract, metadata
        self._committed = deepcopy(metadata["initial_state"])
        self._completed = self._closed = False
        self._stream = Path(metadata["payload"]["path"]).open("rb")
        variants=isinstance(contract,(NativeGeometryContracts,NativeUpdateContracts))
        self.frame_bytes=None if variants else sum(port[-1] for port in contract.ports)
        if variants:
            framing=('VARIABLE_TYPED_NATIVE_UPDATE_FRAMES_V1'if isinstance(contract,NativeUpdateContracts)
                     else'VARIABLE_TYPED_NATIVE_FRAMES_V1')
            if metadata.get('framing')!=framing:
                self._stream.close();raise ValueError('Native variants need explicit physical frame extents')
            for row in metadata['frames']:
                active=(contract.for_geometries(row['geometries'])if isinstance(contract,NativeUpdateContracts)
                        else contract.for_geometry(*row['geometry']))
                if row['contract']!=active.fingerprint or row['bytes']!=sum(port[-1]for port in active.ports):
                    self._stream.close();raise ValueError('Native variant frame differs from the actual compiled ABI')
        if self.frame_bytes is not None and self.frame_bytes * metadata["steps"] != metadata["payload"]["bytes"]:
            self._stream.close()
            raise ValueError("Native input tape has a partial or extra physical frame")
        self.provider = SequentialHostInputProvider(self._prepare, steps=metadata["steps"])

    def _prepare(self, step):
        import torch

        if self._closed or self._completed:
            raise ValueError("Native input tape is closed")
        active=self.contract;frame_bytes=self.frame_bytes
        if isinstance(active,(NativeGeometryContracts,NativeUpdateContracts)):
            row=self.metadata['frames'][step-1]
            if self._stream.tell()!=row['offset']:raise ValueError('Native variant tape cursor differs')
            active=(active.for_geometries(row['geometries'])if isinstance(active,NativeUpdateContracts)
                    else active.for_geometry(*row['geometry']))
            frame_bytes=row['bytes']
        raw = bytearray(self._stream.read(frame_bytes))
        if len(raw) != frame_bytes:
            raise ValueError("Native input tape ended before its declared update")
        types = {0: torch.float32, 2: torch.bfloat16, 12: torch.int32, 14: torch.int64}
        values, offset = [], 0
        for name, code, width, shape, stride, size in active.ports:
            value = torch.frombuffer(raw, dtype=types[code], count=size // width,
                                     offset=offset).reshape(shape)
            values.append((name, value))
            offset += size
        return prepare_host_frame(step, values)

    def commit_completed_run(self, report):
        self.provider.require_all_inputs_prepared()
        count = report.get("model_training_steps", report.get("completed_steps"))
        if (self._closed or self._completed or report.get("device_closed") is not True
                or type(count) is not int or count != self.provider.steps
                or report.get("device_epoch_counter_after_execution") != count
                or report.get("device_close_failure_owners_quarantined", False)):
            raise ValueError("Native input-tape commit needs actual complete device updates")
        self._committed = deepcopy(self.metadata["speculative_terminal_state"])
        self._completed = True

    def state_dict(self):
        return deepcopy(self._committed)

    def completed_token_counts(self):
        if not self._completed:
            raise ValueError("Prepared Native input bytes are not completed progress")
        return dict(self.metadata["token_counts"])

    def close(self):
        if not self._closed:
            self._stream.close()
            self._closed = True

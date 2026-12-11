"""Preplanned checkpoint I/O boundaries; no numerical HOST scheduling."""

from copy import deepcopy
import ctypes
import json
import os
from pathlib import Path
import uuid


CONTRACT = 'NATIVE_COMPLETED_UPDATE_CHECKPOINT_IO_V1'
NativeCheckpointCallback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64,
                                           ctypes.c_char_p, ctypes.c_void_p)


def _typed_optimizer_metadata(layout):
    """Retain the explicitly provided source metadata for typed checkpoints.

    New source layouts name the shared document common_optimizer_metadata.
    The historical optimizer_metadata key remains compatible when the common
    document is absent. Conflicting documents cannot silently choose a seed,
    source fingerprint or optimizer configuration.
    """
    if 'common_optimizer_metadata'in layout:
        metadata=layout['common_optimizer_metadata']
        if 'optimizer_metadata'in layout and layout['optimizer_metadata']!=metadata:
            raise ValueError('Typed checkpoint source optimizer metadata documents conflict')
    else:metadata=layout.get('optimizer_metadata')
    if not isinstance(metadata,dict)or not metadata:
        raise ValueError('Typed checkpoint requires its actual common source optimizer metadata')
    return metadata


def validate_boundary_microclock(receipt, event):
    """Require actual source RNG clocks only when that owner is present.

    The physical words and padding are read by the existing C++ owner after CQ
    completion. This validates their receipt; it never generates or advances RNG.
    Legacy deterministic checkpoint receipts retain their existing ABI.
    """
    prefix_required = event.get('source_microbatch_prefix_required', False)
    if type(prefix_required) is not bool:
        raise ValueError('Checkpoint source microbatch-prefix capability must be explicit')
    prefix = receipt.get('source_completed_microbatch_prefix')
    if prefix_required:
        if (not isinstance(prefix, dict)
                or prefix.get('contract') != 'SOURCE_COMPLETED_TYPED_INPUT_MICROBATCH_PREFIX_V1'
                or type(prefix.get('initial_completed_microbatches')) is not int
                or prefix['initial_completed_microbatches'] < 0
                or type(prefix.get('absolute_completed_microsteps')) is not int
                or prefix['absolute_completed_microsteps'] != event['absolute_micro_step']
                or prefix['absolute_completed_microsteps'] < prefix['initial_completed_microbatches'] + event['after_local_updates']
                or type(prefix.get('after_local_updates')) is not int
                or prefix['after_local_updates'] != event['after_local_updates']
                or type(prefix.get('completed_typed_input_frames')) is not int
                or prefix['completed_typed_input_frames'] != event['after_local_updates']
                or prefix.get('actual_input_id_ports_counted') is not True
                or prefix.get('device_completed_update_counter_verified') is not True):
            raise ValueError('Checkpoint completed microbatch prefix differs from actual typed input frames')
    elif prefix is not None:
        raise ValueError('Legacy checkpoint cannot claim an undeclared completed microbatch prefix')
    required = event.get('source_rng_microclock_required', False)
    if type(required) is not bool:
        raise ValueError('Checkpoint source RNG clock capability must be explicit')
    clock = receipt.get('source_rng_microclock')
    if not required:
        if clock is not None:
            raise ValueError('Deterministic checkpoint cannot claim source RNG clock evidence')
        return
    if (not isinstance(clock, dict)
            or clock.get('contract') != 'SOURCE_ORIGINAL_ORDINAL_CHECKPOINT_MICROCLOCK_V1'
            or type(clock.get('after_local_updates')) is not int
            or clock['after_local_updates'] != event['after_local_updates']
            or type(clock.get('absolute_completed_microsteps')) is not int
            or clock['absolute_completed_microsteps'] != event['absolute_micro_step']
            or clock.get('all_prepared_owners_checked') is not True
            or clock.get('private_padding_unchanged') is not True):
        raise ValueError('Checkpoint source RNG microclock lacks actual completed-prefix evidence')
    rows = clock.get('physical_owner_observations')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Checkpoint source RNG microclock has no physical owners')
    seen = set()
    current = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Checkpoint source RNG clock owner must be typed')
        block = row.get('block')
        micro = row.get('microbatch_index')
        observed = row.get('observed_absolute_microstep')
        expected = row.get('expected_absolute_microstep')
        last = row.get('last_local_update')
        address = row.get('physical_counter_address')
        if (not isinstance(block, str) or not block
                or type(micro) is not int or micro < 0
                or type(observed) is not int or not 0 <= observed < 2**32
                or type(expected) is not int or observed != expected
                or type(last) is not int or not 0 <= last <= event['after_local_updates']
                or type(address) is not int or address <= 0
                or row.get('executed_in_completed_prefix') is not (last != 0)
                or row.get('padding_unchanged') is not True
                or (block, micro) in seen):
            raise ValueError('Checkpoint source RNG physical owner or private padding differs')
        seen.add((block, micro))
        if block == event['body']:
            if last != event['after_local_updates']:
                raise ValueError('Checkpoint active source RNG owner has stale update generation')
            current[micro] = observed
    if (not current or sorted(current) != list(range(len(current)))
            or any(current[i] != current[0] + i for i in range(len(current)))
            or current[len(current)-1] + 1 != event['absolute_micro_step']):
        raise ValueError('Checkpoint active RNG clocks differ from the actual ordered microbatch window')


def checkpoint_schedule(program, metadata, *, steps):
    """Bind real data cursors to already proved per-body optimizer owners."""
    policy=(metadata or {}).get('checkpoint_policy')
    if policy is None or policy['strategy']=='none':
        return None
    if policy['strategy'] not in ('steps','epoch'):
        raise ValueError('Unknown Native checkpoint policy')
    typed='public_typed_optimizer_terminal_owners'in program
    if typed:
        from .native_typed_terminal_program import bind_typed_terminal_owners
        bind_typed_terminal_owners(program,steps=steps)
        owners=program['public_typed_optimizer_terminal_owners']
    else:
        owners=program['public_optimizer_terminal_owners']
        if (owners['contract']!='SOURCE_FINAL_EXPORT_PARALLEL_PHI_OWNER_BY_BLOCK_V1'
                or owners['source_final_bindings_preserved']is not True):
            raise ValueError('Checkpoint boundaries need original terminal-generation proofs')
    rows=metadata.get('checkpoint_updates')
    if not isinstance(rows,list):
        raise ValueError('Checkpoint policy needs its exact prepared update cursors')
    initial=metadata['initial_state']['completed_optimizer_updates']
    if policy['strategy']=='steps':
        expected=[local for local in range(1,steps+1)if(initial+local)%policy['steps']==0]
        if [row.get('after_local_updates')for row in rows]!=expected:
            raise ValueError('Native checkpoint cadence has missing or additional update events')
    previous=0;events=[]
    schedule=program['variant_schedule'];startup=schedule['startup']
    for row in rows:
        local=row['after_local_updates'];state=row['prepared_data']
        if (type(local)is not int or not previous<local<=steps
                or row['absolute_optimizer_step']!=initial+local
                or state['completed_optimizer_updates']!=initial+local
                or type(row['absolute_micro_step'])is not int
                or row['absolute_micro_step']<initial+local
                or state['completed_microbatches']!=row['absolute_micro_step']
                or row['reason']!=policy['strategy']
                or state['data_plan']!=metadata['initial_state']['data_plan']
                or state['input_contract']!=metadata['initial_state']['input_contract']):
            raise ValueError('Checkpoint event differs from prepared data/update clocks')
        if policy['strategy']=='steps' and row['absolute_optimizer_step']%policy['steps']:
            raise ValueError('Checkpoint step event differs from its absolute cadence')
        previous=local
        # Terminal serialization already publishes this completed generation.
        if local==steps:
            continue
        block=('first'if local==1 else startup[local-2]['block']if local<=len(startup)+1
               else schedule['cycle'][(local-len(startup)-2)%len(schedule['cycle'])]['block'])
        event_flags=dict(source_microbatch_prefix_required=True)
        if 'clock'in program.get('experimental_device_original_ordinal_rng',{}):
            event_flags['source_rng_microclock_required']=True
        event=dict(**event_flags,after_local_updates=local,
            absolute_optimizer_step=initial+local,absolute_micro_step=row['absolute_micro_step'],
            body=block,reason=row['reason'])
        if typed:
            event.update(source_identity=owners['source_identity'],
                terminal_layout_sha256=owners['terminal_layout_sha256'],
                state_lanes=[dict(lane=lane['lane'],tensor_key=lane['tensor_key'],
                                  state_label=lane['owners'][block])for lane in owners['lanes']])
        else:event['state_label']=owners['owners'][block]
        events.append(event)
    return dict(contract=CONTRACT,events=events,
                host_participation='EXPLICIT_CHECKPOINT_IO_ONLY;NO_NUMERICAL_DISPATCH',
                source_state_bindings_unchanged=True)


def bind_direct_checkpoint_owners(program):
    """Bind the same checkpoint publisher to the compiler's kept state cells."""
    boundaries = program["direct_physical_boundaries"]
    owners = boundaries["terminal_optimizer_cells"]
    variants = program["variant_schedule"]
    keeps = {"first": program["completion_keep_cells"]["first"]}
    keeps.update((row["block"], row["completion_keep_cells"])
                 for row in variants["startup"] + variants["cycle"])
    if (owners.keys() != keeps.keys()
            or any(type(cell) is not int or cell not in keeps[block] for block, cell in owners.items())
            or any(not any(op["kind"] == "submit" and cell in op["outputs"]
                           for op in program["blocks"][block])
                   for block, cell in owners.items())):
        raise ValueError("Direct checkpoint state is outside its verified completion owners")
    program["public_optimizer_terminal_owners"] = dict(
        contract="SOURCE_FINAL_EXPORT_PARALLEL_PHI_OWNER_BY_BLOCK_V1",
        owners=owners, source_final_bindings_preserved=True)


class CheckpointPublisher:
    """Durably publish each completed generation before device work continues."""

    def __init__(self, *, directory, metadata, schedule, layout, args, execution):
        self.directory=Path(directory);self.metadata=metadata;self.schedule=schedule
        self.layout=layout;self.args=args;self.execution=execution
        self.published=[];self.retained=[];self.error=None
        self._events=iter(schedule['events'])
        self.callback=NativeCheckpointCallback(self._publish)

    def _publish(self, local, encoded, context):
        try:
            from .native_checkpoint import completed_boundary_state,save_checkpoint
            event=next(self._events)
            if local!=event['after_local_updates']:
                raise ValueError('Native checkpoint callback is out of schedule')
            receipt=json.loads(encoded)
            typed='state_lanes'in event
            if typed:
                from .dense_mixed_lane_update import MixedLaneTerminalLayout
                from .native_typed_checkpoint_boundary import completed_boundary_typed_state
                terminal_layout=MixedLaneTerminalLayout.from_document(self.layout['source_typed_optimizer_lanes'])
                state,identity=completed_boundary_typed_state(self.directory/'execution',receipt,event,
                    terminal_layout=terminal_layout)
            else:state,identity=completed_boundary_state(self.directory/'execution',receipt,event)
            source=next(row for row in self.metadata['checkpoint_updates']
                        if row['after_local_updates']==local)
            data=deepcopy(source['prepared_data']);step=event['absolute_optimizer_step']
            target=self.directory/'checkpoints'/f'checkpoint_step{step}.pth'
            trainer_state=dict(prepared_data=data,micro_step=event['absolute_micro_step'],
                batch_in_epoch=data['cursor']['batch_cursor'],resident_optimizer_step=step)
            execution=dict(self.execution,checkpoint_boundary=receipt)
            if typed:
                from .native_typed_checkpoint import save_typed_checkpoint
                save_typed_checkpoint(target,optimizer_states=state,terminal_layout=terminal_layout,step=step,
                    epoch=data['cursor']['epoch'],save_optimizer_state=self.args.save_optimizer_state,
                    trainer_state=trainer_state,execution=execution,
                    optimizer_metadata=_typed_optimizer_metadata(self.layout))
            else:
                save_checkpoint(target,optimizer_state=state,layout=self.layout,step=step,
                    epoch=data['cursor']['epoch'],save_optimizer_state=self.args.save_optimizer_state,
                    trainer_state=trainer_state,execution=execution)
            row=dict(path=str(target),step=step,reason=event['reason'],physical_state=identity,
                     optimizer_state_saved=self.args.save_optimizer_state,
                     transport_payload_retained=bool(getattr(self.args,'audit_training_state',False)))
            self.published.append(row);self.retained.append(row)
            self._history()
            # Only files created by THIS publisher can be removed. Accepted
            # final checkpoints, external evidence and resume inputs are absent.
            limit=self.args.keep_last_checkpoints
            if len(self.retained)>limit:
                retired=self.retained[:-limit]if limit else self.retained[:]
                self.retained=self.retained[-limit:]if limit else []
                for old in retired:Path(old['path']).unlink()
                self._history()
            if not row['transport_payload_retained']:
                # This is only the duplicate raw transport produced at this
                # completed boundary. Keep its hash/receipt in history, while
                # the atomic .pth remains the requested model/state artifact.
                for item in identity['lanes']if typed else(identity,):Path(item['path']).unlink()
            return 0
        except BaseException as error:
            self.error=error
            return 1

    def _history(self):
        path=self.directory/'checkpoints'/'checkpoint_history.json'
        pending=path.with_name('.pending-history-'+uuid.uuid4().hex)
        try:
            with pending.open('x')as stream:
                json.dump(dict(contract=CONTRACT,published=self.published,
                               retained=self.retained),stream,indent=2)
                stream.write('\n');stream.flush();os.fsync(stream.fileno())
            os.replace(pending,path)
            descriptor=os.open(path.parent,os.O_DIRECTORY|os.O_RDONLY)
            try:os.fsync(descriptor)
            finally:os.close(descriptor)
        finally:pending.unlink(missing_ok=True)

    def require_complete(self):
        if self.error is not None:
            raise RuntimeError('Native checkpoint publication failed')from self.error
        if len(self.published)!=len(self.schedule['events']):
            raise ValueError('Native execution omitted requested checkpoint boundaries')

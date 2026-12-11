"""Bounded checkpoint leases for deterministic, explicit joint replay.

The complete original joint trajectory still runs first. Its actual layer
inputs, NOT the reported SDK inputs, seed local rematerialization. Numerical
owners, refreshed adapters and final-head authority are never replaced.
"""
from dataclasses import dataclass

JOINT_INPUT_REPLAY_SCHEDULE = 'completed_joint_inputs_one_local_backward_checkpoint_v1'
REPORTED_INPUT_REPLAY_SCHEDULE = 'completed_safe_reported_inputs_one_local_joint_checkpoint_v1'


def _projections(owner):
    return tuple({id(p): p for p in (*owner.projections.values(),
        *owner.gated_mlp.projections.values())}.values())


@dataclass(frozen=True)
class _JointInputLease:
    owner: object
    source: object
    generation: int
    projections: tuple
    mlp_generation: int
    norms: tuple
    attention_generation: int
    stateless_norms: tuple = ()
    owner_bindings: tuple = ()


def _same_items(current, saved):
    return (len(current) == len(saved) and all(name == old and value is owner
        for (name, value), (old, owner) in zip(current.items(), saved)))


def _stateless_owners_unchanged(owner, lease):
    mlp, attention, projections, mlp_projections, norms = lease.owner_bindings
    return (owner.gated_mlp is mlp and owner.logical_head_attention is attention
        and _same_items(owner.projections, projections) and _same_items(mlp.projections, mlp_projections)
        and _same_items(owner.native_norms, norms)
        and all(norm.caller is caller and norm.checkpoint_replay_identity() == identity
            for _, norm, caller, identity in lease.stateless_norms))


def _validate_stateless_checkpoints(owner, lease):
    if not _stateless_owners_unchanged(owner, lease):
        raise RuntimeError('joint stateless checkpoint lost its exact numerical owners/caller/geometry')
    for slot, norm, _, _ in lease.stateless_norms:
        norm.validate_replay_checkpoint(owner.pending['norms'][slot])


class DenseJointCheckpointLifetime:
    """One optimizer lease, original joint inputs, one expanded reverse layer."""
    _forward_phase = 'joint'
    _checkpoint_schedule = JOINT_INPUT_REPLAY_SCHEDULE
    _ready_at_finish = True

    def __init__(self, replay):
        self.replay = replay
        e = replay.engine
        self.batch_size=e.packed.shape.batch_size
        if (e.dropout_controller is not None or type(self.batch_size) is not int or self.batch_size<=0
                or not e.chain.layers or e.chain._failed or e.chain._pending):
            raise ValueError('joint checkpoint lifetime requires deterministic idle represented batch owners')
        self.batch_sequence=None
        if self.batch_size!=1:
            self.batch_sequence=getattr(e.packed.shape,'sequence_length',None)
            self._validate_batch_geometry()
        for owner in e.chain.layers:
            if (not getattr(owner, 'checkpoint_bound_destination_lifetime', False)
                    or owner.pending is not None or owner.gated_mlp is None
                    or not callable(getattr(owner.logical_head_attention, 'discard_completed_checkpoint', None))):
                raise ValueError('joint checkpoint lifetime needs explicit completed-checkpoint ownership')
        self.leases = []
        self.parameters = None
        self.state = 'idle'
        self.active = None
        self.active_attention_context = None
        self.next_layer = -1
        self.captured = self.rematerialized = self.completed = 0
        self.generations = 0

    def _validate_batch_geometry(self):
        if self.batch_size==1:return
        e=self.replay.engine
        selection=getattr(self.replay.profile,'selection',None)
        memory=getattr(selection,'physical_memory',None)
        b,s=self.batch_size,self.batch_sequence
        if (type(s) is not int or s<=0 or s%32
                or e.packed.shape.batch_size!=b or e.packed.shape.sequence_length!=s
                or selection is None or getattr(selection,'batch_size',None)!=b
                or getattr(selection,'canonical',None) is not getattr(e.packed,'canonical',None)
                or not isinstance(memory,dict) or memory.get('physical_batch_size')!=b
                or s not in memory.get('physical_sequence_buckets',())
                or memory.get('replay_checkpoint_schedule')!=self._checkpoint_schedule
                or memory.get('global_joint_replay_all_checkpoints_overlap_loss') is not False):
            raise ValueError('joint batch checkpoint needs its actual selected physical input-lifetime authority')
        for owner in e.chain.layers:
            attention=owner.logical_head_attention
            geometry=getattr(attention,'geometry',None)
            if (getattr(owner,'batch_size',None)!=b or getattr(owner,'sequence_length',None)!=s
                    or owner.tokens!=b*s or getattr(attention,'batch_size',None)!=b
                    or getattr(attention,'sequence_length',None)!=s
                    or getattr(geometry,'batch_size',None)!=b or getattr(geometry,'tokens',None)!=s):
                raise ValueError('joint batch checkpoint changed actual per-example attention or flat projection geometry')

    def begin(self, hidden):
        self._validate_batch_geometry()
        r = self.replay
        e = r.engine
        if (self.state not in ('idle', 'done') or self.active is not None or self.active_attention_context is not None
                or any(v is not None for v in self.leases)
                or r.ready or hidden is not r.input_hidden or e.optimizer_state is not r.parameters
                or e.chain._pending or e.chain._failed or r.profile.phase != self._forward_phase):
            raise RuntimeError('joint input leases require the unchanged pending optimizer/input')
        self.leases = []
        self.parameters = e.optimizer_state
        self.state = 'recording'
        self.next_layer = len(e.chain.layers)-1

    def capture(self, owner, source):
        """Called only AFTER the existing complete joint-forward boundary."""
        self._validate_batch_geometry()
        e = self.replay.engine
        index = len(self.leases)
        if (self.state != 'recording' or e.optimizer_state is not self.parameters
                or index >= len(e.chain.layers) or e.chain.layers[index] is not owner
                or self.replay.profile.phase != self._forward_phase or not e.chain._pending
                or owner.pending is None or owner.pending['generation'] != owner.generation
                or source.shape != (owner.tokens, owner.descriptor.hidden_size)
                or source.device != owner.device or source.dtype != e.optimizer_state.dtype):
            raise RuntimeError('completed joint checkpoint lost its actual input/generation/order')
        attention = owner.logical_head_attention
        context = owner.pending['attention']
        if attention.pending is not context:
            raise RuntimeError('completed joint attention checkpoint is not owned by this layer')
        projections = tuple((p, p.generation) for p in _projections(owner))
        # MatrixScaledRMS inherits the ordinary stateless flag from a literal
        # base, but its JOINT contract is explicitly generation/consumed based.
        # Only this separate, fully typed JOINT protocol selects the new path.
        stateless = any(getattr(n, 'checkpoint_joint_replay_stateless', False) for n in owner.native_norms.values())
        stateless_norms, bindings = (), ()
        if stateless:
            if (not owner.native_norms or any(not getattr(n, 'checkpoint_joint_replay_stateless', False)
                    or not callable(getattr(n, 'validate_replay_checkpoint', None))
                    or not callable(getattr(n, 'checkpoint_replay_identity', None))
                    for n in owner.native_norms.values())
                    or not callable(getattr(attention, 'checkpoint_replay_consumed', None))):
                raise RuntimeError('joint stateless replay requires explicit typed checkpoint owners')
            for slot, norm in owner.native_norms.items():
                norm.validate_replay_checkpoint(owner.pending['norms'][slot])
            stateless_norms = tuple((slot, n, n.caller, n.checkpoint_replay_identity())
                for slot, n in owner.native_norms.items())
            bindings = (owner.gated_mlp, attention, tuple(owner.projections.items()),
                tuple(owner.gated_mlp.projections.items()), tuple(owner.native_norms.items()))
            norms = ()
        else:
            norms = tuple((n, n.generation) for n in owner.native_norms.values())
        lease = _JointInputLease(owner, source, owner.generation, projections,
            owner.gated_mlp.generation, norms, attention.generation, stateless_norms, bindings)
        attention.discard_completed_checkpoint(context, completed_boundary=True)
        for p, _ in projections:
            p.pending = None
        owner.gated_mlp.pending = None
        owner.pending = None
        self.leases.append(lease)
        self.captured += 1

    def finish(self, final_hidden):
        self._validate_batch_geometry()
        r = self.replay
        if (self.state != 'recording' or len(self.leases) != len(r.engine.chain.layers)
                or r.ready is not self._ready_at_finish or final_hidden is not r.replay_hidden
                or r.engine.optimizer_state is not self.parameters
                or any(v.owner.pending is not None for v in self.leases)):
            raise RuntimeError('joint compaction lost the complete original final hidden')
        self.state = 'ready'

    def materialize(self, owner):
        self._validate_batch_geometry()
        r = self.replay
        e = r.engine
        if (self.state != 'ready' or self.active is not None or self.next_layer < 0
                or not r.ready or not r.head_ready or e.chain._failed or not e.chain._pending
                or e.optimizer_state is not self.parameters):
            raise RuntimeError('joint local replay requires one healthy paired head/optimizer')
        lease = self.leases[self.next_layer]
        if (lease is None or lease.owner is not owner or owner.generation != lease.generation
                or owner.pending is not None or owner.gated_mlp.pending is not None
                or owner.gated_mlp.generation != lease.mlp_generation
                or owner.logical_head_attention.pending is not None
                or owner.logical_head_attention.generation != lease.attention_generation
                or any(p.generation != g or p.pending is not None for p, g in lease.projections)
                or any(n.generation != g for n, g in lease.norms)
                or lease.stateless_norms and not _stateless_owners_unchanged(owner, lease)):
            raise RuntimeError('joint local replay lost its reverse-order current-generation lease')
        previous_phase = r.profile.phase
        heads = (owner.logical_head_attention, owner.gated_mlp)
        previous_flags = tuple(getattr(v, '_original_replay_phase', False) for v in heads)
        r.profile.phase = 'joint'
        try:
            for value in heads:
                value._original_replay_phase = True
            output = owner.forward(lease.source, save_backward=True)
            # SAME layer checkpoint/primal boundary as the original joint
            # forward; never refresh adapters or propagate this output onward.
            owner.rebind(e.chain._boundary, (output,))
            if owner.pending is None or owner.pending['generation'] != lease.generation:
                raise RuntimeError('joint rematerialization changed the decoder generation')
            if lease.stateless_norms:
                _validate_stateless_checkpoints(owner, lease)
                if (owner.generation != lease.generation or owner.gated_mlp.generation != lease.mlp_generation
                        or any(p.generation != g for p, g in lease.projections)
                        or owner.logical_head_attention.generation != lease.attention_generation+1
                        or owner.logical_head_attention.pending is not owner.pending['attention']):
                    raise RuntimeError('joint stateless rematerialization changed its parameter/attention generation')
                self.active_attention_context = owner.pending['attention']
            self.active = self.next_layer
            self.rematerialized += 1
        except BaseException:
            self.state = 'failed'
            raise
        finally:
            r.profile.phase = previous_phase
            for value, flag in zip(heads, previous_flags, strict=True):
                value._original_replay_phase = flag

    def complete(self, owner):
        """Called after the EXISTING synchronized layer-backward boundary."""
        self._validate_batch_geometry()
        if self.state != 'ready' or self.active != self.next_layer or self.active is None:
            raise RuntimeError('joint backward has no matching expanded checkpoint')
        lease = self.leases[self.next_layer]
        if (lease.owner is not owner or self.replay.engine.optimizer_state is not self.parameters
                or owner.pending is not None or owner.gated_mlp.pending is not None
                or owner.logical_head_attention.pending is not None
                or any(p.pending is not None or p.generation != g for p, g in lease.projections)
                or any(n.generation != g+1 or n.consumed != n.generation for n, g in lease.norms)
                or lease.stateless_norms and (not _stateless_owners_unchanged(owner, lease)
                    or owner.generation != lease.generation or owner.gated_mlp.generation != lease.mlp_generation
                    or owner.logical_head_attention.generation != lease.attention_generation+1
                    or not owner.logical_head_attention.checkpoint_replay_consumed(self.active_attention_context))):
            raise RuntimeError('joint backward did not consume its actual checkpoint generation')
        self.leases[self.next_layer] = None
        self.next_layer -= 1
        self.active = None
        self.active_attention_context = None
        self.completed += 1
        if self.next_layer < 0:
            assert all(v is None for v in self.leases)
            self.parameters = None
            self.state = 'done'
            self.generations += 1

    def provenance(self):
        result=dict(contract=JOINT_INPUT_REPLAY_SCHEDULE, state=self.state,
            captured_joint_inputs=self.captured, local_rematerializations=self.rematerialized,
            completed_local_backwards=self.completed, completed_optimizer_generations=self.generations,
            retained_joint_inputs=sum(v is not None for v in self.leases),
            expanded_checkpoint_layers=int(self.active is not None),
            inputs_are_original_joint_NOT_reported_SDK=True,
            original_joint_final_hidden_preserved=True, numerical_accepted=False)
        if self.batch_size!=1:
            result.update(physical_batch_size=self.batch_size,physical_sequence=self.batch_sequence,
                projection_rows=self.batch_size*self.batch_sequence)
        return result

"""Original forward inputs + one local checkpoint for deterministic dense owners.

This is NOT the reported/JOINT replay contract. The ordinary forward still
produces the authoritative head input. Only completed checkpoints are dropped;
the same layer rematerializes from its actual original input before backward.
No parameter refresh, neighbor propagation, new fence, host read or math owner.
"""
from dataclasses import dataclass

FORWARD_INPUT_CHECKPOINT_SCHEDULE = 'completed_forward_inputs_one_local_backward_checkpoint_v1'


@dataclass(frozen=True)
class _ForwardLease:
    owner: object
    source: object
    generation: int
    projections: tuple
    norms: tuple
    attention: object
    attention_generation: int
    mlp: object
    mlp_generation: object


def _checkpoint_attention(owner):
    logical = getattr(owner, 'logical_head_attention', None)
    if logical is not None:
        return logical
    from .dense_two_axis_canonical_eager_attention import CanonicalTwoAxisEagerAttention
    from .dense_interleaved_eager_attention import DenseInterleavedEagerAttention
    from .dense_padded_interleaved_eager_attention import DensePaddedInterleavedEagerAttention
    bridge = getattr(owner, 'eager_attention', None)
    if (isinstance(bridge, (DenseInterleavedEagerAttention, DensePaddedInterleavedEagerAttention))
            and type(bridge.owner) is CanonicalTwoAxisEagerAttention):
        return bridge.owner
    raise ValueError('forward input lifetime has no represented deterministic attention checkpoint owner')


def _projections(owner):
    values = [*owner.projections.values()]
    if owner.gated_mlp is not None:
        values.extend(owner.gated_mlp.projections.values())
    return tuple({id(value): value for value in values}.values())


def _norm_checkpoint_owned(norm, saved):
    if hasattr(saved, 'owner'):
        return saved.owner is norm
    # Typed RMS/literal callers own immutable per-forward checkpoint values,
    # not a mutable generation. The actual norm OBJECT is leased separately.
    caller = getattr(norm, 'caller', None)
    return (getattr(norm, 'checkpoint_replay_stateless', False) and caller is not None
        and getattr(saved, 'caller_sha256', None) == caller.sha256
        and tuple(i for i, _ in getattr(saved, 'bindings', ())) == norm.saved_indices)


def _same_projection_owners(owner, lease):
    current = _projections(owner)
    return (len(current) == len(lease.projections)
        and all(value is saved for value, (saved, _) in zip(current, lease.projections)))


class DenseForwardCheckpointLifetime:
    """Explicit deterministic checkpoints over actual flattened B*S rows."""
    def __init__(self, engine):
        if (engine.dropout_controller is not None or engine.global_edges is not None
                or engine.compiled_replay_owner is not None
                or type(engine.packed.shape.batch_size) is not int or engine.packed.shape.batch_size <= 0
                or engine.chain._pending or engine.chain._failed or not engine.chain.layers):
            raise ValueError('forward input lifetime requires an idle deterministic ordinary engine')
        batch = engine.packed.shape.batch_size
        if batch != 1:
            sequence = getattr(engine.packed.shape, 'sequence_length', None)
            if (type(sequence) is not int or sequence <= 0 or sequence % 32
                    or any(getattr(owner, 'batch_size', None) != batch
                        or getattr(owner, 'sequence_length', None) != sequence
                        or owner.tokens != batch*sequence for owner in engine.chain.layers)):
                raise ValueError('forward input lifetime requires actual per-example sequence and B*S layer rows')
        for owner in engine.chain.layers:
            mlp = owner.gated_mlp
            if (owner.pending is not None
                    or mlp is not None and (not getattr(mlp, 'checkpoint_replay_same_generation', False)
                        or mlp.pending is not None)
                    or not getattr(owner, 'checkpoint_bound_destination_lifetime', False)
                    or not callable(getattr(_checkpoint_attention(owner), 'discard_completed_checkpoint', None))
                    or not owner.native_norms or getattr(owner, 'norms', {})
                    or any(not getattr(norm, 'checkpoint_replay_stateless', False) for norm in owner.native_norms.values())):
                raise ValueError('forward input lifetime requires explicit stateless norm/attention/checkpoint owners')
        self.engine = engine
        self.leases = []
        self.parameters = self.active = None
        self.state = 'idle'
        self.next_layer = -1
        self.captured = self.rematerialized = self.completed = self.generations = 0

    def validate_idle(self):
        if (self.state not in ('idle', 'done') or self.parameters is not None or self.active is not None
                or any(lease is not None for lease in self.leases)):
            raise RuntimeError('cannot replace/checkpoint parameters during forward input leases')

    def begin(self):
        self.validate_idle()
        e = self.engine
        if (e.chain._pending or e.chain._failed or e._pending_shape is not None or e._pending_gradients is not None
                or e.compiled_replay_owner is not None):
            raise RuntimeError('forward input leases require the healthy idle original optimizer generation')
        self.leases = []
        self.parameters = e.optimizer_state
        self.state = 'recording'
        self.next_layer = len(e.chain.layers) - 1

    def capture(self, owner, source):
        """AFTER the existing synchronized original layer-forward boundary."""
        e = self.engine
        index = len(self.leases)
        if (self.state != 'recording' or e.optimizer_state is not self.parameters or not e.chain._pending
                or index >= len(e.chain.layers) or e.chain.layers[index] is not owner
                or owner.pending is None or owner.pending['generation'] != owner.generation
                or 'dropout_frame' in owner.pending or source.shape != (owner.tokens, owner.descriptor.hidden_size)
                or source.dtype != e.optimizer_state.dtype or source.device != owner.device):
            raise RuntimeError('forward checkpoint lost its actual input/generation/order')
        context = owner.pending['attention']
        attention = _checkpoint_attention(owner)
        if (attention.pending is not context or any(p.pending is None or p.pending.generation != p.generation
                for p in _projections(owner))
                or any(not _norm_checkpoint_owned(norm, owner.pending['norms'][slot])
                    for slot, norm in owner.native_norms.items())
                or owner.gated_mlp is not None and (owner.gated_mlp.pending is None
                    or owner.gated_mlp.pending[2] != owner.gated_mlp.generation)):
            raise RuntimeError('forward checkpoint has unowned attention/projection/normalization state')
        lease = _ForwardLease(owner, source, owner.generation,
            tuple((p, p.generation) for p in _projections(owner)),
            tuple(owner.native_norms.items()), attention, attention.generation, owner.gated_mlp,
            None if owner.gated_mlp is None else owner.gated_mlp.generation)
        attention.discard_completed_checkpoint(context, completed_boundary=True)
        for projection, _ in lease.projections:
            projection.pending = None
        if owner.gated_mlp is not None:
            owner.gated_mlp.pending = None
        owner.pending = None
        self.leases.append(lease)
        self.captured += 1

    def finish(self):
        if (self.state != 'recording' or len(self.leases) != len(self.engine.chain.layers)
                or self.engine.optimizer_state is not self.parameters
                or any(lease.owner.pending is not None for lease in self.leases)):
            raise RuntimeError('forward compaction lost a completed original decoder input')
        self.state = 'ready'

    def require_final_head_generation(self, owner):
        """The compacted original forward, not a nonexistent expanded CP.

        The final norm retires its real FP32 adjoint BEFORE any decoder layer
        rematerializes. Lease exactly that unchanged optimizer/layer generation;
        never relax the expanded-checkpoint guards used by layer backward.
        """
        e=self.engine
        if (self.state!='ready' or self.active is not None
                or self.next_layer!=len(e.chain.layers)-1 or len(self.leases)!=len(e.chain.layers)
                or not e.chain._pending or e.chain._failed or e._pending_shape is None
                or e._pending_gradients is not None or e.optimizer_state is not self.parameters
                or owner is not e.chain.layers[-1]):
            raise RuntimeError('final head lost its complete original-forward optimizer/generation lease')
        lease=self.leases[-1]
        if (lease is None or lease.owner is not owner or owner.generation!=lease.generation
                or owner.pending is not None or _checkpoint_attention(owner).pending is not None
                or _checkpoint_attention(owner) is not lease.attention
                or _checkpoint_attention(owner).generation!=lease.attention_generation
                or len(owner.native_norms)!=len(lease.norms)
                or any(owner.native_norms.get(slot) is not norm for slot,norm in lease.norms)
                or owner.gated_mlp is not lease.mlp or not _same_projection_owners(owner,lease)
                or (None if owner.gated_mlp is None else owner.gated_mlp.generation)!=lease.mlp_generation
                or owner.gated_mlp is not None and owner.gated_mlp.pending is not None
                or any(p.pending is not None or p.generation!=generation for p,generation in lease.projections)):
            raise RuntimeError('final head lost its actual unchanged decoder checkpoint lease')
        return self.parameters

    def materialize(self, owner):
        e = self.engine
        if (self.state != 'ready' or self.active is not None or self.next_layer < 0
                or e.chain._failed or not e.chain._pending or e._pending_shape is None
                or e._pending_gradients is not None or e.optimizer_state is not self.parameters):
            raise RuntimeError('local forward rematerialization lost its optimizer/head lifetime')
        lease = self.leases[self.next_layer]
        if (lease is None or lease.owner is not owner or owner.generation != lease.generation
                or owner.pending is not None or _checkpoint_attention(owner).pending is not None
                or _checkpoint_attention(owner) is not lease.attention
                or _checkpoint_attention(owner).generation != lease.attention_generation
                or len(owner.native_norms) != len(lease.norms)
                or any(owner.native_norms.get(slot) is not norm for slot,norm in lease.norms)
                or owner.gated_mlp is not lease.mlp or not _same_projection_owners(owner,lease)
                or (None if owner.gated_mlp is None else owner.gated_mlp.generation) != lease.mlp_generation
                or owner.gated_mlp is not None and owner.gated_mlp.pending is not None
                or any(p.generation != generation or p.pending is not None for p, generation in lease.projections)):
            raise RuntimeError('local forward rematerialization lost its reverse-order current-generation lease')
        try:
            output = owner.forward(lease.source, save_backward=True)
            owner.rebind(e.chain._boundary, (output,))
            if (owner.generation != lease.generation or owner.pending is None
                    or owner.pending['generation'] != lease.generation
                    or owner.gated_mlp is not None and (owner.gated_mlp.generation != lease.mlp_generation
                        or owner.gated_mlp.pending is None or owner.gated_mlp.pending[2] != lease.mlp_generation)
                    or _checkpoint_attention(owner) is not lease.attention
                    or _checkpoint_attention(owner).generation != lease.attention_generation + 1):
                raise RuntimeError('local forward rematerialization changed its owner generation')
            self.active = self.next_layer
            self.rematerialized += 1
        except BaseException:
            self.state = 'failed'
            raise

    def complete(self, owner):
        """AFTER the existing synchronized layer-backward completion boundary."""
        if self.state != 'ready' or self.active is None or self.active != self.next_layer:
            raise RuntimeError('local backward has no matching expanded checkpoint')
        lease = self.leases[self.next_layer]
        if (lease.owner is not owner or self.engine.optimizer_state is not self.parameters
                or owner.pending is not None or _checkpoint_attention(owner).pending is not None
                or _checkpoint_attention(owner) is not lease.attention
                or _checkpoint_attention(owner).generation != lease.attention_generation + 1
                or len(owner.native_norms) != len(lease.norms)
                or any(owner.native_norms.get(slot) is not norm for slot,norm in lease.norms)
                or owner.gated_mlp is not lease.mlp or not _same_projection_owners(owner,lease)
                or (None if owner.gated_mlp is None else owner.gated_mlp.generation) != lease.mlp_generation
                or owner.gated_mlp is not None and owner.gated_mlp.pending is not None
                or any(p.pending is not None or p.generation != generation for p, generation in lease.projections)):
            raise RuntimeError('local backward did not consume its actual current checkpoint')
        self.leases[self.next_layer] = None
        self.next_layer -= 1
        self.active = None
        self.completed += 1
        if self.next_layer < 0:
            self.parameters = None
            self.state = 'done'
            self.generations += 1

    def provenance(self):
        return dict(contract=FORWARD_INPUT_CHECKPOINT_SCHEDULE, state=self.state,
            captured_original_forward_inputs=self.captured, local_rematerializations=self.rematerialized,
            completed_local_backwards=self.completed, completed_backward_generations=self.generations,
            retained_original_forward_inputs=sum(lease is not None for lease in self.leases),
            expanded_checkpoint_layers=int(self.active is not None),
            original_forward_output_NOT_replaced=True, parameter_refresh_during_rematerialization=False,
            numerical_accepted=False, physical_peak='UNKNOWN')

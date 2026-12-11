"""Private bucket resources on the existing completed-gradient protocol.

This is preparation/lifetime metadata, not a scheduler, numerical operation or
allocator.  A missing pending VJP is never treated as completion.  The caller
must enter ``complete`` only after its EXISTING merged-gradient device-data
boundary (which performs _xla_sync_multi(wait=True)).  No tensor.wait, new queue
barrier, CPU read, physical alias assumption or estimated-memory credit occurs.
"""
from dataclasses import dataclass

import torch


def _source_signature(value):
    if not isinstance(value, torch.nn.Parameter) or value.requires_grad or value.device.type != 'cpu':
        raise ValueError('Shared immutable root needs its actual frozen HOST source Parameter')
    return (int(value._version), tuple(value.shape), value.dtype, tuple(value.stride()),
            value.storage_offset(), value.device, value.untyped_storage().data_ptr(), value.data_ptr())


class FrozenModuleParameterPool:
    """Share ONLY the same actual immutable source Parameter, never equal bytes.

    Original Parameter identity is retained by the observation.  Buffers,
    mutable norm statistics, dtype conversions and reduced-storage frontends
    are intentionally not pooled.  This pool is scoped to one same-device
    module-edge instance, not a process-global cache.
    """
    def __init__(self, *, device, boundary):
        self.device, self.boundary = torch.device(device), boundary
        self._entries = {}
        self.reuses = self.unshared_ports = 0

    def _place(self, value):
        from .segmented_resident_engine import building_symbolic_streamed_graph, stream_initialized_input

        if value.device.type == 'cpu' and building_symbolic_streamed_graph():
            return stream_initialized_input('module.frozen_parameter', value, self.device)
        return value.to(self.device)

    def acquire(self, original, fallback):
        if original is None or not isinstance(original, torch.nn.Parameter) or original.device.type != 'cpu':
            self.unshared_ports += 1
            return self._place(fallback)
        signature = _source_signature(original)
        key = id(original)
        old = self._entries.get(key)
        if old is not None:
            source, expected, leaf = old
            if source is not original or signature != expected:
                raise RuntimeError('Actual frozen source Parameter changed after its module upload')
            self.reuses += 1
            return leaf
        if (tuple(fallback.shape) != tuple(original.shape) or fallback.dtype != original.dtype
                or tuple(fallback.stride()) != tuple(original.stride())
                or fallback.device != original.device or fallback.data_ptr() != original.data_ptr()):
            raise ValueError('Shared frozen port must be the unchanged actual source Parameter view')
        leaf, = self.boundary((self._place(fallback),))
        if (tuple(leaf.shape) != tuple(original.shape) or leaf.dtype != original.dtype
                or leaf.device != self.device or tuple(leaf.stride()) != tuple(original.stride())):
            raise ValueError('Frozen module upload changed its original typed layout')
        self._entries[key] = (original, signature, leaf)
        return leaf

    def require_unchanged(self):
        for source, expected, _ in self._entries.values():
            if _source_signature(source) != expected:
                raise RuntimeError('Actual frozen source Parameter changed after its module upload')

    def report(self):
        return dict(contract='ACTUAL_SOURCE_PARAMETER_IDENTITY_SHARED_MODULE_LEAVES_V1',
            unique_source_parameters=len(self._entries), reused_port_bindings=self.reuses,
            unshared_ports=self.unshared_ports,
            unique_logical_bytes=sum(p.numel()*p.element_size() for p, _, _ in self._entries.values()),
            physical_allocation_bytes=None, physical_peak_bytes=None,
            buffer_or_reduced_storage_sharing=False,
            physical_alias_credit_claimed=False)


def _module_leaves(owner, seen=None):
    """Only actual known compositions, without arbitrary attribute recursion."""
    from .dense_trainable_modules import TrainableModuleOwner
    from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding
    from .dense_module_input_owner import DenseSourceInputPrefixOwner
    from .dense_module_causal_edges import DenseSourceNormHeadOwner
    from .dense_trainable_bridge import DenseTrainableNormBinding
    seen = set() if seen is None else seen
    if id(owner) in seen:
        return
    seen.add(id(owner))
    if isinstance(owner, (TrainableModuleOwner, SourceTTTrainableLayerNormBinding)):
        yield owner
    elif isinstance(owner, DenseTrainableNormBinding):
        if owner._gradients is not None or owner._caller_source_shape is not None:
            raise RuntimeError('Module norm still owns a saved gradient/caller generation')
        yield from _module_leaves(owner.owner, seen)
    elif isinstance(owner, DenseSourceInputPrefixOwner):
        if owner.pending is not None or owner._norm_saved:
            raise RuntimeError('Input prefix still owns its recorded VJP generation')
        for child in (*owner.lookups.values(), *(item[1] for item in owner.norms.values())):
            yield from _module_leaves(child, seen)
        # Original ordinal coefficient ownership stays with its existing
        # controller; no RNG or coefficient lifetime is changed here.
    elif isinstance(owner, DenseSourceNormHeadOwner):
        if owner.pending is not None:
            raise RuntimeError('Norm/head still owns its recorded VJP generation')
        yield from _module_leaves(owner.norm, seen)
        yield from _module_leaves(owner.head, seen)
    else:
        # SourceStorageModuleLifecycle owns private Parameter.data bindings in
        # addition to .current.  They cannot be freed by clearing a dictionary.
        # Preserve/report that resource rather than mutate unqualified roots.
        yield owner


def _binding(owner):
    from .dense_trainable_modules import TrainableModuleOwner
    from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding
    if isinstance(owner, TrainableModuleOwner):
        if owner.pending is not None:
            raise RuntimeError('Cannot retire module roots before its VJP was consumed')
        return owner.replay.current
    if isinstance(owner, SourceTTTrainableLayerNormBinding):
        if owner.pending is not None or owner._gradients is not None:
            raise RuntimeError('Cannot retire source norm before all named gradients were consumed')
        return owner.current
    return getattr(owner, 'current', None)


@dataclass
class _BoundaryTicket:
    issuer: object
    sequence: int
    authority: object
    records: tuple
    consumed: bool = False


def _completed_gradient_device(value):
    """Metadata only: one Tensor or a nonempty exact-tuple Tensor tree.

    The caller already completed its existing tensor-tree device boundary.
    This validates its actual typed lanes without casting/concatenating them,
    adding synchronization, or retaining a gradient arena in the receipt.
    """
    if isinstance(value, torch.Tensor):
        return value.device
    if type(value) is not tuple or not value:
        raise RuntimeError('Completed gradient must be a Tensor or nonempty exact-tuple Tensor tree')
    devices = tuple(_completed_gradient_device(item) for item in value)
    if any(device != devices[0] for device in devices[1:]):
        raise RuntimeError('Completed gradient lanes must share the same actual device boundary')
    return devices[0]


class CompletedModuleBucketBindings:
    """Retire known roots only after the caller's actual completed boundary.

    Tickets bind the exact packed authority and owner generations captured
    BEFORE the completed-gradient call.  They cannot be replayed or used after
    a refresh.  Reports hold no tensors/arenas after ticket consumption.
    """
    def __init__(self):
        self.completed = 0
        self.retired_aliases = 0
        self.last = None

    def capture(self, sequence, authority, owners):
        seen, records = set(), []
        for root in owners:
            for owner in _module_leaves(root, seen):
                current = _binding(owner)
                records.append((owner, getattr(owner, 'generation', None), current,
                    tuple((name, value, int(value._version)) for name, value in (current or {}).items())))
        return _BoundaryTicket(self, sequence, authority, tuple(records))

    def complete(self, ticket, *, authority, completed_gradient, boundary_kind):
        if (type(ticket) is not _BoundaryTicket or ticket.issuer is not self or ticket.consumed
                or ticket.authority is not authority
                or boundary_kind not in ('EXISTING_XLA_SYNC_MULTI_WAIT_DEVICE_DATA', 'HOST_TEST_ONLY')):
            raise RuntimeError('Module retirement needs its exact fresh completed-gradient boundary ticket')
        gradient_device = _completed_gradient_device(completed_gradient)
        if ((gradient_device.type == 'xla') !=
                (boundary_kind == 'EXISTING_XLA_SYNC_MULTI_WAIT_DEVICE_DATA')):
            raise RuntimeError('A HOST diagnostic is not a completed DEVICE gradient boundary')
        # Validate the complete roster before releasing any one binding.
        for owner, generation, current, values in ticket.records:
            if (getattr(owner, 'generation', None) != generation or _binding(owner) is not current
                    or any(current.get(name) is not value or int(value._version) != version
                           for name, value, version in values)):
                raise RuntimeError('Module binding/parameter generation changed across completion')
        from .dense_trainable_modules import TrainableModuleOwner
        from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding
        retired, retained = 0, []
        for owner, _, current, _ in ticket.records:
            if isinstance(owner, TrainableModuleOwner):
                retired += len(owner.observation.parameter_ports) if current is not None else 0
                owner.replay.current = None
            elif isinstance(owner, SourceTTTrainableLayerNormBinding):
                retired += len(owner.parameter_names) if current is not None else 0
                owner.current = owner.authority = None
                algorithm = owner.owned_bf16_algorithm
                if algorithm is not None:
                    for name in owner.trainable_local:
                        setattr(algorithm, 'effective_' + name, None)
            else:
                retained.append(dict(owner=type(owner).__module__+'.'+type(owner).__qualname__,
                    current_aliases=len(current or {}), reason='PRIVATE_PARAMETER_DATA_OR_UNQUALIFIED_BINDING'))
        ticket.consumed = True
        ticket.records = ()  # Never keep old packed arenas in the receipt.
        ticket.authority = None
        self.completed += 1
        self.retired_aliases += retired
        self.last = dict(sequence=ticket.sequence, boundary=boundary_kind,
            retired_logical_parameter_aliases=retired, retained_bindings=retained)
        return self.report()

    def report(self):
        return dict(contract='MODULE_BUCKET_ROOT_RETIREMENT_AFTER_EXISTING_COMPLETED_GRADIENT_V1',
            completed_boundaries=self.completed, retired_logical_parameter_aliases=self.retired_aliases,
            last=self.last, additional_barriers=0, pending_none_is_NOT_completion=True,
            decoder_projection_bindings='UNCHANGED_NOT_RELEASED_BY_THIS_MODULE_EDGE_HELPER',
            retained_bucket_workspace_bytes=None, physical_peak_bytes=None,
            physical_alias_credit_claimed=False, numerical_accepted=False, physical_accepted=False)

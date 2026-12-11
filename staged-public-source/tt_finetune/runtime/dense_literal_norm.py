"""Literal typed norm checkpoints with explicit compiled-reference boundaries.

Raw frozen BF16 affine state keeps its original device ancestry. The caller's
recorded forward and backward operations are replayed unchanged. Neither a
fused forward kernel's private statistics nor a CPU-prepared FP32 gamma may
replace the actual backward checkpoint.

This owner is explicit infrastructure, not default admission or a universal
RMS rounding policy. The appropriate whole-training reference must select its
adjoint boundary. Existing Qwen staged/tensor-power owners are untouched.
"""
from dataclasses import dataclass, replace
import hashlib
import json

import torch

from .dense_centered_norm_caller import DenseCenteredNormCaller, _OPS
from .dense_native_layer_norm import DenseNativeLayerNorm
from .dense_native_rms_norm import _node_references
from .dense_projection import DenseDestinations
from .dense_rms_norm_caller import DenseRMSNormCaller, _decode


@dataclass(frozen=True)
class DenseLiteralNormCheckpoint:
    bindings: tuple
    caller_sha256: str
    physical_shape: tuple
    # Existing matrix-specific/B1 producers use the original three arguments.
    # Explicit batched literal owners must record their full caller geometry.
    caller_shape: tuple | None = None

    @property
    def tensors(self):
        return tuple(value for _, value in self.bindings)

    def rebind(self, boundary):
        values = tuple(boundary(self.tensors))
        if len(values) != len(self.bindings) or any(
                a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a, b in zip(self.tensors, values)):
            raise ValueError('literal checkpoint rebind changed its tensor contract')
        return replace(self, bindings=tuple((index, value)
            for (index, _), value in zip(self.bindings, values)))


def terminal_float_adjoint_index(caller):
    """Identify, never erase, the recorded F32 -> BF16 input-adjoint edge."""
    terminal = caller.backward_nodes[-1]
    if (terminal.output != caller.gradient_index
            or terminal.operator != 'aten._to_copy.default'
            or terminal.dtype != torch.bfloat16 or len(terminal.args) != 1
            or terminal.args[0][0] != 'tensor'
            or dict(terminal.kwargs).get('dtype') != ('literal', torch.bfloat16)):
        raise ValueError('adjacent norm handoff requires an explicit terminal BF16 cast')
    index = terminal.args[0][1]
    producer = next((node for node in caller.backward_nodes if node.output == index), None)
    if producer is None or producer.dtype != torch.float32:
        raise ValueError('adjacent norm handoff requires its recorded F32 producer')
    return index


class DenseLiteralNorm(DenseNativeLayerNorm):
    """Replay actual typed norm; own its checkpoint and numerical output root.

    ``consumer`` preserves the consumer-owned output shape, including references
    requiring tensor-power. ``caller`` retires the original 3D BF16 adjoint
    before exposing its matrix view; this is a real extra device boundary, not
    an algebraically harmless view. Neither mode implies numerical acceptance.
    """
    checkpoint_replay_stateless = True

    def __init__(self, caller, weight, *, rows, device, destinations, prefix,
                 adjoint_boundary='consumer', caller_batch_size=1):
        self.device = torch.device(device)
        if (not isinstance(caller, (DenseRMSNormCaller, DenseCenteredNormCaller))
                or type(rows) is not int or rows <= 0 or self.device.type not in ('cpu', 'xla')
                or type(caller_batch_size) is not int or caller_batch_size <= 0 or rows % caller_batch_size
                or not isinstance(destinations, DenseDestinations) or destinations.device != self.device
                or not isinstance(prefix, str) or not prefix
                or not isinstance(weight, torch.Tensor) or weight.device.type != 'cpu'
                or weight.dtype != torch.bfloat16 or weight.requires_grad
                or weight.shape != (caller.hidden_width,)
                or self.device.type == 'xla' and (rows % 32 or caller.hidden_width % 32
                    or (rows // caller_batch_size) % 32)
                or adjoint_boundary not in ('consumer', 'caller')):
            raise ValueError('literal norm requires typed caller, frozen BF16 affine state and explicit geometry/boundary')
        expected = hashlib.sha256(json.dumps(caller.provenance(), sort_keys=True).encode()).hexdigest()
        if caller.sha256 != expected:
            raise ValueError('literal norm caller fingerprint changed')
        caller.epsilon
        self.rows, self.width, self.caller = rows, caller.hidden_width, caller
        # The compiled caller's example axis is a numerical boundary. Keep
        # its actual [B,S,H], not a mathematically equivalent [1,B*S,H].
        self.caller_shape = (caller_batch_size, rows // caller_batch_size, self.width)
        self.destinations, self.prefix = destinations, prefix
        self.adjoint_boundary = adjoint_boundary
        from .segmented_resident_engine import stream_initialized_input
        self.raw_gamma, = self._boundary((
            stream_initialized_input(f"{prefix}.gamma", weight.detach(), self.device),))
        produced = {node.output for node in caller.backward_nodes}
        required = set().union(*(_node_references(node) for node in caller.backward_nodes)) - produced - {2}
        self.saved_indices = tuple(sorted(required))

    def _literal_replay(self, nodes, values):
        shape = self.caller_shape
        for node in nodes:
            result = _OPS[node.operator](*(_decode(value, values, shape) for value in node.args),
                **{key: _decode(value, values, shape) for key, value in node.kwargs})
            if result.dtype != node.dtype or result.device != self.device:
                raise ValueError('literal replay changed recorded dtype/device')
            values[node.output] = result

    @torch.no_grad()
    def forward(self, source):
        self._check(source)
        values = {0: source.reshape(self.caller_shape), 1: self.raw_gamma}
        self._literal_replay(self.caller.forward_nodes, values)
        indices = (self.caller.output_index, *self.saved_indices)
        # Detach aliases are deduplicated by identity, never by equal values.
        roots = tuple({id(values[index]): values[index] for index in indices}.values())
        leaves = self._boundary(roots)
        mapping = dict(zip(map(id, roots), leaves, strict=True))
        bound = {index: mapping[id(values[index])] for index in indices}
        saved = DenseLiteralNormCheckpoint(tuple((index, bound[index]) for index in self.saved_indices),
            self.caller.sha256, (self.rows, self.width), self.caller_shape)
        return bound[self.caller.output_index].reshape_as(source), saved

    def _adjoint_values(self, saved, gradient, *, allow_float=False):
        if (gradient.shape != (self.rows, self.width) or gradient.device != self.device
                or gradient.dtype not in ((torch.bfloat16, torch.float32) if allow_float else (torch.bfloat16,))
                or not isinstance(saved, DenseLiteralNormCheckpoint)
                or saved.caller_sha256 != self.caller.sha256
                or saved.physical_shape != (self.rows, self.width)
                or (saved.caller_shape if saved.caller_shape is not None
                    else (1, self.rows, self.width)) != self.caller_shape
                or tuple(index for index, _ in saved.bindings) != self.saved_indices
                or any(value.device != self.device or value.dtype not in (torch.bfloat16, torch.float32)
                    for value in saved.tensors)):
            raise ValueError('literal adjoint requires its unchanged same-forward checkpoint/gradient ABI')
        values = {**dict(saved.bindings), 2: gradient.reshape(self.caller_shape)}
        self._literal_replay(self.caller.backward_nodes, values)
        return values

    @torch.no_grad()
    def backward(self, saved, gradient):
        value = self._adjoint_values(saved, gradient)[self.caller.gradient_index]
        if self.adjoint_boundary == 'caller':
            value, = self._boundary((value,))
        return value.reshape_as(gradient)

    @torch.no_grad()
    def backward_edges(self, saved, gradient):
        """Explicit adjacent-norm ABI: retain BOTH rounded and F32 producers.

        The caller must own their consumers and retirement. Never let the BF16
        residual derivative silently replace an adjacent norm's F32 input, or
        use the F32 producer to bypass the residual's required BF16 rounding.
        """
        index = terminal_float_adjoint_index(self.caller)
        values = self._adjoint_values(saved, gradient, allow_float=True)
        return (values[self.caller.gradient_index].reshape_as(gradient),
                values[index].reshape_as(gradient))

    def boundary_tensors(self):
        return (self.raw_gamma,)

    def rebind_leaves(self, mapping):
        self.raw_gamma = mapping[id(self.raw_gamma)]

    def provenance(self):
        return dict(contract='literal_typed_norm_forward_checkpoint_v1',
            caller_sha256=self.caller.sha256, caller=self.caller.provenance(),
            physical_shape=[self.rows, self.width], saved_forward_indices=list(self.saved_indices),
            **(dict(caller_shape=list(self.caller_shape), actual_batch_axis_preserved=True)
                if self.caller_shape[0] != 1 else {}),
            frozen_prefix='raw_BF16_device_leaf_then_original_recorded_device_ancestry',
            forward_root='original_3D_caller_output_plus_its_actual_input_adjoint_leaves',
            backward_root=self.adjoint_boundary, extra_adjoint_device_retirement=self.adjoint_boundary == 'caller',
            numerical_accepted=False, lifecycle_accepted=False, installed_in_public_engine=False)

"""Distinct actual RMS graph owner; existing Qwen staged owner is untouched.

Frozen-only affine prefixes run once on CPU, never on evolved activations or
gradients. Forward and input adjoint replay the observed typed graph on the
requested device. Native numerical/public qualification remains pending.
"""
from dataclasses import dataclass, replace

import torch

from .dense_native_layer_norm import DenseNativeLayerNorm
from .dense_projection import DenseDestinations
from .dense_rms_norm_caller import DenseRMSNormCaller, _OPS, _decode


def _references(encoded):
    kind, item = encoded
    return {item} if kind == 'tensor' else (
        set().union(*(_references(v) for v in item)) if kind == 'sequence' else set())


def _node_references(node):
    return set().union(*(_references(v) for v in node.args), *(_references(v) for _, v in node.kwargs))


@dataclass(frozen=True)
class DenseRMSCheckpoint:
    bindings: tuple
    caller_sha256: str

    @property
    def tensors(self):
        return tuple(value for _, value in self.bindings)

    def rebind(self, boundary):
        values = tuple(boundary(self.tensors))
        if len(values) != len(self.bindings) or any(a.shape != b.shape or a.dtype != b.dtype
                or a.device != b.device for a, b in zip(self.tensors, values)):
            raise ValueError('RMS checkpoint boundary changed its actual saved tensor contract')
        return replace(self, bindings=tuple((index, value) for (index, _), value in zip(self.bindings, values)))


class DenseNativeRMSNorm(DenseNativeLayerNorm):
    """Only inherits the qualified word-widen / destination lifetime helper."""
    checkpoint_replay_stateless = True
    def __init__(self, caller, weight, *, rows, device, destinations, prefix):
        self.device, self.rows = torch.device(device), rows
        if (not isinstance(caller, DenseRMSNormCaller) or type(rows) is not int or rows <= 0
                or self.device.type not in ('cpu', 'xla') or not isinstance(destinations, DenseDestinations)
                or destinations.device != self.device or not isinstance(prefix, str) or not prefix
                or (self.device.type == 'xla' and (rows % 32 or caller.hidden_width % 32))
                or not isinstance(weight, torch.Tensor) or weight.device.type != 'cpu'
                or weight.dtype != torch.bfloat16 or weight.requires_grad
                or weight.shape != (caller.hidden_width,)):
            raise ValueError('RMS owner requires actual typed caller, frozen weight and explicit physical geometry')
        self.caller, self.width = caller, caller.hidden_width
        self.destinations, self.prefix = destinations, prefix
        # Keep source-independent arithmetic in its ORIGINAL CPU dtype/phase.
        # This is immutable frozen-state preparation, not host model execution.
        frozen = {1: weight.detach()}
        for node in caller.forward_nodes:
            if _node_references(node) <= frozen.keys():
                value = _OPS[node.operator](*(_decode(v, frozen, (1, rows, self.width)) for v in node.args),
                    **{k: _decode(v, frozen, (1, rows, self.width)) for k, v in node.kwargs})
                if value.dtype != node.dtype:
                    raise ValueError('frozen RMS affine prefix changed its recorded dtype')
                frozen[node.output] = value
        from .segmented_resident_engine import stream_initialized_input

        device_values = tuple(stream_initialized_input(f"{prefix}.frozen.{index}", value, self.device)
                              for index, value in frozen.items())
        self.frozen = dict(zip(frozen, self._boundary(device_values), strict=True))
        produced = {node.output for node in caller.backward_nodes}
        needed = set().union(*(_node_references(node) for node in caller.backward_nodes)) - produced - {2} - frozen.keys()
        self.saved_indices = tuple(sorted(needed))

    def _replay_device(self, nodes, bindings):
        shape = (1, self.rows, self.width)
        for node in nodes:
            if node.output in self.frozen:
                bindings[node.output] = self.frozen[node.output]
                continue
            args = tuple(_decode(v, bindings, shape) for v in node.args)
            kwargs = {k: _decode(v, bindings, shape) for k, v in node.kwargs}
            if (self.device.type == 'xla' and node.operator == 'aten._to_copy.default'
                    and args[0].dtype == torch.bfloat16 and kwargs['dtype'] == torch.float32):
                # This is a raw word widening, not an SFPU cast/zero multiply.
                if args[0].shape != shape:
                    raise ValueError('evolved RMS widening needs its complete observed B1 matrix')
                result = self._widen(args[0].reshape(self.rows, self.width),
                    'node_' + str(node.output)).reshape(shape)
            else:
                result = _OPS[node.operator](*args, **kwargs)
            if result.dtype != node.dtype or result.device != self.device:
                raise ValueError('native RMS replay changed observed dtype/device')
            bindings[node.output] = result

    @torch.no_grad()
    def forward(self, source):
        self._check(source)
        values = {0: source.reshape(1, self.rows, self.width), **self.frozen}
        self._replay_device(self.caller.forward_nodes, values)
        saved = DenseRMSCheckpoint(tuple((index, values[index]) for index in self.saved_indices), self.caller.sha256)
        return values[self.caller.output_index].reshape_as(source), saved

    @torch.no_grad()
    def backward(self, saved, gradient):
        self._check(gradient)
        if (not isinstance(saved, DenseRMSCheckpoint) or saved.caller_sha256 != self.caller.sha256
                or tuple(index for index, _ in saved.bindings) != self.saved_indices
                or any(value.device != self.device or value.dtype not in (torch.bfloat16, torch.float32)
                       for value in saved.tensors)):
            raise ValueError('RMS input adjoint needs its unchanged actual forward checkpoint')
        values = {**dict(saved.bindings), **self.frozen, 2: gradient.reshape(1, self.rows, self.width)}
        self._replay_device(self.caller.backward_nodes, values)
        return values[self.caller.gradient_index].reshape_as(gradient)

    def boundary_tensors(self):
        return tuple(self.frozen.values())

    def rebind_leaves(self, mapping):
        self.frozen = {index: mapping[id(value)] for index, value in self.frozen.items()}

    def provenance(self):
        return dict(contract='actual_rms_graph_manual_input_adjoint_v1', caller_sha256=self.caller.sha256,
            caller=self.caller.provenance(), physical_shape=[self.rows, self.width],
            saved_forward_indices=list(self.saved_indices), frozen_prefix='CPU_original_dtype_once_then_immutable_device_data',
            forward_owner='typed_actual_graph_device_replay', backward_owner='typed_actual_input_adjoint_device_replay',
            native_owner_implemented=True, numerical_accepted=False, lifecycle_accepted=False)

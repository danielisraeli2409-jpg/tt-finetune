"""Typed centered normalization replay; no device autograd or CPU activations.

Only immutable frozen-gamma preparation runs on CPU. Actual forward and input
adjoint nodes execute on the requested device with the discovered boundaries.
CPU replay evidence is not native numerical qualification.
"""
from dataclasses import dataclass, replace
import hashlib
import json

import torch

from .dense_centered_norm_caller import DenseCenteredNormCaller, _OPS, _decode
from .dense_native_layer_norm import DenseNativeLayerNorm
from .dense_native_rms_norm import _node_references
from .dense_projection import DenseDestinations
from .dense_centered_norm_contract import TYPED_CONTRACT, LITERAL_CONTRACT


@dataclass(frozen=True)
class DenseCenteredNormCheckpoint:
    bindings: tuple
    caller_sha256: str

    @property
    def tensors(self):
        return tuple(value for _, value in self.bindings)

    def rebind(self, boundary):
        values = tuple(boundary(self.tensors))
        if len(values) != len(self.bindings) or any(a.shape != b.shape or a.dtype != b.dtype
                or a.device != b.device for a, b in zip(self.tensors, values)):
            raise ValueError('centered checkpoint boundary changed the actual saved tensor contract')
        return replace(self, bindings=tuple((i, v) for (i, _), v in zip(self.bindings, values)))


class DenseNativeCenteredNorm(DenseNativeLayerNorm):
    """Inherit only the word-widen / explicit destination lifetime helpers."""
    checkpoint_replay_stateless = True
    checkpoint_joint_replay_stateless = True
    def __init__(self, caller, weight, *, rows, device, destinations, prefix,
                 execution_contract=TYPED_CONTRACT,caller_batch_size=1):
        self.device, self.rows = torch.device(device), rows
        if (not isinstance(caller, DenseCenteredNormCaller) or type(rows) is not int or rows <= 0
                or self.device.type not in ('cpu', 'xla') or not isinstance(destinations, DenseDestinations)
                or destinations.device != self.device or not isinstance(prefix, str) or not prefix
                or (self.device.type == 'xla' and (rows % 32 or caller.hidden_width % 32))
                or not isinstance(weight, torch.Tensor) or weight.device.type != 'cpu'
                or weight.dtype != torch.bfloat16 or weight.requires_grad or weight.shape != (caller.hidden_width,)
                or execution_contract not in (TYPED_CONTRACT, LITERAL_CONTRACT)
                or type(caller_batch_size) is not int or caller_batch_size<=0 or rows%caller_batch_size
                or caller_batch_size!=1 and execution_contract!=LITERAL_CONTRACT
                or self.device.type=='xla' and (rows//caller_batch_size)%32):
            raise ValueError('centered owner requires actual typed caller, raw frozen gamma and physical geometry')
        caller.epsilon
        self.caller, self.width = caller, caller.hidden_width
        self.caller_shape=(caller_batch_size,rows//caller_batch_size,self.width)
        self.execution_contract = execution_contract
        self.checkpoint_caller_sha256 = caller.sha256
        if execution_contract == LITERAL_CONTRACT:
            expected = hashlib.sha256(json.dumps(caller.provenance(), sort_keys=True).encode()).hexdigest()
            if caller.sha256 != expected:
                raise ValueError('literal centered caller fingerprint changed')
            identity=dict(
                caller_sha256=caller.sha256, contract=execution_contract,
                physical_shape=[rows, self.width])
            if caller_batch_size!=1:identity['caller_shape']=list(self.caller_shape)
            self.checkpoint_caller_sha256 = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.destinations, self.prefix = destinations, prefix
        frozen = {1: weight.detach()}
        for node in caller.forward_nodes:
            if execution_contract == LITERAL_CONTRACT:
                # Keep BOTH raw gamma and source-cast ancestry. Precomputing
                # the gamma prefix selects a different compiler RMS boundary.
                break
            if _node_references(node) <= frozen.keys():
                value = _OPS[node.operator](*(_decode(v, frozen, self.caller_shape) for v in node.args),
                    **{k: _decode(v, frozen, self.caller_shape) for k, v in node.kwargs})
                if value.dtype != node.dtype:
                    raise ValueError('frozen centered gamma preparation changed its observed dtype')
                frozen[node.output] = value
        from .segmented_resident_engine import stream_initialized_input

        device_values = tuple(stream_initialized_input(f"{prefix}.frozen.{index}", value, self.device)
                              for index, value in frozen.items())
        self.frozen = dict(zip(frozen, self._boundary(device_values), strict=True))
        produced = {node.output for node in caller.backward_nodes}
        needed = set().union(*(_node_references(n) for n in caller.backward_nodes)) - produced - {2} - frozen.keys()
        self.saved_indices = tuple(sorted(needed))
        # Structural metadata only: no new tensor, numerical replay or mutable
        # forward generation. Literal gamma casts retain their vector shape.
        shapes = {0: self.caller_shape, 1: (self.width,)}
        types = {0: torch.bfloat16, 1: torch.bfloat16}
        for node in caller.forward_nodes:
            shape = tuple(torch.broadcast_shapes(*(shapes[i] for i in _node_references(node))))
            if node.operator == 'aten.mean.dim':
                axes = _decode(node.args[1], {}, self.caller_shape)
                keep = _decode(node.args[2], {}, self.caller_shape)
                axes = tuple(i % len(shape) for i in axes)
                shape = tuple(1 if i in axes else n for i, n in enumerate(shape)) if keep else tuple(
                    n for i, n in enumerate(shape) if i not in axes)
            shapes[node.output], types[node.output] = shape, node.dtype
        self.checkpoint_schema = tuple((i, shapes[i], types[i]) for i in self.saved_indices)

    def validate_replay_checkpoint(self, saved):
        """Require the literal caller/physical schema, never the raw caller SHA."""
        if (not isinstance(saved, DenseCenteredNormCheckpoint)
                or saved.caller_sha256 != self.checkpoint_caller_sha256
                or tuple(i for i, _ in saved.bindings) != self.saved_indices
                or any(tuple(value.shape) != shape or value.dtype != dtype or value.device != self.device
                    for (_, value), (_, shape, dtype) in zip(saved.bindings, self.checkpoint_schema, strict=True))):
            raise ValueError('centered replay needs its unchanged literal checkpoint/physical schema')

    def checkpoint_replay_identity(self):
        identity=(self.caller.sha256, json.dumps(self.caller.provenance(), sort_keys=True),
            self.checkpoint_caller_sha256, self.execution_contract, self.rows, self.width,
            self.device, self.saved_indices, self.checkpoint_schema)
        return identity if self.caller_shape[0]==1 else (*identity,self.caller_shape)

    def _replay_device(self, nodes, values):
        shape = self.caller_shape
        for node in nodes:
            if node.output in self.frozen:
                values[node.output] = self.frozen[node.output]
                continue
            args = tuple(_decode(v, values, shape) for v in node.args)
            kwargs = {k: _decode(v, values, shape) for k, v in node.kwargs}
            if (self.execution_contract == TYPED_CONTRACT and self.device.type == 'xla' and node.operator == 'aten._to_copy.default'
                    and args[0].dtype == torch.bfloat16 and kwargs['dtype'] == torch.float32):
                if args[0].shape != shape:
                    raise ValueError('centered widening needs the entire actual B1 matrix')
                result = self._widen(args[0].reshape(self.rows, self.width), 'node_' + str(node.output)).reshape(shape)
            else:
                result = _OPS[node.operator](*args, **kwargs)
            if result.dtype != node.dtype or result.device != self.device:
                raise ValueError('centered device replay changed an observed dtype/device')
            values[node.output] = result

    @torch.no_grad()
    def forward(self, source):
        self._check(source)
        values = {0: source.reshape(self.caller_shape), **self.frozen}
        self._replay_device(self.caller.forward_nodes, values)
        saved = DenseCenteredNormCheckpoint(tuple((i, values[i]) for i in self.saved_indices), self.checkpoint_caller_sha256)
        return values[self.caller.output_index].reshape_as(source), saved

    @torch.no_grad()
    def backward(self, saved, gradient):
        self._check(gradient)
        if (not isinstance(saved, DenseCenteredNormCheckpoint) or saved.caller_sha256 != self.checkpoint_caller_sha256
                or tuple(i for i, _ in saved.bindings) != self.saved_indices
                or any(v.device != self.device or v.dtype not in (torch.bfloat16, torch.float32) for v in saved.tensors)):
            raise ValueError('centered adjoint needs its unchanged actual forward checkpoint')
        values = {**dict(saved.bindings), **self.frozen, 2: gradient.reshape(self.caller_shape)}
        self._replay_device(self.caller.backward_nodes, values)
        return values[self.caller.gradient_index].reshape_as(gradient)

    def boundary_tensors(self):
        return tuple(self.frozen.values())

    def rebind_leaves(self, mapping):
        self.frozen = {i: mapping[id(v)] for i, v in self.frozen.items()}

    def provenance(self):
        result = dict(contract=TYPED_CONTRACT, caller_sha256=self.caller.sha256,
            caller=self.caller.provenance(), physical_shape=[self.rows, self.width],
            saved_forward_indices=list(self.saved_indices), frozen_prefix='CPU_original_dtype_once_then_immutable_device_data',
            forward_owner='typed_actual_centered_graph_device_replay', backward_owner='typed_actual_input_adjoint_device_replay',
            native_owner_implemented=True, numerical_accepted=False, lifecycle_accepted=False)
        if self.execution_contract == LITERAL_CONTRACT:
            result.update(contract=LITERAL_CONTRACT, checkpoint_caller_sha256=self.checkpoint_caller_sha256,
                frozen_prefix='raw_BF16_device_leaf_then_original_recorded_device_ancestry',
                forward_owner='literal_actual_centered_graph_existing_checkpoint_boundary',
                backward_owner='literal_actual_input_adjoint_existing_consumer_boundary')
        if self.caller_shape[0]!=1:
            result.update(caller_shape=list(self.caller_shape),actual_batch_axis_preserved=True)
        return result

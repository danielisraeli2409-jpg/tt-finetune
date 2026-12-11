"""Original Float32 Linear source callable/VJP for cold Native preparation.

The recorded meta bias reduction is not the independently captured TT Linear
contract. Keep the original high-level operation and its actual TT autograd
until Native compilation has captured the complete programs. This is not a
HOST-autograd implementation of steady-state training or a public admission.
"""
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F


def _version(value):
    return int(value._version)


@dataclass(frozen=True)
class SourceTTLinearCheckpoint:
    owner: object
    generation: int
    authority: object
    source: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor | None
    versions: tuple[int, ...]

    @property
    def tensors(self):
        return tuple(value for value in (self.source, self.weight, self.bias)
                     if value is not None)

    def require_unchanged_runtime_inputs(self):
        if tuple(_version(value) for value in self.tensors) != self.versions:
            raise RuntimeError("Source Linear checkpoint operand mutated before its VJP")

    def rebind(self, boundary):
        self.require_unchanged_runtime_inputs()
        old, new = self.tensors, tuple(boundary(self.tensors))
        if len(old) != len(new) or any(
                a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                or a.stride() != b.stride() for a, b in zip(old, new, strict=True)):
            raise ValueError("Source Linear boundary changed a typed operand/layout")
        return replace(self, source=new[0], weight=new[1],
                       bias=new[2] if self.bias is not None else None,
                       versions=tuple(_version(value) for value in new))


class SourceTTFloat32LinearOwner:
    """Generation-safe original F.linear + autograd, preserving all F32 roots.

    Uses the same forward/backward/refresh/boundary ABI as TrainableModuleOwner.
    Backward rematerializes only this deterministic Linear from its exact saved
    generation. It neither invents a sum nor retains an opaque autograd graph
    across source device-data boundaries. Selection is deliberately explicit
    until independent TT and full Native proof exist.
    """
    safe_default = False
    typed_projection_checkpoint = True
    owns_source_module_parameters = True

    def __init__(self, module, *, parameter_names, input_shape, device,
                 boundary=lambda values: values, allow_frozen=False):
        shape = tuple(input_shape)
        if (type(module) is not nn.Linear or getattr(module.forward, "__func__", None) is not nn.Linear.forward
                or module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                or module._backward_pre_hooks or not shape
                or any(type(n) is not int or n <= 0 for n in shape)
                or shape[-1] != module.in_features):
            raise ValueError("Source Linear needs the actual unmodified callable and caller shape")
        if type(allow_frozen) is not bool or not callable(boundary):
            raise ValueError("Source Linear needs an explicit frozen policy and source boundary")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "xla"):
            raise ValueError("Source Linear needs the actual CPU control or XLA preparation device")
        actual = dict(module.named_parameters(recurse=False))
        expected = {"weight": (module.out_features, module.in_features)}
        if module.bias is not None:
            expected["bias"] = (module.out_features,)
        if (set(actual) != set(expected) or any(
                tuple(value.shape) != expected[name] or value.dtype != torch.float32
                or not value.is_contiguous() for name, value in actual.items())):
            raise ValueError("Float32 source Linear cannot round or replace original parameter dtypes/layouts")
        self.trainable_local = tuple(name for name, value in actual.items() if value.requires_grad)
        if (not self.trainable_local and not allow_frozen
                or set(parameter_names) != set(self.trainable_local)
                or any(not isinstance(value, str) or not value for value in parameter_names.values())
                or len(set(parameter_names.values())) != len(parameter_names)):
            raise ValueError("Source Linear needs exact actual trainable names once in source order")
        self.names = dict(parameter_names)
        self.parameter_names = tuple(self.names[name] for name in self.trainable_local)
        self.input_shape = shape
        self.output_shape = (*shape[:-1], module.out_features)
        self.input_dtype = torch.float32
        self.metadata = {name: (tuple(value.shape), value.dtype, tuple(value.stride()))
                         for name, value in actual.items()}
        self.boundary, self.allow_frozen = boundary, allow_frozen
        self.frozen = {name: value.detach().to(self.device) for name, value in actual.items()
                       if not value.requires_grad}
        if self.frozen:
            keys = tuple(self.frozen)
            values = self._boundary(tuple(self.frozen.values()))
            self.frozen = dict(zip(keys, values, strict=True))
        self.current = self.pending = self.authority = None
        self.generation = self.forward_calls = self.rematerializations = self.completed_backwards = 0

    def _boundary(self, values):
        old, new = tuple(values), tuple(self.boundary(tuple(values)))
        if len(old) != len(new) or any(
                a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                or a.stride() != b.stride() for a, b in zip(old, new, strict=True)):
            raise ValueError("Source Linear boundary changed exact source operand metadata")
        return new

    def refresh(self, logical_state):
        if self.pending is not None:
            raise RuntimeError("Consume Source Linear backward before parameter refresh")
        current = dict(self.frozen)
        for name in self.trainable_local:
            if self.names[name] not in logical_state:
                raise ValueError("Current state omits actual Linear parameter: " + self.names[name])
            value = logical_state[self.names[name]]
            shape, dtype, stride = self.metadata[name]
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                    or value.dtype != dtype or value.device != self.device
                    or tuple(value.stride()) != stride):
                raise ValueError("Current Linear parameter changed its source type/layout")
            current[name] = value
        self.current, self.authority = current, object()
        self.generation += 1

    def _tensor(self, value, shape, role):
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or value.dtype != self.input_dtype or value.device != self.device
                or not value.is_contiguous()):
            raise ValueError("Source Linear " + role + " changed its actual typed caller contract")
        return value

    @torch.no_grad()
    def forward(self, source, *, save_backward=True):
        if self.current is None or self.pending is not None:
            raise RuntimeError("Source Linear needs a healthy refreshed idle generation")
        if type(save_backward) is not bool:
            raise ValueError("Source Linear checkpoint selection must be boolean")
        source = self._tensor(source, self.input_shape, "input")
        weight, bias = self.current["weight"], self.current.get("bias")
        output = F.linear(source, weight, bias)
        self._tensor(output, self.output_shape, "output")
        if save_backward:
            values = tuple(value for value in (source, weight, bias) if value is not None)
            self.pending = SourceTTLinearCheckpoint(self, self.generation, self.authority,
                source, weight, bias, tuple(_version(value) for value in values))
        self.forward_calls += 1
        return output

    def backward(self, gradient):
        saved = self.pending
        if (not isinstance(saved, SourceTTLinearCheckpoint) or saved.owner is not self
                or saved.generation != self.generation or saved.authority is not self.authority):
            raise RuntimeError("Source Linear VJP needs its same-owner unconsumed generation")
        saved.require_unchanged_runtime_inputs()
        gradient = self._tensor(gradient, self.output_shape, "output gradient")
        # High-level source autograd is only cold program preparation. Native
        # must capture these exact programs; no HOST numerical work at runtime.
        with torch.enable_grad():
            source = saved.source.detach().requires_grad_(True)
            actual = {"weight": saved.weight, "bias": saved.bias}
            actual = {name: value.detach().requires_grad_(name in self.trainable_local)
                      for name, value in actual.items() if value is not None}
            result = F.linear(source, actual["weight"], actual.get("bias"))
            targets = (source, *(actual[name] for name in self.trainable_local))
            values = torch.autograd.grad(result, targets, gradient, retain_graph=False,
                                         create_graph=False, allow_unused=False)
        dx, *parameters = values
        self._tensor(dx, self.input_shape, "input gradient")
        named = {}
        for name, value in zip(self.trainable_local, parameters, strict=True):
            shape, dtype, _ = self.metadata[name]
            if tuple(value.shape) != shape or value.dtype != dtype or value.device != self.device:
                raise ValueError("Original Source Linear VJP changed a parameter gradient contract")
            named[self.names[name]] = value
        self.pending = None
        self.rematerializations += 1
        self.completed_backwards += 1
        return dx, named

    def boundary_tensors(self):
        values = list(self.frozen.values())
        if self.current is not None:
            values.extend(self.current.values())
        if self.pending is not None:
            values.extend(self.pending.tensors)
        return tuple({id(value): value for value in values}.values())

    def rebind_leaves(self, mapping):
        leaf = lambda value: mapping[id(value)]
        self.frozen = {name: leaf(value) for name, value in self.frozen.items()}
        if self.current is not None:
            self.current = {name: leaf(value) for name, value in self.current.items()}
        if self.pending is not None:
            self.pending = self.pending.rebind(lambda values: tuple(leaf(value) for value in values))

    def provenance(self):
        return dict(contract="ACTUAL_SOURCE_TT_FLOAT32_LINEAR_SAME_GENERATION_V1",
            input_shape=self.input_shape, input_dtype=str(self.input_dtype),
            output_shape=self.output_shape, parameter_names=self.parameter_names,
            trainable_local=self.trainable_local,
            frozen_only_explicitly_selected=self.allow_frozen and not self.trainable_local,
            forward_owner="original_nn.Linear_F.linear",
            backward_owner="original_highlevel_Linear_autograd_in_cold_preparation",
            checkpoint="original_source_current_parameter_aliases_with_generation_version_guards",
            rematerializations=self.rematerializations, completed_backwards=self.completed_backwards,
            recorded_meta_reduction_replayed=False, dtype_conversion=False,
            steady_Native_HOST_autograd_allowed=False, public_admission=False,
            numerical_accepted=False, physical_accepted=False, lifecycle_accepted=False)

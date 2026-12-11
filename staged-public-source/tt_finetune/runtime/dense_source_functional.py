"""Actual source-functional F32 modules for cold Native program preparation.

No attention/norm derivative is reimplemented here. The original module and
its original installed-device autograd own the arithmetic. The existing
Native compiler must capture/lower those literal programs before this can be
selected. This candidate does not admit public Float32 training, RNG replay,
streaming attention or HOST work on the steady-state Native critical path.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from copy import deepcopy
import hashlib
import inspect
import json
import math
from pathlib import Path

import torch
from torch import nn

from .dense_input_edges import _isolated_modules


DETERMINISTIC_SOURCE = "EXPLICIT_DETERMINISTIC_SOURCE_CALLER_V1"
_DTYPES = (torch.float32, torch.int32, torch.int64, torch.bool)


def _contiguous_stride(shape):
    stride, result = 1, []
    for size in reversed(shape):
        result.append(stride)
        stride *= size
    return tuple(reversed(result))


@dataclass(frozen=True)
class SourceTensorPort:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    differentiable: bool = False
    stride: tuple[int, ...] | None = None

    def __post_init__(self):
        if (not isinstance(self.name, str) or not self.name or not isinstance(self.shape, tuple)
                or not self.shape or any(type(n) is not int or n <= 0 for n in self.shape)
                or self.dtype not in _DTYPES or type(self.differentiable) is not bool
                or self.differentiable and self.dtype is not torch.float32):
            raise ValueError("Source tensor port needs its positive, actual typed caller contract")
        stride = self.stride if self.stride is not None else _contiguous_stride(self.shape)
        if (not isinstance(stride, tuple) or len(stride) != len(self.shape)
                or any(type(n) is not int or n < 0 for n in stride)):
            raise ValueError("Source tensor port needs its actual tensor stride")
        object.__setattr__(self, "stride", stride)

    def require(self, value, device):
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != self.shape
                or value.dtype != self.dtype or value.device != device
                or tuple(value.stride()) != self.stride):
            raise ValueError("Source tensor port changed shape/dtype/device/stride: " + self.name)
        return value

    def document(self):
        return dict(name=self.name, shape=self.shape, dtype=str(self.dtype),
                    differentiable=self.differentiable, stride=self.stride)


@dataclass(frozen=True)
class SourceTensorRef:
    name: str


def _call_tree(value, ports=None):
    """Only actual declared tensor ports and immutable source call options."""
    if isinstance(value, SourceTensorRef):
        if not isinstance(value.name, str) or not value.name:
            raise ValueError("Source call reference needs a real input name")
        return {"tensor_port": value.name} if ports is None else ports[value.name]
    if isinstance(value, tuple):
        return tuple(_call_tree(item, ports) for item in value)
    if isinstance(value, list):
        return [_call_tree(item, ports) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _call_tree(item, ports) for key, item in value.items()}
    if value is None or type(value) in (str, bool, int) or type(value) is float and math.isfinite(value):
        return value
    raise ValueError("Source call cannot hide a tensor, mutable cache, callable or untyped option")


def _references(value):
    if isinstance(value, SourceTensorRef):
        return {value.name}
    if isinstance(value, (tuple, list)):
        return set().union(*(_references(item) for item in value)) if value else set()
    if isinstance(value, dict):
        return set().union(*(_references(item) for item in value.values())) if value else set()
    return set()


def _version(value):
    return int(value._version)


def _metadata(value):
    return tuple(value.shape), value.dtype, tuple(value.stride())


def _same_boundary(old, new):
    if len(old) != len(new) or any(_metadata(a) != _metadata(b) or a.device != b.device
                                 for a, b in zip(old, new, strict=True)):
        raise ValueError("Source functional boundary changed typed operands/layout")
    return new


def _callable_provenance(module):
    result = []
    for name, child in module.named_modules(remove_duplicate=False):
        function = getattr(child.forward, "__func__", child.forward)
        filename = inspect.getsourcefile(function)
        try:
            text = inspect.getsource(function)
        except (OSError, TypeError):
            raise ValueError("Original source callable needs inspectable pinned Python source") from None
        path = Path(filename).resolve() if filename else None
        result.append(dict(path=name, module_type=type(child).__module__ + "." + type(child).__qualname__,
            callable=getattr(function, "__qualname__", type(function).__qualname__),
            source_file=None if path is None else str(path),
            source_file_sha256=None if path is None else hashlib.sha256(path.read_bytes()).hexdigest(),
            callable_sha256=hashlib.sha256(text.encode()).hexdigest(), training=bool(child.training)))
    return tuple(result)


def _stateless_peft_strategy(value):
    """Pin the actual PEFT static strategy; never ignore executable objects."""
    if not type(value).__module__.startswith("peft.tuners.lora."):
        return None
    from peft.tuners.lora.layer import LoraVariant
    if not isinstance(value, LoraVariant):
        return None
    if vars(value):
        raise ValueError("Source PEFT strategy has mutable/cached instance state")
    classes=[]
    for cls in type(value).__mro__:
        if cls is object:
            continue
        if not issubclass(cls, LoraVariant):
            raise ValueError("Source PEFT strategy has an unrepresented class owner")
        methods={}
        constants={}
        for name, item in vars(cls).items():
            if name in ("__module__", "__doc__", "__dict__", "__weakref__", "__annotations__"):
                continue
            if name in ("__slots__", "__slotnames__") and not item:
                continue
            if isinstance(item, staticmethod):
                function=item.__func__
                path=inspect.getsourcefile(function)
                if path is None:
                    raise ValueError("Source PEFT strategy requires inspectable original static methods")
                methods[name]=dict(callable=function.__module__+"."+function.__qualname__,
                    callable_sha256=hashlib.sha256(inspect.getsource(function).encode()).hexdigest(),
                    source_file_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
            elif name.startswith("__") or callable(item) or hasattr(item, "__get__"):
                raise ValueError("Source PEFT strategy has dynamic class/descriptor state: "+cls.__name__+"."+name+" ("+type(item).__name__+")")
            else:
                constants[name]=_static_value(item)
        classes.append(dict(type=cls.__module__+"."+cls.__qualname__,
            source_sha256=hashlib.sha256(inspect.getsource(cls).encode()).hexdigest(),
            original_static_methods=methods,constants=constants))
    return dict(stateless_original_peft_strategy=classes,
        actual_instance_state_empty=True,source_methods_NOT_replaced=True)


def _static_value(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Nonfinite static source attribute needs an explicit typed input")
        return value
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    if isinstance(value, (tuple, list)):
        return tuple(_static_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return {"immutable_set": sorted((_static_value(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True))}
    if isinstance(value, dict) and all(type(key) in (str, int) for key in value):
        return {str(key): _static_value(item) for key, item in value.items()}
    if callable(value) and inspect.isfunction(value):
        filename = inspect.getsourcefile(value)
        return dict(callable=value.__module__ + "." + value.__qualname__,
                    source_file_sha256=None if filename is None else hashlib.sha256(Path(filename).read_bytes()).hexdigest())
    strategy = _stateless_peft_strategy(value)
    if strategy is not None:
        return strategy
    if hasattr(value, "to_dict"):
        # Actual immutable HF configuration is metadata, never a tensor source.
        from transformers import PretrainedConfig
        if isinstance(value, PretrainedConfig):
            configuration = value.to_dict()
            for name in ("_attn_implementation", "_attn_implementation_internal"):
                if hasattr(value, name):
                    configuration[name] = getattr(value, name)
            return dict(configuration_type=type(value).__module__ + "." + type(value).__qualname__,
                        configuration=_static_value(configuration))
    raise ValueError("Stateful/untyped source attribute needs an explicit original capability: " + type(value).__name__)


def _static_document(module):
    skip = {"_parameters", "_buffers", "_modules", "_non_persistent_buffers_set"}
    return tuple((name, {key: _static_value(value) for key, value in vars(child).items()
        if key not in skip and not key.startswith(("_forward_", "_backward_", "_state_dict_", "_load_state_dict_"))})
        for name, child in module.named_modules(remove_duplicate=False))


@dataclass(frozen=True)
class SourceFunctionalCheckpoint:
    owner: object
    generation: int
    authority: object
    inputs: tuple[torch.Tensor, ...]
    roots: tuple[torch.Tensor, ...]
    versions: tuple[int, ...]
    original_ordinal_frame: object = None

    @property
    def tensors(self):
        return self.inputs + self.roots

    def require_unchanged(self):
        if tuple(_version(value) for value in self.tensors) != self.versions:
            raise RuntimeError("Source functional checkpoint input/parameter mutated before VJP")

    def rebind(self, boundary):
        self.require_unchanged()
        values = _same_boundary(self.tensors, tuple(boundary(self.tensors)))
        size = len(self.inputs)
        return replace(self, inputs=values[:size], roots=values[size:],
                       versions=tuple(_version(value) for value in values))


class SourceTTFunctionalModuleOwner:
    """Explicit source preparation owner, reusable for norms/decoder regions.

    Dynamic masks, positions and cos/sin are first-class original tensor ports;
    no initial-value closure is captured in place of them. Parameter aliases
    map by actual original Parameter identity, not names or geometry guesses.
    Deterministic recomputation is explicitly required. Random modules/stateful
    caches need their own already-qualified RNG/state contract before selection.
    """
    safe_default = False
    owns_source_module_parameters = True
    typed_projection_checkpoint = True

    def __init__(self, module, *, parameter_names, ports, call_args, call_kwargs,
                 output_port, output_path=(), device, boundary=lambda values: values,
                 deterministic_contract, attention_region=False, ordinal_ports=None):
        if not isinstance(module, nn.Module) or deterministic_contract != DETERMINISTIC_SOURCE:
            raise ValueError("Actual source module needs an explicit deterministic caller contract")
        if type(attention_region) is not bool or not callable(boundary):
            raise ValueError("Source region needs explicit physical-attention scope and boundary")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "xla"):
            raise ValueError("Source preparation requires its actual CPU control or XLA device")
        self.call_ports = tuple(ports)
        self.ordinal_ports = ordinal_ports
        if ordinal_ports is not None:
            from .dense_source_ordinal_ports import SourceOrdinalModulePorts
            if type(ordinal_ports)is not SourceOrdinalModulePorts:
                raise ValueError("Source stochastic inputs require observed original ordinal buffer ports")
            ordinal_ports.validate_module(module)
        self.ports = self.call_ports + (()if ordinal_ports is None else ordinal_ports.input_ports())
        self._ordinal_packet = None
        self._ordinal_values = ()
        self._ordinal_used = self._ordinal_completed = False
        if (not self.ports or any(not isinstance(port, SourceTensorPort) for port in self.ports)
                or len({port.name for port in self.ports}) != len(self.ports)
                or not isinstance(output_port, SourceTensorPort) or output_port.dtype != torch.float32
                or not isinstance(output_path, tuple)
                or any(type(item) not in (str, int) for item in output_path)):
            raise ValueError("Source region requires unique complete original input/output tensor ports")
        if (not isinstance(call_args, tuple) or not isinstance(call_kwargs, dict)
                or _references((call_args, call_kwargs)) != {port.name for port in self.call_ports}):
            raise ValueError("Every actual source input must be explicitly connected once or reused by reference")
        self.call_args, self.call_kwargs = deepcopy(call_args), deepcopy(call_kwargs)
        self.call_document = dict(args=_call_tree(call_args), kwargs=_call_tree(call_kwargs))
        self.output_port, self.output_path = output_port, output_path
        self.attention_region = attention_region
        # Capture source identities before creating an isolated structural view.
        # The original module, flags, source values and callable remain intact.
        self.callables = _callable_provenance(module)
        self.static_source = _static_document(module)
        for child in module.modules():
            if (child._forward_hooks or child._forward_pre_hooks or child._backward_hooks
                    or child._backward_pre_hooks or getattr(child, "gradient_checkpointing", False)):
                raise ValueError("Stateful hooks/checkpoint wrappers need their original qualified source boundary")
            from .training_dropout import ExplicitMaskDropout
            if type(child)is ExplicitMaskDropout and child.p>0 and ordinal_ports is None:
                raise ValueError("Explicit stochastic source buffer requires a live original ordinal port")
            if isinstance(child, nn.modules.dropout._DropoutNd) and child.training and child.p:
                raise ValueError("Stochastic source module needs its qualified original RNG/replay owner")
            for name in ("attention_dropout", "attn_dropout", "hidden_dropout", "resid_dropout"):
                value = getattr(child, name, None)
                if child.training and type(value) in (float, int) and value:
                    raise ValueError("Stochastic source attention needs its qualified original RNG/replay owner")
        if call_kwargs.get("use_cache") not in (None, False) or any(
                call_kwargs.get(name) is not None for name in ("past_key_values", "past_key_value")):
            raise ValueError("Mutable source KV caches are not a training-region input port")
        self.view = _isolated_modules(module)
        roots, by_id, local_aliases, root_names = [], {}, {}, []
        for kind, iterator in (("parameter", module.named_parameters(remove_duplicate=False)),
                               ("buffer", module.named_buffers(remove_duplicate=False))):
            for name, value in iterator:
                if (kind=="buffer" and ordinal_ports is not None
                        and name in {row["buffer"]for row in ordinal_ports.rows}):
                    continue  # Actual changing coefficient is an explicit typed INPUT.
                if value.dtype not in _DTYPES or value.is_floating_point() and value.dtype != torch.float32:
                    raise ValueError("F32 source module cannot round actual parameter/buffer precision")
                key = kind, id(value)
                if key not in by_id:
                    by_id[key] = len(roots)
                    roots.append((kind, value))
                    root_names.append(name)
                local_aliases[name] = by_id[key]
        trainable_aliases = {name for name, index in local_aliases.items()
                             if roots[index][0] == "parameter" and roots[index][1].requires_grad}
        if set(parameter_names) != trainable_aliases:
            raise ValueError("Source region needs every actual trainable Parameter alias and no frozen aliases")
        names = {}
        for name in trainable_aliases:
            value = parameter_names[name]
            index = local_aliases[name]
            if not isinstance(value, str) or not value or index in names and names[index] != value:
                raise ValueError("Actual tied Parameter aliases require one canonical optimizer identity")
            names[index] = value
        if len(set(names.values())) != len(names):
            raise ValueError("Distinct original Parameters cannot share an invented optimizer identity")
        self.aliases = local_aliases
        self.root_names = tuple(root_names)
        self.root_metadata = tuple(_metadata(value) for _, value in roots)
        self.trainable_roots = tuple(index for index in range(len(roots)) if index in names)
        self.names = names
        self.parameter_names = tuple(names[index] for index in self.trainable_roots)
        self.source_root_document = tuple(dict(index=index, kind=kind,
            original_identity=id(value), aliases=tuple(name for name, root in self.aliases.items() if root == index),
            canonical_parameter=names.get(index), shape=tuple(value.shape), dtype=str(value.dtype),
            stride=tuple(value.stride()), trainable=index in names)
            for index, (kind, value) in enumerate(roots))
        self.boundary = boundary
        frozen_keys = tuple(index for index in range(len(roots)) if index not in names)
        frozen_values = tuple(roots[index][1].detach().to(self.device) for index in frozen_keys)
        uploaded = _same_boundary(frozen_values, tuple(boundary(frozen_values)))
        self.frozen = dict(zip(frozen_keys, uploaded, strict=True))
        self.current = self.pending = self.authority = None
        self.generation = self.forward_calls = self.rematerializations = self.completed_backwards = 0
        self._failed = False
        document = dict(callables=self.callables, ports=[port.document() for port in self.ports],
            roots=[{k: v for k, v in entry.items() if k != "original_identity"} for entry in self.source_root_document],
            static_source=self.static_source,
            output=output_port.document(), output_path=output_path, call=self.call_document)
        if ordinal_ports is not None:
            document["original_ordinal_ports"]=ordinal_ports.document()
        self.contract_sha256 = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()

    def require_ordinal_completed_boundary(self):
        if self._failed:
            raise RuntimeError("Source ordinal replay owner failed; its inputs remain retained")
        if self.ordinal_ports is not None and self._ordinal_packet is not None:
            if self.pending is not None or not self._ordinal_used or not self._ordinal_completed:
                raise RuntimeError("Source ordinal coefficients require their existing completed replay boundary")

    def bind_original_ordinal_inputs(self, packet):
        self.require_ordinal_completed_boundary()
        if self.ordinal_ports is None or self._failed or self.pending is not None:
            raise RuntimeError("Source ordinal inputs require a healthy observed idle owner")
        values=self.ordinal_ports.require_frame(packet,device=self.device)
        self._ordinal_packet,self._ordinal_values=packet,values
        self._ordinal_used=self._ordinal_completed=False

    def _ordinal_identity(self):
        if self.ordinal_ports is None:
            return None
        packet=self._ordinal_packet
        if packet is None:
            raise RuntimeError("Source stochastic module has no current original ordinal coefficient frame")
        self.ordinal_ports.require_frame(packet,device=self.device)
        return (self.ordinal_ports.controller.consumer_signature,packet.frame,packet.sequence,packet.generation)

    def refresh(self, logical_state):
        if self._failed or self.pending is not None:
            raise RuntimeError("Source region needs its healthy idle generation before refresh")
        if self.ordinal_ports is not None and self._ordinal_used and not self._ordinal_completed:
            raise RuntimeError("Source parameter refresh precedes the actual completed coefficient/VJP boundary")
        values = dict(self.frozen)
        for index in self.trainable_roots:
            name = self.names[index]
            if name not in logical_state:
                raise ValueError("Source region is missing current actual parameter: " + name)
            value = logical_state[name]
            if (not isinstance(value, torch.Tensor) or _metadata(value) != self.root_metadata[index]
                    or value.device != self.device):
                raise ValueError("Source region current parameter changed shape/dtype/device/stride")
            values[index] = value
        self.current = tuple(values[index] for index in range(len(self.root_names)))
        self.authority = object()
        self.generation += 1

    def _inputs(self, inputs):
        if not isinstance(inputs, dict) or set(inputs) != {port.name for port in self.call_ports}:
            raise ValueError("Source region needs all actual dynamic call ports, no hidden/extra data")
        if self.ordinal_ports is not None:
            self._ordinal_identity()
            inputs={**inputs,**dict(zip((row["port"]for row in self.ordinal_ports.rows),
                                       self._ordinal_values,strict=True))}
        values = tuple(port.require(inputs[port.name], self.device) for port in self.ports)
        for index, port in enumerate(self.ports):
            for previous in range(index):
                if values[previous] is values[index] and (port.differentiable or self.ports[previous].differentiable):
                    raise ValueError("Aliased differentiable input ports need their original gradient arrival owner")
        return values

    def _call(self, inputs, roots):
        if _static_document(self.view) != self.static_source:
            raise RuntimeError("Original source module/configuration changed after its contract was pinned")
        # One actual canonical name per tied root. Passing duplicate aliases of
        # the same child module makes functional_call's restoration dictionary
        # overwrite an alias with its old value. Native still receives ONE
        # original parameter port; functional_call itself expands real ties.
        replacements = {name: roots[index] for index, name in enumerate(self.root_names)}
        versions = tuple(_version(value) for value in (*inputs, *roots))
        supplied = dict(zip((port.name for port in self.ports), inputs, strict=True))
        if self.ordinal_ports is not None:
            replacements.update({row["buffer"]:supplied[row["port"]]for row in self.ordinal_ports.rows})
        result = torch.func.functional_call(self.view, replacements,
            _call_tree(self.call_args, supplied), _call_tree(self.call_kwargs, supplied), strict=True)
        if _static_document(self.view) != self.static_source:
            raise RuntimeError("Original source module mutated static configuration during execution")
        if versions != tuple(_version(value) for value in (*inputs, *roots)):
            raise RuntimeError("Original source region mutates a declared input/parameter/buffer")
        if any(replacements[name] is not roots[index] for index, name in enumerate(self.root_names)):
            raise RuntimeError("Original source region replaced a declared state root")
        if self.ordinal_ports is not None and any(
                replacements[row["buffer"]]is not supplied[row["port"]]for row in self.ordinal_ports.rows):
            raise RuntimeError("Original source replaced a declared coefficient input")
        selected = result
        for key in self.output_path:
            selected = selected[key]
        return self.output_port.require(selected, self.device)

    @torch.no_grad()
    def forward(self, inputs, *, save_backward=True):
        if self._failed or self.current is None or self.pending is not None:
            raise RuntimeError("Source region needs a healthy refreshed idle generation")
        if type(save_backward) is not bool:
            raise ValueError("Source region checkpoint selection must be boolean")
        if self.ordinal_ports is not None and self._ordinal_used:
            raise RuntimeError("Source ordinal input frame was already consumed by a forward")
        values = self._inputs(inputs)
        try:
            result = self._call(values, self.current)
            if save_backward:
                saved = (*values, *self.current)
                self.pending = SourceFunctionalCheckpoint(self, self.generation, self.authority,
                    values, self.current, tuple(_version(value) for value in saved),self._ordinal_identity())
            self._ordinal_used = self.ordinal_ports is not None
            self.forward_calls += 1
            return result
        except BaseException:
            self._failed = True
            raise

    def backward(self, gradient):
        saved = self.pending
        if (self._failed or not isinstance(saved, SourceFunctionalCheckpoint) or saved.owner is not self
                or saved.generation != self.generation or saved.authority is not self.authority):
            raise RuntimeError("Source region VJP requires its healthy same-owner unconsumed generation")
        saved.require_unchanged()
        if saved.original_ordinal_frame!=self._ordinal_identity():
            raise RuntimeError("Source VJP lost its original checkpointed coefficient frame")
        self.output_port.require(gradient, self.device)
        input_indices = tuple(index for index, port in enumerate(self.ports) if port.differentiable)
        try:
            with torch.enable_grad():
                inputs = tuple(value.detach().requires_grad_(index in input_indices)
                    if value.is_floating_point() else value.detach()
                    for index, value in enumerate(saved.inputs))
                roots = tuple(value.detach().requires_grad_(index in self.trainable_roots)
                    if value.is_floating_point() else value.detach()
                    for index, value in enumerate(saved.roots))
                output = self._call(inputs, roots)
                targets = (*(inputs[index] for index in input_indices),
                           *(roots[index] for index in self.trainable_roots))
                if not targets:
                    raise ValueError("Source region VJP has no actual differentiable source targets")
                values = torch.autograd.grad(output, targets, gradient, retain_graph=False,
                    create_graph=False, allow_unused=False)
            inputs_grad = {}
            for index, value in zip(input_indices, values, strict=False):
                port = self.ports[index]
                port.require(value, self.device)
                inputs_grad[port.name] = value
            named_grad = {}
            for index, value in zip(self.trainable_roots, values[len(input_indices):], strict=True):
                shape, dtype, _stride = self.root_metadata[index]
                if tuple(value.shape) != shape or value.dtype != dtype or value.device != self.device:
                    raise ValueError("Original source parameter VJP changed shape/dtype/device")
                named_grad[self.names[index]] = value
            self.pending = None
            self.rematerializations += 1
            self.completed_backwards += 1
            return inputs_grad, named_grad
        except BaseException:
            self._failed = True
            raise

    def boundary_tensors(self):
        values = list(self.frozen.values())
        values.extend(self._ordinal_values)
        if self.current is not None:
            values.extend(self.current)
        if self.pending is not None:
            values.extend(self.pending.tensors)
        return tuple({id(value): value for value in values}.values())

    def rebind_leaves(self, mapping):
        leaf = lambda value: mapping[id(value)]
        self.frozen = {index: leaf(value) for index, value in self.frozen.items()}
        self._ordinal_values = tuple(leaf(value)for value in self._ordinal_values)
        if self.current is not None:
            self.current = tuple(leaf(value) for value in self.current)
        if self.pending is not None:
            self.pending = self.pending.rebind(lambda values: tuple(leaf(value) for value in values))

    def rebind(self, boundary, extra=()):
        old = self.boundary_tensors()
        combined = tuple({id(value): value for value in (*old, *extra)}.values())
        new = _same_boundary(combined, tuple(boundary(combined)))
        mapping = {id(before): after for before, after in zip(combined, new, strict=True)}
        self.rebind_leaves(mapping)
        if self.ordinal_ports is not None and self._ordinal_used and self.pending is None:
            # The caller already performed this owner's existing explicit
            # device-data completion boundary; pending=None alone is not proof.
            self._ordinal_completed = True
        return tuple(mapping[id(value)] for value in extra)

    def provenance(self):
        return dict(contract="ACTUAL_SOURCE_TT_FUNCTIONAL_FLOAT32_REGION_V1",
            contract_sha256=self.contract_sha256, source_callables=self.callables, static_source=self.static_source,
            source_roots=self.source_root_document, input_ports=tuple(port.document() for port in self.ports),
            output_port=self.output_port.document(), output_path=self.output_path,
            original_call=self.call_document, parameter_names=self.parameter_names,
            forward_owner="original_module_functional_call_exact_current_parameters",
            backward_owner="original_installed_device_autograd_in_cold_preparation",
            deterministic_source_explicit=self.ordinal_ports is None,
            deterministic_given_actual_original_coefficient_ports=True,
            original_ordinal_ports=None if self.ordinal_ports is None else self.ordinal_ports.document(),
            original_rng_replay_qualified=False,
            attention_region=self.attention_region,
            bounded_attention_memory_qualified=False if self.attention_region else None,
            requires_actual_physical_compiler_temporary_audit=self.attention_region,
            rematerializations=self.rematerializations, completed_backwards=self.completed_backwards,
            dtype_conversion=False, steady_Native_HOST_autograd_allowed=False,
            public_admission=False, numerical_accepted=False, physical_accepted=False,
            Native_or_lifecycle_accepted=False)

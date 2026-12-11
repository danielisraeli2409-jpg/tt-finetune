"""Narrow existing norm/layer ABI adapters for original F32 source regions.

These are preparation bindings, not alternate training engines. They remain
unselected pending literal TT/Native and physical-resource qualification.
"""
import torch

from .dense_source_functional import (
    DETERMINISTIC_SOURCE, SourceFunctionalCheckpoint, SourceTensorPort,
    SourceTensorRef, SourceTTFunctionalModuleOwner,
)


class SourceTTFrozenNormBinding:
    """Actual frozen normalization callable and input VJP, without new math."""
    owns_source_module_parameters = True
    parameter_names = ()
    safe_default = False

    def __init__(self, module, *, input_shape, device, boundary=lambda values: values):
        if any(value.requires_grad for value in module.parameters()):
            raise ValueError("Frozen norm binding cannot omit actual trainable parameters")
        self.input_shape, self.input_dtype = tuple(input_shape), torch.float32
        self.owner = SourceTTFunctionalModuleOwner(module, parameter_names={},
            ports=(SourceTensorPort("source", self.input_shape, torch.float32, True),),
            call_args=(SourceTensorRef("source"),), call_kwargs={},
            output_port=SourceTensorPort("output", self.input_shape, torch.float32),
            device=device, boundary=boundary, deterministic_contract=DETERMINISTIC_SOURCE)

    @property
    def generation(self):
        return self.owner.generation

    @property
    def pending(self):
        return self.owner.pending

    def refresh(self, logical):
        self.owner.refresh(logical)

    def forward(self, source, *, save_backward=True):
        result = self.owner.forward({"source": source}, save_backward=save_backward)
        return result, self.owner.pending

    def backward(self, saved, gradient):
        if (not isinstance(saved, SourceFunctionalCheckpoint) or saved.owner is not self.owner
                or self.owner.pending is None or saved.generation != self.owner.generation
                or saved.authority is not self.owner.authority):
            raise RuntimeError("Source norm VJP needs its same-generation unconsumed checkpoint")
        saved.require_unchanged()
        self.owner.pending = saved  # A validated metadata-only rebind is permitted.
        inputs, parameters = self.owner.backward(gradient)
        if parameters or set(inputs) != {"source"}:
            raise RuntimeError("Frozen source norm cannot lose a real parameter/input gradient")
        return inputs["source"]

    def boundary_tensors(self):
        return self.owner.boundary_tensors()

    def rebind_leaves(self, mapping):
        self.owner.rebind_leaves(mapping)

    def provenance(self):
        return dict(**self.owner.provenance(), binding="existing_dense_norm_forward_checkpoint_backward_ABI")


class SourceTTDecoderLayerBinding:
    """Existing layer ABI with explicit changing caller context tensor ports.

    refresh -> bind_context -> forward -> backward is a preparation protocol.
    Context tensors become genuine program inputs, not initial-value closures.
    Native owns their actual upload/readiness through the existing input tape.
    No steady-state HOST submission or context callback is introduced here.
    """
    safe_default = False
    native_norms = ()  # Whole original layer VJP owns its norm parameters once.

    def __init__(self, owner, *, hidden_port):
        if not isinstance(owner, SourceTTFunctionalModuleOwner) or not owner.attention_region:
            raise ValueError("Decoder binding needs its explicit original source attention region")
        differentiable = tuple(port.name for port in owner.ports if port.differentiable)
        if differentiable != (hidden_port,):
            raise ValueError("Existing decoder ABI needs one hidden adjoint; other trainable input ports need arrival binding")
        self.owner, self.hidden_port = owner, hidden_port
        self.context = None
        self.context_generation = None

    @property
    def pending(self):
        return self.owner.pending

    @property
    def generation(self):
        return self.owner.generation

    def refresh(self, logical):
        self.owner.refresh(logical)
        self.context = self.context_generation = None

    def bind_context(self, values):
        required = {port.name for port in self.owner.call_ports} - {self.hidden_port}
        if (self.owner.pending is not None or self.owner.current is None
                or not isinstance(values, dict) or set(values) != required):
            raise ValueError("Decoder context must bind every actual port at its refreshed idle generation")
        for port in self.owner.ports:
            if port.name in values:
                port.require(values[port.name], self.owner.device)
        self.context = dict(values)
        self.context_generation = self.owner.generation

    def forward(self, hidden, *, save_backward=True):
        if self.context is None or self.context_generation != self.owner.generation:
            raise RuntimeError("Decoder requires current actual mask/position input ports, not a stale prepared closure")
        result = self.owner.forward({self.hidden_port: hidden, **self.context}, save_backward=save_backward)
        self.context = self.context_generation = None
        return result

    def backward(self, gradient):
        inputs, parameters = self.owner.backward(gradient)
        if set(inputs) != {self.hidden_port}:
            raise RuntimeError("Decoder source VJP requires its complete original hidden gradient")
        return inputs[self.hidden_port], parameters

    def rebind(self, boundary, extra=()):
        keys = tuple(self.context or {})
        context = tuple(self.context[key] for key in keys)
        values = self.owner.rebind(boundary, (*context, *extra))
        if self.context is not None:
            self.context = dict(zip(keys, values[:len(keys)], strict=True))
        return values[len(keys):]

    def provenance(self):
        return dict(**self.owner.provenance(), binding="existing_dense_decoder_layer_ABI_with_explicit_source_context",
            context_ports=tuple(port.name for port in self.owner.call_ports if port.name != self.hidden_port),
            original_position_mask_state_ports=True, source_context_callback=False)

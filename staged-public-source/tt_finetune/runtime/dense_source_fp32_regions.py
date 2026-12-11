"""Private source decoder wiring to the generic all-FP32 two-axis operation.

Original decoder, projection, normalization, position and residual callables
remain in charge. Only its existing attention-implementation port is bound
to a typed bounded native operation. No whole eager attention or S*S mask is
called/created. The unchanged public FP32 gate is deliberately not opened.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import hashlib
import inspect
from pathlib import Path

import torch

from .dense_input_edges import _isolated_modules
from .dense_source_functional import SourceTTFunctionalModuleOwner, _contiguous_stride
from .dense_source_regions import SourceTTDecoderLayerBinding
from .dense_source_fp32_attention import (
    SourceFP32AttentionContract, SourceFP32TwoAxisAttention, source_fp32_attention,
)

ATTENTION_DISPATCH = "tt_finetune_source_fp32_two_axis_candidate_v1"
_ACTIVE_SOURCE_ATTENTION = ContextVar("tt_finetune_source_fp32_attention", default=None)


def _function_identity(function):
    if not inspect.isfunction(function):
        raise ValueError("Source GQA repetition needs its actual inspectable original callable")
    path = inspect.getsourcefile(function)
    return dict(callable=function.__module__ + "." + function.__qualname__,
        callable_sha256=hashlib.sha256(inspect.getsource(function).encode()).hexdigest(),
        source_sha256=None if path is None else hashlib.sha256(Path(path).read_bytes()).hexdigest())


def bounded_source_fp32_attention(module, query, key, value, attention_mask,
                                  dropout=0.0, scaling=None, sliding_window=None, **kwargs):
    """Existing Transformers attention port, scoped to a private source owner."""
    scope = _ACTIVE_SOURCE_ATTENTION.get()
    if scope is None or module is not scope.module:
        raise RuntimeError("F32 attention dispatch requires its current private source-region authority")
    c = scope.operation.contract
    if (attention_mask is not None or dropout != 0 or scaling != c.score_scale
            or sliding_window != c.window or kwargs.get("output_attentions", False)):
        raise ValueError("Source F32 attention requires compact causal semantics and its exact no-dropout contract")
    if any(value is not None and key not in ("is_causal", "position_ids", "use_cache", "cache_position", "output_attentions")
           for key, value in kwargs.items()):
        raise ValueError("Unrepresented source attention option needs a genuine bounded semantic owner")
    if kwargs.get("is_causal", c.causal) != c.causal or kwargs.get("use_cache", False):
        raise ValueError("Source F32 attention changed causal/cache semantics")
    if (tuple(query.shape) != c.q_shape or tuple(key.shape) != c.kv_shape or tuple(value.shape) != c.kv_shape
            or any(t.dtype != torch.float32 or t.device != scope.operation.device for t in (query, key, value))):
        raise ValueError("Original source projection/position changed F32 attention head geometry")
    if c.query_heads != c.kv_heads:
        # This is the installed ORIGINAL source repetition and its autograd
        # reduction, not a rewritten generic sum of rounded partial gradients.
        factor = c.query_heads // c.kv_heads
        key = scope.repeat_kv(key, factor)
        value = scope.repeat_kv(value, factor)
    scope.calls += 1
    output = source_fp32_attention(query, key, value, scope.operation)
    return output.transpose(1, 2).contiguous(), None


def _register_attention_port():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if ATTENTION_DISPATCH in ALL_ATTENTION_FUNCTIONS:
        if ALL_ATTENTION_FUNCTIONS[ATTENTION_DISPATCH] is not bounded_source_fp32_attention:
            raise RuntimeError("Existing generic F32 attention name belongs to a different implementation")
    else:
        ALL_ATTENTION_FUNCTIONS.register(ATTENTION_DISPATCH, bounded_source_fp32_attention)


class _SourceAttentionScope:
    def __init__(self, module, operation, repeat_kv):
        if not isinstance(operation, SourceFP32TwoAxisAttention):
            raise ValueError("Source decoder must bind its actual all-FP32 bounded operation")
        self.module, self.operation, self.repeat_kv, self.calls = module, operation, repeat_kv, 0
        self.repeat_identity = None if repeat_kv is None else _function_identity(repeat_kv)
        if operation.contract.query_heads != operation.contract.kv_heads and repeat_kv is None:
            raise ValueError("GQA needs the actual installed source repeat/VJP function")

    @contextmanager
    def activate(self):
        if _ACTIVE_SOURCE_ATTENTION.get() is not None:
            raise RuntimeError("Source F32 attention scopes cannot nest or share a device workspace")
        previous = self.calls
        token = _ACTIVE_SOURCE_ATTENTION.set(self)
        try:
            yield
            if self.calls != previous + 1:
                raise RuntimeError("Original decoder did not execute exactly its declared bounded attention port")
        finally:
            _ACTIVE_SOURCE_ATTENTION.reset(token)


class SourceFP32DecoderModuleOwner(SourceTTFunctionalModuleOwner):
    """Existing source functional owner; changes no projection/norm arithmetic."""
    safe_default = False

    def __init__(self, module, *, attention_path, attention_contract, destinations,
                 repeat_kv, **source_options):
        if not isinstance(attention_contract, SourceFP32AttentionContract):
            raise ValueError("Source decoder requires its complete typed bounded attention contract")
        original_attention = module.get_submodule(attention_path)
        code = inspect.getsource(inspect.unwrap(type(original_attention).forward))
        if "ALL_ATTENTION_FUNCTIONS" not in code or "_attn_implementation" not in code:
            raise ValueError("Actual source attention has no observed modular attention implementation port")
        config = getattr(original_attention, "config", None)
        if config is None:
            raise ValueError("Original source attention must expose its explicit dispatch configuration")
        self.original_attention_implementation = config._attn_implementation
        self.original_attention_path = attention_path
        self.original_attention_source_sha256 = hashlib.sha256(code.encode()).hexdigest()
        _register_attention_port()
        private = _isolated_modules(module)
        cloned_configs = {}
        for child in private.modules():
            current = getattr(child, "config", None)
            if current is not None:
                cloned_configs.setdefault(id(current), deepcopy(current))
                child.config = cloned_configs[id(current)]
        private.get_submodule(attention_path).config._attn_implementation = ATTENTION_DISPATCH
        super().__init__(private, attention_region=True, **source_options)
        operation = SourceFP32TwoAxisAttention(attention_contract, device=self.device,
            destinations=destinations)
        self.attention_scope = _SourceAttentionScope(self.view.get_submodule(attention_path), operation, repeat_kv)

    def refresh(self, logical_state):
        # Native packed matrices can expose a logical LoRA rank through a
        # wider physical row stride. Restore ONLY the source's original
        # contiguous layout, without changing a value/dtype or parameter root.
        # This is a real graph transport captured during cold preparation.
        current = dict(logical_state)
        for index in self.trainable_roots:
            name = self.names[index]
            if name not in current:
                continue  # The original strict refresh diagnoses missing roots.
            value = current[name]
            shape, dtype, stride = self.root_metadata[index]
            if (isinstance(value, torch.Tensor) and tuple(value.shape) == shape
                    and value.dtype == dtype and value.device == self.device
                    and tuple(value.stride()) != stride):
                expected = _contiguous_stride(shape)
                if stride != expected:
                    raise ValueError("Noncontiguous original source root needs its actual qualified layout transport")
                current[name] = value.contiguous()
        super().refresh(current)

    def _call(self, inputs, roots):
        with self.attention_scope.activate():
            return super()._call(inputs, roots)

    def provenance(self):
        result = super().provenance()
        result.update(generic_attention_port=ATTENTION_DISPATCH,
            original_attention_implementation=self.original_attention_implementation,
            original_attention_path=self.original_attention_path,
            original_attention_source_sha256=self.original_attention_source_sha256,
            original_projection_norm_position_residual_modules_preserved=True,
            actual_source_GQA_repeat=self.attention_scope.repeat_identity,
            actual_original_TT_FLOAT32_SDPA_reference="BLOCKED_UNSUPPORTED_DTYPE",
            full_FP32_attention_reference="UNMODIFIED_STOCK_PYTORCH_SEMANTIC_DIAGNOSTIC_REQUIRED",
            attention=self.attention_scope.operation.provenance(),
            no_full_attention_mask_input=True, no_full_attention_matrix_fallback=True,
            packed_parameter_layout_transport="ACTUAL_DEVICE_CONTIGUOUS_COPY_WHEN_SOURCE_STRIDE_DIFFERS_NO_CAST",
            bounded_attention_memory_qualified=False, independent_numerical_qualified=False)
        return result


class SourceFP32DecoderLayerBinding(SourceTTDecoderLayerBinding):
    """Same Native decoder ABI; a context is staged per actual input frame."""
    native_norms = {}  # Original whole-source VJP already owns every norm once.

    def __init__(self, owner, *, hidden_port):
        if not isinstance(owner, SourceFP32DecoderModuleOwner):
            raise ValueError("F32 decoder layer must own the genuinely bounded attention replacement")
        super().__init__(owner, hidden_port=hidden_port)
        self.next_context = None
        self.caller_shape = None

    def stage_context(self, values):
        if self.owner.pending is not None or self.next_context is not None:
            raise RuntimeError("Stage fresh F32 context only at an idle source generation")
        required = {port.name for port in self.owner.call_ports} - {self.hidden_port}
        if not isinstance(values, dict) or set(values) != required:
            raise ValueError("F32 decoder context must expose all original position/input ports")
        for port in self.owner.ports:
            if port.name in values:
                port.require(values[port.name], self.owner.device)
        self.next_context = dict(values)

    def refresh(self, logical):
        if self.next_context is None:
            raise RuntimeError("Source F32 decoder requires the actual next input/position frame")
        context, self.next_context = self.next_context, None
        super().refresh(logical)
        self.bind_context(context)

    def forward(self, hidden, *, save_backward=True):
        shape = tuple(hidden.shape)
        source_shape = next(port.shape for port in self.owner.ports if port.name == self.hidden_port)
        if shape not in (source_shape, (source_shape[0]*source_shape[1],source_shape[2])):
            raise ValueError("Native F32 chain hidden does not match actual source B/S/H")
        result = super().forward(hidden.reshape(source_shape),save_backward=save_backward)
        self.caller_shape = shape if save_backward else None
        return result.reshape(shape)

    def backward(self, gradient):
        if self.caller_shape is None or tuple(gradient.shape) != self.caller_shape:
            raise RuntimeError("Native F32 source VJP needs its actual saved caller layout")
        source_shape = self.owner.output_port.shape
        dx,named = super().backward(gradient.reshape(source_shape))
        result = dx.reshape(self.caller_shape)
        self.caller_shape = None
        return result,named


def source_fp32_chain(packed, layers, *, device, global_edges=None):
    """Compose bounded source layers using the EXISTING Native chain executor.

    No new numerical train loop, optimizer, compiler, scheduler or backend.
    The caller still connects original input/head/loss owners and the existing
    packed AdamW state. No capability is enabled by a metadata receipt alone.
    """
    from .dense_layer_chain import DenseLayerChain
    layers = tuple(layers)
    if (not layers or any(not isinstance(layer, SourceFP32DecoderLayerBinding) for layer in layers)
            or len(layers) != len(packed.canonical.layers)
            or any(layer.owner.device != torch.device(device) for layer in layers)):
        raise ValueError("Source F32 chain requires every actual decoder and one source device")
    # DenseLayerChain's shared forward_hidden/backward_raw own refresh,
    # boundaries, named-gradient merge and actual packed gradient production.
    # Existing constructor builds BF16 owners, so construct its already-planned
    # F32 module composition without calling that BF16 owner-selection path.
    chain = DenseLayerChain.__new__(DenseLayerChain)
    chain.packed, chain.layers, chain.device = packed, layers, torch.device(device)
    chain.global_edges, chain._failed, chain._pending = global_edges, False, False
    return chain

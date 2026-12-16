"""Bind an observed local SDPA call without replacing its projection or RoPE VJP."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from .dense_masked_module_sdpa import (
    MaskedModuleGeometry, module_masked_sdpa_backward, module_masked_sdpa_forward,
)


def verify_window_frame(mask, key_mask, *, window):
    """Check the model-produced Boolean mask against the actual physical input frame."""
    if (type(window) is not int or window <= 0 or key_mask.ndim != 2
            or key_mask.dtype not in (torch.bool, torch.int64)
            or key_mask.device.type != "cpu" or mask.device.type != "cpu"
            or mask.dtype != torch.bool or mask.requires_grad):
        raise ValueError("A sliding frame needs its positive window and HOST key-validity rows")
    batch, sequence = key_mask.shape
    if (batch <= 0 or sequence <= 0 or mask.shape != (batch, 1, sequence, sequence)
            or not torch.all((key_mask == 0) | (key_mask == 1))):
        raise ValueError("Unrepresented explicit mask or nonbinary physical key validity")
    keys = key_mask.bool()[:, None, :]
    key_index = torch.arange(sequence)
    for start in range(0, sequence, 32):
        queries = key_index[start:start+32, None]
        expected = keys & (key_index <= queries) & (key_index > queries-window)
        if not torch.equal(mask[:, 0, start:start+32], expected):
            raise ValueError("Original attention support differs from the physical sliding/key-validity mask")
        if not torch.all(expected.any(dim=-1)):
            raise ValueError("Fully masked rows require their own verified SDPA forward and adjoint")
    return mask


@dataclass(frozen=True)
class WindowSDPAFrame:
    """One current, verified key/padding frame shared by its local layers."""
    mask: torch.Tensor
    window: int
    version: int

    @classmethod
    def from_host(cls, original_mask, key_mask, *, window, device):
        if torch.device(device).type != "xla":
            raise ValueError("A native sliding frame requires the selected accelerator")
        checked = verify_window_frame(original_mask, key_mask, window=window)
        # Own the complete mask generation. Do not alias an independently
        # mutable Python view or cache a padding mask by its shape.
        mask = checked.contiguous().to(device=device, copy=True)
        return cls(mask, window, mask._version)

    def require_current(self):
        if self.mask._version != self.version:
            raise RuntimeError("The sliding mask was mutated after physical frame preparation")
        return self.mask

class _MaskedAttentionVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, mask, scale, destinations, prefix):
        from .worker_fences import current_observer
        # Single-lane replay already retires as one complete decoder interval.
        # Expose the inner boundaries for fan-out, where independent batch
        # lanes can otherwise retain every producer through the last lane.
        ctx.multi_lane = query.shape[0] > 1
        if ctx.multi_lane:
            ctx.worker_observer = current_observer()
        ctx.save_for_backward(query, key, value, mask)
        ctx.scale, ctx.destinations, ctx.prefix = scale, destinations, prefix
        return module_masked_sdpa_forward(query, key, value, mask, scale=scale, gqa_mode="mha")

    @staticmethod
    def backward(ctx, gradient):
        query, key, value, mask = ctx.saved_tensors
        from .worker_fences import inherit_observer
        from contextlib import nullcontext
        with (inherit_observer(ctx.worker_observer) if ctx.multi_lane else nullcontext()):
            dq, dk, dv = module_masked_sdpa_backward(query, key, value, gradient, mask,
                scale=ctx.scale, gqa_mode="mha", destinations=ctx.destinations, prefix=ctx.prefix)
        return dq, dk, dv, None, None, None, None


class _WindowedModulePort(TorchFunctionMode):
    """The model owns every operation except its single actual post-position SDPA."""
    def __init__(self, *, mask, geometry, scale, destinations, prefix):
        super().__init__()
        self.mask, self.geometry, self.scale = mask, geometry, scale
        self.destinations, self.prefix = destinations, prefix
        self.called = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        if (self.called or len(args) != 3
                or kwargs.keys() - {"attn_mask", "dropout_p", "scale", "is_causal", "enable_gqa"}
                or kwargs.get("dropout_p", 0.0) != 0.0 or kwargs.get("is_causal", False) is not False
                or kwargs.get("enable_gqa", False) is not False or kwargs.get("scale") != self.scale):
            raise ValueError("The actual SDPA call changed mask, scale, dropout or grouping semantics")
        actual = kwargs.get("attn_mask")
        # Transformers may pass a complete [:,:,:,:S] view onto the supplied mask.
        root = self.mask if self.mask._base is None else self.mask._base
        if (actual is not self.mask and not (isinstance(actual, torch.Tensor)
                and actual._base is root and actual.shape == self.mask.shape
                and actual.stride() == self.mask.stride() and actual.storage_offset() == self.mask.storage_offset())):
            raise ValueError("Windowed SDPA must consume the actual unchanged input mask")
        self.geometry.validate_inputs(*args, actual)
        self.called = True
        return _MaskedAttentionVJP.apply(*args, actual, self.scale, self.destinations, self.prefix)


def call_windowed_module_attention(module, *args, frame, geometry, scale, destinations, prefix, **kwargs):
    """Run a single original attention module with its real mask as a changing input.

    The enclosing caller must bind the verified frame, physical admission, and
    isolated destination generation before this device component is selected.
    Its original operations retain their own tensor derivatives, including
    independent SliceBackward additions at the fused projection.
    """
    if not isinstance(frame, WindowSDPAFrame):
        raise ValueError("Windowed module execution requires a verified physical input frame")
    mask = frame.require_current()
    if (not isinstance(geometry, MaskedModuleGeometry) or geometry.gqa_mode != "mha"
            or geometry.batch != 1 or geometry.mask_heads != 1 or mask.dtype != torch.bool
            or mask.shape != (geometry.batch, 1, geometry.tokens, geometry.tokens)
            or mask.device.type != "xla" or destinations.device != mask.device
            or type(scale) is not float or not math.isfinite(scale) or scale <= 0
            or type(prefix) is not str or not prefix or "attention_mask" in kwargs):
        raise ValueError("This module binding needs its original single-batch explicit BF16 MHA device contract")
    mode = _WindowedModulePort(mask=mask, geometry=geometry, scale=scale,
                                destinations=destinations, prefix=prefix)
    with mode:
        result = module(*args, attention_mask=mask, **kwargs)
    if not mode.called:
        raise ValueError("The mapped module did not call the observed windowed SDPA operation")
    return result


@dataclass(frozen=True)
class WindowedDecoderBinding:
    """Loaded deterministic decoder, with fused projection and residual owners retained."""
    attention_path: str
    fused_attribute: str
    output_attribute: str
    window: int
    geometry: MaskedModuleGeometry
    scale: float

    @classmethod
    def observe(cls, model, canonical, *, layer, tokens):
        from .dense_ordinary_layer import DenseOrdinaryLayer
        from .dense_unscaled_rms_block import DenseUnscaledRMSBlockContract

        d = canonical.architecture.for_layer(layer)
        mapping = canonical.mapping.layers[layer]
        state = canonical.layers[layer]
        if (layer not in d.local_attention_layers or not d.attention_window
                or d.attention_kind != "mha" or d.attention_qk_norm is not None
                or d.qkv_projection_layout != "fused_linear" or d.gate_up_layout != "fused"
                or d.norm_kind != "rms_norm" or d.mlp_kind != "swiglu" or d.mlp_activation != "silu"
                or not d.rope.uses_rope or d.rope.rotary_dimension != d.head_dimension
                or any(n is None or n.native_caller is None for n in (state.input_norm, state.post_norm))):
            raise ValueError("Local decoder requires the actual fused-QKV/fused-SwiGLU pre-RMS topology")
        bindings = DenseOrdinaryLayer.observe_numerical_bindings(model, canonical, layer=layer, tokens=tokens)
        bindings.attention.requires_streamed_sdpa()
        if (not isinstance(bindings.block, DenseUnscaledRMSBlockContract)
                or bindings.fused_mlp is None or bindings.fused_qkv is None
                or bindings.fused_qkv.ordering != "concat_qkv" or bindings.attention.query_scale_operations
                or bindings.attention.probability_dropout is not None):
            raise ValueError("Original local decoder lacks its observed residual, fused or attention ports")
        geo = MaskedModuleGeometry(1, d.attention_heads, d.kv_heads, tokens, d.head_dimension, 1, "mha")
        attributes = tuple(mapping.projection(role).path.removeprefix(mapping.attention_path + ".")
                           for role in ("qkv", "o"))
        if any(not attr or "." in attr for attr in attributes):
            raise ValueError("The actual fused/output projections must be direct children of the observed module")
        return cls(mapping.attention_path, *attributes, d.attention_window, geo, bindings.attention.score_scale)

    def bind_projections(self, model, *, destinations):
        return WindowedProjectedAttention(model.get_submodule(self.attention_path), self, destinations)


class WindowedProjectedAttention:
    """Use original split/RoPE and slice adjoints between existing QKV/O projection owners."""
    def __init__(self, attention, binding, destinations):
        from .dense_projected_attention_ports import ProjectedAttentionPorts

        self.binding, self.destinations = binding, destinations
        self.ports = ProjectedAttentionPorts(attention, fused_attribute=binding.fused_attribute,
                                             output_attribute=binding.output_attribute)

    def __call__(self, hidden, fused, *, frame, cosine, sine):
        c, geo = self.binding, self.binding.geometry
        if (frame.window != c.window or fused.shape != (1, geo.tokens, 3*geo.heads*geo.dimension)
                or fused.dtype != torch.bfloat16 or hidden.dtype != fused.dtype):
            raise ValueError("Windowed projection inputs must match the observed physical bucket and window")
        def execute(view, source):
            return call_windowed_module_attention(view, source, frame=frame,
                geometry=geo, scale=c.scale, destinations=self.destinations,
                prefix=c.attention_path + ".masked", position_embeddings=(cosine, sine), use_cache=False)
        output = self.ports.run(hidden, fused, execute=execute)
        if output.shape != (1, geo.tokens, geo.heads*geo.dimension):
            raise ValueError("Windowed module output projection received a different physical head width")
        return output

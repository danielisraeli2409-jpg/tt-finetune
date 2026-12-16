"""Observe an actual frozen decoder frame at its fused-projection SDPA consumer."""
from dataclasses import dataclass
import inspect
import math

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from .dense_attention_return_observation import _Readonly
from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_frozen_block_inputs import observe_dense_frozen_block_inputs
from .dense_input_edges import _isolated_modules
from .dense_module_qk_observation import _PatternProjection, _replace_relative, _words
from .dense_qkv import FusedQKVLayout
from .dense_qkv_observation import observe_fused_qkv_layout


@dataclass(frozen=True)
class FrameFusedSDPACaller:
    layer: int
    attention_path: str
    fused_attribute: str
    output_attribute: str
    layout: FusedQKVLayout
    execution: DenseAttentionExecutionContract
    scale: float | None
    frozen_argument_names: tuple[str, ...]
    mask_table: int
    gradient_join: str


class _CapturedSDPA(Exception):
    pass


class _Capture(TorchFunctionMode):
    def __init__(self):
        self.operands = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        options = kwargs or {}
        if func is F.scaled_dot_product_attention:
            q, k, v = args[:3]
            mask = options.get("attn_mask", args[3] if len(args) > 3 else None)
            dropout = options.get("dropout_p", args[4] if len(args) > 4 else 0.)
            causal = options.get("is_causal", args[5] if len(args) > 5 else False)
            if dropout != 0. or causal is not False or options.get("enable_gqa", False) is not False:
                raise ValueError("frame-bound fused SDPA requires the explicit mask and zero dropout")
            self.operands = q, k, v, mask, options.get("scale")
            raise _CapturedSDPA()
        return func(*args, **options)


def _same_storage(left, right):
    return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
            and left.device == right.device and left.dtype == right.dtype and left.shape == right.shape
            and left.stride() == right.stride() and left.storage_offset() == right.storage_offset()
            and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr())


def _frozen_arguments(attention):
    parameters = inspect.signature(attention.forward).parameters
    return tuple(name for name, p in parameters.items()
                 if name not in ("hidden_states", "attention_mask")
                 and p.default is inspect.Parameter.empty and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL))


def _gradient_join(layout, pattern, q, k, v):
    # Verify each channel's derivative with a distinct nonzero cotangent first.
    labelled = q.detach(), -k.detach(), v.detach() + 4
    labelled_actual, = torch.autograd.grad((q, k, v), pattern, labelled, retain_graph=True)
    labelled_joined = layout.join(*(t.transpose(1, 2) for t in labelled))
    if not torch.equal(labelled_actual, labelled_joined):
        raise ValueError("fused projection changes the mapped Q/K/V cotangents")
    # SelectBackward can add zero-filled siblings to the incoming cotangent.
    gradients = tuple(torch.full_like(t, -0.) for t in (q, k, v))
    actual, = torch.autograd.grad((q, k, v), pattern, gradients)
    joined = layout.join(*(t.transpose(1, 2) for t in gradients))
    if _words(actual, joined):
        return "word_permutation"
    if _words(actual, joined + torch.zeros_like(joined)):
        return "disjoint_zero_filled_addition"
    raise ValueError("unrepresented fused-projection signed-zero adjoint")


def _layer(model, mapping, descriptor, frame, plan, call, extra):
    index = mapping.index
    layer = _isolated_modules(model.get_submodule(mapping.path))
    layer.train()
    attention = layer.get_submodule(mapping.attention_path.removeprefix(mapping.path + '.'))
    qkv = mapping.projection("qkv")
    proj, output = (mapping.projection(role).path.removeprefix(mapping.attention_path + '.')
                    for role in ("qkv", "o"))
    b, s = frame.shape
    h, d = descriptor.attention_heads, descriptor.head_dimension
    layout = observe_fused_qkv_layout(
        attention, projection_attribute=proj, query_heads=h, kv_heads=descriptor.kv_heads,
        head_dimension=d, hidden_dimension=descriptor.hidden_size, batch_size=b).layout
    if (layout is None or descriptor.kv_heads != h or qkv.output_features != layout.output_width
            or proj not in attention._modules or output not in attention._modules):
        raise ValueError("frame caller requires mapped fused MHA and output projections")
    pattern = _PatternProjection(s, layout.output_width, b)
    pattern.value.requires_grad_(True)
    _replace_relative(attention, proj, pattern)
    signature = inspect.signature(layer.forward).bind(*call[0], **call[1])
    signature.apply_defaults()
    forwarded = []

    def check_args(module, args, kwargs):
        values = inspect.signature(module.forward).bind(*args, **kwargs)
        values.apply_defaults()
        for name in ("attention_mask", *extra):
            outer = signature.arguments[name]
            table = plan.argument(index, name, attention_mask=frame)
            if not _same_storage(values.arguments.get(name), outer) or not _words(outer, table):
                raise ValueError(f"actual attention caller changes its frozen {name} input")
        forwarded.append(True)

    capture = _Capture()
    with (attention.register_forward_pre_hook(check_args, with_kwargs=True),
          torch.random.fork_rng(devices=[]), torch.enable_grad()):
        try:
            with _Readonly(layer), capture:
                layer(*call[0], **call[1])
        except _CapturedSDPA:
            pass
    if capture.operands is None or forwarded != [True]:
        raise ValueError("expected one SDPA call from the mapped attention consumer")
    q, k, v, mask, scale = capture.operands
    if (not _same_storage(mask, signature.arguments['attention_mask'])
            or mask.dtype != torch.bfloat16 or tuple(mask.shape) != (b, h, s, s)):
        raise ValueError("SDPA did not consume the original unchanged full head-specific BF16 additive mask")
    # The non-None side input can bypass a rotary table declared by the config.
    for actual, part in zip((q, k, v), layout.split(pattern.value), strict=True):
        if not _words(actual, part.transpose(1, 2)):
            raise ValueError("actual SDPA Q/K/V differ from the full unrotated fused projection")
    join = _gradient_join(layout, pattern.value, q, k, v)
    if scale is not None and (type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0):
        raise ValueError("unrepresented explicit SDPA scaling")
    metadata = (('enable_gqa', False), ('mask_is_none', False), ('is_causal', False), ('query_heads', h),
                ('key_heads', h), ('value_heads', h), ('qkv_dtypes', tuple(str(t.dtype) for t in (q, k, v))))
    execution = DenseAttentionExecutionContract(
        'sdpa', (), d ** -.5 if scale is None else float(scale), q.dtype, None, None, sdpa_source_call=metadata)
    table = dict(dict(plan.bindings)[index])['attention_mask']
    if table[0] != 'table':
        raise ValueError("SDPA mask lost its frame-indexed frozen table")
    return FrameFusedSDPACaller(index, mapping.attention_path, proj, output, layout, execution,
                                scale, extra, table[1], join)


def observe_frame_fused_sdpa(model, canonical, attention_mask):
    """Verify actual decoder call, all fused Q/K/V rows, VJP, and prepared mask."""
    mappings = canonical.mapping.layers
    if not mappings or attention_mask.ndim != 2:
        raise ValueError("frame-bound fused SDPA needs a nonempty stack and a real input frame")
    extra = _frozen_arguments(model.get_submodule(mappings[0].attention_path))
    if not extra or any(_frozen_arguments(model.get_submodule(m.attention_path)) != extra for m in mappings):
        raise ValueError("frame-bound fused SDPA requires matching nonempty argument sets")
    calls = {}
    plan = observe_dense_frozen_block_inputs(
        model, canonical, tokens=attention_mask.shape[1], batch_size=attention_mask.shape[0],
        attention_mask=attention_mask, observed_arguments=('attention_mask', *extra), _captured_calls=calls)
    callers = tuple(_layer(model, m, canonical.architecture.for_layer(m.index), attention_mask,
                           plan, calls[m.index], extra) for m in mappings)
    plan.validate_integrity(attention_mask=attention_mask)
    return plan, callers

"""Opt-in diagnostics for compiler rematerialization; never a training backend."""
from __future__ import annotations

from typing import Any
from functools import lru_cache

import torch

from .rmsnorm_contract import compiled_rmsnorm_backward


@lru_cache(maxsize=8)
def compiled_head_replay(epsilon: float):
    """Diagnostic use of the reference's existing FX/export edge lowering."""
    def head(hidden, norm_weight, head_weight):
        value = hidden.float()
        normalized = value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + epsilon)
        normalized = norm_weight * normalized.to(hidden.dtype)
        return torch.nn.functional.linear(normalized, head_weight)

    return torch.compile(head, backend="tt", options={
        "tt_legacy_compile": True, "tt_use_aot_autograd": False,
        "tt_enable_torch_fx_fusion_pass": True,
    })


@torch.library.custom_op("tt_finetune_diagnostic::fp32_silu", mutates_args=())
def _native_fp32_silu(value: torch.Tensor) -> torch.Tensor:
    """Opaque diagnostic operation; not selected by any production planner."""
    from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_backward

    columns = value.shape[-1]
    rows = value.numel() // columns
    gate = value.reshape(rows, columns)
    operation = build_tt_lang_swiglu_backward(
        tokens=rows, intermediate_features=columns,
        math_approx_mode=False, preserve_fp32_unpack=True,
        exact_bf16_multiply=True,
    )
    result = operation(
        torch.ones_like(gate), gate, torch.zeros_like(gate),
        torch.zeros((2 * rows, columns), device=value.device, dtype=value.dtype),
    )
    return result[rows:].reshape_as(value)


@_native_fp32_silu.register_fake
def _native_fp32_silu_fake(value: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(value)


@torch.library.custom_op("tt_finetune_diagnostic::fp32_silu_gradient", mutates_args=())
def _native_fp32_silu_gradient(gradient: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_backward

    columns = value.shape[-1]
    rows = value.numel() // columns
    gate = value.reshape(rows, columns)
    operation = build_tt_lang_swiglu_backward(
        tokens=rows, intermediate_features=columns,
        math_approx_mode=False, preserve_fp32_unpack=True,
        exact_bf16_multiply=True,
    )
    result = operation(
        gradient.reshape(rows, columns), gate, torch.ones_like(gate),
        torch.zeros((2 * rows, columns), device=value.device, dtype=value.dtype),
    )
    return result[:rows].reshape_as(value)


@_native_fp32_silu_gradient.register_fake
def _native_fp32_silu_gradient_fake(gradient: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(value)


def _native_setup_context(ctx: Any, inputs: Any, output: Any) -> None:
    ctx.save_for_backward(inputs[0])


def _native_backward(ctx: Any, gradient: torch.Tensor) -> torch.Tensor:
    value, = ctx.saved_tensors
    return _native_fp32_silu_gradient(gradient, value)


_native_fp32_silu.register_autograd(_native_backward, setup_context=_native_setup_context)


def shadow_sigmoid_forward(torch: Any, model: Any, *, native_activation: bool = False,
                           boundary_capture: dict | None = None,
                           retain_boundary: bool = False,
                           **inputs: Any) -> tuple[Any, list[Any]]:
    """Retain FP32 sigmoid values so SiLU cannot fuse into its BF16 variant.

    Only dense gated SiLU MLP activation modules are replaced, temporarily.
    This is a counterfactual graph used to diagnose the reference compiler's
    backward rematerialization, not an alternative numerical acceptance path.
    """
    retained: list[Any] = []

    class RetainedSiLU(torch.nn.Module):
        def forward(self, value: Any) -> Any:
            if native_activation:
                return _native_fp32_silu(value)
            full = value.float()
            sigmoid = torch.sigmoid(full)
            retained.append(sigmoid)
            return (full * sigmoid).to(value.dtype)

    original = getattr(model, "_orig_mod", model)
    from transformers.activations import SiLUActivation

    replaced = []
    for module in original.modules():
        if (hasattr(module, "gate_proj") and hasattr(module, "up_proj")
                and hasattr(module, "down_proj")
                and isinstance(getattr(module, "act_fn", None),
                               (torch.nn.SiLU, SiLUActivation))):
            replaced.append((module, module.act_fn))
            module.act_fn = RetainedSiLU()
    if not replaced:
        raise ValueError("Shadow diagnostic found no gated SiLU MLP modules")
    boundary_hook = None
    try:
        if boundary_capture is not None:
            from .causal_lm import _decoder

            def capture_top(_module, args):
                value = args[0]
                boundary_capture["hidden"] = value
                if retain_boundary:
                    value.retain_grad()
                    return
                def capture_gradient(gradient):
                    boundary_capture["gradient"] = gradient
                value.register_hook(capture_gradient)
            boundary_hook = _decoder(original).norm.register_forward_pre_hook(capture_top)
        output = model(**inputs)
    finally:
        if boundary_hook is not None:
            boundary_hook.remove()
        for module, activation in replaced:
            module.act_fn = activation
    return output, retained

"""Canonical LoRA scaling validation shared by native execution owners."""

from __future__ import annotations

import math
from typing import Any


def _adapter_value(value: Any, adapter: str) -> Any:
    if hasattr(value, "get"):
        return value.get(adapter)
    try:
        return value[adapter]
    except (KeyError, TypeError):
        return value


def expected_lora_scale(*, alpha: float, rank: int, use_rslora: bool) -> float:
    """Return the PEFT LoRA/rsLoRA scale under the public contract."""

    if rank <= 0:
        raise ValueError("LoRA rank must be positive")
    return float(alpha) / (math.sqrt(rank) if use_rslora else rank)


def validated_module_lora_scale(module: Any, adapter: str) -> float:
    """Read and validate the scale exposed by a PEFT LoRA module.

    Native kernels receive a scalar scale and are otherwise agnostic to the
    LoRA variant.  Validate that PEFT's materialized scalar matches its own
    rank/alpha/rsLoRA metadata before admitting that scalar into a native
    owner.  Lightweight legacy test doubles which expose only ``scaling`` are
    still readable, but real PEFT modules always take the validated branch.
    """

    try:
        actual = float(_adapter_value(module.scaling, adapter))
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError("module has no usable PEFT LoRA scale") from error

    metadata = (
        getattr(module, "r", None),
        getattr(module, "lora_alpha", None),
        getattr(module, "use_rslora", None),
    )
    if any(value is None for value in metadata):
        return actual
    rank = int(_adapter_value(metadata[0], adapter))
    alpha = float(_adapter_value(metadata[1], adapter))
    use_rslora = bool(_adapter_value(metadata[2], adapter))
    expected = expected_lora_scale(
        alpha=alpha,
        rank=rank,
        use_rslora=use_rslora,
    )
    if actual != expected:
        raise ValueError(
            "PEFT LoRA scaling metadata is inconsistent: "
            f"adapter={adapter!r}, actual={actual}, expected={expected}, "
            f"rank={rank}, alpha={alpha}, use_rslora={use_rslora}"
        )
    return actual


__all__ = ["expected_lora_scale", "validated_module_lora_scale"]

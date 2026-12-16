"""Actionable public exceptions for the Blackhole training product."""

from __future__ import annotations

import re


class TTFinetuneError(RuntimeError):
    """Base class for user-facing tt-finetune failures."""


class TTDependencyError(TTFinetuneError):
    pass


class TTDeviceError(TTFinetuneError):
    pass


class TTUnsupportedModelError(TTFinetuneError):
    pass


class TTUnsupportedGeometryError(TTFinetuneError):
    pass


class TTOutOfMemoryError(TTFinetuneError):
    pass


class TTInvalidLoRATargetError(TTFinetuneError):
    pass


class TTCompileError(TTFinetuneError):
    pass


class TTRuntimeError(TTFinetuneError):
    pass


class NativeNumericalOwnerDeclined(ValueError):
    """The loaded model cannot use an expected owner before training starts."""


def classify_runtime_error(error: BaseException | str) -> TTFinetuneError:
    """Translate an internal failure into one actionable public exception."""

    if isinstance(error,TTFinetuneError):return error
    text = str(error)
    lowered = text.lower()
    if "host binary snapshot" in lowered or "cannot allocate native binary snapshot" in lowered:
        return TTRuntimeError("Native HOST binary loading failed. Detail: " + text)
    from .memory import parse_tt_oom_boundary
    actual_boundary=parse_tt_oom_boundary(text)
    if actual_boundary is not None:
        from .runtime.physical_memory_policy import device_oom_details_from_boundary
        failure=TTOutOfMemoryError("Actual TT-Metal device allocation failed. Detail: "+text)
        failure.allocation_details=device_oom_details_from_boundary(actual_boundary)
        return failure
    if actual_boundary is None:
        if ("estimate" in lowered and any(word in lowered for word in ("budget","capacity","footprint"))
                or "resource_admission_excluded" in lowered or "development_memory_exclusion" in lowered):
            return TTFinetuneError("Memory-estimate diagnostic; physical allocation OOM is not proven. Detail: "+text)
        if (isinstance(error,MemoryError) or isinstance(error,OSError) and getattr(error,"errno",None)==12
                or any(word in lowered for word in ("defaultcpuallocator","cpu allocator","std::bad_alloc","host out of memory"))):
            return TTRuntimeError("HOST RESOURCE LIMIT: host allocation failed; no Blackhole allocation failure is established. Detail: "+text)
    if re.search(r"out of memory|\boom\b|dram capacity|cannot allocate", lowered):
        return TTOutOfMemoryError(
            "The runtime reported a memory allocation problem. "
            f"Runtime detail: {text}"
        )
    if "unsupported" in lowered and any(
        token in lowered for token in ("architecture", "semantic", "model_type")
    ):
        return TTUnsupportedModelError(
            f"This model architecture is outside the current TT contract: {text}"
        )
    if "lora" in lowered and any(
        token in lowered for token in ("target", "module", "topology")
    ):
        return TTInvalidLoRATargetError(
            f"The requested LoRA target does not match the model: {text}"
        )
    if any(
        token in lowered
        for token in (
            "circular buffer",
            "circular buffers",
            "exceeds max l1 size",
            "exceeds l1",
        )
    ):
        return TTUnsupportedGeometryError(
            "The requested tensor geometry does not fit the selected "
            "Blackhole program's per-core L1 budget. Reduce sequence length, "
            "batch size, or LoRA rank, or choose a qualified geometry. "
            f"Runtime detail: {text}"
        )
    if "unsupported geometry" in lowered or "unsupported shape" in lowered:
        return TTUnsupportedGeometryError("The selected operation cannot represent this tensor geometry. Detail: " + text)
    if "requested type t does not match the underlying buffer type" in lowered:
        # A runtime storage assertion may mention TTMLIR or a compiled-cache
        # path in its stack. Those names are not evidence of compiler failure.
        return TTRuntimeError("Native runtime tensor storage type mismatch. Detail: " + text)
    if any(token in lowered for token in ("stablehlo", "ttmlir", "lowering", "compile")):
        return TTCompileError(
            "TT compilation failed. Re-run with verbose=True and inspect the "
            f"saved runtime log. Compiler detail: {text}"
        )
    if any(token in lowered for token in ("/dev/tenstorrent", "pjrt_device", "hugepage")):
        return TTDeviceError(
            "The Blackhole runtime/device is unavailable. Run `tt-finetune "
            f"doctor` for the exact missing prerequisite. Detail: {text}"
        )
    return TTRuntimeError(
        f"Blackhole training failed. Re-run with verbose=True. Detail: {text}"
    )


__all__ = [
    "TTCompileError", "TTDependencyError", "TTDeviceError",
    "TTFinetuneError", "TTInvalidLoRATargetError", "TTOutOfMemoryError",
    "TTRuntimeError", "TTUnsupportedGeometryError",
    "TTUnsupportedModelError", "classify_runtime_error",
]

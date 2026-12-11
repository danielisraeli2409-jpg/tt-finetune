"""Typed, borrowed HOST inputs for the existing Native runtime ABI v2.

The C++ runtime validates each frame against its exact plan and synchronously
copies it into independent owned backing before requesting the next frame.
Preparing an input is never an acknowledgement of a completed optimizer update.
This module neither generates stochastic inputs nor changes their RNG state.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
from typing import Callable


class NativeHostPort(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_char * 64), ("data", ctypes.c_void_p),
        ("bytes", ctypes.c_uint64), ("itemsize", ctypes.c_uint64),
        ("data_type_enum", ctypes.c_uint64), ("rank", ctypes.c_uint64),
        ("shape", ctypes.c_uint32 * 8), ("stride", ctypes.c_int64 * 8),
    ]


class NativeHostFrame(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint64), ("port_count", ctypes.c_uint64),
        ("ports", ctypes.POINTER(NativeHostPort)),
    ]


NativeInputCallback = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.POINTER(NativeHostFrame)
)


def native_input_abi() -> dict:
    return {
        "abi_version": 2,
        "port_size": ctypes.sizeof(NativeHostPort),
        "frame_size": ctypes.sizeof(NativeHostFrame),
        "port_alignment": ctypes.alignment(NativeHostPort),
        "data_offset": NativeHostPort.data.offset,
        "rank_offset": NativeHostPort.rank.offset,
        "shape_offset": NativeHostPort.shape.offset,
        "stride_offset": NativeHostPort.stride.offset,
        "frame_ports_offset": NativeHostFrame.ports.offset,
        "descriptor_storage": "borrowed_contiguous_array",
        "arity": "exact_qualified_plan;no_fixed_eight_port_limit",
    }


def bind_native_input_abi(library) -> None:
    """Check every ABI field before exposing the original training entry point.

    The caller supplies an already verified/loaded runtime. This function only
    invokes its HOST metadata export; it does not execute training or own a card.
    """
    metadata = library.tt_modular_HOST_provider_ABI_v2
    metadata.argtypes = []
    metadata.restype = ctypes.c_char_p
    observed = json.loads(metadata())
    if json.dumps(observed, sort_keys=True) != json.dumps(native_input_abi(), sort_keys=True):
        raise ValueError("Native input-provider ABI mismatch")
    library.tt_modular_run_compact_training_v2.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_uint64, NativeInputCallback, ctypes.c_void_p,
    ]
    library.tt_modular_run_compact_training_v2.restype = ctypes.c_int
    library.tt_modular_training_program_report.argtypes = []
    library.tt_modular_training_program_report.restype = ctypes.c_char_p


@dataclass(frozen=True)
class PreparedHostFrame:
    step: int
    roles: tuple[str, ...]
    values: tuple
    descriptors: object
    frame: NativeHostFrame


def prepare_host_frame(step: int, inputs) -> PreparedHostFrame:
    """Borrow dense CPU tensors without casting, cloning, or reordering them."""
    import torch

    inputs = tuple(inputs)
    if type(step) is not int or not 0 < step <= 2**64 - 1 or not inputs:
        raise ValueError("Native input frame needs a positive step and nonempty ports")
    types = {torch.float32: 0, torch.bfloat16: 2, torch.int32: 12, torch.int64: 14}
    descriptors = (NativeHostPort * len(inputs))()
    roles, values = [], []
    for port, (role, value) in zip(descriptors, inputs, strict=True):
        if (not isinstance(role, str) or not role.isascii() or not 0 < len(role) < 64
                or "\0" in role or role in roles
                or not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.layout != torch.strided or value.dtype not in types
                or value.requires_grad or not value.is_contiguous() or value.ndim > 8
                or value.numel() == 0 or any(n > 2**32 - 1 for n in value.shape)
                or value.numel() * value.element_size() > 2**64 - 1):
            raise ValueError("Native input must match its unique dense CPU typed port")
        port.role = role.encode("ascii")
        port.data = value.data_ptr()
        port.bytes = value.numel() * value.element_size()
        port.itemsize = value.element_size()
        port.data_type_enum = types[value.dtype]
        port.rank = value.ndim
        for i, (extent, stride) in enumerate(zip(value.shape, value.stride(), strict=True)):
            port.shape[i], port.stride[i] = extent, stride
        roles.append(role)
        values.append(value)
    frame = NativeHostFrame(2, len(inputs), descriptors)
    return PreparedHostFrame(step, tuple(roles), tuple(values), descriptors, frame)


class SequentialHostInputProvider:
    """Own one borrowed frame at a time during a synchronous C++ invocation.

    Keep this object alive for the whole invocation. The next provider request
    acknowledges only the previous HOST copy, never device completion. The C++
    runtime separately owns its copies through actual device retirement.
    """

    def __init__(self, prepare: Callable[[int], PreparedHostFrame], *, steps: int):
        if not callable(prepare) or type(steps) is not int or not 0 < steps <= 16777216:
            raise ValueError("Native input provider requires its exact bounded step count")
        self.steps = steps
        self.calls = 0
        self.error: str | None = None
        self._prepare = prepare
        self._current: PreparedHostFrame | None = None
        self.callback = NativeInputCallback(self._supply)

    def _supply(self, step, context, out) -> int:
        if self.error is not None:
            return 1
        try:
            if context is not None or not out or step != self.calls + 1 or step > self.steps:
                raise ValueError("out-of-order Native input request or invalid callback context")
            # A valid next ABI request proves the prior synchronous HOST copy
            # is complete. Drop it BEFORE allocating the next tensor frame.
            self._current = None
            prepared = self._prepare(step)
            if not isinstance(prepared, PreparedHostFrame) or prepared.step != step:
                raise ValueError("Native input generation does not match its requested step")
            self._current = prepared
            out[0] = prepared.frame
            self.calls += 1
            return 0
        except BaseException as error:
            # Never unwind Python exceptions through a C callback. Do not retain
            # a traceback containing another model or previous input generation.
            self.error = f"{type(error).__name__}: {error}"
            return 1

    def release_after_runtime_return(self) -> None:
        """Release the final borrowed frame after the synchronous ABI returns.

        This acknowledges HOST lifetime only, never optimizer/data progress.
        C++ owns independent copies through device completion or quarantine.
        """
        self._current = None

    def require_all_inputs_prepared(self) -> None:
        """Check input preparation, without claiming any completed updates."""
        if self.error is not None or self.calls != self.steps:
            raise RuntimeError(self.error or "Native input sequence is incomplete")

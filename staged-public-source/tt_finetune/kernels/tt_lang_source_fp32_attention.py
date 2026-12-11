"""Experimental all-FP32 source attention descriptors, never default routing.

Reuse the existing full-FP32 two-axis probability/adjoint and literal score
scalar stages. Independent output rows retain full original reductions.
No BF16 operand, probability, terminal or full attention bank is introduced.
This is NOT a claim that SDK SDPA (which rejects FLOAT32) is executable.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

import torch

from . import tt_lang_two_axis_fp32_probability as fp32
from .tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from .tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
from .tt_lang_two_axis_typed_attention import specialize, once
from .tt_lang_two_axis_output_schedule import scheduled_program, grid

CONTRACT = "EXPERIMENTAL_SOURCE_FLOAT32_TWO_AXIS_POST_SCORE_SCALE_V1"


def _admit(plan):
    if (type(plan.alpha) is not float or not math.isfinite(plan.alpha) or plan.alpha <= 0
            or plan.mask_operation != "additive"
            or plan.permitted_mask_bits not in (0, 0x80000000)
            or plan.geometry.mask_fill not in (float("-inf"), torch.finfo(torch.float32).min)):
        raise ValueError("Source F32 attention needs its explicit scalar/additive-mask contract")
    if type(plan.operands_already_scaled) is not bool or plan.operands_already_scaled and plan.alpha != 1.0:
        raise ValueError("Already-scaled original operands cannot acquire a second score scalar")
    try:
        scalar = struct.unpack("<f", struct.pack("<f", plan.alpha))[0]
    except OverflowError as error:
        raise ValueError("Source score scalar exceeds Float32") from error
    if not math.isfinite(scalar) or scalar <= 0:
        raise ValueError("Source score scalar must remain positive finite Float32")


def _program(plan, program, *, backward):
    # Existing typed specialization preserves QK -> FP32 PACK -> scalar
    # multiply -> FP32 PACK -> ADD mask, and the matching VJP PACK boundaries.
    reader = program["kernels"][0]
    if plan.operands_already_scaled:
        # The original source split-root contract already scaled Q/K. Preserve
        # the existing raw FP32 probability/VJP, including ABSENCE of mul1 and
        # its extra publication. No new mathematical implementation is used.
        marker = "?0u:0xff800000u;"
    else:
        program = specialize(program, plan, bf16_phase=False, backward=backward)
        marker = "?0u:0xff7f0000u;"
    floor = struct.unpack("<I", struct.pack("<f", plan.geometry.mask_fill))[0]
    if not (plan.operands_already_scaled and plan.permitted_mask_bits == 0 and floor == 0xff800000):
        reader["cpp_source"] = once(reader["cpp_source"], marker,
            "?" + hex(plan.permitted_mask_bits) + "u:" + hex(floor) + "u;")
    return scheduled_program(program, plan.geometry, forward=not backward)


def _identity(plan):
    return hashlib.sha256(json.dumps(dict(contract=CONTRACT, alpha=plan.alpha,
        operands_already_scaled=plan.operands_already_scaled,
        permitted_mask_bits=plan.permitted_mask_bits, program=plan.program(),
        dependency=fp32._identity(plan),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class SourceFP32ForwardPlan(fp32.FP32ProbabilityForwardPlan):
    alpha: float = 1.0
    permitted_mask_bits: int = 0
    operands_already_scaled: bool = False

    def __post_init__(self):
        NativeLoopForwardPlan.__post_init__(self)
        _admit(self)

    @property
    def core_grid(self):
        return grid(self.geometry)

    def program(self):
        return _program(self, super().program(), backward=False)

    def identity(self):
        return _identity(self)


@dataclass(frozen=True)
class SourceFP32BackwardPlan(fp32.FP32ProbabilityBackwardPlan):
    alpha: float = 1.0
    permitted_mask_bits: int = 0
    operands_already_scaled: bool = False

    def __post_init__(self):
        NativeLoopBackwardPlan.__post_init__(self)
        _admit(self)

    @property
    def core_grid(self):
        return grid(self.geometry)

    def program(self):
        return _program(self, super().program(), backward=True)

    def identity(self):
        return _identity(self)


def build_source_fp32_attention(plan):
    if not isinstance(plan, (SourceFP32ForwardPlan, SourceFP32BackwardPlan)):
        raise ValueError("Source attention requires its actual all-FP32 typed descriptor")
    return fp32._build(plan)

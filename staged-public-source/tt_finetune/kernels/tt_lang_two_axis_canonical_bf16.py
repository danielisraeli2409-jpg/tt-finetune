"""Canonical BF16-score additive bands with actual observed finite fill words.

Reuse the existing BF16 QK/ADD, FP32 softmax, BF16 P/VJP/adjoint programs.
Only the procedural band/fill metadata differs; no full mask is uploaded.
Boolean overwrite, clamp, stochastic and grouped contracts remain distinct.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

from .tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from .tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
from . import tt_lang_two_axis_bf16_score as parent


def mask_fill_word(geometry):
    value=geometry.mask_fill
    if not geometry.causal or not math.isfinite(value) or value>=0:
        raise ValueError('canonical BF16 mask requires actual causal/local finite negative fill')
    try:
        encoded=struct.pack('<f',value);bits=struct.unpack('<I',encoded)[0]
    except OverflowError as error:raise ValueError('BF16 mask fill exceeds FP32') from error
    if struct.unpack('<f',encoded)[0]!=value or bits&0xffff:
        raise ValueError('canonical mask fill is not an exact observed BF16 word')
    return bits>>16


def _program(program,geometry):
    reader=program['kernels'][0]
    if reader['cpp_source'].count('0xff7fu')!=1:
        raise ValueError('BF16 procedural mask dependency boundary changed')
    reader['cpp_source']=reader['cpp_source'].replace('0xff7fu',str(mask_fill_word(geometry))+'u',1)
    return program


def _identity(plan):
    value=dict(contract='canonical_BF16_score_finite_additive_causal_local_v1',
        fill_word=mask_fill_word(plan.geometry),program=plan.program(),
        existing_BF16_dependency=parent._identity(plan),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class CanonicalBF16ForwardPlan(parent.BF16ScoreForwardPlan):
    def __post_init__(self):
        NativeLoopForwardPlan.__post_init__(self);mask_fill_word(self.geometry)

    def program(self):return _program(super().program(),self.geometry)
    def identity(self):return _identity(self)


@dataclass(frozen=True)
class CanonicalBF16BackwardPlan(parent.BF16ScoreBackwardPlan):
    def __post_init__(self):
        NativeLoopBackwardPlan.__post_init__(self);mask_fill_word(self.geometry)

    def program(self):return _program(super().program(),self.geometry)
    def identity(self):return _identity(self)

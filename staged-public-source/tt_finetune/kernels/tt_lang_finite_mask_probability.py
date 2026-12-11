"""Unrouted explicit-mask two-axis candidate; not an accepted attention owner.

No TT import occurs at module import. The pattern binds the ACTUAL complete
observed mask hash without retaining an S*S tensor. The candidate changes only
the inherited ADD-mask reader's literal words, not any compute arithmetic,
NoC address, buffer size, reduction phase, or backward mask derivative.
SDK reported-forward equivalence and full module/GQA integration remain OPEN.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
import copy
import hashlib
import json
from pathlib import Path
import re
import struct


@dataclass(frozen=True)
class FiniteCausalPattern:
    tokens: int
    dtype: str
    observed_sha256: str

    def __post_init__(self):
        if (type(self.tokens) is not int or self.tokens <= 0 or self.tokens % 32
                or self.tokens >= 2**31 or self.dtype not in ('bfloat16', 'float32')
                or not isinstance(self.observed_sha256, str)
                or re.fullmatch('[0-9a-f]{64}', self.observed_sha256) is None):
            raise ValueError('finite causal pattern requires actual tiled geometry, dtype and observed hash')
        if self.observed_sha256 != self.hash_words():
            raise ValueError('actual mask hash differs from complete finite-min/negative-zero words')

    @property
    def floor_fp32_bits(self):
        return 0xff7f0000 if self.dtype == 'bfloat16' else 0xff7fffff

    @property
    def floor(self):
        return struct.unpack('<f', struct.pack('<I', self.floor_fp32_bits))[0]

    def hash_words(self):
        # Hash exactly the observed contiguous (1,1,S,S) CPU bytes. Work and
        # hashing are quadratic, but live HOST scratch is O(S), not a mask bank.
        # This is a provenance operation, NOT a CPU numerical training oracle.
        fmt, zero, floor = ('<H', 0x8000, 0xff7f) if self.dtype == 'bfloat16' else ('<I', 0x80000000, 0xff7fffff)
        permitted, blocked = struct.pack(fmt, zero), struct.pack(fmt, floor)
        digest = hashlib.sha256()
        for row in range(self.tokens):
            digest.update(permitted * (row + 1))
            digest.update(blocked * (self.tokens - row - 1))
        return digest.hexdigest()

    def tile_fp32_words(self, query_tile, key_tile, *, face_order=True):
        if (any(type(v) is not int or v < 0 or v >= self.tokens//32
                for v in (query_tile, key_tile)) or type(face_order) is not bool):
            raise ValueError('mask tile needs actual bounded query/key tile coordinates')
        result=[]
        for i in range(1024):
            if face_order:
                face, within = divmod(i, 256)
                row = query_tile*32 + (face//2)*16 + within//16
                column = key_tile*32 + (face%2)*16 + within%16
            else:
                row, column = query_tile*32+i//32, key_tile*32+i%32
            result.append(0x80000000 if column <= row else self.floor_fp32_bits)
        return tuple(result)

    def provenance(self):
        return dict(contract='observed_finite_min_negative_zero_causal_tiles_v1',
            **asdict(self), permitted_fp32_bits=0x80000000,
            floor_fp32_bits=self.floor_fp32_bits, query_tile=32, key_tile=32,
            full_device_mask_bytes=0, numerical_accepted=False,
            SDK_reported_forward_equivalence_NOT_proven=True)


def specialize_finite_score_program(program, pattern):
    if not isinstance(pattern, FiniteCausalPattern):
        raise ValueError('finite mask program requires its observed immutable pattern')
    result=copy.deepcopy(program)
    if result.get('format_version') != 1 or len(result.get('kernels', ())) != 3:
        raise ValueError('finite mask specialization lost its explicit three-kernel program')
    reader, compute, writer=result['kernels']
    if (reader.get('thread_type') != 'noc' or compute.get('thread_type') != 'compute'
            or writer.get('thread_type') != 'noc'
            or any(cb['data_format'] != 'Float32' or cb['page_size'] != 4096
                for cb in result['cb_configs'])
            or 'add_binary_tile(0,1,0)' not in compute['cpp_source']
            or 'where_tile<DataFormat::Float32>' in compute['cpp_source']):
        raise ValueError('finite mask needs the literal all-FP32 ADD contract, not Boolean selection')
    body=reader['cpp_source']
    if re.search(r'\bst='+str(pattern.tokens//32)+r'\b', body) is None:
        raise ValueError('finite mask differs from actual reader sequence geometry')
    old='?0u:0xff800000u;'
    if body.count(old) != 1:
        raise ValueError('finite mask reader literal boundary changed')
    reader['cpp_source']=body.replace(old, '?0x80000000u:'+hex(pattern.floor_fp32_bits)+'u;', 1)
    return result


@lru_cache(maxsize=1)
def plan_types():
    # Called only by an authorized guarded TT owner or isolated HOST descriptor
    # test. Importing this provenance-only prototype does not import the engine.
    from tt_finetune.kernels.tt_lang_two_axis_native_forward import NativeLoopForwardPlan
    from tt_finetune.kernels.tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
    from tt_finetune.kernels.tt_lang_two_axis_fp32_probability import (
        FP32ProbabilityForwardPlan, FP32ProbabilityBackwardPlan)
    return _plan_types_from(NativeLoopForwardPlan, NativeLoopBackwardPlan,
        FP32ProbabilityForwardPlan, FP32ProbabilityBackwardPlan)


def _plan_types_from(NativeLoopForwardPlan, NativeLoopBackwardPlan,
        FP32ProbabilityForwardPlan, FP32ProbabilityBackwardPlan):
    """Share literal descriptor classes with import-free HOST AST tests.

    HOST AST construction checks descriptors, NOT actual package imports or
    native compilation. Actual device candidate construction uses plan_types.
    """

    def require(plan):
        p, g=plan.pattern, plan.geometry
        if (not isinstance(p, FiniteCausalPattern) or plan.mask_operation != 'additive'
                or not g.causal or g.window is not None or g.tokens != p.tokens
                or g.mask_fill != p.floor):
            raise ValueError('finite mask plan changed actual causal geometry, floor or arithmetic')

    def identity(plan, parent):
        value=dict(contract='two_axis_observed_finite_mask_FP32_probability_candidate_v1',
            parent_identity=parent.identity(plan), mask_pattern=plan.pattern.provenance(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    @dataclass(frozen=True)
    class Forward(FP32ProbabilityForwardPlan):
        pattern: FiniteCausalPattern | None=None

        def __post_init__(self):
            NativeLoopForwardPlan.__post_init__(self)
            require(self)

        def program(self):
            return specialize_finite_score_program(FP32ProbabilityForwardPlan.program(self), self.pattern)

        def identity(self):
            return identity(self, FP32ProbabilityForwardPlan)

    @dataclass(frozen=True)
    class Backward(FP32ProbabilityBackwardPlan):
        pattern: FiniteCausalPattern | None=None

        def __post_init__(self):
            NativeLoopBackwardPlan.__post_init__(self)
            require(self)

        def program(self):
            return specialize_finite_score_program(FP32ProbabilityBackwardPlan.program(self), self.pattern)

        def identity(self):
            return identity(self, FP32ProbabilityBackwardPlan)

    return Forward, Backward

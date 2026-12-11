"""Schedule independent complete heads without changing their numerical plans.

Only the existing whole-head scheduler is reused. Query-chunk score scaling,
masking and terminal reductions are different contracts and are not substituted.
The single-head plan remains literal unchanged. CB sizes are per worker; the
runtime accounts for the actual grid separately from linear DRAM destinations.
"""
from dataclasses import dataclass, fields

from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID
from .tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from .tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
from .tt_lang_two_axis_canonical_backward import CanonicalFP32BackwardPlan
from .tt_lang_two_axis_canonical_score import (
    CanonicalScoreForwardPlan, CanonicalScoreCorrectionPlan, CanonicalScoreBackwardPlan)
from .tt_lang_two_axis_head_parallel_fp32 import _geometry, _parallel
from .tt_lang_two_axis_query_chunk import query_chunk_head_grid


class _WholeHeads:
    def __post_init__(self):
        super().__post_init__()
        _geometry(self.geometry)

    @property
    def core_grid(self):
        return query_chunk_head_grid(_geometry(self.geometry))

    def program(self):
        return _parallel(super().program(), self.geometry,
            forward=isinstance(self, NativeLoopForwardPlan))


@dataclass(frozen=True)
class HeadParallelNativeForwardPlan(_WholeHeads, NativeLoopForwardPlan):
    pass


@dataclass(frozen=True)
class HeadParallelNativeBackwardPlan(_WholeHeads, NativeLoopBackwardPlan):
    pass


@dataclass(frozen=True)
class HeadParallelCanonicalBackwardPlan(_WholeHeads, CanonicalFP32BackwardPlan):
    pass


@dataclass(frozen=True)
class HeadParallelScoreForwardPlan(_WholeHeads, CanonicalScoreForwardPlan):
    pass


@dataclass(frozen=True)
class HeadParallelScoreCorrectionPlan(_WholeHeads, CanonicalScoreCorrectionPlan):
    pass


@dataclass(frozen=True)
class HeadParallelScoreBackwardPlan(_WholeHeads, CanonicalScoreBackwardPlan):
    pass


_PLAN_TYPES = {
    NativeLoopForwardPlan: HeadParallelNativeForwardPlan,
    NativeLoopBackwardPlan: HeadParallelNativeBackwardPlan,
    CanonicalFP32BackwardPlan: HeadParallelCanonicalBackwardPlan,
    CanonicalScoreForwardPlan: HeadParallelScoreForwardPlan,
    CanonicalScoreCorrectionPlan: HeadParallelScoreCorrectionPlan,
    CanonicalScoreBackwardPlan: HeadParallelScoreBackwardPlan,
}


def head_scheduled_canonical_plan(plan):
    """Preserve all typed numerical fields; change complete-head ownership only."""
    if type(plan) not in _PLAN_TYPES:
        raise ValueError('whole-head scheduling requires an explicit canonical numerical plan')
    if plan.geometry.batch_size * plan.geometry.heads == 1:
        return plan
    return _PLAN_TYPES[type(plan)](**{field.name: getattr(plan, field.name) for field in fields(plan)})


def native_attention_core_grid(program):
    """Validate the descriptor before any TTL import or runtime registration."""
    represented = program.get('core_range', {}) if isinstance(program, dict) else {}
    if not isinstance(represented, dict):
        represented = {}
    start, end = represented.get('start'), represented.get('end')
    if (not isinstance(start, (tuple, list)) or len(start) != 2
            or any(type(value) is not int for value in start) or list(start) != [0, 0]
            or not isinstance(end, (tuple, list)) or len(end) != 2
            or any(type(value) is not int or value < 0 for value in end)
            or any(value >= bound for value, bound in zip(end, BLACKHOLE_P150A_GRID, strict=True))):
        raise ValueError('native attention needs its actual represented origin-based Blackhole core grid')
    return tuple(value + 1 for value in end)

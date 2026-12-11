"""Independent whole-head scheduling of literal typed/phased attention.

No reduction is split across cores. RNG counters retain global head/tile IDs;
input/output page ownership and per-core CB/precision contracts are unchanged.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

from .tt_lang_two_axis_phased_forward import MixedLoopForwardPlan
from .tt_lang_two_axis_phased_backward import MixedLoopBackwardPlan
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
                         forward=isinstance(self, MixedLoopForwardPlan))

    def identity(self):
        value = super().identity() + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return hashlib.sha256(value.encode()).hexdigest()


@dataclass(frozen=True)
class HeadParallelMixedForwardPlan(_WholeHeads, MixedLoopForwardPlan):
    pass


@dataclass(frozen=True)
class HeadParallelMixedBackwardPlan(_WholeHeads, MixedLoopBackwardPlan):
    pass

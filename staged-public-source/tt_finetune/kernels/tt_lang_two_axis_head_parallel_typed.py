"""Schedule the existing mixed typed kernels over independent complete heads."""

from dataclasses import dataclass

from .tt_lang_two_axis_head_parallel_canonical import _WholeHeads
from .tt_lang_two_axis_typed_attention import (
    TypedBF16Backward,
    TypedBF16Forward,
    TypedFP32Backward,
    TypedFP32Forward,
)


@dataclass(frozen=True)
class WholeHeadTypedBF16Forward(_WholeHeads, TypedBF16Forward):
    pass


@dataclass(frozen=True)
class WholeHeadTypedBF16Backward(_WholeHeads, TypedBF16Backward):
    pass


@dataclass(frozen=True)
class WholeHeadTypedFP32Forward(_WholeHeads, TypedFP32Forward):
    pass


@dataclass(frozen=True)
class WholeHeadTypedFP32Backward(_WholeHeads, TypedFP32Backward):
    pass

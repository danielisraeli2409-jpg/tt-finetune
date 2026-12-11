"""Complete independent heads for the unchanged full-sequence FP32 contract.

Reuse the already-qualified whole-head scheduler, NOT query-chunk probability,
score scaling or dK math. No reduction is split across workers. Q/K tile order,
pack/unpack modes, source operands and per-core CBs remain literal unchanged.
This is construction, not model numerical or physical-allocation acceptance.
"""
from dataclasses import dataclass

from .tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,_once
from .tt_lang_two_axis_query_chunk import QueryChunkGeometry,query_chunk_head_grid,_head_parallel_program
from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan


def _geometry(geometry):
    if type(geometry) is not TwoAxisEagerPlan:
        raise ValueError('whole-head FP32 scheduling requires its full-sequence geometry, not a query-chunk contract')
    return QueryChunkGeometry(**vars(geometry),query_tokens=geometry.tokens,query_start=0,score_scale=1.)


def _parallel(program,geometry,*,forward):
    g=_geometry(geometry)
    if query_chunk_head_grid(g)==(1,1):return program
    if forward:
        reader,compute,writer=program['kernels']
        # Equal loop bounds written in the spelling understood by the existing
        # scheduler. Do NOT invoke QueryChunkForward/BackwardPlan: they have a
        # different score scale/Boolean-mask/literal dS.T@Q numerical contract.
        body=reader['cpp_source']
        body=_once(body,'void kernel_main() {',f'void kernel_main() {{\n    constexpr uint32_t qt={g.tokens//32};')
        body=_once(body,'job<bh*st','job<bh*qt')
        body=_once(body,'group=job/st,qi=job%st','group=job/qt,qi=job%qt')
        reader['cpp_source']=body
        compute['cpp_source']=_once(compute['cpp_source'],f'job<{g.batch_size*g.heads}u*st',
            f'job<{g.batch_size*g.heads}u*{g.tokens//32}u')
    return _head_parallel_program(program,g)


class _HeadGrid:
    def __post_init__(self):
        super().__post_init__()
        _geometry(self.geometry)

    @property
    def core_grid(self):return query_chunk_head_grid(_geometry(self.geometry))


@dataclass(frozen=True)
class HeadParallelFP32ForwardPlan(_HeadGrid,FP32ProbabilityForwardPlan):
    def program(self):return _parallel(super().program(),self.geometry,forward=True)


@dataclass(frozen=True)
class HeadParallelFP32BackwardPlan(_HeadGrid,FP32ProbabilityBackwardPlan):
    def program(self):return _parallel(super().program(),self.geometry,forward=False)

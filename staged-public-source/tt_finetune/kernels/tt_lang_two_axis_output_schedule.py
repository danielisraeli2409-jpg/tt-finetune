"""Schedule independent complete output tiles without splitting reductions.

Forward/correction/dQ own Q rows; dK/dV own K rows. Each row retains its
entire original ordered reduction and all pack, scalar and mask boundaries.
CB storage stays bounded per core, with no new DRAM operands or atomics.
"""
from dataclasses import dataclass, fields

from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID
from .tt_lang_two_axis_native_forward import NativeLoopForwardPlan
from .tt_lang_two_axis_native_backward import NativeLoopBackwardPlan
from .tt_lang_two_axis_canonical_backward import CanonicalFP32BackwardPlan
from .tt_lang_two_axis_canonical_score import (
    CanonicalScoreForwardPlan, CanonicalScoreCorrectionPlan, CanonicalScoreBackwardPlan)
from .tt_lang_two_axis_fp32_probability import (
    FP32ProbabilityForwardPlan, FP32ProbabilityBackwardPlan)


def grid(geometry):
    width, height = BLACKHOLE_P150A_GRID
    jobs = min(geometry.batch_size * geometry.heads * (geometry.tokens // 32), width * height)
    _, _, x, y = min((x*y, -x, x, y) for x in range(1, width+1)
        for y in range(1, height+1) if x*y >= jobs)
    return x, y


def once(body, old, new):
    if body.count(old) != 1:
        raise ValueError('sealed independent-output ownership boundary changed: ' + old)
    return body.replace(old, new, 1)


def block_end(body, opening):
    assert body[opening] == '{'
    depth, end = 1, opening+1
    while depth:
        if body[end] == '{':
            depth += 1
        elif body[end] == '}':
            depth -= 1
        end += 1
    return end


def flatten_output_rows(body, group_header, *, jobs, workers):
    assert body.count(group_header) == 1
    start = body.index(group_header)
    opening = start+len(group_header)-1
    group_end = block_end(body, opening)
    outer_header = 'for (uint32_t outer=0;outer<st;++outer) {'
    outer_start = body.index(outer_header, opening+1, group_end)
    outer_opening = outer_start+len(outer_header)-1
    outer_end = block_end(body, outer_opening)
    assert not body[opening+1:outer_start].strip() and not body[outer_end:group_end-1].strip()
    # This entire byte sequence contains the unchanged original inner loop,
    # math, CB lifetimes, transposes, scalar phases and reduction grouping.
    unchanged = body[outer_opening+1:outer_end-1]
    replacement = (f'for (uint32_t attention_output_job=attention_output_tile_worker;'
        f'attention_output_job<{jobs}u;attention_output_job+={workers}u) {{\n'
        '        const uint32_t group=attention_output_job/st,outer=attention_output_job%st;'
        + unchanged + '\n    }')
    return body[:start] + replacement + body[group_end:]


def row_writer(body, *, heads, rows, dimension_tiles, workers):
    # Both branches of the backward writer stay represented. The compiler
    # retains the original phase, dtype, destination accessor and barriers.
    headers = [(f'for (uint32_t tile=0;tile<{heads}u*{rows}u;++tile) {{', 1),
        (f'for (uint32_t tile=0;tile<{heads}u*{rows}u*{dimension_tiles}u;++tile) {{', dimension_tiles)]
    found = [(body.index(header), header, width) for header, width in headers if header in body]
    assert found
    for start, header, width in sorted(found, reverse=True):
        assert body.count(header) == 1
        opening = start+len(header)-1
        end = block_end(body, opening)
        unchanged = body[opening+1:end-1]
        outer = (f'for (uint32_t attention_output_job=attention_output_tile_worker;'
            f'attention_output_job<{heads*rows}u;attention_output_job+={workers}u) {{\n')
        if width == 1:
            replacement = outer + '        const uint32_t tile=attention_output_job;' + unchanged + '\n    }'
        else:
            replacement = outer + (f'        for (uint32_t tile=attention_output_job*{width}u;'
                f'tile<(attention_output_job+1)*{width}u;++tile) {{' + unchanged + '\n    }\n    }')
        body = body[:start] + replacement + body[end:]
    return body


def scheduled_program(program, geometry, *, forward):
    x, y = grid(geometry)
    workers = x*y
    if workers == 1:
        return program
    heads, rows = geometry.batch_size*geometry.heads, geometry.tokens//32
    for kernel in program['kernels']:
        original = kernel['cpp_source']
        header = ('api/compute/common.h' if kernel['thread_type'] == 'compute'
            else 'api/dataflow/dataflow_api.h')
        body = '#include "' + header + '"\n' + original
        body = once(body, 'void kernel_main() {', 'void kernel_main() {\n'
            f'    const uint32_t attention_output_tile_worker=get_absolute_logical_y()*{x}u+get_absolute_logical_x();')
        if kernel['kernel_config']['type'] == 'WriterKernelConfig':
            body = row_writer(body, heads=heads, rows=rows, dimension_tiles=geometry.dimension//32, workers=workers)
        elif forward:
            bound = 'bh*st' if kernel['thread_type'] == 'noc' else f'{heads}u*st'
            body = once(body, f'for (uint32_t job=0;job<{bound};++job) {{',
                f'for (uint32_t job=attention_output_tile_worker;job<{bound};job+={workers}u) {{')
        else:
            bound = 'bh' if kernel['thread_type'] == 'noc' else f'{heads}u'
            body = flatten_output_rows(body, f'for (uint32_t group=0;group<{bound};++group) {{',
                jobs=heads*rows, workers=workers)
        # Nothing before kernel_main but the core-coordinate header changes.
        assert original.split('void kernel_main() {')[0] == body.split('\n', 1)[1].split('void kernel_main() {')[0]
        kernel['cpp_source'] = body
    program['core_range'] = dict(start=[0, 0], end=[x-1, y-1])
    return program


class _IndependentOutputRows:
    @property
    def core_grid(self):
        return grid(self.geometry)

    def program(self):
        return scheduled_program(super().program(), self.geometry,
            forward=isinstance(self, NativeLoopForwardPlan))


@dataclass(frozen=True)
class OutputNativeForward(_IndependentOutputRows, NativeLoopForwardPlan):
    pass


@dataclass(frozen=True)
class OutputNativeBackward(_IndependentOutputRows, NativeLoopBackwardPlan):
    pass


@dataclass(frozen=True)
class OutputCanonicalBackward(_IndependentOutputRows, CanonicalFP32BackwardPlan):
    pass


@dataclass(frozen=True)
class OutputScoreForward(_IndependentOutputRows, CanonicalScoreForwardPlan):
    pass


@dataclass(frozen=True)
class OutputScoreCorrection(_IndependentOutputRows, CanonicalScoreCorrectionPlan):
    pass


@dataclass(frozen=True)
class OutputScoreBackward(_IndependentOutputRows, CanonicalScoreBackwardPlan):
    pass


@dataclass(frozen=True)
class OutputFP32Forward(_IndependentOutputRows, FP32ProbabilityForwardPlan):
    pass


@dataclass(frozen=True)
class OutputFP32Backward(_IndependentOutputRows, FP32ProbabilityBackwardPlan):
    pass


_PLAN_TYPES = {
    NativeLoopForwardPlan: OutputNativeForward,
    NativeLoopBackwardPlan: OutputNativeBackward,
    CanonicalFP32BackwardPlan: OutputCanonicalBackward,
    CanonicalScoreForwardPlan: OutputScoreForward,
    CanonicalScoreCorrectionPlan: OutputScoreCorrection,
    CanonicalScoreBackwardPlan: OutputScoreBackward,
    FP32ProbabilityForwardPlan: OutputFP32Forward,
    FP32ProbabilityBackwardPlan: OutputFP32Backward,
}


def output_scheduled_plan(plan):
    """Keep every numerical field; assign each full output reduction once."""
    if type(plan) not in _PLAN_TYPES:
        raise ValueError('output scheduling needs an explicitly represented numerical plan')
    if grid(plan.geometry) == (1, 1):
        return plan
    return _PLAN_TYPES[type(plan)](**{field.name: getattr(plan, field.name) for field in fields(plan)})

"""Isolated complete-output-row scheduler for the qualified rectangular owner.

Reuse the accepted output-row scheduling principle. Every output keeps its
entire original ordered reduction, scalar boundary, mask and CB protocol.
No numerical operation, tensor port, workspace, atomic or reduction is added.
"""
from dataclasses import dataclass
import copy
import hashlib
from pathlib import Path
import re

from tt_finetune.kernels.tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import (
    QueryChunkForwardPlan, QueryChunkBackwardPlan)


def output_grid(plan):
    g = plan.geometry
    rows = g.tokens//32 if getattr(plan, 'phase', None) == 'dkdv' else g.query_tokens//32
    jobs = min(g.batch_size*g.heads*rows, BLACKHOLE_P150A_GRID[0]*BLACKHOLE_P150A_GRID[1])
    _, _, x, y = min((x*y, -x, x, y)
        for x in range(1, BLACKHOLE_P150A_GRID[0]+1)
        for y in range(1, BLACKHOLE_P150A_GRID[1]+1) if x*y >= jobs)
    return x, y


def collapse(body, group_header, inner_pattern, replacement, closing='\n    }'):
    """Replace only the two ownership loops, preserving inner bytes literally."""
    start = body.index(group_header)
    opening = start+len(group_header)-1
    end = block_end(body, opening)
    match = re.search(inner_pattern, body[opening+1:end-1])
    assert match is not None, 'UNREPRESENTED_RECTANGULAR_OUTPUT_LOOP'
    inner_start = opening+1+match.start()
    inner_opening = opening+1+match.end()-1
    inner_end = block_end(body, inner_opening)
    assert not body[opening+1:inner_start].strip()
    assert not body[inner_end:end-1].strip()
    unchanged = body[inner_opening+1:inner_end-1]
    return body[:start]+replacement+unchanged+closing+body[end:]


def schedule(program, plan):
    g = plan.geometry
    x, y = output_grid(plan); workers = x*y
    heads, query_rows, dim = g.batch_size*g.heads, g.query_tokens//32, g.dimension//32
    forward = isinstance(plan, QueryChunkForwardPlan)
    output_rows = g.tokens//32 if not forward and plan.phase == 'dkdv' else query_rows
    result = copy.deepcopy(program)
    for kernel in result['kernels']:
        body = kernel['cpp_source']
        match = re.search(r'const uint32_t attention_head_worker=get_absolute_logical_y\(\)\*\d+u\+get_absolute_logical_x\(\);', body)
        assert match is not None, 'REQUIRES_EXISTING_QUALIFIED_WHOLE_HEAD_SCHEDULE'
        body = body.replace(match[0], f'const uint32_t attention_output_tile_worker=get_absolute_logical_y()*{x}u+get_absolute_logical_x();', 1)
        if kernel['kernel_config']['type'] == 'WriterKernelConfig':
            group = re.compile(r'for \(uint32_t group=attention_head_worker;group<\d+u;group\+=\d+u\) \{')
            matches = list(group.finditer(body))
            assert len(matches) == (1 if forward else 2)
            # Dormant preprocessor branches retain a complete matching writer.
            for match in reversed(matches):
                tail = body[match.start():]
                tile = re.search(r'for \(uint32_t tile=group\*(\d+)u;tile<\(group\+1\)\*\1u;\+\+tile\) \{', tail)
                assert tile
                per_head = int(tile[1])
                is_statistic = not forward and len(matches) == 2 and match is matches[0]
                width = 1 if is_statistic else dim
                rows = per_head//width
                assert per_head % width == 0 and rows == (query_rows if is_statistic else output_rows)
                outer = (f'for (uint32_t attention_output_job=attention_output_tile_worker;'
                    f'attention_output_job<{heads*rows}u;attention_output_job+={workers}u) {{\n')
                if width == 1:
                    replacement = outer+'        const uint32_t tile=attention_output_job;'
                else:
                    replacement = outer+(f'        for (uint32_t tile=attention_output_job*{width}u;'
                        f'tile<(attention_output_job+1)*{width}u;++tile) {{')
                changed = collapse(tail, match[0], re.escape(tile[0]), replacement,
                    '\n    }' if width == 1 else '\n    }\n    }')
                body = body[:match.start()]+changed
        elif forward:
            match = re.search(r'for \(uint32_t head_group=attention_head_worker;head_group<(?:bh|\d+u);head_group\+=\d+u\) \{', body)
            assert match
            pattern = r'for \(uint32_t job=head_group\*(?:qt|\d+u);job<\(head_group\+1\)\*(?:qt|\d+u);\+\+job\) \{'
            replacement = (f'for (uint32_t job=attention_output_tile_worker;job<{heads*query_rows}u;job+={workers}u) {{')
            body = collapse(body, match[0], pattern, replacement)
        else:
            match = re.search(r'for \(uint32_t group=attention_head_worker;group<(?:bh|\d+u);group\+=\d+u\) \{', body)
            assert match
            replacement = (f'for (uint32_t attention_output_job=attention_output_tile_worker;'
                f'attention_output_job<{heads*output_rows}u;attention_output_job+={workers}u) {{\n'
                f'        const uint32_t group=attention_output_job/{output_rows}u,outer=attention_output_job%{output_rows}u;')
            body = collapse(body, match[0], rf'for \(uint32_t outer=0;outer<{output_rows}u;\+\+outer\) \{{', replacement)
        assert 'attention_head_worker' not in body and 'head_group' not in body
        assert body.count('{') == body.count('}'), 'GENERATED_SOURCE_BRACES'
        kernel['cpp_source'] = body
    result['core_range'] = dict(start=[0,0], end=[x-1,y-1])
    assert {k:v for k,v in result.items() if k not in ('kernels','core_range')} == {
        k:v for k,v in program.items() if k not in ('kernels','core_range')}
    return result


class _OutputRows:
    @property
    def core_grid(self): return output_grid(self)

    def program(self): return schedule(super().program(), self)

    def identity(self):
        text = super().identity()+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class OutputQueryChunkForward(_OutputRows, QueryChunkForwardPlan):
    pass


@dataclass(frozen=True)
class OutputQueryChunkBackward(_OutputRows, QueryChunkBackwardPlan):
    pass

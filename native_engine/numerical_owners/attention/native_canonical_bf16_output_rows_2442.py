"""Reuse complete-output-row scheduling for the canonical BF16 attention owner.

Keep its finite additive mask, precision, entire reduction loops, destinations,
CBs, and ownership unchanged. No model/checkpoint dispatch is introduced.
Isolated performance candidate; final numerical/physical acceptance is pending.
"""
from dataclasses import dataclass
import inspect
from pathlib import Path
from tt_finetune.kernels import tt_lang_two_axis_bf16_score as builder
from tt_finetune.kernels.tt_lang_two_axis_canonical_bf16 import (
    CanonicalBF16ForwardPlan, CanonicalBF16BackwardPlan)
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import scheduled_program, grid
from tt_finetune.kernels.tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid


class OutputRows:
    @property
    def core_grid(self):
        return grid(self.geometry)

    def program(self):
        return scheduled_program(super().program(), self.geometry,
                                 forward=isinstance(self, CanonicalBF16ForwardPlan))


@dataclass(frozen=True)
class OutputRowsCanonicalBF16Forward(OutputRows, CanonicalBF16ForwardPlan):
    pass


@dataclass(frozen=True)
class OutputRowsCanonicalBF16Backward(OutputRows, CanonicalBF16BackwardPlan):
    pass


def literal_builder_source():
    source = inspect.getsource(builder._build)
    assert source.count('@ttl.operation(grid=(1,1))') == 4
    source = source.replace('@ttl.operation(grid=(1,1))', '@ttl.operation(grid=core_grid)')
    anchor = '    from .tt_lang_program_composition import compiled_ttl_program\n'
    assert source.count(anchor) == 1
    return source.replace(anchor, anchor + '    core_grid=native_attention_core_grid(plan.program())\n')


def install():
    import tt_finetune.runtime.dense_two_axis_canonical_bf16_attention as runtime
    generated = Path(__file__).with_name('native_canonical_bf16_output_builder_2443.py')
    source = literal_builder_source()
    assert generated.read_text() == source, 'BF16_OUTPUT_BUILDER_SOURCE_IDENTITY_CHANGED'
    scope = dict(vars(builder), native_attention_core_grid=native_attention_core_grid)
    exec(compile(source, str(generated), 'exec'), scope)
    builder._build = scope['_build']
    runtime.CanonicalBF16ForwardPlan = OutputRowsCanonicalBF16Forward
    runtime.CanonicalBF16BackwardPlan = OutputRowsCanonicalBF16Backward

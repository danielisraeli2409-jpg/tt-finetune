"""Reuse complete-output-row scheduling for observed frozen-score semantics.

Preserve the FP32 QK/alpha/bias, BF16 score/mask, FP32 softmax/VJP and
terminal BF16 boundaries. Only independent complete rows move between cores.
Isolated candidate: final model exactness and physical qualification required.
"""
from dataclasses import dataclass
import inspect
from pathlib import Path

from tt_finetune.kernels import tt_lang_two_axis_frozen_score as builder
from tt_finetune.kernels.tt_lang_two_axis_frozen_score import (
    FrozenScoreForwardPlan, FrozenScoreBackwardPlan)
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import scheduled_program, grid
from tt_finetune.kernels.tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid


class CompleteOutputRows:
    @property
    def core_grid(self):
        return grid(self.geometry)

    def program(self):
        return scheduled_program(super().program(), self.geometry,
                                 forward=isinstance(self, FrozenScoreForwardPlan))


@dataclass(frozen=True)
class OutputRowsFrozenScoreForward(CompleteOutputRows, FrozenScoreForwardPlan):
    pass


@dataclass(frozen=True)
class OutputRowsFrozenScoreBackward(CompleteOutputRows, FrozenScoreBackwardPlan):
    pass


def literal_builder_source():
    source = inspect.getsource(builder.build_frozen_score)
    assert source.count('@ttl.operation(grid=(1,1))') == 4
    source = source.replace('@ttl.operation(grid=(1,1))', '@ttl.operation(grid=core_grid)')
    anchor = '    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program\n'
    assert source.count(anchor) == 1
    return source.replace(anchor, anchor +
                          '    core_grid=native_attention_core_grid(plan.program())\n')


def install():
    import tt_finetune.runtime.dense_two_axis_frozen_score_attention as runtime
    generated = Path(__file__).with_name('native_frozen_score_output_builder_2566.py')
    source = literal_builder_source()
    assert generated.read_text() == source, 'FROZEN_SCORE_OUTPUT_BUILDER_SOURCE_DRIFT'
    namespace = dict(vars(builder), native_attention_core_grid=native_attention_core_grid)
    exec(compile(source, str(generated), 'exec'), namespace)
    builder.build_frozen_score = namespace['build_frozen_score']
    runtime.build_frozen_score = namespace['build_frozen_score']
    runtime.FrozenScoreForwardPlan = OutputRowsFrozenScoreForward
    runtime.FrozenScoreBackwardPlan = OutputRowsFrozenScoreBackward

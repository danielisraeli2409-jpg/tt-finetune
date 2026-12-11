"""Reuse existing complete-output-row scheduling for independent ordinal MHA.

Each worker owns an entire original reduction for a Q row or K/V row.
No cross-core partial sums, altered MT coordinates, new tensors or arithmetic.
Shared-KV MQA retains its existing owner. Isolated performance candidate only.
"""
from dataclasses import dataclass
import inspect
from pathlib import Path
from tt_finetune.kernels import tt_lang_two_axis_ordinal_mqa as owner
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import scheduled_program
from tt_finetune.kernels.tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid

OriginalForward = owner.OrdinalMQAForwardPlan
OriginalBackward = owner.OrdinalMQABackwardPlan

def schedule(program, plan, *, forward):
    g = plan.geometry
    if g.heads != 1:
        return program
    if not forward:
        reader, = [k for k in program['kernels']
                   if k['kernel_config']['type'] == 'ReaderKernelConfig']
        literal = f'for (uint32_t group=0;group<{g.batch_size}u;++group) {{'
        symbolic = 'for (uint32_t group=0;group<bh;++group) {'
        if literal in reader['cpp_source']:
            assert reader['cpp_source'].count(literal) == 1
            reader['cpp_source'] = reader['cpp_source'].replace(literal, symbolic, 1)
        else:
            assert reader['cpp_source'].count(symbolic) == 1
    return scheduled_program(program, g, forward=forward)

@dataclass(frozen=True)
class OutputRowsOrdinalForward(OriginalForward):
    def program(self):
        return schedule(super().program(), self, forward=True)

@dataclass(frozen=True)
class OutputRowsOrdinalBackward(OriginalBackward):
    def program(self):
        return schedule(super().program(), self, forward=False)

def install():
    import tt_finetune.runtime.dense_ordinal_mqa_attention as runtime
    parts = ['"""Existing ordinal builders with geometry-driven physical grids only.\n\nReal source file preserves nested TTL probe source identity.\n"""\n']
    for fn, count in [(owner.build_forward, 1), (owner.build_backward, 3)]:
        text = inspect.getsource(fn)
        assert text.count('@ttl.operation(grid=(1, 1))') == count
        text = text.replace('@ttl.operation(grid=(1, 1))', '@ttl.operation(grid=core_grid)')
        before = '    _initialize_compiler()\n'
        assert text.count(before) == 1
        text = text.replace(before, before+'    core_grid=native_attention_core_grid(plan.program())\n', 1)
        parts.append(text)
    source = Path(__file__).parent/'resources/native_ordinal_whole_groups_builders_2184.py'
    assert source.read_text() == '\n'.join(parts)
    owner.OrdinalMQAForwardPlan = OutputRowsOrdinalForward
    owner.OrdinalMQABackwardPlan = OutputRowsOrdinalBackward
    owner.native_attention_core_grid = native_attention_core_grid
    exec(compile(source.read_text(), str(source), 'exec'), vars(owner))
    runtime.OrdinalMQAForwardPlan = owner.OrdinalMQAForwardPlan
    runtime.OrdinalMQABackwardPlan = owner.OrdinalMQABackwardPlan
    runtime.build_forward, runtime.build_backward = owner.build_forward, owner.build_backward

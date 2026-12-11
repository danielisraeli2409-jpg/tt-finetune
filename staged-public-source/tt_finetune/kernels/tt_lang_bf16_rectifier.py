"""Exact BF16 ReLU, threshold-zero adjoint and square via live word ownership.

Selection is an observed ATen primitive, never an activation/model name. Square
retains the actual BF16 round-to-nearest-even subnormal result, not an SFPU
flush. Existing finite-product signed-zero and other arithmetic owners are
unchanged. Component proof must not be promoted into public-model support.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

ttl = None
_MODES = {'relu': 0, 'threshold_zero_backward': 1, 'square': 2}


def rectifier_sources(*, rows, columns, mode, reader_tensor_indices=(0, 1)):
    if any(type(value) is not int or value <= 0 or value % 32 for value in (rows, columns)):
        raise ValueError('rectifier word owner needs positive tiled matrix geometry')
    if mode not in _MODES:
        raise ValueError('rectifier word owner requires an explicit represented primitive')
    if (not isinstance(reader_tensor_indices, tuple) or len(reader_tensor_indices) != 2
            or any(type(index) is not int for index in reader_tensor_indices)
            or set(reader_tensor_indices) != {0, 1}):
        raise ValueError('rectifier reader needs the actual complete operand permutation')
    jobs = rows // 32 * (columns // 32)
    cpp = Path(__file__).with_name('cpp')
    values = {'@JOBS@': str(jobs), '@JOBS_PER_CORE@': str((jobs + 109) // 110),
        '@MODE@': str(_MODES[mode]), '@LHS_ARG@': str(reader_tensor_indices.index(0)),
        '@RHS_ARG@': str(reader_tensor_indices.index(1)),
        '@WORD_HELPERS@': (cpp/'bf16_rectifier_words.h').read_text().replace('#pragma once\n', '')}
    sources = {}
    for role in ('reader', 'writer'):
        source = (cpp/f'bf16_rectifier_{role}.cpp').read_text()
        for marker, value in values.items():
            source = source.replace(marker, value)
        if re.search(r'@[A-Z0-9_]+@', source):
            raise RuntimeError('rectifier word owner has unresolved source markers')
        sources[role] = source
    return sources


@lru_cache(maxsize=32)
def build_bf16_rectifier(*, rows, columns, mode):
    sources = rectifier_sources(rows=rows, columns=columns, mode=mode)
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl = ttl_module
    from tt_torch.tt_lang import tt_lang_operation

    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def _program(lhs, rhs, output):
        left_cb = ttl.make_dataflow_buffer_like(lhs, shape=(1, 1), block_count=1)
        right_cb = ttl.make_dataflow_buffer_like(rhs, shape=(1, 1), block_count=1)
        output_cb = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)
        @ttl.datamovement()
        def read():
            with left_cb.reserve() as value:
                tx = ttl.copy(lhs[0:1, 0:1], value); tx.wait()
            with right_cb.reserve() as value:
                tx = ttl.copy(rhs[0:1, 0:1], value); tx.wait()
        @ttl.compute()
        def compute():
            with left_cb.wait() as left:
                with right_cb.wait() as right:
                    with output_cb.reserve() as target:
                        target.store(left + right)
        @ttl.datamovement()
        def write():
            with output_cb.wait() as value:
                tx = ttl.copy(value, output[0:1, 0:1]); tx.wait()

    variant = hashlib.sha256(f'bf16-rectifier-words-v1:{rows}:{columns}:{mode}:{sources}'.encode()).hexdigest()[:16]
    @tt_lang_operation(operation_id=f'tt_finetune.bf16_rectifier.{variant}',
        arg_roles=('in', 'in', 'out'), version_tag=f'bf16-rectifier-words-v1-{variant}')
    def operation(lhs, rhs, output):
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(lhs, rhs, output)
        found = False
        for name, cell in zip(_program.__code__.co_freevars, _program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 3:
                    raise RuntimeError('rectifier word CB ABI changed')
                compiled.num_pipe_sync_semaphores = 0
                for index, (path, thread) in enumerate(compiled.kernel_paths):
                    if thread == 'compute':
                        Path(path).write_text('void kernel_main() {}\n')
                        continue
                    role = 'reader' if 'read' in Path(path).name else 'writer'
                    indices = tuple(compiled.kernel_tensor_indices[index])
                    if role == 'writer' and indices != (2,):
                        raise RuntimeError(f'rectifier writer operand/accessor ABI changed: {indices}')
                    actual = rectifier_sources(rows=rows, columns=columns, mode=mode,
                        reader_tensor_indices=indices) if role == 'reader' else sources
                    Path(path).write_text(actual[role])
                found = True
            break
        if not found:
            raise RuntimeError('rectifier word scaffold did not resolve')
        return result

    def checked(lhs, rhs, output):
        if (any(value.shape != (rows, columns) or value.dtype != torch.bfloat16 or value.device != lhs.device
                for value in (lhs, rhs, output)) or lhs.device.type != 'xla'
                or output is lhs or output is rhs):
            raise ValueError('rectifier word operands differ from native BF16 matrix/destination ABI')
        return operation(lhs, rhs, output)
    checked.__dict__.update(operation.__dict__)
    checked.mode = mode
    checked.physical_programs = 1
    checked._ttl_program = _program
    return checked

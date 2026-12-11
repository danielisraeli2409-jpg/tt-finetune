"""Opt-in FP32 finite mul/add zero-sign ownership; nonzero words untouched.

Distinct from the frozen BF16 product/add identities and algorithms. No
arithmetic recomputation, BF16 product casts, NaN repair or epsilon equality.
Reader owns bounded scratch, output CB is the ONLY published queue; honor the
actual complete reader accessor permutation (source129 solved ABI invariant).
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

ttl = None


def fp32_zero_sign_sources(*, rows, columns, operation, reader_tensor_indices=(0, 1, 2)):
    if (any(type(n) is not int or n <= 0 or n % 32 for n in (rows, columns))
            or operation not in ('mul', 'add') or not isinstance(reader_tensor_indices, tuple)
            or len(reader_tensor_indices) != 3 or any(type(n) is not int for n in reader_tensor_indices)
            or set(reader_tensor_indices) != {0, 1, 2}):
        raise ValueError('FP32 zero sign needs tiled matrix, explicit binary operation and complete actual operand permutation')
    jobs = rows//32*(columns//32)
    markers = {'@JOBS@': str(jobs), '@JOBS_PER_CORE@': str((jobs+109)//110),
        '@LHS_ARG@': str(reader_tensor_indices.index(0)), '@RHS_ARG@': str(reader_tensor_indices.index(1)),
        '@RESULT_ARG@': str(reader_tensor_indices.index(2)),
        '@ZERO_SIGN@': '(left^right)&0x80000000u' if operation == 'mul' else
            '(left==0x80000000u && right==0x80000000u) ? 0x80000000u : 0u'}
    cpp = Path(__file__).with_name('cpp')
    reader = (cpp/'fp32_binary_zero_sign_reader.cpp').read_text()
    for key, value in markers.items():
        reader = reader.replace(key, value)
    # Same four-buffer raw-word writer ABI, only typed tile byte width changes.
    writer = (cpp/'bf16_product_zero_sign_writer.cpp').read_text().replace('2048', '4096')
    for key, value in markers.items():
        writer = writer.replace(key, value)
    if any(re.search(r'@[A-Z0-9_]+@', value) for value in (reader, writer)):
        raise RuntimeError('FP32 zero sign has unresolved source markers')
    return dict(reader=reader, writer=writer)


@lru_cache(maxsize=32)
def build_fp32_binary_zero_sign(*, rows, columns, operation):
    word_operation = operation  # Do not shadow this with the registered entry.
    sources = fp32_zero_sign_sources(rows=rows, columns=columns, operation=word_operation)
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl = ttl_module
    from tt_torch.tt_lang import tt_lang_operation

    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def _program(lhs, rhs, computed, output):
        left_cb = ttl.make_dataflow_buffer_like(lhs, shape=(1, 1), block_count=1)
        right_cb = ttl.make_dataflow_buffer_like(rhs, shape=(1, 1), block_count=1)
        computed_cb = ttl.make_dataflow_buffer_like(computed, shape=(1, 1), block_count=1)
        output_cb = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)
        @ttl.datamovement()
        def read():
            with left_cb.reserve() as value:
                tx = ttl.copy(lhs[0:1, 0:1], value); tx.wait()
            with right_cb.reserve() as value:
                tx = ttl.copy(rhs[0:1, 0:1], value); tx.wait()
            with computed_cb.reserve() as value:
                tx = ttl.copy(computed[0:1, 0:1], value); tx.wait()
        @ttl.compute()
        def compute():
            with left_cb.wait() as left:
                with right_cb.wait() as right:
                    with computed_cb.wait() as value:
                        with output_cb.reserve() as target:
                            target.store(left + right + value)
        @ttl.datamovement()
        def write():
            with output_cb.wait() as value:
                tx = ttl.copy(value, output[0:1, 0:1]); tx.wait()

    variant = hashlib.sha256(f'fp32-binary-zero-sign-v1:{rows}:{columns}:{word_operation}:{sources}'.encode()).hexdigest()[:16]
    @tt_lang_operation(operation_id=f'tt_finetune.fp32_binary_zero_sign.{variant}',
        arg_roles=('in', 'in', 'in', 'out'), version_tag=f'fp32-binary-zero-sign-v1-{variant}')
    def operation(lhs, rhs, computed, output):
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(lhs, rhs, computed, output)
        found = False
        for name, cell in zip(_program.__code__.co_freevars, _program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 4:
                    raise RuntimeError('FP32 zero sign four-CB ABI changed')
                compiled.num_pipe_sync_semaphores = 0
                for index, (path, thread) in enumerate(compiled.kernel_paths):
                    if thread == 'compute':
                        Path(path).write_text('void kernel_main() {}\n')
                        continue
                    role = 'reader' if 'read' in Path(path).name else 'writer'
                    indices = tuple(compiled.kernel_tensor_indices[index])
                    if role == 'writer' and indices != (3,):
                        raise RuntimeError(f'FP32 zero-sign writer accessor ABI changed: {indices}')
                    actual = fp32_zero_sign_sources(rows=rows, columns=columns, operation=word_operation,
                        reader_tensor_indices=indices) if role == 'reader' else sources
                    Path(path).write_text(actual[role])
                found = True
            break
        if not found:
            raise RuntimeError('FP32 zero-sign scaffold did not resolve')
        return result

    def checked(lhs, rhs, computed, output):
        if (lhs.device.type != 'xla' or any(v.shape != (rows, columns) or v.dtype != torch.float32
                                         or v.device != lhs.device for v in (lhs, rhs, computed, output))):
            raise ValueError('FP32 zero sign differs from exact native matrix ABI')
        return operation(lhs, rhs, computed, output)
    checked.__dict__.update(operation.__dict__)
    checked.zero_sign_operation = word_operation
    checked.nonzero_result_words_unchanged = True
    checked._ttl_program = _program
    return checked

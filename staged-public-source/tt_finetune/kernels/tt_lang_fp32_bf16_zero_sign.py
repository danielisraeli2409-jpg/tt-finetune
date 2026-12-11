"""Opt-in FP32->BF16 zero-sign retirement; no nonzero rounding changes."""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

ttl = None


def fp32_bf16_zero_sign_sources(*, rows, columns, reader_tensor_indices=(0, 1)):
    if (any(type(n) is not int or n <= 0 or n % 32 for n in (rows, columns))
            or not isinstance(reader_tensor_indices, tuple) or len(reader_tensor_indices) != 2
            or any(type(n) is not int for n in reader_tensor_indices) or set(reader_tensor_indices) != {0, 1}):
        raise ValueError('FP32/BF16 retirement needs tiled matrix and complete actual operand permutation')
    jobs = rows // 32 * (columns // 32)
    markers = {'@JOBS@': str(jobs), '@JOBS_PER_CORE@': str((jobs + 109) // 110),
        '@SOURCE_ARG@': str(reader_tensor_indices.index(0)), '@COMPUTED_ARG@': str(reader_tensor_indices.index(1))}
    cpp = Path(__file__).with_name('cpp')
    reader = (cpp / 'fp32_bf16_zero_sign_reader.cpp').read_text()
    writer = (cpp / 'bf16_scalar_boundary_writer.cpp').read_text().replace(
        'cb_output=get_compile_time_arg_val(1)', 'cb_output=get_compile_time_arg_val(2)').replace(
        'get_tensor_accessor_args_cta_offset<1,2>()', 'get_tensor_accessor_args_cta_offset<2,3>()')
    for key, value in markers.items():
        reader, writer = reader.replace(key, value), writer.replace(key, value)
    if any(re.search(r'@[A-Z0-9_]+@', value) for value in (reader, writer)):
        raise RuntimeError('FP32/BF16 retirement has unresolved source markers')
    return dict(reader=reader, writer=writer)


@lru_cache(maxsize=32)
def build_fp32_bf16_zero_sign(*, rows, columns):
    sources = fp32_bf16_zero_sign_sources(rows=rows, columns=columns)
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl = ttl_module
    from tt_torch.tt_lang import tt_lang_operation

    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def _program(source, computed, output):
        source_cb = ttl.make_dataflow_buffer_like(source, shape=(1, 1), block_count=1)
        computed_cb = ttl.make_dataflow_buffer_like(computed, shape=(1, 1), block_count=1)
        output_cb = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)
        @ttl.datamovement()
        def read():
            with source_cb.reserve() as value:
                tx = ttl.copy(source[0:1, 0:1], value); tx.wait()
            with computed_cb.reserve() as value:
                tx = ttl.copy(computed[0:1, 0:1], value); tx.wait()
        @ttl.compute()
        def compute():
            with source_cb.wait() as original:
                with output_cb.reserve() as target:
                    target.store(ttl.math.typecast(original, torch.bfloat16))
            # Separate typed stores keep the two input accessors/CBs live
            # without mixing FP32 and BF16 tiles in a single DST expression.
            # This compile-only scaffold is replaced by empty compute;
            # the reader/writer word program is the entire live operation.
            with computed_cb.wait() as value:
                with output_cb.reserve() as target:
                    target.store(value)
        @ttl.datamovement()
        def write():
            with output_cb.wait() as value:
                tx = ttl.copy(value, output[0:1, 0:1]); tx.wait()

    variant = hashlib.sha256(f'fp32-bf16-zero-sign-v2-separate-typed-stores:{rows}:{columns}:{sources}'.encode()).hexdigest()[:16]
    @tt_lang_operation(operation_id=f'tt_finetune.fp32_bf16_zero_sign.{variant}',
        arg_roles=('in', 'in', 'out'), version_tag=f'fp32-bf16-zero-sign-v2-separate-typed-stores-{variant}')
    def operation(source, computed, output):
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(source, computed, output)
        found = False
        for name, cell in zip(_program.__code__.co_freevars, _program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 3:
                    raise RuntimeError('FP32/BF16 retirement three-CB ABI changed')
                compiled.num_pipe_sync_semaphores = 0
                for index, (path, thread) in enumerate(compiled.kernel_paths):
                    if thread == 'compute':
                        Path(path).write_text('void kernel_main() {}\n')
                        continue
                    role = 'reader' if 'read' in Path(path).name else 'writer'
                    indices = tuple(compiled.kernel_tensor_indices[index])
                    if role == 'writer' and indices != (2,):
                        raise RuntimeError(f'FP32/BF16 retirement writer accessor ABI changed: {indices}')
                    actual = fp32_bf16_zero_sign_sources(rows=rows, columns=columns,
                        reader_tensor_indices=indices) if role == 'reader' else sources
                    Path(path).write_text(actual[role])
                found = True
            break
        if not found:
            raise RuntimeError('FP32/BF16 retirement scaffold did not resolve')
        return result

    def checked(source, computed, output):
        if (source.device.type != 'xla' or source.shape != (rows, columns) or source.dtype != torch.float32
                or any(v.shape != source.shape or v.dtype != torch.bfloat16 or v.device != source.device
                       for v in (computed, output))):
            raise ValueError('FP32/BF16 zero retirement differs from exact native matrix ABI')
        return operation(source, computed, output)
    checked.__dict__.update(operation.__dict__)
    checked.nonzero_result_words_unchanged = True
    return checked

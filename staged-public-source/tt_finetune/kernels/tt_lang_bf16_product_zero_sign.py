"""Restore IEEE finite-product zero signs from live BF16 operand words.

No nonzero product word is changed; this is NOT a multiplication algorithm or
permission to ignore numerical errors. Reader owns all work in two bounded tile
scratch areas; writer publishes exact BF16 words. Separate source-hashed identity
keeps accepted scalar/projection/attention owners unchanged.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

ttl = None


def product_zero_sign_sources(*, rows, columns, rhs_scalar_sign=None, reader_tensor_indices=(0, 1, 2), operation='mul'):
    if any(type(value) is not int or value <= 0 or value % 32 for value in (rows, columns)):
        raise ValueError('product zero-sign owner needs positive tiled matrix geometry')
    if rhs_scalar_sign is not None and (type(rhs_scalar_sign) is not int or rhs_scalar_sign not in (0, 1)):
        raise ValueError('product zero-sign owner needs explicit scalar sign0/1 or tensor RHS')
    if operation not in ('mul', 'add') or operation == 'add' and rhs_scalar_sign is not None:
        raise ValueError('zero-sign operation requires multiplication or explicit tensor addition')
    if (not isinstance(reader_tensor_indices, tuple) or len(reader_tensor_indices) != 3
            or any(type(index) is not int for index in reader_tensor_indices)
            or set(reader_tensor_indices) != {0, 1, 2}):
        raise ValueError('product zero-sign reader needs the actual complete operand permutation')
    jobs = rows // 32 * (columns // 32)
    values = {'@JOBS@': str(jobs), '@JOBS_PER_CORE@': str((jobs + 109) // 110),
        '@TENSOR_RHS@': 'true' if rhs_scalar_sign is None else 'false',
        '@SCALAR_SIGN_MASK@': '0x80008000u' if rhs_scalar_sign == 1 else '0u',
        '@LHS_ARG@': str(reader_tensor_indices.index(0)),
        '@RHS_ARG@': str(reader_tensor_indices.index(1)),
        '@PRODUCT_ARG@': str(reader_tensor_indices.index(2))}
    cpp = Path(__file__).with_name('cpp')
    sources = {}
    for role in ('reader', 'writer'):
        name = 'bf16_add_zero_sign_reader.cpp' if operation == 'add' and role == 'reader' else f'bf16_product_zero_sign_{role}.cpp'
        source = (cpp / name).read_text()
        for key, value in values.items():
            source = source.replace(key, value)
        if re.search(r'@[A-Z0-9_]+@', source):
            raise RuntimeError('product zero-sign owner has unresolved source markers')
        sources[role] = source
    return sources


@lru_cache(maxsize=32)
def build_bf16_product_zero_sign(*, rows, columns, rhs_scalar_sign=None, operation='mul'):
    # Registered entry is also named operation. Retain the selected literal
    # separately: its resolver closure must never receive that function object.
    word_operation = operation
    sources = product_zero_sign_sources(rows=rows, columns=columns, rhs_scalar_sign=rhs_scalar_sign, operation=word_operation)
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl = ttl_module
    from tt_torch.tt_lang import tt_lang_operation

    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def _program(lhs, rhs, product, output):
        left_cb = ttl.make_dataflow_buffer_like(lhs, shape=(1, 1), block_count=1)
        right_cb = ttl.make_dataflow_buffer_like(rhs, shape=(1, 1), block_count=1)
        product_cb = ttl.make_dataflow_buffer_like(product, shape=(1, 1), block_count=1)
        output_cb = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)
        @ttl.datamovement()
        def read():
            with left_cb.reserve() as value:
                tx = ttl.copy(lhs[0:1, 0:1], value); tx.wait()
            with right_cb.reserve() as value:
                tx = ttl.copy(rhs[0:1, 0:1], value); tx.wait()
            with product_cb.reserve() as value:
                tx = ttl.copy(product[0:1, 0:1], value); tx.wait()
        @ttl.compute()
        def compute():
            with left_cb.wait() as left:
                with right_cb.wait() as right:
                    with product_cb.wait() as result:
                        with output_cb.reserve() as target:
                            target.store(left + right + result)
        @ttl.datamovement()
        def write():
            with output_cb.wait() as value:
                tx = ttl.copy(value, output[0:1, 0:1]); tx.wait()

    # Keep every historical multiplication identity/rendered source unchanged.
    identity = (f'bf16-finite-product-zero-sign-v1:{rows}:{columns}:{rhs_scalar_sign}:{sources}'
        if word_operation == 'mul' else f'bf16-finite-add-zero-sign-v1:{rows}:{columns}:{sources}')
    variant = hashlib.sha256(identity.encode()).hexdigest()[:16]
    prefix = 'bf16_product_zero_sign' if word_operation == 'mul' else 'bf16_add_zero_sign'
    version = 'bf16-product-zero-sign-v1' if word_operation == 'mul' else 'bf16-add-zero-sign-v1'
    @tt_lang_operation(operation_id=f'tt_finetune.{prefix}.{variant}',
        arg_roles=('in', 'in', 'in', 'out'), version_tag=f'{version}-{variant}')
    def operation(lhs, rhs, product, output):
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(lhs, rhs, product, output)
        found = False
        for name, cell in zip(_program.__code__.co_freevars, _program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 4:
                    raise RuntimeError('product zero-sign CB ABI changed')
                compiled.num_pipe_sync_semaphores = 0
                for index, (path, thread) in enumerate(compiled.kernel_paths):
                    if thread == 'compute':
                        Path(path).write_text('void kernel_main() {}\n')
                        continue
                    role = 'reader' if 'read' in Path(path).name else 'writer'
                    indices = tuple(compiled.kernel_tensor_indices[index])
                    if role == 'writer' and indices != (3,):
                        raise RuntimeError(f'product zero-sign writer operand/accessor ABI changed: {indices}')
                    # TTL accessor discovery need not enumerate read operands
                    # in source order. Respect its actual CRTA permutation;
                    # never relabel formal operands or drop an unknown operand.
                    actual_sources = product_zero_sign_sources(rows=rows, columns=columns,
                        rhs_scalar_sign=rhs_scalar_sign, reader_tensor_indices=indices, operation=word_operation) if role == 'reader' else sources
                    Path(path).write_text(actual_sources[role])
                found = True
            break
        if not found:
            raise RuntimeError('product zero-sign scaffold did not resolve')
        return result

    def checked(lhs, rhs, product, output):
        if (any(value.shape != (rows, columns) or value.dtype != torch.bfloat16 or value.device != lhs.device
                for value in (lhs, rhs, product, output)) or lhs.device.type != 'xla'):
            raise ValueError('product zero-sign operands differ from native BF16 matrix ABI')
        return operation(lhs, rhs, product, output)
    checked.__dict__.update(operation.__dict__)
    checked.rhs_scalar_sign = rhs_scalar_sign
    checked.zero_sign_operation = word_operation
    checked.physical_programs = 1
    checked._ttl_program = _program
    checked.nonzero_product_words_unchanged = True
    return checked


def build_bf16_add_zero_sign(*, rows, columns):
    """IEEE/RNE zero sum sign from TWO live operands; nonzero words unchanged.

    Not an addition algorithm, tolerance, NaN repair or permission to accept
    numerical errors. Only an already-computed zero sum changes sign.
    """
    return build_bf16_product_zero_sign(rows=rows, columns=columns, operation='add')

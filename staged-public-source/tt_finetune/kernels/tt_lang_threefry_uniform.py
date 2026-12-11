"""Explicit device ThreeFry uniform primitive, not TT DEFAULT RNG admission.

Ports the independently qualified full-width external component. Keys/counters
are runtime Int32 data, never static program identity. The bounded 2D mapping
must NOT silently flatten arbitrary logical ND random tensors.
"""
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re

import torch

CONTRACT = 'threefry2x32-20-high23-f32-key64-counter64-v1'
ttl = None


def validate_uniform_geometry(*, rows, columns, logical_shape=None):
    if (any(type(n) is not int or n <= 0 or n % 32 for n in (rows, columns))
            or rows * columns > 2**20):
        raise ValueError('ThreeFry requires a bounded positive tiled matrix')
    shape = (rows, columns) if logical_shape is None else logical_shape
    if (not isinstance(shape, tuple) or len(shape) < 2
            or any(type(n) is not int or n <= 0 for n in shape)
            or math.prod(shape) != rows * columns or shape[-1] != columns):
        raise ValueError('ThreeFry logical random geometry differs from its physical matrix')
    # OpenXLA pairs on the FIRST EVEN LOGICAL AXIS, not necessarily rows.
    axis = next(i for i, n in enumerate(shape) if n % 2 == 0)
    if math.prod(shape[axis+1:]) != columns:
        raise ValueError('ThreeFry logical pairing axis is not represented by this matrix owner')
    return shape


def threefry_uniform_sources(*, rows, columns, reader_indices=(0, 1), writer_indices=(1, 2)):
    validate_uniform_geometry(rows=rows, columns=columns)
    if (not isinstance(reader_indices, tuple) or not isinstance(writer_indices, tuple)
            or any(type(n) is not int for n in (*reader_indices, *writer_indices))
            or reader_indices not in ((0, 1), (1, 0)) or writer_indices not in ((1, 2), (2, 1))):
        raise ValueError('ThreeFry requires exact global state/uniform operand ownership')
    jobs = (rows // 32) * (columns // 32)
    markers = {'@ROWS@': str(rows), '@COLUMNS@': str(columns), '@JOBS@': str(jobs),
        '@JOBS_PER_CORE@': str((jobs+109)//110),
        '@STATE_INPUT_SLOT@': str(reader_indices.index(0)),
        '@UNIFORM_OUTPUT_SLOT@': str(writer_indices.index(1)),
        '@STATE_OUTPUT_SLOT@': str(writer_indices.index(2))}
    result = {}
    for role in ('reader', 'writer'):
        text = Path(__file__).with_name('cpp').joinpath(f'threefry_uniform_{role}.cpp').read_text()
        for key, value in markers.items():
            text = text.replace(key, value)
        if re.search(r'@[A-Z0-9_]+@', text):
            raise RuntimeError('unexpanded ThreeFry source marker')
        result[role] = text
    return result


@lru_cache(maxsize=16)
def build_threefry_uniform(*, rows, columns):
    sources = threefry_uniform_sources(rows=rows, columns=columns)
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl = ttl_module
    from tt_torch.tt_lang import tt_lang_operation
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def program(state, uniform, next_state):
        incoming = ttl.make_dataflow_buffer_like(state, shape=(1, 1), block_count=1)
        generated = ttl.make_dataflow_buffer_like(uniform, shape=(1, 1), block_count=1)
        advanced = ttl.make_dataflow_buffer_like(next_state, shape=(1, 1), block_count=1)
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value, generated.reserve() as out:
                a = ttl.copy(state[0:1, 0:1], value)
                b = ttl.copy(uniform[0:1, 0:1], out)
                a.wait(); b.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value, advanced.reserve() as new:
                new.store(value)
        @ttl.datamovement()
        def write():
            with generated.wait() as value, advanced.wait() as new:
                a = ttl.copy(value, uniform[0:1, 0:1])
                b = ttl.copy(new, next_state[0:1, 0:1])
                a.wait(); b.wait()

    variant = hashlib.sha256(repr((CONTRACT, rows, columns, sources,
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest())).encode()).hexdigest()[:20]
    @tt_lang_operation(operation_id='tt_finetune.threefry_uniform.' + variant,
        arg_roles=('in', 'out', 'out'), version_tag=CONTRACT + '-' + variant)
    def operation(state, uniform, next_state):
        _clear_ttl_compile_wrapper_cache(program)
        result = program(state, uniform, next_state)
        found = False
        for name, cell in zip(program.__code__.co_freevars, program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 3:
                    raise RuntimeError('ThreeFry typed CB ABI changed')
                compiled.num_pipe_sync_semaphores = 0
                for index, (path, thread) in enumerate(compiled.kernel_paths):
                    if thread == 'compute':
                        Path(path).write_text('void kernel_main() {}\n')
                        continue
                    indices = tuple(compiled.kernel_tensor_indices[index])
                    if 'read' in Path(path).name:
                        actual = threefry_uniform_sources(rows=rows, columns=columns, reader_indices=indices)['reader']
                    else:
                        actual = threefry_uniform_sources(rows=rows, columns=columns, writer_indices=indices)['writer']
                    Path(path).write_text(actual)
                found = True
            break
        if not found:
            raise RuntimeError('ThreeFry typed stream scaffold did not resolve')
        return result

    def checked(state, uniform, next_state):
        if (state.shape != (32, 32) or next_state.shape != (32, 32)
                or uniform.shape != (rows, columns) or state.dtype != torch.int32
                or next_state.dtype != torch.int32 or uniform.dtype != torch.float32
                or any(v.device.type != 'xla' or v.device != state.device or v.requires_grad
                       for v in (state, uniform, next_state))):
            raise ValueError('ThreeFry operands differ from its explicit typed device ABI')
        return operation(state, uniform, next_state)
    checked.__dict__.update(operation.__dict__)
    checked._ttl_program = program
    checked.contract, checked.variant = CONTRACT, variant
    checked.physical_programs = 1
    return checked

"""Explicit logical-axis ThreeFry transport and separately typed BF16 low7 words.

Existing high23 owner/CPP/operation identities are unchanged. The low7 owner
ports the independently qualified literal-scaffold component: same full64
integer round function/counter/state padding, different exact IEEE mantissa.
No automatic stochastic/model admission or host random masks.
"""
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import torch

from .tt_lang_threefry_uniform import (
    build_threefry_uniform, threefry_uniform_sources)

LOW7_CONTRACT = 'threefry2x32-20-low8-shift1-bf16-exact-f32-storage-key64-v1'
LOGICAL_TRANSPORT = 'first_even_logical_axis_device_lane_permutation_v1'
ttl = None


def _logical_layout(shape):
    if (not isinstance(shape, tuple) or len(shape) < 2
            or any(type(n) is not int or n <= 0 for n in shape)):
        raise ValueError('logical uniform requires an explicit positive tensor shape')
    columns = shape[-1]
    rows = math.prod(shape) // columns
    if rows % 32 or columns % 32 or rows * columns >= 2**63:
        raise ValueError('logical uniform requires its tiled physical matrix')
    axis = next(i for i, n in enumerate(shape) if n % 2 == 0)
    if axis == len(shape) - 1:
        raise ValueError('last-axis pairing is not represented by this word transport')
    half = list(shape)
    half[axis] //= 2
    return rows, columns, axis, tuple(half)


def logical_geometry(shape):
    layout = _logical_layout(shape)
    if layout[0] * layout[1] > 2**20:
        raise ValueError('logical uniform requires its bounded tiled physical matrix')
    return layout


def bounded_uniform_shapes(shape):
    """Partition the device counter stream at complete physical row pairs."""
    rows, columns, _axis, _half = _logical_layout(shape)
    rows_per_call = (2**20 // columns) // 32 * 32
    if rows_per_call == 0:
        raise ValueError('One logical uniform row tile exceeds the original device kernel bound')
    return tuple((min(rows_per_call, rows - start), columns)
                 for start in range(0, rows, rows_per_call))


def assemble_bounded_uniform(parts, shape, *, matrix=False):
    """Apply the existing logical lane permutation after joining physical chunks."""
    _rows, _columns, axis, half = _logical_layout(shape)
    expected = bounded_uniform_shapes(shape)
    if (len(parts) != len(expected)
            or any(tuple(t.shape) != target or t.dtype != torch.float32 or t.device != parts[0].device
                   for t, target in zip(parts, expected, strict=True))):
        raise ValueError('Bounded uniform outputs differ from their physical word contract')
    generated = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    if matrix:
        lane_rows = math.prod(shape[axis+1:-1])
        if lane_rows == 1:
            return generated
        if lane_rows % 32 == 0:
            # The two consecutive source rows for each logical row are the
            # two counter lanes. Gather complete tile-aligned row groups
            # without moving the extent-2 axis into the tiled row dimension.
            groups = range(0, _rows, 2 * lane_rows)
            lanes = [generated[start + lane:start + 2 * lane_rows:2]
                     for start in groups for lane in (0, 1)]
            return torch.cat(lanes, dim=0)
        return _restore_logical_lanes(generated, shape, axis, half).reshape(_rows, _columns)
    return _restore_logical_lanes(generated, shape, axis, half)


def _restore_logical_lanes(generated, shape, axis, half):
    return generated.reshape(*half[:-1], 2, half[-1]).movedim(-2, axis + 1).reshape(shape)


def logical_uniform_words(generated, shape):
    rows, columns, axis, half = logical_geometry(shape)
    if generated.shape != (rows, columns) or generated.dtype != torch.float32:
        raise ValueError('uniform tensor differs from its physical/logical word ABI')
    return _restore_logical_lanes(generated, shape, axis, half)


def low7_sources(*, rows, columns, reader_indices=(0, 1), writer_indices=(1, 2)):
    result = threefry_uniform_sources(rows=rows, columns=columns,
        reader_indices=reader_indices, writer_indices=writer_indices)
    old = 'const uint32_t mantissa = word >> 9;'
    exponent = '((top + 104u) << 23)'
    if result['reader'].count(old) != 1 or result['reader'].count(exponent) != 1:
        raise RuntimeError('qualified uniform IEEE encoding source changed')
    result['reader'] = result['reader'].replace(old,
        'const uint32_t mantissa = (word & 0xffu) >> 1;').replace(exponent, '((top + 120u) << 23)')
    return result


@lru_cache(maxsize=16)
def build_low7_uniform(*, rows, columns):
    sources = low7_sources(rows=rows, columns=columns)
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

    variant = hashlib.sha256(repr((LOW7_CONTRACT, rows, columns, sources,
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest())).encode()).hexdigest()[:20]
    @tt_lang_operation(operation_id='tt_finetune.threefry_low7_uniform.' + variant,
        arg_roles=('in', 'out', 'out'), version_tag=LOW7_CONTRACT + '-' + variant)
    def operation(state, uniform, next_state):
        _clear_ttl_compile_wrapper_cache(program)
        result = program(state, uniform, next_state)
        found = False
        for name, cell in zip(program.__code__.co_freevars, program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 3:
                    raise RuntimeError('low7 typed stream ABI changed')
                compiled.num_pipe_sync_semaphores = 0
                for index, (path, thread) in enumerate(compiled.kernel_paths):
                    if thread == 'compute':
                        Path(path).write_text('void kernel_main() {}\n')
                        continue
                    indices = tuple(compiled.kernel_tensor_indices[index])
                    role = 'reader' if 'read' in Path(path).name else 'writer'
                    text = low7_sources(rows=rows, columns=columns, reader_indices=indices)['reader'] if role == 'reader' else low7_sources(
                        rows=rows, columns=columns, writer_indices=indices)['writer']
                    Path(path).write_text(text)
                found = True
            break
        if not found:
            raise RuntimeError('low7 literal stream scaffold did not resolve')
        return result

    def checked(state, uniform, next_state):
        if (state.shape != (32, 32) or next_state.shape != (32, 32)
                or uniform.shape != (rows, columns) or state.dtype != torch.int32
                or next_state.dtype != torch.int32 or uniform.dtype != torch.float32
                or any(v.device.type != 'xla' or v.device != state.device or v.requires_grad
                    for v in (state, uniform, next_state))):
            raise ValueError('low7 operands differ from the qualified explicit device ABI')
        return operation(state, uniform, next_state)
    checked.__dict__.update(operation.__dict__)
    checked._ttl_program = program
    checked.contract, checked.variant = LOW7_CONTRACT, variant
    checked.physical_programs = 1
    return checked


def build_logical_uniform(*, shape, bits):
    rows, columns, _axis, _half = logical_geometry(shape)
    if type(bits) is not int or bits not in (7, 23):
        raise ValueError('explicit qualified low7 or high23 uniform bit contract required')
    return (build_low7_uniform if bits == 7 else build_threefry_uniform)(rows=rows, columns=columns)

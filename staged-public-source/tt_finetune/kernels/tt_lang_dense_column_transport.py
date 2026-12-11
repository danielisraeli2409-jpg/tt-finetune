"""Experimental tiled BF16 gather/zero-pad, with bounded reader-only scratch.

Unlike shape-preserving rotary permutation, this transports between different
projection widths. It never applies floating-point arithmetic to live words.
Host plan/ABI tests are not silicon qualification or attention admission.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

ttl = None
tt_lang_operation = None


@dataclass(frozen=True)
class DenseColumnTransportPlan:
    rows: int
    source_columns: int
    order: tuple[int, ...]
    source_tiles: tuple[tuple[int, ...], ...]
    source_rows: int
    row_start: int = 0

    @property
    def output_columns(self):
        return len(self.order)

    @property
    def maximum_reads(self):
        return max(1, max(map(len, self.source_tiles)))

    @property
    def scratch_tiles(self):
        return 1 << (self.maximum_reads - 1).bit_length()

    @property
    def jobs(self):
        return self.rows // 32 * (self.output_columns // 32)


def plan_dense_column_transport(*, rows, source_columns, order, source_rows=None, row_start=0):
    if (type(rows) is not int or rows <= 0 or rows % 32
            or type(source_columns) is not int or source_columns <= 0 or source_columns % 32
            or not isinstance(order, tuple) or not order or len(order) % 32
            or any(type(v) is not int or not -1 <= v < source_columns for v in order)):
        raise ValueError('dense column transport requires tiled widths and integer gather/zero indices')
    source_rows = rows if source_rows is None else source_rows
    if (type(source_rows) is not int or source_rows <= 0 or source_rows % 32
            or type(row_start) is not int or row_start < 0 or row_start % 32
            or row_start + rows > source_rows):
        raise ValueError('dense column transport requires a bounded tiled source row window')
    tiles = tuple(tuple(sorted({v // 32 for v in order[start:start+32] if v >= 0}))
                  for start in range(0, len(order), 32))
    plan = DenseColumnTransportPlan(rows, source_columns, order, tiles, source_rows, row_start)
    if plan.maximum_reads > 32:
        raise ValueError('dense column transport exceeds bounded scratch')
    return plan


def compressed_transport_order(order):
    """Compress repeated head geometry, not model identities, into one period.

    A full projection lookup table can overflow NCRISC local memory even when
    CB scratch is bounded. Store only the channel pattern and scalar head stride.
    Unstructured wide gathers need a different descriptor transport, not an
    oversized thread-local array silently labelled supported.
    """
    for period in range(1,len(order)+1):
        if len(order) % period:
            continue
        first = next((i for i,v in enumerate(order[:period]) if v >= 0),None)
        stride = 0 if first is None or period==len(order) else order[period+first]-order[first]
        if all(v == (-1 if order[i%period] < 0 else order[i%period]+(i//period)*stride)
               for i,v in enumerate(order)):
            if period > 512:
                raise ValueError('dense column transport needs a compact native mapping; period exceeds local-memory budget')
            return order[:period],stride
    raise ValueError('dense column transport has no represented native mapping')


def _reader_source(plan):
    width = plan.maximum_reads
    pattern,stride = compressed_transport_order(plan.order)
    replacements = {
        # Keep legacy rendered reader bytes unchanged when no offset is used.
        '@SOURCE_ROW@': 'row' if plan.row_start == 0 else f'(row+{plan.row_start//32})',
        '@SOURCE_TILES@': str(plan.source_columns//32),
        '@OUTPUT_TILES@': str(plan.output_columns//32),
        '@MAX_READS@': str(width), '@SCRATCH_TILES@': str(plan.scratch_tiles),
        '@ORDER@': ','.join(map(str, pattern)), '@PERIOD@': str(len(pattern)), '@STRIDE@': str(stride),
        '@JOBS@': str(plan.jobs), '@JOBS_PER_NODE@': str((plan.jobs+109)//110),
    }
    source = Path(__file__).with_name('cpp').joinpath('dense_column_transport_reader.cpp').read_text()
    for marker, value in replacements.items():
        source = source.replace(marker, value)
    if re.search(r'@[A-Z0-9_]+@', source):
        raise RuntimeError('unexpanded dense column transport reader')
    return source


@lru_cache(maxsize=32)
def build_tt_lang_dense_column_transport(*, rows, source_columns, order, publish_bits=False,
                                         source_rows=None, row_start=0):
    plan = plan_dense_column_transport(rows=rows, source_columns=source_columns, order=order,
                                      source_rows=source_rows, row_start=row_start)
    if type(publish_bits) is not bool:
        raise ValueError('dense column word publication requires an explicit Boolean flag')
    compressed_transport_order(order)  # Fail resource admission before runtime initialization.
    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = ttl_module, decorator
    scratch_capacity = plan.scratch_tiles

    # Exactly the existing word publisher's HOST-selected literal scaffold.
    # Both branches of an inner dtype condition are validated before folding;
    # that historical compiler bug must not be reopened (column v6/source031).
    if publish_bits:
        @ttl.operation(grid=BLACKHOLE_P150A_GRID)
        def _program(source, output):
            incoming = ttl.make_dataflow_buffer_like(source, shape=(1,1), block_count=2)
            outgoing = ttl.make_dataflow_buffer_like(output, shape=(1,1), block_count=2)
            scratch = ttl.make_dataflow_buffer_like(source, shape=(1,1), block_count=scratch_capacity)

            @ttl.datamovement()
            def read():
                with incoming.reserve() as value:
                    tx = ttl.copy(source[0:1,0:1], value); tx.wait()

            @ttl.compute()
            def compute():
                with incoming.wait() as value:
                    with outgoing.reserve() as result:
                        result.store(ttl.math.typecast(value,torch.float32))
                x,y = ttl.node(dims=2)
                if x+y < 0:
                    with scratch.wait() as _value: pass

            @ttl.datamovement()
            def write():
                with outgoing.wait() as value:
                    tx = ttl.copy(value, output[0:1,0:1]); tx.wait()
    else:
        @ttl.operation(grid=BLACKHOLE_P150A_GRID)
        def _program(source, output):
            incoming = ttl.make_dataflow_buffer_like(source, shape=(1,1), block_count=2)
            outgoing = ttl.make_dataflow_buffer_like(output, shape=(1,1), block_count=2)
            scratch = ttl.make_dataflow_buffer_like(source, shape=(1,1), block_count=scratch_capacity)

            @ttl.datamovement()
            def read():
                with incoming.reserve() as value:
                    tx = ttl.copy(source[0:1,0:1], value); tx.wait()

            @ttl.compute()
            def compute():
                with incoming.wait() as value:
                    with outgoing.reserve() as result:
                        result.store(value)
                x,y = ttl.node(dims=2)
                if x+y < 0:
                    with scratch.wait() as _value: pass

            @ttl.datamovement()
            def write():
                with outgoing.wait() as value:
                    tx = ttl.copy(value, output[0:1,0:1]); tx.wait()

    identity = f'dense-column-transport-v2:{rows}:{source_columns}:{order}'
    if plan.source_rows != rows or row_start:
        identity += f':source_rows{plan.source_rows}:row_start{row_start}'
    if publish_bits:
        identity += ':bitsTrue'
    variant = hashlib.sha256(identity.encode()).hexdigest()[:16]
    prefix = 'dense_column_transport_bits' if publish_bits else 'dense_column_transport'
    tag = 'dense-column-transport-v2-bits' if publish_bits else 'dense-column-transport-v2'

    @tt_lang_operation(operation_id=f'tt_finetune.{prefix}.{variant}',
                       arg_roles=('in','out'), version_tag=f'{tag}-{variant}')
    def operation(source, output):
        # Resolver inputs are TTNN compile stubs, not live torch tensors.
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(source, output)
        found = False
        for name,cell in zip(_program.__code__.co_freevars, _program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                readers = [(i,p) for i,(p,t) in enumerate(compiled.kernel_paths)
                           if t != 'compute' and 'read' in Path(p).name]
                writers = [(i,p) for i,(p,t) in enumerate(compiled.kernel_paths)
                           if t != 'compute' and 'write' in Path(p).name]
                computes = [Path(p) for p,t in compiled.kernel_paths if t == 'compute']
                if (len(compiled.cb_configs) != 3 or len(readers) != 1 or len(writers) != 1
                        or len(computes) != 1 or compiled.kernel_tensor_indices[readers[0][0]] != [0]
                        or compiled.kernel_tensor_indices[writers[0][0]] != [1]):
                    raise RuntimeError('dense column transport native CB/operand ABI changed')
                Path(readers[0][1]).write_text(_reader_source(plan))
                writer = Path(__file__).with_name('cpp').joinpath('dense_column_permutation_writer.cpp').read_text()
                writer = writer.replace('@PUBLISH_BITS@',str(int(publish_bits))).replace('@JOBS@',str(plan.jobs)).replace(
                    '@JOBS_PER_NODE@',str((plan.jobs+109)//110))
                if re.search(r'@[A-Z0-9_]+@', writer):
                    raise RuntimeError('unexpanded dense column transport writer')
                Path(writers[0][1]).write_text(writer)
                text = computes[0].read_text()
                marker = 'void kernel_main() {'
                if text.count(marker) != 1 or not text.rstrip().endswith('}'):
                    raise RuntimeError('dense column transport compute scaffold changed')
                computes[0].write_text(text.split(marker,1)[0]+marker+'\n return;\n}\n')
                found = True
            break
        if not found:
            raise RuntimeError('dense column transport could not resolve native scaffold')
        return result

    def checked(source, output):
        if (source.shape != (plan.source_rows, source_columns) or output.shape != (rows, len(order))
                or source.dtype != torch.bfloat16 or output.dtype != (torch.float32 if publish_bits else source.dtype)
                or source.device.type != 'xla' or output.device != source.device):
            raise ValueError('dense column transport operands differ from the physical BF16 ABI')
        return operation(source, output)

    checked.__dict__.update(operation.__dict__)
    checked.transport_plan = plan
    checked.physical_programs = 1
    checked.maximum_scratch_tiles = plan.scratch_tiles
    checked.publish_bits = publish_bits
    checked._ttl_program = _program
    return checked

"""Raw tiled token-major <-> head-major row transport (experimental).

No floating-point/DEST copy, 4D alias materialization or model-name routing.
Tiled full heads only; padding and subtile geometry need distinct ownership.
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
class DenseHeadRowsPlan:
    tokens: int
    heads: int
    dimension: int
    to_heads: bool
    batch_size: int = 1

    def __post_init__(self):
        if (type(self.tokens) is not int or self.tokens <= 0 or self.tokens % 32
                or type(self.heads) is not int or self.heads <= 0
                or type(self.dimension) is not int or self.dimension <= 0 or self.dimension % 32
                or type(self.to_heads) is not bool
                or type(self.batch_size) is not int or self.batch_size <= 0):
            raise ValueError('head row words require positive tiled tokens/dimension and explicit direction')

    @property
    def token_shape(self):
        return self.batch_size * self.tokens, self.heads * self.dimension

    @property
    def head_shape(self):
        return self.batch_size * self.heads * self.tokens, self.dimension

    @property
    def source_shape(self):
        return self.token_shape if self.to_heads else self.head_shape

    @property
    def output_shape(self):
        return self.head_shape if self.to_heads else self.token_shape

    @property
    def jobs(self):
        return self.batch_size * self.heads * (self.tokens // 32) * (self.dimension // 32)

    def source_tile(self, job):
        if type(job) is not int or not 0 <= job < self.jobs:
            raise ValueError('head row word tile is outside the physical matrix')
        rows, columns = self.tokens // 32, self.dimension // 32
        batch, job = divmod(job, self.heads * rows * columns)
        offset = batch * self.heads * rows * columns
        if self.to_heads:
            head, within = divmod(job, rows * columns)
            row, column = divmod(within, columns)
            return offset + row * self.heads * columns + head * columns + column
        row, within = divmod(job, self.heads * columns)
        head, column = divmod(within, columns)
        return offset + head * rows * columns + row * columns + column


def _reader_source(plan):
    name = 'dense_head_rows_reader.cpp' if plan.batch_size == 1 else 'dense_batched_head_rows_reader.cpp'
    source = Path(__file__).with_name('cpp').joinpath(name).read_text()
    values = dict(TOKEN_TILES=plan.tokens // 32, HEADS=plan.heads,
        DIMENSION_TILES=plan.dimension // 32, TO_HEADS=int(plan.to_heads),
        JOBS=plan.jobs, JOBS_PER_NODE=(plan.jobs + 109) // 110)
    for marker, value in values.items():
        source = source.replace('@' + marker + '@', str(value))
    if re.search(r'@[A-Z0-9_]+@', source):
        raise RuntimeError('unexpanded head row word reader')
    return source


@lru_cache(maxsize=32)
def build_tt_lang_dense_head_rows(*, tokens, heads, dimension, to_heads, batch_size=1):
    plan = DenseHeadRowsPlan(tokens, heads, dimension, to_heads, batch_size)
    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = ttl_module, decorator

    # Keep the known three-CB raw transport scaffold/CTA layout. Reader CB0
    # goes directly to the existing word writer; compute never touches DEST.
    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def _program(source, output):
        incoming = ttl.make_dataflow_buffer_like(source, shape=(1, 1), block_count=2)
        outgoing = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=2)
        scratch = ttl.make_dataflow_buffer_like(source, shape=(1, 1), block_count=1)

        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:
                tx = ttl.copy(source[0:1, 0:1], value); tx.wait()

        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with outgoing.reserve() as result:
                    result.store(value)
            x, y = ttl.node(dims=2)
            if x + y < 0:
                with scratch.wait() as _value: pass

        @ttl.datamovement()
        def write():
            with outgoing.wait() as value:
                tx = ttl.copy(value, output[0:1, 0:1]); tx.wait()

    identity = f'dense-head-rows-words-v1:{tokens}:{heads}:{dimension}:{to_heads}'
    if batch_size != 1:
        identity += f':batch{batch_size}'
    variant = hashlib.sha256(identity.encode()).hexdigest()[:16]

    @tt_lang_operation(operation_id=f'tt_finetune.dense_head_rows_words.{variant}',
        arg_roles=('in', 'out'), version_tag=f'dense-head-rows-words-v1-{variant}')
    def operation(source, output):
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(source, output)
        found = False
        for name, cell in zip(_program.__code__.co_freevars, _program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                readers = [(i, p) for i, (p, kind) in enumerate(compiled.kernel_paths)
                    if kind != 'compute' and 'read' in Path(p).name]
                writers = [(i, p) for i, (p, kind) in enumerate(compiled.kernel_paths)
                    if kind != 'compute' and 'write' in Path(p).name]
                computes = [Path(p) for p, kind in compiled.kernel_paths if kind == 'compute']
                if (len(compiled.cb_configs) != 3 or len(readers) != 1 or len(writers) != 1
                        or len(computes) != 1 or compiled.kernel_tensor_indices[readers[0][0]] != [0]
                        or compiled.kernel_tensor_indices[writers[0][0]] != [1]):
                    raise RuntimeError('head row word native CB/operand ABI changed')
                Path(readers[0][1]).write_text(_reader_source(plan))
                writer = Path(__file__).with_name('cpp').joinpath('dense_column_permutation_writer.cpp').read_text()
                writer = writer.replace('@PUBLISH_BITS@', '0').replace('@JOBS@', str(plan.jobs)).replace(
                    '@JOBS_PER_NODE@', str((plan.jobs + 109) // 110))
                if re.search(r'@[A-Z0-9_]+@', writer):
                    raise RuntimeError('unexpanded head row word writer')
                Path(writers[0][1]).write_text(writer)
                text = computes[0].read_text()
                marker = 'void kernel_main() {'
                if text.count(marker) != 1 or not text.rstrip().endswith('}'):
                    raise RuntimeError('head row word compute scaffold changed')
                computes[0].write_text(text.split(marker, 1)[0] + marker + '\n return;\n}\n')
                found = True
            break
        if not found:
            raise RuntimeError('head row word could not resolve native scaffold')
        return result

    def checked(source, output):
        if (source.shape != plan.source_shape or output.shape != plan.output_shape
                or source.dtype != torch.bfloat16 or output.dtype != source.dtype
                or source.device.type != 'xla' or output.device != source.device):
            raise ValueError('head row word operands differ from their physical BF16 ABI')
        return operation(source, output)

    checked.__dict__.update(operation.__dict__)
    checked.plan = plan
    checked.physical_programs = 1
    checked._ttl_program = _program
    return checked

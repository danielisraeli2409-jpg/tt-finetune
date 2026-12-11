"""Equal aligned BF16 column concatenation with no floating-point conversion.

Typed two-source ABI; one raw tile read per destination tile. Shared shape
primitive, not architecture/model dispatch or acceptance by itself.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

ttl = None
tt_lang_operation = None


def pair_concat_geometry(*, rows, half_columns):
    if any(type(value) is not int or value <= 0 or value%32 for value in (rows, half_columns)):
        raise ValueError('pair word concat requires positive tiled rows/half columns')
    jobs = rows//32 * (2*half_columns//32)
    return dict(half_tiles=half_columns//32, jobs=jobs, jobs_per_node=(jobs+109)//110)


def _reader_source(geometry):
    source = Path(__file__).with_name('cpp').joinpath('dense_pair_concat_reader.cpp').read_text()
    for marker, value in (('@HALF_TILES@', geometry['half_tiles']),
            ('@JOBS@', geometry['jobs']), ('@JOBS_PER_NODE@', geometry['jobs_per_node'])):
        source = source.replace(marker, str(value))
    if re.search(r'@[A-Z0-9_]+@', source):
        raise RuntimeError('unexpanded pair word concat reader')
    return source


@lru_cache(maxsize=32)
def build_tt_lang_dense_pair_concat(*, rows, half_columns):
    geometry = pair_concat_geometry(rows=rows, half_columns=half_columns)
    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = ttl_module, decorator

    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def _program(first, second, output):
        incoming = ttl.make_dataflow_buffer_like(first, shape=(1,1), block_count=2)
        other = ttl.make_dataflow_buffer_like(second, shape=(1,1), block_count=2)
        outgoing = ttl.make_dataflow_buffer_like(output, shape=(1,1), block_count=2)

        @ttl.datamovement()
        def read():
            with incoming.reserve() as a:
                tx = ttl.copy(first[0:1,0:1], a); tx.wait()
            with other.reserve() as b:
                tx = ttl.copy(second[0:1,0:1], b); tx.wait()

        @ttl.compute()
        def compute():
            with incoming.wait() as a:
                with other.wait() as b:
                    with outgoing.reserve() as result:
                        result.store(a+b)

        @ttl.datamovement()
        def write():
            with outgoing.wait() as result:
                tx = ttl.copy(result, output[0:1,0:1]); tx.wait()

    variant = hashlib.sha256(f'dense-pair-concat-v1:{rows}:{half_columns}'.encode()).hexdigest()[:16]

    @tt_lang_operation(operation_id=f'tt_finetune.dense_pair_concat.{variant}',
        arg_roles=('in','in','out'), version_tag=f'dense-pair-concat-v1-{variant}')
    def operation(first, second, output):
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(first, second, output)
        found = False
        for name, cell in zip(_program.__code__.co_freevars, _program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                readers = [(index, path) for index, (path, kind) in enumerate(compiled.kernel_paths)
                    if kind != 'compute' and 'read' in Path(path).name]
                writers = [(index, path) for index, (path, kind) in enumerate(compiled.kernel_paths)
                    if kind != 'compute' and 'write' in Path(path).name]
                computes = [Path(path) for path, kind in compiled.kernel_paths if kind == 'compute']
                if (len(compiled.cb_configs) != 3 or len(readers) != 1 or len(writers) != 1
                        or len(computes) != 1 or compiled.kernel_tensor_indices[readers[0][0]] != [0,1]
                        or compiled.kernel_tensor_indices[writers[0][0]] != [2]):
                    raise RuntimeError('pair word concat native CB/operand ABI changed')
                Path(readers[0][1]).write_text(_reader_source(geometry))
                writer = Path(__file__).with_name('cpp').joinpath('dense_column_permutation_writer.cpp').read_text()
                writer = writer.replace('get_tensor_accessor_args_cta_offset<1,3>()',
                    'get_tensor_accessor_args_cta_offset<2,3>()')
                writer = writer.replace('@PUBLISH_BITS@', '0').replace('@JOBS@', str(geometry['jobs'])).replace(
                    '@JOBS_PER_NODE@', str(geometry['jobs_per_node']))
                if re.search(r'@[A-Z0-9_]+@', writer):
                    raise RuntimeError('unexpanded pair word concat writer')
                Path(writers[0][1]).write_text(writer)
                text = computes[0].read_text()
                marker = 'void kernel_main() {'
                if text.count(marker) != 1 or not text.rstrip().endswith('}'):
                    raise RuntimeError('pair word concat compute scaffold changed')
                computes[0].write_text(text.split(marker,1)[0]+marker+'\n return;\n}\n')
                found = True
            break
        if not found:
            raise RuntimeError('pair word concat could not resolve native scaffold')
        return result

    def checked(first, second, output):
        if (first.shape != (rows, half_columns) or second.shape != first.shape
                or output.shape != (rows, 2*half_columns) or first.dtype != torch.bfloat16
                or second.dtype != first.dtype or output.dtype != first.dtype
                or first.device.type != 'xla' or second.device != first.device or output.device != first.device):
            raise ValueError('pair word concat operands differ from the physical BF16 ABI')
        return operation(first, second, output)

    checked.__dict__.update(operation.__dict__)
    checked.physical_programs = 1
    checked._ttl_program = _program
    checked.geometry = geometry
    return checked

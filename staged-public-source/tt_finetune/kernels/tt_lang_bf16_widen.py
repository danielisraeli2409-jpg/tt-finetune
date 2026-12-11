"""Word-preserving BF16->FP32 operand widening, with immutable input storage.

Native expression preparation must not erase zero signs in a BF16 input which
is also a saved operand or a product-sign source. Widen by placing the BF16
word in the high half of the FP32 word; no SFPU conversion or host value read.
This is an explicit expression seam, not a global Torch-XLA cast replacement.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

ttl = None


def bf16_widen_sources(*, rows, columns):
    if any(type(value) is not int or value <= 0 or value % 32 for value in (rows, columns)):
        raise ValueError('BF16 word widening requires positive tiled matrix geometry')
    jobs = rows // 32 * (columns // 32)
    cpp = Path(__file__).with_name('cpp')
    sources = {}
    for role in ('reader', 'writer'):
        source = (cpp/f'bf16_widen_{role}.cpp').read_text()
        source = source.replace('@JOBS@', str(jobs)).replace('@JOBS_PER_CORE@', str((jobs+109)//110))
        if re.search(r'@[A-Z0-9_]+@', source):
            raise RuntimeError('BF16 word widening has unresolved source markers')
        sources[role] = source
    return sources


@lru_cache(maxsize=32)
def build_bf16_widen(*, rows, columns):
    sources = bf16_widen_sources(rows=rows, columns=columns)
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl = ttl_module
    from tt_torch.tt_lang import tt_lang_operation

    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def _program(source, output):
        incoming = ttl.make_dataflow_buffer_like(source, shape=(1, 1), block_count=1)
        outgoing = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:
                tx = ttl.copy(source[0:1, 0:1], value); tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with outgoing.reserve() as result:
                    result.store(ttl.math.typecast(value, torch.float32))
        @ttl.datamovement()
        def write():
            with outgoing.wait() as value:
                tx = ttl.copy(value, output[0:1, 0:1]); tx.wait()

    variant = hashlib.sha256(f'bf16-word-widen-v1:{rows}:{columns}:{sources}'.encode()).hexdigest()[:16]
    @tt_lang_operation(operation_id=f'tt_finetune.bf16_word_widen.{variant}',
        arg_roles=('in', 'out'), version_tag=f'bf16-word-widen-v1-{variant}')
    def operation(source, output):
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(source, output)
        found = False
        for name, cell in zip(_program.__code__.co_freevars, _program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 2:
                    raise RuntimeError('BF16 word widening CB ABI changed')
                compiled.num_pipe_sync_semaphores = 0
                roles = []
                for index, (path, thread) in enumerate(compiled.kernel_paths):
                    if thread == 'compute':
                        Path(path).write_text('void kernel_main() {}\n')
                        roles.append('compute')
                        continue
                    role = 'reader' if 'read' in Path(path).name else 'writer'
                    if tuple(compiled.kernel_tensor_indices[index]) != ((0,) if role == 'reader' else (1,)):
                        raise RuntimeError('BF16 word widening operand/accessor ABI changed')
                    Path(path).write_text(sources[role])
                    roles.append(role)
                if sorted(roles) != ['compute', 'reader', 'writer']:
                    raise RuntimeError('BF16 word widening thread ABI changed')
                found = True
            break
        if not found:
            raise RuntimeError('BF16 word widening scaffold unavailable')
        return result

    def checked(source, output):
        if (source.shape != (rows, columns) or output.shape != source.shape
                or source.dtype != torch.bfloat16 or output.dtype != torch.float32
                or source.device.type != 'xla' or output.device != source.device or source is output):
            raise ValueError('BF16 word widening operands differ from the typed matrix/destination ABI')
        return operation(source, output)
    checked.__dict__.update(operation.__dict__)
    checked.physical_programs = 1
    checked._ttl_program = _program
    return checked

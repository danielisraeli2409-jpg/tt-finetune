"""Owned, non-fusible BF16 query scalar phases, experimental until qualified.

Reuse existing IEEE multiply helpers, NOT accepted FP32 score scaling's final
one-ULP TTNN packing adjustment. Each mul/div rounds to FP32 then RNE BF16
before the next phase. All live words stay on device; no host gradient replay.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import struct
import math
import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

ttl=None


def scalar_boundary_bits(operations):
    if not isinstance(operations,tuple) or not 1<=len(operations)<=16:
        raise ValueError('BF16 scalar boundary needs one to sixteen observed phases')
    result=[]
    for phase in operations:
        if not isinstance(phase,tuple) or len(phase)!=2:
            raise ValueError('BF16 scalar boundary needs explicit mul/div scalar pairs')
        operation,scalar=phase
        if (operation not in ('mul','div') or isinstance(scalar,bool)
                or not isinstance(scalar,(float,int)) or not math.isfinite(scalar) or scalar<=0):
            raise ValueError('BF16 scalar boundary requires positive finite observed mul/div scalars')
        try: bits=struct.unpack('<I',struct.pack('<f',scalar))[0]
        except (OverflowError,struct.error) as error:
            raise ValueError('BF16 scalar boundary requires normal finite FP32 scalars') from error
        if ((bits>>23)&255) in (0,255):
            raise ValueError('BF16 scalar boundary requires normal finite FP32 scalars')
        result.append((operation,bits))
    return tuple(result)


def scalar_boundary_sources(*,rows,columns,operations):
    if any(type(n) is not int or n<=0 or n%32 for n in (rows,columns)):
        raise ValueError('BF16 scalar boundary needs positive tiled matrix geometry')
    bits=scalar_boundary_bits(operations)
    cpp=Path(__file__).with_name('cpp')
    arithmetic=(cpp/'fp32_scalar_scale_reader.cpp').read_text()
    # Existing proven IEEE arithmetic is embedded unchanged. Exclude its
    # different canonical_ttnn_multiply packing contract intentionally.
    start='namespace {\n';end='FORCE_INLINE uint32_t canonical_ttnn_multiply'
    if arithmetic.count(start)!=1 or arithmetic.count(end)!=1:
        raise RuntimeError('existing IEEE multiply helper boundary changed')
    ieee=arithmetic.split(start,1)[1].split(end,1)[0]
    jobs=rows//32*(columns//32)
    markers={'@IEEE_MULTIPLY_HELPERS@':ieee,'@JOBS@':str(jobs),
        '@JOBS_PER_CORE@':str((jobs+109)//110),
        '@SCALAR_PHASES@':'\n'.join(f'value=narrow_bf16({"multiply_rne" if op=="mul" else "divide_rne"}(value<<16,0x{b:08x}u));'
            for op,b in bits)}
    sources={}
    for role in ('reader','writer'):
        source=(cpp/f'bf16_scalar_boundary_{role}.cpp').read_text()
        for key,value in markers.items(): source=source.replace(key,value)
        if re.search(r'@[A-Z0-9_]+@',source): raise RuntimeError('unexpanded BF16 scalar boundary')
        sources[role]=source
    return sources,bits


@lru_cache(maxsize=32)
def build_bf16_scalar_boundary(*,rows,columns,operations):
    sources,bits=scalar_boundary_sources(rows=rows,columns=columns,operations=operations)
    global ttl
    if ttl is None: import ttl as ttl_module; ttl=ttl_module
    from tt_torch.tt_lang import tt_lang_operation

    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def _program(source,output):
        incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1),block_count=1)
        scaled=ttl.make_dataflow_buffer_like(output,shape=(1,1),block_count=1)
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:
                tx=ttl.copy(source[0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with scaled.reserve() as result: result.store(value)
        @ttl.datamovement()
        def write():
            with scaled.wait() as value:
                tx=ttl.copy(value,output[0:1,0:1]);tx.wait()

    variant=hashlib.sha256(f'ieee-bf16-scalar-v1:{rows}:{columns}:{bits}:{sources}'.encode()).hexdigest()[:16]
    @tt_lang_operation(operation_id=f'tt_finetune.bf16_scalar_boundary.{variant}',
        arg_roles=('in','out'),version_tag=f'ieee-bf16-scalar-v1-{variant}')
    def operation(source,output):
        _clear_ttl_compile_wrapper_cache(_program)
        result=_program(source,output)
        found=False
        for name,cell in zip(_program.__code__.co_freevars,_program.__closure__ or ()):
            if name!='cache' or not isinstance(cell.cell_contents,dict): continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs)!=2: raise RuntimeError('BF16 scalar boundary CB ABI changed')
                compiled.num_pipe_sync_semaphores=0
                for index,(path,thread) in enumerate(compiled.kernel_paths):
                    if thread=='compute': Path(path).write_text('void kernel_main() {}\n');continue
                    role='reader' if 'read' in Path(path).name else 'writer'
                    if compiled.kernel_tensor_indices[index]!=([0] if role=='reader' else [1]):
                        raise RuntimeError('BF16 scalar boundary operand/accessor ABI changed')
                    Path(path).write_text(sources[role])
                found=True
            break
        if not found: raise RuntimeError('BF16 scalar boundary scaffold did not resolve')
        return result

    def checked(source,output):
        if (source.shape!=(rows,columns) or output.shape!=source.shape or source.dtype!=torch.bfloat16
                or output.dtype!=source.dtype or source.device.type!='xla' or output.device!=source.device):
            raise ValueError('BF16 scalar boundary operands differ from the native matrix ABI')
        return operation(source,output)
    checked.__dict__.update(operation.__dict__)
    checked.scalar_bits=bits;checked.physical_programs=1;checked._ttl_program=_program
    return checked

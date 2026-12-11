"""Experimental typed fixed-mask BF16 product, NOT public dropout support.

No random generation, model mutation, dropout disabling or numerical fallback.
Callers must supply the ACTUAL kept scale word and binary mask contract. CPU
F.dropout and aten.native_dropout_backward need not use the same scale word.
The accepted query scalar/FP32 packing owners are unchanged.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

ttl=None


def dropout_boundary_sources(*,rows,columns,keep_scale_word,reader_operand_indices=(0,1)):
    if any(type(value) is not int or value<=0 or value%32 for value in (rows,columns)):
        raise ValueError('BF16 dropout boundary requires positive tiled matrix geometry')
    if (type(keep_scale_word) is not int or not 0<keep_scale_word<0x7f80
            or ((keep_scale_word>>7)&255)==0):
        raise ValueError('BF16 dropout boundary requires an explicit positive normal finite scale word')
    if (not isinstance(reader_operand_indices,tuple)
            or any(type(index) is not int for index in reader_operand_indices)
            or reader_operand_indices not in ((0,1),(1,0))):
        raise ValueError('BF16 dropout reader must own source/mask global operands exactly once')
    cpp=Path(__file__).with_name('cpp')
    arithmetic=(cpp/'fp32_scalar_scale_reader.cpp').read_text()
    start='namespace {\n';end='FORCE_INLINE uint32_t canonical_ttnn_multiply'
    if arithmetic.count(start)!=1 or arithmetic.count(end)!=1:
        raise RuntimeError('existing IEEE multiply helper boundary changed')
    ieee=arithmetic.split(start,1)[1].split(end,1)[0]
    jobs=rows//32*(columns//32)
    markers={'@IEEE_MULTIPLY_HELPERS@':ieee,'@JOBS@':str(jobs),
        '@JOBS_PER_CORE@':str((jobs+109)//110),'@KEEP_SCALE_BITS@':f'0x{keep_scale_word<<16:08x}u',
        '@SOURCE_RUNTIME_SLOT@':str(reader_operand_indices.index(0)),
        '@MASK_RUNTIME_SLOT@':str(reader_operand_indices.index(1))}
    sources={}
    for role in ('reader','writer'):
        source=(cpp/f'bf16_dropout_boundary_{role}.cpp').read_text()
        for key,value in markers.items():
            source=source.replace(key,value)
        if re.search(r'@[A-Z0-9_]+@',source):
            raise RuntimeError('unexpanded BF16 dropout boundary')
        sources[role]=source
    return sources


@lru_cache(maxsize=32)
def build_bf16_dropout_boundary(*,rows,columns,keep_scale_word):
    sources=dropout_boundary_sources(rows=rows,columns=columns,keep_scale_word=keep_scale_word)
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl=ttl_module
    from tt_torch.tt_lang import tt_lang_operation

    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def _program(source,mask,output):
        incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1),block_count=1)
        binary=ttl.make_dataflow_buffer_like(mask,shape=(1,1),block_count=1)
        product=ttl.make_dataflow_buffer_like(output,shape=(1,1),block_count=1)
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value,binary.reserve() as keep:
                a=ttl.copy(source[0:1,0:1],value)
                b=ttl.copy(mask[0:1,0:1],keep)
                a.wait()
                b.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value,binary.wait() as keep,product.reserve() as result:
                result.store(value*keep)
        @ttl.datamovement()
        def write():
            with product.wait() as value:
                tx=ttl.copy(value,output[0:1,0:1])
                tx.wait()

    variant=hashlib.sha256(f'ieee-bf16-fixed-mask-v1:{rows}:{columns}:{keep_scale_word}:{sources}'.encode()).hexdigest()[:16]
    @tt_lang_operation(operation_id=f'tt_finetune.bf16_dropout_boundary.{variant}',
        arg_roles=('in','in','out'),version_tag=f'ieee-bf16-fixed-mask-v1-{variant}')
    def operation(source,mask,output):
        _clear_ttl_compile_wrapper_cache(_program)
        result=_program(source,mask,output)
        found=False
        for name,cell in zip(_program.__code__.co_freevars,_program.__closure__ or ()):
            if name!='cache' or not isinstance(cell.cell_contents,dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs)!=3:
                    raise RuntimeError('BF16 dropout boundary CB ABI changed')
                compiled.num_pipe_sync_semaphores=0
                for index,(path,thread) in enumerate(compiled.kernel_paths):
                    if thread=='compute':
                        Path(path).write_text('void kernel_main() {}\n')
                        continue
                    role='reader' if 'read' in Path(path).name else 'writer'
                    indices=tuple(compiled.kernel_tensor_indices[index])
                    if role=='reader':
                        # Common runtime arguments may be emitted in either
                        # order. Global accessor operand/CB ownership does
                        # not change with that order; derive local slots.
                        actual_sources=dropout_boundary_sources(rows=rows,columns=columns,
                            keep_scale_word=keep_scale_word,reader_operand_indices=indices)
                        Path(path).write_text(actual_sources[role])
                    elif indices==(2,):
                        Path(path).write_text(sources[role])
                    else:
                        raise RuntimeError(f'BF16 dropout writer operand/accessor ABI changed: {indices}')
                found=True
            break
        if not found:
            raise RuntimeError('BF16 dropout boundary scaffold did not resolve')
        return result

    def checked(source,mask,output):
        if any(value.shape!=(rows,columns) or value.dtype!=torch.bfloat16
               or value.device.type!='xla' or value.device!=source.device for value in (source,mask,output)):
            raise ValueError('BF16 dropout boundary operands differ from the native matrix ABI')
        return operation(source,mask,output)
    checked.__dict__.update(operation.__dict__)
    checked.keep_scale_word=keep_scale_word
    checked.physical_programs=1
    checked._ttl_program=_program
    return checked

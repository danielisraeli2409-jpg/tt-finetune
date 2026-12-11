"""Shape-preserving typed channel bit transport for partial rotary owners.

No floating point math, padded concat, full-sequence L1 tensor, or host tensor
round trip. This experimental primitive does NOT change qualified full RoPE.
The native reader permutes BF16 words in bounded scratch; the writer consumes
those words directly without compute/DEST arithmetic. Native numerical/ABI
qualification is still required.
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


def partial_rotary_channel_order(head_dimension,rotary_dimension):
    if (type(head_dimension) is not int or type(rotary_dimension) is not int
            or head_dimension <= 0 or head_dimension%32
            or not 0 < rotary_dimension <= head_dimension or rotary_dimension%2):
        raise ValueError('partial rotary permutation requires tiled head and an even logical prefix')
    half = rotary_dimension//2
    return tuple(range(half,rotary_dimension))+tuple(range(half))+tuple(range(rotary_dimension,head_dimension))


@lru_cache(maxsize=32)
def build_tt_lang_dense_column_permutation(*, rows,columns,order,publish_bits=False,dtype=torch.bfloat16):
    if (type(rows) is not int or type(columns) is not int or rows <= 0 or rows%32
            or type(publish_bits) is not bool or dtype not in (torch.bfloat16,torch.float32)
            or publish_bits and dtype!=torch.bfloat16
            or columns <= 0 or columns%32 or columns//32 > 32
            or not isinstance(order,tuple) or len(order) != columns
            or any(type(v) is not int for v in order) or set(order) != set(range(columns))):
        raise ValueError('dense column permutation requires tiled geometry and a complete integer permutation')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation = ttl_module,decorator
    column_tiles = columns//32
    jobs = rows//32*column_tiles
    jobs_per_node = (jobs+109)//110
    scratch_capacity = 1 << (column_tiles-1).bit_length()
    # Select the typed scaffold on the host. TT-Lang validates both sides of
    # a captured integer condition before folding it, so a BF16 store in the
    # unused branch still invalidates an FP32 diagnostic output. Neither
    # scaffold's compute body executes after the native transport is installed.
    if publish_bits:
        @ttl.operation(grid=BLACKHOLE_P150A_GRID)
        def _program(source,output):
            incoming = ttl.make_dataflow_buffer_like(source,shape=(1,1),block_count=2)
            outgoing = ttl.make_dataflow_buffer_like(output,shape=(1,1),block_count=2)
            scratch = ttl.make_dataflow_buffer_like(source,shape=(1,1),block_count=scratch_capacity)

            @ttl.datamovement()
            def read():
                with incoming.reserve() as value:
                    tx = ttl.copy(source[0:1,0:1],value); tx.wait()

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
                    tx = ttl.copy(value,output[0:1,0:1]); tx.wait()
    else:
        @ttl.operation(grid=BLACKHOLE_P150A_GRID)
        def _program(source,output):
            incoming = ttl.make_dataflow_buffer_like(source,shape=(1,1),block_count=2)
            outgoing = ttl.make_dataflow_buffer_like(output,shape=(1,1),block_count=2)
            scratch = ttl.make_dataflow_buffer_like(source,shape=(1,1),block_count=scratch_capacity)

            @ttl.datamovement()
            def read():
                with incoming.reserve() as value:
                    tx = ttl.copy(source[0:1,0:1],value); tx.wait()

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
                    tx = ttl.copy(value,output[0:1,0:1]); tx.wait()

    # Keep the historical BF16 identity/scaffold/templates unchanged. FP32
    # transports uint32 payloads with 4096-byte tiles; BF16 diagnostic numeric
    # word publishing is NOT an FP32 input/output path.
    identity=(f'column-permutation-v6:{rows}:{columns}:{order}:bits{publish_bits}'
        if dtype==torch.bfloat16 else f'column-permutation-fp32-v1:{rows}:{columns}:{order}')
    variant = hashlib.sha256(identity.encode()).hexdigest()[:16]
    operation_prefix=('tt_finetune.dense_column_permutation' if dtype==torch.bfloat16
        else 'tt_finetune.dense_column_permutation_fp32')
    version_prefix='dense-column-permutation-v6' if dtype==torch.bfloat16 else 'dense-column-permutation-fp32-v1'

    @tt_lang_operation(operation_id=f'{operation_prefix}.{variant}',
        arg_roles=('in','out'),version_tag=f'{version_prefix}-{variant}')
    def operation(source,output):
        # Resolver operands are TTNN compile stubs, not torch tensors. Check
        # the user-facing tensor contract outside this registered entry.
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(source,output)
        for name,cell in zip(_program.__code__.co_freevars,_program.__closure__ or ()):
            if name != 'cache' or not isinstance(cell.cell_contents,dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 3:
                    raise RuntimeError('column permutation requires exactly three bounded CBs')
                readers = [(i,p) for i,(p,t) in enumerate(compiled.kernel_paths) if t != 'compute' and 'read' in Path(p).name]
                writers = [(i,p) for i,(p,t) in enumerate(compiled.kernel_paths) if t != 'compute' and 'write' in Path(p).name]
                if (len(readers) != 1 or len(writers) != 1
                        or compiled.kernel_tensor_indices[readers[0][0]] != [0]
                        or compiled.kernel_tensor_indices[writers[0][0]] != [1]):
                    raise RuntimeError('column permutation reader/writer operand ABI changed')
                replacements = {'@COLUMNS@':str(columns),'@COLUMN_TILES@':str(column_tiles),
                    '@JOBS@':str(jobs),'@JOBS_PER_NODE@':str(jobs_per_node),'@ORDER@':','.join(map(str,order)),
                    '@PUBLISH_BITS@':str(int(publish_bits))}
                for _,path in readers+writers:
                    kind = 'reader' if 'read' in Path(path).name else 'writer'
                    suffix='_fp32' if dtype==torch.float32 else ''
                    source_cpp = Path(__file__).with_name('cpp').joinpath(f'dense_column_permutation{suffix}_{kind}.cpp').read_text()
                    for marker,value in replacements.items():
                        source_cpp = source_cpp.replace(marker,value)
                    if re.search(r'@[A-Z0-9_]+@',source_cpp):
                        raise RuntimeError('unexpanded column permutation template')
                    Path(path).write_text(source_cpp)
                # Reader-to-writer bit transport needs no floating-point
                # arithmetic; writer consumes reader CB0 directly. Sign-bit
                # loss observed at a layout boundary is not yet localized.
                computes = [Path(p) for p,t in compiled.kernel_paths if t == 'compute']
                if len(computes) != 1:
                    raise RuntimeError('column permutation compute ABI changed')
                text = computes[0].read_text()
                marker = 'void kernel_main() {'
                if text.count(marker) != 1 or not text.rstrip().endswith('}'):
                    raise RuntimeError('column permutation generated copy body changed')
                text = text.split(marker,1)[0]+marker+'\n return;\n}\n'
                computes[0].write_text(text)
            break
        return result
    operation.physical_programs = 1
    operation.permutation = order
    operation.maximum_scratch_tiles = scratch_capacity
    operation.transport_dtype = dtype
    operation._ttl_program = _program
    def checked(source,output):
        import torch
        if (source.shape != (rows,columns) or output.shape != source.shape
                or source.dtype != dtype or output.dtype != (torch.float32 if publish_bits else dtype)
                or source.device.type != 'xla' or output.device != source.device):
            label='BF16' if dtype==torch.bfloat16 else 'FP32'
            raise ValueError(f'native column permutation operands differ from their physical {label} ABI')
        return operation(source,output)
    checked.__dict__.update(operation.__dict__)
    entry = getattr(operation,'_tt_lang_operation_entry',None)
    checked.operation_id = entry.operation_id if entry is not None else operation.operation_id
    return checked

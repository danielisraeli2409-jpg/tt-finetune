"""Explicit original compiled-TT dense compositions; not a new reference.

These preserve matmul/add/stable-softmax, FP32 P@V, and FP32 sigmoid with
separate BF16 SiLU/product boundaries. Full probability storage is O(H*S**2):
this is NOT a bounded-memory long-sequence replacement for accepted Qwen.
Only an explicitly selected numerical-contract owner uses these programs.
"""
import torch

import hashlib
from pathlib import Path

ttl = None


def probability_children():
    return [
        dict(operation='ttnn.matmul', operand_indices=[0, 1, 4], transpose_a=False, transpose_b=True,
            compute_config=dict(math_fidelity='HiFi4', fp32_dest_acc_en=True)),
        dict(operation='ttnn.add', operand_indices=[4, 2, 5]),
        dict(operation='ttnn.softmax', operand_indices=[5, 3], dimension=3, numeric_stable=True,
            compute_config=dict(math_fidelity='HiFi4', math_approx_mode=True, fp32_dest_acc_en=True,
                packer_l1_acc=False, dst_full_sync_en=False)),
    ]


def build_compiled_probability(*, heads, tokens, head_dimension, mask_heads=1):
    if type(mask_heads) is not int or mask_heads not in (1, heads):
        raise ValueError("Probability mask must broadcast or supply every head")
    if any(type(v) is not int or v <= 0 for v in (heads, tokens, head_dimension)) or tokens % 32 or head_dimension % 32:
        raise ValueError('compiled probability owner requires positive actual tile-aligned geometry')
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl = ttl_module
    from tt_torch.tt_lang import tt_lang_operation
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(1, 1))
    def probe(q, k, mask, output):
        source = ttl.make_dataflow_buffer_like(q, shape=(1, 1))
        target = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
        @ttl.datamovement()
        def read():
            with source.reserve() as value:
                tx = ttl.copy(q[0, 0, 0:1, 0:1], value); tx.wait()
        @ttl.compute()
        def compute():
            with source.wait() as value:
                with target.reserve() as result: result.store(value)
        @ttl.datamovement()
        def write():
            with target.wait() as value:
                tx = ttl.copy(value, output[0, 0, 0:1, 0:1]); tx.wait()

    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identifier = f'compiled_fp32_probability.h{heads}.s{tokens}.d{head_dimension}.{tag[:16]}'
    if mask_heads != 1:
        identifier += f'.mask{mask_heads}'
    @tt_lang_operation(operation_id='tt_finetune.' + identifier,
        arg_roles=('in', 'in', 'in', 'out'), version_tag=identifier + '.' + tag)
    def operation(q, k, mask, output):
        shapes = ((1, heads, tokens, head_dimension), (1, heads, tokens, head_dimension),
            (1, mask_heads, tokens, tokens), (1, heads, tokens, tokens))
        if any(tuple(v.shape) != shape or v.dtype != torch.float32 for v, shape in zip((q, k, mask, output), shapes, strict=True)):
            raise ValueError('original compiled probability owner input shape/dtype contract changed')
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(q, k, mask, output)
        compiled = compiled_ttl_program(probe)
        compiled.program_sequence = probability_children()
        compiled.internal_tensors = [dict(source_operand=3, memory='clone'), dict(source_operand=3, memory='clone')]
        return result
    operation.programs = probability_children()
    operation.full_probability_storage_bytes = 4 * heads * tokens * tokens
    operation.private_score_storage_bytes = 2 * operation.full_probability_storage_bytes
    return operation

def build_compiled_replay(*, kind, shape):
    if kind not in ('probability_value', 'swiglu') or any(type(v) is not int or v <= 0 for v in shape):
        raise ValueError('explicit original replay composition/geometry required')
    if kind == 'probability_value' and (len(shape) != 4 or shape[0] != 1 or shape[-2:] != (128, 128)):
        raise ValueError('compiled P@V composition requires aligned B1/S128/D128')
    if kind == 'swiglu' and (len(shape) != 2 or any(v % 32 for v in shape)):
        raise ValueError('original SwiGLU replay requires actual tiled matrix geometry')
    global ttl
    if ttl is None:
        import ttl as ttl_module
        ttl = ttl_module
    from tt_torch.tt_lang import tt_lang_operation
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program

    if kind == 'probability_value':
        @ttl.operation(grid=(1, 1))
        def probe(left, right, output):
            source = ttl.make_dataflow_buffer_like(left, shape=(1, 1))
            target = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
            @ttl.datamovement()
            def read():
                with source.reserve() as value:
                    tx = ttl.copy(left[0, 0, 0:1, 0:1], value); tx.wait()
            @ttl.compute()
            def compute():
                with source.wait() as value:
                    with target.reserve() as result: result.store(value)
            @ttl.datamovement()
            def write():
                with target.wait() as value:
                    tx = ttl.copy(value, output[0, 0, 0:1, 0:1]); tx.wait()
        programs = [dict(operation='ttnn.matmul', operand_indices=[0, 1, 2],
            transpose_a=False, transpose_b=False,
            compute_config=dict(math_fidelity='HiFi4', fp32_dest_acc_en=True))]
        internal = []
        input_dtype = torch.float32
        output_dtype = torch.float32
    else:
        @ttl.operation(grid=(1, 1))
        def probe(left, right, output):
            source = ttl.make_dataflow_buffer_like(left, shape=(1, 1))
            target = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
            @ttl.datamovement()
            def read():
                with source.reserve() as value:
                    tx = ttl.copy(left[0:1, 0:1], value); tx.wait()
            @ttl.compute()
            def compute():
                with source.wait() as value:
                    with target.reserve() as result: result.store(value)
            @ttl.datamovement()
            def write():
                with target.wait() as value:
                    tx = ttl.copy(value, output[0:1, 0:1]); tx.wait()
        programs = [dict(operation='ttnn.typecast', operand_indices=[0, 3]),
            dict(operation='ttnn.sigmoid', operand_indices=[3, 4]),
            dict(operation='ttnn.multiply', operand_indices=[3, 4, 5]),
            dict(operation='ttnn.typecast', operand_indices=[5, 6]),
            dict(operation='ttnn.multiply', operand_indices=[6, 1, 2])]
        internal = [dict(source_operand=2, memory='clone', layout='tile', data_format=dtype)
            for dtype in ('Float32', 'Float32', 'Float32', 'BFloat16')]
        input_dtype = torch.bfloat16
        output_dtype = torch.bfloat16
    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identifier = f'compiled_dense_replay.{kind}.' + '.'.join(map(str, shape)) + '.' + tag[:16]
    @tt_lang_operation(operation_id='tt_finetune.' + identifier,
        arg_roles=('in', 'in', 'out'), version_tag=identifier + '.' + tag)
    def operation(left, right, output):
        if (any(tuple(v.shape) != shape for v in (left, right, output))
                or left.dtype != input_dtype or right.dtype != input_dtype or output.dtype != output_dtype):
            raise ValueError('original replay composition changed tensor shape/dtype ABI')
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(left, right, output)
        compiled = compiled_ttl_program(probe)
        compiled.program_sequence = programs
        compiled.internal_tensors = internal
        return result
    operation.programs = programs
    return operation


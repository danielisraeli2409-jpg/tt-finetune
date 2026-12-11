"""Explicit batched TTNN composition retaining original head-batch geometry.

Not the per-head rectangular owner's forced2D/K-phase contract. Native TTNN
selects resources from the ACTUAL 4D operands, just as the saved compiled TT
program does. No frozen/evolving host matmul, padding, dtype substitution or
autograd fallback. This candidate does not establish numerical qualification.
"""
from functools import lru_cache, wraps
import hashlib
from pathlib import Path

import torch

ttl = None
tt_lang_operation = None


def batched_matmul_shape(lhs_shape, rhs_shape, *, transpose_a=False, transpose_b=False,
                         allow_partial_tiles=False, allow_batch=False):
    if (type(transpose_a) is not bool or type(transpose_b) is not bool
            or type(allow_partial_tiles) is not bool or type(allow_batch) is not bool
            or not isinstance(lhs_shape, tuple) or not isinstance(rhs_shape, tuple)
            or len(lhs_shape) != 4 or len(rhs_shape) != 4
            or any(type(v) is not int or v <= 0 for v in (*lhs_shape, *rhs_shape))
            or lhs_shape[:2] != rhs_shape[:2]
            or (lhs_shape[0] != 1 and not allow_batch)
            or (not allow_partial_tiles and any(v % 32 for v in (*lhs_shape[-2:], *rhs_shape[-2:])))):
        raise ValueError('compiled batched matmul requires actual matching batch/head axes; partial tiles need explicit selection')
    m, k = lhs_shape[-2:][::-1] if transpose_a else lhs_shape[-2:]
    reduction, n = rhs_shape[-2:][::-1] if transpose_b else rhs_shape[-2:]
    if k != reduction:
        raise ValueError('compiled batched matmul reduction geometry differs')
    return (*lhs_shape[:2], m, n)


def batched_matmul_descriptor(*, transpose_a=False, transpose_b=False):
    if type(transpose_a) is not bool or type(transpose_b) is not bool:
        raise ValueError('batched transpose choices must be explicit Booleans')
    return dict(operation='ttnn.matmul', operand_indices=[0, 1, 2],
        transpose_a=transpose_a, transpose_b=transpose_b,
        compute_config=dict(math_fidelity='HiFi4', fp32_dest_acc_en=True))


@lru_cache(maxsize=64)
def build_compiled_batched_matmul(*, lhs_shape, rhs_shape, dtype, transpose_a=False, transpose_b=False,
                                  allow_partial_tiles=False, allow_batch=False):
    output_shape = batched_matmul_shape(lhs_shape, rhs_shape,
        transpose_a=transpose_a, transpose_b=transpose_b, allow_partial_tiles=allow_partial_tiles, allow_batch=allow_batch)
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('compiled batched matmul preserves BF16 or FP32 operands/output')
    # TTL's frontend cannot capture a Python module from a local closure.
    # Use the existing qualified factories' module-global API binding.
    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = ttl_module, decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(1, 1))
    def probe(lhs, rhs, output):
        source = ttl.make_dataflow_buffer_like(lhs, shape=(1, 1))
        target = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
        @ttl.datamovement()
        def read():
            with source.reserve() as value:
                tx = ttl.copy(lhs[0, 0, 0:1, 0:1], value); tx.wait()
        @ttl.compute()
        def compute():
            with source.wait() as value:
                with target.reserve() as result: result.store(value)
        @ttl.datamovement()
        def write():
            with target.wait() as value:
                tx = ttl.copy(value, output[0, 0, 0:1, 0:1]); tx.wait()

    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identifier = 'compiled_batched_matmul.' + '.'.join(map(str, (*lhs_shape, *rhs_shape)))
    identifier += f'.{dtype}.{int(transpose_a)}.{int(transpose_b)}.{tag[:16]}'
    if allow_batch:
        identifier += '.true_batch'
    if allow_partial_tiles:
        # Distinct explicit logical ABI. TTNN owns physical tile storage;
        # Python never pads reduction operands or changes the logical shape.
        identifier += '.logical1'
    programs = [batched_matmul_descriptor(transpose_a=transpose_a, transpose_b=transpose_b)]
    @tt_lang_operation(operation_id='tt_finetune.' + identifier,
        arg_roles=('in', 'in', 'out'), version_tag=identifier + '.' + tag)
    def operation(lhs, rhs, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(lhs, rhs, output)
        compiled = compiled_ttl_program(probe)
        compiled.program_sequence, compiled.internal_tensors = programs, []
        return result
    operation.programs, operation.output_shape = programs, output_shape
    operation.artifact_format = 4
    operation.public_custom_calls = operation.physical_programs = 1
    operation.native_descriptor = programs[0]
    operation.source_geometry_identity = identifier + '.' + tag
    operation.safe_default = False
    operation._ttl_program = probe
    # Resolver invokes operation with TTL placeholders, not torch Tensors.
    # Only the outer public ABI wrapper may inspect dtype/device.
    @wraps(operation)
    def checked(lhs, rhs, output):
        if (any(tuple(v.shape) != s or v.dtype != dtype for v,s in
                zip((lhs, rhs, output), (lhs_shape, rhs_shape, output_shape), strict=True))
                or any(v.device != lhs.device for v in (rhs, output))):
            raise ValueError('compiled batched matmul changed its actual shape/dtype/device ABI')
        return operation(lhs, rhs, output)
    return checked

"""Explicit FP32 caller/output with BF16-or-FP32 matrix operands.

Distinct from accepted all-FP32/BF16 owners. Retain actual matrix geometry and
logical partial rank; do not widen full frozen/adapter matrices to manufacture
same-dtype operands. No default/model selection or numerical acceptance here.
"""
from functools import lru_cache, wraps
import hashlib
from pathlib import Path
import torch

CONTRACT = 'explicit_FP32_lhs_output_BF16_or_FP32_rhs_logical_matrix_v1'
ttl = None
tt_lang_operation = None


def mixed_matrix_shape(lhs_shape, rhs_shape, *, transpose_a=False, transpose_b=False, allow_partial_tiles=False):
    if (any(type(v) is not bool for v in (transpose_a, transpose_b, allow_partial_tiles))
            or not isinstance(lhs_shape, tuple) or not isinstance(rhs_shape, tuple)
            or len(lhs_shape) != 2 or len(rhs_shape) != 2
            or any(type(v) is not int or v <= 0 for v in (*lhs_shape, *rhs_shape))
            or not allow_partial_tiles and any(v % 32 for v in (*lhs_shape, *rhs_shape))):
        raise ValueError('mixed matrix needs actual positive rank2 geometry; partial tiles require explicit admission')
    m, k = lhs_shape[::-1] if transpose_a else lhs_shape
    reduction, n = rhs_shape[::-1] if transpose_b else rhs_shape
    if k != reduction:
        raise ValueError('mixed matrix reduction geometry differs')
    return m, n


def _api():
    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator


@lru_cache(maxsize=64)
def build_mixed_matrix_matmul(*, lhs_shape, rhs_shape, rhs_dtype,
        transpose_a=False, transpose_b=False, allow_partial_tiles=False):
    shape = mixed_matrix_shape(lhs_shape, rhs_shape, transpose_a=transpose_a,
        transpose_b=transpose_b, allow_partial_tiles=allow_partial_tiles)
    if rhs_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('mixed matrix RHS must preserve explicit BF16 or FP32 storage')
    _api()
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(1, 1))
    def probe(lhs, rhs, output):
        source = ttl.make_dataflow_buffer_like(lhs, shape=(1, 1))
        target = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
        @ttl.datamovement()
        def read():
            with source.reserve() as value:
                tx = ttl.copy(lhs[0:1, 0:1], value); tx.wait()
        @ttl.compute()
        def compute():
            with source.wait() as value:
                with target.reserve() as result:
                    result.store(value)
        @ttl.datamovement()
        def write():
            with target.wait() as value:
                tx = ttl.copy(value, output[0:1, 0:1]); tx.wait()
    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = 'mixed_matrix.' + repr((lhs_shape, rhs_shape, str(rhs_dtype), transpose_a, transpose_b, allow_partial_tiles))
    identity = 'mixed_matrix.' + hashlib.sha256((identity + tag).encode()).hexdigest()
    program = dict(operation='ttnn.matmul', operand_indices=[0, 1, 2],
        transpose_a=transpose_a, transpose_b=transpose_b,
        compute_config=dict(math_fidelity='HiFi4', fp32_dest_acc_en=True))
    @tt_lang_operation(operation_id='tt_finetune.' + identity, arg_roles=('in', 'in', 'out'),
        version_tag=CONTRACT + '.' + identity)
    def operation(lhs, rhs, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(lhs, rhs, output)
        compiled = compiled_ttl_program(probe)
        compiled.program_sequence, compiled.internal_tensors = [program], []
        return result
    operation.artifact_format = 4
    operation.public_custom_calls = operation.physical_programs = 1
    operation.source_geometry_identity, operation.native_descriptor = identity, program
    operation.safe_default, operation.contract = False, CONTRACT
    @wraps(operation)
    def checked(lhs, rhs, output):
        if (any(tuple(v.shape) != s or v.dtype != d or v.requires_grad for v, s, d in
                zip((lhs, rhs, output), (lhs_shape, rhs_shape, shape), (torch.float32, rhs_dtype, torch.float32), strict=True))
                or lhs.device.type != 'xla' or any(v.device != lhs.device for v in (rhs, output))):
            raise ValueError('mixed matrix operand dtype/geometry/device ownership changed')
        return operation(lhs, rhs, output)
    return checked


@lru_cache(maxsize=32)
def build_mixed_matrix_linear(*, lhs_shape, rhs_shape, rhs_dtype):
    shape = mixed_matrix_shape(lhs_shape, rhs_shape, transpose_b=True)
    if rhs_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('mixed linear RHS must preserve explicit BF16 or FP32 storage')
    _api()
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(1, 1))
    def probe(lhs, rhs, bias, output):
        source = ttl.make_dataflow_buffer_like(lhs, shape=(1, 1))
        target = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
        @ttl.datamovement()
        def read():
            with source.reserve() as value:
                tx = ttl.copy(lhs[0:1, 0:1], value); tx.wait()
        @ttl.compute()
        def compute():
            with source.wait() as value:
                with target.reserve() as result:
                    result.store(value)
        @ttl.datamovement()
        def write():
            with target.wait() as value:
                tx = ttl.copy(value, output[0:1, 0:1]); tx.wait()
    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = 'mixed_linear.' + hashlib.sha256(repr((lhs_shape, rhs_shape, str(rhs_dtype), tag)).encode()).hexdigest()
    program = dict(operation='ttnn.linear', operand_indices=[0, 1, 2, 3], transpose_a=False,
        transpose_b=True, bias_rank1=True, compute_config=dict(math_fidelity='HiFi4', fp32_dest_acc_en=True))
    @tt_lang_operation(operation_id='tt_finetune.' + identity, arg_roles=('in', 'in', 'in', 'out'),
        version_tag=CONTRACT + '.' + identity)
    def operation(lhs, rhs, bias, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(lhs, rhs, bias, output)
        compiled = compiled_ttl_program(probe)
        compiled.program_sequence, compiled.internal_tensors = [program], []
        return result
    operation.artifact_format = 4
    operation.public_custom_calls = operation.physical_programs = 1
    operation.source_geometry_identity, operation.native_descriptor = identity, program
    operation.safe_default, operation.contract = False, CONTRACT
    @wraps(operation)
    def checked(lhs, rhs, bias, output):
        if (any(tuple(v.shape) != s or v.dtype != d or v.requires_grad for v, s, d in zip(
                (lhs, rhs, bias, output), (lhs_shape, rhs_shape, (1, shape[1]), shape),
                (torch.float32, rhs_dtype, torch.float32, torch.float32), strict=True))
                or lhs.device.type != 'xla' or any(v.device != lhs.device for v in (rhs, bias, output))):
            raise ValueError('mixed linear bias/matrix dtype/geometry/device ownership changed')
        return operation(lhs, rhs, bias, output)
    return checked

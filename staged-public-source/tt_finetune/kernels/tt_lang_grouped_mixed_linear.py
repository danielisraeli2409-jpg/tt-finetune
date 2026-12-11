"""Distinct mixed FP32/BF16 biased linear with observed shared-LHS K phase.

Standalone/same-phase cases delegate the unchanged SDK mixed owner. Different
group width only selects the established interleaved reduction phase; no
concatenated/widened weight copy, model routing or old factory mutation.
"""
from functools import lru_cache, wraps
import hashlib
import math
from pathlib import Path
import torch
from .interleaved_matmul_contract import interleaved_matmul_k_phase

ttl = None
tt_lang_operation = None
CONTRACT = 'FP32_lhs_BF16_frozen_biased_linear_explicit_shared_K_phase_v1'


def grouped_mixed_linear_program(*, tokens, inputs, outputs, reference_outputs):
    if (any(type(v) is not int or v <= 0 or v % 32 for v in (tokens, inputs, outputs, reference_outputs))
            or reference_outputs < outputs or reference_outputs > 262144):
        raise ValueError('mixed shared linear requires actual tiled geometry and bounded effective group width')
    phase = interleaved_matmul_k_phase(rows=tokens, reduction=inputs, columns=reference_outputs)
    if phase == interleaved_matmul_k_phase(rows=tokens, reduction=inputs, columns=outputs):
        return None
    width = math.ceil((outputs // 32) / 11)
    subblock = max(n for n in range(1, min(4, width) + 1) if width % n == 0)
    return dict(operation='ttnn.linear', operand_indices=[0, 1, 2, 3], transpose_a=False, transpose_b=True,
        bias_rank1=True, compute_config=dict(math_fidelity='HiFi4', fp32_dest_acc_en=True),
        program_config=dict(family='2d', grid=[11, 10], in0_block_w=phase,
            out_subblock_h=1, out_subblock_w=subblock, out_block_h=1, out_block_w=width,
            per_core_m=math.ceil((tokens // 32) / 10), per_core_n=width,
            fuse_batch=False, transpose_mcast=False))


@lru_cache(maxsize=32)
def build_grouped_mixed_linear(*, tokens, inputs, outputs, reference_outputs):
    program = grouped_mixed_linear_program(tokens=tokens, inputs=inputs, outputs=outputs, reference_outputs=reference_outputs)
    if program is None:
        from .tt_lang_mixed_matrix import build_mixed_matrix_linear
        return build_mixed_matrix_linear(lhs_shape=(tokens, inputs), rhs_shape=(outputs, inputs), rhs_dtype=torch.bfloat16)
    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator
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
    identity = 'grouped_mixed_linear.' + hashlib.sha256(repr((tokens, inputs, outputs, reference_outputs, tag)).encode()).hexdigest()
    @tt_lang_operation(operation_id='tt_finetune.' + identity, arg_roles=('in', 'in', 'in', 'out'), version_tag=CONTRACT + '.' + identity)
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
                (lhs, rhs, bias, output), ((tokens, inputs), (outputs, inputs), (1, outputs), (tokens, outputs)),
                (torch.float32, torch.bfloat16, torch.float32, torch.float32), strict=True))
                or lhs.device.type != 'xla' or any(v.device != lhs.device for v in (rhs, bias, output))):
            raise ValueError('grouped mixed linear changed its actual native operand ABI')
        return operation(lhs, rhs, bias, output)
    return checked

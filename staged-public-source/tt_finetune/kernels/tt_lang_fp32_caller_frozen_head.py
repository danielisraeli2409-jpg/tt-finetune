"""Native typed FP32 caller / BF16 frozen matrix / BF16 result primitive.

Preserve the observed TTNN mixed-dtype contract without widening a vocabulary
matrix. Admission and numerical acceptance belong to the actual caller owner.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import torch

ttl = None


def frozen_head_shape(lhs_shape, rhs_shape):
    if (not isinstance(lhs_shape, tuple) or not isinstance(rhs_shape, tuple)
            or len(lhs_shape) != 2 or len(rhs_shape) != 2
            or any(type(v) is not int or v <= 0 or v % 32 for v in (*lhs_shape, *rhs_shape))
            or lhs_shape[1] != rhs_shape[1]):
        raise ValueError('unrounded frozen head needs actual aligned rank2 caller and transposed frozen matrix')
    return lhs_shape[0], rhs_shape[0]


@lru_cache(maxsize=16)
def build_fp32_caller_frozen_head(*, lhs_shape, rhs_shape):
    output_shape = frozen_head_shape(lhs_shape, rhs_shape)
    global ttl
    if ttl is None:
        import ttl as module
        ttl = module
    from tt_torch.tt_lang import tt_lang_operation
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(1, 1))
    def probe(lhs, rhs, output):
        incoming = ttl.make_dataflow_buffer_like(lhs, shape=(1, 1))
        outgoing = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:
                tx = ttl.copy(lhs[0:1, 0:1], value); tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with outgoing.reserve() as result:
                    result.store(ttl.math.typecast(value, torch.bfloat16))
        @ttl.datamovement()
        def write():
            with outgoing.wait() as value:
                tx = ttl.copy(value, output[0:1, 0:1]); tx.wait()

    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = hashlib.sha256(repr((lhs_shape, rhs_shape, tag)).encode()).hexdigest()
    program = dict(operation='ttnn.matmul', operand_indices=[0, 1, 2],
        transpose_a=False, transpose_b=True,
        compute_config=dict(math_fidelity='HiFi4', fp32_dest_acc_en=True))

    @tt_lang_operation(operation_id='tt_finetune.fp32_caller_frozen_head.' + identity,
        arg_roles=('in', 'in', 'out'), version_tag=identity)
    def operation(lhs, rhs, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(lhs, rhs, output)
        compiled = compiled_ttl_program(probe)
        compiled.program_sequence, compiled.internal_tensors = [program], []
        return result

    operation.artifact_format = 4
    operation.public_custom_calls = operation.physical_programs = 1
    operation.safe_default = False
    operation.source_geometry_identity = identity
    operation.native_descriptor = program

    def checked(lhs, rhs, output):
        if (any(tuple(t.shape) != s or t.dtype != d or t.requires_grad
                for t, s, d in zip((lhs, rhs, output), (lhs_shape, rhs_shape, output_shape),
                    (torch.float32, torch.bfloat16, torch.bfloat16), strict=True))
                or lhs.device.type != 'xla' or any(t.device != lhs.device for t in (rhs, output))):
            raise ValueError('unrounded frozen head caller/frozen/output dtype or ownership changed')
        return operation(lhs, rhs, output)
    checked.native_descriptor = program
    checked.output_shape = output_shape
    return checked

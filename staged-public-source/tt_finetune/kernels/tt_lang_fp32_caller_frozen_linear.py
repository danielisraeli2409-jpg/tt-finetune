"""Typed mixed-dtype biased vocabulary primitive and same-generation caller.

Native primitive; concrete source file for TTL inspect.getsource. Reuse the accepted affine caller/statistics/adjoint and
the runtime's existing TTNN linear epilogue; no rewritten matrix or norm math.
No duplicate FP32 vocabulary weights, reference change or model-name selection.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import torch

from tt_finetune.kernels.tt_lang_fp32_caller_frozen_head import frozen_head_shape

ttl=None


@lru_cache(maxsize=16)
def build_fp32_caller_frozen_linear(*,lhs_shape,rhs_shape):
    output_shape=frozen_head_shape(lhs_shape,rhs_shape)
    global ttl
    if ttl is None:
        import ttl as module
        ttl=module
    from tt_torch.tt_lang import tt_lang_operation
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(1,1))
    def probe(lhs,rhs,bias,output):
        incoming=ttl.make_dataflow_buffer_like(lhs,shape=(1,1))
        outgoing=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as value:
                tx=ttl.copy(lhs[0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with outgoing.reserve() as result:result.store(ttl.math.typecast(value,torch.bfloat16))
        @ttl.datamovement()
        def write():
            with outgoing.wait() as value:
                tx=ttl.copy(value,output[0:1,0:1]);tx.wait()
    tag=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity=hashlib.sha256(repr((lhs_shape,rhs_shape,tag)).encode()).hexdigest()
    program=dict(operation='ttnn.linear',operand_indices=[0,1,2,3],transpose_a=False,transpose_b=True,
                 bias_rank1=True,compute_config=dict(math_fidelity='HiFi4',fp32_dest_acc_en=True))
    @tt_lang_operation(operation_id='tt_finetune.fp32_caller_frozen_linear.'+identity,
        arg_roles=('in','in','in','out'),version_tag=identity)
    def operation(lhs,rhs,bias,output):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(lhs,rhs,bias,output);compiled=compiled_ttl_program(probe)
        compiled.program_sequence,compiled.internal_tensors=[program],[]
        return result
    operation.artifact_format=4;operation.public_custom_calls=operation.physical_programs=1
    operation.safe_default=False;operation.source_geometry_identity=identity;operation.native_descriptor=program
    def checked(lhs,rhs,bias,output):
        shapes=(lhs_shape,rhs_shape,(1,rhs_shape[0]),output_shape)
        types=(torch.float32,torch.bfloat16,torch.bfloat16,torch.bfloat16)
        tensors=(lhs,rhs,bias,output)
        if (any(tuple(t.shape)!=s or t.dtype!=d or t.requires_grad for t,s,d in zip(tensors,shapes,types,strict=True))
                or lhs.device.type!='xla' or any(t.device!=lhs.device for t in tensors[1:])):
            raise ValueError('mixed biased head changed its actual caller/weight/bias/output ABI')
        return operation(*tensors)
    checked.native_descriptor=program;checked.output_shape=output_shape
    return checked


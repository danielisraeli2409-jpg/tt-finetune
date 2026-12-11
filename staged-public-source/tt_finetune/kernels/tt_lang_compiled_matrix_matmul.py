"""Native 2D FP32 matrix/biased-linear primitives with explicit operand ABI.

Separate from accepted batched/3D owners. Fused bias stays inside TTNN linear;
matmul followed by external bias is a DIFFERENT numerical contract.
"""
from functools import lru_cache,wraps
import hashlib
from pathlib import Path
import torch


ttl=None
tt_lang_operation=None


def matrix_shape(lhs_shape,rhs_shape,*,transpose_b=False):
    if (type(transpose_b) is not bool or not isinstance(lhs_shape,tuple) or not isinstance(rhs_shape,tuple)
            or len(lhs_shape)!=2 or len(rhs_shape)!=2
            or any(type(v) is not int or v<=0 or v%32 for v in (*lhs_shape,*rhs_shape))):
        raise ValueError('native FP32 base needs actual two-dimensional tiled operands')
    k,n=rhs_shape[::-1] if transpose_b else rhs_shape
    if lhs_shape[1]!=k:raise ValueError('native FP32 base reduction mismatch')
    return lhs_shape[0],n


@lru_cache(maxsize=32)
def build_compiled_matrix_matmul(*,lhs_shape,rhs_shape,transpose_b=False):
    shape=matrix_shape(lhs_shape,rhs_shape,transpose_b=transpose_b)
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(1,1))
    def probe(lhs,rhs,output):
        source=ttl.make_dataflow_buffer_like(lhs,shape=(1,1))
        target=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with source.reserve() as value:
                tx=ttl.copy(lhs[0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with source.wait() as value:
                with target.reserve() as result:result.store(value)
        @ttl.datamovement()
        def write():
            with target.wait() as value:
                tx=ttl.copy(value,output[0:1,0:1]);tx.wait()
    tag=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity='compiled_fp32_matrix.'+'.'.join(map(str,(*lhs_shape,*rhs_shape,int(transpose_b))))+'.'+tag
    program=dict(operation='ttnn.matmul',operand_indices=[0,1,2],transpose_a=False,transpose_b=transpose_b,
        compute_config=dict(math_fidelity='HiFi4',fp32_dest_acc_en=True))
    @tt_lang_operation(operation_id='tt_finetune.'+identity,arg_roles=('in','in','out'),version_tag=identity)
    def operation(lhs,rhs,output):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(lhs,rhs,output)
        compiled=compiled_ttl_program(probe)
        compiled.program_sequence,compiled.internal_tensors=[program],[]
        return result
    operation.artifact_format=4
    operation.public_custom_calls=operation.physical_programs=1
    operation.source_geometry_identity=identity
    operation.safe_default=False
    @wraps(operation)
    def checked(lhs,rhs,output):
        if (any(v.dtype!=torch.float32 or tuple(v.shape)!=s for v,s in zip(
                (lhs,rhs,output),(lhs_shape,rhs_shape,shape),strict=True))
                or lhs.device.type!='xla' or any(v.device!=lhs.device for v in (rhs,output))):
            raise ValueError('native FP32 matrix changed its dtype/device/geometry ABI')
        return operation(lhs,rhs,output)
    return checked



@lru_cache(maxsize=32)
def build_compiled_matrix_linear(*,lhs_shape,rhs_shape):
    shape=matrix_shape(lhs_shape,rhs_shape,transpose_b=True)
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(1,1))
    def probe(lhs,rhs,bias,output):
        source=ttl.make_dataflow_buffer_like(lhs,shape=(1,1))
        target=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with source.reserve() as value:
                tx=ttl.copy(lhs[0:1,0:1],value);tx.wait()
        @ttl.compute()
        def compute():
            with source.wait() as value:
                with target.reserve() as result:result.store(value)
        @ttl.datamovement()
        def write():
            with target.wait() as value:
                tx=ttl.copy(value,output[0:1,0:1]);tx.wait()
    tag=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity='compiled_fp32_linear.'+'.'.join(map(str,(*lhs_shape,*rhs_shape)))+'.'+tag
    program=dict(operation='ttnn.linear',operand_indices=[0,1,2,3],transpose_a=False,transpose_b=True,bias_rank1=True,
        compute_config=dict(math_fidelity='HiFi4',math_approx_mode=True,fp32_dest_acc_en=True,
            packer_l1_acc=False,dst_full_sync_en=False))
    @tt_lang_operation(operation_id='tt_finetune.'+identity,arg_roles=('in','in','in','out'),version_tag=identity)
    def operation(lhs,rhs,bias,output):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(lhs,rhs,bias,output)
        compiled=compiled_ttl_program(probe)
        compiled.program_sequence,compiled.internal_tensors=[program],[]
        return result
    operation.artifact_format=4
    operation.public_custom_calls=operation.physical_programs=1
    operation.source_geometry_identity=identity
    operation.safe_default=False
    @wraps(operation)
    def checked(lhs,rhs,bias,output):
        if (any(v.dtype!=torch.float32 or tuple(v.shape)!=s for v,s in zip(
                (lhs,rhs,bias,output),(lhs_shape,rhs_shape,(1,shape[1]),shape),strict=True))
                or lhs.device.type!='xla' or any(v.device!=lhs.device for v in (rhs,bias,output))):
            raise ValueError('native FP32 linear changed its actual bias/dtype/device/geometry ABI')
        return operation(lhs,rhs,bias,output)
    return checked

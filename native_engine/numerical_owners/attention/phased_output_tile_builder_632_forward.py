@lru_cache(maxsize=8)
def build(plan):
    from .tt_lang_two_axis_head_parallel_phased import HeadParallelMixedForwardPlan
    from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    if type(plan) not in (MixedLoopForwardPlan, HeadParallelMixedForwardPlan, OutputTileMixedForwardPlan):raise ValueError('explicit mixed forward plan required')
    global ttl,tt_lang_operation
    if ttl is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=native_attention_core_grid(plan.program()))
    def probe(q,k,v,state,out,mx,iv):
        src=ttl.make_dataflow_buffer_like(v,shape=(1,1));dst=ttl.make_dataflow_buffer_like(out,shape=(1,1))
        ms=ttl.make_dataflow_buffer_like(mx,shape=(1,1));ins=ttl.make_dataflow_buffer_like(iv,shape=(1,1))
        @ttl.datamovement()
        def read():
            with src.reserve() as x:tx=ttl.copy(v[0:1,0:1],x);tx.wait()
        @ttl.compute()
        def compute():
            with src.wait() as x:
                with dst.reserve() as y:y.store(x)
                with ms.reserve() as y:y.store(x)
                with ins.reserve() as y:y.store(x)
        @ttl.datamovement()
        def write():
            with dst.wait() as x:tx=ttl.copy(x,out[0:1,0:1]);tx.wait()
            with ms.wait() as x:tx=ttl.copy(x,mx[0:1,0:1]);tx.wait()
            with ins.wait() as x:tx=ttl.copy(x,iv[0:1,0:1]);tx.wait()
    program=plan.program();identity=plan.identity()
    @tt_lang_operation(operation_id='tt_finetune.experimental.mixed_phased_native_loop_forward.'+identity,
        arg_roles=('in',)*4+('out',)*3,version_tag=identity)
    def operation(q,k,v,state,out,mx,iv):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(q,k,v,state,out,mx,iv)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=7;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.artifact_format=4;operation.safe_default=False
    operation.physical_programs=operation.public_custom_calls=1
    @wraps(operation)
    def checked(q,k,v,state,out,mx,iv):
        values=(q,k,v,state,out,mx,iv)
        shapes=[plan.vector_shape]*3+[(32,32),plan.vector_shape]+[plan.statistics_shape]*2
        types=[plan.qkv_dtype]*2+[torch.float32,torch.int32,torch.float32,torch.float32,torch.float32]
        if (q.device.type!='xla' or any(x.device!=q.device or x.dtype!=dtype or tuple(x.shape)!=shape or x.requires_grad
                for x,dtype,shape in zip(values,types,shapes,strict=True))):
            raise ValueError('mixed forward changed physical precision/geometry ABI')
        return operation(*values)
    return checked

@lru_cache(maxsize=16)
def build(plan):
    from .tt_lang_two_axis_head_parallel_phased import HeadParallelMixedBackwardPlan
    from .tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    if type(plan) not in (MixedLoopBackwardPlan, HeadParallelMixedBackwardPlan, OutputTileMixedBackwardPlan):raise ValueError('explicit mixed backward phase plan required')
    global ttl,tt_lang_operation
    if ttl is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    if plan.phase=='row_correction':
        @ttl.operation(grid=native_attention_core_grid(plan.program()))
        def probe(q,k,v,dy,mx,iv,state,c):
            src=ttl.make_dataflow_buffer_like(dy,shape=(1,1));dst=ttl.make_dataflow_buffer_like(c,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(dy[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,c[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,mx,iv,state,c):return invoke(q,k,v,dy,mx,iv,state,c)
    elif plan.phase=='dq':
        @ttl.operation(grid=native_attention_core_grid(plan.program()))
        def probe(q,k,v,dy,mx,iv,state,c,dq):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));dst=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,dq[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,mx,iv,state,c,dq):return invoke(q,k,v,dy,mx,iv,state,c,dq)
    else:
        @ttl.operation(grid=native_attention_core_grid(plan.program()))
        def probe(q,k,v,dy,mx,iv,state,c,dk,dv):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            a=ttl.make_dataflow_buffer_like(dk,shape=(1,1));b=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with a.reserve() as y:y.store(x)
                    with b.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with a.wait() as x:tx=ttl.copy(x,dk[0:1,0:1]);tx.wait()
                with b.wait() as x:tx=ttl.copy(x,dv[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,mx,iv,state,c,dk,dv):return invoke(q,k,v,dy,mx,iv,state,c,dk,dv)
    program=plan.program();identity=plan.identity()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.mixed_phased_native_loop_backward.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.artifact_format=4;operation.safe_default=False
    operation.physical_programs=operation.public_custom_calls=1
    @wraps(operation)
    def checked(*args):
        shapes=[plan.vector_shape]*4+[plan.statistics_shape]*2+[(32,32),plan.statistics_shape]
        types=[plan.qkv_dtype]*2+[torch.float32]*4+[torch.int32,torch.float32]
        if plan.phase_index:
            shapes+=[plan.vector_shape]*(len(plan.arg_roles)-8)
            types+=[plan.qkv_dtype]*(len(plan.arg_roles)-8)
        if (len(args)!=len(plan.arg_roles) or args[0].device.type!='xla' or any(
                x.device!=args[0].device or tuple(x.shape)!=shape or x.dtype!=dtype or x.requires_grad
                for x,shape,dtype in zip(args,shapes,types,strict=True))):
            raise ValueError('mixed backward changed physical precision/geometry/manual-adjoint ABI')
        return operation(*args)
    return checked

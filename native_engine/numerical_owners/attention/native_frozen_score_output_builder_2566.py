@lru_cache(maxsize=32)
def build_frozen_score(plan):
    if not isinstance(plan,(FrozenScoreForwardPlan,FrozenScoreBackwardPlan)):
        raise ValueError('frozen-score operation requires its actual typed physical plan')
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    core_grid=native_attention_core_grid(plan.program())
    if isinstance(plan,FrozenScoreForwardPlan):
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,bias,out,mx,iv):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));dst=ttl.make_dataflow_buffer_like(out,shape=(1,1))
            ma=ttl.make_dataflow_buffer_like(mx,shape=(1,1));ins=ttl.make_dataflow_buffer_like(iv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(ttl.math.typecast(x,torch.bfloat16))
                    with ma.reserve() as y:y.store(x)
                    with ins.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,out[0:1,0:1]);tx.wait()
                with ma.wait() as x:tx=ttl.copy(x,mx[0:1,0:1]);tx.wait()
                with ins.wait() as x:tx=ttl.copy(x,iv[0:1,0:1]);tx.wait()
        def entry(q,k,v,bias,out,mx,iv):return invoke(q,k,v,bias,out,mx,iv)
        shapes=[plan.vector_shape]*3+[bias_shape(plan),plan.vector_shape]+[plan.statistics_shape]*2
        types=[torch.float32,torch.float32,torch.bfloat16,torch.float32,torch.bfloat16,torch.float32,torch.float32]
    elif plan.phase=='row_correction':
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,dy,bias,mx,iv,c):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));dst=ttl.make_dataflow_buffer_like(c,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(x)
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,c[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,bias,mx,iv,c):return invoke(q,k,v,dy,bias,mx,iv,c)
    elif plan.phase=='dq':
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,dy,bias,mx,iv,c,dq):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));dst=ttl.make_dataflow_buffer_like(dq,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with dst.reserve() as y:y.store(ttl.math.typecast(x,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with dst.wait() as x:tx=ttl.copy(x,dq[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,bias,mx,iv,c,dq):return invoke(q,k,v,dy,bias,mx,iv,c,dq)
    else:
        @ttl.operation(grid=core_grid)
        def probe(q,k,v,dy,bias,mx,iv,c,dk,dv):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));a=ttl.make_dataflow_buffer_like(dk,shape=(1,1));b=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with a.reserve() as y:y.store(ttl.math.typecast(x,torch.bfloat16))
                    with b.reserve() as y:y.store(ttl.math.typecast(x,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with a.wait() as x:tx=ttl.copy(x,dk[0:1,0:1]);tx.wait()
                with b.wait() as x:tx=ttl.copy(x,dv[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,bias,mx,iv,c,dk,dv):return invoke(q,k,v,dy,bias,mx,iv,c,dk,dv)
    if isinstance(plan,FrozenScoreBackwardPlan):
        shapes=[plan.vector_shape]*4+[bias_shape(plan)]+[plan.statistics_shape]*3
        types=[torch.float32,torch.float32,torch.bfloat16,torch.bfloat16]+[torch.float32]*4
        if plan.phase_index:
            count=2 if plan.phase_index==2 else 1
            shapes += [plan.vector_shape]*count;types += [torch.bfloat16]*count
    signature,program=plan.identity(),plan.program()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.'+CONTRACT+'.'+signature,
        arg_roles=plan.arg_roles,version_tag=signature)(entry)
    operation.programs=[program];operation.source_geometry_identity=signature
    operation.physical_programs=operation.public_custom_calls=1;operation.artifact_format=4;operation.safe_default=False
    @wraps(operation)
    def checked(*args):
        if (len(args)!=len(plan.arg_roles) or args[0].device.type!='xla' or any(
                t.device!=args[0].device or t.dtype!=dtype or tuple(t.shape)!=shape
                for t,dtype,shape in zip(args,types,shapes,strict=True))):
            raise ValueError('frozen-score operation changed its actual mixed-precision vector/bias ABI')
        return operation(*args)
    return checked

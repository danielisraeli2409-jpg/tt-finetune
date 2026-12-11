"""Existing ordinal builders with geometry-driven physical grids only.

Real source file preserves nested TTL probe source identity.
"""

@lru_cache(maxsize=16)
def build_forward(plan):
    if type(plan) is not OrdinalMQAForwardPlan:
        raise ValueError('explicit flattened MQA forward plan required')
    _initialize_compiler()
    core_grid=native_attention_core_grid(plan.program())
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=core_grid)
    def probe(q, k, v, state, out, mx, iv):
        src = ttl.make_dataflow_buffer_like(q, shape=(1, 1))
        dst = ttl.make_dataflow_buffer_like(out, shape=(1, 1))
        maxima = ttl.make_dataflow_buffer_like(mx, shape=(1, 1))
        inverses = ttl.make_dataflow_buffer_like(iv, shape=(1, 1))

        @ttl.datamovement()
        def read():
            with src.reserve() as value:
                transaction = ttl.copy(q[0:1, 0:1], value)
                transaction.wait()

        @ttl.compute()
        def compute():
            with src.wait() as value:
                with dst.reserve() as result:
                    result.store(value)
                with maxima.reserve() as result:
                    result.store(value)
                with inverses.reserve() as result:
                    result.store(value)

        @ttl.datamovement()
        def write():
            with dst.wait() as value:
                transaction = ttl.copy(value, out[0:1, 0:1])
                transaction.wait()
            with maxima.wait() as value:
                transaction = ttl.copy(value, mx[0:1, 0:1])
                transaction.wait()
            with inverses.wait() as value:
                transaction = ttl.copy(value, iv[0:1, 0:1])
                transaction.wait()

    program = plan.program()

    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(*args)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = len(args)
        compiled.program_sequence, compiled.internal_tensors = [program], []
        return result

    def entry(q, k, v, state, out, mx, iv):
        return invoke(q, k, v, state, out, mx, iv)

    shapes = [plan.vector_shape, plan.kv_shape, plan.kv_shape, plan.seed_shape,
        plan.vector_shape, plan.statistics_shape, plan.statistics_shape]
    types = [torch.float32]*3+[torch.int32]+[torch.float32]*3
    return _register(plan, probe, entry, shapes, types, ('in',)*4+('out',)*3, invoke)

@lru_cache(maxsize=32)
def build_backward(plan):
    if type(plan) is not OrdinalMQABackwardPlan:
        raise ValueError('explicit flattened MQA backward phase required')
    _initialize_compiler()
    core_grid=native_attention_core_grid(plan.program())
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    if plan.phase == 'row_correction':
        @ttl.operation(grid=core_grid)
        def probe(q, k, v, dy, mx, iv, state, c):
            src = ttl.make_dataflow_buffer_like(q, shape=(1, 1))
            dst = ttl.make_dataflow_buffer_like(c, shape=(1, 1))

            @ttl.datamovement()
            def read():
                with src.reserve() as value:
                    transaction = ttl.copy(q[0:1, 0:1], value)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with src.wait() as value:
                    with dst.reserve() as result:
                        result.store(value)

            @ttl.datamovement()
            def write():
                with dst.wait() as value:
                    transaction = ttl.copy(value, c[0:1, 0:1])
                    transaction.wait()

        def entry(q, k, v, dy, mx, iv, state, c):
            return invoke(q, k, v, dy, mx, iv, state, c)
    elif plan.phase == 'dq':
        @ttl.operation(grid=core_grid)
        def probe(q, k, v, dy, mx, iv, state, c, dq):
            src = ttl.make_dataflow_buffer_like(q, shape=(1, 1))
            dst = ttl.make_dataflow_buffer_like(dq, shape=(1, 1))

            @ttl.datamovement()
            def read():
                with src.reserve() as value:
                    transaction = ttl.copy(q[0:1, 0:1], value)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with src.wait() as value:
                    with dst.reserve() as result:
                        result.store(value)

            @ttl.datamovement()
            def write():
                with dst.wait() as value:
                    transaction = ttl.copy(value, dq[0:1, 0:1])
                    transaction.wait()

        def entry(q, k, v, dy, mx, iv, state, c, dq):
            return invoke(q, k, v, dy, mx, iv, state, c, dq)
    else:
        @ttl.operation(grid=core_grid)
        def probe(q, k, v, dy, mx, iv, state, c, dk, dv):
            src = ttl.make_dataflow_buffer_like(q, shape=(1, 1))
            key = ttl.make_dataflow_buffer_like(dk, shape=(1, 1))
            value = ttl.make_dataflow_buffer_like(dv, shape=(1, 1))

            @ttl.datamovement()
            def read():
                with src.reserve() as tile:
                    transaction = ttl.copy(q[0:1, 0:1], tile)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with src.wait() as tile:
                    with key.reserve() as result:
                        result.store(tile)
                    with value.reserve() as result:
                        result.store(tile)

            @ttl.datamovement()
            def write():
                with key.wait() as tile:
                    transaction = ttl.copy(tile, dk[0:1, 0:1])
                    transaction.wait()
                with value.wait() as tile:
                    transaction = ttl.copy(tile, dv[0:1, 0:1])
                    transaction.wait()

        def entry(q, k, v, dy, mx, iv, state, c, dk, dv):
            return invoke(q, k, v, dy, mx, iv, state, c, dk, dv)
    program = plan.program()

    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(*args)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = len(args)
        compiled.program_sequence, compiled.internal_tensors = [program], []
        return result

    shapes = [plan.vector_shape, plan.kv_shape, plan.kv_shape, plan.vector_shape,
        plan.statistics_shape, plan.statistics_shape, plan.seed_shape, plan.statistics_shape]
    types = [torch.float32]*6+[torch.int32, torch.float32]
    if plan.phase == 'dq':
        shapes.append(plan.vector_shape)
        types.append(torch.float32)
    elif plan.phase == 'dkdv':
        shapes.extend([plan.kv_shape, plan.kv_shape])
        types.extend([torch.float32]*2)
    return _register(plan, probe, entry, shapes, types, plan.arg_roles, invoke)

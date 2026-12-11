"""Owned invocation-private guard directory; optional identical-program view.

The diagnostic ABI exposes the directory to inspect the actual DEVICE guard.
The normal ABI owns it as an internal4KiB workspace. Both use the exact same
physical kernel program, never host-derived decisions or a cached input fact.
"""
import hashlib,json
from functools import lru_cache
from pathlib import Path
from .guarded_causal_KV_prefix_4799 import GuardedCausalKVPrefix
SOURCE=Path(__file__).resolve()
ttl=None;tt_lang_operation=None

@lru_cache(maxsize=16)
def build(plan,expose_guard=False):
    assert isinstance(plan,GuardedCausalKVPrefix)
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    program=plan.program()
    if expose_guard:
        @ttl.operation(grid=plan.core_grid)
        def probe(q,k,v,dy,mx,iv,c,a,b,directory):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            da=ttl.make_dataflow_buffer_like(a,shape=(1,1));db=ttl.make_dataflow_buffer_like(b,shape=(1,1));dd=ttl.make_dataflow_buffer_like(directory,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve()as z:tx=ttl.copy(q[0:1,0:1],z);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait()as z:
                    with da.reserve()as t:t.store(z)
                    with db.reserve()as t:t.store(z)
                    with dd.reserve()as t:t.store(z)
            @ttl.datamovement()
            def write():
                with da.wait()as z:tx=ttl.copy(z,a[0:1,0:1]);tx.wait()
                with db.wait()as z:tx=ttl.copy(z,b[0:1,0:1]);tx.wait()
                with dd.wait()as z:tx=ttl.copy(z,directory[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,mx,iv,c,a,b,directory):
            _clear_ttl_compile_wrapper_cache(probe);result=probe(q,k,v,dy,mx,iv,c,a,b,directory)
            compiled=compiled_ttl_program(probe);compiled.num_tensors=10;compiled.program_sequence=[program];compiled.internal_tensors=[]
            return result
        roles=plan.arg_roles+('out',)
    else:
        @ttl.operation(grid=plan.core_grid)
        def probe(q,k,v,dy,mx,iv,c,a,b):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            da=ttl.make_dataflow_buffer_like(a,shape=(1,1));db=ttl.make_dataflow_buffer_like(b,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve()as z:tx=ttl.copy(q[0:1,0:1],z);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait()as z:
                    with da.reserve()as t:t.store(z)
                    with db.reserve()as t:t.store(z)
            @ttl.datamovement()
            def write():
                with da.wait()as z:tx=ttl.copy(z,a[0:1,0:1]);tx.wait()
                with db.wait()as z:tx=ttl.copy(z,b[0:1,0:1]);tx.wait()
        def entry(q,k,v,dy,mx,iv,c,a,b):
            _clear_ttl_compile_wrapper_cache(probe);result=probe(q,k,v,dy,mx,iv,c,a,b)
            compiled=compiled_ttl_program(probe);compiled.num_tensors=9;compiled.program_sequence=[program]
            compiled.internal_tensors=[dict(source_operand=0,memory='clone',layout='tile',shape=[32,32],data_format='Float32',initialization='empty')]
            return result
        roles=plan.arg_roles
    identity=hashlib.sha256(SOURCE.read_bytes()+plan.identity().encode()+str(expose_guard).encode()).hexdigest()
    operation=tt_lang_operation(operation_id='tt_finetune.experimental.guarded_causal_KV_prefix.'+identity,
        arg_roles=roles,version_tag=identity)(entry)
    operation.programs=[program];operation._ttl_program=probe
    operation.physical_programs=1;operation.opaque_guard_directory_bytes=4096;operation.expose_guard=expose_guard
    return operation

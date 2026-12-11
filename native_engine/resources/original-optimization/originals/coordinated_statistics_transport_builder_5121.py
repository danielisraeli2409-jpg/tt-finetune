"""Same qualified peer-cache program with an owned internal DRAM directory.

Public numerical ports remain unchanged. The compiler creates one 32x32 F32
opaque workspace per invocation; all used address words are written before
being read. No captured state, HOST initializer, or cross-program L1 lifetime.
"""
from pathlib import Path
import hashlib,json
from functools import lru_cache
from coordinated_statistics_transport_5120 import transform
SOURCE=Path(__file__).resolve()
ttl=None
tt_lang_operation=None

@lru_cache(maxsize=8)
def build(plan,kv_heads,role,available_l1_bytes,code_reserve_bytes,cache_enabled=True):
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    if role=='statistics_correction':
        @ttl.operation(grid=plan.core_grid)
        def probe(q,k,v,dy,a,b,c,d):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));sa=ttl.make_dataflow_buffer_like(a,shape=(1,1))
            sb=ttl.make_dataflow_buffer_like(b,shape=(1,1));sc=ttl.make_dataflow_buffer_like(c,shape=(1,1));sd=ttl.make_dataflow_buffer_like(d,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with sa.reserve() as z:z.store(x)
                    with sb.reserve() as z:z.store(x)
                    with sc.reserve() as z:z.store(x)
                    with sd.reserve() as z:z.store(x)
            @ttl.datamovement()
            def write():
                with sa.wait() as z:tx=ttl.copy(z,a[0:1,0:1]);tx.wait()
                with sb.wait() as z:tx=ttl.copy(z,b[0:1,0:1]);tx.wait()
                with sc.wait() as z:tx=ttl.copy(z,c[0:1,0:1]);tx.wait()
                with sd.wait() as z:tx=ttl.copy(z,d[0:1,0:1]);tx.wait()
    elif role=='dq':
        @ttl.operation(grid=plan.core_grid)
        def probe(q,k,v,dy,a,b,c,d):
            src=ttl.make_dataflow_buffer_like(q,shape=(1,1));sd=ttl.make_dataflow_buffer_like(d,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as x:tx=ttl.copy(q[0:1,0:1],x);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as x:
                    with sd.reserve() as z:z.store(x)
            @ttl.datamovement()
            def write():
                with sd.wait() as z:tx=ttl.copy(z,d[0:1,0:1]);tx.wait()
    else:raise ValueError('No qualified internal peer-cache role')
    program,proof=transform(plan.program(),plan.geometry,kv_heads,role=role,available_l1_bytes=available_l1_bytes,code_reserve_bytes=code_reserve_bytes,cache_enabled=cache_enabled)
    identity=hashlib.sha256(SOURCE.read_bytes()+json.dumps(proof,sort_keys=True).encode()+plan.identity().encode()).hexdigest()
    def entry(q,k,v,dy,a,b,c,d):
        _clear_ttl_compile_wrapper_cache(probe);result=probe(q,k,v,dy,a,b,c,d)
        compiled=compiled_ttl_program(probe);compiled.num_tensors=8;compiled.program_sequence=[program]
        compiled.internal_tensors=[dict(source_operand=0,memory='clone',layout='tile',shape=[32,32],data_format='Float32',initialization='empty')]
        return result
    op=tt_lang_operation(operation_id='tt_finetune.experimental.coordinated_statistics_transport.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)(entry)
    op.programs=[program];op._ttl_program=probe;op.physical_programs=1;op.cache_proof=proof
    return op

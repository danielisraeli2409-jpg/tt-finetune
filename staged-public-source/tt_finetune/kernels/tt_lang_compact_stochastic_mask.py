"""Compact input ABI around the original typed stochastic numerical program."""
from functools import lru_cache,wraps
import torch
from .tt_lang_two_axis_canonical_dropout import CanonicalDropoutAttentionPlan
ttl=None
tt_lang_operation=None

@lru_cache(maxsize=32)
def build_compact_stochastic_mask(plan):
    source=plan.parent
    from .tt_lang_two_axis_canonical_flattened_mqa import CanonicalFlattenedMQAAttentionPlan
    from .tt_lang_two_axis_canonical_bf16_softmax import CanonicalBF16SoftmaxAttentionPlan
    if type(source) not in (CanonicalDropoutAttentionPlan,CanonicalFlattenedMQAAttentionPlan,CanonicalBF16SoftmaxAttentionPlan):
        raise ValueError('canonical dropout requires its explicit typed program')
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program
    # Literal public signatures preserve tensor arity and mandatory in* out+.
    if source.phase == 'forward':
        @ttl.operation(grid=(1, 1))
        def probe(q,k,v,metadata,compact,out,maximum,inverse):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(out,shape=(1,1))
            second=ttl.make_dataflow_buffer_like(maximum,shape=(1,1))
            third=ttl.make_dataflow_buffer_like(inverse,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with first.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
                    with second.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
                    with third.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,out[0:1,0:1]);tx.wait()
                with second.wait() as item:
                    tx=ttl.copy(item,maximum[0:1,0:1]);tx.wait()
                with third.wait() as item:
                    tx=ttl.copy(item,inverse[0:1,0:1]);tx.wait()
    elif source.phase == 'row_correction' and type(source) is CanonicalBF16SoftmaxAttentionPlan:
        @ttl.operation(grid=(1, 1))
        def probe(q,k,v,dy,maximum,inverse,metadata,compact,correction):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(correction,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with first.reserve() as target:target.store(item)
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,correction[0:1,0:1]);tx.wait()
    elif source.phase == 'row_correction':
        @ttl.operation(grid=(1, 1))
        def probe(q,k,v,dy,maximum,inverse,metadata,compact,correction):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(correction,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with first.reserve() as target:target.store(ttl.math.typecast(item,torch.float32))
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,correction[0:1,0:1]);tx.wait()
    elif source.phase == 'dq':
        @ttl.operation(grid=(1, 1))
        def probe(q,k,v,dy,maximum,inverse,correction,metadata,compact,out):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(out,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with first.reserve() as target:target.store(item)
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,out[0:1,0:1]);tx.wait()
    else:
        @ttl.operation(grid=(1, 1))
        def probe(q,k,v,dy,maximum,inverse,correction,metadata,compact,dk,dv):
            incoming=ttl.make_dataflow_buffer_like(q,shape=(1,1))
            first=ttl.make_dataflow_buffer_like(dk,shape=(1,1))
            second=ttl.make_dataflow_buffer_like(dv,shape=(1,1))
            @ttl.datamovement()
            def read():
                with incoming.reserve() as item:
                    tx=ttl.copy(q[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with incoming.wait() as item:
                    with first.reserve() as target:target.store(item)
                    with second.reserve() as target:target.store(ttl.math.typecast(item,torch.bfloat16))
            @ttl.datamovement()
            def write():
                with first.wait() as item:
                    tx=ttl.copy(item,dk[0:1,0:1]);tx.wait()
                with second.wait() as item:
                    tx=ttl.copy(item,dv[0:1,0:1]);tx.wait()
    program, identity = plan.program(), plan.identity()
    def invoke(*args):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(*args)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=len(args);compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    if source.phase == 'forward':
        def entry(q,k,v,metadata,compact,out,maximum,inverse):return invoke(q,k,v,metadata,compact,out,maximum,inverse)
    elif source.phase == 'row_correction':
        def entry(q,k,v,dy,maximum,inverse,metadata,compact,correction):return invoke(q,k,v,dy,maximum,inverse,metadata,compact,correction)
    elif source.phase == 'dq':
        def entry(q,k,v,dy,maximum,inverse,correction,metadata,compact,dq):return invoke(q,k,v,dy,maximum,inverse,correction,metadata,compact,dq)
    else:
        def entry(q,k,v,dy,maximum,inverse,correction,metadata,compact,dk,dv):return invoke(q,k,v,dy,maximum,inverse,correction,metadata,compact,dk,dv)
    operation=tt_lang_operation(operation_id='tt_finetune.compact_stochastic_attention_mask.'+identity,
        arg_roles=plan.arg_roles,version_tag=identity)(entry)
    operation.programs=[program];operation.source_geometry_identity=identity
    operation.physical_programs=operation.public_custom_calls=1
    operation.artifact_format,operation.safe_default=4,False
    @wraps(operation)
    def checked(*args):
        correction_dtype=source.correction_dtype if type(source) is CanonicalBF16SoftmaxAttentionPlan else torch.float32
        if source.phase == 'forward':
            types=[source.qk_dtype,source.qk_dtype,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32]
            shapes=[source.vector_shape]*4+[source.statistics_shape]*2
        else:
            types=[source.qk_dtype,source.qk_dtype,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32]
            shapes=[source.vector_shape]*4+[source.statistics_shape]*2
            if source.phase != 'row_correction':types.append(correction_dtype);shapes.append(source.statistics_shape)
            types.append(correction_dtype if source.phase=='row_correction' else source.qk_dtype)
            shapes.append(source.statistics_shape if source.phase=='row_correction' else source.vector_shape)
            if source.phase == 'dkdv':types.append(torch.bfloat16);shapes.append(source.vector_shape)
        if type(source) in (CanonicalFlattenedMQAAttentionPlan,CanonicalBF16SoftmaxAttentionPlan):
            shapes[1]=shapes[2]=source.kv_shape
            if source.phase=='dkdv':shapes[-2:]=[source.kv_shape,source.kv_shape]
        insertion=source.arg_roles.index('out')-1
        types.insert(insertion,torch.int32);shapes.insert(insertion,(32,32))
        types.append(torch.float32);shapes.append(plan.context_shape)
        if (len(args)!=len(types) or args[0].device.type!='xla' or any(
                t.device!=args[0].device or t.dtype!=dtype or tuple(t.shape)!=shape or t.requires_grad
                for t,dtype,shape in zip(args,types,shapes,strict=True))):
            raise ValueError('canonical dropout changed its exact typed tensor/metadata ABI')
        inputs=source.arg_roles.count('in')
        return operation(*args[:inputs],args[-1],*args[inputs:-1])
    return checked

"""Direct aligned head split/merge using qualified raw-word tile transport.

Compose logical reshape and head/sequence permutation before physical layout
materialization. The represented geometries need only a bijection of whole
32x32 tiles: no unpack, arithmetic, intermediate padded heads or DRAM map.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import tiled_reshape_scatter_3800 as original

SOURCE=Path(__file__).resolve()
ttl=None
tt_lang_operation=None


def geometry(batch,heads,tokens,dimension,kind,direction):
    if direction not in ('split','merge') or kind not in ('BFloat16','Float32'):
        raise ValueError('ALIGNED_HEAD_TILE_TRANSPORT_KIND_OR_DIRECTION_GAP')
    if any(type(x)is not int or x<=0 for x in (batch,heads,tokens,dimension)):
        raise ValueError('POSITIVE_HEAD_TILE_GEOMETRY_REQUIRED')
    if tokens%32 or dimension%32 or batch*heads*tokens*dimension>2**32:
        raise ValueError('HEAD_TILE_TRANSPORT_REQUIRES_ALIGNED_SEQUENCE_AND_HEAD_DIMENSION_AND_U32_INDEX')
    feature=(batch*tokens,heads*dimension)
    head=(batch*heads*tokens,dimension)
    return (feature,head) if direction=='split' else (head,feature)


def destination_page(tile,batch,heads,tokens,dimension,direction):
    st,dt=tokens//32,dimension//32
    if not 0<=tile<batch*heads*st*dt:
        raise ValueError('HEAD_TILE_PAGE_OUTSIDE_DECLARED_GEOMETRY')
    d=tile%dt
    if direction=='split':
        h=tile//dt%heads;q=tile//(dt*heads)%st;b=tile//(dt*heads*st)
        return ((b*heads+h)*st+q)*dt+d
    if direction=='merge':
        q=tile//dt%st;h=tile//(dt*st)%heads;b=tile//(dt*st*heads)
        return ((b*st+q)*heads+h)*dt+d
    raise ValueError('UNKNOWN_HEAD_TILE_DIRECTION')


def program(batch,heads,tokens,dimension,kind,direction):
    a,b=geometry(batch,heads,tokens,dimension,kind,direction)
    p,old=original.program(a,b,kind)
    page=1024*(2 if kind=='BFloat16' else 4)
    mapping=('const uint32_t h=(tile/dt)%heads,q=(tile/(dt*heads))%st,b=tile/(dt*heads*st);\n'
             '        const uint32_t target=((b*heads+h)*st+q)*dt+d;'
             if direction=='split' else
             'const uint32_t q=(tile/dt)%st,h=(tile/(dt*st))%heads,b=tile/(dt*st*heads);\n'
             '        const uint32_t target=((b*st+q)*heads+h)*dt+d;')
    source=original.HEAD+r'''void kernel_main() {
    constexpr uint32_t page_bytes=@PAGE@u,tiles=@TILES@u,heads=@H@u,st=@ST@u,dt=@DT@u;
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,1>(),0>(),get_common_arg_val<uint32_t>(0),page_bytes);
    CircularBuffer ready(0);const uint32_t worker=get_absolute_logical_y()*11u+get_absolute_logical_x();
    for(uint32_t tile=worker;tile<tiles;tile+=110u) {
        ready.wait_front(1);const uint32_t source=ready.get_read_ptr(),d=tile%dt;
        @MAPPING@
        noc_async_write(source,output.get_noc_addr(target),page_bytes);
        // Real completion, not an empty-credit or assumed program boundary.
        noc_async_write_barrier();ready.pop_front(1);
    }
}
'''
    for key,value in dict(PAGE=page,TILES=batch*heads*(tokens//32)*(dimension//32),H=heads,
                          ST=tokens//32,DT=dimension//32,MAPPING=mapping).items():
        source=source.replace('@'+key+'@',str(value))
    assert '@'not in source
    p['kernels'][2]['cpp_source']=source
    assert p['kernels'][0]['cpp_source']==original.program(a,b,kind)[0]['kernels'][0]['cpp_source']
    return p,dict(contract='ALIGNED_HEAD_SPLIT_MERGE_WHOLE_TILE_PERMUTATION_V1',
                  B=batch,H=heads,S=tokens,D=dimension,kind=kind,direction=direction,
                  input_shape=list(a),output_shape=list(b),raw_word_transport=True,
                  numerical_compute=False,source_page_reads=old['source_page_reads'],
                  destination_page_writes=old['source_page_reads'],
                  total_read_bytes=old['total_read_bytes'],total_write_bytes=old['total_write_bytes'],
                  CB_bytes_per_core=old['CB_bytes_per_core'],
                  intermediate_tensor_or_private_DRAM_map=False,
                  whole_step_accuracy_memory_and_performance_acceptance=False)


@lru_cache(maxsize=32)
def build(batch,heads,tokens,dimension,kind,direction):
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    @ttl.operation(grid=(11,10))
    def probe(source,output):
        incoming=ttl.make_dataflow_buffer_like(source,shape=(1,1));outgoing=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve()as x:tx=ttl.copy(source[0:1,0:1],x);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait()as x:
                with outgoing.reserve()as y:y.store(x)
        @ttl.datamovement()
        def write():
            with outgoing.wait()as y:tx=ttl.copy(y,output[0:1,0:1]);tx.wait()
    actual,proof=program(batch,heads,tokens,dimension,kind,direction)
    tag=hashlib.sha256(SOURCE.read_bytes()+Path(original.__file__).read_bytes()+json.dumps(actual,sort_keys=True).encode()).hexdigest()
    def entry(source,output):
        _clear_ttl_compile_wrapper_cache(probe);value=probe(source,output)
        compiled=compiled_ttl_program(probe);compiled.num_tensors=2;compiled.program_sequence=[actual];compiled.internal_tensors=[]
        return value
    op=tt_lang_operation(operation_id='tt_finetune.experimental.head_tile_transport.'+tag,arg_roles=('in','out'),version_tag=tag)(entry)
    op.programs=[actual];op.proof=proof;op.physical_programs=1
    return op

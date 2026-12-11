"""BF16 whole-tile fused QKV layout transport with no floating-point arithmetic."""
from dataclasses import dataclass
from functools import lru_cache,wraps
import hashlib
import json
from pathlib import Path
import torch
from tt_finetune.runtime.dense_qkv import FusedQKVLayout

from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID
ttl=None
tt_lang_operation=None


@dataclass(frozen=True)
class QKVWordPlan:
    layout:FusedQKVLayout
    batch:int
    sequence:int

    def __post_init__(self):
        if (not isinstance(self.layout,FusedQKVLayout)
                or any(type(n) is not int or n<=0 for n in (self.batch,self.sequence))
                or self.sequence%32 or self.layout.head_dimension%32):
            raise ValueError('whole-tile QKV words require actual aligned descriptor/B/S/D')
        if self.jobs>=2**32:
            raise ValueError('QKV word transport exceeds uint32 physical tile addressing')

    @property
    def fused_shape(self):return self.batch*self.sequence,self.layout.output_width

    @property
    def head_shapes(self):
        d=self.layout.head_dimension
        return tuple((self.batch*h*self.sequence,d) for h in (
            self.layout.query_heads,self.layout.kv_heads,self.layout.kv_heads))

    @property
    def jobs(self):return self.batch*(self.sequence//32)*(self.layout.output_width//32)

    def role_tile(self,column):
        p=self.layout;dt=p.head_dimension//32
        if type(column) is not int or not 0<=column<p.output_width//32:
            raise ValueError('QKV fused tile outside actual descriptor')
        if p.ordering=='concat_qkv':
            qt,kt=p.query_heads*dt,p.kv_heads*dt
            role=0 if column<qt else 1 if column<qt+kt else 2
            within=column if role==0 else column-qt-(kt if role==2 else 0)
            return role,within//dt,within%dt
        if p.ordering=='kv_grouped_qkv':
            qpk=p.query_heads//p.kv_heads
            group,local=divmod(column,(qpk+2)*dt)
            role=0 if local<qpk*dt else 1 if local<(qpk+1)*dt else 2
            return role,group*qpk+local//dt if role==0 else group,local%dt
        qpp,kpp=p.query_heads//p.partitions,p.kv_heads//p.partitions
        part,local=divmod(column,(qpp+2*kpp)*dt)
        role=0 if local<qpp*dt else 2 if local<(qpp+kpp)*dt else 1
        within=local if role==0 else local-qpp*dt-(kpp*dt if role==1 else 0)
        return role,part*(qpp if role==0 else kpp)+within//dt,within%dt

    def head_page(self,job):
        if type(job) is not int or not 0<=job<self.jobs:raise ValueError('QKV job outside physical tiles')
        dt=self.layout.head_dimension//32;st=self.sequence//32
        row,column=divmod(job,self.layout.output_width//32);batch,sequence=divmod(row,st)
        role,head,d=self.role_tile(column)
        heads=self.layout.query_heads if role==0 else self.layout.kv_heads
        return role,((batch*heads+head)*st+sequence)*dt+d

    def _mapping(self):
        p=self.layout;dt=p.head_dimension//32;st=self.sequence//32
        return f'''constexpr uint32_t dt={dt},st={st},qh={p.query_heads},kh={p.kv_heads},parts={p.partitions};
constexpr uint32_t columns=(qh+2*kh)*dt;
const uint32_t row=job/columns,column=job%columns,batch=row/st,sequence=row%st;
uint32_t role,head,d=column%dt;
''' + ({
 'concat_qkv':'''if (column<qh*dt) {role=0;head=column/dt;}
else if (column<(qh+kh)*dt) {role=1;head=(column-qh*dt)/dt;}
else {role=2;head=(column-(qh+kh)*dt)/dt;}
''',
 'kv_grouped_qkv':'''const uint32_t qpk=qh/kh,group=column/((qpk+2)*dt),local=column%((qpk+2)*dt);
if (local<qpk*dt) {role=0;head=group*qpk+local/dt;}
else {role=local<(qpk+1)*dt?1:2;head=group;}
''',
 'partitioned_qvk':'''const uint32_t qpp=qh/parts,kpp=kh/parts,part=column/((qpp+2*kpp)*dt),local=column%((qpp+2*kpp)*dt);
if (local<qpp*dt) {role=0;head=part*qpp+local/dt;}
else if (local<(qpp+kpp)*dt) {role=2;head=part*kpp+(local-qpp*dt)/dt;}
else {role=1;head=part*kpp+(local-(qpp+kpp)*dt)/dt;}
'''}[p.ordering])+'''const uint32_t page=((batch*(role==0?qh:kh)+head)*st+sequence)*dt+d;
'''

    def program(self,phase):
        if phase not in ('split','join'):raise ValueError('QKV words need split or join')
        mapping=self._mapping();jobs_per_node=(self.jobs+BLACKHOLE_P150A_GRID[0]*BLACKHOLE_P150A_GRID[1]-1)//(BLACKHOLE_P150A_GRID[0]*BLACKHOLE_P150A_GRID[1])
        header='''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
'''
        def accessor(name,index,local):
            return f'''const auto {name}=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<{index},1>(),{local}>(),get_common_arg_val<uint32_t>({local}),2048);\n'''
        def body(kind):
            read=kind=='reader';noc=0 if read else 1
            many=(phase=='join' and read) or (phase=='split' and not read)
            declarations=''.join(accessor(name,index,local) for name,index,local in (
                [('q',0,0),('k',1,1),('v',2,2)] if phase=='join' and read else
                [('q',1,0),('k',2,1),('v',3,2)] if phase=='split' and not read else
                [('fused',0,0)] if read else [('fused',3,0)]))
            operation='async_read' if read else 'async_write'
            def transfer(name,page):
                args=f'{name},CoreLocalMem<uint32_t>(data.get_write_ptr()),2048,{{.page_id={page}}},{{}}' if read else f'CoreLocalMem<uint32_t>(data.get_read_ptr()),{name},2048,{{}},{{.page_id={page}}}'
                return f'noc.{operation}({args});'
            transfers=(f'if (role==0) {transfer("q","page")}\nelse if (role==1) {transfer("k","page")}\nelse {transfer("v","page")}' if many else transfer('fused','job'))
            return header+'void kernel_main() {\n'+f'Noc noc({noc});\n'+declarations+'''CircularBuffer data(0);
const uint32_t worker=get_absolute_logical_y()*11+get_absolute_logical_x();
'''+f'for (uint32_t job_in_worker=0;job_in_worker<{jobs_per_node}u;++job_in_worker) {{\nconst uint32_t job=worker*{jobs_per_node}u+job_in_worker;\nif (job>={self.jobs}u) continue;\n'+mapping+('data.reserve_back(1);\n' if read else 'data.wait_front(1);\n')+transfers+('\nnoc.async_read_barrier();data.push_back(1);\n' if read else '\nnoc.async_write_barrier();data.pop_front(1);\n')+'}\n}\n'
        return dict(format_version=1,num_tensors=4,num_pipe_sync_semaphores=0,
            core_range=dict(start=[0,0],end=[10,9]),cb_configs=[dict(buffer_index=0,
                data_format='BFloat16',page_size=2048,total_size=4096,num_tiles=1,block_count=2)],
            kernels=[dict(thread_type='noc',cpp_source=body('reader'),
                tensor_indices=[0] if phase=='split' else [0,1,2],kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute',cpp_source='#include "api/compute/common.h"\nvoid kernel_main() {return;}\n',
                    tensor_indices=[],kernel_config=dict(type='ComputeKernelConfig',math_fidelity='HiFi4',
                        fp32_dest_acc_en=True,math_approx_mode=False,packer_l1_acc=False)),
                dict(thread_type='noc',cpp_source=body('writer'),
                    tensor_indices=[1,2,3] if phase=='split' else [3],kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self,phase):
        return hashlib.sha256(json.dumps(dict(contract='fused_qkv_whole_tile_words_v1',
            program=self.program(phase),implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_qkv_word_operation(plan,phase):
    global ttl,tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=ttl_module,decorator
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    if phase=='split':
        @ttl.operation(grid=BLACKHOLE_P150A_GRID)
        def probe(fused,query,key,value):
            src=ttl.make_dataflow_buffer_like(fused,shape=(1,1))
            q=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            k=ttl.make_dataflow_buffer_like(key,shape=(1,1))
            v=ttl.make_dataflow_buffer_like(value,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(fused[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with q.reserve() as out:out.store(item)
                    with k.reserve() as out:out.store(item)
                    with v.reserve() as out:out.store(item)
            @ttl.datamovement()
            def write():
                with q.wait() as item:
                    tx=ttl.copy(item,query[0:1,0:1]);tx.wait()
                with k.wait() as item:
                    tx=ttl.copy(item,key[0:1,0:1]);tx.wait()
                with v.wait() as item:
                    tx=ttl.copy(item,value[0:1,0:1]);tx.wait()
        shapes=(plan.fused_shape,*plan.head_shapes);roles=('in','out','out','out')
    elif phase=='join':
        @ttl.operation(grid=BLACKHOLE_P150A_GRID)
        def probe(query,key,value,fused):
            src=ttl.make_dataflow_buffer_like(query,shape=(1,1))
            dst=ttl.make_dataflow_buffer_like(fused,shape=(1,1))
            @ttl.datamovement()
            def read():
                with src.reserve() as item:
                    tx=ttl.copy(query[0:1,0:1],item);tx.wait()
            @ttl.compute()
            def compute():
                with src.wait() as item:
                    with dst.reserve() as out:out.store(item)
            @ttl.datamovement()
            def write():
                with dst.wait() as item:
                    tx=ttl.copy(item,fused[0:1,0:1]);tx.wait()
        shapes=(*plan.head_shapes,plan.fused_shape);roles=('in','in','in','out')
    else:raise ValueError('QKV word operation phase')
    identity=plan.identity(phase);program=plan.program(phase)
    @tt_lang_operation(operation_id='tt_finetune.fused_qkv_words.'+phase+'.'+identity,
        arg_roles=roles,version_tag='fused-qkv-words-v1-'+identity)
    def operation(a,b,c,d):
        _clear_ttl_compile_wrapper_cache(probe)
        result=probe(a,b,c,d);compiled=compiled_ttl_program(probe)
        compiled.num_tensors=4;compiled.program_sequence=[program];compiled.internal_tensors=[]
        return result
    @wraps(operation)
    def checked(*values):
        if len(values)!=4 or values[0].device.type!='xla' or any(
                value.device!=values[0].device or value.dtype!=torch.bfloat16 or tuple(value.shape)!=shape
                for value,shape in zip(values,shapes,strict=True)):
            raise ValueError('QKV word transport actual BF16/device/physical shape mismatch')
        return operation(*values)
    checked.programs=[program];checked.source_geometry_identity=identity
    return checked

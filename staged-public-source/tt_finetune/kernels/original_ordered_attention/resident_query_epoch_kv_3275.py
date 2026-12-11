"""Bounded resident KV adjoints with the original query-group recurrence.

Each output row owns all query epochs in one Metal program. The original
per-epoch QK/dP/dK/dV arithmetic remains literal. Only scaled partials and their
ordered FP32 additions stay in private L1; final gradients are written once.
No two RISCs consume the same private accumulation FIFO.
"""
import copy,hashlib
from dataclasses import dataclass
from pathlib import Path
import struct
from .full_statistics_query_backward_3233 import FullStatisticsQueryBackward
from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end

def once(text,old,new):
    if text.count(old)!=1:raise ValueError('resident KV source contract changed: '+old[:90])
    return text.replace(old,new,1)

def epoch_loop(body,inner,epochs,*,before='',after='',finish=''):
    start=body.index(inner);opening=start+len(inner)-1;end=block_end(body,opening)
    return(body[:start]+before+f'for(uint32_t query_epoch=0;query_epoch<{epochs}u;++query_epoch) {{\n'+
        body[start:end]+after+'\n        }\n'+finish+body[end:])

@dataclass(frozen=True)
class ResidentQueryEpochKV(FullStatisticsQueryBackward):
    def __post_init__(self):
        super().__post_init__();g=self.geometry
        if self.phase!='dkdv'or g.query_start!=0 or g.tokens%g.query_tokens or g.query_tokens%32:
            raise ValueError('RESIDENT_KV_REQUIRES_COMPLETE_UNIFORM_QUERY_EPOCHS;KEEP_EXISTING_NATIVE_PATH')
        signatures=[]
        for start in range(0,g.tokens,g.query_tokens):
            fields=dict(vars(g));fields['query_start']=start;part=QueryChunkGeometry(**fields)
            signatures.append(tuple(part.k_phase(role)for role in('qk','pv','dp','dq','dk','dv')))
        if len(set(signatures))!=1:raise ValueError('RESIDENT_KV_MIXED_NUMERICAL_CONTEXT_NOT_QUALIFIED')
    @property
    def vector_shape(self):
        g=self.geometry;return(g.batch_size*g.heads*g.tokens,g.dimension)
    @property
    def epochs(self):return self.geometry.tokens//self.geometry.query_tokens
    def cbs(self):
        cbs=super().cbs();dt=self.geometry.dimension//32
        for row in cbs:
            if row['buffer_index']in(19,26):row.update(total_size=dt*4096,block_count=dt)
        #32..35 alternate full-D accumulation rows.36 preserves the separate
        #FP32 Multiply PACK.37/38 have one writer consumer,distinct from the
        #compute-only accumulation FIFOs;no shared local read-pointer epoch.
        for index in range(32,39):
            pages=dt if index<36 else 1
            cbs.append(dict(buffer_index=index,data_format='Float32',page_size=4096,total_size=pages*4096,num_tiles=1,block_count=pages))
        return cbs
    def program(self):
        p=super().program();g=self.geometry;qt=g.query_tokens//32;dt=g.dimension//32
        reader,compute,writer=p['kernels'];r=reader['cpp_source'];c=compute['cpp_source'];w=writer['cpp_source']
        inner=f'for (uint32_t inner=0;inner<{qt}u;++inner) {{'
        assert r.count(inner)==c.count(inner)==1
        r=once(r,f'qrow=group*{qt}u+qi,krow=group*st+ki',f'qrow=group*st+query_epoch*{qt}u+qi,krow=group*st+ki')
        r=once(r,'row=(qi+0u)*32+',f'row=(qi+query_epoch*{qt}u)*32+')
        # The corner classifier and literal diagonal fill need the SAME
        # absolute position. A fixed q0 silently keeps later epochs blocked.
        r=once(r,'q0=0u+qi*32u,k0=ki*32u',f'q0=(query_epoch*{qt}u+qi)*32u,k0=ki*32u')
        assert r.count('{.page_id=group*st+0u+qi}')==3
        r=r.replace('{.page_id=group*st+0u+qi}',f'{{.page_id=group*st+query_epoch*{qt}u+qi}}')
        reader['cpp_source']=epoch_loop(r,inner,self.epochs)
        bits=struct.unpack('<I',struct.pack('<f',g.score_scale))[0]
        helpers=f'''
namespace {{
// Positive-zero initial state is the literal SDK181 FullOp. Both first
// partials therefore use an Add,including its signed-zero result.
void resident_kv_initial_state() {{
    for(uint32_t d=0;d<{dt}u;++d) {{
        compute_kernel_hw_startup(0,32);tile_regs_acquire();fill_tile_init();fill_tile(0,0.f);
        tile_regs_commit();cb_reserve_back(32,1);cb_reserve_back(34,1);tile_regs_wait();
        pack_reconfig_data_format(32);pack_tile(0,32);
        pack_reconfig_data_format(34);pack_tile(0,34);
        tile_regs_release();cb_push_back(32,1);cb_push_back(34,1);
    }}
}}
template<uint32_t previous_k,uint32_t next_k,uint32_t previous_v,uint32_t next_v>
void resident_kv_update() {{
    cb_wait_front(19,{dt}u);cb_wait_front(26,{dt}u);
    cb_wait_front(previous_k,{dt}u);cb_wait_front(previous_v,{dt}u);
    for(uint32_t d=0;d<{dt}u;++d) {{
        // Literal SDK Multiply -> separate FP32 PACK -> ordered Add.
        compute_kernel_hw_startup(19,36);copy_tile_to_dst_init_short(19);
        tile_regs_acquire();copy_tile(19,d,0);
        binop_with_scalar_tile_init();{{volatile int32_t scalar=0x{bits:08x}u;mul_unary_tile(0,scalar);}}
        tile_regs_commit();cb_reserve_back(36,1);tile_regs_wait();
        pack_reconfig_data_format(36);pack_tile(0,36);
        tile_regs_release();cb_push_back(36,1);
        cb_wait_front(36,1);compute_kernel_hw_startup(previous_k,next_k);
        copy_tile_to_dst_init_short(previous_k);tile_regs_acquire();copy_tile(previous_k,d,0);
        copy_tile_to_dst_init_short_with_dt(previous_k,36);copy_tile(36,0,1);
        add_binary_tile_init();add_binary_tile(0,1,0);
        tile_regs_commit();cb_reserve_back(next_k,1);tile_regs_wait();
        pack_reconfig_data_format(next_k);pack_tile(0,next_k);
        tile_regs_release();cb_push_back(next_k,1);cb_pop_front(36,1);
        compute_kernel_hw_startup(previous_v,next_v);
        copy_tile_to_dst_init_short(previous_v);tile_regs_acquire();copy_tile(previous_v,d,0);
        copy_tile_to_dst_init_short_with_dt(previous_v,26);copy_tile(26,d,1);
        add_binary_tile_init();add_binary_tile(0,1,0);
        tile_regs_commit();cb_reserve_back(next_v,1);tile_regs_wait();
        pack_reconfig_data_format(next_v);pack_tile(0,next_v);
        tile_regs_release();cb_push_back(next_v,1);
    }}
    cb_pop_front(19,{dt}u);cb_pop_front(26,{dt}u);
    cb_pop_front(previous_k,{dt}u);cb_pop_front(previous_v,{dt}u);
}}
template<uint32_t final_k,uint32_t final_v>
void resident_kv_publish() {{
    cb_wait_front(final_k,{dt}u);cb_wait_front(final_v,{dt}u);
    for(uint32_t d=0;d<{dt}u;++d) {{
        compute_kernel_hw_startup(final_k,37);copy_tile_to_dst_init_short(final_k);
        tile_regs_acquire();copy_tile(final_k,d,0);tile_regs_commit();cb_reserve_back(37,1);tile_regs_wait();
        pack_reconfig_data_format(37);pack_tile(0,37);tile_regs_release();cb_push_back(37,1);
        compute_kernel_hw_startup(final_v,38);copy_tile_to_dst_init_short(final_v);
        tile_regs_acquire();copy_tile(final_v,d,0);tile_regs_commit();cb_reserve_back(38,1);tile_regs_wait();
        pack_reconfig_data_format(38);pack_tile(0,38);tile_regs_release();cb_push_back(38,1);
    }}
    cb_pop_front(final_k,{dt}u);cb_pop_front(final_v,{dt}u);
}}
}} //namespace
'''
        c=once(c,'void kernel_main() {',helpers+'\nvoid kernel_main() {')
        finish=f'resident_kv_publish<{32+self.epochs%2},{34+self.epochs%2}>();\n'
        c=epoch_loop(c,inner,self.epochs,before='resident_kv_initial_state();\n',
            after='\n            if(query_epoch%2)resident_kv_update<33,32,35,34>();\n            else resident_kv_update<32,33,34,35>();',finish=finish)
        compute['cpp_source']=c
        modes=compute['kernel_config']['unpack_to_dest_modes'];assert len(modes)==32
        modes[19]=modes[26]='Fp32';modes.extend(['Fp32']*7)
        w=once(w,'CircularBuffer first(19);','CircularBuffer first(37);')
        w=once(w,'CircularBuffer second(26);','CircularBuffer second(38);');writer['cpp_source']=w
        assert len(p['cb_configs'])==39 and max(x['buffer_index']for x in p['cb_configs'])<64
        assert all('get_tensor_accessor_args_cta_offset<'not in k['cpp_source']or ',39>()'in k['cpp_source']for k in p['kernels'])
        return p
    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()+
            'ORIGINAL_ZERO_ADD_QUERY_EPOCH_RECURRENCE_V1').encode()).hexdigest()

"""Bounded-data, device-guarded omission of fully masked leading KV epochs.

All four F32 vector inputs and the consumed first column of each of the
three statistics inputs must pass a conservative magnitude check, and the
consumed inverse-statistic column must be nonnegative. A per-invocation collective propagates
any failed check to every core. Failure selects the literal old computation.

For a wholly future key block, the guarded finite probability is +0. The
private dK/dV partials are replaced by +0, but EVERY original query-epoch scale,
FP32 PACK and Add remains, including the initial positive-zero addition and
the original alternating accumulation banks. No later/nonzero epoch is pruned.
"""
import copy,hashlib,json,math,re
from pathlib import Path
from resident_two_key_query_packet_4091 import TwoKeyQueryPacketKV
from peer_L1_explicit_source_3391 import MAP,program as peer_program
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end

SOURCE=Path(__file__).resolve()
BOUND_BITS=0x47800000  # 2**16; a fast-path precondition, not a test tolerance.

def program(plan):
    g=plan.geometry
    if not g.causal or g.mask_fill!=float('-inf')or g.dimension>2**32:
        raise ValueError('GUARDED_KV_PREFIX_REQUIRES_EXISTING_CAUSAL_BOOLEAN_NEG_INF_OWNER_AND_BOUNDED_DOT_LENGTH')
    original=TwoKeyQueryPacketKV(g,plan.phase).program();p=copy.deepcopy(original)
    assert p['num_tensors']==9 and len(p['cb_configs'])==39
    width,height=(v+1 for v in p['core_range']['end']);workers=width*height
    assert p['core_range']['start']==[0,0]and width<=11 and height<=10
    st,dt,nt=g.tokens//32,g.dimension//32,g.query_tokens//32;blocks=(st+1)//2
    rowpages=g.batch_size*g.heads*st;vectorpages=rowpages*dt
    for index in (39,40):
        cb=dict(p['cb_configs'][0],buffer_index=index,data_format='Float32',page_size=4096,
                total_size=4096,num_tiles=1,block_count=1)
        p['cb_configs'].append(cb)
    p.update(format_version=2,num_tensors=10,num_pipe_sync_semaphores=4)
    p['semaphores']=[dict(id=i,core_type='worker',core_range=copy.deepcopy(p['core_range']),initial_value=0)for i in range(4)]
    for kernel in p['kernels']:
        kernel['core_range']=copy.deepcopy(p['core_range'])
        kernel['cpp_source']=re.sub(r'(get_tensor_accessor_args_cta_offset<\s*\d+,\s*)39(>)',lambda m:m[1]+'41'+m[2],kernel['cpp_source'])
    config=p['kernels'][1]['kernel_config'];old_modes=list(config['unpack_to_dest_modes'])
    assert len(old_modes)==39;config['unpack_to_dest_modes']=old_modes+['Default','Default']
    reader=p['kernels'][0];common=len(reader['tensor_indices']);assert 9 not in reader['tensor_indices'];reader['tensor_indices'].append(9)
    source=peer_program()['kernels'][0]['cpp_source']
    helper=source[source.index('constexpr uint32_t kWorkers'):source.index('void kernel_main()')]
    helper=helper.replace('kWorkers=110','kWorkers='+str(workers)).replace('*11u','*'+str(width)+'u')
    nodes=[v for v in json.loads(MAP.read_text())['workers']if v['logical'][0]<width and v['logical'][1]<height]
    assert len(nodes)==workers
    for axis,n in (('X',0),('Y',1)):
        helper=re.sub(rf'(constexpr uint8_t k{axis}\[kWorkers\]=)\{{[^}}]*\}};',lambda m:m[1]+'{'+','.join(str(v['NoC0'][n])for v in nodes)+'};',helper)
    guard=r'''
namespace causal_kv_prefix_guard {
@HELPER@
template<class Tensor>
bool bounded_port(const Tensor& source,uint32_t pages,uint32_t address,bool nonnegative,bool column_only) {
    const uint32_t worker=get_absolute_logical_y()*@WIDTH@u+get_absolute_logical_x();
    const volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    Noc noc(0);
    for(uint32_t page=worker;page<pages;page+=kWorkers){
        noc.async_read(source,CoreLocalMem<uint32_t>(address),4096,{.page_id=page},{});noc.async_read_barrier();
        for(uint32_t i=0;i<1024u;++i){
            const bool consumed_column=(i%16u==0u)&&((i/256u)%2u==0u);
            if(column_only&&!consumed_column)continue;
            const uint32_t bits=words[i];
            if((bits&0x7fffffffu)>0x47800000u||(nonnegative&&consumed_column&&(bits&0x80000000u)))return false;
        }
    }
    return true;
}
} // namespace causal_kv_prefix_guard
'''.replace('@HELPER@',helper).replace('@WIDTH@',str(width))
    r=reader['cpp_source'];lines=r.splitlines();last=max(i for i,s in enumerate(lines)if s.startswith('#include'))
    r='\n'.join(lines[:last+1])+'\n'+guard+'\n'+'\n'.join(lines[last+1:])+'\n'
    marker='    uint32_t mask_kind[';at=r.index(marker)
    prelude=f'''
    CircularBuffer guard_scratch(39),guard_control(40);
    guard_scratch.reserve_back(1);guard_control.reserve_back(1);
    const uint32_t guard_address=guard_scratch.get_write_ptr();
    uint32_t failed_ports=0u;
'''
    for port,name in enumerate(('query','key','value','gradient','maxima','inverses','corrections')):
        pages=vectorpages if port<4 else rowpages
        prelude+=f'    if(!causal_kv_prefix_guard::bounded_port({name},{pages}u,guard_address,{"true"if port==5 else"false"},{"true"if port>=4 else"false"}))failed_ports|={1<<port}u;\n'
    scale_ok=math.isfinite(g.score_scale)and 0<g.score_scale<=2**16
    prelude+=f'''
    if(!{'true'if scale_ok else'false'})failed_ports|=128u;
    const uint32_t guard_worker=get_absolute_logical_y()*{width}u+get_absolute_logical_x();
    const auto guard_directory=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<9,41>(),{common}>(),get_common_arg_val<uint32_t>({common}),4096);
    volatile tt_l1_ptr uint32_t* flags=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(guard_address);
    flags[0]=failed_ports?0u:0x3f800000u;
    flags[1]=0x3f800000u|((failed_ports&127u)<<16);
    flags[2]=0x3f800000u|((guard_worker&127u)<<16);flags[3]=0x3f800000u;
    noc.async_write(CoreLocalMem<uint32_t>(guard_address),guard_directory,16,{{}},{{.page_id=0,.offset_bytes=guard_worker*16u}});
    noc.async_write_barrier();causal_kv_prefix_guard::arrive_wait(0,1);
    noc.async_read(guard_directory,CoreLocalMem<uint32_t>(guard_address),4096,{{.page_id=0}},{{}});noc.async_read_barrier();
    bool guard_allowed=true;
    for(uint32_t w=0;w<{workers}u;++w)guard_allowed=guard_allowed&&(flags[w*4u]==0x3f800000u);
    // Every directory read completes before any compute core receives its
    // decision. Internal workspace stays owned until program completion.
    causal_kv_prefix_guard::arrive_wait(2,3);
    volatile tt_l1_ptr uint32_t* decision=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(guard_control.get_write_ptr());
    decision[0]=guard_allowed?0x3f800000u:0u;guard_control.push_back(1);
'''
    r=r[:at]+prelude+r[at:]
    loop=f'        for(uint32_t query_epoch=0;query_epoch<{plan.epochs}u;++query_epoch){{'
    assert r.count(loop)==1;r=r.replace(loop,loop+f'\n            if(guard_allowed&&(query_epoch+1u)*{nt}u<=key_base)continue;')
    reader['cpp_source']=r
    c=p['kernels'][1]['cpp_source'];main='void kernel_main() {';at=c.index(main)
    zeros=f'''
void guarded_kv_zero_prefix_partials() {{
    // The original update below still performs Multiply, FP32 PACK and Add.
    compute_kernel_hw_startup(18,19);fill_tile_init();tile_regs_acquire();fill_tile(0,0.f);
    tile_regs_commit();cb_reserve_back(19,{2*dt}u);cb_reserve_back(26,{2*dt}u);tile_regs_wait();
    pack_reconfig_data_format(19);for(uint32_t d=0;d<{2*dt}u;++d)pack_tile(0,19);
    pack_reconfig_data_format(26);for(uint32_t d=0;d<{2*dt}u;++d)pack_tile(0,26);
    tile_regs_release();cb_push_back(19,{2*dt}u);cb_push_back(26,{2*dt}u);
}}
'''
    c=c[:at]+zeros+c[at:]
    marker='    cb_wait_front(18,1);';assert c.count(marker)==1
    c=c.replace(marker,marker+'''
    cb_wait_front(40,1);const uint32_t guard_address=get_tile_address(40,0);
    const bool guard_allowed=(*reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(guard_address)==0x3f800000u);
''')
    epoch=c.index(loop);begin=c.index('            for(uint32_t packet=',epoch);end=block_end(c,c.index('{',begin))
    active=c[begin:end]
    keybase=f'(attention_output_job%{blocks}u)*2u'
    c=c[:begin]+f'            if(guard_allowed&&(query_epoch+1u)*{nt}u<={keybase}){{guarded_kv_zero_prefix_partials();}}else{{\n'+active+'\n            }'+c[end:]
    marker='    cb_pop_front(18,1);';assert c.count(marker)==1
    c=c.replace(marker,'    cb_pop_front(40,1);\n'+marker)
    p['kernels'][1]['cpp_source']=c
    assert len(p['cb_configs'])==41 and max(v['buffer_index']for v in p['cb_configs'])==40
    return p,dict(contract='BOUNDED_FINITE_GUARDED_CAUSAL_KV_ZERO_PREFIX_V3_CONSUMED_STATISTIC_COLUMNS',bound=2**16,
        inverse_consumed_first_column_nonnegative=True,all_seven_ports_consumed_values_checked_per_invocation=True,statistics_padding_not_a_math_operand=True,
        any_failed_check_selects_complete_original_math_on_every_core=True,
        source_prefix_predicate='(query_epoch+1)*query_tiles<=first_key_tile',
        original_positive_zero_initialization_and_every_epoch_scale_FP32_PACK_Add_and_banks_retained=True,
        active_epoch_arithmetic_and_order_unchanged=True,
        extra_per_core_CB_bytes=8192,private_DRAM_directory_bytes=4096,
        no_quadratic_or_sequence_sized_scratch=True,component_and_full_step_acceptance=False)

class GuardedCausalKVPrefix(TwoKeyQueryPacketKV):
    def program(self):return program(self)[0]
    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(SOURCE.read_bytes()).hexdigest()).encode()).hexdigest()

"""Experimental per-core two-key/two-query KV schedule.

Reuse both MMA operands without peer transport. Each key keeps its own FIFO
partial gradients and original query128 recurrence. All contractions retain
the geometry-qualified partial PACK phases. No external workspace is added.
"""
import copy,hashlib,re
from pathlib import Path
from .resident_query_epoch_kv_3275 import ResidentQueryEpochKV,once
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
SOURCE=Path(__file__).resolve()

class TwoKeyQueryPacketKV(ResidentQueryEpochKV):
    def program(self):
        old=super().program();p=copy.deepcopy(old);g=self.geometry
        st,dt,nt=g.tokens//32,g.dimension//32,g.query_tokens//32
        kt=2;qp=min(2,nt);points=kt*qp;blocks=(st+kt-1)//kt
        if self.phase!='dkdv'or self.row_capacity!=dt or nt%qp or points>4:
            raise ValueError('TWO_KEY_PACKET_REQUIRES_EXACT_ROW_STORAGE_AND_FOUR_DEST_TILES')
        qkp,dpp=g.k_phase('qk'),g.k_phase('dp')
        if dt%qkp or dt%dpp:raise ValueError('UNREPRESENTED_PARTIAL_PACK_PHASE')
        cfg=p['kernels'][1]['kernel_config'];assert cfg['fp32_dest_acc_en']and not cfg['dst_full_sync_en']
        selected={0:qp*dt,1:kt*dt,2:qp*dt,14:kt*dt,3:points,24:points,15:points,
            5:points,23:points,11:points,25:points,6 if st%2 else 7:points}
        for i in (16,17,19,26,28,29,32,33,34,35):selected[i]=kt*dt
        for cb in p['cb_configs']:
            index=cb['buffer_index']
            if index not in selected:continue
            assert cb['data_format']=='Float32'and cb['page_size']==4096
            pages=selected[index];cb.update(total_size=pages*4096,num_tiles=1,block_count=pages)
        workers=(p['core_range']['end'][0]+1)*(p['core_range']['end'][1]+1)
        replacements={'@KT@':str(kt),'@QP@':str(qp),'@POINTS@':str(points),'@NT@':str(nt),
            '@BLOCKS@':str(blocks),'@JOBS@':str(g.batch_size*g.heads*blocks),'@WORKERS@':str(workers),
            '@EPOCHS@':str(self.epochs),'@DK_PHASE@':str(g.k_phase('dk')),'@DV_PHASE@':str(g.k_phase('dv'))}
        def expand(s):
            for a,b in replacements.items():s=s.replace(a,b)
            return s
        r=old['kernels'][0]['cpp_source'];marker='    uint32_t previous_mask_kind=3u,';assert r.count(marker)==1
        header=r[:r.index(marker)]
        a=r.index('                mask.reserve_back(1);');b=r.index('                retained_mask.push_back(1);',a)+len('                retained_mask.push_back(1);')
        assert r[b:].startswith('\n#endif');b+=len('\n#endif');mask=r[a:b]
        mask=once(mask,'const bool full=','const bool full=(ki<st)&&')
        mask=once(mask,'const bool blocked=','const bool blocked=(ki>=st)||')
        mask='''                uint32_t previous_mask_kind=mask_kind[point];
                uint32_t previous_mask_address=mask_address_cache[point];
                uint32_t previous_second_address=second_address_cache[point];
'''+mask+'''
                mask_kind[point]=previous_mask_kind;
                mask_address_cache[point]=previous_mask_address;
                second_address_cache[point]=previous_second_address;
'''
        reader=r'''
    uint32_t mask_kind[@POINTS@]={@KINDS@};
    uint32_t mask_address_cache[@POINTS@]={0u},second_address_cache[@POINTS@]={0u};
    uint32_t previous_key_base=0xffffffffu,previous_key_address=0u,previous_value_address=0u;
    for(uint32_t attention_output_job=attention_output_tile_worker;attention_output_job<@JOBS@u;attention_output_job+=@WORKERS@u){
        const uint32_t group=attention_output_job/@BLOCKS@u,outer=attention_output_job%@BLOCKS@u;
        const uint32_t key_base=outer*@KT@u;
        for(uint32_t query_epoch=0;query_epoch<@EPOCHS@u;++query_epoch){
            for(uint32_t packet=0;packet<@NT@u/@QP@u;++packet){
                q.reserve_back(@QP@u*capacity);dy.reserve_back(@QP@u*capacity);
                k.reserve_back(@KT@u*capacity);v.reserve_back(@KT@u*capacity);
                const uint32_t kaddr=k.get_write_ptr(),vaddr=v.get_write_ptr();
                const bool reuse_key=previous_key_base==group*st+key_base&&previous_key_address==kaddr&&previous_value_address==vaddr;
                for(uint32_t d=0;d<dt;++d){
                    for(uint32_t key_lane=0;key_lane<@KT@u;++key_lane){
                        const uint32_t ki=key_base+key_lane,offset=(d*@KT@u+key_lane)*4096u;
                        if(!reuse_key){
                            if(ki<st){
                                noc.async_read(key,CoreLocalMem<uint32_t>(kaddr+offset),4096,{.page_id=(group*st+ki)*dt+d},{});
                                noc.async_read(value,CoreLocalMem<uint32_t>(vaddr+offset),4096,{.page_id=(group*st+ki)*dt+d},{});
                            }else{
                                volatile tt_l1_ptr uint32_t* pk=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kaddr+offset);
                                volatile tt_l1_ptr uint32_t* pv=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vaddr+offset);
                                for(uint32_t word=0;word<1024;++word){pk[word]=0u;pv[word]=0u;}
                            }
                        }
                    }
                }
                for(uint32_t qi=0;qi<@QP@u;++qi){
                    const uint32_t qrow=group*st+query_epoch*@NT@u+packet*@QP@u+qi;
                    for(uint32_t d=0;d<dt;++d){
                        noc.async_read(query,CoreLocalMem<uint32_t>(q.get_write_ptr()+(qi*dt+d)*4096),4096,{.page_id=qrow*dt+d},{});
                        noc.async_read(gradient,CoreLocalMem<uint32_t>(dy.get_write_ptr()+(qi*dt+d)*4096),4096,{.page_id=qrow*dt+d},{});
                    }
                }
                noc.async_read_barrier();q.push_back(@QP@u*capacity);dy.push_back(@QP@u*capacity);k.push_back(@KT@u*capacity);v.push_back(@KT@u*capacity);
                previous_key_base=group*st+key_base;previous_key_address=kaddr;previous_value_address=vaddr;
                for(uint32_t query_lane=0;query_lane<@QP@u;++query_lane){
                    for(uint32_t key_lane=0;key_lane<@KT@u;++key_lane){
                        const uint32_t qi=packet*@QP@u+query_lane,ki=key_base+key_lane;
                        const uint32_t point=query_lane*@KT@u+key_lane,qrow=group*st+query_epoch*@NT@u+qi;
                        maximum.reserve_back(1);inverse.reserve_back(1);correction.reserve_back(1);
                        noc.async_read(maxima,CoreLocalMem<uint32_t>(maximum.get_write_ptr()),4096,{.page_id=qrow},{});
                        noc.async_read(inverses,CoreLocalMem<uint32_t>(inverse.get_write_ptr()),4096,{.page_id=qrow},{});
                        noc.async_read(corrections,CoreLocalMem<uint32_t>(correction.get_write_ptr()),4096,{.page_id=qrow},{});
                        noc.async_read_barrier();maximum.push_back(1);inverse.push_back(1);correction.push_back(1);
@MASK@
                    }
                }
            }
        }
    }
}
'''
        reader=reader.replace('@KINDS@',','.join(['3u']*points)).replace('@MASK@',mask)
        p['kernels'][0]['cpp_source']=header+expand(reader)
        c=old['kernels'][1]['cpp_source']
        a=c.index('void score_tile() {');b=c.index('    // SFPU bit selection',a)
        c=c[:a]+'void score_tile() {\n'+c[b:]
        a=c.index('void probability_gradient() {');b=block_end(c,c.index('{',a))
        c=c[:a]+'void probability_gradient() { /* precomputed with original DP partial PACKs */ }'+c[b:]
        # Grow per-key rings. These helpers retain their literal per-element
        # arithmetic/PACKs; only the number of independent key rows changes.
        a=c.index('void resident_kv_initial_state()');end=c.index('void kernel_main() {',a)
        recurrence=c[a:end]
        recurrence=re.sub(rf'(?<![0-9A-Za-z_]){dt}u\b',f'{kt*dt}u',recurrence)
        c=c[:a]+recurrence+c[end:]
        helper=r'''
namespace {
template<uint32_t lhs,uint32_t rhs,uint32_t terminal,uint32_t phase_tiles>
void two_axis_score_mma(){
    cb_wait_front(lhs,@QP@u*capacity);cb_wait_front(rhs,@KT@u*capacity);
    compute_kernel_hw_startup<SrcOrder::Reverse>(lhs,rhs,terminal);
    for(uint32_t phase=0;phase<dt/phase_tiles;++phase){
        matmul_block_init(lhs,rhs,1,@KT@u,@QP@u,dt);tile_regs_acquire();
        if(phase){
            copy_tile_to_dst_init_short_with_dt(rhs,15);cb_wait_front(15,@POINTS@u);
            copy_block_matmul_partials(15,0,0,@POINTS@u);cb_pop_front(15,@POINTS@u);reconfig_data_format_srca(15,rhs);
        }
        matmul_block_init(lhs,rhs,1,@KT@u,@QP@u,dt);
        for(uint32_t j=0;j<phase_tiles;++j){
            const uint32_t d=phase*phase_tiles+j;
            matmul_block(lhs,rhs,d,d*@KT@u,0,1,@KT@u,@QP@u,dt);
        }
        const uint32_t target=(phase+1==dt/phase_tiles)?terminal:15;
        tile_regs_commit();cb_reserve_back(target,@POINTS@u);tile_regs_wait();
        pack_reconfig_data_format(target);for(uint32_t point=0;point<@POINTS@u;++point)pack_tile(point,target);
        tile_regs_release();cb_push_back(target,@POINTS@u);
    }
    cb_pop_front(rhs,@KT@u*capacity);
}
} //namespace
'''
        helper=expand(helper).replace('@QK_PHASE@',str(qkp)).replace('@DP_PHASE@',str(dpp))
        main=r'''void kernel_main() {
    const uint32_t attention_output_tile_worker=get_absolute_logical_y()*@WIDTH@u+get_absolute_logical_x();
    cb_wait_front(18,1);
    for(uint32_t attention_output_job=attention_output_tile_worker;attention_output_job<@JOBS@u;attention_output_job+=@WORKERS@u){
        resident_kv_initial_state();
        for(uint32_t query_epoch=0;query_epoch<@EPOCHS@u;++query_epoch){
            for(uint32_t packet=0;packet<@NT@u/@QP@u;++packet){
                two_axis_score_mma<0,1,3,@QK_PHASE@u>();
                two_axis_score_mma<2,14,24,@DP_PHASE@u>();
                for(uint32_t query_lane=0;query_lane<@QP@u;++query_lane){
                    const uint32_t inner=packet*@QP@u+query_lane;
                    for(uint32_t key_lane=0;key_lane<@KT@u;++key_lane){
                        score_tile();exponential_tile();backward_probability();probability_gradient();
                        score_gradient();cb_wait_front(13,1);
                        transpose_one<13,31>();cb_pop_front(13,1);
                        cb_wait_front(31,1);cb_wait_front(27,1);transpose_one<27,30>();cb_wait_front(30,1);
                        for(uint32_t d=0;d<dt;++d){
                            gradient_mma<30,0,16,17,19,@DK_PHASE@,false>(0,query_lane*dt+d,inner);
                            gradient_mma<31,2,28,29,26,@DV_PHASE@,false>(0,query_lane*dt+d,inner);
                        }
                        cb_pop_front(30,1);cb_pop_front(31,1);cb_pop_front(27,1);cb_pop_front(25,1);
                        cb_pop_front(maximum_cb,1);cb_pop_front(11,1);
                    }
                }
                cb_pop_front(2,@QP@u*capacity);cb_pop_front(0,@QP@u*capacity);
            }
            if(query_epoch%2)resident_kv_update<33,32,35,34>();
            else resident_kv_update<32,33,34,35>();
        }
        resident_kv_publish<@FINAL_K@,@FINAL_V@>();
    }
    cb_pop_front(18,1);
}
'''
        main=expand(main).replace('@WIDTH@',str(p['core_range']['end'][0]+1)).replace('@QK_PHASE@',str(qkp)).replace('@DP_PHASE@',str(dpp))
        main=main.replace('@FINAL_K@',str(32+self.epochs%2)).replace('@FINAL_V@',str(34+self.epochs%2))
        c=c[:c.index('void kernel_main() {')]+helper+main;p['kernels'][1]['cpp_source']=c
        w=old['kernels'][2]['cpp_source'];a=w.index('void kernel_main() {')
        writer=r'''void kernel_main() {
    const uint32_t attention_output_tile_worker=get_absolute_logical_y()*@WIDTH@u+get_absolute_logical_x();
    Noc noc(1);CircularBuffer first(37),second(38);
    const auto target=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<7,39>(),0>(),get_common_arg_val<uint32_t>(0),4096);
    const auto dv=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<8,39>(),1>(),get_common_arg_val<uint32_t>(1),4096);
    for(uint32_t attention_output_job=attention_output_tile_worker;attention_output_job<@JOBS@u;attention_output_job+=@WORKERS@u){
        const uint32_t group=attention_output_job/@BLOCKS@u,base=(attention_output_job%@BLOCKS@u)*@KT@u;
        for(uint32_t key_lane=0;key_lane<@KT@u;++key_lane){
            for(uint32_t d=0;d<@DT@u;++d){
                const uint32_t tile=(group*@ST@u+base+key_lane)*@DT@u+d;
                first.wait_front(1);second.wait_front(1);
                if(base+key_lane<@ST@u){
                    noc.async_write(CoreLocalMem<uint32_t>(first.get_read_ptr()),target,4096,{},{.page_id=tile});
                    noc.async_write(CoreLocalMem<uint32_t>(second.get_read_ptr()),dv,4096,{},{.page_id=tile});
                    noc.async_write_barrier();
                }
                first.pop_front(1);second.pop_front(1);
            }
        }
    }
}
'''
        p['kernels'][2]['cpp_source']=w[:a]+expand(writer).replace('@WIDTH@',str(p['core_range']['end'][0]+1)).replace('@DT@',str(dt)).replace('@ST@',str(st))
        assert not any(re.search(r'@[A-Z_]+@',k['cpp_source'])for k in p['kernels'])
        assert p['num_tensors']==9 and p['num_pipe_sync_semaphores']==0 and len(p['cb_configs'])==39
        assert p['kernels'][1]['kernel_config']==old['kernels'][1]['kernel_config']
        return p

    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(SOURCE.read_bytes()).hexdigest()).encode()).hexdigest()

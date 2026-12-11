"""Bounded query packets sharing K/V across independent score/dP rows.

Experimental current-owner schedule, not a production implementation. Retain
every geometry-qualified per-output contraction phase and FP32 partial PACK.
After packet QK/dP, the original one-row softmax VJP, gradient matmuls and
query128 recurrence run literally. No new peer ownership or DRAM scratch.
"""
import copy,hashlib
from pathlib import Path
from .resident_query_epoch_kv_3275 import ResidentQueryEpochKV
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
SOURCE=Path(__file__).resolve()

class QualifiedPhaseQueryPacketKV(ResidentQueryEpochKV):
    def program(self):
        old=super().program();p=copy.deepcopy(old);g=self.geometry;nt=g.query_tokens//32;dt=g.dimension//32
        qk_phase,dp_phase=(g.k_phase(role)for role in ('qk','dp'))
        if self.phase!='dkdv' or not 1<=nt<=4 or not 1<=dt<=4 or dt%qk_phase or dt%dp_phase:
            raise ValueError('QUERY_PACKET_REQUIRES_BOUNDED_DEST_ROWS_AND_QUALIFIED_QK_DP_PHASES')
        cfg=p['kernels'][1]['kernel_config'];assert cfg['fp32_dest_acc_en']and not cfg['dst_full_sync_en']
        # Exactly one bounded packet, not sequence-sized score storage.
        selected={0:nt*dt,2:nt*dt,3:nt,15:nt,24:nt,5:nt,23:nt,6 if(g.tokens//32)%2 else 7:nt,11:nt,25:nt}
        for cb in p['cb_configs']:
            if cb['buffer_index']not in selected:continue
            pages=selected[cb['buffer_index']];assert cb['data_format']=='Float32'and cb['page_size']==4096
            assert pages>=cb['total_size']//4096
            cb.update(total_size=pages*4096,num_tiles=1,block_count=pages)
        r=p['kernels'][0]['cpp_source'];marker='    uint32_t previous_mask_kind=3u,';assert r.count(marker)==1
        header=r[:r.index(marker)]
        a=r.index('                mask.reserve_back(1);');b=r.index('                retained_mask.push_back(1);',a)+len('                retained_mask.push_back(1);')
        assert r[b:].startswith('\n#endif');b+=len('\n#endif')
        masks=r[a:b]
        # Same literal corner classification/fill/zero barriers; cache slots
        # include their actual physical addresses, never merely logical rows.
        mask_prefix='''                uint32_t previous_mask_kind=packet_mask_kind[inner];
                uint32_t previous_mask_address=packet_mask_address[inner];
                uint32_t previous_second_address=packet_second_address[inner];
'''
        mask_suffix='''
                packet_mask_kind[inner]=previous_mask_kind;
                packet_mask_address[inner]=previous_mask_address;
                packet_second_address[inner]=previous_second_address;
'''
        body=r'''
    uint32_t packet_mask_kind[@NT@]={@KINDS@};
    uint32_t packet_mask_address[@NT@]={0u},packet_second_address[@NT@]={0u};
    uint32_t prior_key_row=0xffffffffu,prior_key_address=0u,prior_value_address=0u;
    for(uint32_t attention_output_job=attention_output_tile_worker;attention_output_job<@JOBS@u;attention_output_job+=@WORKERS@u){
        const uint32_t group=attention_output_job/st,outer=attention_output_job%st;
        const uint32_t krow=group*st+outer;
        for(uint32_t query_epoch=0;query_epoch<@EPOCHS@u;++query_epoch){
            q.reserve_back(@NT@u*capacity);dy.reserve_back(@NT@u*capacity);
            k.reserve_back(capacity);v.reserve_back(capacity);
            const uint32_t kaddr=k.get_write_ptr(),vaddr=v.get_write_ptr();
            const bool reuse_key=(prior_key_row==krow&&prior_key_address==kaddr&&prior_value_address==vaddr);
            for(uint32_t d=0;d<dt;++d){
                if(!reuse_key)noc.async_read(key,CoreLocalMem<uint32_t>(kaddr+d*4096),4096,{.page_id=krow*dt+d},{});
                if(!reuse_key)noc.async_read(value,CoreLocalMem<uint32_t>(vaddr+d*4096),4096,{.page_id=krow*dt+d},{});
            }
            for(uint32_t inner=0;inner<@NT@u;++inner){
                const uint32_t qrow=group*st+query_epoch*@NT@u+inner;
                for(uint32_t d=0;d<dt;++d){
                    noc.async_read(query,CoreLocalMem<uint32_t>(q.get_write_ptr()+(inner*dt+d)*4096),4096,{.page_id=qrow*dt+d},{});
                    noc.async_read(gradient,CoreLocalMem<uint32_t>(dy.get_write_ptr()+(inner*dt+d)*4096),4096,{.page_id=qrow*dt+d},{});
                }
            }
            noc.async_read_barrier();q.push_back(@NT@u*capacity);dy.push_back(@NT@u*capacity);k.push_back(capacity);v.push_back(capacity);
            prior_key_row=krow;prior_key_address=kaddr;prior_value_address=vaddr;
            for(uint32_t inner=0;inner<@NT@u;++inner){
                const uint32_t qi=inner,ki=outer,qrow=group*st+query_epoch*@NT@u+qi;
                maximum.reserve_back(1);inverse.reserve_back(1);correction.reserve_back(1);
                noc.async_read(maxima,CoreLocalMem<uint32_t>(maximum.get_write_ptr()),4096,{.page_id=qrow},{});
                noc.async_read(inverses,CoreLocalMem<uint32_t>(inverse.get_write_ptr()),4096,{.page_id=qrow},{});
                noc.async_read(corrections,CoreLocalMem<uint32_t>(correction.get_write_ptr()),4096,{.page_id=qrow},{});
                noc.async_read_barrier();maximum.push_back(1);inverse.push_back(1);correction.push_back(1);
@MASKS@
            }
        }
    }
}
'''
        workers=(p['core_range']['end'][0]+1)*(p['core_range']['end'][1]+1)
        for a,b in {'@NT@':str(nt),'@KINDS@':','.join(['3u']*nt),'@JOBS@':str(g.batch_size*g.heads*(g.tokens//32)),
            '@WORKERS@':str(workers),'@EPOCHS@':str(self.epochs),'@MASKS@':mask_prefix+masks+mask_suffix}.items():body=body.replace(a,b)
        p['kernels'][0]['cpp_source']=header+body
        # Independent rows of Q@K.T or dY@V.T; the original geometry-qualified
        # phase and separate FP32 PACK remain for EACH output row.
        helper=r'''
namespace {
template<uint32_t lhs,uint32_t rhs,uint32_t terminal,uint32_t phase_tiles>
void packet_score_mma(){
    cb_wait_front(lhs,@NT@u*capacity);cb_wait_front(rhs,capacity);
    compute_kernel_hw_startup<SrcOrder::Reverse>(lhs,rhs,terminal);
    for(uint32_t phase=0;phase<dt/phase_tiles;++phase){
        matmul_block_init(lhs,rhs,1,1,@NT@u,dt);tile_regs_acquire();
        if(phase){
            copy_tile_to_dst_init_short_with_dt(rhs,15);cb_wait_front(15,@NT@u);
            copy_block_matmul_partials(15,0,0,@NT@u);cb_pop_front(15,@NT@u);reconfig_data_format_srca(15,rhs);
        }
        matmul_block_init(lhs,rhs,1,1,@NT@u,dt);
        for(uint32_t j=0;j<phase_tiles;++j){
            const uint32_t d=phase*phase_tiles+j;
            matmul_block(lhs,rhs,d,d,0,1,1,@NT@u,dt);
        }
        const uint32_t target=(phase+1==dt/phase_tiles)?terminal:15;
        tile_regs_commit();cb_reserve_back(target,@NT@u);tile_regs_wait();
        pack_reconfig_data_format(target);for(uint32_t row=0;row<@NT@u;++row)pack_tile(row,target);
        tile_regs_release();cb_push_back(target,@NT@u);
    }
    cb_pop_front(rhs,capacity);
}
} //namespace
'''.replace('@NT@',str(nt))
        c=p['kernels'][1]['cpp_source'];a=c.index('void score_tile() {');b=c.index('    // SFPU bit selection',a)
        removed_score=c[a:b];assert 'cb_pop_front(1,capacity);'in removed_score
        c=c[:a]+'void score_tile() {\n'+c[b:]
        a=c.index('void probability_gradient() {');opening=c.index('{',a);b=block_end(c,opening)
        removed_dp=c[a:b];assert 'cb_pop_front(14,capacity);'in removed_dp
        c=c[:a]+'void probability_gradient() { /* dP packet already PACKed with original boundaries. */ }'+c[b:]
        inner=f'for (uint32_t inner=0;inner<{nt}u;++inner) {{';assert c.count(inner)==1
        c=c.replace(inner,f'packet_score_mma<0,1,3,{qk_phase}u>();packet_score_mma<2,14,24,{dp_phase}u>();\n'+inner)
        assert c.count('void kernel_main() {')==1;c=c.replace('void kernel_main() {',helper+'\nvoid kernel_main() {')
        # Every old operation after score masking, all softmax/VJP helpers,
        # transpose/gradient_mma and resident recurrence remain literal.
        p['kernels'][1]['cpp_source']=c
        assert p['kernels'][2]==old['kernels'][2]
        assert {k:v for k,v in p['kernels'][1].items()if k!='cpp_source'}=={k:v for k,v in old['kernels'][1].items()if k!='cpp_source'}
        assert len(p['cb_configs'])==39 and p['num_tensors']==9 and p['num_pipe_sync_semaphores']==0
        return p
    def identity(self):return hashlib.sha256((super().identity()+hashlib.sha256(SOURCE.read_bytes()).hexdigest()).encode()).hexdigest()

def build(plan,available_L1_per_core,reserve_bytes=131072):
    from tt_finetune.kernels.tt_lang_two_axis_query_chunk import build_query_chunk
    p=QualifiedPhaseQueryPacketKV(plan.geometry,plan.phase)
    assert sum(c['total_size']for c in p.program()['cb_configs'])+reserve_bytes<=available_L1_per_core
    return build_query_chunk(p)

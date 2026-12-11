"""Bounded independent-query dQ packets with literal per-row adjoint helpers.

Reuse the already word-qualified QK/dP packet MMA renderer4021. Keep the dQ
gradient_mma helper and every per-key FP32 boundary literal. Partial FIFO rows
are ordered query-major/D-major; no independent queries are reduced together.
This experimental owner does not change production defaults.
"""
import ast
import copy
from dataclasses import dataclass
import hashlib
from pathlib import Path

from .full_statistics_query_backward_3233 import FullStatisticsQueryBackward
from .resident_CB_source_relocation_3155 import specialize_literal_conditionals
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end

SOURCE=Path(__file__).resolve()


def qualified_packet_mma(rows):
    source=SOURCE.with_name('resident_KV_qualified_query_packet_4021.py').read_text()
    values=[]
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node,ast.Assign) or not any(isinstance(t,ast.Name)and t.id=='helper'for t in node.targets):
            continue
        value=node.value
        if isinstance(value,ast.Call)and isinstance(value.func,ast.Attribute)and value.func.attr=='replace'and isinstance(value.func.value,ast.Constant):
            values.append(ast.literal_eval(value.func.value))
    assert len(values)==1 and 'void packet_score_mma()'in values[0]
    return values[0].replace('@NT@',str(rows))


@dataclass(frozen=True)
class QueryPacketDQ(FullStatisticsQueryBackward):
    packet_rows:int=4

    def __post_init__(self):
        super().__post_init__()
        g=self.geometry
        if self.phase!='dq'or g.query_start!=0 or g.query_tokens!=g.tokens:
            raise ValueError('QUERY_PACKET_DQ_REQUIRES_EXISTING_FULL_QUERY_OWNER')
        if type(self.packet_rows)is not int or not 1<=self.packet_rows<=4 or not 1<=g.dimension//32<=4:
            raise ValueError('QUERY_PACKET_DQ_BOUNDED_FP32_DEST_CAPABILITY_GAP')
        if any((g.dimension//32)%g.k_phase(role)for role in ('qk','dp')):
            raise ValueError('QUERY_PACKET_DQ_UNREPRESENTED_ORIGINAL_PARTIAL_PACK_PHASE')

    @property
    def rows_per_packet(self):
        return min(self.packet_rows,self.geometry.tokens//32)

    def program(self):
        original=super().program();p=copy.deepcopy(original);g=self.geometry
        qp=self.rows_per_packet;st=g.tokens//32;dt=g.dimension//32
        blocks=(st+qp-1)//qp
        width,height=(v+1 for v in p['core_range']['end']);workers=width*height
        selected={0:qp*dt,2:qp*dt,3:qp,15:qp,24:qp,5:qp,23:qp,11:qp,25:qp,
                  6 if st%2 else 7:qp,16:qp*dt,17:qp*dt,19:qp*dt}
        for cb in p['cb_configs']:
            if cb['buffer_index']in selected:
                assert cb['data_format']=='Float32'and cb['page_size']==4096
                pages=selected[cb['buffer_index']]
                cb.update(total_size=pages*4096,num_tiles=1,block_count=pages)
        expand=lambda s:s.replace('@QP@',str(qp)).replace('@DT@',str(dt)).replace('@ST@',str(st)).replace('@BLOCKS@',str(blocks)).replace('@JOBS@',str(g.batch_size*g.heads*blocks)).replace('@WORKERS@',str(workers)).replace('@WIDTH@',str(width)).replace('@TOKENS@',str(g.tokens))
        r,_=specialize_literal_conditionals(original['kernels'][0]['cpp_source'])
        marker='    uint32_t previous_mask_kind=3u,';assert r.count(marker)==1
        header=r[:r.index(marker)]
        a=r.index('                mask.reserve_back(1);')
        b=r.index('                retained_mask.push_back(1);',a)+len('                retained_mask.push_back(1);')
        mask=r[a:b]
        assert mask.count('q0=')==1
        mask=mask.replace('const bool full=','const bool full=(q0<@TOKENS@u)&&',1)
        mask=mask.replace('const bool blocked=','const bool blocked=(q0>=@TOKENS@u)||',1)
        reader=r'''
    uint32_t mask_kind[@QP@]={@MASK_KINDS@},packet_mask_addresses[@QP@]={0u},second_address_cache[@QP@]={0u};
    uint32_t previous_qbase=0xffffffffu,previous_qaddr=0u,previous_dyaddr=0u;
    uint32_t previous_stats_qbase=0xffffffffu,previous_mxaddr=0u,previous_ivaddr=0u,previous_caddr=0u;
    for(uint32_t attention_output_job=attention_output_tile_worker;attention_output_job<@JOBS@u;attention_output_job+=@WORKERS@u){
        const uint32_t group=attention_output_job/@BLOCKS@u,outer=attention_output_job%@BLOCKS@u;
        const uint32_t qbase=outer*@QP@u;
        for(uint32_t inner=0;inner<@ST@u;++inner){
            const uint32_t ki=inner,krow=group*st+ki;
            q.reserve_back(@QP@u*capacity);dy.reserve_back(@QP@u*capacity);
            k.reserve_back(capacity);v.reserve_back(capacity);
            const uint32_t qaddr=q.get_write_ptr(),dyaddr=dy.get_write_ptr();
            const bool reuse_query=previous_qbase==group*st+qbase&&previous_qaddr==qaddr&&previous_dyaddr==dyaddr;
            for(uint32_t lane=0;lane<@QP@u;++lane){
                const uint32_t qi=qbase+lane,qrow=group*st+qi;
                for(uint32_t d=0;d<dt;++d){
                    const uint32_t offset=(lane*dt+d)*4096u;
                    if(!reuse_query){
                        if(qi<st){
                            noc.async_read(query,CoreLocalMem<uint32_t>(qaddr+offset),4096,{.page_id=qrow*dt+d},{});
                            noc.async_read(gradient,CoreLocalMem<uint32_t>(dyaddr+offset),4096,{.page_id=qrow*dt+d},{});
                        }else{
                            volatile tt_l1_ptr uint32_t* a=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qaddr+offset);
                            volatile tt_l1_ptr uint32_t* b=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dyaddr+offset);
                            for(uint32_t j=0;j<1024;++j){a[j]=0u;b[j]=0u;}
                        }
                    }
                }
            }
            for(uint32_t d=0;d<dt;++d){
                noc.async_read(key,CoreLocalMem<uint32_t>(k.get_write_ptr()+d*4096),4096,{.page_id=krow*dt+d},{});
                noc.async_read(value,CoreLocalMem<uint32_t>(v.get_write_ptr()+d*4096),4096,{.page_id=krow*dt+d},{});
            }
            noc.async_read_barrier();q.push_back(@QP@u*capacity);dy.push_back(@QP@u*capacity);k.push_back(capacity);v.push_back(capacity);
            previous_qbase=group*st+qbase;previous_qaddr=qaddr;previous_dyaddr=dyaddr;
            maximum.reserve_back(@QP@u);inverse.reserve_back(@QP@u);correction.reserve_back(@QP@u);
            const uint32_t mxaddr=maximum.get_write_ptr(),ivaddr=inverse.get_write_ptr(),caddr=correction.get_write_ptr();
            const bool reuse_statistics=previous_stats_qbase==group*st+qbase&&previous_mxaddr==mxaddr&&previous_ivaddr==ivaddr&&previous_caddr==caddr;
            for(uint32_t lane=0;lane<@QP@u;++lane){
                const uint32_t qi=qbase+lane,qrow=group*st+qi,offset=lane*4096u;
                if(!reuse_statistics){
                    if(qi<st){
                        noc.async_read(maxima,CoreLocalMem<uint32_t>(mxaddr+offset),4096,{.page_id=qrow},{});
                        noc.async_read(inverses,CoreLocalMem<uint32_t>(ivaddr+offset),4096,{.page_id=qrow},{});
                        noc.async_read(corrections,CoreLocalMem<uint32_t>(caddr+offset),4096,{.page_id=qrow},{});
                    }else{
                        volatile tt_l1_ptr uint32_t* a=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mxaddr+offset);
                        volatile tt_l1_ptr uint32_t* b=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ivaddr+offset);
                        volatile tt_l1_ptr uint32_t* c=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(caddr+offset);
                        for(uint32_t j=0;j<1024;++j){a[j]=0u;b[j]=0u;c[j]=0u;}
                    }
                }
            }
            noc.async_read_barrier();maximum.push_back(@QP@u);inverse.push_back(@QP@u);correction.push_back(@QP@u);
            previous_stats_qbase=group*st+qbase;previous_mxaddr=mxaddr;previous_ivaddr=ivaddr;previous_caddr=caddr;
            retained_key.reserve_back(capacity);
            for(uint32_t d=0;d<dt;++d)noc.async_read(key,CoreLocalMem<uint32_t>(retained_key.get_write_ptr()+d*4096),4096,{.page_id=krow*dt+d},{});
            noc.async_read_barrier();retained_key.push_back(capacity);
            for(uint32_t lane=0;lane<@QP@u;++lane){
                const uint32_t qi=qbase+lane;
                uint32_t previous_mask_kind=mask_kind[lane],previous_mask_address=packet_mask_addresses[lane],previous_second_address=second_address_cache[lane];
@MASK@
                mask_kind[lane]=previous_mask_kind;packet_mask_addresses[lane]=previous_mask_address;second_address_cache[lane]=previous_second_address;
            }
        }
    }
}
'''.replace('@MASK_KINDS@',','.join(['3u']*qp)).replace('@MASK@',mask)
        p['kernels'][0]['cpp_source']=header+expand(reader)
        c,_=specialize_literal_conditionals(original['kernels'][1]['cpp_source'])
        a=c.index('void score_tile() {');b=c.index('    // SFPU bit selection',a)
        c=c[:a]+'void score_tile() {\n'+c[b:]
        a=c.index('void probability_gradient() {');b=block_end(c,c.index('{',a))
        c=c[:a]+'void probability_gradient() { /* original QK/dP packet MMA already complete */ }'+c[b:]
        a=c.index('void kernel_main() {')
        prefix=c[:a]+qualified_packet_mma(qp)
        main=r'''void kernel_main() {
    const uint32_t attention_output_tile_worker=get_absolute_logical_y()*@WIDTH@u+get_absolute_logical_x();
    cb_wait_front(18,1);
    for(uint32_t attention_output_job=attention_output_tile_worker;attention_output_job<@JOBS@u;attention_output_job+=@WORKERS@u){
        for(uint32_t inner=0;inner<@ST@u;++inner){
            packet_score_mma<0,1,3,@QK_PHASE@u>();packet_score_mma<2,14,24,@DP_PHASE@u>();
            for(uint32_t lane=0;lane<@QP@u;++lane){
                score_tile();exponential_tile();backward_probability();probability_gradient();
                score_gradient();cb_wait_front(22,capacity);
                for(uint32_t d=0;d<dt;++d)gradient_mma<27,22,16,17,19,@DQ_PHASE@u,false>(0,d,inner);
                cb_pop_front(27,1);cb_pop_front(25,1);cb_pop_front(maximum_cb,1);cb_pop_front(11,1);
            }
            cb_pop_front(22,capacity);cb_pop_front(2,@QP@u*capacity);cb_pop_front(0,@QP@u*capacity);
        }
    }
    cb_pop_front(18,1);
}
'''
        for k,role in (('@QK_PHASE@','qk'),('@DP_PHASE@','dp'),('@DQ_PHASE@','dq')):
            main=main.replace(k,str(g.k_phase(role)))
        p['kernels'][1]['cpp_source']=prefix+expand(main)
        w,_=specialize_literal_conditionals(original['kernels'][2]['cpp_source'])
        a=w.index('    for (uint32_t attention_output_job=')
        p['kernels'][2]['cpp_source']=w[:a]+expand(r'''
    for(uint32_t attention_output_job=attention_output_tile_worker;attention_output_job<@JOBS@u;attention_output_job+=@WORKERS@u){
        const uint32_t group=attention_output_job/@BLOCKS@u,base=(attention_output_job%@BLOCKS@u)*@QP@u;
        for(uint32_t lane=0;lane<@QP@u;++lane)for(uint32_t d=0;d<dt;++d){
            first.wait_front(1);
            if(base+lane<@ST@u){
                const uint32_t tile=(group*@ST@u+base+lane)*@DT@u+d;
                noc.async_write(CoreLocalMem<uint32_t>(first.get_read_ptr()),target,4096,{},{.page_id=tile});noc.async_write_barrier();
            }
            first.pop_front(1);
        }
    }
}
''')
        # A writer has no dt declaration in the original generated header.
        p['kernels'][2]['cpp_source']=p['kernels'][2]['cpp_source'].replace('d<dt;++d','d<'+str(dt)+'u;++d')
        assert len(p['cb_configs'])==len(original['cb_configs'])
        assert p['num_tensors']==8 and p['num_pipe_sync_semaphores']==0
        assert all(p['kernels'][i]['kernel_config']==original['kernels'][i]['kernel_config']for i in range(3))
        return p

    def identity(self):
        source=SOURCE.with_name('resident_KV_qualified_query_packet_4021.py')
        return hashlib.sha256((super().identity()+hashlib.sha256(SOURCE.read_bytes()).hexdigest()+hashlib.sha256(source.read_bytes()).hexdigest()+str(self.packet_rows)).encode()).hexdigest()

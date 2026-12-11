"""Accelerate the measured on-device bound prelude without changing its predicate.

Integer comparisons stay exact. Scan full vectors four words per loop with a
branchless violation reduction; scan consumed statistic columns directly,
instead of iterating across960 unused words per tile. This changes no attention
arithmetic, bound, signed-zero decision, port, allocation or synchronization.
"""
import copy,hashlib
from pathlib import Path
from .column_packet_KV_4986 import ColumnPacketKV,program as previous
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
SOURCE=Path(__file__).resolve()


def program(plan):
    old,proof=previous(plan);p=copy.deepcopy(old);s=p['kernels'][0]['cpp_source']
    a=s.index('bool bounded_port(');end=block_end(s,s.index('{',a));signature=s[a:s.index('{',a)]
    width=p['core_range']['end'][0]+1
    body=r'''{
    const uint32_t worker=get_absolute_logical_y()*@WIDTH@u+get_absolute_logical_x();
    const volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    Noc noc(0);
    for(uint32_t page=worker;page<pages;page+=kWorkers){
        noc.async_read(source,CoreLocalMem<uint32_t>(address),4096,{.page_id=page},{});noc.async_read_barrier();
        uint32_t invalid=0u,signs=0u;
        if(column_only){
            for(uint32_t row=0;row<32u;++row){
                const uint32_t index=(row/16u)*512u+(row%16u)*16u;
                const uint32_t bits=words[index];
                invalid|=static_cast<uint32_t>((bits&0x7fffffffu)>0x47800000u);
                signs|=bits;
            }
            invalid|=static_cast<uint32_t>(nonnegative&&((signs&0x80000000u)!=0u));
        }else{
            for(uint32_t i=0;i<1024u;i+=4u){
                const uint32_t a=words[i],b=words[i+1u],c=words[i+2u],d=words[i+3u];
                invalid|=static_cast<uint32_t>((a&0x7fffffffu)>0x47800000u)
                        |static_cast<uint32_t>((b&0x7fffffffu)>0x47800000u)
                        |static_cast<uint32_t>((c&0x7fffffffu)>0x47800000u)
                        |static_cast<uint32_t>((d&0x7fffffffu)>0x47800000u);
                // Preserve the original function for any future caller that
                // requests sign checking even on a full vector tile.
                if(nonnegative){
                    const uint32_t indices[4]={i,i+1u,i+2u,i+3u};
                    const uint32_t values[4]={a,b,c,d};
                    for(uint32_t lane=0;lane<4u;++lane){
                        const uint32_t at=indices[lane];
                        if(at%16u==0u&&((at/256u)%2u==0u))signs|=values[lane];
                    }
                }
            }
            invalid|=static_cast<uint32_t>(nonnegative&&((signs&0x80000000u)!=0u));
        }
        if(invalid)return false;
    }
    return true;
}'''.replace('@WIDTH@',str(width))
    p['kernels'][0]['cpp_source']=s[:a]+signature+body+s[end:]
    assert p['kernels'][1:]==old['kernels'][1:]
    assert {k:v for k,v in p.items()if k!='kernels'}=={k:v for k,v in old.items()if k!='kernels'}
    return p,dict(proof,contract='EXACT_INTEGER_BOUND_PREDICATE_DIRECT_COLUMN_AND_FOUR_WORD_SCAN_V1',
        all_consumed_bound_and_sign_decisions_unchanged=True,
        same_actual_input_pages_barriers_and_collective=True,
        no_attention_arithmetic_or_physical_workspace_change=True,
        complete_step_gain_and_final_acceptance=False)


class StreamedBoundKV(ColumnPacketKV):
    def program(self):return program(self)[0]
    def identity(self):return hashlib.sha256((super().identity()+hashlib.sha256(SOURCE.read_bytes()).hexdigest()).encode()).hexdigest()

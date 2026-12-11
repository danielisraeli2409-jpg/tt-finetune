"""Skip neutral causal normalization suffixes, with an on-device finite guard.

Only MAX/SUM work on fully masked trailing key tiles is omitted. An even
number of suffix tiles is skipped so the original final accumulator bank is
unchanged. All reader FIFO credits are still consumed, and the original
completed statistic write/ACK is kept. Nonfinite maxima take the complete
original numerical path. No correction or gradient computation is omitted.
"""
import copy,hashlib
from pathlib import Path
from resident_current_transport_region_3176 import ResidentStatisticsCorrection
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end

SOURCE=Path(__file__).resolve()


def neutral_begin(g,query_tile):
    end=min(g.tokens//32,g.query_start//32+query_tile+1)
    return end+((g.tokens//32-end)&1)


def transform(program,g):
    if not g.causal:
        return copy.deepcopy(program),dict(selected=False,reason='NO_CAUSAL_SUFFIX')
    if g.mask_fill!=float('-inf'):
        raise ValueError('CAUSAL_SUFFIX_REQUIRES_BOOLEAN_WHERE_NEGATIVE_INFINITY')
    p=copy.deepcopy(program);source=p['kernels'][1]['cpp_source']
    marker='namespace resident_layer_phase_statistics {'
    start=source.index(marker);end=block_end(source,start+len(marker)-1)
    region=source[start:end]
    main='static __attribute__((noinline)) void run() {';at=region.index(main)
    helper=r'''
bool causal_suffix_finite_maximum() {
    // get_tile_address publishes UNPACK's actual CB address to MATH/PACK
    // through the qualified SDK mailbox API. All threads make one decision
    // from the same stable, ready, one-page F32 accumulator generation.
    cb_wait_front(maximum_cb,1);
    const uint32_t address=get_tile_address(maximum_cb,0);
    const volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    bool finite=true;
    for(uint32_t i=0;i<1024u;++i)finite=finite&&((words[i]&0x7f800000u)!=0x7f800000u);
    return finite;
}
void consume_neutral_score_inputs() {
    cb_wait_front(0,capacity);cb_wait_front(1,capacity);
    cb_pop_front(1,capacity);cb_wait_front(5,1);cb_pop_front(5,1);
}
'''
    region=region[:at]+helper+region[at:]
    loop=f'    for (uint32_t job=attention_output_tile_worker;job<{g.batch_size*g.heads*(g.query_tokens//32)}u;'
    at=region.index(loop);opening=region.index('{',at)
    declarations=f'''
        const uint32_t active_key_end=({g.query_start//32}u+job%{g.query_tokens//32}u+1u<st)?{g.query_start//32}u+job%{g.query_tokens//32}u+1u:st;
        const uint32_t neutral_suffix_begin=active_key_end+((st-active_key_end)&1u);
        bool neutral_suffix=false;
'''
    region=region[:opening+1]+declarations+region[opening+1:]
    call='            score_tile();'
    assert region.count(call)==2
    max_guard='''            if(k==neutral_suffix_begin&&k<st)neutral_suffix=causal_suffix_finite_maximum();
            if(neutral_suffix&&k>=neutral_suffix_begin){consume_neutral_score_inputs();continue;}
'''
    sum_guard='''            if(neutral_suffix&&k>=neutral_suffix_begin){consume_neutral_score_inputs();continue;}
'''
    first=region.index(call);region=region[:first]+max_guard+region[first:]
    second=region.index(call,first+len(max_guard)+len(call));region=region[:second]+sum_guard+region[second:]
    # Restore every old arithmetic byte exactly. In particular, do not
    # reinterpret the MAX/SUM template argument order, parity or PACKs.
    projected=region.replace(helper,'',1).replace(declarations,'',1)
    projected=projected.replace(max_guard,'',1).replace(sum_guard,'',1)
    assert projected==source[start:end]
    p['kernels'][1]['cpp_source']=source[:start]+region+source[end:]
    assert p['kernels'][0]==program['kernels'][0]and p['kernels'][2]==program['kernels'][2]
    assert {k:v for k,v in p.items()if k!='kernels'}=={k:v for k,v in program.items()if k!='kernels'}
    assert p['kernels'][1]['kernel_config']==program['kernels'][1]['kernel_config']
    return p,dict(selected=True,contract='FINITE_MAXIMUM_EVEN_NEUTRAL_CAUSAL_SUFFIX_V1',
        every_original_arithmetic_byte_retained=True,original_final_accumulator_banks_preserved=True,
        complete_original_path_for_nonfinite_maximum=True,
        runtime_decision='ACTUAL_READY_CB_ADDRESS_BROADCAST_TO_ALL_TRISC_THREADS_BY_SDK_GET_TILE_ADDRESS',
        reader_writer_CB_ports_precision_and_completed_write_ACK_unchanged=True,
        correction_dP_and_all_gradients_unchanged=True,extra_L1_or_DRAM_workspace_bytes=0,
        device_component_and_full_step_acceptance=False)


class CausalSuffixStatisticsCorrection(ResidentStatisticsCorrection):
    def program(self):return transform(super().program(),self.geometry)[0]
    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(SOURCE.read_bytes()).hexdigest()).encode()).hexdigest()

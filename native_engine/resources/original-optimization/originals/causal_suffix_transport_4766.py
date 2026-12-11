"""Device-owned reader/compute agreement for neutral causal suffixes.

CB19 is the original inactive P@V-result page: statistics-only execution has
no active producer/consumer for it. Use it as a local, completed PACK-to-reader
decision channel, not as a numerical tensor or a cross-program cache. Both
threads omit the same suffix credits. Nonfinite maxima keep the complete old
key/mask transport and arithmetic. No allocation, CB rebasing or HOST work.
"""
import copy,hashlib
from pathlib import Path
from causal_statistics_suffix_4756 import CausalSuffixStatisticsCorrection
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end

SOURCE=Path(__file__).resolve()

def transform(program,g):
    if not g.causal:return copy.deepcopy(program),dict(selected=False)
    p=copy.deepcopy(program)
    cb,=[v for v in p['cb_configs']if v['buffer_index']==19]
    assert cb['data_format']=='Float32'and cb['total_size']==cb['page_size']==4096
    assert cb['block_count']==1
    namespace='namespace resident_layer_phase_statistics {'
    compute=p['kernels'][1]['cpp_source'];start=compute.index(namespace);end=block_end(compute,start+len(namespace)-1)
    region=compute[start:end]
    main='static __attribute__((noinline)) void run() {'
    at=region.index(main)
    assert 'value_tile('not in region[at:]
    helper=r'''
void publish_causal_suffix_control(bool skip) {
    compute_kernel_hw_startup(2,19);fill_tile_init();tile_regs_acquire();
    fill_tile(0,skip?1.f:0.f);tile_regs_commit();cb_reserve_back(19,1);tile_regs_wait();
    pack_reconfig_data_format(19);pack_tile(0,19);tile_regs_release();cb_push_back(19,1);
}
'''
    region=region[:at]+helper+region[at:]
    old='if(k==neutral_suffix_begin&&k<st)neutral_suffix=causal_suffix_finite_maximum();'
    new='if(k==neutral_suffix_begin&&k<st){neutral_suffix=causal_suffix_finite_maximum();publish_causal_suffix_control(neutral_suffix);}'
    assert region.count(old)==1;region=region.replace(old,new)
    old='if(neutral_suffix&&k>=neutral_suffix_begin){consume_neutral_score_inputs();continue;}'
    assert region.count(old)==2;region=region.replace(old,'if(neutral_suffix&&k>=neutral_suffix_begin)continue;')
    p['kernels'][1]['cpp_source']=compute[:start]+region+compute[end:]
    reader=p['kernels'][0]['cpp_source'];start=reader.index(namespace);end=block_end(reader,start+len(namespace)-1)
    region=reader[start:end]
    old='    CircularBuffer q(0),k(1),mask(5),v(14),ready(20);';assert region.count(old)==1
    region=region.replace(old,old+'\n    CircularBuffer suffix_control(19);')
    old='        const uint32_t group=job/qt,qi=job%qt;';assert region.count(old)==1
    region=region.replace(old,old+f'''
        const uint32_t active_key_end=({g.query_start//32}u+qi+1u<st)?{g.query_start//32}u+qi+1u:st;
        const uint32_t neutral_suffix_begin=active_key_end+((st-active_key_end)&1u);
        bool omit_suffix=false;
''')
    old='            for (uint32_t ki=0;ki<st;++ki) {';assert region.count(old)==1
    region=region.replace(old,old+'''
                if(pass==0&&ki==neutral_suffix_begin){
                    suffix_control.wait_front(1);
                    const volatile tt_l1_ptr uint32_t* flag=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(suffix_control.get_read_ptr());
                    omit_suffix=(*flag==0x3f800000u);suffix_control.pop_front(1);
                }
                if(omit_suffix&&ki>=neutral_suffix_begin)continue;
''')
    p['kernels'][0]['cpp_source']=reader[:start]+region+reader[end:]
    assert p['kernels'][2]==program['kernels'][2]
    assert {k:v for k,v in p.items()if k!='kernels'}=={k:v for k,v in program.items()if k!='kernels'}
    return p,dict(selected=True,contract='DEVICE_LOCAL_FINITE_CAUSAL_SUFFIX_TRANSPORT_V1',
        control_CB=19,control_bytes=4096,control_was_unobservable_inactive_PV_result_page=True,
        same_omitted_reader_and_compute_epochs=True,
        nonfinite_path_keeps_complete_original_transport_and_math=True,
        all_retained_score_mask_reduce_reciprocal_and_correction_bodies_unchanged=True,
        original_completed_statistic_NoC_write_ACK_retained=True,
        new_allocations_or_external_ports_or_global_barriers=0,HOST_coordination_after_launch=0,
        numerical_or_complete_step_acceptance=False)

class CausalSuffixTransport(CausalSuffixStatisticsCorrection):
    def program(self):return transform(super().program(),self.geometry)[0]
    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(SOURCE.read_bytes()).hexdigest()).encode()).hexdigest()

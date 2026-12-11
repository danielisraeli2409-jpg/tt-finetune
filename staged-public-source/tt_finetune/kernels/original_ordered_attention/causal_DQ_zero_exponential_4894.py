"""Experimental dQ omission of causally discarded score/exponential work.

For an entirely future query packet, Boolean where selects negative infinity
regardless of QK. With a finite, conservatively bounded consumed row maximum,
exp(-infinity - maximum) is positive zero. Only that producer is replaced.
The original inverse multiply, dP, score-gradient, signed-zero behavior, every
dQ MMA/partial PACK, and all Reader/Writer credits remain literal.
"""
import copy
import hashlib
from pathlib import Path

from .query_packet_DQ_4509 import QueryPacketDQ

SOURCE = Path(__file__).resolve()


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('CAUSAL_DQ_QUALIFIED_SOURCE_BOUNDARY_CHANGED: ' + old[:100])
    return source.replace(old, new, 1)


def transform(program, geometry, packet_rows):
    g = geometry
    if not g.causal:
        return copy.deepcopy(program), dict(selected=False, reason='NO_CAUSAL_SUFFIX')
    if g.mask_fill != float('-inf'):
        raise ValueError('CAUSAL_DQ_REQUIRES_BOOLEAN_WHERE_NEGATIVE_INFINITY')
    p = copy.deepcopy(program)
    source = p['kernels'][1]['cpp_source']
    st = g.tokens // 32
    blocks = (st + packet_rows - 1) // packet_rows
    helper = r'''
bool causal_dq_bounded_maxima() {
    // The qualified mailbox API propagates UNPACK's actual ready address
    // to MATH/PACK. Only the first column is consumed by sub_bcast_cols.
    cb_wait_front(maximum_cb, @QP@u);
    bool bounded = true;
    for (uint32_t lane = 0; lane < @QP@u; ++lane) {
        const uint32_t address = get_tile_address(maximum_cb, lane);
        const volatile tt_l1_ptr uint32_t* words =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
        for (uint32_t row = 0; row < 32u; ++row) {
            const uint32_t index = (row / 16u) * 512u + (row % 16u) * 16u;
            bounded = bounded && ((words[index] & 0x7fffffffu) <= 0x47800000u);
        }
    }
    return bounded;
}

void causal_dq_positive_zero_exponential() {
    compute_kernel_hw_startup(4,10);
    fill_tile_init(); tile_regs_acquire(); fill_tile(0,0.f);
    tile_regs_commit(); cb_reserve_back(10,1); tile_regs_wait();
    pack_reconfig_data_format(10); pack_tile(0,10);
    tile_regs_release(); cb_push_back(10,1);
    // The unchanged Reader publishes both mask FIFOs. The retained mask
    // still belongs to the literal score-gradient helper below.
    cb_wait_front(5,1); cb_pop_front(5,1);
}
'''.replace('@QP@', str(packet_rows))
    source = once(source, 'void kernel_main() {', helper + '\nvoid kernel_main() {')
    loop = f'        for(uint32_t inner=0;inner<{st}u;++inner){{'
    source = once(source, loop,
        f'        const uint32_t causal_qbase=(attention_output_job%{blocks}u)*{packet_rows}u;\n'
        f'        bool causal_bounded=false;\n' + loop + '\n'
        f'            if(inner==0u&&causal_qbase+{packet_rows}u<{st}u)causal_bounded=causal_dq_bounded_maxima();\n'
        f'            const bool neutral=causal_bounded&&inner>=causal_qbase+{packet_rows}u;')
    qk = f'packet_score_mma<0,1,3,{g.k_phase("qk")}u>();'
    source = once(source, qk,
        f'if(neutral){{cb_wait_front(0,{packet_rows}u*capacity);cb_wait_front(1,capacity);cb_pop_front(1,capacity);}}'
        f'else{{{qk}}}')
    call = '                score_tile();exponential_tile();backward_probability();probability_gradient();'
    source = once(source, call,
        '                if(neutral){causal_dq_positive_zero_exponential();}'
        'else{score_tile();exponential_tile();}'
        'backward_probability();probability_gradient();')
    p['kernels'][1]['cpp_source'] = source
    assert p['kernels'][0] == program['kernels'][0]
    assert p['kernels'][2] == program['kernels'][2]
    assert p['kernels'][1]['kernel_config'] == program['kernels'][1]['kernel_config']
    assert {k:v for k,v in p.items() if k!='kernels'} == {k:v for k,v in program.items() if k!='kernels'}
    return p, dict(selected=True,
        contract='DEVICE_BOUNDED_MAXIMUM_CAUSAL_DQ_ZERO_EXPONENTIAL_V1',
        condition='WHOLE_PACKET_FUTURE_AND_ALL_CONSUMED_MAXIMUM_COLUMNS_ABS_LE65536',
        precision_bounds_are_fast_path_preconditions_not_comparison_tolerances=True,
        nonfinite_or_out_of_range_maximum_keeps_original_path=True,
        original_probability_inverse_multiply_dP_score_gradient_and_every_dQ_MMA_PACK_unchanged=True,
        original_reader_writer_all_ports_CB_configs_and_credits_unchanged=True,
        extra_L1_or_DRAM_bytes=0, HOST_coordination_after_launch=0,
        component_or_full_training_acceptance=False)


class CausalDQZeroExponential(QueryPacketDQ):
    def program(self):
        return transform(super().program(), self.geometry, self.rows_per_packet)[0]

    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(SOURCE.read_bytes()).hexdigest()).encode()).hexdigest()

    def residency_proof(self):
        return transform(super().program(), self.geometry, self.rows_per_packet)[1]

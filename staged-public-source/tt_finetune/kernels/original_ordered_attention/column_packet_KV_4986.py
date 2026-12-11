"""Share setup across independent KV gradient columns, preserving K phases.

Adapt the qualified dQ column-packet mechanism to each existing independent
dK/dV row.  Unlike dQ, these contractions retain the original geometry-selected
phase (including K2) and the original query128 recurrence.  No reduction is
combined, reassociated or moved across an epoch.
"""
import copy,hashlib
from pathlib import Path
from .collapsed_causal_KV_prefix_4978 import CollapsedCausalKVPrefix,program as previous
from .resident_query_epoch_kv_3275 import once
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end
SOURCE=Path(__file__).resolve()


def program(plan):
    old,proof=previous(plan);p=copy.deepcopy(old);g=plan.geometry;dt=g.dimension//32
    if plan.row_capacity!=dt or not 1<=dt<=4:
        raise ValueError('KV_COLUMN_PACKET_REQUIRES_EXACT_HEAD_TILES_AND_AT_MOST4_FP32_DEST_TILES')
    c=p['kernels'][1]['cpp_source'];a=c.index('void gradient_mma(')
    start=c.rfind('template <',0,a);end=block_end(c,c.index('{',a));helper=c[start:end]
    helper=once(helper,'void gradient_mma(','void column_gradient_mma(')
    marker='    compute_kernel_hw_startup<SrcOrder::Reverse>(lhs,rhs,terminal);'
    helper=once(helper,marker,'    static_assert(!cast_terminal);\n'+marker)
    helper=helper.replace('matmul_block_init(lhs,rhs,0,1,1,phase_tiles)',
                          'matmul_block_init(lhs,rhs,0,dt,1,phase_tiles)')
    helper=once(helper,'matmul_block(lhs,rhs,left_tile,right_tile,0,0,1,1,phase_tiles)',
                       'matmul_block(lhs,rhs,left_tile,right_tile,0,0,dt,1,phase_tiles)')
    helper=once(helper,'copy_block_matmul_partials(previous,0,0,1)',
                       'copy_block_matmul_partials(previous,0,0,dt)')
    for cb in ('boundary_cb','full_cb','terminal_pack'):
        for op in ('cb_wait_front','cb_pop_front','cb_reserve_back','cb_push_back'):
            helper=helper.replace(f'{op}({cb},1)',f'{op}({cb},dt)')
        helper=helper.replace(f'pack_tile(0,{cb});',f'for(uint32_t column=0;column<dt;++column)pack_tile(column,{cb});')
    c=once(c,'void kernel_main() {',helper+'\nvoid kernel_main() {')
    kp,vp=g.k_phase('dk'),g.k_phase('dv')
    marker=f'''                        for(uint32_t d=0;d<dt;++d){{
                            gradient_mma<30,0,16,17,19,{kp},false>(0,query_lane*dt+d,inner);
                            gradient_mma<31,2,28,29,26,{vp},false>(0,query_lane*dt+d,inner);
                        }}'''
    replacement=f'''                        column_gradient_mma<30,0,16,17,19,{kp},false>(0,query_lane*dt,inner);
                        column_gradient_mma<31,2,28,29,26,{vp},false>(0,query_lane*dt,inner);'''
    c=once(c,marker,replacement);p['kernels'][1]['cpp_source']=c
    assert p['kernels'][0]==old['kernels'][0] and p['kernels'][2]==old['kernels'][2]
    assert {k:v for k,v in p.items()if k!='kernels'}=={k:v for k,v in old.items()if k!='kernels'}
    assert p['kernels'][1]['kernel_config']==old['kernels'][1]['kernel_config']
    return p,dict(proof,contract='KV_INDEPENDENT_OUTPUT_COLUMN_PACKET_WITH_ORIGINAL_K_PHASE_AND_QUERY_EPOCH_V1',
        independent_FP32_output_column_tiles=dt,maximum_FP32_DEST_tiles=4,
        original_K_phases=dict(dk=kp,dv=vp),original_MMA_partial_reload_and_all_nonzero_PACKs_preserved=True,
        no_additional_CB_DRAM_or_external_state=True,component_and_full_step_acceptance=False)


class ColumnPacketKV(CollapsedCausalKVPrefix):
    def program(self):return program(self)[0]
    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(SOURCE.read_bytes()).hexdigest()).encode()).hexdigest()

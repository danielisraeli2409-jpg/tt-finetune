"""Batch independent dQ output columns with unchanged per-key partial PACKs.

Up to four FP32 output tiles fit the already qualified bounded DEST packet.
Each column retains exactly the original K=1 MMA, alternating/boundary CB
choice, original TF32 or FP32 reload and both physical partial publications.
Only independent output columns share startup, acquire and PACK epochs.
"""
import copy
import hashlib
from pathlib import Path
from .causal_DQ_zero_exponential_4894 import CausalDQZeroExponential, once
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end

SOURCE=Path(__file__).resolve()


class ColumnPacketDQ(CausalDQZeroExponential):
    def program(self):
        original=super().program()
        g=self.geometry
        if g.dimension%32 or not 1<=g.dimension//32<=4 or g.k_phase('dq')!=1:
            raise ValueError('DQ_COLUMN_PACKET_REQUIRES_AT_MOST4_EXACT_HEAD_TILES_AND_ORIGINAL_K1')
        p=copy.deepcopy(original);source=p['kernels'][1]['cpp_source']
        at=source.index('void gradient_mma(')
        begin=source.rfind('template <',0,at)
        end=block_end(source,source.index('{',at))
        helper=source[begin:end]
        helper=once(helper,'void gradient_mma(','void column_gradient_mma(')
        marker='    compute_kernel_hw_startup<SrcOrder::Reverse>(lhs,rhs,terminal);'
        helper=once(helper,marker,'    static_assert(!cast_terminal && phase_tiles==1);\n'+marker)
        helper=helper.replace('matmul_block_init(lhs,rhs,0,1,1,phase_tiles)',
                              'matmul_block_init(lhs,rhs,0,dt,1,phase_tiles)')
        helper=once(helper,'matmul_block(lhs,rhs,left_tile,right_tile,0,0,1,1,phase_tiles)',
                           'matmul_block(lhs,rhs,left_tile,right_tile,0,0,dt,1,phase_tiles)')
        helper=once(helper,'copy_block_matmul_partials(previous,0,0,1)',
                           'copy_block_matmul_partials(previous,0,0,dt)')
        for cb in ('boundary_cb','full_cb','terminal_pack'):
            for operation in ('cb_wait_front','cb_pop_front','cb_reserve_back','cb_push_back'):
                helper=helper.replace(f'{operation}({cb},1)',f'{operation}({cb},dt)')
            helper=helper.replace(f'pack_tile(0,{cb});',f'for(uint32_t column=0;column<dt;++column)pack_tile(column,{cb});')
        source=once(source,'void kernel_main() {',helper+'\nvoid kernel_main() {')
        old='for(uint32_t d=0;d<dt;++d)gradient_mma<27,22,16,17,19,1u,false>(0,d,inner);'
        source=once(source,old,'column_gradient_mma<27,22,16,17,19,1u,false>(0,0,inner);')
        p['kernels'][1]['cpp_source']=source
        assert p['kernels'][0]==original['kernels'][0] and p['kernels'][2]==original['kernels'][2]
        assert p['kernels'][1]['kernel_config']==original['kernels'][1]['kernel_config']
        assert {k:v for k,v in p.items()if k!='kernels'}=={k:v for k,v in original.items()if k!='kernels'}
        return p

    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(SOURCE.read_bytes()).hexdigest()).encode()).hexdigest()

    def residency_proof(self):
        proof=super().residency_proof()
        return dict(proof,contract='BOUNDED_INDEPENDENT_DQ_COLUMN_PACKET_WITH_ORIGINAL_K1_PARTIAL_PACKS_V1',
            output_column_tiles=self.geometry.dimension//32,maximum_FP32_DEST_tiles=4,
            every_original_per_key_MMA_boundary_and_full_partial_publication_retained=True,
            original_partial_reload_formats_and_query_major_column_major_order_retained=True,
            independent_columns_share_startup_acquire_and_pack_epoch=True)

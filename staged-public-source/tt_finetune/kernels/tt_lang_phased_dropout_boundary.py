"""Exact separately packed FP32 probability-dropout fragments for native loops.

Preserves the qualified phased API boundary, not the private-L1 scalar contract.
"""
import struct


def scalar_bits(probability):
    return struct.unpack('<I', struct.pack('<f', 1. / (1. - probability)))[0]


def functional_fp32_gain_bits(probability):
    keep, = struct.unpack('<f', struct.pack('<f', 1. - probability))
    return struct.unpack('<I', struct.pack('<f', 1. / keep))[0]


def dropout_fragment(value, mask, intermediate, output, probability):
    """Each FIFO has one producer/consumer; both products publish separately."""
    if len({value, mask, intermediate, output}) != 4:
        raise ValueError('dropout stages require disjoint FIFO ownership')
    return f'''
    cb_wait_front({value},1);cb_wait_front({mask},1);
    unary_op_init_common({value},{intermediate});tile_regs_acquire();
    copy_tile_to_dst_init_short({value});copy_tile({value},0,0);
    copy_tile_to_dst_init_short_with_dt({value},{mask});copy_tile({mask},0,1);
    mul_binary_tile_init();mul_binary_tile(0,1,0);
    tile_regs_commit();cb_reserve_back({intermediate},1);tile_regs_wait();
    pack_reconfig_data_format({intermediate});pack_tile(0,{intermediate});
    tile_regs_release();cb_push_back({intermediate},1);
    cb_pop_front({value},1);cb_pop_front({mask},1);
    cb_wait_front({intermediate},1);compute_kernel_hw_startup({intermediate},{output});
    copy_tile_to_dst_init_short({intermediate});tile_regs_acquire();copy_tile({intermediate},0,0);
    binop_with_scalar_tile_init();{{volatile int32_t gain={scalar_bits(probability)}u;mul_unary_tile(0,gain);}}
    tile_regs_commit();cb_reserve_back({output},1);tile_regs_wait();
    pack_reconfig_data_format({output});pack_tile(0,{output});
    tile_regs_release();cb_push_back({output},1);cb_pop_front({intermediate},1);
'''




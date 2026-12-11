"""Existing finite-floor maximum tile operations shared by two-axis owners."""


def maximum_to_score(source, *, retire=True):
    body = f'''    cb_wait_front({source},1);compute_kernel_hw_startup({source},4);
    copy_tile_to_dst_init_short({source});tile_regs_acquire();copy_tile({source},0,0);
    fill_tile_init();fill_tile_bitcast(1,0xff7f0000u);
    binary_max_tile_init();binary_max_tile(0,1,0);
    tile_regs_commit();cb_reserve_back(4,1);tile_regs_wait();
    pack_reconfig_data_format(4);pack_tile(0,4);
    tile_regs_release();cb_push_back(4,1);'''
    return body + (f'cb_pop_front({source},1);' if retire else '') + '\n}\n\n'


def maximum_adjoint(gradient):
    # CB23 owns the pre-maximum score. The original register schedule
    # returns half the gradient at equality and zero strictly below it.
    return f'''    copy_tile_to_dst_init_short({gradient});tile_regs_acquire();copy_tile({gradient},0,0);
    copy_tile_to_dst_init_short_with_dt({gradient},23);copy_tile(23,0,1);
    fill_tile_init();fill_tile_bitcast(2,0xff7f0000u);
    eq_binary_tile_init();eq_binary_tile(1,2,3);
    // Four DST tiles only. Reuse floor slot2 after equality, not a fifth DST.
    copy_tile_to_dst_init_short_with_dt(23,{gradient});copy_tile({gradient},0,2);
    binop_with_scalar_tile_init();{{volatile int32_t half=0x3f000000u;mul_unary_tile(2,half);}}
    where_tile_init();where_tile<DataFormat::Float32>(3,2,0,0);
    fill_tile_init();fill_tile_bitcast(2,0xff7f0000u);
    lt_binary_tile_init();lt_binary_tile(1,2,3);
    fill_tile_init();fill_tile(2,0.f);
    where_tile_init();where_tile<DataFormat::Float32>(3,2,0,0);
'''

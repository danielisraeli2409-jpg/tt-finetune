    // Distinct actual FP32 ADD mask boundary. Do not replace +0/-inf with
    // Boolean selection, or silently substitute a BF16 score intermediate.
    cb_wait_front(3,1);cb_wait_front(5,1);
    unary_op_init_common(3,4);tile_regs_acquire();
    copy_tile_to_dst_init_short(3);copy_tile(3,0,0);
    copy_tile_to_dst_init_short_with_dt(3,5);copy_tile(5,0,1);
    add_binary_tile_init();add_binary_tile(0,1,0);
    tile_regs_commit();cb_reserve_back(4,1);tile_regs_wait();
    pack_reconfig_data_format(4);pack_tile(0,4);
    tile_regs_release();cb_push_back(4,1);cb_pop_front(3,1);cb_pop_front(5,1);
}


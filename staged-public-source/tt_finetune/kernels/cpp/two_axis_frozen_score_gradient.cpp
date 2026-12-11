void score_gradient() {
    cb_wait_front(24,1);cb_wait_front(12,1);cb_wait_front(25,1);cb_wait_front(23,1);
    unary_op_init_common(24,20);unary_bcast_init<BroadcastType::COL>(25,20);
    tile_regs_acquire();unary_bcast<BroadcastType::COL>(25,0,1);
    copy_tile_to_dst_init_short_with_dt(25,24);copy_tile(24,0,0);
    sub_binary_tile_init();sub_binary_tile(0,1,0);
    copy_tile_to_dst_init_short_with_dt(24,12);copy_tile(12,0,1);
    mul_binary_tile_init();mul_binary_tile(0,1,0);
    // Keep the observed full-FP32 VJP handoff before FP32 alpha.
    tile_regs_commit();cb_reserve_back(20,1);tile_regs_wait();
    pack_reconfig_data_format(20);pack_tile(0,20);
    tile_regs_release();cb_push_back(20,1);
    cb_pop_front(24,1);cb_pop_front(12,1);cb_pop_front(23,1);
    // The observed compiled frontend eliminates this BF16/F32 round trip.
    // Unrounded FP32 dS times FP32 alpha BEFORE the original FP32 dQ/dK
    // matmuls. Do not mask-overwrite dS or fold alpha into probabilities.
    cb_wait_front(20,1);compute_kernel_hw_startup(20,27);
    copy_tile_to_dst_init_short(20);tile_regs_acquire();copy_tile(20,0,0);
    binop_with_scalar_tile_init();{volatile int32_t scalar=@ALPHA_BITS@u;mul_unary_tile(0,scalar);}
    tile_regs_commit();cb_reserve_back(27,1);tile_regs_wait();
    pack_reconfig_data_format(27);pack_tile(0,27);
    tile_regs_release();cb_push_back(27,1);cb_pop_front(20,1);
}

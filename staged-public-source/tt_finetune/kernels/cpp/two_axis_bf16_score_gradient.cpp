void score_gradient() {
    cb_wait_front(24,1);cb_wait_front(12,1);cb_wait_front(25,1);cb_wait_front(23,1);
    unary_op_init_common(24,27);unary_bcast_init<BroadcastType::COL>(25,27);
    tile_regs_acquire();unary_bcast<BroadcastType::COL>(25,0,1);
    copy_tile_to_dst_init_short_with_dt(25,24);copy_tile(24,0,0);
    sub_binary_tile_init();sub_binary_tile(0,1,0);
    copy_tile_to_dst_init_short_with_dt(24,12);copy_tile(12,0,1);
    mul_binary_tile_init();mul_binary_tile(0,1,0);
    // Preserve the FP32 softmax-VJP pack before the separate cast. CB20 has
    // no other live consumer here: this profile's MMA terminals are BF16.
    tile_regs_commit();cb_reserve_back(20,1);tile_regs_wait();
    pack_reconfig_data_format(20);pack_tile(0,20);
    tile_regs_release();cb_push_back(20,1);
    cb_wait_front(20,1);compute_kernel_hw_startup(20,27);
    copy_tile_to_dst_init_short(20);tile_regs_acquire();copy_tile(20,0,0);
    // Additive mask has identity derivative, NOT a Boolean overwrite. The
    // actual softmax VJP is cast to BF16 before its BF16 dQ/dK matmuls.
    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit();cb_reserve_back(27,1);tile_regs_wait();
    pack_reconfig_data_format(27);pack_tile(0,27);
    tile_regs_release();cb_push_back(27,1);
    cb_pop_front(20,1);cb_pop_front(24,1);cb_pop_front(12,1);cb_pop_front(23,1);
}


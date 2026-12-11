    // Actual FP32 alpha multiplication has its own FP32 handoff. Reuse CB3
    // in place with its SAME compute producer/consumer, just like a carry;
    // neither reader nor writer is allowed to publish to this FIFO.
    cb_wait_front(3,1);compute_kernel_hw_startup(3,3);
    copy_tile_to_dst_init_short(3);tile_regs_acquire();copy_tile(3,0,0);
    binop_with_scalar_tile_init();{volatile int32_t scalar=@ALPHA_BITS@u;mul_unary_tile(0,scalar);}
    tile_regs_commit();tile_regs_wait();cb_pop_front(3,1);cb_reserve_back(3,1);
    pack_reconfig_data_format(3);pack_tile(0,3);
    tile_regs_release();cb_push_back(3,1);

    // First CB5 publication is the bitwise-broadcast FP32 frozen key bias.
    cb_wait_front(3,1);cb_wait_front(5,1);
    unary_op_init_common(3,3);tile_regs_acquire();copy_tile_to_dst_init_short(3);copy_tile(3,0,0);
    copy_tile_to_dst_init_short_with_dt(3,5);copy_tile(5,0,1);
    add_binary_tile_init();add_binary_tile(0,1,0);
    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit();tile_regs_wait();cb_pop_front(3,1);cb_pop_front(5,1);cb_reserve_back(3,1);
    pack_reconfig_data_format(3);pack_tile(0,3);
    tile_regs_release();cb_push_back(3,1);

    // Second CB5 publication is +0 or the exact finite BF16-min mask,
    // represented in FP32. Score was rounded to BF16 BEFORE this add; cast
    // the sum to BF16 again, then widen into the unchanged softmax FIFO.
    cb_wait_front(3,1);cb_wait_front(5,1);
    unary_op_init_common(3,4);tile_regs_acquire();copy_tile_to_dst_init_short(3);copy_tile(3,0,0);
    copy_tile_to_dst_init_short_with_dt(3,5);copy_tile(5,0,1);
    add_binary_tile_init();add_binary_tile(0,1,0);
    typecast_tile_init<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32,(uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit();cb_reserve_back(4,1);tile_regs_wait();
    pack_reconfig_data_format(4);pack_tile(0,4);
    tile_regs_release();cb_push_back(4,1);cb_pop_front(3,1);cb_pop_front(5,1);
}

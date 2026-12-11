    // Actual whole-block contract: BF16 QK terminal pack, BF16 additive
    // finite-min mask, BF16 sum pack, THEN FP32 softmax. This is not the
    // Boolean-where score/adjoint contract. In particular +0 joins preserve
    // the actual add semantics rather than retaining a negative score zero.
    cb_wait_front(3,1);cb_wait_front(5,1);
    compute_kernel_hw_startup(3,5,21);add_tiles_init(3,5);
    tile_regs_acquire();add_tiles(3,5,0,0,0);
    tile_regs_commit();cb_reserve_back(21,1);tile_regs_wait();
    pack_reconfig_data_format(21);pack_tile(0,21);
    tile_regs_release();cb_push_back(21,1);cb_pop_front(3,1);cb_pop_front(5,1);

    // The explicit BF16 pack above must precede this exact widening copy.
    cb_wait_front(21,1);compute_kernel_hw_startup(21,4);
    copy_tile_to_dst_init_short(21);tile_regs_acquire();copy_tile(21,0,0);
    tile_regs_commit();cb_reserve_back(4,1);tile_regs_wait();
    pack_reconfig_data_format(4);pack_tile(0,4);
    tile_regs_release();cb_push_back(4,1);cb_pop_front(21,1);
}


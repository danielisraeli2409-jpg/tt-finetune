// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Owned experimental full-FP32 statistics overrides; NOT model acceptance.
// Derived from the SDK helpers and unqualified candidate014 diagnostic.
// CB17 is separate scratch, never a matmul operand or storage alias.

template <PoolType pool_type, ReduceDim reduce_dim, uint32_t Sk_chunk_t = 1U>
void update_cur_row_max_value(
    uint32_t cb_attention_weights,
    uint32_t cb_identity_scaler,
    uint32_t cb_cur_max,
    uint32_t cb_prev_max,
    bool do_eltwise_max = false) {
    cb_wait_front(cb_attention_weights, Sk_chunk_t);

    constexpr uint32_t reduce_dst_idx = 0;
    constexpr uint32_t prev_max_dst_idx = 1U;
    reconfig_data_format(cb_attention_weights, cb_attention_weights);
    copy_tile_init(cb_attention_weights);
    tile_regs_acquire();
    for (uint32_t n = 0; n < Sk_chunk_t; ++n) {
        copy_tile(cb_attention_weights, n, n);
    }
    sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
    sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0, Sk_chunk_t, 1);

    if (do_eltwise_max) {
        cb_wait_front(cb_prev_max, onetile);
        copy_tile_to_dst_init_short_with_dt(cb_attention_weights, cb_prev_max);
        copy_tile(cb_prev_max, /* tile_idx */ 0, /* register idx */ prev_max_dst_idx);

        // find max value between current max and previous max
        binary_max_tile_init();
        binary_max_tile(reduce_dst_idx, prev_max_dst_idx, reduce_dst_idx, VectorMode::C);
    }
    tile_regs_commit();

    cb_reserve_back(cb_cur_max, onetile);
    tile_regs_wait();
    pack_reconfig_data_format(cb_cur_max);
    pack_tile(reduce_dst_idx, cb_cur_max);
    tile_regs_release();
    cb_push_back(cb_cur_max, onetile);
}

template <uint32_t scaler_fp32>
void update_exp_max_diff(uint32_t cb_prev_max_value, uint32_t cb_cur_max_value, uint32_t cb_exp_max_diff) {
    cb_wait_front(cb_prev_max_value, onetile);
    cb_wait_front(cb_cur_max_value, onetile);

    cb_reserve_back(cb_exp_max_diff, onetile);

    const uint32_t exp_max_diff_dst_idx = 0;
    reconfig_data_format(cb_prev_max_value, cb_prev_max_value);
    copy_tile_init(cb_prev_max_value);
    tile_regs_acquire();
    copy_tile(cb_prev_max_value,0,0);
    copy_tile_to_dst_init_short_with_dt(cb_prev_max_value,cb_cur_max_value);
    copy_tile(cb_cur_max_value,0,1);
    sub_binary_tile_init();
    sub_binary_tile(0,1,0);

    // First-column scaled exp: exp(scale * (prev_max - cur_max)).
    // Both max values are column vectors, so the result is a column vector —
    // only column 0 has data. Process 4× fewer SFPU iterations than full-tile exp.
    sdpa_exp_tile_first_column_scaled<scaler_fp32>(exp_max_diff_dst_idx);
    tile_regs_commit();

    tile_regs_wait();
    pack_reconfig_data_format(cb_exp_max_diff);
    pack_tile(exp_max_diff_dst_idx, cb_exp_max_diff);
    tile_regs_release();
    cb_push_back(cb_exp_max_diff, onetile);
}

void update_cur_exp_sum_inplace(uint32_t cb_prev_sum_exp, uint32_t cb_cur_sum_exp, uint32_t cb_exp_max_diff) {
    cb_wait_front(cb_prev_sum_exp, onetile);
    cb_wait_front(cb_cur_sum_exp, onetile);
    cb_wait_front(cb_exp_max_diff, onetile);

    const uint32_t exp_sum_dst_idx = 0;
    reconfig_data_format(cb_prev_sum_exp, cb_prev_sum_exp);
    copy_tile_init(cb_prev_sum_exp);
    tile_regs_acquire();
    copy_tile(cb_prev_sum_exp,0,0);
    copy_tile_to_dst_init_short_with_dt(cb_prev_sum_exp,cb_exp_max_diff);
    copy_tile(cb_exp_max_diff,0,1);
    mul_binary_tile_init();
    mul_binary_tile(0,1,0);

    // copy current sum exp to next register
    copy_tile_init(cb_cur_sum_exp);
    copy_tile(cb_cur_sum_exp, /* tile_idx */ 0, /* register idx */ exp_sum_dst_idx + 1U);

    // add to updated previous exp sum with current exp sum
    add_binary_tile_init();
    add_binary_tile(exp_sum_dst_idx, exp_sum_dst_idx + 1U, exp_sum_dst_idx);
    tile_regs_commit();

    tile_regs_wait();
    cb_pop_front(cb_cur_sum_exp, onetile);
    cb_reserve_back(cb_cur_sum_exp, onetile);
    pack_reconfig_data_format(cb_cur_sum_exp);
    pack_tile(exp_sum_dst_idx, cb_cur_sum_exp);
    tile_regs_release();
    cb_push_back(cb_cur_sum_exp, onetile);
}

void init_unary_bcast_col(uint32_t cb_col_vec) {
    reconfig_data_format(cb_col_vec,cb_col_vec);
    UNPACK((llk_unpack_hw_configure<DST_ACCUM_MODE>(cb_col_vec)));
    MATH((llk_math_hw_configure<DST_ACCUM_MODE>(cb_col_vec,cb_col_vec)));
    UNPACK((llk_unpack_A_init<BroadcastType::COL, false, EltwiseBinaryReuseDestType::NONE, true>(
        false, false, cb_col_vec)));
    MATH((llk_math_eltwise_unary_datacopy_init<ckernel::DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::COL>(
        cb_col_vec)));
}

template <uint32_t scaler_fp32, uint32_t Sk_chunk_t = 1U>
void apply_exp_inplace_and_find_exp_sum(uint32_t cb_attention_weights, uint32_t cb_cur_max, uint32_t cb_cur_exp_sum) {
    static_assert(Sk_chunk_t <= 4U, "FP32 DST has four tiles");
    constexpr uint32_t cb_raw = tt::CBIndex::c_17;
    constexpr uint32_t cb_mask = tt::CBIndex::c_6;
    cb_wait_front(cb_attention_weights, Sk_chunk_t);
    cb_wait_front(cb_raw, Sk_chunk_t);
    cb_wait_front(cb_cur_max, onetile);
    cb_wait_front(cb_mask, onetile);
    // CB7 is the existing single-buffered probability/MM operand. CB17 is
    // independent raw-score storage and stays published until fully consumed.
    cb_pop_front(cb_attention_weights, Sk_chunk_t);
    cb_reserve_back(cb_attention_weights, Sk_chunk_t);
    cb_reserve_back(cb_cur_exp_sum, onetile);
    for (uint32_t n=0; n<Sk_chunk_t; ++n) {
        reconfig_data_format(cb_raw,cb_raw);
        copy_tile_init(cb_raw);
        tile_regs_acquire();
        copy_tile(cb_raw,n,0);
        init_unary_bcast_col(cb_cur_max);
        unary_bcast<BroadcastType::COL>(cb_cur_max,0,1);
        unary_bcast_uninit<BroadcastType::COL>(cb_cur_max);
        sub_binary_tile_init();
        sub_binary_tile(0,1,0);
        sdpa_exp_tile_scaled<scaler_fp32>(0);
        // Keep the full FP32 probability in DST0 for its original MM pack.
        // Reduce a bit-preserving DST copy, not a Tf32 reread from CB7.
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0,2);
        sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(2);
        reconfig_data_format_srca(cb_mask);
        copy_tile_init(cb_mask);
        copy_tile(cb_mask,0,3);
        mask_tile_init();
        mask_tile(2,3);
        tile_regs_commit(); tile_regs_wait();
        pack_reconfig_data_format(cb_attention_weights);
        pack_reconfig_l1_acc(false);
        pack_tile<true>(0,cb_attention_weights,n);
        pack_reconfig_data_format(cb_cur_exp_sum);
        pack_reconfig_l1_acc(n>0);
        pack_tile<true>(2,cb_cur_exp_sum,0);
        tile_regs_release();
    }
    pack_reconfig_l1_acc(false);
    cb_push_back(cb_attention_weights,Sk_chunk_t);
    cb_push_back(cb_cur_exp_sum,onetile);
    cb_pop_front(cb_raw,Sk_chunk_t);
}

void apply_softmax_statistics_on_dst(const uint32_t scores_reg, const uint32_t cb_intermediates,
    const uint32_t cb_attention_weights) {
    const uint32_t lse_reg=scores_reg+1U;
    reconfig_data_format_srca(cb_intermediates);
    UNPACK((llk_unpack_hw_configure<DST_ACCUM_MODE>(cb_intermediates)));
    MATH((llk_math_hw_configure<DST_ACCUM_MODE>(cb_intermediates,cb_intermediates)));
    UNPACK((llk_unpack_A_init<BroadcastType::COL,false,EltwiseBinaryReuseDestType::NONE,true>(
        false,false,cb_intermediates)));
    MATH((llk_math_eltwise_unary_datacopy_init<ckernel::DataCopyType::A2D,DST_ACCUM_MODE,BroadcastType::COL>(
        cb_intermediates)));
    unary_bcast<BroadcastType::COL>(cb_intermediates,0,lse_reg);
    unary_bcast_uninit<BroadcastType::COL>(cb_intermediates);
    sub_binary_tile_init();
    sub_binary_tile(scores_reg,lse_reg,scores_reg);
    sdpa_exp_tile_init();
    sdpa_exp_tile(scores_reg);
    // The full-FP32 broadcast configured both sources. Restore the existing
    // Tf32 probability/MM operand before the following FPU transpose.
    reconfig_data_format_srcb(cb_attention_weights);
}

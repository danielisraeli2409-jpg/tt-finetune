// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Experimental owned cancellation-safe subtraction, derived from SDK dS.
// U retains the original BF16 forward-output / native reduction contract.

void compute_grad_scores(
    const uint32_t cb_grad_attn_weights,
    const uint32_t cb_attention_weights,
    const uint32_t cb_u_scalar_row,
    const uint32_t scaler_bits,
    const uint32_t cb_grad_scores) {
    cb_wait_front(cb_grad_attn_weights, onetile);
    cb_wait_front(cb_u_scalar_row, onetile);
    tile_regs_acquire();

    // Both operands have FP32 storage. Do not truncate them separately to
    // Tf32 before cancellation; subtract the full A2D words with SFPU.
    reconfig_data_format(cb_grad_attn_weights, cb_grad_attn_weights);
    copy_tile_init(cb_grad_attn_weights);
    copy_tile(cb_grad_attn_weights, 0, 0);
    reconfig_data_format_srca(cb_u_scalar_row);
    UNPACK((llk_unpack_hw_configure<DST_ACCUM_MODE>(cb_u_scalar_row)));
    MATH((llk_math_hw_configure<DST_ACCUM_MODE>(cb_u_scalar_row, cb_u_scalar_row)));
    UNPACK((llk_unpack_A_init<BroadcastType::COL, false, EltwiseBinaryReuseDestType::NONE, true>(
        false, false, cb_u_scalar_row)));
    MATH((llk_math_eltwise_unary_datacopy_init<ckernel::DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::COL>(
        cb_u_scalar_row)));
    unary_bcast<BroadcastType::COL>(cb_u_scalar_row, 0, 1);
    unary_bcast_uninit<BroadcastType::COL>(cb_u_scalar_row);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);

    // Preserve the existing probability unpack/matmul contract.
    copy_tile_to_dst_init_short_with_dt(cb_u_scalar_row, cb_attention_weights, 0);
    copy_tile(cb_attention_weights, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, scaler_bits);
    // Restore the normal Tf32 MM operand state before the next matmul.
    reconfig_data_format_srcb(cb_grad_scores);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_grad_scores, onetile);
    pack_reconfig_data_format(cb_grad_attn_weights, cb_grad_scores);
    pack_tile(0, cb_grad_scores);
    tile_regs_release();
    cb_push_back(cb_grad_scores, onetile);
}

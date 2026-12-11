// Exact BF16 RoPE boundaries followed by the TTNN-style causal QK schedule.

#define FP32_DEST_ACC_EN 1

#include <cstdint>
#include <type_traits>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/dataflow/circular_buffer.h"

ALWI void add_tiles_bf16(
    uint32_t left, uint32_t right, uint32_t left_tile,
    uint32_t right_tile, uint32_t destination) {
    UNPACK((llk_unpack_AB(left, right, left_tile, right_tile)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD, BroadcastType::NONE, false,
          MathFidelity::LoFi, EltwiseBinaryReuseDestType::NONE>(
        left, right, destination, false)));
}
ALWI void tile_regs_commit_bf16() {
    MATH((llk_math_dest_section_done<false>()));
}
ALWI void pack_reconfig_data_format_bf16(uint32_t cb) {
    PACK((llk_pack_reconfig_data_format<false>(cb)));
}
template <bool OutOfOrder = false>
ALWI void pack_tile_bf16(
    uint32_t source, uint32_t cb, uint32_t output_tile = 0) {
    PACK((llk_pack<false, OutOfOrder, PackMode::Default>(
        source, cb, output_tile)));
}
ALWI void tile_regs_release_bf16() {
    PACK((llk_pack_dest_section_done<false>()));
}

namespace {

template <uint32_t Op, bool Negate = false>
FORCE_INLINE void bf16_binary_one(
    uint32_t left_id, uint32_t right_id, uint32_t output_id,
    uint32_t left_tile, uint32_t right_tile) {
    CircularBuffer left(left_id), right(right_id), output(output_id);
    left.wait_front(left_tile + 1); right.wait_front(right_tile + 1);
    output.reserve_back(1);
    unary_op_init_common(left_id, output_id);
    if constexpr (Op == 0) mul_binary_tile_init();
    else if constexpr (Op == 1) sub_binary_tile_init();
    else add_binary_tile_init();
    tile_regs_acquire();
    copy_tile_to_dst_init_short_with_dt(right_id, left_id);
    copy_tile(left_id, left_tile, 0);
    copy_tile_to_dst_init_short_with_dt(left_id, right_id);
    copy_tile(right_id, right_tile, 1);
    if constexpr (Op == 0) mul_binary_tile(0, 1, 0);
    else if constexpr (Op == 1) sub_binary_tile(0, 1, 0);
    else add_binary_tile(0, 1, 0);
    if constexpr (Negate) {
        binop_with_scalar_tile_init();
        { volatile int32_t minus_one = 0xbf800000u; mul_unary_tile(0, minus_one); }
    }
    typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit(); tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id)));
    pack_tile(0, output_id);
    tile_regs_release(); output.push_back(1);
}

template <uint32_t Op, bool ExplicitTypecast = true>
FORCE_INLINE void bf16_binary_one_indexed(
    uint32_t left_id, uint32_t right_id, uint32_t output_id,
    uint32_t tile) {
    CircularBuffer left(left_id), right(right_id), output(output_id);
    left.wait_front(tile + 1); right.wait_front(tile + 1);
    output.reserve_back(1);
    unary_op_init_common(left_id, output_id);
    if constexpr (Op == 1) sub_binary_tile_init(); else add_binary_tile_init();
    tile_regs_acquire();
    copy_tile_to_dst_init_short_with_dt(right_id, left_id); copy_tile(left_id, tile, 0);
    copy_tile_to_dst_init_short_with_dt(left_id, right_id); copy_tile(right_id, tile, 1);
    if constexpr (Op == 1) sub_binary_tile(0, 1, 0); else add_binary_tile(0, 1, 0);
    if constexpr (ExplicitTypecast) {
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
    }
    tile_regs_commit(); tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id)));
    pack_tile(0, output_id);
    tile_regs_release(); output.push_back(1);
}

FORCE_INLINE void copy_tiles_preserve(
    uint32_t input_id, uint32_t output_id, uint32_t tiles) {
    CircularBuffer input(input_id), output(output_id);
    input.wait_front(tiles); output.reserve_back(tiles);
    compute_kernel_hw_startup(input_id, output_id);
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        tile_regs_acquire(); copy_tile_init(input_id); copy_tile(input_id, tile, 0);
        tile_regs_commit(); tile_regs_wait();
        PACK((pack_reconfig_data_format(output_id)));
        pack_tile<true>(0, output_id, tile); tile_regs_release();
    }
    output.push_back(tiles);
}

FORCE_INLINE void add_bf16_destination_mode(
    uint32_t left_id, uint32_t right_id, uint32_t output_id,
    uint32_t tiles) {
    CircularBuffer left(left_id), right(right_id), output(output_id);
    left.wait_front(tiles); right.wait_front(tiles);
    add_tiles_init(left_id, right_id);
    disable_fp32_dest_acc();
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        output.reserve_back(1); tile_regs_acquire();
        add_tiles_bf16(left_id, right_id, tile, tile, 0);
        tile_regs_commit_bf16(); tile_regs_wait();
        pack_reconfig_data_format_bf16(output_id);
        pack_tile_bf16(0, output_id);
        tile_regs_release_bf16(); output.push_back(1);
    }
    enable_fp32_dest_acc();
}

FORCE_INLINE void rope_tile_fused(
    uint32_t value_id, uint32_t cosine_id, uint32_t sine_id,
    uint32_t output_id, uint32_t tile, uint32_t peer, bool subtract) {
    CircularBuffer value(value_id), cosine(cosine_id), sine(sine_id), output(output_id);
    value.wait_front((tile > peer ? tile : peer) + 1);
    cosine.wait_front(tile + 1); sine.wait_front(tile + 1);
    output.reserve_back(1);
    unary_op_init_common(value_id, output_id);
    mul_binary_tile_init();
    tile_regs_acquire();
    copy_tile_to_dst_init_short_with_dt(cosine_id, value_id);
    copy_tile(value_id, tile, 0);
    copy_tile_to_dst_init_short_with_dt(value_id, cosine_id);
    copy_tile(cosine_id, tile, 1);
    mul_binary_tile(0, 1, 0);
    copy_tile_to_dst_init_short_with_dt(sine_id, value_id);
    copy_tile(value_id, peer, 1);
    copy_tile_to_dst_init_short_with_dt(value_id, sine_id);
    copy_tile(sine_id, tile, 2);
    mul_binary_tile(1, 2, 1);
    if (subtract) {
        sub_binary_tile_init(); sub_binary_tile(0, 1, 0);
    } else {
        add_binary_tile_init(); add_binary_tile(0, 1, 0);
    }
    typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit(); tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id))); pack_tile(0, output_id);
    tile_regs_release(); output.push_back(1);
}

FORCE_INLINE void scale_bf16(
    uint32_t input_id, uint32_t output_id, uint32_t tiles, uint32_t scale_bits) {
    CircularBuffer input(input_id), output(output_id);
    input.wait_front(tiles); output.reserve_back(tiles);
    init_sfpu(input_id, output_id);
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        tile_regs_acquire(); copy_tile_init(input_id); copy_tile(input_id, tile, 0);
        binop_with_scalar_tile_init();
        { volatile int32_t scalar = scale_bits; mul_unary_tile(0, scalar); }
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
        tile_regs_commit(); tile_regs_wait();
        PACK((pack_reconfig_data_format(output_id))); pack_tile<true>(0, output_id, tile);
        tile_regs_release();
    }
    output.push_back(tiles); input.pop_front(tiles);
}

FORCE_INLINE void bf16_tiles_to_fp32(
    uint32_t input_id, uint32_t output_id, uint32_t tiles) {
    CircularBuffer input(input_id), output(output_id);
    input.wait_front(tiles); output.reserve_back(tiles);
    compute_kernel_hw_startup(input_id, output_id);
    copy_tile_to_dst_init_short(input_id);
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        tile_regs_acquire();
        copy_tile(input_id, tile, 0);
        typecast_tile_init<
            static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float16_b),
            static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float32)>();
        typecast_tile<
            static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float16_b),
            static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float32)>(0);
        tile_regs_commit(); tile_regs_wait();
        PACK((pack_reconfig_data_format(output_id)));
        pack_tile<true>(0, output_id, tile);
        tile_regs_release();
    }
    output.push_back(tiles);
}

FORCE_INLINE void transpose_bf16_tiles_to_fp32(
    uint32_t input_id, uint32_t output_id,
    uint32_t row_tiles, uint32_t column_tiles) {
    const uint32_t tiles = row_tiles * column_tiles;
    CircularBuffer input(input_id), output(output_id);
    input.wait_front(tiles); output.reserve_back(tiles);
    transpose_init(input_id);
    for (uint32_t column = 0; column < column_tiles; ++column) {
        for (uint32_t row = 0; row < row_tiles; ++row) {
            const uint32_t source = row * column_tiles + column;
            const uint32_t target = column * row_tiles + row;
            tile_regs_acquire();
            transpose_tile(input_id, source, 0);
            typecast_tile_init<
                static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float16_b),
                static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float32)>();
            typecast_tile<
                static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float16_b),
                static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float32)>(0);
            tile_regs_commit(); tile_regs_wait();
            PACK((pack_reconfig_data_format(output_id)));
            pack_tile<true>(0, output_id, target);
            tile_regs_release();
        }
    }
    output.push_back(tiles);
}

FORCE_INLINE void reorder_bf16_tiles_to_fp32_for_transposed_matmul(
    uint32_t input_id, uint32_t output_id,
    uint32_t row_tiles, uint32_t column_tiles) {
    // Match transpose_b=True in TTNN's matmul reader: reorder the matrix into
    // K-major tile order, but leave each tile untransposed.  matmul_init(...,
    // true) performs the within-tile transpose in the unpack path.  A
    // standalone transpose_tile is logically equivalent but changes the
    // Blackhole dot-product issue schedule and therefore the FP32 QK bits.
    const uint32_t tiles = row_tiles * column_tiles;
    CircularBuffer input(input_id), output(output_id);
    input.wait_front(tiles); output.reserve_back(tiles);
    compute_kernel_hw_startup(input_id, output_id);
    copy_tile_to_dst_init_short(input_id);
    for (uint32_t column = 0; column < column_tiles; ++column) {
        for (uint32_t row = 0; row < row_tiles; ++row) {
            const uint32_t source = row * column_tiles + column;
            const uint32_t target = column * row_tiles + row;
            tile_regs_acquire();
            copy_tile(input_id, source, 0);
            typecast_tile_init<
                static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float16_b),
                static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float32)>();
            typecast_tile<
                static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float16_b),
                static_cast<std::underlying_type_t<DataFormat>>(DataFormat::Float32)>(0);
            tile_regs_commit(); tile_regs_wait();
            PACK((pack_reconfig_data_format(output_id)));
            pack_tile<true>(0, output_id, target);
            tile_regs_release();
        }
    }
    output.push_back(tiles);
}

template <bool Multiply>
FORCE_INLINE void fp32_binary_tiles(
    uint32_t left_id, uint32_t right_id, uint32_t output_id,
    uint32_t tiles, bool broadcast_right) {
    CircularBuffer left(left_id), right(right_id), output(output_id);
    left.wait_front(tiles);
    right.wait_front(broadcast_right ? 1 : tiles);
    output.reserve_back(tiles);
    binary_op_init_common(left_id, right_id, output_id);
    if constexpr (Multiply) mul_tiles_init(left_id, right_id);
    else add_tiles_init(left_id, right_id);
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        tile_regs_acquire();
        if constexpr (Multiply)
            mul_tiles(left_id, right_id, tile, broadcast_right ? 0 : tile, 0);
        else
            add_tiles(left_id, right_id, tile, broadcast_right ? 0 : tile, 0);
        tile_regs_commit(); tile_regs_wait();
        PACK((pack_reconfig_data_format(output_id)));
        pack_tile<true>(0, output_id, tile);
        tile_regs_release();
    }
    output.push_back(tiles);
    left.pop_front(tiles);
    if (!broadcast_right) right.pop_front(tiles);
}

}  // namespace

void kernel_main() {
    WAYPOINT("AFC0");
    constexpr uint32_t cb_q = 0, cb_q_cos = 1, cb_q_sin = 2;
    constexpr uint32_t cb_k = 3, cb_k_cos = 4, cb_k_sin = 5;
    constexpr uint32_t cb_q_cos_product = 6, cb_q_sin_product = 7;
    constexpr uint32_t cb_q_rotated = 8, cb_q_saved = 9;
    constexpr uint32_t cb_k_cos_product = 10, cb_k_sin_product = 11;
    constexpr uint32_t cb_k_rotated = 12, cb_k_saved = 13;
    constexpr uint32_t cb_kt = 14, cb_score = 15, cb_scaled = 16;
    constexpr uint32_t cb_mask = 17, cb_masked = 18;
    constexpr uint32_t cb_qk_partial = 19;
    constexpr uint32_t cb_k_bank1 = 20, cb_k_cos_bank1 = 21;
    constexpr uint32_t cb_k_sin_bank1 = 22;
    constexpr uint32_t cb_k_cos_product_bank1 = 23;
    constexpr uint32_t cb_k_sin_product_bank1 = 24;
    constexpr uint32_t cb_k_rotated_bank1 = 25;
    constexpr uint32_t cb_k_saved_bank1 = 26;
    constexpr uint32_t cb_kt_bank1 = 27;
    constexpr uint32_t seq_tiles = @SEQ_TILES@, dim_tiles = @DIM_TILES@;
    constexpr uint32_t jobs = @QUERY_HEADS@ * seq_tiles;
    constexpr uint32_t scale_bits = @SCALE_BITS@;
    constexpr uint32_t vector_bank0_tiles = @VECTOR_BANK0_TILES@;
    constexpr uint32_t vector_bank1_tiles = @VECTOR_BANK1_TILES@;
    const uint32_t node = get_absolute_logical_y() * 11 + get_absolute_logical_x();
    if (node >= jobs) return;
    static_assert(dim_tiles % 2 == 0, "RoPE requires two equal head halves");
    static_assert(
        vector_bank0_tiles % dim_tiles == 0,
        "K bank boundary must preserve complete RoPE head rows");
    constexpr uint32_t half_dim_tiles = dim_tiles / 2;

    for (uint32_t dim = 0; dim < dim_tiles; ++dim) {
        bf16_binary_one<0>(cb_q, cb_q_cos, cb_q_cos_product, dim, dim);
        const uint32_t peer = dim < half_dim_tiles
            ? dim + half_dim_tiles : dim - half_dim_tiles;
        if (dim < half_dim_tiles)
            bf16_binary_one<0, true>(cb_q, cb_q_sin, cb_q_sin_product, peer, dim);
        else
            bf16_binary_one<0>(cb_q, cb_q_sin, cb_q_sin_product, peer, dim);
    }
    add_bf16_destination_mode(
        cb_q_cos_product, cb_q_sin_product, cb_q_rotated, dim_tiles);
    copy_tiles_preserve(cb_q_rotated, cb_q_saved, dim_tiles);
    CircularBuffer q(cb_q), qcos(cb_q_cos), qsin(cb_q_sin);
    CircularBuffer qcosp(cb_q_cos_product), qsinp(cb_q_sin_product);
    q.pop_front(dim_tiles); qcos.pop_front(dim_tiles); qsin.pop_front(dim_tiles);
    qcosp.pop_front(dim_tiles); qsinp.pop_front(dim_tiles);

    constexpr uint32_t vector_tiles = seq_tiles * dim_tiles;
    for (uint32_t tile = 0; tile < vector_bank0_tiles; ++tile) {
        const uint32_t dim = tile % dim_tiles;
        const uint32_t peer = tile - dim + (
            dim < half_dim_tiles
                ? dim + half_dim_tiles : dim - half_dim_tiles);
        bf16_binary_one<0>(cb_k, cb_k_cos, cb_k_cos_product, tile, tile);
        if (dim < half_dim_tiles)
            bf16_binary_one<0, true>(cb_k, cb_k_sin, cb_k_sin_product, peer, tile);
        else
            bf16_binary_one<0>(cb_k, cb_k_sin, cb_k_sin_product, peer, tile);
    }
    add_bf16_destination_mode(
        cb_k_cos_product, cb_k_sin_product, cb_k_rotated,
        vector_bank0_tiles);
    copy_tiles_preserve(
        cb_k_rotated, cb_k_saved, vector_bank0_tiles);
#if @VECTOR_BANKED@
    for (uint32_t tile = 0; tile < vector_bank1_tiles; ++tile) {
        const uint32_t global_tile = vector_bank0_tiles + tile;
        const uint32_t dim = global_tile % dim_tiles;
        const uint32_t peer = tile - dim + (
            dim < half_dim_tiles
                ? dim + half_dim_tiles : dim - half_dim_tiles);
        bf16_binary_one<0>(
            cb_k_bank1, cb_k_cos_bank1,
            cb_k_cos_product_bank1, tile, tile);
        if (dim < half_dim_tiles)
            bf16_binary_one<0, true>(
                cb_k_bank1, cb_k_sin_bank1,
                cb_k_sin_product_bank1, peer, tile);
        else
            bf16_binary_one<0>(
                cb_k_bank1, cb_k_sin_bank1,
                cb_k_sin_product_bank1, peer, tile);
    }
    add_bf16_destination_mode(
        cb_k_cos_product_bank1, cb_k_sin_product_bank1,
        cb_k_rotated_bank1, vector_bank1_tiles);
    copy_tiles_preserve(
        cb_k_rotated_bank1, cb_k_saved_bank1,
        vector_bank1_tiles);
#endif
    CircularBuffer k(cb_k), kcos(cb_k_cos), ksin(cb_k_sin);
    CircularBuffer kcosp(cb_k_cos_product), ksinp(cb_k_sin_product);
    k.pop_front(vector_bank0_tiles); kcos.pop_front(vector_bank0_tiles);
    ksin.pop_front(vector_bank0_tiles);
    kcosp.pop_front(vector_bank0_tiles); ksinp.pop_front(vector_bank0_tiles);
#if @VECTOR_BANKED@
    CircularBuffer k1(cb_k_bank1), kcos1(cb_k_cos_bank1), ksin1(cb_k_sin_bank1);
    CircularBuffer kcosp1(cb_k_cos_product_bank1), ksinp1(cb_k_sin_product_bank1);
    k1.pop_front(vector_bank1_tiles); kcos1.pop_front(vector_bank1_tiles);
    ksin1.pop_front(vector_bank1_tiles);
    kcosp1.pop_front(vector_bank1_tiles); ksinp1.pop_front(vector_bank1_tiles);
#endif

#if @FP32_CANONICAL_ATTENTION@
    // Canonical model path: RoPE is packed to BF16, then Q/K are promoted to
    // FP32.  QK remains FP32 and receives the 1/sqrt(D) scale and causal mask
    // before softmax.  These rounding boundaries are observable in the
    // untouched lowered training graph.
    constexpr uint32_t cb_q_fp32 = 19, cb_kt_fp32 = 20;
    constexpr uint32_t cb_raw_score_fp32 = 23, cb_qk_partial_fp32 = 30;
    constexpr uint32_t cb_score_scale_fp32 = 28;
    bf16_tiles_to_fp32(cb_q_rotated, cb_q_fp32, dim_tiles);
    reorder_bf16_tiles_to_fp32_for_transposed_matmul(
        cb_k_rotated, cb_kt_fp32, seq_tiles, dim_tiles);
    CircularBuffer qrot(cb_q_rotated), krot(cb_k_rotated);
    qrot.pop_front(dim_tiles); krot.pop_front(vector_tiles);

    CircularBuffer q32(cb_q_fp32), kt32(cb_kt_fp32);
    CircularBuffer raw_score(cb_raw_score_fp32);
    q32.wait_front(dim_tiles); kt32.wait_front(vector_tiles);

    // TTNN's simple-BMM reader does not expose a resident matrix to the
    // compute RISC.  It streams one Q tile and one K^T tile for every output
    // tile, and bmm.cpp always consumes tile zero before popping both FIFOs.
    // Reproduce that queue-visible contract explicitly.  This is intentionally
    // a correctness-first schedule; once qualified, the duplicate stream can
    // be produced by the data-movement RISC without changing the arithmetic
    // program.
    for (uint32_t n = 0; n < seq_tiles; ++n) {
        for (uint32_t phase = 0; phase < dim_tiles; ++phase) {
            q32.reserve_back(1);
            compute_kernel_hw_startup(cb_q_fp32, cb_q_fp32);
            tile_regs_acquire();
            copy_tile_init(cb_q_fp32);
            copy_tile(cb_q_fp32, phase, 0);
            tile_regs_commit();
            tile_regs_wait();
            PACK((pack_reconfig_data_format(cb_q_fp32)));
            pack_tile(0, cb_q_fp32);
            tile_regs_release();
            q32.push_back(1);

            kt32.reserve_back(1);
            compute_kernel_hw_startup(cb_kt_fp32, cb_kt_fp32);
            tile_regs_acquire();
            copy_tile_init(cb_kt_fp32);
            copy_tile(cb_kt_fp32, phase * seq_tiles + n, 0);
            tile_regs_commit();
            tile_regs_wait();
            PACK((pack_reconfig_data_format(cb_kt_fp32)));
            pack_tile(0, cb_kt_fp32);
            tile_regs_release();
            kt32.push_back(1);
        }
    }
    q32.pop_front(dim_tiles);
    kt32.pop_front(vector_tiles);

    // The accepted all-DRAM QK selects TTNN's 2-D large-block factory with
    // in0_block_w=1.  With two K tiles it packs the first FP32 partial to L1,
    // reloads it into DEST, then issues the second block and packs the final
    // FP32 tile.  Keeping both K products invisibly in DEST is mathematically
    // equivalent but not bit-exact on Blackhole.
    compute_kernel_hw_startup<SrcOrder::Reverse>(
        cb_q_fp32, cb_kt_fp32, cb_qk_partial_fp32);
    matmul_block_init(
        cb_q_fp32, cb_kt_fp32, true, 1, 1, 1);
    CircularBuffer qk_partial(cb_qk_partial_fp32);
    for (uint32_t n = 0; n < seq_tiles; ++n) {
        for (uint32_t phase = 0; phase < dim_tiles; ++phase) {
            tile_regs_acquire();
            if (phase > 0) {
                copy_tile_to_dst_init_short_with_dt(
                    cb_kt_fp32, cb_qk_partial_fp32);
                qk_partial.wait_front(1);
                copy_block_matmul_partials(
                    cb_qk_partial_fp32, 0, 0, 1);
                qk_partial.pop_front(1);
                reconfig_data_format_srca(
                    cb_qk_partial_fp32, cb_kt_fp32);
                matmul_block_init(
                    cb_q_fp32, cb_kt_fp32, true, 1, 1, 1);
            }
            q32.wait_front(1);
            kt32.wait_front(1);
            matmul_block(
                cb_q_fp32, cb_kt_fp32, 0, 0, 0,
                true, 1, 1, 1);
            q32.pop_front(1);
            kt32.pop_front(1);
            tile_regs_commit();
            const bool last = phase + 1 == dim_tiles;
            if (last) raw_score.reserve_back(1);
            else qk_partial.reserve_back(1);
            tile_regs_wait();
            const uint32_t target =
                last ? cb_raw_score_fp32 : cb_qk_partial_fp32;
            PACK((pack_reconfig_data_format(target)));
            pack_tile_block(0, target, 1);
            tile_regs_release();
            if (last) raw_score.push_back(1);
            else qk_partial.push_back(1);
        }
    }
#if @PUBLISH_RAW_SCORE_CHECKPOINT@ && !@CANONICAL_POW2_SCALE@
    // The writer copies CB23's exact bytes into the checkpoint arena.  CB16
    // is unused by this FP32 prefix and carries one completion credit so the
    // compute RISC cannot consume/recycle raw_score during that NoC write.
    CircularBuffer raw_checkpoint_ack(cb_scaled);
    raw_checkpoint_ack.wait_front(1);
    raw_checkpoint_ack.pop_front(1);
#endif
    WAYPOINT("AFC1");
#if @CANONICAL_POW2_SCALE@
    // The data-movement RISC reproduces TTNN's raw FP32 scalar-multiply bits
    // in place in CB23. CB16 is only a completion credit. Keeping compute as
    // CB23's consumer preserves the unpack counter for its later exponential
    // FIFO epoch.
    CircularBuffer scale_complete_ack(16);
    scale_complete_ack.wait_front(1);
    scale_complete_ack.pop_front(1);
    bf16_tiles_to_fp32(cb_mask, cb_q_fp32, seq_tiles);
    CircularBuffer mask_bf16(cb_mask); mask_bf16.pop_front(seq_tiles);
    fp32_binary_tiles<false>(
        cb_raw_score_fp32, cb_q_fp32, cb_masked, seq_tiles, false);
    WAYPOINT("AFC2");
#else
    // Match TTNN's explicit FP32 multiply, BF16->FP32 mask conversion and
    // FP32 add operations. A scalar SFPU shortcut rounds differently.
    fp32_binary_tiles<true>(
        cb_raw_score_fp32, cb_score_scale_fp32, cb_kt_fp32,
        seq_tiles, true);
    bf16_tiles_to_fp32(cb_mask, cb_q_fp32, seq_tiles);
    CircularBuffer mask_bf16(cb_mask); mask_bf16.pop_front(seq_tiles);
    fp32_binary_tiles<false>(
        cb_kt_fp32, cb_q_fp32, cb_masked, seq_tiles, false);
    WAYPOINT("AFC2");
    CircularBuffer score_scale(cb_score_scale_fp32);
    score_scale.pop_front(1);
#endif
#else
    CircularBuffer krot(cb_k_rotated), kt(cb_kt);
    krot.wait_front(vector_bank0_tiles); kt.reserve_back(vector_bank0_tiles);
#if @VECTOR_BANKED@
    CircularBuffer krot1(cb_k_rotated_bank1), kt1(cb_kt_bank1);
    krot1.wait_front(vector_bank1_tiles); kt1.reserve_back(vector_bank1_tiles);
#endif
    // The TTNN BMM reader reorders K into K-major blocks but deliberately
    // leaves each tile untransposed; IN1_TRANSPOSE_TILE performs the tile
    // transpose inside the matmul unpack path.  Materializing K^T with the
    // standalone transpose kernel changes the LLK dot-product issue schedule
    // even though the logical BF16 values compare equal.
    compute_kernel_hw_startup(cb_k_rotated, cb_kt);
    for (uint32_t dim = 0; dim < dim_tiles; ++dim) {
        for (uint32_t token = 0; token < seq_tiles; ++token) {
            const uint32_t source = token * dim_tiles + dim;
            const uint32_t target = dim * seq_tiles + token;
            const bool source_second = source >= vector_bank0_tiles;
            const bool target_second = target >= vector_bank0_tiles;
            const uint32_t source_local = source_second
                ? source - vector_bank0_tiles : source;
            const uint32_t target_local = target_second
                ? target - vector_bank0_tiles : target;
            tile_regs_acquire();
            if (source_second) {
                copy_tile_init(cb_k_rotated_bank1);
                copy_tile(cb_k_rotated_bank1, source_local, 0);
            } else {
                copy_tile_init(cb_k_rotated);
                copy_tile(cb_k_rotated, source_local, 0);
            }
            tile_regs_commit(); tile_regs_wait();
            if (target_second) {
                PACK((pack_reconfig_data_format(cb_kt_bank1)));
                pack_tile<true>(0, cb_kt_bank1, target_local);
            } else {
                PACK((pack_reconfig_data_format(cb_kt)));
                pack_tile<true>(0, cb_kt, target_local);
            }
            tile_regs_release();
        }
    }
    kt.push_back(vector_bank0_tiles); krot.pop_front(vector_bank0_tiles);
#if @VECTOR_BANKED@
    kt1.push_back(vector_bank1_tiles); krot1.pop_front(vector_bank1_tiles);
#endif

    CircularBuffer qrot(cb_q_rotated), score(cb_score), partial(cb_qk_partial);
    qrot.wait_front(dim_tiles); kt.wait_front(vector_bank0_tiles);
#if @VECTOR_BANKED@
    kt1.wait_front(vector_bank1_tiles);
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_rotated, cb_kt, cb_score);
    // The all-DRAM batched geometry assigns one 1x1 output subblock to a
    // worker.  This resident row owner computes those four column tiles
    // serially, preserving the same one-tile DEST and FP32 spill lifecycle.
    // Issuing all four columns in one DEST epoch is close, but not exact.
    for (uint32_t n = 0; n < seq_tiles; ++n) {
        for (uint32_t phase = 0; phase < dim_tiles; ++phase) {
            const uint32_t rhs_global = phase * seq_tiles + n;
            const bool rhs_second = rhs_global >= vector_bank0_tiles;
            const uint32_t rhs_tile = rhs_second
                ? rhs_global - vector_bank0_tiles : rhs_global;
            tile_regs_acquire();
            if (phase > 0) {
                if (rhs_second)
                    copy_tile_to_dst_init_short_with_dt(
                        cb_kt_bank1, cb_qk_partial);
                else
                    copy_tile_to_dst_init_short_with_dt(
                        cb_kt, cb_qk_partial);
                partial.wait_front(1);
                copy_block_matmul_partials(
                    cb_qk_partial, 0, 0, 1);
                partial.pop_front(1);
                if (rhs_second)
                    reconfig_data_format_srca(
                        cb_qk_partial, cb_kt_bank1);
                else
                    reconfig_data_format_srca(
                        cb_qk_partial, cb_kt);
            }
            if (rhs_second) {
                matmul_block_init(
                    cb_q_rotated, cb_kt_bank1, true, 1, 1, 1);
                matmul_block(
                    cb_q_rotated, cb_kt_bank1,
                    phase, rhs_tile, 0, true, 1, 1, 1);
            } else {
                matmul_block_init(
                    cb_q_rotated, cb_kt, true, 1, 1, 1);
                matmul_block(
                    cb_q_rotated, cb_kt,
                    phase, rhs_tile, 0, true, 1, 1, 1);
            }
            tile_regs_commit();
            const bool last = phase + 1 == dim_tiles;
            if (last) score.reserve_back(1);
            else partial.reserve_back(1);
            tile_regs_wait();
            const uint32_t target = last ? cb_score : cb_qk_partial;
            PACK((pack_reconfig_data_format(target)));
            pack_tile_block(0, target, 1);
            tile_regs_release();
            if (last) score.push_back(1);
            else partial.push_back(1);
        }
    }
    qrot.pop_front(dim_tiles); kt.pop_front(vector_bank0_tiles);
#if @VECTOR_BANKED@
    kt1.pop_front(vector_bank1_tiles);
#endif

    scale_bf16(cb_score, cb_scaled, seq_tiles, scale_bits);
    for (uint32_t tile = 0; tile < seq_tiles; ++tile)
        bf16_binary_one<2>(cb_scaled, cb_mask, cb_masked, tile, tile);
    CircularBuffer scaled(cb_scaled), mask(cb_mask);
    scaled.pop_front(seq_tiles); mask.pop_front(seq_tiles);
#endif
}

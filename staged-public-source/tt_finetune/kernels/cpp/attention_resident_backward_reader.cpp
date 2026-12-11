// External input reader plus device-side dS transpose/GQA receive queues.

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/debug/waypoint.h"
#include "api/tensor/noc_traits.h"
#include "tools/profiler/kernel_profiler.hpp"

namespace {
constexpr uint32_t kGridCols = 11;
constexpr uint32_t kTileBytes = @TILE_BYTES@;
constexpr uint32_t kProbabilityTileBytes = @P_TILE_BYTES@;
constexpr uint8_t kPhysicalX[kGridCols] = {
    1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13};
FORCE_INLINE uint8_t physical_y(uint32_t logical_y) {
    return static_cast<uint8_t>(logical_y + 2);
}
FORCE_INLINE uint64_t core_l1(uint32_t node, uint32_t address) {
    return get_noc_addr(
        kPhysicalX[node % kGridCols], physical_y(node / kGridCols), address);
}
}  // namespace

void kernel_main() {
    DeviceZoneScopedN("attention_resident_reader");
    Noc noc0(0);
    constexpr uint32_t cb_p_row = get_compile_time_arg_val(0);
    constexpr uint32_t cb_p_column = get_compile_time_arg_val(1);
    constexpr uint32_t cb_dout_row = get_compile_time_arg_val(2);
    constexpr uint32_t cb_dout_full = get_compile_time_arg_val(3);
    constexpr uint32_t cb_q_full = get_compile_time_arg_val(4);
    constexpr uint32_t cb_k = get_compile_time_arg_val(5);
    constexpr uint32_t cb_v = get_compile_time_arg_val(6);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(7);
    constexpr uint32_t cb_dv = get_compile_time_arg_val(9);
    constexpr uint32_t cb_ds_handoff = get_compile_time_arg_val(19);
    constexpr uint32_t cb_ds_column = get_compile_time_arg_val(20);
    constexpr uint32_t cb_dk = get_compile_time_arg_val(22);
    constexpr uint32_t cb_peer_dk = get_compile_time_arg_val(23);
    constexpr uint32_t cb_peer_dv = get_compile_time_arg_val(24);
    constexpr uint32_t cb_gqa_rows = get_compile_time_arg_val(25);
    constexpr uint32_t cb_gqa_scaler = get_compile_time_arg_val(27);
    constexpr uint32_t seq_tiles = @SEQ_TILES@;
    constexpr uint32_t dim_tiles = @DIM_TILES@;
    constexpr uint32_t query_heads = @QUERY_HEADS@;
    constexpr uint32_t kv_heads = @KV_HEADS@;
    constexpr uint32_t group = query_heads / kv_heads;
    constexpr bool kBf16 = @BF16@;
    constexpr bool banked_vectors = @BANKED_VECTORS@;
    constexpr uint32_t vector_bank_capacity = @VECTOR_BANK_CAPACITY@;
    constexpr uint32_t sequence_bank0_rows = @SEQUENCE_BANK0_ROWS@;
    constexpr uint32_t dimension_bank0_rows = @DIMENSION_BANK0_ROWS@;
    constexpr uint32_t score_tiles = seq_tiles * seq_tiles;
    constexpr uint32_t vector_tiles = seq_tiles * dim_tiles;
    constexpr uint32_t sequence_bank0_tiles =
        sequence_bank0_rows * dim_tiles;
    constexpr uint32_t sequence_bank1_tiles =
        vector_tiles - sequence_bank0_tiles;
    constexpr uint32_t dimension_bank0_tiles =
        dimension_bank0_rows * seq_tiles;
    constexpr uint32_t dimension_bank1_tiles =
        vector_tiles - dimension_bank0_tiles;
    constexpr uint32_t jobs = query_heads * seq_tiles;
    constexpr uint32_t reducer_jobs = kv_heads * seq_tiles;
    constexpr bool diagnostic_ds = @DIAGNOSTIC_DS@;
    constexpr bool diagnostic_dv = @DIAGNOSTIC_DV@;
    constexpr bool diagnostic_pt = @DIAGNOSTIC_PT@;
    constexpr bool diagnostic_dq = @DIAGNOSTIC_DQ@;
    constexpr bool diagnostic_dk = @DIAGNOSTIC_DK@;
    constexpr bool diagnostic_dp = @DIAGNOSTIC_DP@;
    constexpr bool diagnostic_product = @DIAGNOSTIC_PRODUCT@;
    constexpr bool diagnostic_centered = @DIAGNOSTIC_CENTERED@;
    constexpr bool diagnostic_rowsum = @DIAGNOSTIC_ROWSUM@;
    constexpr bool diagnostic_unscaled_ds = @DIAGNOSTIC_UNSCALED_DS@;
    constexpr bool diagnostic_prefix =
        diagnostic_ds || diagnostic_dv || diagnostic_pt || diagnostic_dq || diagnostic_dp || diagnostic_product || diagnostic_centered ||
        diagnostic_rowsum || diagnostic_unscaled_ds;
    constexpr uint32_t active_nodes = jobs;

    const uint32_t node =
        get_absolute_logical_y() * kGridCols + get_absolute_logical_x();
    if (node >= active_nodes) return;

    // Every invocation owns fresh data-ready state.  Reset locally in the
    // reader, as in the accepted resident MLP owner.  The first cross-core
    // signal is the dS transpose credit and cannot be produced until this
    // reader has supplied the complete Q/K/V/dO/P prefix to compute, so no
    // producer can race these resets.  A coordinator broadcast here is not
    // safe: a slower core can clear its phase word after receiving the
    // broadcast and wait forever on the next invocation.
    for (uint32_t semaphore = 0; semaphore < 12; ++semaphore) {
        volatile tt_l1_ptr uint32_t* flag =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                get_semaphore(semaphore));
        noc_semaphore_set(flag, 0);
    }

    CircularBuffer p_row(cb_p_row), p_column(cb_p_column);
    CircularBuffer dout_row(cb_dout_row), dout_full(cb_dout_full);
    CircularBuffer q_full(cb_q_full), k(cb_k), v(cb_v);
    CircularBuffer ds_column(cb_ds_column), dk(cb_dk), dv(cb_dv);
    CircularBuffer local_ds_handoff(cb_ds_handoff);
    CircularBuffer peer_dk(cb_peer_dk), peer_dv(cb_peer_dv);
    CircularBuffer gqa_rows(cb_gqa_rows);
    const uint32_t head = node / seq_tiles;
    const uint32_t row = node - head * seq_tiles;
    const uint32_t kv_head = head / group;
    const uint32_t member = head - kv_head * group;
    if constexpr (kBf16) {
        if (member == 0) {
            CircularBuffer gqa_zero(cb_gqa_scaler);
            gqa_zero.reserve_back(1);
            noc0.async_write_zeros(gqa_zero, kTileBytes);
            noc0.write_zeros_l1_barrier();
            gqa_zero.push_back(1);
        }
    }
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>();
    // Match generic_reductions.cpp exactly: after transpose(group, H), the
    // padded group dimension is one full 32-row tile and reduce.cpp uses the
    // normal (TF32/FPU) REDUCE_COL path with a full-tile SUM scaler.
    if constexpr (!kBf16) {
        dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
            cb_gqa_scaler, ckernel::PoolType::SUM,
            ckernel::ReduceDim::REDUCE_COL>();
    }

    const uint32_t p_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dout_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t q_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(4);
    const auto p_tensor = TensorAccessor(
        TensorAccessorArgs<
            tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0, 32>(), 0>(),
        p_addr, kProbabilityTileBytes);
    const auto dout_tensor = TensorAccessor(
        TensorAccessorArgs<
            tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1, 32>(), 1>(),
        dout_addr, kTileBytes);
    const auto q_tensor = TensorAccessor(
        TensorAccessorArgs<
            tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2, 32>(), 2>(),
        q_addr, kTileBytes);
    const auto k_tensor = TensorAccessor(
        TensorAccessorArgs<
            tensor_accessor::detail::get_tensor_accessor_args_cta_offset<3, 32>(), 3>(),
        k_addr, kTileBytes);
    const auto v_tensor = TensorAccessor(
        TensorAccessorArgs<
            tensor_accessor::detail::get_tensor_accessor_args_cta_offset<4, 32>(), 4>(),
        v_addr, kTileBytes);

    p_row.reserve_back(seq_tiles);
    p_column.reserve_back(seq_tiles);
    for (uint32_t tile = 0; tile < seq_tiles; ++tile) {
        noc0.async_read(
            p_tensor,
            CoreLocalMem<uint32_t>(p_row.get_write_ptr() + tile * kProbabilityTileBytes),
            kProbabilityTileBytes,
            {.page_id = head * score_tiles + row * seq_tiles + tile}, {});
        noc0.async_read(
            p_tensor,
            CoreLocalMem<uint32_t>(p_column.get_write_ptr() + tile * kProbabilityTileBytes),
            kProbabilityTileBytes,
            {.page_id = head * score_tiles + tile * seq_tiles + row}, {});
    }
    dout_row.reserve_back(dim_tiles);
    for (uint32_t tile = 0; tile < dim_tiles; ++tile) {
        noc0.async_read(
            dout_tensor,
            CoreLocalMem<uint32_t>(dout_row.get_write_ptr() + tile * kTileBytes),
            kTileBytes,
            {.page_id = head * vector_tiles + row * dim_tiles + tile}, {});
    }

    if constexpr (!banked_vectors) {
        dout_full.reserve_back(vector_tiles);
        q_full.reserve_back(vector_tiles);
        for (uint32_t tile = 0; tile < vector_tiles; ++tile) {
            noc0.async_read(
                dout_tensor,
                CoreLocalMem<uint32_t>(
                    dout_full.get_write_ptr() + tile * kTileBytes),
                kTileBytes, {.page_id = head * vector_tiles + tile}, {});
            noc0.async_read(
                q_tensor,
                CoreLocalMem<uint32_t>(
                    q_full.get_write_ptr() + tile * kTileBytes),
                kTileBytes, {.page_id = head * vector_tiles + tile}, {});
        }
        k.reserve_back(vector_tiles);
        v.reserve_back(vector_tiles);
        for (uint32_t tile = 0; tile < vector_tiles; ++tile) {
            noc0.async_read(
                k_tensor,
                CoreLocalMem<uint32_t>(k.get_write_ptr() + tile * kTileBytes),
                kTileBytes, {.page_id = kv_head * vector_tiles + tile}, {});
        }
        for (uint32_t dim = 0; dim < dim_tiles; ++dim) {
            for (uint32_t seq = 0; seq < seq_tiles; ++seq) {
                const uint32_t target = dim * seq_tiles + seq;
                const uint32_t source = seq * dim_tiles + dim;
                noc0.async_read(
                    v_tensor,
                    CoreLocalMem<uint32_t>(
                        v.get_write_ptr() + target * kTileBytes),
                    kTileBytes,
                    {.page_id = kv_head * vector_tiles + source}, {});
            }
        }
        noc0.async_read_barrier();
        p_row.push_back(seq_tiles);
        p_column.push_back(seq_tiles);
        dout_row.push_back(dim_tiles);
        dout_full.push_back(vector_tiles);
        q_full.push_back(vector_tiles);
        k.push_back(vector_tiles);
        v.push_back(vector_tiles);
    } else {
        // Publish the fixed prefix before filling the bounded vector stream.
        // Otherwise a stream longer than its 32-tile ring can block the
        // reader while compute is still waiting for the unpublished P row.
        noc0.async_read_barrier();
        p_row.push_back(seq_tiles);
        p_column.push_back(seq_tiles);
        dout_row.push_back(dim_tiles);

        // CB3 is one reusable sequence stream. Feed dO, V, K and Q in exact
        // consumer order; reserve/pop is the device-side phase handshake and
        // no intermediate crosses DRAM or PJRT.
        for (uint32_t seq = 0; seq < seq_tiles; ++seq) {
            dout_full.reserve_back(dim_tiles);
            for (uint32_t dim = 0; dim < dim_tiles; ++dim) {
                noc0.async_read(
                    dout_tensor,
                    CoreLocalMem<uint32_t>(
                        dout_full.get_write_ptr() + dim * kTileBytes),
                    kTileBytes,
                    {.page_id =
                         head * vector_tiles + seq * dim_tiles + dim},
                    {});
            }
            noc0.async_read_barrier();
            dout_full.push_back(dim_tiles);
        }

        if constexpr (!(diagnostic_dv || diagnostic_pt)) {
            constexpr uint32_t max_width = 4;
            for (uint32_t n_start = 0; n_start < seq_tiles;
                 n_start += max_width) {
                const uint32_t width = (seq_tiles - n_start) < max_width
                    ? seq_tiles - n_start : max_width;
                dout_full.reserve_back(dim_tiles * width);
                for (uint32_t dim = 0; dim < dim_tiles; ++dim) {
                    for (uint32_t n = 0; n < width; ++n) {
                        const uint32_t seq = n_start + n;
                        const uint32_t target = dim * width + n;
                        const uint32_t source = seq * dim_tiles + dim;
                        noc0.async_read(
                            v_tensor,
                            CoreLocalMem<uint32_t>(
                                dout_full.get_write_ptr() +
                                target * kTileBytes),
                            kTileBytes,
                            {.page_id =
                                 kv_head * vector_tiles + source},
                            {});
                    }
                }
                noc0.async_read_barrier();
                dout_full.push_back(dim_tiles * width);
            }
        }

        if constexpr (!(diagnostic_prefix && !diagnostic_dq) &&
                      !(diagnostic_dv || diagnostic_pt)) {
            for (uint32_t seq = 0; seq < seq_tiles; ++seq) {
                dout_full.reserve_back(dim_tiles);
                for (uint32_t dim = 0; dim < dim_tiles; ++dim) {
                    noc0.async_read(
                        k_tensor,
                        CoreLocalMem<uint32_t>(
                            dout_full.get_write_ptr() + dim * kTileBytes),
                        kTileBytes,
                        {.page_id =
                             kv_head * vector_tiles + seq * dim_tiles + dim},
                        {});
                }
                noc0.async_read_barrier();
                dout_full.push_back(dim_tiles);
            }
        }

        if constexpr (!diagnostic_prefix &&
                      !(diagnostic_dv || diagnostic_pt)) {
            for (uint32_t dim = 0; dim < dim_tiles; ++dim) {
                for (uint32_t seq = 0; seq < seq_tiles; ++seq) {
                    dout_full.reserve_back(1);
                    noc0.async_read(
                        q_tensor,
                        CoreLocalMem<uint32_t>(dout_full.get_write_ptr()),
                        kTileBytes,
                        {.page_id =
                             head * vector_tiles + seq * dim_tiles + dim},
                        {});
                    noc0.async_read_barrier();
                    dout_full.push_back(1);
                }
            }
        }
    }
    WAYPOINT("AR0");

    if constexpr (
        diagnostic_ds || diagnostic_dv || diagnostic_pt || diagnostic_dq || diagnostic_dp || diagnostic_product || diagnostic_centered ||
        diagnostic_rowsum || diagnostic_unscaled_ds) return;

    // Every query-row owner pushes its resident dS row into the correct slot
    // of all four column owners.  This is the same payload-before-credit
    // protocol used by the proven resident MLP path: the data reader owns both
    // the NoC transfer and its completion semaphore, while dS itself crosses
    // from compute through the local CB without touching DRAM or PJRT.
    ds_column.reserve_back(seq_tiles);
    local_ds_handoff.wait_front(seq_tiles);
    {
        DeviceZoneScopedN("attention_ds_noc_transpose");
        for (uint32_t target_row = 0; target_row < seq_tiles; ++target_row) {
            const uint32_t target_node = head * seq_tiles + target_row;
            noc_async_write(
                local_ds_handoff.get_read_ptr() + target_row * kTileBytes,
                core_l1(
                    target_node,
                    ds_column.get_write_ptr() + row * kTileBytes),
                kTileBytes);
        }
        noc_async_write_barrier();
        for (uint32_t target_row = 0; target_row < seq_tiles; ++target_row) {
            const uint32_t target_node = head * seq_tiles + target_row;
            noc_semaphore_inc(core_l1(target_node, get_semaphore(0)), 1);
        }
        noc_async_atomic_barrier();
    }
    volatile tt_l1_ptr uint32_t* ds_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    {
        DeviceZoneScopedN("attention_ds_device_barrier");
        noc_semaphore_wait_min(ds_ready, seq_tiles);
    }
    noc_semaphore_set(ds_ready, 0);
    local_ds_handoff.pop_front(seq_tiles);
    ds_column.push_back(seq_tiles);
    WAYPOINT("AR1");

    if constexpr (diagnostic_dk) return;

    if (member == 0) {
        constexpr uint32_t peer_tiles = (group - 1) * dim_tiles;
        peer_dk.reserve_back(peer_tiles);
        peer_dv.reserve_back(peer_tiles);
        volatile tt_l1_ptr uint32_t* dk_mailbox =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8));
        volatile tt_l1_ptr uint32_t* dv_mailbox =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(9));
        noc_semaphore_set(dk_mailbox, peer_dk.get_write_ptr());
        noc_semaphore_set(dv_mailbox, peer_dv.get_write_ptr());
        for (uint32_t source_member = 1; source_member < group; ++source_member) {
            const uint32_t source_node =
                (kv_head * group + source_member) * seq_tiles + row;
            noc_async_write(
                get_semaphore(8), core_l1(source_node, get_semaphore(8)),
                sizeof(uint32_t));
            noc_async_write(
                get_semaphore(9), core_l1(source_node, get_semaphore(9)),
                sizeof(uint32_t));
        }
        noc_async_write_barrier();
        WAYPOINT("AR2");
        volatile tt_l1_ptr uint32_t* peers_ready =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
        {
            DeviceZoneScopedN("attention_gqa_peer_barrier");
            noc_semaphore_wait_min(peers_ready, group - 1);
        }
        noc_semaphore_set(peers_ready, 0);
        WAYPOINT("AR3");
        peer_dk.push_back(peer_tiles);
        peer_dv.push_back(peer_tiles);

        if constexpr (kBf16) {
            // Pack complete member tiles locally. Compute explicitly clears
            // its destination register before the ordered add chain, so the
            // owner core can reduce without a second ownership domain.
            dk.wait_front(dim_tiles);
            dv.wait_front(dim_tiles);
            WAYPOINT("AR4");
            constexpr uint32_t gathered_tiles = 2 * dim_tiles * group;
            gqa_rows.reserve_back(gathered_tiles);
            uint32_t linear = 0;
            DeviceZoneScopedN("attention_gqa_l1_gather");
            for (uint32_t kind = 0; kind < 2; ++kind) {
                const uint32_t local_base =
                    kind == 0 ? dk.get_read_ptr() : dv.get_read_ptr();
                const uint32_t peer_base =
                    kind == 0 ? peer_dk.get_read_ptr() : peer_dv.get_read_ptr();
                for (uint32_t tile = 0; tile < dim_tiles; ++tile) {
                    for (uint32_t source_member = 0;
                         source_member < group; ++source_member) {
                        const uint32_t source = source_member == 0
                            ? local_base + tile * kTileBytes
                            : peer_base +
                                  ((source_member - 1) * dim_tiles + tile) *
                                      kTileBytes;
                        noc_async_write(
                            source,
                            get_noc_addr(
                                gqa_rows.get_write_ptr() +
                                linear * kTileBytes),
                            kTileBytes);
                        ++linear;
                    }
                }
            }
            noc_async_write_barrier();
            gqa_rows.push_back(gathered_tiles);
            WAYPOINT("AR5");
            dk.pop_front(dim_tiles);
            dv.pop_front(dim_tiles);
            peer_dk.pop_front((group - 1) * dim_tiles);
            peer_dv.pop_front((group - 1) * dim_tiles);
            return;
        }

        // Recreate TTNN's logical transpose(group, H) without a tensor or a
        // DRAM boundary.  For each logical sequence row, gather that row from
        // every GQA member into rows [0, group) of one local FP32 tile.  The
        // compute kernel consumes this stream with the same hardware H reduce
        // used by ttnn.sum.  Tiled FP32 is four 16x16 faces, each face row is
        // 64 bytes.
        constexpr uint32_t face_bytes = 16 * 16 * @ELEMENT_BYTES@;
        constexpr uint32_t face_row_bytes = 16 * @ELEMENT_BYTES@;
        auto row_half_offset = [](uint32_t logical_row, uint32_t right) {
            const uint32_t face_row = logical_row & 15;
            const uint32_t face_band = logical_row >> 4;
            return (face_band * 2 + right) * face_bytes +
                   face_row * face_row_bytes;
        };
        dk.wait_front(dim_tiles);
        dv.wait_front(dim_tiles);
        for (uint32_t kind = 0; kind < 2; ++kind) {
            const uint32_t local_base =
                kind == 0 ? dk.get_read_ptr() : dv.get_read_ptr();
            const uint32_t peer_base =
                kind == 0 ? peer_dk.get_read_ptr() : peer_dv.get_read_ptr();
            for (uint32_t tile = 0; tile < dim_tiles; ++tile) {
                for (uint32_t logical_row = 0; logical_row < 32; ++logical_row) {
                    gqa_rows.reserve_back(1);
                    noc0.async_write_zeros(gqa_rows, kTileBytes);
                    noc0.write_zeros_l1_barrier();
                    const uint32_t destination = gqa_rows.get_write_ptr();
                    for (uint32_t source_member = 0; source_member < group; ++source_member) {
                        const uint32_t source = source_member == 0
                            ? local_base + tile * kTileBytes
                            : peer_base +
                                  ((source_member - 1) * dim_tiles + tile) * kTileBytes;
                        for (uint32_t right = 0; right < 2; ++right) {
                            noc_async_write(
                                source + row_half_offset(logical_row, right),
                                get_noc_addr(
                                    destination + row_half_offset(source_member, right)),
                                face_row_bytes);
                        }
                    }
                    noc_async_write_barrier();
                    gqa_rows.push_back(1);
                }
            }
        }
    }
}

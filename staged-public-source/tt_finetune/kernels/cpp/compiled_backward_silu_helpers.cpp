// Composed helper source: FP32 sigmoid -> FP32 multiply -> BF16 cast.
// This is intentionally not
// fused silu_tile: it replays the compiler's backward recomputation contract.
// Inputs and outputs retain ordinary BF16 CB formats. Only two DEST tiles
// are used; no extra CB IDs or sequence-dependent working memory are needed.
ALWI void recompute_silu_register_one(uint32_t input_id, uint32_t output_id) {
    CircularBuffer input(input_id), output(output_id);
    enable_fp32_dest_acc();
    init_sfpu(input_id, output_id);
    input.wait_front(1);
    output.reserve_back(1);
    tile_regs_acquire();
    copy_tile_init(input_id);
    copy_tile(input_id, 0, 0);
    typecast_tile_init<(uint32_t)DataFormat::Float16_b, (uint32_t)DataFormat::Float32>();
    typecast_tile<(uint32_t)DataFormat::Float16_b, (uint32_t)DataFormat::Float32>(0);
    copy_dest_values(0, 1);
    sigmoid_tile_init();
    sigmoid_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
    tile_regs_commit();
    tile_regs_wait();
    PACK((pack_reconfig_data_format(output_id)));
    pack_tile<true>(0, output_id, 0);
    tile_regs_release();
    output.push_back(1);
    input.pop_front(1);
}

// Template body inserted after the generated scaler/exponent loads.
// Copy scalar BF16 bits from one scalar-per-tile arena into vector tiles.
// Scratch is one reserved input tile, never published to a compute consumer.
@SOURCE_BINDING@
  CircularBuffer compact_output(get_compile_time_arg_val(0));
  CircularBuffer compact_scratch(get_compile_time_arg_val(5));
  compact_scratch.reserve_back(1);
  const uint32_t scratch_address = compact_scratch.get_write_ptr();
  constexpr uint32_t scalar_count = @COUNT@;
  constexpr uint32_t vector_tiles = (scalar_count + 31) / 32;
@SCALAR_ORDER_DECLARATION@  for (uint32_t tile = 0; tile < vector_tiles; ++tile) {
    compact_output.reserve_back(1);
    const uint32_t output_address = compact_output.get_write_ptr();
    volatile tt_l1_ptr uint16_t* output_words =
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(output_address);
    volatile tt_l1_ptr uint16_t* scratch_words =
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch_address);
    for (uint32_t word = 0; word < 1024; ++word) output_words[word] = 0;
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const uint32_t scalar = tile * 32 + lane;
      if (scalar >= scalar_count) break;
      noc0.async_read(
          @SOURCE_ACCESSOR@, CoreLocalMem<uint32_t>(scratch_address), 2048,
          {.page_id = @PAGE_OFFSET@ + @SCALAR_PAGE@}, {});
      noc0.async_read_barrier();
      // TT tiles have four 16x16 faces, not flat row-major 32x32 storage.
      const uint32_t face_word = lane < 16 ? lane : 256 + lane - 16;
      output_words[face_word] = scratch_words[0];
    }
    compact_output.push_back(1);
  }
  // Explicitly balance the private reservation before this invocation exits.
  compact_scratch.push_back(1);
  compact_scratch.wait_front(1);
  compact_scratch.pop_front(1);

"""Bitwise grouped-adapter copies with a logical-rank-derived destination."""


def grouped_rank_tiles(rank: int) -> int:
    if not 1 <= rank <= 32:
        raise ValueError("grouped unpack requires one source rank tile")
    return (3 * rank + 31) // 32


def grouped_lora_unpack_source(layout, rank: int) -> list[str]:
    tiles = grouped_rank_tiles(rank)
    columns = layout["a_column_tiles"]
    output = 2 + layout["a_destination"]
    lines = [f'''    // Logical [Q | K | V] rows; never write beyond ceil(3R/32).
    for (uint32_t column = node; column < {columns}; column += kCoreCount) {{
        const uint32_t src_addr = scratch.get_write_ptr();
        const uint32_t dst_addr = src_addr + kTileBytes;
        volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src_addr);
        volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst_addr);
        const uint32_t sources[3] = {{{layout["q_a_source"]}, {layout["k_a_source"]}, {layout["v_a_source"]}}};
        for (uint32_t tile = 0; tile < {tiles}; ++tile) {{
            for (uint32_t i = 0; i < 1024; ++i) dst[i] = 0;
            for (uint32_t member = 0; member < 3; ++member) {{
                noc0.async_read(tensor_1, CoreLocalMem<uint32_t>(src_addr), kTileBytes,
                    {{.page_id = sources[member] + column}}, {{}});
                noc0.async_read_barrier();
                for (uint32_t row = 0; row < {rank}; ++row) {{
                    const uint32_t target = member * {rank} + row;
                    if (target / 32 != tile) continue;
                    for (uint32_t col = 0; col < 32; ++col) {{
                        const uint32_t from = (row / 16) * 512 + (col / 16) * 256 + (row % 16) * 16 + col % 16;
                        const uint32_t to = ((target % 32) / 16) * 512 + (col / 16) * 256 + (target % 16) * 16 + col % 16;
                        dst[to] = src[from];
                    }}
                }}
            }}
            noc0.async_write(CoreLocalMem<uint32_t>(dst_addr), tensor_{output}, kTileBytes,
                {{}}, {{.page_id = tile * {columns} + column}});
            noc0.async_write_barrier();
        }}
    }}''']
    for member, name in enumerate(("q", "k", "v")):
        output = 2 + layout[f"{name}_b_destination"]
        pages = layout[f"{name}_b_pages"]
        source = layout[f"{name}_b_source"]
        lines.append(f'''    // B member {member}: publish every padded destination tile.
    for (uint32_t row_tile = node; row_tile < {pages}; row_tile += kCoreCount) {{
        const uint32_t src_addr = scratch.get_write_ptr();
        const uint32_t dst_addr = src_addr + kTileBytes;
        volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src_addr);
        volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst_addr);
        noc0.async_read(tensor_1, CoreLocalMem<uint32_t>(src_addr), kTileBytes,
            {{.page_id = {source} + row_tile}}, {{}});
        noc0.async_read_barrier();
        for (uint32_t tile = 0; tile < {tiles}; ++tile) {{
            for (uint32_t i = 0; i < 1024; ++i) dst[i] = 0;
            for (uint32_t row = 0; row < 32; ++row) {{
                for (uint32_t col = 0; col < {rank}; ++col) {{
                    const uint32_t target = {member} * {rank} + col;
                    if (target / 32 != tile) continue;
                    const uint32_t from = (row / 16) * 512 + (col / 16) * 256 + (row % 16) * 16 + col % 16;
                    const uint32_t to = (row / 16) * 512 + ((target % 32) / 16) * 256 + (row % 16) * 16 + target % 16;
                    dst[to] = src[from];
                }}
            }}
            noc0.async_write(CoreLocalMem<uint32_t>(dst_addr), tensor_{output}, kTileBytes,
                {{}}, {{.page_id = row_tile * {tiles} + tile}});
            noc0.async_write_barrier();
        }}
    }}''')
    return lines

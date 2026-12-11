"""Bounded prefix of the original compact peer K/V transport."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CorrectionPeerCache:
    key_tiles: int
    slots_per_worker: int


def plan_cache(geometry, kv_heads, cb_bytes):
    if kv_heads <= 0 or geometry.heads % kv_heads:
        return None
    # Protect the original code reserve and leave a further 128 KiB free
    # while each worker holds both allocations and the live correction CBs.
    slots = (1395968 - 2 * 131072 - cb_bytes) // (2 * 4096)
    keys = geometry.tokens // 32
    pages_per_key = geometry.batch_size * kv_heads * (geometry.dimension // 32)
    prefix = min(keys, slots * 110 // pages_per_key)
    if prefix < keys // 2:
        return None
    return CorrectionPeerCache(prefix, (prefix * pages_per_key + 109) // 110)


def reader_prefix(source, geometry, kv_heads, cache, cb_count, replace):
    """Reuse the original per-worker cache/directory/retirement protocol."""
    head_pages = geometry.tokens // 32
    rows = geometry.batch_size * kv_heads
    common = f'''
constexpr uint32_t cache_keys={cache.key_tiles}u, cache_pages={cache.slots_per_worker}u;
constexpr uint32_t total_keys={head_pages}u, tile_depth={geometry.dimension // 32}u;
constexpr uint32_t expanded_heads={geometry.heads}u, compact_heads={kv_heads}u;
constexpr uint32_t repeats=expanded_heads/compact_heads;

template<class Port>
void correction_cached_read(Noc& noc,const Port& source,CoreLocalMem<uint32_t> target,
                            uint32_t expanded_row,uint32_t column,uint32_t role,uint32_t directory_ptr) {{
    const uint32_t key_tile=expanded_row%total_keys;
    if (key_tile>=cache_keys) {{
        noc.async_read(source,target,4096,{{.page_id=expanded_row*tile_depth+column}},{{}});
        return;
    }}
    const uint32_t head=expanded_row/total_keys;
    const uint32_t group=(head/expanded_heads)*compact_heads+(head%expanded_heads)/repeats;
    const uint32_t page=(group*cache_keys+key_tile)*tile_depth+column;
    const uint32_t owner=page%kWorkers,slot=page/kWorkers;
    const auto* directory=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(directory_ptr);
    const uint32_t address=directory[owner*4u+role]+slot*4096u;
    noc_async_read(get_noc_addr(kX[owner],kY[owner],address),target.get_address(),4096);
}}
'''
    main = "void kernel_main() {"
    source = replace(source, main, common + "\n" + main)
    tail_scan = ""
    if cache.key_tiles < head_pages:
        tail_scan = f'''
    constexpr uint32_t tail_pages=(total_keys-cache_keys)*tile_depth;
    for (uint32_t page=attention_output_tile_worker;page<{rows}u*tail_pages&&values_bounded;page+=kWorkers) {{
        const uint32_t compact_group=page/tail_pages;
        const uint32_t expanded_group=(compact_group/compact_heads)*expanded_heads+
                                      (compact_group%compact_heads)*repeats;
        const uint32_t frame=(expanded_group*total_keys+cache_keys)*tile_depth+page%tail_pages;
        noc.async_read(value,CoreLocalMem<uint32_t>(scratch),4096,{{.page_id=frame}},{{}});
        noc.async_read_barrier();
        for (uint32_t word=0;word<1024u;++word)
            if ((words[word]&0x7fffffffu)>0x47800000u) {{values_bounded=false;break;}}
    }}
'''
    setup = f'''
    CircularBuffer eligible(32),reply(33),directory_scratch(34),key_cache(35),value_cache(36);
    directory_scratch.reserve_back(1);key_cache.reserve_back(cache_pages);value_cache.reserve_back(cache_pages);
    const uint32_t scratch=directory_scratch.get_write_ptr();
    const uint32_t key_base=key_cache.get_write_ptr(),value_base=value_cache.get_write_ptr();
    uint32_t initialized_slots=0u;
    for (uint32_t page=attention_output_tile_worker;page<{rows}u*cache_keys*tile_depth;page+=kWorkers) {{
        const uint32_t pitch=cache_keys*tile_depth,group=page/pitch;
        const uint32_t expanded_group=(group/compact_heads)*expanded_heads+(group%compact_heads)*repeats;
        const uint32_t frame=expanded_group*total_keys*tile_depth+page%pitch;
        const uint32_t offset=initialized_slots++*4096u;
        noc.async_read(key,CoreLocalMem<uint32_t>(key_base+offset),4096,{{.page_id=frame}},{{}});
        noc.async_read(value,CoreLocalMem<uint32_t>(value_base+offset),4096,{{.page_id=frame}},{{}});
    }}
    noc.async_read_barrier();
    bool values_bounded=true;
    const auto* cached_value=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(value_base);
    for (uint32_t word=0;word<initialized_slots*1024u;++word)
        if ((cached_value[word]&0x7fffffffu)>0x47800000u) {{values_bounded=false;break;}}
    auto* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
{tail_scan}
    const auto directory=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::
        get_tensor_accessor_args_cta_offset<7,{cb_count}>(),6>(),get_common_arg_val<uint32_t>(6),4096);
    words[0]=key_base;words[1]=value_base;words[2]=values_bounded?0x3f800000u:0u;words[3]=0u;
    noc.async_write(CoreLocalMem<uint32_t>(scratch),directory,16,{{}},
        {{.page_id=0,.offset_bytes=attention_output_tile_worker*16u}});
    noc.async_write_barrier();arrive_wait(0,1);
    noc.async_read(directory,CoreLocalMem<uint32_t>(scratch),4096,{{.page_id=0}},{{}});
    noc.async_read_barrier();
    for (uint32_t lane=0;lane<kWorkers;++lane)
        values_bounded=values_bounded&&(words[lane*4u+2u]==0x3f800000u);
'''
    begin = source.index("    CircularBuffer eligible(32),reply(33),directory_scratch(34);")
    end = source.index("    arrive_wait(2,3);", begin) + len("    arrive_wait(2,3);")
    source = source[:begin] + setup + source[end:]
    for role, port, fifo in ((0, "key", "k"), (1, "value", "v")):
        target = f"CoreLocalMem<uint32_t>({fifo}.get_write_ptr()+d*4096)"
        source = replace(source, f"noc.async_read({port},{target},4096,{{.page_id=krow*dt+d}},{{}});",
                         f"correction_cached_read(noc,{port},{target},krow,d,{role}u,scratch);")
    closing = source.rindex("}")
    return source[:closing] + "    arrive_wait(2,3);\n" + source[closing:]

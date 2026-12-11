"""Retain exact masked score words across the two ordered softmax passes."""

from ..tt_lang_two_axis_output_schedule import block_end
from ..tt_lang_program_composition import _rebase_tensor_accessor_cta_offsets


def _once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f"Original score-cache integration boundary changed: {original}")
    return source.replace(original, replacement, 1)


def retain_masked_scores(program, geometry):
    if not geometry.causal or geometry.window is not None or geometry.mask_fill != float("-inf"):
        return program
    cbs = program["cb_configs"]
    by_id = {cb["buffer_index"]: cb for cb in cbs}
    reader, compute, _ = program["kernels"]
    modes = compute["kernel_config"]["unpack_to_dest_modes"]
    cache_cb = 23
    base = sum(cb["total_size"] for cb in cbs)
    # Keep the original L1 reserve plus an additional 128 KiB. The long
    # schedule is the only owner that needs a partial score prefix.
    available, guarded = 1395968, 2 * 131072
    pages = min((available - guarded - base) // 4096, geometry.tokens // 32)
    if (pages <= 0 or geometry.tokens // 32 < 2 * pages or cache_cb in by_id
            or any(by_id[index]["data_format"] != "Float32" or by_id[index]["page_size"] != 4096
                   for index in (4, 10))
            or modes[4] not in ("Default", "default") or modes[cache_cb] != modes[4]):
        return program
    old_count = len(cbs)
    cbs.append(dict(by_id[4], buffer_index=cache_cb, total_size=4096*pages,
                    num_tiles=pages, block_count=pages))
    if _rebase_tensor_accessor_cta_offsets(
            program["kernels"], old_offset=old_count, new_offset=len(cbs)) != 5:
        raise ValueError("Original statistics accessor ownership changed")

    read = reader["cpp_source"]
    future = f"                if (ki > qi + {geometry.query_start // 32}u) continue;"
    reader["cpp_source"] = _once(read, future, future
        + f"\n                if (pass == 1 && ki < {pages}u) continue;")
    source = compute["cpp_source"]
    score_start = source.index("void score_tile() {")
    score_end = block_end(source, source.index("{", score_start))
    score = source[score_start:score_end]
    score = _once(score, "void score_tile() {", "void score_tile(bool retain_score) {")
    score = _once(score, "    pack_reconfig_data_format(4);pack_tile(0,4);",
        f"    pack_reconfig_data_format(4);pack_tile(0,4);\n"
        f"    if(retain_score) {{cb_reserve_back({cache_cb},1);pack_reconfig_data_format({cache_cb});"
        f"pack_tile(0,{cache_cb});}}")
    score = _once(score, "tile_regs_release();cb_push_back(4,1);",
        f"tile_regs_release();cb_push_back(4,1);if(retain_score) cb_push_back({cache_cb},1);")
    source = source[:score_start] + score + source[score_end:]
    # Preserve original EXP instructions, changing only the identical score
    # source CB. The original EXP still publishes to CB10 before SUM.
    exp_start = source.index("void exponential_tile() {")
    exp_end = block_end(source, source.index("{", exp_start))
    exp = source[exp_start:exp_end]
    retained = _once(exp, "void exponential_tile() {", "void exponential_from_retained_score() {")
    for original in ("cb_wait_front(4,", "binary_op_init_common(4,",
                     "sub_bcast_cols_init_short(4,", "sub_tiles_bcast_cols(4,", "cb_pop_front(4,"):
        retained = _once(retained, original, original.replace("4,", f"{cache_cb},"))
    source = source[:exp_end] + "\n" + retained + source[exp_end:]
    if source.count("                score_tile();") != 2:
        raise ValueError("Expected one selected score operation per statistics pass")
    source = source.replace("                score_tile();",
                            f"                score_tile(k < {pages}u);", 1)
    query_tiles, start = geometry.query_tokens // 32, geometry.query_start // 32
    full = f"k > job % {query_tiles}u + {start}u"
    original = f"""            if ({full}) {{
                publish_fully_masked_score();
            }} else {{
                score_tile();
            }}
            exponential_tile();"""
    replacement = f"""            if ({full}) {{
                publish_fully_masked_score();
                exponential_tile();
            }} else if (k < {pages}u) {{
                exponential_from_retained_score();
            }} else {{
                score_tile(false);
                exponential_tile();
            }}"""
    compute["cpp_source"] = _once(source, original, replacement)
    return program

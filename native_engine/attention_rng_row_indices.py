"""Hoist exact unsigned index arithmetic in the existing attention RNG reader."""

import re


_ORIGINAL = re.compile(
    r"    for\(uint32_t r=0;r<32;\+\+r\)for\(uint32_t c=0;c<32;\+\+c\)\{\n"
    r"        const uint64_t row=uint64_t\(head\)\*(?P<rows>\d+)ull\+qi\*32\+r;\n"
    r"        const uint64_t flat=row\*(?P<columns>\d+)ull\+ki\*32\+c;\n"
    r"        const uint64_t prefix=flat/\((?P<axis>\d+)ull\*(?P<suffix>\d+)ull\);\n"
    r"        const uint64_t coordinate=\(flat/(?P=suffix)ull\)%(?P=axis)ull;\n"
    r"        const uint64_t counter=base\+prefix\*\((?P=axis)ull/2\*(?P=suffix)ull\)"
    r"\+\(coordinate/2\)\*(?P=suffix)ull\+flat%(?P=suffix)ull;\n"
    r"(?P<body>(?:        [^\n]+\n)+?)"
    r"    \}\n"
)
_GEOMETRY = re.compile(r"constexpr uint32_t st=(\d+),dt=(\d+),capacity=\d+,bh=(\d+);")
_PAIR_CALL = "prepare_dropout(dropout_mask,rng_k0,rng_k1,rng_base,group,qi,ki);"


def _whole_tile_pairs(reader, tiles, groups, calls):
    """Check the existing forward/adjoint producers of whole tile coordinates."""
    if reader.count(_PAIR_CALL) != calls or reader.count("prepare_dropout(") != calls + 1:
        return False
    forward = (
        re.search(r"for \(uint32_t job=output_worker;job<bh\*st;job\+=\d+u\) \{", reader)
        and "const uint32_t group=job/st,qi=job%st;" in reader
        and "for (uint32_t ki=0;ki<st;++ki) {" in reader
    )
    backward = (
        re.search(
            rf"for \(uint32_t output_job=output_worker;output_job<{groups * tiles}u;"
            r"output_job\+=\d+u\) \{",
            reader,
        )
        and f"const uint32_t group=output_job/{tiles}u,outer=output_job%{tiles}u;" in reader
        and "for (uint32_t inner=0;inner<st;++inner) {" in reader
        and any(
            f"const uint32_t qi=({phase}==2)?inner:outer;\n"
            f"                const uint32_t ki=({phase}==2)?outer:inner;" in reader
            for phase in (0, 1, 2)
        )
    )
    return bool(forward or backward)


def whole_head_tile_coordinates(reader, operands, calls):
    """Hoist one exact tile origin for FP32 SFPU readers with even head folding."""
    matches = list(_ORIGINAL.finditer(reader))
    geometries = list(_GEOMETRY.finditer(reader))
    if len(matches) != 1 or len(geometries) != 1:
        return None
    match, = matches
    geometry, = geometries
    rows, tokens, heads, suffix = map(int, match.group("rows", "columns", "axis", "suffix"))
    tiles, dimension_tiles, groups = map(int, geometry.groups())
    if (not 0 < tokens < 2**32 or rows != tokens or tokens != 32 * tiles
            or heads < 2 or heads % 2 or groups % heads or suffix != tokens * tokens
            or min(dimension_tiles, groups) == 0 or groups * suffix >= 2**64
            or groups * tiles >= 2**32):
        return None
    if len(operands) < 2 or any(
        tensor["desc"]["shape"] != [groups * tokens, 32 * dimension_tiles]
        or tensor["desc"]["layout"]["memory_desc"]["data_type"] != "Float32"
        for tensor in operands[:2]
    ):
        return None
    body = match["body"]
    if (re.search(r"\b(?:row|flat|prefix)\b", body)
            or not _whole_tile_pairs(reader, tiles, groups, calls)):
        return None
    # The group contributes head*S² to the original flat offset. An even
    # head axis folds its quotient and remainder into head/2 for every element.
    # Adding the tile and local offsets retains unsigned wraparound at base.
    hoisted = (
        f"    const uint64_t first=base+uint64_t(head/2)*{suffix}ull"
        f"+uint64_t(qi)*32ull*{tokens}ull+uint64_t(ki)*32ull;\n"
        "    const uint32_t coordinate=head&1u;\n"
        "    for(uint32_t r=0;r<32;++r)for(uint32_t c=0;c<32;++c){\n"
        f"        const uint64_t counter=first+uint64_t(r)*{tokens}ull+c;\n"
        + body + "    }\n"
    )
    return reader[:match.start()] + hoisted + reader[match.end():]


def transform(reader):
    """Replace the index prologue while preserving the exact RNG writes and their order."""
    if reader.count("void prepare_dropout(") != 1:
        return None
    matches = list(_ORIGINAL.finditer(reader))
    if len(matches) != 1:
        return None
    match, = matches
    rows, columns, axis, suffix = (int(match[name]) for name in ("rows", "columns", "axis", "suffix"))
    if not (0 < rows and 0 < columns and columns % 32 == 0 and
            0 < suffix and suffix % 32 == 0 and 0 < axis * suffix < 1 << 64):
        return None
    body = match["body"]
    if re.search(r"\bflat\b", body):
        return None
    if not all(token in body for token in ("counter", "coordinate", "(r/16)*512+(c/16)*256+(r%16)*16+c%16")):
        return None
    # The aligned row's first uint64_t index is a multiple of 32. Its
    # 31 subsequent indices cannot wrap or cross either divisor boundary.
    # Adding c to the grouped counter preserves uint64_t wraparound.
    new = (
        "    for(uint32_t r=0;r<32;++r){\n"
        f"        const uint64_t row=uint64_t(head)*{rows}ull+qi*32+r;\n"
        f"        const uint64_t first=row*{columns}ull+ki*32;\n"
        f"        const uint64_t prefix=first/({axis}ull*{suffix}ull);\n"
        f"        const uint64_t coordinate=(first/{suffix}ull)%{axis}ull;\n"
        f"        const uint64_t first_counter=base+prefix*({axis}ull/2*{suffix}ull)"
        f"+(coordinate/2)*{suffix}ull+first%{suffix}ull;\n"
        "        for(uint32_t c=0;c<32;++c){\n"
        "            const uint64_t counter=first_counter+c;\n"
        + "".join("    " + line for line in body.splitlines(keepends=True))
        + "        }\n"
        "    }\n"
    )
    return (
        reader[:match.start()] + new + reader[match.end():],
        {
            "rows": rows,
            "columns": columns,
            "group_axis": axis,
            "rng_suffix": suffix,
            "raw_RNG_writes_and_loop_order_preserved": True,
            "index_arithmetic_outer_count_per_tile": 32,
            "original_index_arithmetic_count_per_tile": 1024,
            "device_numerical_and_performance_acceptance": "PENDING",
        },
    )


def rewrite_program(program, directory, *, tool_authority, metadata_helper):
    from .literal_reader_rewrite import rewrite_readers

    return rewrite_readers(program, directory, tool_authority=tool_authority,
                           metadata_helper=metadata_helper,
                           transform=lambda source, operation, kernel: transform(source),
                           report_name="EXACT_ADDRESS_REWRITE.json",
                           contract="EXACT_ALIGNED_ATTENTION_RNG_ROW_INDEX_V1",
                           proof_key="aligned_address_proof")

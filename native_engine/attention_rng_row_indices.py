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

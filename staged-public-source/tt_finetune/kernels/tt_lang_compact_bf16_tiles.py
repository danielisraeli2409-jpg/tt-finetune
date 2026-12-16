"""Specialize the unmodified BF16 attention mask value when a whole tile is uniform."""

_PREDICATE = ('(!causal || col<=row) && (!window || col+window>row) && compact_key_live[col%32]!=0u && '
              'compact_query_segment[row%32]==compact_key_segment[col%32]')

_CLASSIFY = """
                const uint32_t lo = ki*32u;
                const uint32_t hi = lo+31u;
                const bool monotone = !window || hi+window >= hi;
                const bool blocked = (causal && ki > qi) ||
                    (window && monotone && hi+window <= qi*32u);
                bool full = !blocked && (!causal || ki < qi) &&
                    (!window || (monotone && lo+window > qi*32u+31u));
                if (full) {
                    const uint32_t segment = compact_query_segment[0];
                    uint32_t mixed = 0;
                    for (uint32_t r=0; r<32; ++r) {
                        mixed |= (compact_query_segment[r] ^ segment) |
                                 (compact_key_segment[r] ^ segment) |
                                 uint32_t(compact_key_live[r] == 0u);
                    }
                    full = mixed == 0u;
                }
                if (full || blocked) {
                    const uint32_t pair = blocked ? 0xff7fff7fu : 0u;
                    for (uint32_t j=0; j<512; ++j) {
                        STORES
                    }
                } else """


def specialize_bf16_mask(source):
    """Retain the exact face loop for partial, diagonal and mixed-segment tiles.

    Compact metadata bounds both coordinates below 2**24. A whole-tile window
    proof also requires that col+window is monotone in the original uint32
    arithmetic. Preserve all CB and NoC operations and both retained copies.
    """
    start = source.find('compact_key_segment[r]=compact_words[offset+1];')
    if start < 0 or source.count(_PREDICATE) != 1:
        return source
    loop = source.find('for (uint32_t i=0;i<1024;++i) {', start)
    end = source.find('\n                }', loop)
    if loop < 0 or end < 0:
        return source
    code = source[loop:end]
    prefix = """for (uint32_t i=0;i<1024;++i) {
                    const uint32_t face=i/256;
                    const uint32_t row=qi*32+(face/2)*16+(i%256)/16;
                    const uint32_t col=ki*32+(face%2)*16+i%16;
                    """
    backward = prefix + 'const uint32_t bits=(' + _PREDICATE + ')?0u:65407u;\n                    first[i]=bits;'
    if code == prefix + 'const bool permitted=' + _PREDICATE + ';\n                    bits[i]=permitted?0u:65407u;':
        ports = ('bits',)
    elif code == backward:
        ports = ('first',)
    elif code == backward + '\n                    second[i]=bits;':
        ports = ('first', 'second')
    else:
        return source
    for p in ports:
        buf = 'retained_mask' if p == 'second' else 'mask'
        decl = (f'volatile tt_l1_ptr uint16_t* {p}='
                f'reinterpret_cast<volatile tt_l1_ptr uint16_t*>({buf}.get_write_ptr());')
        if source[start:loop].count(decl) != 1:
            return source
    stores = '\n                        '.join(
        f'reinterpret_cast<volatile tt_l1_ptr uint32_t*>({p})[j]=pair;' for p in ports)
    return source[:loop] + _CLASSIFY.replace('STORES', stores) + source[loop:]

// A normal BF16 pair has an exact 16-bit product in FP32. Round the
// significand once to BF16, carrying into the exponent when necessary.
// Use the original FP32 path for exceptional values and exponent boundaries.
FORCE_INLINE uint32_t exact_product16(uint32_t value,uint32_t coeff) {
    const uint32_t sign=(value^coeff)&0x8000u;
    const uint32_t ax=value&0x7fffu,ay=coeff&0x7fffu;
    if((ax==0u&&ay<0x7f80u)||(ay==0u&&ax<0x7f80u)) return sign;
    const uint32_t ex=ax>>7,ey=ay>>7;
    if (ex-1u<254u && ey-1u<254u) {
        const uint32_t p=(128u+(ax&127u))*(128u+(ay&127u));
        const uint32_t hi=p>>15;
        const uint32_t e=ex+ey+hi-127u;
        if (e-1u<254u) {
            const uint32_t shift=7u+hi;
            const uint32_t rounded=(p+((1u<<(shift-1u))-1u)+((p>>shift)&1u))>>shift;
            return sign|(((e-1u)<<7)+rounded);
        }
    }
    const uint32_t v=multiply_rne(value<<16,coeff<<16);
    if ((v & 0x7fffffffu)>0x7f800000u) return 0x7fc0u;
    return (v+0x7fffu+((v>>16)&1u))>>16;
}

// Embedded after the independently qualified integer SplitMix/IEEE helpers.
// No sequence-sized masks. The coefficient is BF16 BEFORE the product.
struct CanonicalProbabilityState {
    uint64_t base, threshold;
    uint32_t gain, training;
    bool valid;
};

static inline CanonicalProbabilityState canonical_probability_state(uint32_t address) {
    const volatile tt_l1_ptr uint32_t* words =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(address);
    return {uint64_t(words[0]) | (uint64_t(words[1]) << 32),
        uint64_t(words[2]) | (uint64_t(words[3]) << 32), words[6], words[7],
        words[4] == 0u && words[5] == 0u && words[7] <= 1u &&
        words[6] > 0u && words[6] < 0x7f80u && ((words[6] >> 7) & 255u) != 0u};
}

static inline uint64_t probability_origin(uint64_t flat,
        const CanonicalProbabilityState&, uint32_t& lane) {
    lane = 0u;
    return flat;
}

static inline uint32_t canonical_probability_product(uint32_t value,
        uint64_t flat, const CanonicalProbabilityState& state, uint32_t) {
    if (!state.valid) return 0x7fc0u;
    // Eval is an actual bypass, preserving input words including signed zero.
    if (!state.training) return value;
    const uint32_t coefficient =
        canonical_splitmix64(state.base, flat) >= state.threshold ? state.gain : 0u;
    return exact_product16(value,coefficient);
}

static inline void canonical_probability_tile(CircularBuffer& input,
        CircularBuffer& output, uint32_t group, uint32_t qi, uint32_t ki,
        uint32_t sequence, const CanonicalProbabilityState& state, bool widen) {
    input.wait_front(1);
    output.reserve_back(1);
    const volatile tt_l1_ptr uint32_t* source =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(input.get_read_ptr());
    volatile tt_l1_ptr uint32_t* target =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(output.get_write_ptr());
    uint32_t folded_lane;
    const uint64_t origin = probability_origin(uint64_t(group)*sequence*sequence, state, folded_lane);
    for (uint32_t i = 0; i < 512u; ++i) {
        const uint32_t pair = source[i];
        uint32_t product = 0u;
        for (uint32_t lane = 0; lane < 2u; ++lane) {
            const uint32_t tile_index = i * 2u + lane, face = tile_index / 256u;
            const uint32_t row = qi * 32u + (face / 2u) * 16u + (tile_index % 256u) / 16u;
            const uint32_t column = ki * 32u + (face % 2u) * 16u + tile_index % 16u;
            const uint64_t flat = origin + uint64_t(row) * sequence + column;
            const uint32_t value = canonical_probability_product(
                (pair >> (16u * lane)) & 0xffffu, flat, state, folded_lane);
            if (widen) target[tile_index] = value << 16;
            else product |= value << (16u * lane);
        }
        if (!widen) target[i] = product;
    }
    input.pop_front(1);
    output.push_back(1);
}

// Compute publishes BF16 input, then waits on an exclusive reader->compute
// epoch. Reader transforms ONLY those published words; compute remains the
// sole popper and cannot reuse them until this acknowledgement is consumed.
// Never share correction-writer CB20 with the row-correction handshake.
static inline void canonical_probability_tile_inplace(CircularBuffer& input,
        CircularBuffer& ready, uint32_t group, uint32_t qi, uint32_t ki,
        uint32_t sequence, const CanonicalProbabilityState& state) {
    input.wait_front(1);
    ready.reserve_back(1);
    volatile tt_l1_ptr uint32_t* words =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input.get_read_ptr());
    uint32_t folded_lane;
    const uint64_t origin = probability_origin(uint64_t(group)*sequence*sequence, state, folded_lane);
    for (uint32_t i = 0; i < 512u; ++i) {
        const uint32_t pair = words[i];
        uint32_t product = 0u;
        for (uint32_t lane = 0; lane < 2u; ++lane) {
            const uint32_t tile_index = i * 2u + lane, face = tile_index / 256u;
            const uint32_t row = qi * 32u + (face / 2u) * 16u + (tile_index % 256u) / 16u;
            const uint32_t column = ki * 32u + (face % 2u) * 16u + tile_index % 16u;
            const uint64_t flat = origin + uint64_t(row) * sequence + column;
            product |= canonical_probability_product((pair >> (16u * lane)) & 0xffffu,
                flat, state, folded_lane) << (16u * lane);
        }
        words[i] = product;
    }
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready.get_write_ptr()) = 0u;
    ready.push_back(1);
}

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

static inline uint32_t canonical_probability_product(uint32_t value,
        uint64_t flat, const CanonicalProbabilityState& state) {
    if (!state.valid) return 0x7fc0u;
    // Eval is an actual bypass, preserving input words including signed zero.
    if (!state.training) return value;
    const uint32_t coefficient =
        canonical_splitmix64(state.base, flat) >= state.threshold ? state.gain : 0u;
    const uint32_t result = multiply_rne(value << 16, coefficient << 16);
    if ((result & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (result + 0x7fffu + ((result >> 16) & 1u)) >> 16;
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
    for (uint32_t i = 0; i < 512u; ++i) {
        const uint32_t pair = source[i];
        uint32_t product = 0u;
        for (uint32_t lane = 0; lane < 2u; ++lane) {
            const uint32_t tile_index = i * 2u + lane, face = tile_index / 256u;
            const uint32_t row = qi * 32u + (face / 2u) * 16u + (tile_index % 256u) / 16u;
            const uint32_t column = ki * 32u + (face % 2u) * 16u + tile_index % 16u;
            const uint64_t flat = (uint64_t(group) * sequence + row) * sequence + column;
            const uint32_t value = canonical_probability_product(
                (pair >> (16u * lane)) & 0xffffu, flat, state);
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
    for (uint32_t i = 0; i < 512u; ++i) {
        const uint32_t pair = words[i];
        uint32_t product = 0u;
        for (uint32_t lane = 0; lane < 2u; ++lane) {
            const uint32_t tile_index = i * 2u + lane, face = tile_index / 256u;
            const uint32_t row = qi * 32u + (face / 2u) * 16u + (tile_index % 256u) / 16u;
            const uint32_t column = ki * 32u + (face % 2u) * 16u + tile_index % 16u;
            const uint64_t flat = (uint64_t(group) * sequence + row) * sequence + column;
            product |= canonical_probability_product((pair >> (16u * lane)) & 0xffffu,
                flat, state) << (16u * lane);
        }
        words[i] = product;
    }
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready.get_write_ptr()) = 0u;
    ready.push_back(1);
}

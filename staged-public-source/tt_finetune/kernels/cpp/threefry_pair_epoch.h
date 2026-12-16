template <bool reuse>
static inline void canonical_probability_tile_inplace(CircularBuffer& input,
        CircularBuffer& ready, uint32_t group, uint32_t qi, uint32_t ki,
        uint32_t sequence, const ThreeFryProbabilityState& state) {
    input.wait_front(1);
    ready.reserve_back(1);
    volatile tt_l1_ptr uint32_t* ack =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready.get_write_ptr());
    volatile tt_l1_ptr uint32_t* words =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input.get_read_ptr());
    uint32_t lane;
    const uint64_t origin=probability_origin(uint64_t(group)*sequence*sequence,state,lane);
    for (uint32_t i=0; i<512u; ++i) {
        const uint32_t pair = words[i];
        uint32_t lookup;
        if constexpr (reuse) {
            lookup=ack[i+1];
        } else {
            const uint32_t face=i/128u;
            const uint32_t row=qi*32u+(face/2u)*16u+(i%128u)/8u;
            const uint32_t column=ki*32u+(face%2u)*16u+(i%8u)*2u;
            const uint64_t flat=origin+uint64_t(row)*sequence+column;
            lookup=probability_gain(flat,state,lane) |
                   (probability_gain(flat+1u,state,lane)<<16);
            ack[i+1]=lookup;
        }
        words[i]=dropped_product(pair&65535u,lookup&65535u) |
                 (dropped_product(pair>>16,lookup>>16)<<16);
    }
    ack[0]=0u;
    ready.push_back(1);
}

    CircularBuffer transmit_key(KEY_PORT);
    transmit_key.reserve_back(1);
    volatile tt_l1_ptr uint32_t* relay=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(transmit_key.get_write_ptr());
    relay[0]=probability_key.k0; relay[1]=probability_key.k1;
    relay[2]=uint32_t(probability_key.base); relay[3]=uint32_t(probability_key.base>>32);
    transmit_key.push_back(1);
// ----
    constexpr uint32_t st=SEQUENCE_TILESu;
    CircularBuffer random_gains(GAIN_PORT), receive_key(KEY_PORT);
    receive_key.wait_front(1);
    const auto probability_key=threefry_probability_state(receive_key.get_read_ptr());
    receive_key.pop_front(1);
ROW_LOOP
        const uint32_t group=attention_output_job/st,outer=attention_output_job%st;
        uint32_t lane;
        const uint64_t origin=probability_origin(uint64_t(group)*st*st*1024u,probability_key,lane);
        for(uint32_t inner=0;inner<st;++inner) {
            COORDINATES
            random_gains.reserve_back(1);
            volatile tt_l1_ptr uint32_t* gains=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(random_gains.get_write_ptr());
            for(uint32_t face=0;face<4;++face) {
                for(uint32_t r=0;r<16;++r) {
                    const uint32_t row=qi*32u+(face/2u)*16u+r;
                    uint64_t flat=origin+uint64_t(row)*st*32u+ki*32u+(face%2u)*16u;
                    for(uint32_t t=0;t<8;++t,flat+=2) {
                        gains[face*128u+r*8u+t]=probability_gain(flat,probability_key,lane)
                            | (probability_gain(flat+1u,probability_key,lane)<<16);
                    }
                }
            }
            random_gains.push_back(1);
        }
// ----
static inline void canonical_probability_apply(CircularBuffer& input,
        CircularBuffer& ready,CircularBuffer& random_gains, bool consume) {
    input.wait_front(1);
    ready.reserve_back(1);
    random_gains.wait_front(1);
    volatile tt_l1_ptr uint32_t* words =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input.get_read_ptr());
    const volatile tt_l1_ptr uint32_t* gains=
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(random_gains.get_read_ptr());
    for(uint32_t i=0;i<512;++i) {
        const uint32_t pair=words[i], g=gains[i];
        words[i]=dropped_product(pair&65535u,g&65535u) |
                (dropped_product(pair>>16,g>>16)<<16);
    }
    if(consume) random_gains.pop_front(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready.get_write_ptr())=0u;
    ready.push_back(1);
}

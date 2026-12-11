// Single-owner private MT cursor. No arithmetic or random-stream change.
struct OrdinalProbabilityCursor {
    volatile tt_l1_ptr uint32_t* page;
    uint32_t remaining, index;
    OrdinalProbabilityCursor(volatile tt_l1_ptr uint32_t* p, bool active)
        :page(p), remaining(active?p[0]:0u), index(active?p[1]:0u) {}
    uint32_t word() {
        if(--remaining==0u){ordinal_next_state(page+2);remaining=624u;index=0u;}
        uint32_t y=page[2+index++];
        y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;y^=y>>18;
        return y;
    }
    void skip(uint32_t count) {
        while(count){
            const uint32_t available=remaining-1u;
            const uint32_t take=count<available?count:available;
            remaining-=take;index+=take;count-=take;
            if(count){ordinal_next_state(page+2);remaining=624u;index=1u;--count;}
        }
    }
    void commit(){page[0]=remaining;page[1]=index;}
};

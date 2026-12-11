// MT19937 continuation of the original Torch CPU lifted stochastic INPUT.
// Algorithm correspondence is pinned to ATen/core/MT19937RNGEngine.h and
// TransformationHelper.h by the host frame identity. No alternative RNG.
// Fixed624-word state, one fixed32x32 coefficient tile; no S-sized array.
//
// MT19937 algorithm copyright (C) 1997-2002, Makoto Matsumoto and
// Takuji Nishimura. All rights reserved. Redistribution and use in source and
// binary forms, with or without modification, are permitted provided that:
// 1. Redistributions of source code retain the above copyright notice, this
//    list of conditions and the following disclaimer.
// 2. Redistributions in binary form reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. The names of contributors may not be used to endorse or promote products
//    derived from this software without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
static inline uint32_t ordinal_twist_word(uint32_t u,uint32_t v) {
    return (((u&0x80000000u)|(v&0x7fffffffu))>>1)^((v&1u)?0x9908b0dfu:0u);
}
static inline void ordinal_next_state(volatile tt_l1_ptr uint32_t* state) {
    for(uint32_t j=0;j<227u;++j)state[j]=state[j+397u]^ordinal_twist_word(state[j],state[j+1]);
    for(uint32_t j=227u;j<623u;++j)state[j]=state[j-227u]^ordinal_twist_word(state[j],state[j+1]);
    state[623]=state[396]^ordinal_twist_word(state[623],state[0]);
}
static inline uint32_t ordinal_word(volatile tt_l1_ptr uint32_t* page) {
    if(--page[0]==0u){ordinal_next_state(page+2);page[0]=624u;page[1]=0u;}
    uint32_t y=page[2+page[1]++];
    y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;y^=y>>18;
    return y;
}
static inline void ordinal_skip(volatile tt_l1_ptr uint32_t* page,uint32_t count) {
    // Skip untempered words in bulk; twist at exactly the original boundary.
    while(count){
        const uint32_t available=page[0]-1u;
        const uint32_t take=count<available?count:available;
        page[0]-=take;page[1]+=take;count-=take;
        if(count){ordinal_next_state(page+2);page[0]=624u;page[1]=1u;--count;}
    }
}
template<class Accessor>
static inline void prepare_ordinal_probability(CircularBuffer& output,CircularBuffer& state,
        Noc& noc,const Accessor& input,uint32_t page_id,uint32_t key_tile,uint32_t tokens,
        uint32_t keep_threshold,uint32_t gain_bits,bool training) {
    // State scratch has ONE reader owner and no compute/writer consumer.
    // Its raw page is not a FIFO output and is never published as one.
    volatile tt_l1_ptr uint32_t* page=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(state.get_write_ptr());
    if(training){
        noc.async_read(input,CoreLocalMem<uint32_t>(state.get_write_ptr()),4096,{.page_id=page_id},{});
        noc.async_read_barrier();ordinal_skip(page,key_tile*32u);
    }
    output.reserve_back(1);
    volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(output.get_write_ptr());
    for(uint32_t r=0;r<32u;++r){
        for(uint32_t c=0;c<32u;++c){
            const uint32_t face=(r/16u)*512u+(c/16u)*256u+(r%16u)*16u+c%16u;
            words[face]=!training?0x3f800000u:((ordinal_word(page)&0xffffffu)>=keep_threshold?gain_bits:0u);
        }
        if(training && r+1u<32u)ordinal_skip(page,tokens-32u);
    }
    output.push_back(1);
}

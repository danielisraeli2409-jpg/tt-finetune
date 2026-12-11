#include "api/dataflow/dataflow_api.h"
#include <cstdint>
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

#pragma once
// Exact source ordinal seed and Torch CPU MT19937 initialization. This header
// uses ordinal_word/ordinal_skip from the existing qualified probability owner.
// No alternate RNG or floating point arithmetic is introduced.
static inline uint64_t resident_original_ordinal_seed(uint64_t config_seed,
        uint64_t completed_microsteps,uint64_t consumer_ordinal){
    return (config_seed+0xd09ULL+
        0x1e3779b97f4a7c15ULL*(completed_microsteps+1ULL)+
        0xbf58476d1ce4e5b9ULL*(consumer_ordinal+1ULL))&0x7fffffffffffffffULL;
}
static inline void resident_original_mt_seed(volatile tt_l1_ptr uint32_t* page,uint64_t seed){
    page[0]=1u;page[1]=0u;page[2]=uint32_t(seed);
    for(uint32_t j=1;j<624u;++j){
        const uint32_t previous=page[2+j-1];
        page[2+j]=1812433253u*(previous^(previous>>30))+j;
    }
}
static inline uint32_t resident_original_ordinal_coefficient(
        volatile tt_l1_ptr uint32_t* page,uint32_t threshold,uint32_t gain_bits){
    return (ordinal_word(page)&0xffffffu)>=threshold?gain_bits:0u;
}


// Copy exactly the source 626-word MT prefix and its defined zero padding.
// The source logical Int32 page is face-unpermuted before its tiled upload.
static inline void resident_original_probability_page(
        volatile uint32_t* output, volatile const uint32_t* state,
        uint32_t row_major) {
    for (uint32_t i = 0; i < 1024u; ++i) {
        const uint32_t r = i / 32u, c = i % 32u;
        const uint32_t source = row_major
            ? (r / 16u) * 512u + (c / 16u) * 256u + (r % 16u) * 16u + c % 16u
            : i;
        output[i] = source < 626u ? state[source] : 0u;
    }
}

void kernel_main() {
    const uint32_t output_base = get_arg_val<uint32_t>(0);
    const uint32_t counter_base = get_arg_val<uint32_t>(1);
    const uint64_t seed = uint64_t(get_arg_val<uint32_t>(2))
        | (uint64_t(get_arg_val<uint32_t>(3)) << 32);
    const uint32_t ordinal = get_arg_val<uint32_t>(4);
    const uint32_t pages = get_arg_val<uint32_t>(5);
    const uint32_t tokens = get_arg_val<uint32_t>(6);
    const uint32_t row_major = get_arg_val<uint32_t>(7);
    ASSERT(pages && tokens && tokens % 32u == 0 && tokens <= UINT32_MAX / 32u
        && pages % (tokens / 32u) == 0 && row_major <= 1u);
    cb_reserve_back(0, 1); cb_reserve_back(1, 1);
    const uint32_t scratch = get_write_ptr(0);
    auto* state = reinterpret_cast<volatile uint32_t*>(get_write_ptr(1));
    const InterleavedAddrGen<true> counter = {.bank_base_address=counter_base, .page_size=4096};
    const uint64_t origin = get_noc_addr(0, counter);
    const uint32_t control = scratch + (uint32_t(origin) & (NOC_DRAM_READ_ALIGNMENT_BYTES - 1));
    noc_async_read(origin, control, 4); noc_async_read_barrier();
    const uint32_t completed = *reinterpret_cast<volatile uint32_t*>(control);
    resident_original_mt_seed(state, resident_original_ordinal_seed(seed, completed, ordinal));
    const InterleavedAddrGen<true> output = {.bank_base_address=output_base, .page_size=4096};
    const InterleavedAddrGen<true> row_output = {.bank_base_address=output_base, .page_size=128};
    for (uint32_t page = 0; page < pages; ++page) {
        resident_original_probability_page(reinterpret_cast<volatile uint32_t*>(scratch), state, row_major);
        if (row_major) {
            // Actual SDK row-major pages are one 32-word row, not one tile.
            for (uint32_t row = 0; row < 32u; ++row) {
                const uint64_t target = get_noc_addr(page * 32u + row, row_output);
                ASSERT(((uint32_t(target) ^ (scratch + row * 128u)) & (NOC_DRAM_WRITE_ALIGNMENT_BYTES - 1)) == 0);
                noc_async_write(scratch + row * 128u, target, 128);
            }
            noc_async_write_barrier();
        } else {
        const uint64_t target = get_noc_addr(page, output);
        ASSERT(((uint32_t(target) ^ scratch) & (NOC_DRAM_WRITE_ALIGNMENT_BYTES - 1)) == 0);
        noc_async_write(scratch, target, 4096); noc_async_write_barrier();
        }
        if (page + 1 < pages) ordinal_skip(state, 32u * tokens);
    }
    cb_push_back(0,1); cb_wait_front(0,1); cb_pop_front(0,1);
    cb_push_back(1,1); cb_wait_front(1,1); cb_pop_front(1,1);
}

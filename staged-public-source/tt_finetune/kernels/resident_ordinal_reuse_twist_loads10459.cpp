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
    // The next unmodified neighbour is already in a register. Preserve the
    // original in-place dependency order, including the updated state[0] below.
    uint32_t current=state[0];
    for(uint32_t j=0;j<227u;++j){
        const uint32_t next=state[j+1];
        state[j]=state[j+397u]^ordinal_twist_word(current,next);current=next;
    }
    for(uint32_t j=227u;j<623u;++j){
        const uint32_t next=state[j+1];
        state[j]=state[j-227u]^ordinal_twist_word(current,next);current=next;
    }
    state[623]=state[396]^ordinal_twist_word(current,state[0]);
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
// Only the owning RISC observes these cursor counters between publications.
// Keep them in registers; the 624-word MT state and integer operations are literal.
struct OriginalOrdinalCursor {
 volatile tt_l1_ptr uint32_t* page;
 uint32_t remaining,index;
 explicit OriginalOrdinalCursor(volatile tt_l1_ptr uint32_t* p):page(p),remaining(p[0]),index(p[1]){}
 uint32_t word(){
  if(--remaining==0u){ordinal_next_state(page+2);remaining=624u;index=0u;}
  uint32_t y=page[2+index++];
  y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;y^=y>>18;
  return y;
 }
 void commit(){page[0]=remaining;page[1]=index;}
};
static inline uint32_t resident_original_ordinal_coefficient(
        OriginalOrdinalCursor& cursor,uint32_t threshold,uint32_t gain_bits){
    return (cursor.word()&0xffffffu)>=threshold?gain_bits:0u;
}

void kernel_main(){
 const uint32_t output_base=get_arg_val<uint32_t>(0),counter_base=get_arg_val<uint32_t>(1);
 const uint64_t config_seed=uint64_t(get_arg_val<uint32_t>(2))|(uint64_t(get_arg_val<uint32_t>(3))<<32);
 const uint32_t ordinal=get_arg_val<uint32_t>(4),rows=get_arg_val<uint32_t>(5),columns=get_arg_val<uint32_t>(6);
 const uint32_t threshold=get_arg_val<uint32_t>(7),gain=get_arg_val<uint32_t>(8);
 const uint32_t row_major=get_arg_val<uint32_t>(9);
 ASSERT(rows&&columns&&columns%32u==0&&columns<=UINT32_MAX/4u&&(row_major||rows%32u==0));
 cb_reserve_back(0,1);cb_reserve_back(1,1);
 const uint32_t scratch=get_write_ptr(0);auto*page=reinterpret_cast<volatile uint32_t*>(get_write_ptr(1));
 const InterleavedAddrGen<true> counter={.bank_base_address=counter_base,.page_size=4096};
 const uint64_t origin=get_noc_addr(0,counter);const uint32_t control=scratch+(uint32_t(origin)&(NOC_DRAM_READ_ALIGNMENT_BYTES-1));
 noc_async_read(origin,control,4);noc_async_read_barrier();
 const uint32_t step=*reinterpret_cast<volatile uint32_t*>(control);
 resident_original_mt_seed(page,resident_original_ordinal_seed(config_seed,step,ordinal));
 OriginalOrdinalCursor cursor(page);
 const InterleavedAddrGen<true> output={.bank_base_address=output_base,.page_size=4096};
 const InterleavedAddrGen<true> row_output={.bank_base_address=output_base,.page_size=columns*4u};
 volatile uint32_t* words=reinterpret_cast<volatile uint32_t*>(scratch);
 if(row_major){
  // Preserve the complete original MT word order. Reuse the existing private
  // 4096-byte scratch page to amortize only NoC transactions and barriers.
  for(uint32_t r=0;r<rows;++r){
   for(uint32_t c=0;c<columns;c+=1024u){
    const uint32_t remaining=columns-c;
    const uint32_t count=remaining<1024u?remaining:1024u;
    for(uint32_t i=0;i<count;++i)
     words[i]=resident_original_ordinal_coefficient(cursor,threshold,gain);
    const uint64_t target=get_noc_addr(r,row_output)+uint64_t(c)*4u;
    ASSERT(((uint32_t(target)^scratch)&(NOC_DRAM_WRITE_ALIGNMENT_BYTES-1))==0);
    noc_async_write(scratch,target,count*4u);noc_async_write_barrier();
   }
  }
 }else{
 for(uint32_t r=0;r<rows;++r){
  for(uint32_t c=0;c<columns;c+=32u){
   for(uint32_t i=0;i<32u;++i)words[i]=resident_original_ordinal_coefficient(cursor,threshold,gain);
   if(row_major){
    const uint64_t target=get_noc_addr(r,row_output)+uint64_t(c)*4u;
    ASSERT(((uint32_t(target)^scratch)&(NOC_DRAM_WRITE_ALIGNMENT_BYTES-1))==0);
    noc_async_write(scratch,target,128);noc_async_write_barrier();
   }else{
   const uint32_t tile=(r/32u)*(columns/32u)+(c/32u);
   const uint32_t face=(r%32u)/16u*2048u+(r%16u)*64u;
   const uint64_t target=get_noc_addr(tile,output);
   ASSERT(((uint32_t(target+face)^scratch)&(NOC_DRAM_WRITE_ALIGNMENT_BYTES-1))==0);
   noc_async_write(scratch,target+face,64);noc_async_write(scratch+64,target+face+1024,64);
   noc_async_write_barrier();
   }
  }
 }
 }
 cursor.commit();
 cb_push_back(0,1);cb_wait_front(0,1);cb_pop_front(0,1);
 cb_push_back(1,1);cb_wait_front(1,1);cb_pop_front(1,1);
}

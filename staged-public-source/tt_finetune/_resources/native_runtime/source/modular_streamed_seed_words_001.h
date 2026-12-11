#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <limits>

namespace modular_seed {
inline uint64_t serial_at(uint64_t origin,uint64_t stride,uint64_t origin_step,uint64_t step) {
 if(!origin||origin>UINT32_MAX||!stride||!origin_step||step<origin_step)
  throw std::runtime_error("invalid streamed identity generation");
 const uint64_t delta=step-origin_step;
 if(delta>(UINT32_MAX-origin)/stride)throw std::runtime_error("streamed identity exhausted");
 return origin+delta*stride;
}
inline void fill(void *destination,uint64_t bytes,uint64_t type,uint64_t layer,uint64_t space,uint64_t serial) {
 if(!destination||layer>=(1ULL<<17)||space>=(1ULL<<17)||!serial||serial>UINT32_MAX||(type!=0&&type!=2))
  throw std::runtime_error("invalid streamed identity ABI");
 const uint64_t item=type==0?4:2;
 if(bytes%item||bytes/item<11)throw std::runtime_error("streamed identity geometry");
 uint64_t marker=(layer<<32)|serial;float tag[11];
 for(unsigned i=0;i<7;++i)tag[i]=float((marker>>(7*i))&127)/128.0f;
 tag[7]=1.0f;for(unsigned i=0;i<3;++i)tag[8+i]=float((space>>(7*i))&127)/128.0f;
 // Every digit is exactly representable in BF16, so no rounding operation or
 // numerical training operand is changed by this raw identity construction.
 std::memset(destination,0,bytes);
 for(unsigned i=0;i<11;++i) {
  uint32_t word;std::memcpy(&word,&tag[i],4);
  if(word&65535)throw std::runtime_error("nonexact identity digit");
  if(type==0)std::memcpy(static_cast<std::byte*>(destination)+4*i,&word,4);
  else {uint16_t bf16=word>>16;std::memcpy(static_cast<std::byte*>(destination)+2*i,&bf16,2);}
 }
}

// The caller has just allocated private, zero-initialized storage. Preserve
// the exact full extent without writing pages that already contain zeros.
inline void fill_fresh_zero(void* destination, uint64_t bytes, uint64_t type,
                            uint64_t layer, uint64_t space, uint64_t serial) {
 const uint64_t item = type == 0 ? 4 : 2;
 if (bytes % item || bytes / item < 11)
  throw std::runtime_error("streamed identity geometry");
 fill(destination, 11 * item, type, layer, space, serial);
}
}

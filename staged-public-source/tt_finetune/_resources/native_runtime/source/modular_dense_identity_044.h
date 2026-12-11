#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>

// Literal DenseDestinations.buffer protocol. Namespace/serial are storage
// identities, never model values, trainable state, or numerical reference data.
inline void modular_dense_identity_044(void *data, uint64_t bytes, uint64_t dtype,
                                       uint64_t itemsize, uint64_t owner_namespace,
                                       uint64_t serial) {
  if (!data || owner_namespace >= (1ULL<<48) || !serial || serial >= (1ULL<<24)
      || !((dtype==2 && itemsize==2) || (dtype==0 && itemsize==4))
      || bytes < 12*itemsize || bytes%itemsize)
    throw std::runtime_error("invalid source-defined dense destination identity");
  std::memset(data,0,bytes);
  unsigned __int128 marker=(static_cast<unsigned __int128>(owner_namespace)<<24)|serial;
  for (unsigned i=0;i<12;++i) {
    const float digit=i==11 ? 1.0f : float((marker>>(7*i))&127)/128.0f;
    uint32_t bits; std::memcpy(&bits,&digit,4);
    auto *destination=static_cast<unsigned char*>(data)+i*itemsize;
    if (dtype==0) std::memcpy(destination,&bits,4);
    else {const uint16_t bf16=bits>>16;std::memcpy(destination,&bf16,2);}
  }
}

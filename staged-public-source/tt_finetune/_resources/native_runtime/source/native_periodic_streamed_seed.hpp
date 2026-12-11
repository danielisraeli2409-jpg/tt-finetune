#pragma once
#include "modular_streamed_seed_words_001.h"
namespace native_periodic_seed {
inline uint64_t serial_at(uint64_t origin,uint64_t stride,uint64_t origin_step,uint64_t step,uint64_t period){
 if(!period||!origin_step||step<origin_step||(step-origin_step)%period)
  throw std::runtime_error("invalid periodic streamed source phase");
 return modular_seed::serial_at(origin,stride,1,(step-origin_step)/period+1);
}
}

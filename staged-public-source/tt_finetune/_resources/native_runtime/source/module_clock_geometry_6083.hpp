// HOST allocation geometry for the existing 32-bit DEVICE clock-offset ABI.
#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
namespace autonomous_module_clock_geometry {
inline std::pair<uint32_t,uint32_t> extent(uint64_t epochs,uint64_t entries){
 if(epochs==0||epochs>24||entries==0||entries>std::numeric_limits<uint32_t>::max()/2)
  throw std::runtime_error("module clock epoch/entry extent");
 const uint64_t slots=entries*2,bytes=epochs*slots*64;
 const uint64_t rounded=(bytes+32767)/32768*32768;
 if(rounded>std::numeric_limits<uint32_t>::max())
  throw std::runtime_error("module clock DEVICE offset overflow");
 return {uint32_t(slots),uint32_t(rounded)};
}
}

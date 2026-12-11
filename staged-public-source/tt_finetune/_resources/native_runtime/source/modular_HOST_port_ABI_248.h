#pragma once
#include "modular_HOST_port_ABI_001.h"
#include <cstddef>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

// ABI1 remains unchanged. ABI2 borrows a caller-owned descriptor array until
// every input has been copied into independent C++ backing. It contains HOST
// pointers only. The qualified plan, rather than a fixed array, gives arity.
struct ModularHostFrame238 {
 uint64_t abi_version,port_count;
 const ModularHostPort001 *ports;
};
using ModularHostProvider238=int(*)(uint64_t,void *,ModularHostFrame238 *);

namespace modular_host_238 {
inline void require(bool value,const char *why){if(!value)throw std::runtime_error(why);}
inline uint64_t add(uint64_t a,uint64_t b){
 require(b<=std::numeric_limits<uint64_t>::max()-a,"HOST frame byte overflow");return a+b;
}
inline uint64_t multiply(uint64_t a,uint64_t b){
 require(!b||a<=std::numeric_limits<uint64_t>::max()/b,"HOST frame geometry overflow");return a*b;
}
inline uint64_t validate(const ModularHostFrame238 &frame,const ModularHostPort001 *expected,
                         uint64_t expected_count,uint64_t expected_bytes){
 require(frame.abi_version==2,"HOST frame requires ABI2");
 require(expected_count>0&&expected_count<=std::numeric_limits<size_t>::max()/sizeof(ModularHostPort001),"HOST descriptor count overflow");
 require(frame.port_count==expected_count&&frame.ports&&expected,"HOST frame arity/pointer mismatch");
 uint64_t total=0;std::set<std::string> roles;
 for(uint64_t i=0;i<expected_count;++i){
  const auto &p=frame.ports[i];const auto &e=expected[i];
  auto pn=::strnlen(p.role,sizeof(p.role)),en=::strnlen(e.role,sizeof(e.role));
  require(pn>0&&pn<sizeof(p.role)&&en==pn&&std::memcmp(p.role,e.role,pn)==0,"HOST frame role mismatch");
  require(roles.emplace(p.role,pn).second,"duplicate HOST role");
  require(p.data&&p.bytes==e.bytes&&p.itemsize==e.itemsize&&p.data_type_enum==e.data_type_enum,"HOST frame pointer/precision mismatch");
  require((p.data_type_enum==0&&p.itemsize==4)||(p.data_type_enum==2&&p.itemsize==2)||
          (p.data_type_enum==12&&p.itemsize==4)||(p.data_type_enum==14&&p.itemsize==8),"unsupported typed HOST input");
  require(p.rank==e.rank&&p.rank<=8,"HOST frame rank mismatch");
  uint64_t elements=1,last=0;
  for(uint64_t d=0;d<p.rank;++d){
   require(p.shape[d]>0&&p.shape[d]==e.shape[d]&&p.stride[d]==e.stride[d]&&p.stride[d]>=0,"HOST physical geometry mismatch");
   elements=multiply(elements,p.shape[d]);last=add(last,multiply(p.shape[d]-1,uint64_t(p.stride[d])));
  }
  require(p.bytes==multiply(elements,p.itemsize)&&multiply(add(last,1),p.itemsize)<=p.bytes,"HOST input backing span mismatch");
  total=add(total,p.bytes);
 }
 require(total==expected_bytes,"HOST frame total bytes mismatch");
 return total;
}
}

#pragma once
#include <cstddef>
#include <set>
#include <stdexcept>
#include <vector>

namespace native_previous_occurrence {
// Called ONLY when the actual predecessor has no owner for this exact SSA slot.
// Preserve the canonical body's FINAL post generation, including input mutations.
inline size_t owner(size_t source,size_t target,
    const std::vector<std::set<size_t>>& definitions,
    const std::vector<std::set<size_t>>& touches,
    const std::set<size_t>& phi_destinations){
 auto require=[](bool ok,const char* why){if(!ok)throw std::runtime_error(why);};
 require(!definitions.empty()&&target<definitions.size()&&touches.size()==definitions.size(),
   "previous occurrence has invalid cycle geometry");
 require(!phi_destinations.count(source),"previous occurrence source is a rebound phi destination");
 size_t producer=definitions.size();
 for(size_t i=0;i<definitions.size();++i)if(definitions[i].count(source)){
  require(producer==definitions.size(),"previous occurrence source has ambiguous producers");producer=i;
 }
 require(producer<definitions.size()&&producer>=target,
   "previous occurrence source lacks an unretired canonical producer");
 for(size_t i=(producer+1)%definitions.size();i!=target;i=(i+1)%definitions.size())
  require(!touches[i].count(source),"previous occurrence source is mutated by an intervening body");
 return producer;
}
}

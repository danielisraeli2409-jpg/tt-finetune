// Pure integer-address planning. Does not change any numerical operation.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace bounded_phi_cycle {
inline void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
template<class P> bool same(const P&a,const P&b){return a.address==b.address&&a.page==b.page&&a.pages==b.pages&&a.bytes==b.bytes&&a.per_bank==b.per_bank;}
template<class P> bool overlap(const P&a,const P&b){return uint64_t(a.address)<uint64_t(b.address)+b.per_bank&&uint64_t(b.address)<uint64_t(a.address)+a.per_bank;}
template<class P> struct Cycle {std::vector<P> nodes;uint32_t minimum_epoch=0;};
template<class P,class T> struct Plan {std::vector<std::vector<T>> groups;std::vector<Cycle<P>> cycles;};
template<class P,class T> Plan<P,T> partition(const std::vector<T>& input,uint32_t banks){
 require(banks>0,"bounded phi requires actual bank count");std::vector<T> pending;bool epoch_set=false;uint32_t epoch=0;
 auto valid=[&](const P&p){require(p.address&&p.page&&p.pages&&p.bytes&&p.per_bank&&p.page%32==0&&p.per_bank%p.page==0&&uint64_t(p.pages)*p.page==p.per_bank*banks&&p.bytes<=p.per_bank*banks&&uint64_t(p.address)+p.per_bank<=(1ULL<<32),"bounded phi physical bank/page extent");};
 for(const auto&t:input){require(t.sources.size()==1&&t.prefix_bytes==0,"bounded phi requires one complete source generation");const auto&s=t.sources[0];valid(s);valid(t.destination);
  require(s.bytes==t.destination.bytes&&s.page==t.destination.page&&s.pages==t.destination.pages&&s.per_bank==t.destination.per_bank,"bounded phi physical ABI mismatch");
  if(!epoch_set){epoch=t.minimum_epoch;epoch_set=true;}require(epoch==t.minimum_epoch,"BOUNDED_PHI_REQUIRES_COMMON_ACTIVATION_EPOCH");
  if(same(s,t.destination))continue;
  require(!overlap(s,t.destination),"CAPABILITY_GAP:partially overlapping phi assignment");bool duplicate=false;
  for(const auto&old:pending)if(overlap(old.destination,t.destination)){
   require(same(old.destination,t.destination)&&same(old.sources[0],s),"conflicting overlapping phi destinations");duplicate=true;
  }if(!duplicate)pending.push_back(t);
 }
 Plan<P,T> out;
 while(!pending.empty()){
  std::vector<size_t> ready;
  for(size_t i=0;i<pending.size();++i){bool hazard=false;
   for(size_t j=0;j<pending.size();++j)if(i!=j&&overlap(pending[i].destination,pending[j].sources[0]))hazard=true;
   if(!hazard)ready.push_back(i);
  }
  if(ready.empty())break;
  out.groups.emplace_back();for(auto i:ready)out.groups.back().push_back(pending[i]);
  for(auto it=ready.rbegin();it!=ready.rend();++it)pending.erase(pending.begin()+*it);
 }
 // The remaining graph must consist of exact, disjoint physical permutations.
 // Partial interval cycles are deliberately rejected, not approximated.
 std::vector<size_t> successor(pending.size());
 for(size_t i=0;i<pending.size();++i){size_t found=pending.size(),count=0;
  for(size_t j=0;j<pending.size();++j)if(same(pending[i].sources[0],pending[j].destination)){found=j;++count;}
  require(count==1,"CAPABILITY_GAP:bounded phi needs exact permutation intervals");successor[i]=found;
 }
 for(size_t j=0;j<pending.size();++j)require(std::count(successor.begin(),successor.end(),j)==1,"bounded phi source is not a permutation");
 std::vector<bool> used(pending.size(),false);
 for(size_t start=0;start<pending.size();++start)if(!used[start]){
  Cycle<P> cycle;cycle.minimum_epoch=epoch;size_t at=start;
  do{require(!used[at],"bounded phi cycle unexpectedly joins another cycle");used[at]=true;cycle.nodes.push_back(pending[at].destination);at=successor[at];}while(at!=start);
  require(cycle.nodes.size()>=2&&cycle.nodes.size()<=60,"CAPABILITY_GAP:bounded phi descriptor supports2through60nodes");
  const auto&first=cycle.nodes[0];
  for(const auto&node:cycle.nodes)require(node.page==first.page&&node.pages==first.pages&&node.bytes==first.bytes&&node.per_bank==first.per_bank,"bounded cycle node physical geometry differs");
  out.cycles.push_back(std::move(cycle));
 }
 return out;
}
}

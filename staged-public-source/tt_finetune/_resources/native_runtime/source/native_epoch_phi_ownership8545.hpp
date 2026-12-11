#pragma once
#include <optional>
#include <vector>
#include "native_epoch_counter_owner8544.hpp"

namespace recurrent_device_phase {
inline bool snapshot_geometry_matches(const Physical& a,const Physical& b) {
 return a.per_bank==b.per_bank&&a.page==b.page&&a.pages==b.pages&&a.bytes==b.bytes;
}
inline std::optional<Physical> claim_snapshot(std::vector<Physical>& pool,std::vector<bool>& used,const Physical& source) {
 if(pool.size()!=used.size())throw std::runtime_error("phi snapshot pool bookkeeping mismatch");
 for(size_t i=0;i<pool.size();++i)if(!used[i]&&snapshot_geometry_matches(pool[i],source)){
  used[i]=true;return pool[i];
 }
 return std::nullopt;
}
}

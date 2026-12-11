#pragma once
// Metadata/word validation for plural original-precision optimizer state.
// No TT client, numerical operations, allocation, device access or completion
// emulation. The caller must have genuinely completed the terminal CQ first.
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace native_typed_terminal {
using J=nlohmann::json;
inline void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
inline bool sha(const J&value){
 if(!value.is_string()){return false;}
 const auto text=value.get<std::string>();
 return text.size()==64&&std::all_of(text.begin(),text.end(),[](char c){return(c>='0'&&c<='9')||(c>='a'&&c<='f');});
}
inline uint64_t integer(const J&value){
 require(value.is_number_unsigned()||(value.is_number_integer()&&value.get<int64_t>()>=0),"typed terminal integer must be unsigned");
 return value.get<uint64_t>();
}
struct Lane {
 uint64_t lane,label,bytes,itemsize,page_bytes;uint32_t data_type_enum;
 std::string tensor_key,dtype;std::vector<uint32_t>shape;std::vector<std::string>parameter_names;
};
// Source STATE_LAYOUT bytes are pinned and verified by the Python source-
// closure admission before this runtime is launched (the existing ABI). Here
// check the exact declared layout/source identities and all owner/shape fields
// again; do not pretend JSON text contains physical state or completion proof.
inline std::vector<Lane> validate(const J&plan,const J&layout,const std::string&body){
 require(plan.contains("public_typed_optimizer_terminal_owners")&&!plan.contains("public_optimizer_terminal_owners"),
   "typed and singular terminal ownership cannot be mixed");
 const auto&owner=plan.at("public_typed_optimizer_terminal_owners");
 require(owner.at("contract")=="SOURCE_TYPED_FINAL_EXPORT_PARALLEL_PHI_OWNERS_BY_BLOCK_V1"&&
   owner.at("source_final_bindings_preserved")==true&&sha(owner.at("source_identity"))&&sha(owner.at("terminal_layout_sha256")),
   "typed terminal source ownership contract differs");
 const auto&pin=owner.at("state_layout");
 require(pin.size()==2&&pin.at("path").is_string()&&!pin.at("path").get<std::string>().empty()&&sha(pin.at("sha256")),
   "typed terminal source state-layout pin differs");
 const auto&manifest=layout.at("source_typed_optimizer_lanes");
 require(manifest.at("schema")=="plural_typed_optimizer_arenas_v1"&&
   manifest.at("source_identity")==owner.at("source_identity")&&manifest.at("sha256")==owner.at("terminal_layout_sha256")&&
   manifest.at("one_homogeneous_terminal_ABI_compatible")==false,
   "typed terminal canonical source layout differs");
 const auto&expected=manifest.at("lanes");const auto&lanes=owner.at("lanes");
 require(expected.is_array()&&lanes.is_array()&&expected.size()>=2&&expected.size()==lanes.size(),
   "typed terminal must include every actual source precision lane");
 const auto&final=plan.at("experimental_owned_forward").at("final_optimizer_state_cells");
 require(final.is_array()&&final.size()==lanes.size(),"typed terminal final owner count differs");
 std::set<std::string>bodies{"first"},parameters;
 for(const char*key:{"startup","cycle"})for(const auto&row:plan.at("variant_schedule").at(key))bodies.insert(row.at("block").get<std::string>());
 require(bodies.count(body),"typed terminal selected source body is absent");
 std::set<uint64_t>labels;std::vector<Lane>result;
 for(size_t index=0;index<lanes.size();++index){
  const auto&lane=lanes.at(index);const auto&source=expected.at(index);
  require(integer(lane.at("lane"))==index&&integer(source.at("lane"))==index&&
    source.at("tensor_key")=="optimizer_state.lane_"+std::to_string(index)&&
    source.at("plane_order")==J::array({"parameter","first_moment","second_moment"}),"typed terminal lane identity or planes differ");
  for(const char*key:{"tensor_key","dtype","shape","parameter_names"})require(lane.at(key)==source.at(key),"typed terminal lane differs from original source");
  const auto dtype=source.at("dtype").get<std::string>();
  require(dtype=="torch.bfloat16"||dtype=="torch.float32","typed terminal original precision is unrepresented");
  const auto&shape=source.at("shape");require(shape.is_array()&&shape.size()==2,"typed terminal state must have two physical dimensions");
  const auto rows=integer(shape.at(0)),cols=integer(shape.at(1));
  require(rows&&rows%768==0&&rows<=UINT32_MAX&&cols==32,"typed terminal physical p/m/v plane geometry differs");
  const auto&names=source.at("parameter_names");require(names.is_array()&&!names.empty(),"typed terminal lane has no original parameters");
  for(const auto&name:names){require(name.is_string()&&!name.get<std::string>().empty()&&parameters.insert(name.get<std::string>()).second,
    "typed terminal parameter is missing or duplicated across lanes");}
  const auto&owners=lane.at("owners");require(owners.is_object()&&owners.size()==bodies.size(),"typed terminal source body owners incomplete");
  for(const auto&name:bodies){require(owners.contains(name),"typed terminal owner lacks actual source body");integer(owners.at(name));}
  const auto label=integer(owners.at(body));require(labels.insert(label).second&&integer(final.at(index))==label,
    "typed terminal owner aliases another lane or has stale generation");
  const bool fp32=dtype=="torch.float32";const uint64_t item=fp32?4:2;
  require(rows<=std::numeric_limits<uint64_t>::max()/(cols*item),"typed terminal physical extent overflow");
  result.push_back({index,label,rows*cols*item,item,1024*item,uint32_t(fp32?0:2),
    source.at("tensor_key").get<std::string>(),dtype,{uint32_t(rows),32},names.get<std::vector<std::string>>()});
 }
 const auto&order=manifest.at("source_global_parameter_order");std::set<std::string>global;
 require(order.is_array()&&order.size()==parameters.size(),"typed terminal original global parameter order incomplete");
 for(const auto&name:order)require(name.is_string()&&global.insert(name.get<std::string>()).second,"typed terminal global parameter order duplicates a name");
 require(global==parameters,"typed terminal lanes omit an original global parameter");
 const auto initial=integer(plan.value("initial_optimizer_step",J(0)));
 if(initial){const auto&resume=plan.at("resume_identity");const auto&typed=resume.at("typed_optimizer_layout");
  require(integer(resume.at("initial_optimizer_step"))==initial&&typed.size()==3&&
   typed.at("schema")=="plural_typed_optimizer_arenas_v1"&&typed.at("source_identity")==owner.at("source_identity")&&
   typed.at("terminal_layout_sha256")==owner.at("terminal_layout_sha256"),"typed resume initializer layout differs");
 }
 return result;
}
inline void validate_checkpoint_event(const J&plan,const J&event){
 require(!event.contains("state_label"),"typed checkpoint cannot use one homogeneous state owner");
 const auto&authority=plan.at("public_typed_optimizer_terminal_owners");
 require(event.at("source_identity")==authority.at("source_identity")&&
   event.at("terminal_layout_sha256")==authority.at("terminal_layout_sha256"),"typed checkpoint source layout identity differs");
 const auto&rows=event.at("state_lanes");const auto&lanes=authority.at("lanes");
 require(rows.is_array()&&rows.size()==lanes.size()&&rows.size()>=2,"typed checkpoint event omits a source lane");
 const auto body=event.at("body").get<std::string>();std::set<uint64_t>labels;
 for(size_t index=0;index<rows.size();++index){const auto&row=rows.at(index);const auto&lane=lanes.at(index);
  const auto label=integer(row.at("state_label"));
  require(row.size()==3&&integer(row.at("lane"))==index&&row.at("lane")==lane.at("lane")&&
    row.at("tensor_key")==lane.at("tensor_key")&&lane.at("owners").at(body)==label&&labels.insert(label).second,
    "typed checkpoint event has an aliased or incorrect source generation");
 }
}
inline void finite_words(const std::vector<std::byte>&words,uint64_t itemsize){
 require((itemsize==2||itemsize==4)&&words.size()%itemsize==0,"typed terminal partial physical word");
 for(size_t at=0;at<words.size();at+=itemsize){
  if(itemsize==4){uint32_t word;std::memcpy(&word,words.data()+at,4);
   require((word&0x7f800000u)!=0x7f800000u,"nonfinite FP32 physical parameter or AdamW moment");}
  else{uint16_t word;std::memcpy(&word,words.data()+at,2);
   require((word&0x7f80u)!=0x7f80u,"nonfinite BF16 physical parameter or AdamW moment");}
 }
}
}

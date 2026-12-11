#pragma once
// Observation-policy metadata only. No device completion is emulated here.
#include "native_typed_terminal_state.hpp"
#include <map>
#include <utility>
#include <functional>

namespace native_initial_audit {
using J=nlohmann::json;
using native_typed_terminal::require;
using native_typed_terminal::integer;
struct Owner {native_typed_terminal::Lane lane;uint64_t initialized_root,merge_input;std::vector<uint64_t> candidates;};
inline bool inplace_contract(const J&p){return p.at("contract")=="SOURCE_EXPLICIT_INITIALIZED_INPLACE_OPTIMIZER_OWNER_V1";}
inline void inplace_source_witness(const J&plan,const J&p,const native_typed_terminal::Lane&lane,const J&update){
 require(p.at("future_output_alias_credit")==false&&p.at("explicit_source_input_output_SSA_identity")==true&&
   p.at("shape_value_or_future_alias_inference")==false&&p.at("retained_conversion_owners").empty()&&
   p.at("initialized_physical_words_and_CQ_completion_still_require_actual_device_observation")==true&&
   p.at("kernel_source_hash_scope")=="EXACT_SAVED_SOURCE_UPDATE_KERNEL_TEXTS;NOT_A_MERGE_KERNEL"&&
   native_typed_terminal::sha(p.at("source_program_table_sha256")),"in-place initialized owner proof semantics differ");
 const auto root=integer(p.at("original_initialized_owner"));
 require(p.at("source_update_block")=="first"&&plan.at("blocks").at("first").at(integer(p.at("source_update_event")))==update&&
   update.at("kind")=="submit"&&update.at("source_call")==p.at("producer_call")&&
   integer(update.at("inputs").at(integer(p.at("original_state_input_port"))))==root&&
   integer(update.at("outputs").at(integer(p.at("original_state_output_port"))))==root,
   "in-place initialized owner is not the actual same source input/output label");
 auto module=[&](const J&witness,const J&op){
  size_t matches=0;for(const auto&entry:plan.at("modules"))if(entry.at("image").at("binary_id")==op.at("binary_id")){
   require(entry==witness&&native_typed_terminal::sha(entry.at("image").at("sha256"))&&
     native_typed_terminal::sha(entry.at("metadata").at("sha256")),"in-place initialized source module pin differs");++matches;}
  require(matches==1,"in-place initialized source module is not unique");
 };
 module(p.at("source_update_module"),update);
 require(p.at("source_update_program")==update.at("program"),"in-place initialized source program differs");
 auto physical=[&](const J&tensor){const auto&d=tensor.at("desc");const auto&m=d.at("layout").at("memory_desc");
  require(d.at("shape")==lane.shape&&d.at("local_shape")==lane.shape&&d.at("mesh_shape")==J::array({1,1})&&
    d.at("shard_status")=="Unsharded"&&m.at("storage_type")=="Device"&&m.at("tile_shape")==J({{"y",32},{"x",32}})&&
    m.at("data_type")== (lane.dtype=="torch.float32"?"Float32":"BFloat16")&&
    m.at("memory_config")==J({{"tensor_memory_layout","Interleaved"},{"buffer_type","DRAM"}}),
    "in-place initialized source physical descriptor differs");
 };
 physical(p.at("source_state_tensor"));
 const auto&initial=plan.at("blocks").at("initialization");const auto&w=p.at("initialization");
 const auto&producer=initial.at(integer(w.at("producer_event")));
 require(producer.at("kind")=="submit"&&producer.at("source_call")==w.at("producer_call")&&
   producer.at("program")==w.at("program")&&integer(producer.at("outputs").at(integer(w.at("output_port"))))==root&&
   integer(producer.at("source_call"))<integer(update.at("source_call")),"in-place owner lacks its actual initialization submit");
 module(w.at("module"),producer);physical(w.at("output_tensor"));
 require(p.at("source_CPU_initializers")==plan.at("CPU_initializer_source")&&
   native_typed_terminal::sha(p.at("source_lineage").at("sha256")),"in-place initialized source creator/lineage pin differs");
 std::map<uint64_t,size_t>definitions;for(size_t i=0;i<initial.size();++i)for(const auto&label:initial.at(i).at("outputs"))
  require(definitions.emplace(integer(label),i).second,"in-place initialized source definition is ambiguous");
 std::set<size_t>selected;J segments=J::array();
 std::function<void(uint64_t)>visit=[&](uint64_t label){
  require(definitions.count(label),"in-place initialized owner uses a future/dynamic root");const auto i=definitions.at(label);
  if(selected.count(i)){return;}
  const auto&op=initial.at(i);const auto kind=op.at("kind").get<std::string>();
  require(op.at("outputs").size()==1&&(kind=="submit"||kind=="toLayout"||kind=="create_owned_host"||kind=="create_borrowed_host")&&
    integer(op.at("source_call"))<=integer(producer.at("source_call")),"in-place initialization has an unrepresented effect");
  for(const auto&input:op.at("inputs")){const auto value=integer(input);require(definitions.count(value)&&definitions.at(value)<i,
    "in-place source initialization is not closed and ordered");visit(value);}
  if(kind=="create_owned_host"||kind=="create_borrowed_host"){
   const auto key=op.at("initializer").get<std::string>();const auto&e=plan.at("initializers").at(key);
   require(op.at("inputs").empty()&&!op.contains("dynamic_role")&&e.at("bytes")==op.at("bytes")&&
     e.at("kind")=="CPU_creator_segment"&&e.at("origin")=="ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS"&&
     native_typed_terminal::sha(e.at("sha256")),"in-place source creator is not original initialized HOST words");
   segments.push_back(J{{"source_call",op.at("source_call")},{"initializer",key},{"entry",e}});
  }else if(kind=="toLayout")require(op.at("inputs").size()==1&&op.at("retain_option")==1,"in-place original layout transport differs");
  selected.insert(i);
 };
 visit(root);J events=J::array();for(const auto i:selected)events.push_back(initial.at(i));
 require(!segments.empty()&&events==w.at("closed_source_definition_events")&&segments==w.at("creator_segments"),
   "in-place initialized closure or original creator segment witness differs");
}
inline J source_pin(const J&plan){
 if(plan.contains("public_typed_optimizer_terminal_owners"))return plan.at("public_typed_optimizer_terminal_owners").at("state_layout");
 return plan.at("source_initial_optimizer_owner_proof").at("source_state_layout");
}
inline std::pair<uint64_t,uint64_t> clocks(const J&plan){
 const auto step=integer(plan.value("initial_optimizer_step",J(0)));
 uint64_t micro=0;
 if(step){const auto&r=plan.at("resume_identity");
  require(integer(r.at("initial_optimizer_step"))==step,"initial audit resume optimizer clock differs");
  micro=integer(r.at("initial_micro_step"));require(micro>=step,"initial audit resume microclock precedes optimizer");
 }
 return {step,micro};
}
inline std::vector<Owner> validate(const J&plan,const J&layout,const std::vector<native_typed_terminal::Lane>&typed){
 const auto&policy=plan.at("public_initial_state_audit");
 const auto clock=clocks(plan);
 require(policy.at("contract")=="SOURCE_COMPLETED_INITIAL_OPTIMIZER_WORDS_V1"&&
   policy.at("maximum_chunk_bytes")==8*1024*1024&&policy.at("initial_optimizer_step")==clock.first&&
   policy.at("initial_micro_step")==clock.second&&policy.at("invocation_generation")==0&&
   policy.at("state_layout")==source_pin(plan),"initial audit policy differs from source or resume boundary");
 std::vector<native_typed_terminal::Lane> lanes=typed;
 J proofs;
 if(!lanes.empty()){
  proofs=plan.at("source_initial_optimizer_owner_proofs_by_lane");
  require(proofs.is_array()&&proofs.size()==lanes.size(),"initial audit omits original precision lanes");
 }else{
  require(!layout.contains("source_typed_optimizer_lanes"),"initial audit cannot flatten typed lanes");
  const auto shape=layout.at("physical_optimizer_shape").get<std::vector<uint32_t>>();
  const auto dtype=layout.value("state_dtype",std::string("torch.bfloat16"));
  require(shape.size()==2&&shape[0]>0&&shape[0]%768==0&&shape[1]==32&&
    (dtype=="torch.bfloat16"||dtype=="torch.float32"),"initial audit singular physical precision/shape differs");
  const bool fp32=dtype=="torch.float32";const uint64_t item=fp32?4:2;
  std::vector<std::string>names;
  for(const auto&r:layout.at("regions"))if(!r.at("parameter_name").is_null())names.push_back(r.at("parameter_name").get<std::string>());
  require(!names.empty(),"initial audit singular source has no trainable parameters");
  lanes.push_back({0,0,uint64_t(shape[0])*32*item,item,1024*item,uint32_t(fp32?0:2),"optimizer_state",dtype,shape,names});
  proofs=J::array({plan.at("source_initial_optimizer_owner_proof")});
 }
 std::map<uint64_t,J> definitions;
 std::set<uint64_t> initialized;
 for(const std::string block:{"initialization","first"})for(const auto&op:plan.at("blocks").at(block))
  for(const auto&out:op.at("outputs")){
   const auto label=integer(out);definitions.emplace(label,op);
   if(block=="initialization")initialized.insert(label);
  }
 const auto&state=plan.at("experimental_owned_forward").at("optimizer_state_cells");
 std::set<uint64_t>state_labels;for(const auto&label:state)state_labels.insert(integer(label));
 std::set<uint64_t>used;std::vector<Owner>result;
 for(size_t i=0;i<lanes.size();++i){auto lane=lanes.at(i);const auto&p=proofs.at(i);
  require(p.at("future_output_alias_credit")==false&&native_typed_terminal::sha(p.at("kernel_source_sha256")),
    "initial audit lacks original merge/no-future-alias proof");
  if(!typed.empty()){
   const auto&a=plan.at("public_typed_optimizer_terminal_owners");
   require(p.at("contract")=="EXACT_TYPED_RAW_WORD_MERGE_ORIGINAL_STATE_INPUT_V1"&&p.at("lane")==lane.lane&&
     p.at("tensor_key")==lane.tensor_key&&p.at("source_identity")==a.at("source_identity")&&
     p.at("terminal_layout_sha256")==a.at("terminal_layout_sha256"),"initial audit typed source proof differs");
  }else require((p.at("contract")=="EXACT_RAW_WORD_MERGE_ORIGINAL_STATE_INPUT_V1"||inplace_contract(p))&&
    p.at("source_state_layout")==source_pin(plan),"initial audit singular source proof differs");
  const auto root=integer(p.at("original_initialized_owner"));
  require(initialized.count(root)&&state_labels.count(root)&&used.insert(root).second,"initial audit is not an initialized source state owner");
  const J*merge=nullptr;
  for(const auto&op:plan.at("blocks").at("first"))if(op.at("source_call")==p.at("producer_call")){
   require(!merge,"initial audit original merge is not unique");merge=&op;
  }
  require(merge&&merge->at("kind")=="submit","initial audit original first merge missing");
  if(inplace_contract(p))inplace_source_witness(plan,p,lane,*merge);
  const auto input=integer(merge->at("inputs").at(integer(p.at("original_state_input_port"))));
  auto current=input;std::vector<uint64_t>candidates;
  for(const auto&label:p.at("retained_conversion_owners")){
   const auto value=integer(label);require(value==current&&value!=root,"initial audit conversion chain differs");
   const auto&op=definitions.at(value);
   require(op.at("kind")=="toLayout"&&op.at("inputs").size()==1&&op.at("outputs").size()==1&&
     integer(op.at("outputs").at(0))==value,"initial audit conversion is not original layout-only transport");
   if(initialized.count(value))candidates.push_back(value);
   current=integer(op.at("inputs").at(0));
  }
  require(current==root,"initial audit conversion chain does not reach initialized source");
  candidates.push_back(root);lane.label=root;
  result.push_back({lane,root,input,std::move(candidates)});
 }
 return result;
}
}

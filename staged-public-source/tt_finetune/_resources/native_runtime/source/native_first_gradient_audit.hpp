#pragma once
// Policy and physical-word inspection only. No completion is emulated.
#include "native_initial_state_audit.hpp"
namespace native_first_gradient {
using J=nlohmann::json;
using native_typed_terminal::integer;
using native_typed_terminal::require;
struct Binding{native_typed_terminal::Lane lane;size_t event,input_port;};
inline uint64_t epoch_control_bytes(uint64_t lanes){
 require(lanes>0&&lanes<=512,"first gradient bounded actual typed lane count");
 return ((4096+lanes*128+32767)/32768)*32768+2*32768;
}
inline std::vector<Binding> validate(const J&plan){
 const auto&p=plan.at("public_first_gradient_audit");
 require(p==plan.at("source_first_gradient_observation")&&p.at("contract")=="NATIVE_FIRST_PRECLIP_PHYSICAL_GRADIENT_WORDS_V1"&&
  p.at("body")=="first"&&p.at("maximum_chunk_bytes")==8*1024*1024&&p.at("actual_allocator_and_safety_guards_unchanged")==true&&
  p.at("Source_probes_are_NOT_current_Native_words")==true,"first gradient source observation policy differs");
 const auto clocks=native_initial_audit::clocks(plan);
 require(p.at("previous_optimizer_step")==clocks.first&&p.at("pending_optimizer_step")==clocks.first+1&&
  p.at("initial_micro_step")==clocks.second&&integer(p.at("microbatch_count"))>0&&
  integer(p.at("completed_micro_step"))==clocks.second+integer(p.at("microbatch_count")),"first gradient clocks are not the pending first update");
 const auto&body=plan.at("blocks").at("first");std::set<uint64_t>labels;std::vector<Binding>out;uint64_t total=0;
 for(const auto&row:p.at("lanes")){
  const auto index=out.size();require(row.at("lane")==index,"first gradient lanes must retain actual source order");
  const auto event=integer(row.at("source_event")),port=integer(row.at("source_input_port")),label=integer(row.at("source_label"));
  require(event<body.size()&&body.at(event).at("kind")=="submit"&&body.at(event).at("source_call")==row.at("source_call")&&
   port<body.at(event).at("inputs").size()&&body.at(event).at("inputs").at(port)==label&&labels.insert(label).second,
   "first gradient is not its unique original copy-consumer argument");
  bool defined=false;
  for(const auto&op:plan.at("blocks").at("initialization"))for(const auto&id:op.at("outputs"))defined|=id==label;
  for(size_t i=0;i<event;++i)for(const auto&id:body.at(i).at("outputs"))defined|=id==label;
  require(defined,"first gradient cannot use an uninitialized or future owner");
  const auto shape=row.at("gradient_shape").get<std::vector<uint32_t>>();const auto dtype=row.at("dtype").get<std::string>();
  require(shape.size()==2&&shape[0]>0&&shape[0]%256==0&&shape[1]==32&&
   (dtype=="torch.bfloat16"||dtype=="torch.float32"),"first gradient complete physical type is not represented");
  const uint64_t width=dtype=="torch.float32"?4:2,bytes=uint64_t(shape[0])*32*width;
  require(row.at("bytes")==bytes&&total<=UINT64_MAX-bytes,"first gradient physical extent differs");total+=bytes;
  out.push_back({{index,label,bytes,width,1024*width,uint32_t(width==4?0:2),"gradient.lane_"+std::to_string(index),dtype,
   shape,row.at("parameter_names").get<std::vector<std::string>>()},size_t(event),size_t(port)});
 }
 require(!out.empty()&&p.at("extra_snapshot_DRAM_bytes")==total,"first gradient snapshot reservation omits a lane");
 const auto controls=epoch_control_bytes(out.size());
 require(p.at("extra_control_DRAM_bytes")==controls&&total<=UINT64_MAX-controls&&
  p.at("additional_total_diagnostic_DRAM_bytes")==total+controls&&p.at("control_declared_CB_bytes_per_core")==12288,
  "first gradient physical control/snapshot reservation differs");
 for(const auto&value:p.at("discarded_preparation_probe_reads")){
  const auto index=integer(value);require(index<body.size()&&body.at(index).at("kind")=="to_host","first gradient probe read binding differs");
  for(size_t i=index+1;i<body.size();++i)for(const auto&input:body.at(i).at("inputs"))for(const auto&output:body.at(index).at("outputs"))
   require(input!=output,"discarded preparation probe cannot feed numerical work");
 }
 return out;
}
struct WordCounts{uint64_t words=0,nonfinite=0,nonzero=0,positive_zero=0,negative_zero=0;
 void add(const std::vector<std::byte>&bytes,uint64_t item){
  require((item==2||item==4)&&bytes.size()%item==0,"first gradient partial physical word");
  for(size_t at=0;at<bytes.size();at+=item){uint32_t word=0;std::memcpy(&word,bytes.data()+at,item);
   const uint32_t sign=item==2?0x8000u:0x80000000u,exponent=item==2?0x7f80u:0x7f800000u;
   ++words;nonfinite+=(word&exponent)==exponent;
   if(word&~sign)++nonzero;else if(word&sign)++negative_zero;else++positive_zero;
  }
 }
 J document()const{return J{{"physical_words",words},{"nonfinite_words",nonfinite},{"magnitude_nonzero_words",nonzero},
  {"positive_zero_words",positive_zero},{"negative_zero_words",negative_zero}};}
};
}

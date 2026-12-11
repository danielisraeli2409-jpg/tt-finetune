// Component only: ORIGINAL captured scalar programs, original SDK submission.
// HOST supplies exact integer counter DATA; no pow/divide/sqrt/optimizer math.
extern "C" int tt_source_counter_rebind_component(const char* definition,const char* physical,const char* word_path){
 using namespace compact;using namespace tt::runtime;using J=nlohmann::json;
 std::unique_ptr<Run,Drain>owner(new Run);
 try{
  need(!scope_owners_quarantined,"prior failed drain");configure();phase="source_counter_rebind";
  std::ifstream f(definition);need(bool(f),"missing source counter component");J m;f>>m;
  need(m.at("schema")=="SOURCE_STATIC_SCALAR_COUNTER_COMPONENT_V2"&&m.at("numerical_images_modified")==false,
       "counter component source contract");
  const auto variants=m.at("original_schedule_variants");need(variants.size()>=2,"insufficient original unit-slice variants");
  auto&run=*owner;
  for(const auto&row:variants){
   const auto&image=row.at("binary");auto binary=Binary::loadFromPath(image.at("path").get<std::string>().c_str());check_binary(binary);
   need(run.binaries.emplace(image.at("binary_id"),std::move(binary)).second,"duplicate original scalar instance");
  }
  const auto&selected=m.at("reusable_variant");const uint64_t candidate_id=std::numeric_limits<uint64_t>::max();
  auto candidate=Binary::loadFromPath(selected.at("binary").at("path").get<std::string>().c_str());check_binary(candidate);
  need(run.binaries.emplace(candidate_id,std::move(candidate)).second,"candidate Binary collision");
  std::set<const void*>handles,caches;
  for(auto&[id,binary]:run.binaries)need(handles.insert(binary.handle.get()).second&&caches.insert(binary.getProgramDescCache().get()).second,
     "Source and candidate must have independent private Binary/cache owners");
  need(getNumAvailableDevices()==1,"exactly one leased card");MeshDeviceOptions options;
  options.deviceIds={0};options.meshShape=std::vector<uint32_t>{1,1};options.numHWCQs=1;options.enableProgramCache=true;options.traceRegionSize=0;
  run.device=openMeshDevice(options);const auto device=*run.device;const auto fds=fd_json(physical);ExclusiveWords words(word_path);
  const auto original=m.at("HOST_counter_vector").get<std::vector<float>>();need(original.size()>=2&&original.size()<=(1ULL<<20),"original bounded counter vector shape");
  for(size_t i=0;i<original.size();++i)need(original[i]==float(i),"original literal counter vector changed");
  std::map<uint64_t,Layout>layouts;
  auto evaluate=[&](uint64_t id,uint32_t program,size_t slot,uint32_t counter){
   need(slot<original.size()&&counter<=16777215,"exact Float32 integer counter range");
   auto values=original;values[slot]=float(counter);
   run.host_storage.emplace_back(values.size()*sizeof(float));auto&storage=run.host_storage.back();std::memcpy(storage.data(),values.data(),storage.size());
   auto host=createBorrowedHostTensor(storage.data(),{uint32_t(original.size())},{1},4,tt::target::DataType::Float32);run.hold(host,true);
   if(!layouts.count(id))layouts.emplace(id,getLayout(run.binaries.at(id),program,0));
   const int flag=m.at("original_toLayout_retain_option");std::optional<bool>retain;if(flag>=0)retain=flag!=0;
   auto converted=toLayout(host,device,layouts.at(id),retain);run.hold(converted,true);
   std::vector<Tensor>bound{converted};run.inflight_inputs=bound;
   run.inflight_outputs=submit(device,run.binaries.at(id),program,bound);
   need(run.inflight_outputs.size()==2,"original scalar output arity");
   // Pin ALL returned outputs before the first potentially throwing readback.
   // Existing Drain then owns every in-flight root on both success and error.
   for(auto&tensor:run.inflight_outputs)run.hold(tensor,true);
   std::vector<std::vector<std::byte>>output;
   for(auto&tensor:run.inflight_outputs){
    need(getTensorShape(tensor)==std::vector<uint32_t>{32,32}&&getTensorDataType(tensor)==tt::target::DataType::Float32,"original scalar output ABI");
    auto bytes=blocking_words(tensor);need(bytes.size()==4096,"full physical FP32 tile required");
    for(size_t i=0;i<bytes.size();i+=4){float value;std::memcpy(&value,bytes.data()+i,4);need(std::isfinite(value),"nonfinite actual scalar output");}
    output.push_back(std::move(bytes));
   }
   return output;
  };
  J rows=J::array();uint64_t compared=0;
  for(const auto&probe:m.at("counter_probes")){
   const uint32_t counter=probe.at("counter");const auto&reference=variants.at(probe.at("reference_variant").get<size_t>());
   phase="source_counter_"+std::to_string(counter);
   auto expected=evaluate(reference.at("binary").at("binary_id"),reference.at("program"),reference.at("slice_index"),counter);
   auto actual=evaluate(candidate_id,selected.at("program"),selected.at("slice_index"),counter);
   need(expected==actual,"SOURCE_COUNTER_REBIND_SIGNED_WORD_MISMATCH");J ports=J::array();
   for(size_t port=0;port<2;++port){const auto offset=words.bytes;words.append(expected[port]);words.append(actual[port]);
    ports.push_back(J{{"port",port},{"reference_offset",offset},{"candidate_offset",offset+4096},{"bytes",4096}});compared+=1024;}
   rows.push_back(J{{"counter",counter},{"optimizer_step",counter+1},{"reference_variant",probe.at("reference_variant")},
    {"reference_original_slice",reference.at("slice_index")},{"candidate_original_slice",selected.at("slice_index")},{"records",ports},{"exact",true}});
  }
  auto right=evaluate(candidate_id,selected.at("program"),selected.at("slice_index"),4);
  auto wrong=evaluate(candidate_id,selected.at("program"),selected.at("slice_index"),1);
  need(right!=wrong,"real wrong-counter negative was not detected");words.durable();owner.reset();need(!scope_owners_quarantined,"counter component close");
  report=J{{"status","SOURCE_STATIC_SCALAR_COUNTER_REBIND_SIGNED_WORD_PASS"},{"records",rows},{"compared_Float32_signed_words",compared},
   {"negative_wrong_counter_detected",true},{"separate_reference_candidate_Binary_private_caches",true},{"all_HOST_backings_retained_until_close",true},
   {"physical_device_fds",J::parse(fds)},{"device_closed",true},{"trace_replay",false},{"numerical_images_modified",false},
   {"CPU_scalar_arithmetic_or_training_reference",false},{"first_step_special_fused_path_NOT_replaced",true},
   {"reference_scope","UNCHANGED_CAPTURED_SOURCE_KERNELS_WITH_EXPLICIT_INTEGER_COUNTER_INPUTS;NOT_NEW_MODEL_REFERENCE"},
   {"whole_training_FULL_unbounded_iteration_or_clean_performance_acceptance",false}}.dump();return 0;
 }catch(const std::exception&e){return fail(e);}
}

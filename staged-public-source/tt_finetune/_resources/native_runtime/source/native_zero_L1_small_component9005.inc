extern "C" int tt_zero_small_L1_interval(const char* specification){
 try{
  const auto value=nlohmann::json::parse(specification);
  native_zero_l1_small::interval(value.at("address"),value.at("bytes"),
    value.at("private"),value.at("foreign"),value.at("physical_end"));
  report=nlohmann::json{{"status","HOST_CB_GUARD_INTERVAL_ACCEPTED"},{"hardware_opened",false}}.dump();return 0;
 }catch(const std::exception& error){
  report=nlohmann::json{{"status","HOST_CB_GUARD_INTERVAL_REJECTED"},{"error",error.what()},
    {"hardware_opened",false}}.dump();return 1;
 }
}

extern "C" int tt_zero_small_L1_guard_component(const char* path,const char* physical){
 using namespace tt::runtime;
 using namespace tt::tt_metal;
 using namespace tt::tt_metal::distributed;
 using J=nlohmann::json;
 std::vector<uint32_t> foreign_words,foreign_after;
 std::shared_ptr<MeshBuffer> foreign;
 std::unique_ptr<compact::Run,compact::Drain> owner(new compact::Run);
 try{
  configure();phase="zero_request_sharded_small_L1_guard_component";
  std::ifstream f(path);J spec;f>>spec;
  need(spec.at("contract")=="ZERO_REQUEST_SHARDED_SMALL_L1_GUARD_COMPONENT_V1"&&
    spec.at("source_static_L1_and_small_tensor_outputs_absent")==true,"small guard source contract");
  need(getNumAvailableDevices()==1,"one leased card");
  MeshDeviceOptions o;o.deviceIds={0};o.meshShape=std::vector<uint32_t>{1,1};
  o.numHWCQs=1;o.enableProgramCache=true;o.traceRegionSize=0;
  owner->device=openMeshDevice(o);auto device=*owner->device;
  auto* mesh=&device.as<MeshDevice>(DeviceRuntime::TTNN);const auto fds=fd_json(physical);
  const auto before=getMemoryView(device).at(MemoryBufferType::L1);
  const uint32_t banks=before.numBanks;
  owner->owned_phase_workspace=std::shared_ptr<void>(tt_owned_phase_workspace_open(mesh,8,32ULL<<20),tt_owned_phase_workspace_close);
  foreign=native_zero_l1_small::reserve(mesh,banks);
  foreign_words.resize(uint64_t(banks)*4096/4);
  for(size_t i=0;i<foreign_words.size();++i)foreign_words[i]=i%2?0x80000000u:0x719a0000u+uint32_t(i);
  tt::tt_metal::detail::WriteToBuffer(*foreign->get_reference_buffer(),ttsl::Span<const uint8_t>(
    reinterpret_cast<const uint8_t*>(foreign_words.data()),foreign_words.size()*4));
  Finish(mesh->mesh_command_queue(uint8_t(0)));
  tt_owned_phase_workspace_reserve_small_L1_guards(banks,foreign->get_reference_buffer(),
    spec.at("normal_L1_pool_top"),spec.at("physical_L1_end"),spec.at("source_CB_end"));
  const uint64_t poisoned=tt_owned_phase_workspace_L1_poison();
  need(poisoned==uint64_t(banks)*4096,"complete unchanged-size private guard was not poisoned");
  J negatives=J::array();
  for(const bool small:{false,true}){
   std::string rejection;tt_owned_phase_workspace_routing(1);
   try{
    if(small){auto unexpected=native_zero_l1_small::reserve(mesh,banks);}
    else{auto unexpected=Buffer::create(mesh,uint64_t(banks)*4096,4096,BufferType::L1);}
   }catch(const std::exception& error){rejection=error.what();}
   tt_owned_phase_workspace_routing(0);
   need(rejection=="ZERO_REQUEST_SMALL_L1_GUARD_REJECTED_UNEXPECTED_SDK_TENSOR_ALLOCATION",
     "unexpected L1 tensor request was not rejected before allocation");
   negatives.push_back(J{{"requested_pool",small?"L1_SMALL":"L1"},{"rejection",rejection}});
  }
  Finish(mesh->mesh_command_queue(uint8_t(0)));
  tt_owned_phase_small_L1_verify();
  foreign_after.resize(foreign_words.size());
  tt::tt_metal::detail::ReadFromBuffer(*foreign->get_reference_buffer(),reinterpret_cast<uint8_t*>(foreign_after.data()));
  need(foreign_after==foreign_words,"foreign full signed words changed during guard control");
  const auto after=getMemoryView(device).at(MemoryBufferType::L1);
  need(after.totalBytesAllocatedPerBank==before.totalBytesAllocatedPerBank,
    "small guards accidentally consumed the normal L1 pool");
  const auto receipt=J::parse(tt_owned_phase_workspace_L1_summary());
  const uint64_t peer=foreign->address();
  Finish(mesh->mesh_command_queue(uint8_t(0)));
  foreign.reset();owner.reset();need(!scope_owners_quarantined,"small guard component close failed");
  report=J{{"status","FULL_SIZE_SHARDED_SMALL_L1_PRIVATE_AND_FOREIGN_SIGNED_WORDS_EXACT"},
    {"actual_L1_banks",banks},{"private_root",receipt},{"private_root_poisoned_and_compared_bytes",poisoned},
    {"foreign_holder_compared_bytes",foreign_words.size()*4},{"foreign_address_per_core",peer},
    {"foreign_bytes_per_core",4096},{"normal_L1_pool_allocated_bytes_unchanged",true},
    {"both_unexpected_SDK_tensor_domains_rejected",negatives},
    {"physical_device_fds",J::parse(fds)},{"device_closed",true},
    {"actual_model_CB_execution_NOT_performed_by_this_component",true},
    {"training_or_full_physical_peak_acceptance",false}}.dump();return 0;
 }catch(const std::exception& error){
  try{
   if(owner&&owner->device){
    tt_owned_phase_workspace_routing(0);
    Finish(owner->device->as<MeshDevice>(DeviceRuntime::TTNN).mesh_command_queue(uint8_t(0)));
   }
   foreign.reset();owner.reset();
  }catch(...){
   new std::shared_ptr<MeshBuffer>(std::move(foreign));owner.release();scope_owners_quarantined=true;
  }
  return fail(error);
 }
}

// Integer transport diagnostic only. No model, optimizer or accuracy claim.
extern "C" int tt_shared_frozen_lookup_component12754(const char* spec_path,const char* physical){
 using namespace tt::runtime;using namespace tt::tt_metal;using namespace tt::tt_metal::distributed;
 using J=nlohmann::json;
 std::unique_ptr<compact::Run,compact::Drain> owner(new compact::Run);
 try{
  configure();phase="shared_frozen_lookup_component";need(getNumAvailableDevices()==1,"one leased card required");
  MeshDeviceOptions options;options.deviceIds={0};options.meshShape=std::vector<uint32_t>{1,1};options.numHWCQs=1;
  options.enableProgramCache=true;options.traceRegionSize=0;owner->device=openMeshDevice(options);
  auto device=*owner->device;auto*mesh=&device.as<MeshDevice>(DeviceRuntime::TTNN);const auto fds=fd_json(physical);
  need(mesh->num_dram_channels()==8,"qualified actual bank geometry required");
  J spec;{std::ifstream stream(spec_path);need(bool(stream),"component specification missing");stream>>spec;}
  const std::string manifest_path=spec.at("lookup_manifest").get<std::string>();
  auto lookup=std::make_unique<frozen_device_lookup::Lookup>(mesh,manifest_path);auto module=lookup->module();
  const auto& manifest=lookup->specification();const uint32_t rows=lookup->rows,width=lookup->width,vocab=lookup->vocab;
  need(lookup->epochs==4&&vocab==256&&width==256&&rows==96,"bounded adversarial transport component geometry");
  frozen_device_lookup::Mapping matrix_data(manifest.at("matrix_storage").at("path"));
  frozen_device_lookup::Mapping ids_data(manifest.at("integer_token_tape").at("path"));
  need(matrix_data.bytes==lookup->matrix_bytes,"component logical source extent");
  std::vector<uint16_t> source(matrix_data.bytes/2);std::memcpy(source.data(),matrix_data.data,matrix_data.bytes);
  // Every possible 16-bit encoding, including signed zero and NaN payloads.
  std::vector<bool> represented(65536,false);for(auto word:source)represented[word]=true;
  need(std::all_of(represented.begin(),represented.end(),[](bool x){return x;}),"adversarial source must cover all raw words");
  auto tiled=tilize_nfaces<uint16_t>(source,vocab,width);
  for(auto&word:tiled)if(word==0x8000u)word=0; // explicit converted-source signed-zero contract test
  auto reserve=[&](uint64_t bytes,uint32_t page){DeviceLocalBufferConfig config;config.page_size=page;config.buffer_type=BufferType::DRAM;
   return MeshBuffer::create(ReplicatedBufferConfig{.size=bytes},config,mesh);};
  auto external=reserve(tiled.size()*2,2048);std::weak_ptr<MeshBuffer> lifetime=external;
  auto foreign=reserve(32768,4096),counter=reserve(32768,4096);
  std::vector<uint32_t> sentinel(8192,0x81234567u),control(8192,0);
  tt::tt_metal::detail::WriteToBuffer(*external->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(tiled.data()),tiled.size()*2));
  tt::tt_metal::detail::WriteToBuffer(*foreign->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(sentinel.data()),32768));
  need(external->get_reference_buffer()->device()==mesh->get_device(size_t(0),size_t(0)),"component must exercise actual selected physical-member Buffer view");
  lookup->share_source_exact_tiled_matrix(external->get_reference_buffer(),external,*module);external.reset();
  need(!lifetime.expired(),"shared source owner released before lookup lifetime");
  uint64_t compared=0;J cases=J::array();
  const auto* ids=static_cast<const uint32_t*>(ids_data.data);
  for(uint32_t active_rows:{rows,64u,32u})for(bool row_major:{false,true})for(bool tape:{false,true}){
   auto active_module=lookup->module(active_rows);
   const uint64_t frame_bytes=uint64_t(active_rows)*width*2;
   auto output=reserve(frame_bytes*(tape?4:1),row_major?width*2:2048);
   need(!lookup->sources_overlap(output->address(),output->get_backing_buffer()->aligned_size_per_bank()),"lookup output aliases a source owner");
   std::vector<uint16_t> expected(frame_bytes*(tape?4:1)/2,0x7fc1),actual(expected.size());
   tt::tt_metal::detail::WriteToBuffer(*output->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(expected.data()),expected.size()*2));
   for(uint32_t epoch=0;epoch<4;++epoch){
    control[0]=epoch;tt::tt_metal::detail::WriteToBuffer(*counter->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(control.data()),32768));
    active_module->bind(counter->address(),output->address(),tape,true,row_major);active_module->enqueue();Finish(mesh->mesh_command_queue(uint8_t(0)));
    std::vector<uint16_t> logical(uint64_t(active_rows)*width);
    for(uint32_t row=0;row<active_rows;++row){const auto token=ids[epoch*rows+row];need(token<vocab,"component token range");
     std::copy_n(source.begin()+uint64_t(token)*width,width,logical.begin()+uint64_t(row)*width);}
    const auto packed=row_major?logical:tilize_nfaces<uint16_t>(logical,active_rows,width);
    std::copy(packed.begin(),packed.end(),expected.begin()+(tape?uint64_t(epoch)*active_rows*width:0));
    tt::tt_metal::detail::ReadFromBuffer(*output->get_reference_buffer(),reinterpret_cast<uint8_t*>(actual.data()));
    need(actual==expected,"shared tiled lookup physical raw words differ");compared+=actual.size()*2;
    cases.push_back(J{{"epoch",epoch},{"active_rows",active_rows},{"token_tape_stride_rows",rows},{"row_major_output",row_major},{"tape_output",tape},{"all_physical_raw_words_exact",true},{"compared_bytes",actual.size()*2}});
   }
  }
  std::vector<uint16_t> matrix_after(tiled.size());tt::tt_metal::detail::ReadFromBuffer(*lifetime.lock()->get_reference_buffer(),reinterpret_cast<uint8_t*>(matrix_after.data()));
  need(matrix_after==tiled,"shared source matrix changed");
  std::vector<uint32_t> foreign_after(sentinel.size());tt::tt_metal::detail::ReadFromBuffer(*foreign->get_reference_buffer(),reinterpret_cast<uint8_t*>(foreign_after.data()));
  need(foreign_after==sentinel,"foreign source ownership guard changed");
  const auto lookup_summary12808=lookup->exact_row_summary();
  module.reset();lookup.reset();need(lifetime.expired(),"shared matrix owner leaked past lookup destruction");
  foreign.reset();counter.reset();owner.reset();need(!scope_owners_quarantined,"component device close failed");
  report=J{{"status","VARIABLE_ROWS_SHARED_FROZEN_LOOKUP_ALL_RAW_WORDS_EXACT"},{"cases",cases},{"compared_physical_bytes",compared},
   {"all65536_raw16bit_encodings_exercised",true},{ "source_negative_zero_canonicalized_for_transport_test",true},{"signed_zero_row_transport",lookup_summary12808},{ "selected_physical_member_reference_buffer_exercised",true},{"four_changing_input_epochs",true},{"source_matrix_unchanged",true},
   {"external_owner_retained_until_lookup_destruction",true},{"external_owner_released_after_lookup_destruction",true},
   {"foreign_DRAM_holder_preserved",true},{"physical_device_fds",J::parse(fds)},{"device_closed",true},
   {"no_model_or_training_or_performance_acceptance",true}}.dump();return 0;
 }catch(const std::exception&error){return fail(error);}
}

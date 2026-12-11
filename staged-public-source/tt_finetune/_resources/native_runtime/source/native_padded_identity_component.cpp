extern "C" int tt_periodic_padded_identity_component10278(const char* path,const char* physical_card){
 using namespace compact;using namespace tt::runtime;using namespace tt::tt_metal;using namespace tt::tt_metal::distributed;
 std::vector<std::shared_ptr<std::vector<uint8_t>>> backings;
 std::unique_ptr<Run,Drain> owner(new Run);
 try{
  configure();phase="compact_streamed_identity_reset_component";std::ifstream file(path);J spec;file>>spec;
  need(spec.at("contract")=="ORIGINAL_STREAMED_IDENTITY_COMPACT_PHYSICAL_RESET_V1","compact reset component contract");
  need(getNumAvailableDevices()==1,"one leased component device");MeshDeviceOptions options;options.deviceIds={0};options.meshShape=std::vector<uint32_t>{1,1};options.numHWCQs=1;options.enableProgramCache=true;options.traceRegionSize=0;
  owner->device=openMeshDevice(options);auto device=*owner->device;auto*mesh=&device.as<MeshDevice>(DeviceRuntime::TTNN);const auto fds=fd_json(physical_card);
  auto make_buffer=[&](uint64_t bytes,uint32_t page){DeviceLocalBufferConfig cfg;cfg.page_size=page;cfg.buffer_type=BufferType::DRAM;return MeshBuffer::create(ReplicatedBufferConfig{.size=bytes},cfg,mesh);};
  auto read_raw=[&](Buffer* buffer){need(buffer && buffer->size()>0 && buffer->size()<=(32ULL<<20),"bounded component readback");std::vector<uint8_t> raw(buffer->size());tt::tt_metal::detail::ReadFromBuffer(*buffer,raw.data());return raw;};
  auto write_raw=[&](Buffer* buffer,const std::vector<uint8_t>&raw){need(raw.size()==buffer->size(),"component write bound");tt::tt_metal::detail::WriteToBuffer(*buffer,ttsl::Span<const uint8_t>(raw.data(),raw.size()));};
  auto foreign=make_buffer(32768,4096);std::vector<uint8_t> foreign_words(32768);for(size_t i=0;i<foreign_words.size();++i)foreign_words[i]=uint8_t(i*13+71);write_raw(foreign->get_reference_buffer(),foreign_words);
  J results=J::array();uint64_t compared=0,negatives=0;
  for(const auto&c:spec.at("cases")){
   auto binary=Binary::loadFromPath(c.at("image").at("path").get<std::string>().c_str());check_binary(binary);auto layout=getLayout(binary,c.at("program"),c.at("port"));
   const auto shape=c.at("shape").get<std::vector<uint32_t>>();const auto stride=c.at("stride").get<std::vector<int64_t>>();const uint64_t bytes=c.at("bytes"),dtype=c.at("data_type_enum"),item=c.at("itemsize");const auto&i=c.at("initializer");
   need(shape.size()==2 && shape[0]>0 && shape[1]>0 && shape[0]<=UINT32_MAX-31 && shape[1]<=UINT32_MAX-31 && uint64_t(shape[0])*shape[1]>=11 && stride==std::vector<int64_t>{int64_t(shape[1]),1} && bytes==uint64_t(shape[0])*shape[1]*item,"component eligible padded source geometry");
   const bool dense=i.at("kind")=="source_defined_dense_identity_v1";
   need(dense||i.at("kind")=="source_defined_streamed_identity_v1","component original identity protocol");
   const uint32_t prefix_words=dense?12:11;
   need(uint64_t(shape[0])*shape[1]>=prefix_words,"component source signature extent");
   auto fill=[&](void* data,uint64_t count,uint64_t step){
    if(dense)modular_dense_identity_044(data,count,dtype,item,i.at("namespace"),i.at("serial"));
    else modular_seed::fill(data,count,dtype,i.at("layer"),i.at("namespace"),modular_seed::serial_at(i.at("serial_at_origin"),i.at("serial_stride_per_step"),i.at("runtime_step_origin"),step));
   };
   auto serial=[&](uint64_t step){return modular_seed::serial_at(i.at("serial_at_origin"),i.at("serial_stride_per_step"),i.at("runtime_step_origin"),step);};
   auto original=[&](uint64_t step){
    auto storage=std::make_shared<std::vector<uint8_t>>(bytes);fill(storage->data(),bytes,step);backings.push_back(storage);
    auto host=createBorrowedHostTensor(storage->data(),shape,stride,item,static_cast<tt::target::DataType>(dtype));owner->hold(host,true);
    auto value=toLayout(host,device,layout,true);owner->hold(value,true);Finish(mesh->mesh_command_queue(uint8_t(0)));
    need(getTensorShape(value)==shape && uint64_t(getTensorDataType(value))==dtype,"component original output ABI");return value;
   };
   auto input_desc=J::parse(binary.getProgramInputsAsJson(c.at("program").get<uint32_t>())).at(c.at("port").get<uint32_t>()).at("desc");need(input_desc.at("layout").at("memory_desc").at("tile_shape")==J{{"x",32},{"y",32}},"component needs actual original tiled layout");auto first=original(2);auto*first_buffer=step_tensor_buffer(step_ttnn_tensor(first));const auto source=recurrent_device_phase::physical(first_buffer);
   need(source.bytes==uint64_t((shape[0]+31)/32)*((shape[1]+31)/32)*1024*item && source.bytes==source.per_bank*8 && source.pages==first_buffer->num_pages() && source.page==1024*item,"component actual padded physical eligible extent");
   auto destination=make_buffer(source.bytes,first_buffer->page_size());auto copied=make_buffer(source.bytes,first_buffer->page_size());
   std::vector<uint8_t> poison(source.bytes,0xa7);write_raw(destination->get_reference_buffer(),poison);write_raw(copied->get_reference_buffer(),poison);
   auto tape=make_buffer(131072,4096);std::vector<uint8_t> tags(131072,0);std::vector<uint32_t> offsets;
   for(uint64_t e=0;e<24;++e){offsets.push_back(4032+e*4160);fill(tags.data()+4032+e*4160,64,std::max(uint64_t(2),e+1));}
   write_raw(tape->get_reference_buffer(),tags);auto loss=make_buffer(32768,4096);write_raw(loss->get_reference_buffer(),std::vector<uint8_t>(32768,0));
   recurrent_device_phase::Transfer compact_reset{recurrent_device_phase::physical(destination->get_reference_buffer()),{},0};compact_reset.prefix_tape=recurrent_device_phase::physical(tape->get_reference_buffer());compact_reset.prefix_offsets=offsets;compact_reset.prefix_bytes=64;if(shape[0]%32||shape[1]%32){compact_reset.prefix_rows=shape[0];compact_reset.prefix_columns=shape[1];compact_reset.prefix_words=prefix_words;}
   recurrent_device_phase::Transfer original_copy{recurrent_device_phase::physical(copied->get_reference_buffer()),{source},0};
   recurrent_device_phase::EpochIO io(mesh,24,2);io.set_group(0,{compact_reset,original_copy});io.seal_and_upload();const auto fixed_words=read_raw(first_buffer);
   for(uint64_t e=0;e<24;++e){
    io.enqueue_group(0);io.enqueue_commit(0,recurrent_device_phase::physical(loss->get_reference_buffer()));Finish(mesh->mesh_command_queue(uint8_t(0)));
    auto value=original(std::max(uint64_t(2),e+1));auto expected=read_raw(step_tensor_buffer(step_ttnn_tensor(value)));auto actual=read_raw(destination->get_reference_buffer());
    need(actual==expected,"compact identity reset differs from unmodified original toLayout signed words");need(read_raw(copied->get_reference_buffer())==fixed_words,"original normal-copy transfer regressed");compared+=actual.size()+fixed_words.size();
   }
   need(io.read_counter()==24,"all24 component epochs must really evolve");
   auto reject=[&](recurrent_device_phase::Transfer bad){bool caught=false;try{io.set_group(0,{bad});io.seal_and_upload();}catch(const std::exception&){caught=true;}need(caught,"invalid compact descriptor accepted");++negatives;};
   auto bad=compact_reset;bad.prefix_offsets.at(0)++;reject(bad);bad=compact_reset;bad.prefix_offsets.at(1)=131072;reject(bad);bad=compact_reset;bad.prefix_bytes=32;reject(bad);bad=compact_reset;bad.prefix_tape=bad.destination;reject(bad);bad=compact_reset;bad.destination.pages+=8;reject(bad);
   bad=compact_reset;bad.prefix_rows=0;bad.prefix_columns=1;reject(bad);
   bad=compact_reset;bad.prefix_rows=1;bad.prefix_columns=1;reject(bad);
   bad=compact_reset;bad.prefix_rows=UINT32_MAX;bad.prefix_columns=1;reject(bad);
   bad=compact_reset;bad.prefix_rows=shape[0];bad.prefix_columns=shape[1];bad.prefix_words=13;reject(bad);
   need(read_raw(foreign->get_reference_buffer())==foreign_words,"foreign DRAM owner corrupted");
   results.push_back(J{{"shape",shape},{"dtype",dtype},{"bytes_per_epoch",source.bytes},{"logical_source_bytes",bytes},{"padded_prefix_mode",bool(compact_reset.prefix_columns)},{"all24_epochs_raw_signed_words_exact",true},{"original_copy_mode_exact",true},{"all_physical_pages_defined_no_bank_padding_assumed",true},{"rejected_descriptors",9},{"source_protocol",i.at("kind")},{"source_prefix_words",prefix_words}});
  }
  need(!results.empty(),"empty compact identity coverage");foreign.reset();owner.reset();need(!scope_owners_quarantined,"component device close failed");
  report=J{{"status","PADDED_IDENTITY_RESET_ALL24_ORIGINAL_PHYSICAL_WORDS_EXACT"},{"cases",results},{"compared_physical_bytes",compared},{"negative_descriptors_rejected",negatives},{"device_closed",true},{"physical_device_fds",J::parse(fds)},{"no_training_or_clean_performance_acceptance",true},{"original_source_generation_unchanged",true},{"tag_offsets_cross_all8_banks_and_multiple_bank_pages",true}}.dump();return 0;
 }catch(const std::exception&e){return fail(e);}
}

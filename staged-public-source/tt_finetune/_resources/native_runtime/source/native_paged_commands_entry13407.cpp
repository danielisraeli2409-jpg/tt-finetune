#include "native_paged_commands_core13407.cpp"
#include "source_counter_component.inc"
// Safe controlled counterexample: both old spill and neighbor live inside one
// actual arena root. Never write outside this diagnostic parent reservation.
extern "C" int tt_poison_span_control(const char*,const char*physical){
 using namespace tt::runtime;using namespace tt::tt_metal;using namespace tt::tt_metal::distributed;
 using J=nlohmann::json;
 std::unique_ptr<compact::Run,compact::Drain>owner(new compact::Run);
 try{
  configure();phase="poison_span_component";need(getNumAvailableDevices()==1,"one leased card");
  MeshDeviceOptions options;options.deviceIds={0};options.meshShape=std::vector<uint32_t>{1,1};options.numHWCQs=1;options.enableProgramCache=true;options.traceRegionSize=0;
  owner->device=openMeshDevice(options);auto device=*owner->device;auto*mesh=&device.as<MeshDevice>(DeviceRuntime::TTNN);const auto fds=fd_json(physical);
  need(mesh->num_dram_channels()==8,"qualified bank count");
  auto foreign=Buffer::create(mesh,32768,4096,BufferType::DRAM);std::vector<uint32_t>sentinel(8192,0x81234567u);
  tt::tt_metal::detail::WriteToBuffer(*foreign,ttsl::Span<const uint8_t>(reinterpret_cast<uint8_t*>(sentinel.data()),32768));
  owner->owned_phase_workspace=std::shared_ptr<void>(tt_owned_phase_workspace_open(mesh,8,32ULL<<20),tt_owned_phase_workspace_close);
  auto arena=J::parse(tt_owned_phase_workspace_summary());const uint64_t base=arena.at("physical_segments_base_and_per_bank_bytes").at(0).at(0);
  auto lookup=Buffer::create(mesh,base+4096,409600,3200,BufferType::DRAM);
  const auto extent=lookup->aligned_size_per_bank();
  auto neighbor=Buffer::create(mesh,lookup->address()+extent,819200,6400,BufferType::DRAM);
  need(tt_owned_phase_workspace_contains(lookup->address(),extent+neighbor->aligned_size_per_bank()),"counterexample must remain within actual parent owner");
  std::vector<uint32_t>neighbor_words(neighbor->size()/4,0x1234abcdu),poison(lookup->size()/4,0x7fc01234u);
  J cases=J::array();
  for(uint32_t page:{32u,lookup->alignment()}){
   auto view=Buffer::create(mesh,lookup->address(),lookup->size(),page,BufferType::DRAM);
   need(tt_owned_phase_workspace_contains(view->address(),view->aligned_size_per_bank()),"old spill cannot escape protected parent");
   tt::tt_metal::detail::WriteToBuffer(*neighbor,ttsl::Span<const uint8_t>(reinterpret_cast<uint8_t*>(neighbor_words.data()),neighbor_words.size()*4));
   tt::tt_metal::detail::WriteToBuffer(*view,ttsl::Span<const uint8_t>(reinterpret_cast<uint8_t*>(poison.data()),poison.size()*4));
   Finish(mesh->mesh_command_queue(uint8_t(0)));
   std::vector<uint32_t>actual(neighbor_words.size());tt::tt_metal::detail::ReadFromBuffer(*neighbor,reinterpret_cast<uint8_t*>(actual.data()));
   uint64_t bad=0,matching_poison=0;for(size_t i=0;i<actual.size();++i)if(actual[i]!=neighbor_words[i]){++bad;matching_poison+=actual[i]==0x7fc01234u;}
   cases.push_back(J{{"requested_view_page",page},{"SDK_alignment",view->alignment()},{"actual_aligned_page",view->aligned_page_size()},
    {"lookup_owned_per_bank",extent},{"view_per_bank",view->aligned_size_per_bank()},
    {"neighbor_different_words",bad},{"neighbor_poison_words",matching_poison},
    {"fits_lookup_owner",view->aligned_size_per_bank()<=extent},{"fits_protected_component_parent",true}});
  }
  std::vector<uint32_t>after(sentinel.size());tt::tt_metal::detail::ReadFromBuffer(*foreign,reinterpret_cast<uint8_t*>(after.data()));need(after==sentinel,"component foreign holder changed");
  need(cases.at(0).at("neighbor_different_words")==51200&&cases.at(0).at("neighbor_poison_words")==51200,"old32-byte view did not reproduce predicted corruption");
  need(cases.at(1).at("neighbor_different_words")==0&&cases.at(1).at("fits_lookup_owner")==true,"aligned bounded view changed its neighbor");
  lookup.reset();neighbor.reset();foreign.reset();owner.reset();need(!scope_owners_quarantined,"poison control close");
  report=J{{"status","OLD_POISON_VIEW_SPILL_REPRODUCED;ALIGNED_VIEW_NEIGHBOR_EXACT"},{"cases",cases},
   {"DRAM_foreign_holder_preserved",true},{"device_closed",true},{"physical_device_fds",J::parse(fds)},
   {"all_old_spill_bytes_inside_actual_component_parent",true},{"model_or_training_or_performance_acceptance",false}}.dump();return 0;
 }catch(const std::exception&e){return fail(e);}
}

#include "owned_phi_host_tests_6333.inc"

namespace literal_region {tt::tt_metal::Buffer* device_buffer(tt::runtime::Tensor);}
extern "C" int tt_source_literal_integer_component(const char*path,const char*physical){
 using namespace compact;using namespace tt::runtime;using J=nlohmann::json;
 std::unique_ptr<Run,Drain>owner(new Run);
 try{
  configure();phase="source_integer_creation_component";std::ifstream f(path);J spec;f>>spec;
  need(spec.at("no_floating_arithmetic_change")==true,"component source contract");
  need(getNumAvailableDevices()==1,"one leased device");MeshDeviceOptions o;o.deviceIds={0};o.meshShape=std::vector<uint32_t>{1,1};o.numHWCQs=1;o.enableProgramCache=true;o.traceRegionSize=0;
  owner->device=openMeshDevice(o);const auto device=*owner->device;const auto fds=fd_json(physical);
  J cases=J::array();uint64_t words=0;std::vector<std::vector<int32_t>> backings;
  for(const auto&m:spec.at("modules")){
   auto binary=Binary::loadFromPath(m.at("image").at("path").get<std::string>().c_str());check_binary(binary);
   for(const auto&c:m.at("creations")){
    const int64_t a=c.at("start"),s=c.at("step");const uint64_t n=c.at("count");need(n>0&&n<=(1ULL<<20)&&s>0,"component bounded integer range");
    backings.emplace_back(n);auto&expected=backings.back();for(uint64_t i=0;i<n;++i){const int64_t v=a+int64_t(i)*s;need(v>=INT32_MIN&&v<=INT32_MAX,"component source overflow");expected[i]=int32_t(v);}
    std::vector<Tensor> none;auto source=submit(device,binary,c.at("source_creation_program"),none);need(source.size()==1,"source integer creation arity");owner->hold(source[0],true);
    auto src=blocking_words(source[0]);compare(src,expected.data(),n*4);
    auto host=createBorrowedHostTensor(expected.data(),{uint32_t(n)},{1},4,tt::target::DataType::Int32);owner->hold(host,true);
    auto layout=getLayout(binary,0,c.at("new_input_port"));auto candidate=toLayout(host,device,layout,true);owner->hold(candidate,true);
    auto got=blocking_words(candidate);compare(got,expected.data(),n*4);compare(got,src.data(),src.size());
    auto before=getMemoryView(device);
    auto bounded_raw=[](Tensor t){auto* buffer=literal_region::device_buffer(t);
     need(buffer&&buffer->size()>0&&buffer->size()<=(32ULL<<20),"bounded integer raw allocation");
     std::vector<std::byte> raw(buffer->size());tt::tt_metal::detail::ReadFromBuffer(*buffer,reinterpret_cast<uint8_t*>(raw.data()));return raw;};
    auto x=bounded_raw(source[0]),y=bounded_raw(candidate);uint64_t differences=0;
    if(x.size()==y.size())for(size_t i=0;i<x.size()/4;++i)if(std::memcmp(x.data()+i*4,y.data()+i*4,4))++differences;
    const auto&v=before.at(MemoryBufferType::DRAM);
    cases.push_back(J{{"binary_id",m.at("binary_id")},{"source_operation",c.at("operation")},{"logical_words_exact",n},
      {"logical_shape",getTensorShape(candidate)},{"source_raw_bytes",x.size()},{"candidate_raw_bytes",y.size()},
      {"all_raw_words_equal",x==y},{"different_raw_words",differences},{"oob_semantics","SOURCE_UNDEF;NOT_NUMERICAL_ACCEPTANCE_FOR_UNDEFINED_PADDING"},
      {"actual_allocated_DRAM_bytes",v.numBanks*v.totalBytesAllocatedPerBank}});words+=n;
   }
  }
  owner.reset();need(!scope_owners_quarantined,"component device close failed");
  report=J{{"status","SOURCE_INTEGER_CREATION_AND_PORT_LOGICAL_WORDS_EXACT"},{"cases",cases},{"compared_logical_int32_words",words},
   {"device_closed",true},{"physical_device_fds",J::parse(fds)},{"full_training_or_peak_memory_acceptance",false}}.dump();return 0;
 }catch(const std::exception&e){return fail(e);}
}

#include "native_zero_L1_small_component9005.inc"

// No training arithmetic is implemented here. Both tensors are created through
// the original SDK: the literal original Full op versus explicit scalar input.
extern "C" int tt_source_bf16_full_component(const char*path,const char*physical,const char*word_path){
 using namespace compact;using namespace tt::runtime;using J=nlohmann::json;
 std::vector<std::vector<std::byte>>backings;
 std::unique_ptr<Run,Drain>owner(new Run);
 try{
  configure();phase="source_fp32_scalar_component";std::ifstream f(path);J spec;f>>spec;
  need(spec.at("all_noncreation_arithmetic_and_original_payload_literal")==true,"scalar source payload contract");
  need(getNumAvailableDevices()==1,"one leased device");MeshDeviceOptions o;o.deviceIds={0};o.meshShape=std::vector<uint32_t>{1,1};o.numHWCQs=1;o.enableProgramCache=true;o.traceRegionSize=0;
  owner->device=openMeshDevice(o);auto device=*owner->device;const auto fds=fd_json(physical);
  ExclusiveWords words(word_path);J cases=J::array();uint64_t offset=0,logical=0;
  for(const auto&m:spec.at("modules")){
   auto binary=Binary::loadFromPath(m.at("image").at("path").get<std::string>().c_str());check_binary(binary);
   for(const auto&c:m.at("creations")){
    phase="source_fp32_scalar_"+std::to_string(m.at("binary_id").get<uint64_t>())+"_"+std::to_string(c.at("operation").get<uint64_t>());
    const auto shape=c.at("shape").get<std::vector<uint32_t>>();need(shape.size()<=4&&std::all_of(shape.begin(),shape.end(),[](auto n){return n>0;}),"source Full shape");uint64_t n=1;for(auto dim:shape){need(n<=(1ULL<<20)/dim,"bounded Full logical extent");n*=dim;}
    const auto prefix=c.at("literal_prefix").get<std::vector<uint8_t>>();need(prefix.size()==2&&c.at("bytes")==n*2,"BF16 scalar extent");
    backings.emplace_back(n*2);auto&expected=backings.back();for(uint64_t i=0;i<n;++i)std::memcpy(expected.data()+i*2,prefix.data(),2);
    std::vector<Tensor>none;auto source=submit(device,binary,c.at("source_creation_program"),none);need(source.size()==1,"source scalar creation arity");owner->hold(source[0],true);
    need(getTensorShape(source[0])==shape&&getTensorDataType(source[0])==tt::target::DataType::BFloat16,"source BF16 descriptor");
    auto src=blocking_words(source[0]);compare(src,expected.data(),n*2);
    std::vector<int64_t>stride(shape.size(),1);for(size_t i=shape.size();i>1;--i)stride[i-2]=stride[i-1]*shape[i-1];auto host=createBorrowedHostTensor(expected.data(),shape,stride,4,tt::target::DataType::BFloat16);owner->hold(host,true);
    auto candidate=toLayout(host,device,getLayout(binary,0,c.at("new_input_port")),true);owner->hold(candidate,true);
    source_bf16_full_physical::fill(candidate,&device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN),c.at("bits").get<uint32_t>());
    auto got=blocking_words(candidate);compare(got,src.data(),n*2);
    auto raw=[](Tensor t){auto*b=literal_region::device_buffer(t);need(b&&b->size()>0&&b->size()<=(16ULL<<20),"bounded scalar physical buffer");std::vector<std::byte>data(b->size());tt::tt_metal::detail::ReadFromBuffer(*b,reinterpret_cast<uint8_t*>(data.data()));return data;};
    auto x=raw(source[0]),y=raw(candidate);const auto sx=offset;words.append(x);offset+=x.size();const auto sy=offset;words.append(y);offset+=y.size();
    uint64_t bad=0;for(size_t i=0;i<std::min(x.size(),y.size());i+=2)if(std::memcmp(x.data()+i,y.data()+i,2))++bad;
    cases.push_back(J{{"binary_id",m.at("binary_id")},{"source_operation",c.at("operation")},{"logical_shape",shape},{"source_bits",c.at("bits")},{"logical_BF16_word_exact",true},{"source_offset",sx},{"candidate_offset",sy},{"source_raw_bytes",x.size()},{"candidate_raw_bytes",y.size()},{"all_raw_words_equal",x==y},{"different_raw_words",bad}});logical+=n;
    if(x!=y){words.durable();throw std::runtime_error("SDK Full versus literal port physical words differ; preserved source/candidate raw words");}
   }
  }
  words.durable();owner.reset();need(!scope_owners_quarantined,"scalar component device close");
  report=J{{"status","SOURCE_BF16_FULL_SDK_AND_LITERAL_PORTS_EXACT"},{"cases",cases},{"compared_logical_BF16_words",logical},{"saved_raw_bytes",offset},{"device_closed",true},{"physical_device_fds",J::parse(fds)},{"training_or_reference_or_peak_memory_acceptance",false}}.dump();return 0;
 }catch(const std::exception&e){return fail(e);}
}

#include "shared_signed_zero_lookup_component12807.inc"

#include "native_padded_identity_component.cpp"

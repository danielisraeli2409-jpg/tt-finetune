// Exact exported SDK signatures. The original arithmetic is always executed.
#include "explicit_output_bridge_tiled_5266.cpp"
#include <variant>
namespace ttnn {
Tensor subtract(const Tensor&,const Tensor&,const std::optional<const DataType>&,
 const std::optional<MemoryConfig>&,const std::optional<Tensor>&,UnarySpan,UnarySpan,UnarySpan,
 const std::optional<CoreRangeSet>&,const std::optional<tt::tt_metal::SubDeviceId>&);
Tensor where(const Tensor&,const std::variant<float,int,Tensor>&,
 const std::variant<float,int,Tensor>&,const std::optional<MemoryConfig>&,
 const std::optional<Tensor>&,const std::optional<CoreRangeSet>&);
}
namespace {
using WhereFn=Native(*)(const Native&,const std::variant<float,int,Native>&,
 const std::variant<float,int,Native>&,const std::optional<::ttnn::MemoryConfig>&,
 const std::optional<Native>&,const std::optional<::ttnn::CoreRangeSet>&);
using SubtractFn=Native(*)(const Native&,const Native&,const std::optional<const ::ttnn::DataType>&,
 const std::optional<::ttnn::MemoryConfig>&,const std::optional<Native>&,UnarySpan,UnarySpan,UnarySpan,
 const std::optional<::ttnn::CoreRangeSet>&,const std::optional<tt::tt_metal::SubDeviceId>&);
Native actual_subtract(const Native& a,const Native& b,const std::optional<Native>& out){
 return ::ttnn::subtract(a,b,std::nullopt,std::nullopt,out,{},{},{},std::nullopt,std::nullopt);
}
Native actual_where(const Native& c,const Native& t,const Native& f,const std::optional<Native>& out){
 return ::ttnn::where(c,std::variant<float,int,Native>(t),std::variant<float,int,Native>(f),
   std::nullopt,out,std::nullopt);
}
template<class Function> Json bound_SDK_function(Function fn){
 Dl_info info{};need(dladdr(reinterpret_cast<void*>(fn),&info)&&info.dli_fname,"SDK function binding missing");
 return Json{{"path",std::filesystem::canonical(info.dli_fname).string()},
   {"symbol",info.dli_sname?info.dli_sname:""}};
}
}

extern "C" int tt_pointwise_output_component(const char* binary_path,const char* physical){
 using namespace tt::runtime;
 struct Owners{std::optional<Device> device;std::vector<Public> values;std::optional<Binary> binary;};
 auto* owner=new Owners;bool closed=false;
 try{
  need(host_abi_passed&&!quarantined,"host ABI missing or earlier failed drain");
  need(device_fds().empty(),"component already owns hardware");
  setCurrentHostRuntime(HostRuntime::Local);setCurrentDeviceRuntime(DeviceRuntime::TTNN);
  owner->binary=Binary::loadFromPath(binary_path);need(owner->binary->checkSchemaHash(),"binary schema");
  need(getNumAvailableDevices()==1,"component must inherit one filtered device");
  MeshDeviceOptions opts;opts.deviceIds={0};opts.meshShape=std::vector<uint32_t>{1,1};
  opts.numHWCQs=1;opts.enableProgramCache=true;opts.traceRegionSize=0;
  owner->device=openMeshDevice(opts);auto device=*owner->device;
  auto& mesh=device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN);
  auto finish=[&]{tt::tt_metal::distributed::Finish(mesh.mesh_command_queue(uint8_t(0)),{});};
  auto fds=device_fds();need(!fds.empty(),"leased descriptor absent");
  for(auto& fd:fds)need(fd==physical,"unexpected physical device");
  auto hold=[&](Public v){owner->values.push_back(v);return v;};
  auto transfer=[&](const std::vector<uint16_t>& raw,const std::vector<uint32_t>& shape){
   std::vector<int64_t> strides(shape.size());int64_t n=1;
   for(size_t i=shape.size();i>0;--i){strides[i-1]=n;n*=shape[i-1];}need(raw.size()==size_t(n),"fixture volume");
   auto h=hold(createOwnedHostTensor(raw.data(),shape,strides,2,tt::target::DataType::BFloat16));
   auto row=hold(toLayout(h,device,getLayout(*owner->binary,0,0),false));
   auto tile=::ttnn::to_layout(tt::runtime::ttnn::utils::getTTNNTensorFromRuntimeTensor(row),
     ::ttnn::Layout::TILE,std::nullopt,std::nullopt,std::nullopt,0.0f);
   return hold(wrap_fresh(tile));
  };
  auto native=[&](Public t)->Native&{return tt::runtime::ttnn::utils::getTTNNTensorFromRuntimeTensor(t);};
  Json cases=Json::array();
  for(auto shape:{std::vector<uint32_t>{32,2048},std::vector<uint32_t>{1,33,65}}){
   uint64_t count=1;for(auto s:shape)count*=s;
   const uint32_t rows=shape[shape.size()-2],width=shape.back();
   std::vector<uint16_t> a(count),b(count),predicate(count),column(rows),zeros(1,0);
   for(size_t i=0;i<count;++i){a[i]=uint16_t(i);b[i]=uint16_t(i^0x8000);predicate[i]=(i%3)?0x3f80:0;}
   for(size_t i=0;i<rows;++i)column[i]=(i%2)?0x3f80:0;
   auto scalar_shape=shape;std::fill(scalar_shape.begin(),scalar_shape.end(),1);
   auto column_shape=shape;column_shape.back()=1;
   for(unsigned kind=0;kind<5;++kind){
    // 0 full where, 1 scalar-true where, 2 column-condition where,
    // 3 full subtract, 4 column-RHS subtract.
    auto pc=transfer(kind==2?column:predicate,kind==2?column_shape:shape);
    auto pa=transfer(kind==1?zeros:a,kind==1?scalar_shape:shape);
    auto pb=transfer(kind==2?zeros:(kind==4?column:b),kind==2?scalar_shape:(kind==4?column_shape:shape));
    auto reference=hold(wrap_fresh(kind<3?actual_where(native(pc),native(pa),native(pb),std::nullopt):
        actual_subtract(native(pa),native(pb),std::nullopt)));finish();
    const auto expected=words(reference);
    for(unsigned destination=0;destination<2;++destination){
     if((kind==1&&destination==0)||((kind==2||kind==4)&&destination==1))continue;
     auto condition=transfer(kind==2?column:predicate,kind==2?column_shape:shape);
     auto left=transfer(kind==1?zeros:a,kind==1?scalar_shape:shape);
     auto right=transfer(kind==2?zeros:(kind==4?column:b),kind==2?scalar_shape:(kind==4?column_shape:shape));
     auto foreign=transfer(a,shape);finish();
     const auto keep_condition=words(condition),keep_other=words(destination?left:right),keep_foreign=words(foreign);
     auto chosen=destination?right:left;auto& target=native(chosen);auto* buffer=target.buffer();
     need(buffer&&target.layout()==::ttnn::Layout::TILE,"target must be tiled");
     Canary<Native> result([&]{return kind<3?
         actual_where(native(condition),native(left),native(right),std::optional<Native>(target)):
         actual_subtract(native(left),native(right),std::optional<Native>(target));});
     need(result.get().buffer()==buffer,"SDK ignored preallocated output");
     auto out=hold(wrap_fresh(result.get()));finish();
     equal(words(out),expected,"pointwise output reuse changed signed BF16 words");
     equal(words(condition),keep_condition,"condition was overwritten");
     equal(words(destination?left:right),keep_other,"other value operand was overwritten");
     equal(words(foreign),keep_foreign,"foreign holder was overwritten");
     need(out.handle.get()!=chosen.handle.get()&&out.getGlobalId()!=chosen.getGlobalId(),"fresh runtime wrapper missing");
     cases.push_back(Json{{"shape",shape},{"kind",kind},{"operation",kind<3?"Where":"Subtract"},
       {"destination",destination?"right_value":"left_value"},{"output_words",expected.size()/2},
       {"all_BF16_words_exact",true},{"physical_output_buffer_reused",true},
       {"condition_other_operand_and_foreign_holder_exact",true},{"fresh_runtime_wrapper",true}});
     result.destroy();
    }
   }
  }
  finish();closeMeshDevice(device);closed=true;delete owner;owner=nullptr;
  report=Json{{"status","POINTWISE_EXPLICIT_OUTPUT_WHERE_SUBTRACT_COMPONENT_PASS"},
    {"cases",cases},{"where_binding",bound_SDK_function(static_cast<WhereFn>(&::ttnn::where))},
    {"subtract_binding",bound_SDK_function(static_cast<SubtractFn>(&::ttnn::subtract))},
    {"reference","SAME_EXPORTED_SDK_OPERATION_OUT_OF_PLACE;NOT_NEW_ORIGINAL_TT_OR_CPU_REFERENCE"},
    {"all_operands_dynamic_DEVICE_tensors",true},{"no_operand_swap_or_arithmetic_elision",true},
    {"completion","REAL_MESH_QUEUE_FINISH;COMPONENT_ONLY"},{"physical_close_completed",true},
    {"leased_device_fds",fds},{"no_model_accuracy_or_speedup_claim",true}}.dump();return 0;
 }catch(const std::exception&e){
  bool drained=true;
  if(owner&&owner->device&&!closed){try{closeMeshDevice(*owner->device);closed=true;}catch(...){drained=false;quarantined=true;}}
  if(drained){delete owner;owner=nullptr;}
  report=Json{{"status","POINTWISE_OUTPUT_COMPONENT_FAILED"},{"error",e.what()},
    {"device_closed",closed},{"owner_quarantined",!drained}}.dump();return 1;
 }
}

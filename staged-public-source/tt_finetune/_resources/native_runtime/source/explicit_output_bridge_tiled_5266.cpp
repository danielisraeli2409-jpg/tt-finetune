// Isolated destination-passing experiment. Qualified libraries are not replaced.
// The declaration below matches the exported binary, not the stale binary.hpp macro.
#include "tt/runtime/runtime.h"
#include "tt/runtime/detail/ttnn/utils.h"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt_stl/span.hpp>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <new>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttnn {
Tensor to_layout(const Tensor&, Layout, const std::optional<DataType>&,
    const std::optional<MemoryConfig>&, const std::optional<CoreRangeSet>&, float);
Tensor multiply(const Tensor&, const Tensor&,
    const std::optional<const DataType>&,
    const std::optional<MemoryConfig>&, const std::optional<Tensor>&,
    std::span<const operations::unary::EltwiseUnaryWithParam>,
    std::span<const operations::unary::EltwiseUnaryWithParam>,
    std::span<const operations::unary::EltwiseUnaryWithParam>,
    const std::optional<bool>&, const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);
}
namespace tt::tt_metal::distributed {
void Finish(MeshCommandQueue&, ttsl::Span<const SubDeviceId>);
}

namespace {
using Json = nlohmann::json;
using Native = ::ttnn::Tensor;
using Public = ::tt::runtime::Tensor;
using UnarySpan = std::span<const ::ttnn::operations::unary::EltwiseUnaryWithParam>;
using MultiplyFn = Native (*)(const Native&, const Native&,
    const std::optional<const ::ttnn::DataType>&,
    const std::optional<::ttnn::MemoryConfig>&, const std::optional<Native>&,
    UnarySpan, UnarySpan, UnarySpan, const std::optional<bool>&,
    const std::optional<::ttnn::CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);
constexpr MultiplyFn multiply_fn = static_cast<MultiplyFn>(&::ttnn::multiply);
std::string report;
bool host_abi_passed = false;
bool quarantined = false;
void need(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
template<class T> class Canary {
  alignas(64) std::array<unsigned char,64 + sizeof(T) + 256> storage;
  T* value = nullptr;
 public:
  template<class Factory> explicit Canary(Factory f) {
    storage.fill(0xa5);
    value = ::new(static_cast<void*>(storage.data()+64)) T(f());
    check();
  }
  void check() const {
    need(std::all_of(storage.begin(),storage.begin()+64,[](auto x){return x==0xa5;}),
         "native/public Tensor prefix ABI canary changed");
    need(std::all_of(storage.begin()+64+sizeof(T),storage.end(),[](auto x){return x==0xa5;}),
         "native/public Tensor size ABI canary changed");
  }
  T& get() { check(); return *value; }
  void destroy() { check(); value->~T(); value=nullptr; check(); }
  ~Canary() { if (value) value->~T(); }
};
std::vector<std::string> device_fds() {
  std::vector<std::string> out;
  for (const auto& entry:std::filesystem::directory_iterator("/proc/self/fd")) {
    std::error_code ec;
    const auto target=std::filesystem::read_symlink(entry.path(),ec).string();
    if (!ec && target.starts_with("/dev/tenstorrent/")) out.push_back(target);
  }
  return out;
}
Json binding() {
  Dl_info info{};
  need(dladdr(reinterpret_cast<void*>(multiply_fn),&info)!=0 && info.dli_fname,
       "cannot bind exported multiply to an actually loaded library");
  Json maps=Json::array();
  std::ifstream stream("/proc/self/maps");std::string line;
  while(std::getline(stream,line))
    if(line.find("_ttnncpp.so")!=std::string::npos ||
       line.find("libTTMLIRRuntime.so")!=std::string::npos ||
       line.find("libtt_metal.so")!=std::string::npos) maps.push_back(line);
  return Json{{"multiply_dladdr_path",std::filesystem::canonical(info.dli_fname).string()},
    {"multiply_symbol",info.dli_sname?info.dli_sname:""},
    {"loaded_maps",maps},{"native_tensor_bytes",sizeof(Native)},
    {"native_tensor_alignment",alignof(Native)},{"public_tensor_bytes",sizeof(Public)},
    {"optional_native_tensor_bytes",sizeof(std::optional<Native>)},
    {"optional_bool_fast_mode", "nullopt;not_guessed"}};
}
std::vector<std::byte> words(Public value) {
  auto h=tt::runtime::toHost(value,true,true);
  need(h.size()==1,"single physical shard expected");
  return tt::runtime::getTensorDataBuffer(h.front());
}
void equal(const std::vector<std::byte>& a,const std::vector<std::byte>& b,const char* why) {
  need(a.size()==b.size() && a==b,why);
}
Native actual_multiply(const Native& a,const Native& b,const std::optional<Native>& out) {
  return multiply_fn(a,b,std::nullopt,std::nullopt,out,{},{},{},
                     std::nullopt,std::nullopt,std::nullopt);
}
Public wrap_fresh(const Native& tensor) {
  // The original runtime factory assigns a fresh wrapper/version lineage.
  // Never return a copied pre-mutation runtime handle as the new value.
  return tt::runtime::ttnn::utils::createRuntimeTensorFromTTNN(tensor,std::nullopt,false);
}
}

extern "C" const char* tt_explicit_output_report() { return report.c_str(); }
extern "C" int tt_explicit_output_host_probe() {
  try {
    using namespace tt::runtime;
    need(device_fds().empty(),"HOST ABI probe already owns a device");
    setCurrentHostRuntime(HostRuntime::Local);
    setCurrentDeviceRuntime(DeviceRuntime::TTNN);
    std::vector<uint16_t> raw(1024);
    for(size_t i=0;i<raw.size();++i) raw[i]=uint16_t(i*61);
    raw[0]=0;raw[1]=0x8000;raw[2]=0x3f80;raw[3]=1;raw[4]=0x8001;
    Canary<Public> original([&]{return createOwnedHostTensor(raw.data(),{32,32},{32,1},2,
        tt::target::DataType::BFloat16);});
    auto& native=tt::runtime::ttnn::utils::getTTNNTensorFromRuntimeTensor(original.get());
    Canary<Native> copy([&]{return Native(native);});
    need(copy.get().dtype()==::ttnn::DataType::BFLOAT16,"native dtype ABI mismatch");
    Canary<Public> wrapped([&]{return wrap_fresh(copy.get());});
    need(wrapped.get().handle.get()!=original.get().handle.get(),"old wrapper reused");
    need(wrapped.get().getGlobalId()!=original.get().getGlobalId(),"old value global ID reused");
    need(getTensorShape(wrapped.get())==std::vector<uint32_t>{32,32},"wrapped shape ABI mismatch");
    const auto got=getTensorDataBuffer(wrapped.get());
    need(got.size()==raw.size()*2 && std::memcmp(got.data(),raw.data(),got.size())==0,
         "native copy/wrap changed host BF16 words");
    need(!getTensorRetain(wrapped.get()),"unexpected default retention");
    setTensorRetain(wrapped.get(),true);
    need(getTensorRetain(wrapped.get()) && !getTensorRetain(original.get()),
         "fresh wrapper retention state not independent");
    setTensorRetain(wrapped.get(),false);
    // Destroy the original handles first; the copied native owner must keep words alive.
    original.destroy();copy.destroy();
    equal(getTensorDataBuffer(wrapped.get()),got,"wrapped native host backing lost its owner");
    wrapped.destroy();
    need(device_fds().empty(),"HOST ABI probe opened a device");
    auto value=binding();
    value.update(Json{{"status","NATIVE_TENSOR_COPY_FRESH_RUNTIME_WRAPPER_HOST_ABI_PASS"},
      {"host_BF16_words",1024},{"canaries_after_copy_and_destruction",true},
      {"fresh_runtime_handle_and_global_id",true},
      {"fresh_runtime_wrapper_created_by_original_runtime_factory",true},
      {"version_field_not_read_using_unverified_private_layout",true},
      {"independent_retain_flag",true},{"host_owner_survives_original_destruction",true},
      {"no_device_creation_or_multiply_execution",true}});
    host_abi_passed=true;report=value.dump();return 0;
  } catch(const std::exception& e) {
    report=Json{{"status","HOST_ABI_FAILED"},{"error",e.what()}}.dump();return 1;
  }
}

extern "C" int tt_explicit_output_component(const char* binary_path,const char* physical) {
  using namespace tt::runtime;
  struct Owners {
    std::optional<Device> device;
    std::vector<Public> values;
    std::optional<Binary> binary;
  };
  auto* owner=new Owners;bool closed=false;
  try {
    need(host_abi_passed && !quarantined,"HOST ABI gate missing or prior failed drain");
    need(device_fds().empty(),"existing device owner before component");
    setCurrentHostRuntime(HostRuntime::Local);setCurrentDeviceRuntime(DeviceRuntime::TTNN);
    owner->binary=Binary::loadFromPath(binary_path);
    need(owner->binary->checkSchemaHash(),"binary schema mismatch");
    need(getNumAvailableDevices()==1,"lease must filter to one physical chip");
    MeshDeviceOptions opts;opts.deviceIds={0};opts.meshShape=std::vector<uint32_t>{1,1};
    opts.numHWCQs=1;opts.enableProgramCache=true;opts.traceRegionSize=0;
    owner->device=openMeshDevice(opts);auto device=*owner->device;
    auto& mesh=device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN);
    auto finish=[&]{tt::tt_metal::distributed::Finish(mesh.mesh_command_queue(uint8_t(0)),{});};
    auto fds=device_fds();need(!fds.empty(),"missing leased descriptor");
    for(auto& fd:fds) need(fd==physical,"descriptor outside leased chip");
    auto hold=[&](Public value) {owner->values.push_back(value);return value;};
    auto transfer=[&](const std::vector<uint16_t>& raw,std::vector<uint32_t> shape) {
      std::vector<int64_t> strides(shape.size());int64_t n=1;
      for(size_t i=shape.size();i>0;--i){strides[i-1]=n;n*=shape[i-1];}
      need(raw.size()==size_t(n),"component shape size mismatch");
      auto h=hold(createOwnedHostTensor(raw.data(),shape,strides,2,tt::target::DataType::BFloat16));
      auto row=hold(toLayout(h,device,getLayout(*owner->binary,0,0),false));
      auto tile=::ttnn::to_layout(tt::runtime::ttnn::utils::getTTNNTensorFromRuntimeTensor(row),
          ::ttnn::Layout::TILE,std::nullopt,std::nullopt,std::nullopt,0.0f);
      need(tile.layout()==::ttnn::Layout::TILE,"component must use actual head TILE geometry");
      return hold(wrap_fresh(tile));
    };
    auto state=[&]{Json out=Json::array();for(const auto& [kind,v]:getMemoryView(device))
      out.push_back(Json{{"pool",uint32_t(kind)},{"banks",v.numBanks},
        {"allocated_per_bank",v.totalBytesAllocatedPerBank},
        {"free_per_bank",v.totalBytesFreePerBank},
        {"largest_free_per_bank",v.largestContiguousBytesFreePerBank}});return out;};
    Json cases=Json::array();const auto initial_memory=state();
    for(unsigned test=0;test<3;++test) {
      std::vector<uint16_t> aa(65536),bb(65536),broadcast(32);
      for(size_t i=0;i<aa.size();++i) {
        if(test==1){aa[i]=(i%2)?0xbf80:0x8000;bb[i]=(i%2)?0x3f80:0;}
        else {aa[i]=uint16_t(i);bb[i]=0x3f80;}
      }
      for(size_t row=0;row<32;++row){
        broadcast[row]=(row%2)?0x3f80:0;
        if(test==2)for(size_t col=0;col<2048;++col)bb[row*2048+col]=broadcast[row];
      }
      auto left0=transfer(test==2?broadcast:aa,test==2?std::vector<uint32_t>{32,1}:std::vector<uint32_t>{32,2048});
      auto right0=transfer(test==2?aa:bb,{32,2048});finish();
      std::vector<Public> inputs{left0,right0};
      Public reference;
      if(test<2){auto outputs=submit(device,*owner->binary,0,inputs);need(outputs.size()==1,"reference arity");
        reference=hold(outputs.front());}
      else reference=hold(wrap_fresh(actual_multiply(
          tt::runtime::ttnn::utils::getTTNNTensorFromRuntimeTensor(left0),
          tt::runtime::ttnn::utils::getTTNNTensorFromRuntimeTensor(right0),std::nullopt)));
      finish();auto expected=words(reference);
      for(unsigned destination=0;destination<2;++destination) {
        if(test==2 && destination==0) continue; // A broadcast column cannot store the full output.
        auto left=transfer(test==2?broadcast:aa,test==2?std::vector<uint32_t>{32,1}:std::vector<uint32_t>{32,2048});
        auto right=transfer(test==2?aa:bb,{32,2048});
        auto unrelated=transfer(bb,{32,2048});finish();
        const auto untouched=words(destination?left:right),foreign=words(unrelated);
        auto& a=tt::runtime::ttnn::utils::getTTNNTensorFromRuntimeTensor(left);
        auto& b=tt::runtime::ttnn::utils::getTTNNTensorFromRuntimeTensor(right);
        auto& target=destination?b:a;
        need(a.buffer()!=b.buffer(),"component operands unexpectedly alias");
        auto* backing=target.buffer();auto chosen=destination?right:left;
        const auto before=state();
        Canary<Native> result([&]{return actual_multiply(a,b,std::optional<Native>(target));});
        need(result.get().buffer()==backing,"SDK ignored explicit output backing");
        auto out=hold(wrap_fresh(result.get()));
        need(out.handle.get()!=chosen.handle.get() && out.getGlobalId()!=chosen.getGlobalId(),
             "mutated output did not get a fresh runtime value");
        finish();
        equal(words(out),expected,"explicit-output BF16 words differ from unchanged multiply");
        equal(words(destination?left:right),untouched,"other operand modified");
        equal(words(unrelated),foreign,"foreign holder modified");
        cases.push_back(Json{{"test",test},{"destination",destination?"rhs":"lhs"},
          {"operand_order_preserved",true},{"all_output_words_exact",true},
          {"words",expected.size()/2},{"same_physical_output_buffer",true},
          {"output_buffer_bytes",backing->size()},{"fresh_runtime_wrapper",true},
          {"other_operand_and_foreign_holder_exact",true},
          {"reference",test<2?"UNCHANGED_COMPILED_TTNN_MULTIPLY":"SAME_SDK_MULTIPLY_OUT_OF_PLACE"},
          {"allocator_before",before},{"allocator_after",state()}});
        result.destroy();
      }
    }
    finish();const auto final_memory=state();
    closeMeshDevice(device);closed=true;delete owner;owner=nullptr;
    auto value=binding();value.update(Json{{"status","EXPLICIT_OUTPUT_SAME_MULTIPLY_COMPONENT_PASS"},
      {"cases",cases},{"initial_allocator",initial_memory},{"final_allocator",final_memory},
      {"leased_device_fds",fds},{"physical_close_completed",true},
      {"completion","REAL_MESH_QUEUE_FINISH;COMPONENT_ONLY"},
      {"no_model_accuracy_or_training_speedup_claim",true},
      {"no_runtime_replacement_or_production_change",true}});
    report=value.dump();return 0;
  } catch(const std::exception& e) {
    bool drain_ok=true;
    if(owner && owner->device && !closed) {
      try{closeMeshDevice(*owner->device);closed=true;}
      catch(...){drain_ok=false;quarantined=true;}
    }
    if(drain_ok){delete owner;owner=nullptr;}
    report=Json{{"status","EXPLICIT_OUTPUT_COMPONENT_FAILED"},{"error",e.what()},
      {"close_completed",closed},{"owner_set_quarantined",!drain_ok}}.dump();return 1;
  }
}

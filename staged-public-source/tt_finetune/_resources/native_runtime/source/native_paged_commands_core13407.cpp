#include "tt/runtime/runtime.h"
#ifdef TT_FINETUNE_SDK_PREFLIGHT
#include "recording_preflight.hpp"
#endif
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
#include "controller_placement.hpp"
#include "impl/context/metal_context.hpp"
#include "Constants.h"

// TTMLIR reserves a small sharded pool by default. Use the same HAL geometry
// as Device::initialize for this choice, never as permission to place a CB.
// Both mock and real controllers still verify the resulting allocator, every
// observed CB and every allocation against the bound recording plan.
static bool request_full_interleaved_l1(const nlohmann::json& plan) {
    using namespace tt::tt_metal;
    constexpr auto key="experimental_adaptive_L1_workspace";
    // The recording allocator verifies interleaved owners only. A static
    // zero-tensor policy can keep both guard pages in exactly the same upper
    // SRAM window by opening the entire bank as interleaved L1. The guards
    // still span every worker and retain their CB and poison checks.
    constexpr auto guards="experimental_zero_request_sharded_small_L1_guards";
    if(plan.contains(guards)) {
        const auto& selected=plan.at(guards);
        if(plan.contains(key) || !plan.contains("experimental_private_L1_workspace") ||
           selected.at("contract")!="ZERO_REQUEST_SHARDED_SMALL_L1_GUARDS_V1" ||
           selected.at("source_static_L1_and_small_tensor_outputs_absent")!=true)
            throw std::runtime_error("Invalid zero-request L1 ownership policy");
        return true;
    }
    if(!plan.contains(key)) return false;
    const auto& policy=plan.at(key);
    if(policy.at("contract")!="ACTUAL_PREPARATION_REQUESTS_AND_ALLOCATOR_L1_GEOMETRY_V1" ||
       policy.at("actual_allocator_geometry_at_preparation")!=true ||
       policy.at("require_zero_L1_SMALL_requests")!=true) return false;
    const auto& hal=MetalContext::instance().hal();
    const auto core=HalProgrammableCoreType::TENSIX;
    const uint64_t end=hal.get_dev_addr(core,HalL1MemAddrType::BASE)+
                       hal.get_dev_size(core,HalL1MemAddrType::BASE);
    const uint64_t available=hal.get_dev_size(core,HalL1MemAddrType::DEFAULT_UNRESERVED);
    const uint64_t align=std::max(hal.get_alignment(HalMemType::DRAM),hal.get_alignment(HalMemType::L1));
    if(!align || !available || end<available) throw std::runtime_error("Invalid worker L1 geometry");
    const uint64_t base=((end-available+align-1)/align)*align;
    const uint64_t small=((tt::constants::L1_SMALL_SIZE+align-1)/align)*align;
    if(end<base || small>end-base) throw std::runtime_error("Invalid default L1 partition");
    for(const auto& term:policy.at("CB_frontier_terms"))
        if(term.at("total_descriptor_bytes").get<uint64_t>()>end-base-small) return true;
    return false;
}
#endif
#include <dlfcn.h>
#include <sched.h>
#include <functional>
std::vector<tt::runtime::Tensor> tt_literal_region_submit(tt::runtime::Device,
 tt::runtime::Binary&,uint32_t,std::vector<tt::runtime::Tensor>&,uint64_t,bool);
#include <tt-metalium/buffer.hpp>
extern "C" void* step_ttnn_tensor(tt::runtime::Tensor)asm("_ZN2tt7runtime4ttnn5utils30getTTNNTensorFromRuntimeTensorENS0_6TensorE");
extern "C" tt::tt_metal::Buffer* step_tensor_buffer(const void*)asm("_ZNK2tt8tt_metal6Tensor6bufferEv");
extern "C" void tt_owned_phase_prepare_only_on_mesh(int,void*);
extern "C" void tt_owned_phase_stock_metadata_classes(const uint64_t*,size_t);
extern "C" void tt_owned_phase_workspace_metadata_DRAM(int,const char*);
extern "C" bool tt_owned_phase_program_cache_needs_final_L1();
extern "C" bool tt_owned_phase_prepared_automatic_matmul();
extern "C" const char* tt_owned_phase_preparation_cache_summary();
extern "C" unsigned long tt_owned_phase_prepared_programs();

#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/allocator.hpp>
#include "distributed/mesh_trace.hpp"
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/memory_reporter.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt_stl/span.hpp>
#include "native_epoch_counter_owner8544.hpp"
#include "native_loss_observation_ledger.hpp"
#include "native_typed_terminal_state.hpp"
#include "native_initial_state_audit.hpp"
#include "native_first_gradient_audit.hpp"
#include "native_source_row_index.hpp"
#include "native_committed_progress.hpp"
#include "native_input_window_metal.hpp"
#include "native_input_host_packing.hpp"
#include "native_zero_L1_small_guards9005.hpp"
#include "native_epoch_phi_ownership8545.hpp"
#include "bounded_phi_cycle_transport12830.hpp"
#include "resident_source_ordinal_layout_module8537.hpp"
#include "native_original_replay_last_use.hpp"
#include "modular-compiled-training-20261028-001/resident-probability-state-page-module8850/resident_probability_state_page_module.hpp"
#include "frozen_embedding_signed_zero_rows12806.hpp"
#include "raw_token_step_boundary_clock_6036.hpp"
#include "raw_token_device_module_clock_6083.hpp"
#include <tt-metalium/tilize_utils.hpp>
extern "C" void tt_prefetch_batch_arm(void*,uint8_t,uint32_t);
extern "C" uint32_t tt_prefetch_batch_first_ready();
extern "C" void tt_prefetch_batch_launch();
extern "C" const char* tt_prefetch_batch_summary();
namespace tt::tt_metal::distributed {class MeshCommandQueue;void Finish(MeshCommandQueue&,ttsl::Span<const SubDeviceId>);}
namespace tt::tt_metal::detail {void WriteToBuffer(Buffer&,ttsl::Span<const uint8_t>);void ReadFromBuffer(Buffer&,uint8_t*);}
extern "C" uint64_t tt_native_allocator_observation_begin(int);
extern "C" void tt_native_allocator_observation_register(void*,const char*,uint64_t);
extern "C" const char*tt_native_allocator_observation_end(uint64_t,int);
extern "C" void tt_native_allocator_observation_retire_roles(uint64_t);
struct NativePassiveAllocatorRoleScope {
 uint64_t token=0;
 void retire()noexcept{if(token){tt_native_allocator_observation_retire_roles(token);token=0;}}
 ~NativePassiveAllocatorRoleScope(){retire();}
};
extern "C" void* tt_owned_phase_workspace_open(void*,uint32_t,uint64_t);
extern "C" void tt_owned_phase_workspace_close(void*);
extern "C" void tt_owned_phase_workspace_add_segment(uint64_t);
extern "C" void tt_owned_phase_workspace_release_metadata_DRAM();
extern "C" void tt_owned_phase_workspace_size_placement();
extern "C" void tt_owned_phase_workspace_set_offset_plan(const char*);
extern "C" void tt_owned_phase_workspace_finish_metadata(int);
extern "C" void tt_owned_phase_workspace_routing(int);
extern "C" void tt_owned_phase_execution_window(int);
extern "C" uint64_t tt_owned_phase_submissions();
extern "C" uint64_t tt_owned_phase_allocation_calls();
extern "C" uint64_t tt_owned_phase_retirement_calls();
extern "C" uint64_t tt_owned_phase_workspace_poison();
extern "C" int tt_owned_phase_workspace_overlaps(uint64_t,uint64_t);
extern "C" int tt_owned_phase_workspace_contains(uint64_t,uint64_t);
extern "C" const char* tt_owned_phase_workspace_summary();
extern "C" const char* tt_owned_phase_L1_preparation_summary();
extern "C" void tt_owned_phase_workspace_reserve_L1(uint32_t,uint64_t);
extern "C" void tt_owned_phase_workspace_reserve_small_L1_guards(uint32_t,void*,uint64_t,uint64_t,uint64_t);
extern "C" void tt_owned_phase_small_L1_verify();
extern "C" const char* tt_owned_phase_workspace_L1_summary();
extern "C" uint64_t tt_owned_phase_workspace_L1_poison();
extern "C" void tt_owned_phase_receipt_tag(const char*,uint64_t,uint64_t,uint64_t);
extern "C" void tt_native_resource_tag11563(const char*,uint64_t,uint64_t,uint64_t);
extern "C" void tt_owned_phase_receipt_cell(uint64_t,tt::tt_metal::Buffer*);
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
extern "C" bool tt_owned_phase_distinct_symbolic_owners(tt::tt_metal::Buffer*,tt::tt_metal::Buffer*);
#endif
#include "HOST_private_source_backing8224.h"
#include "native_binary_images.hpp"
#include "native_previous_occurrence_owner.hpp"
#include "modular_dense_identity_044.h"
#include "modular_loss_scalar_ABI_001.h"
#include <limits>
#include "modular_streamed_seed_words_001.h"
#include "native_periodic_streamed_seed.hpp"
#include <nlohmann/json.hpp>
#include <sys/syscall.h>
#include <unistd.h>
// Isolated public runtime ABI and unchanged-child program handoff experiment.
// No private TTNN structures, Trace Replay, PJRT client, or new numerical code.
#include "tt/runtime/runtime.h"
#include "modular_HOST_port_ABI_001.h"
#include "modular_HOST_port_ABI_248.h"
#include <cstddef>
#include "jit_build/build_cache_telemetry.hpp"
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <new>
#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace tt::runtime;
std::string report, phase;
void need(bool condition,const char *message) { if(!condition)throw std::runtime_error(message); }
std::string quoted(const std::string &s) { std::ostringstream o;o<<std::quoted(s);return o.str(); }
template<class T> class Canary {
  alignas(64) std::array<unsigned char,64+sizeof(T)+256> storage;
  T *value=nullptr;
public:
  template<class Factory> explicit Canary(Factory f) {
    storage.fill(0xa5);value=::new(static_cast<void*>(storage.data()+64)) T(f());check();
  }
  void check() const {
    need(std::all_of(storage.begin(),storage.begin()+64,[](auto c){return c==0xa5;}),"public ABI prefix canary changed");
    need(std::all_of(storage.begin()+64+sizeof(T),storage.end(),[](auto c){return c==0xa5;}),"public ABI size/suffix canary changed");
  }
  T &get(){check();return *value;}
  ~Canary(){if(value)value->~T();}
};
void configure() {
  setCurrentHostRuntime(HostRuntime::Local);
  setCurrentDeviceRuntime(DeviceRuntime::TTNN);
}
void check_binary(Binary &b) {
  need(b.getFileIdentifier()=="TTNN","not a TTNN binary");
  need(b.checkSchemaHash(),"installed runtime schema check failed");
  need(b.getSchemaHash()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","qualified schema mismatch");
  need(b.getVersion()=="0.0.3947","qualified binary version changed");
}
std::string fd_json(const std::string &expected) {
  std::ostringstream o;o<<"[";bool first=true;size_t found=0;
  for(const auto &p:std::filesystem::directory_iterator("/proc/self/fd")) {
    std::error_code ec;auto target=std::filesystem::read_symlink(p.path(),ec).string();
    if(ec || target.rfind("/dev/tenstorrent/",0)!=0)continue;
    need(target==expected,"device descriptor outside leased physical card");
    if(!first)o<<",";first=false;o<<quoted(target);++found;
  }
  need(found>0,"no leased device descriptor observed");o<<"]";return o.str();
}
std::vector<std::byte> blocking_words(Tensor t) {
  auto host=toHost(t,true,true);
  need(host.size()==1,"expected one physical-device output shard");
  return getTensorDataBuffer(host[0]);
}
void compare(const std::vector<std::byte> &actual,const void *expected,size_t bytes) {
  need(actual.size()==bytes,"logical readback size differs");
  need(std::memcmp(actual.data(),expected,bytes)==0,"signed tensor-word mismatch");
}
nlohmann::json allocation_views=nlohmann::json::array();
uint64_t mono_ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();}
uint64_t allocated(Device d) {
  const uint64_t begin=mono_ns();const auto tid=::syscall(SYS_gettid);
  auto views=getMemoryView(d);const uint64_t end=mono_ns();
  auto it=views.find(MemoryBufferType::DRAM);need(it!=views.end(),"missing actual DRAM allocator view");
  nlohmann::json pools=nlohmann::json::array();
  for(const auto &[kind,v]:views){
   const char *name=kind==MemoryBufferType::DRAM?"DRAM":kind==MemoryBufferType::L1?"L1":
      kind==MemoryBufferType::L1_SMALL?"L1_SMALL":"TRACE";
   pools.push_back(nlohmann::json{{"pool",name},{"enum",uint64_t(kind)},{"num_banks",v.numBanks},
      {"total_bytes_per_bank",v.totalBytesPerBank},{"allocated_bytes_per_bank",v.totalBytesAllocatedPerBank},
      {"free_bytes_per_bank",v.totalBytesFreePerBank},{"largest_free_per_bank",v.largestContiguousBytesFreePerBank}});
  }
  allocation_views.push_back(nlohmann::json{{"index",allocation_views.size()},{"phase",phase},
      {"start_monotonic_ns",begin},{"end_monotonic_ns",end},{"tid",tid},{"pools",pools}});
  return it->second.numBanks*it->second.totalBytesAllocatedPerBank;
}

int fail(const std::exception &e) {
  std::ostringstream o;o<<"{\"status\":\"FAILED\",\"phase\":"<<quoted(phase)<<",\"error\":"<<quoted(e.what())<<"}";
  report=o.str();std::cerr<<report<<"\n";return 1;
}
} // namespace

#include <nlohmann/json.hpp>
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sys/syscall.h>
#include <map>
#include <tuple>
#include <memory>
#include <optional>
#include <unistd.h>

namespace {
using Json=nlohmann::json;
struct LiveRun {
 std::optional<Device> device;
 std::vector<std::vector<std::byte>> host_storage;
 std::vector<Tensor> held,inflight_inputs,inflight_outputs;
 std::map<uint64_t,Binary> binaries;
 std::map<uint64_t,Layout> layouts;
 std::map<uint64_t,Tensor> values;
 bool closed=false,close_failed=false;
 void close(){
  if(close_failed)throw std::runtime_error("prior device-close failure;owners quarantined");
  if(device&&!closed){
   try{closeMeshDevice(*device);closed=true;}catch(...){close_failed=true;throw;}
  }
 }
 ~LiveRun()=default;
 void hold(const Tensor &t,bool retain){if(retain)setTensorRetain(t,true);held.push_back(t);}
};
bool scope_owners_quarantined=false;
struct DrainBeforeDestroy {
 void operator()(LiveRun *run)const noexcept {
  try{run->close();delete run;}
  catch(...){
   // Deliberately leak the entire owner set. No Tensor/Device/Binary destructor
   // may retire pending storage after an unproven drain. The controller must
   // treat this as a device-health boundary, not a normal numerical failure.
   scope_owners_quarantined=true;
   std::cerr<<"DEVICE_CLOSE_FAILURE_OWNERS_QUARANTINED;NO_FURTHER_HARDWARE_UNTIL_HEALTH_REQUALIFIED\n";
  }
 }
};
struct ExclusiveWords {
 int fd=-1;uint64_t bytes=0;
 explicit ExclusiveWords(const char *path){fd=open(path,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);need(fd>=0,"immutable candidate word file exists or cannot be created");}
 void append(const std::vector<std::byte> &data){
  size_t done=0;while(done<data.size()){
   auto n=write(fd,data.data()+done,data.size()-done);
   if(n<0&&errno==EINTR)continue;
   need(n>0,"candidate word write failed");done+=n;
  }bytes+=data.size();
 }
 void durable(){need(fsync(fd)==0,"candidate word fsync failed");}
 ~ExclusiveWords(){if(fd>=0)close(fd);}
};
std::vector<std::byte> read_at(std::ifstream &file,uint64_t offset,uint64_t bytes){
 need(bytes<=(16ULL<<30),"diagnostic per-tensor HOST limit");
 std::vector<std::byte> data(bytes);file.clear();file.seekg(offset);
 need(bool(file),"fixture offset unavailable");
 file.read(reinterpret_cast<char*>(data.data()),bytes);need(uint64_t(file.gcount())==bytes,"fixture is truncated");return data;
}
tt::target::DataType dtype(const std::string &name){
 using D=tt::target::DataType;
 if(name=="BFloat16")return D::BFloat16;
 if(name=="Float32")return D::Float32;
 if(name=="Int32")return D::Int32;
 if(name=="UInt32")return D::UInt32;
 if(name=="UInt16")return D::UInt16;
 if(name=="UInt8")return D::UInt8;
 throw std::runtime_error("unqualified fixed-port fixture dtype");
}
uint64_t element_size(const std::string &name){
 if(name=="Float32"||name=="Int32"||name=="UInt32")return 4;
 if(name=="BFloat16"||name=="UInt16")return 2;
 if(name=="UInt8")return 1;
 throw std::runtime_error("unqualified fixture element size/type");
}
void validate_spec(const Json &p,bool external){
 const auto shape=p.at("shape").get<std::vector<uint32_t>>();
 const auto stride=p.at("stride").get<std::vector<int64_t>>();
 const std::string name=p.at("dtype");(void)dtype(name);
 const uint64_t itemsize=element_size(name);need(p.at("itemsize")==itemsize,"fixture dtype/itemsize mismatch");
 need(!external||!shape.empty(),"external rank0 initializer not yet qualified");
 uint64_t elements=1;
 for(auto dim:shape){
  need(dim>0,"zero-sized fixture port unqualified");
  need(elements<=(16ULL<<30)/itemsize/dim,"diagnostic fixture volume overflow/resource limit");
  elements*=dim;
 }
 need(p.at("bytes")==elements*itemsize,"fixture shape/byte size mismatch before host allocation");
 const bool scalar=shape.empty()&&stride==std::vector<int64_t>{1};
 if(!scalar){
  need(stride.size()==shape.size(),"fixture shape/stride rank mismatch");
  uint64_t contiguous=1;for(size_t i=shape.size();i>0;--i){
   need(stride[i-1]==int64_t(contiguous),"noncanonical strided fixture requires explicit owner");
   contiguous*=shape[i-1];
  }
 }
}
}

// Whole observed API graph. All numerical inputs originate in original HOST
// creators. No captured device activations or late anonymous port initializers.
namespace {
void validate_creator(const Json &e,const Json &p){
 need(e.at("inputs").empty()&&e.at("outputs").size()==1,"creator arity differs");
 need(p.at("role")=="HOST_CREATOR_ARGUMENTS","non-HOST data supplied as numerical input");
 need(!e.at("null_host_data").get<bool>(),"null HOST initialization unqualified");
 const auto shape=e.at("shape").get<std::vector<uint32_t>>();
 const auto stride=e.at("stride").get<std::vector<int64_t>>();
 const uint64_t item=e.at("itemsize"),type=e.at("data_type_enum");
 need((type==2&&item==2)||(type==0&&item==4)||(type==14&&item==8),"unqualified HOST argument dtype");
 need(type!=14||e.at("kind")=="create_owned_host","unsupported Int64 HOST borrow");
 need(!shape.empty()&&shape.size()==stride.size(),"HOST source shape/stride rank");
 uint64_t volume=1;for(size_t i=shape.size();i>0;--i){
  need(shape[i-1]>0&&stride[i-1]==int64_t(volume),"HOST source contiguous geometry required");
  need(volume<=(16ULL<<30)/item/shape[i-1],"HOST source resource bound");volume*=shape[i-1];}
 need(p.at("bytes")==volume*item&&p.at("shape")==e.at("shape")&&p.at("stride")==e.at("stride")
  &&p.at("data_type_enum")==type&&p.at("itemsize")==item,"original HOST factory arguments changed");
}
}
namespace {
Json source_compile_snapshot(){
 auto &t=tt::tt_metal::BuildCacheTelemetry::inst();need(t.is_enabled(),"Metal source-compile telemetry disabled");
 return Json{{"enabled",true},{"source_files_considered",t.get_srcs_count()},
  {"source_files_compiled",t.get_compile_count()},{"cache_hits",t.get_cache_hit_count()},
  {"jit_once_dedup",t.get_jit_once_dedup_count()}};
}
Json cache_object_snapshot(){
 const char *path=std::getenv("TT_METAL_CACHE");need(path&&*path,"missing active isolated TT_METAL_CACHE");
 std::filesystem::path root(path);need(root.is_absolute()&&root.filename()=="metal-cache","active cache must be isolated worker metal-cache");
 Json objects=Json::object();
 for(const auto &entry:std::filesystem::recursive_directory_iterator(root)){
  if(!entry.is_regular_file())continue;const auto suffix=entry.path().extension().string();
  if(suffix!=".elf"&&suffix!=".o"&&suffix!=".dephash")continue;
  const auto relative=std::filesystem::relative(entry.path(),root).string();
  objects[relative]=Json{{"bytes",entry.file_size()},
   {"write_time_native_ticks",entry.last_write_time().time_since_epoch().count()}};
 }
 need(!objects.empty(),"active kernel cache object observation unexpectedly empty");return objects;
}
}
extern "C" int tt_modular_run_training_program_with_HOST_provider(const char *plan_path,const char *physical,const char *word_path,ModularHostProvider001 provider,void *context){
 try{
  need(!scope_owners_quarantined,"prior failed drain; process reuse forbidden");
  phase="load_HOST_only_training_program";configure();
  std::ifstream stream(plan_path);need(bool(stream),"missing training plan");Json plan;stream>>plan;
  need(plan.at("schema")=="experimental_HOST_initialized_runtime_training_program_v1","unknown plan schema");
  need(plan.at("trace_replay")==false&&plan.at("numerical_programs_modified")==false,"trace or numerical image modified");
  need(plan.at("unobserved_producers")==0&&plan.at("device_intermediate_inputs")==0,"program graph not closed at HOST boundary");
  need(plan.at("all_source_calls_serial")==true,"concurrent API order requires explicit scheduler");
  need(provider&&plan.at("dynamic_HOST_values_must_be_supplied")==true,"real HOST provider required;fixture fallback forbidden");
  std::map<uint64_t,Json> frame_specs;std::map<uint64_t,std::vector<std::byte>> supplied_inputs;
  std::set<uint64_t> dynamic_calls;uint64_t provider_calls=0,actual_supplied_bytes=0;
  for(auto &frame:plan.at("dynamic_HOST_port_frames")){
   need(frame_specs.emplace(frame.at("step").get<uint64_t>(),frame).second,"duplicate step frame");
   for(auto &p:frame.at("ports"))need(dynamic_calls.insert(p.at("creator_call").get<uint64_t>()).second,"duplicate dynamic port call");
  }
  need(plan.contains("compiled_recurrent_loop"),"repeated-body plan required");
  const auto &loop=plan.at("compiled_recurrent_loop");
  need(loop.at("schema")=="experimental_repeated_runtime_body_v1"
       &&loop.at("parent_HOST_declared_input_expansion_exact")==true
       &&loop.at("explicit_native_counter_module_substitution")==true,"unqualified parent recurrence/native counter contract");
  need(loop.at("distinct_Binary_private_cache_instances_preserved")==true
       &&loop.at("all_submit_input_cells_MAY_READ_WRITE")==true,"cache/effect contract missing");
  struct Invocation {const Json *numerical,*diagnostic,*bindings;};
  std::vector<Invocation> execution;
  const auto &original_events=plan.at("events");
  auto source_event=[&](uint64_t id)->const Json&{
   need(id<original_events.size()&&original_events.at(id).at("call_id")==id,"source call index mismatch");
   return original_events.at(id);
  };
  auto append=[&](uint64_t numerical,uint64_t diagnostic,const Json *bindings){
   execution.push_back({&source_event(numerical),&source_event(diagnostic),bindings});
  };
  const auto &bootstrap=loop.at("bootstrap_call_range");
  for(uint64_t id=bootstrap.at(0);id<=bootstrap.at(1).get<uint64_t>();++id)append(id,id,nullptr);
  const auto &body_calls=loop.at("body_call_ids");
  for(const auto &iteration:loop.at("iterations")){
   const auto &calls=iteration.at("source_call_ids");
   need(calls.size()==body_calls.size(),"repeated body length mismatch");
   for(size_t i=0;i<calls.size();++i)
    append(body_calls.at(i),calls.at(i),i==0?&iteration.at("input_bindings"):nullptr);
  }
  const auto &tail_calls=loop.at("tail_call_ids");
  for(size_t i=0;i<tail_calls.size();++i)append(tail_calls.at(i),tail_calls.at(i),
      i==0?&loop.at("tail_input_bindings"):nullptr);
  need(execution.size()==original_events.size(),"expanded invocation count mismatch");
  for(size_t i=0;i<execution.size();++i){
   need(execution[i].diagnostic->at("call_id")==i,"expanded call order mismatch");
   need(execution[i].numerical->at("kind")==execution[i].diagnostic->at("kind"),"expanded opcode mismatch");
  }
  std::set<uint64_t> allowed_cells;
  for(const auto &item:execution){
   for(auto id:item.numerical->at("outputs"))allowed_cells.insert(id.get<uint64_t>());
   if(item.bindings)for(const auto &b:*item.bindings)allowed_cells.insert(b.at("destination_cell").get<uint64_t>());
  }
  uint64_t maximum_cell_count=0,phi_bindings=0,layout_queries=0;
  std::ifstream source_words(plan.at("HOST_boundary_word_file").get<std::string>(),std::ios::binary);
  need(bool(source_words),"missing HOST creator/reference readback payloads");
  std::unique_ptr<LiveRun,DrainBeforeDestroy> owner(new LiveRun);auto &run=*owner;
  for(auto &image:plan.at("binaries")){
   auto binary=Binary::loadFromPath(image.at("path").get<std::string>().c_str());check_binary(binary);
   need(run.binaries.emplace(image.at("binary_id").get<uint64_t>(),std::move(binary)).second,"duplicate Binary ID");
  }
  const auto &scalar_module=plan.at("dynamic_scalar_module").at("definition");
  need(scalar_module.at("all_23_metadata_programs_identical_except_unit_counter_slice")==true
       &&scalar_module.at("numerical_images_modified")==false,"unqualified native counter module");
  const auto &scalar_variant=scalar_module.at("reusable_variant");
  const uint64_t scalar_binary_id=std::numeric_limits<uint64_t>::max();
  auto scalar_binary=Binary::loadFromPath(scalar_variant.at("binary").at("path").get<std::string>().c_str());
  check_binary(scalar_binary);
  need(run.binaries.emplace(scalar_binary_id,std::move(scalar_binary)).second,"counter Binary ID collision");
  need(getNumAvailableDevices()==1,"one BDF-filtered chip required");
  MeshDeviceOptions options;options.deviceIds={0};options.meshShape=std::vector<uint32_t>{1,1};
  options.numHWCQs=1;options.enableProgramCache=true;options.traceRegionSize=0;
  phase="open_single_leased_queue";run.device=openMeshDevice(options);auto &device=*run.device;
  need(getDeviceIds(device)==std::vector<int>{0}&&getNumHwCqs(device)==1&&getTraceRegionSize(device)==0,"device/queue/Trace contract");
  const auto fds=fd_json(physical);ExclusiveWords candidate(word_path);
  need(plan.at("verify_supplied_HOST_port_bytes")==false&&plan.at("defer_output_word_validation_until_after_execution")==true,
       "clean control requires outside-window word checks");
  need(plan.at("diagnostic_per_step_allocator_probes")==false,"clean control forbids per-step allocator probes");
  std::vector<std::byte> deferred_words;uint64_t total_saved_bytes=0;
  for(auto &p:plan.at("original_HOST_readbacks"))total_saved_bytes+=p.at("bytes").get<uint64_t>();
  deferred_words.reserve(total_saved_bytes);
  Json records=Json::array(),samples=Json::array(),timings=Json::array();samples.push_back(allocated(device));
  const char *remote=std::getenv("TT_METAL_JIT_SERVER_ENABLE");
  need(!remote||!*remote||std::string(remote)=="0"||std::string(remote)=="false"||std::string(remote)=="False","remote JIT counter coverage unsupported");
  Json compile_before,compile_after,cache_before,cache_after;
  std::map<uint64_t,Json> begin_steps,end_steps;std::map<uint64_t,std::chrono::steady_clock::time_point> starts;
  for(auto &s:plan.at("steps")){begin_steps.emplace(s.at("begin_call").get<uint64_t>(),s);end_steps.emplace(s.at("loss_readback_call").get<uint64_t>(),s);}
  uint64_t modules=0,adapters=0,creators=0,compared_words=0;
  std::map<uint64_t,uint64_t> last_use;std::set<uint64_t> HOST_roots;
  for(auto &e:plan.at("events")){
   for(auto id:e.at("inputs"))last_use[id.get<uint64_t>()]=e.at("call_id").get<uint64_t>();
   const std::string kind=e.at("kind");
   if(kind=="create_owned_host"||kind=="create_borrowed_host")for(auto id:e.at("outputs"))HOST_roots.insert(id.get<uint64_t>());
  }
  std::map<uint64_t,bool> device_storage,layout_device_storage;
  std::map<std::pair<uint64_t,uint32_t>,std::vector<bool>> input_spaces,output_spaces;
  auto spaces=[&](uint64_t binary,uint32_t program,bool output)->const std::vector<bool>&{
   auto &cache=output?output_spaces:input_spaces;const auto key=std::make_pair(binary,program);
   if(!cache.count(key)){
    const auto &image=run.binaries.at(binary);
    const auto refs=Json::parse(output?image.getProgramOutputsAsJson(program):image.getProgramInputsAsJson(program));
    std::vector<bool> values;
    for(auto &ref:refs){const std::string storage=ref.at("desc").at("layout").at("memory_desc").at("storage_type");
     need(storage=="Device"||storage=="Host","unqualified storage kind");values.push_back(storage=="Device");}
    cache.emplace(key,std::move(values));
   }return cache.at(key);
  };
  // Layout metadata has no Tensor/device/generation/address state. Preserve
  // every toLayout while hoisting desired-descriptor construction by retained
  // Binary INSTANCE, program and input port; never content-dedup private scopes.
  std::map<std::tuple<uint64_t,uint32_t,uint32_t>,Layout> prepared_layouts;
  for(const auto &e:original_events)if(e.at("kind")=="getLayout"){
   const uint64_t binary=e.at("binary_id"),key=e.at("layout_wrapper_global_id");
   const uint32_t program=e.at("program"),port=e.at("input_port");
   const auto identity=std::make_tuple(binary,program,port);
   if(!prepared_layouts.count(identity)){
    prepared_layouts.emplace(identity,getLayout(run.binaries.at(binary),program,port));++layout_queries;
   }
   need(run.layouts.emplace(key,prepared_layouts.at(identity)).second,"duplicate original Layout identity");
   layout_device_storage.emplace(key,spaces(binary,program,false).at(port));
  }
  const auto scalar_layout=getLayout(run.binaries.at(scalar_binary_id),scalar_variant.at("program"),0);++layout_queries;
  std::vector<Tensor> current_native_scalars;uint64_t native_counter_submits=0;
  auto prepare_native_scalars=[&](uint64_t step){
   need(step>=2&&step<=16777216,"step exceeds exact Float32 counter range");
   auto values=scalar_module.at("HOST_counter_vector").get<std::vector<float>>();
   const size_t slot=scalar_module.at("reusable_counter_slot");need(slot<values.size(),"counter slot outside port");
   values[slot]=float(step-1);
   run.host_storage.emplace_back(values.size()*sizeof(float));auto &backing=run.host_storage.back();
   std::memcpy(backing.data(),values.data(),backing.size());
   auto host=createBorrowedHostTensor(backing.data(),{uint32_t(values.size())},{1},4,tt::target::DataType::Float32);
   run.hold(host,true);std::optional<bool> retain;const int flag=scalar_module.at("original_toLayout_retain_option");
   if(flag>=0)retain=flag!=0;
   auto input=toLayout(host,device,scalar_layout,retain);run.hold(input,true);
   // Publish pending owners in LiveRun BEFORE any output metadata check.
   // Its drain-before-destroy deleter runs with these handles alive on error.
   auto &bound=run.inflight_inputs;bound.clear();bound.push_back(input);
   run.inflight_outputs=submit(device,run.binaries.at(scalar_binary_id),scalar_variant.at("program"),bound);
   auto &outputs=run.inflight_outputs;
   need(outputs.size()==2,"native counter output arity changed");
   for(auto &t:bound)run.hold(t,true);
   for(auto &t:outputs){
    need(getTensorShape(t)==std::vector<uint32_t>{32,32}&&getTensorDataType(t)==tt::target::DataType::Float32,
         "native scalar output ABI changed");run.hold(t,true);
   }
   current_native_scalars=std::move(outputs);++native_counter_submits;
  };
  const auto &liveness=plan.at("compiled_loop_liveness");
  need(liveness.at("schema")=="completion_boundary_loop_wrapper_liveness_v1"
       &&liveness.at("existing_device_loss_completion_REQUIRED")==true
       &&liveness.at("all_submit_inputs_MAY_READ_WRITE")==true
       &&liveness.at("no_unrolled_future_last_use")==true,"unqualified loop liveness contract");
  std::map<uint64_t,std::set<uint64_t>> completion_keep;
  for(const auto &b:liveness.at("barriers")){
   const auto keep=b.at("keep_cells").get<std::set<uint64_t>>();
   need(completion_keep.emplace(b.at("numerical_call"),keep).second,"duplicate completion policy");
  }
  Json retirement=Json::array();
  std::vector<bool> measured_calls(original_events.size(),false);
  for(const auto &step:plan.at("steps"))if(step.at("step").get<uint64_t>()>=5)
   for(uint64_t call=step.at("begin_call");call<=step.at("loss_readback_call").get<uint64_t>();++call)measured_calls.at(call)=true;
  bool measure_now=false;
  std::map<std::string,std::pair<uint64_t,uint64_t>> API;
  uint64_t layout_matches=0,layout_mismatches=0,layout_probe_ns=0;
  auto timed=[&](const char *name,auto fn){
   const auto begin=std::chrono::steady_clock::now();auto result=fn();
   const uint64_t ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count();
   if(measure_now){auto &row=API[name];++row.first;row.second+=ns;}
   return result;
  };
  auto value=[&](uint64_t id)->Tensor{auto i=run.values.find(id);need(i!=run.values.end(),"input missing actual preceding producer");return i->second;};
  auto bind_cells=[&](const Json *bindings){
   if(!bindings)return;
   struct Move {uint64_t destination;Tensor tensor;bool device;};
   std::vector<Move> snapshot;snapshot.reserve(bindings->size());
   for(const auto &b:*bindings){
    const uint64_t source=b.at("source_cell"),destination=b.at("destination_cell");
    if(b.contains("native_scalar_module_output_port")){
     need(b.at("kind")=="requires_explicit_external_binding"&&current_native_scalars.size()==2,"missing current native scalar generation");
     const size_t port=b.at("native_scalar_module_output_port");
     snapshot.push_back({destination,current_native_scalars.at(port),true});
    }else snapshot.push_back({destination,value(source),device_storage.at(source)});
   }
   // Simultaneous phi binding preserves cycles and all opaque owned cells.
   for(auto &m:snapshot){
    run.values.insert_or_assign(m.destination,m.tensor);
    device_storage.insert_or_assign(m.destination,m.device);++phi_bindings;
   }
  };
  for(const auto &item:execution){
   const auto &e=*item.numerical;const auto &diagnostic=*item.diagnostic;
   const std::string kind=e.at("kind");const uint64_t call=diagnostic.at("call_id");
   phase="call_"+std::to_string(call)+"_"+kind;
   measure_now=measured_calls.at(call);
   if(item.bindings&&!begin_steps.count(call))bind_cells(item.bindings);
   if(begin_steps.count(call)){
    const uint64_t step=begin_steps.at(call).at("step");
    if(step==5){compile_before=source_compile_snapshot();cache_before=cache_object_snapshot();}
    starts[step]=std::chrono::steady_clock::now();
    if(step>=2)prepare_native_scalars(step);
    bind_cells(item.bindings);
    phase="real_HOST_frame_"+std::to_string(step);
    ModularHostFrame001 frame{};
    need(provider(step,context,&frame)==0,"HOST provider failed before any new step submission");++provider_calls;
    const auto &specs=frame_specs.at(step).at("ports");
    need(frame.abi_version==1&&frame.port_count==specs.size()&&frame.port_count<=8,"HOST frame ABI/arity mismatch");
    // Validate the WHOLE frame before copying/dispatching any step input.
    for(size_t i=0;i<frame.port_count;++i){const auto &port=frame.ports[i];const auto &p=specs[i];
     const size_t name_length=strnlen(port.role,sizeof(port.role));
     need(name_length<sizeof(port.role)&&std::string(port.role,name_length)==p.at("role").get<std::string>(),"HOST semantic role/order mismatch");
     need(port.data&&port.bytes==p.at("bytes")&&port.itemsize==p.at("itemsize")&&port.data_type_enum==p.at("data_type_enum"),"HOST data pointer/precision/byte contract");
     need(port.rank==p.at("shape").size()&&port.rank<=8&&port.rank==p.at("stride").size(),"HOST port rank/stride contract");
     for(size_t d=0;d<port.rank;++d)need(port.shape[d]==p.at("shape").at(d)&&port.stride[d]==p.at("stride").at(d),"HOST actual geometry differs");
    }
    for(size_t i=0;i<frame.port_count;++i){const auto &port=frame.ports[i];const auto &p=specs[i];
     need(port.bytes<=(16ULL<<30),"HOST port prototype resource bound");
     std::vector<std::byte> copy(port.bytes);std::memcpy(copy.data(),port.data,port.bytes);
     need(supplied_inputs.emplace(p.at("creator_call").get<uint64_t>(),std::move(copy)).second,"HOST port rebound twice");
     actual_supplied_bytes+=port.bytes;
    }
    phase="call_"+std::to_string(call)+"_"+kind;
   }
   need(!e.at("real_exception").get<bool>()&&e.at("concurrent_calls_on_entry")==1,"failed/concurrent source call");
   bool completed_device_readback=false;std::vector<bool> output_device;
   auto &outputs=run.inflight_outputs;outputs.clear();outputs.reserve(e.at("outputs").size());
   if(kind=="getLayout"){
    need(run.layouts.count(e.at("layout_wrapper_global_id").get<uint64_t>()),"missing prepared Layout metadata");
    continue;
   }else if(kind=="create_owned_host"||kind=="create_borrowed_host"){
    need(e.at("host_payloads").size()==1,"HOST creator payload missing");const auto &p=e.at("host_payloads").at(0);validate_creator(e,p);
    if(dynamic_calls.count(call)){
     auto found=supplied_inputs.find(call);need(found!=supplied_inputs.end(),"dynamic HOST input absent;captured value cannot substitute");
     if(plan.at("verify_supplied_HOST_port_bytes").get<bool>())
      need(found->second==read_at(source_words,p.at("offset"),p.at("bytes")),"real HOST input differs from qualified batch/lookup bytes");
     run.host_storage.push_back(std::move(found->second));supplied_inputs.erase(found);
    }else run.host_storage.push_back(read_at(source_words,p.at("offset"),p.at("bytes")));
    auto &raw=run.host_storage.back();
    auto shape=e.at("shape").get<std::vector<uint32_t>>();auto stride=e.at("stride").get<std::vector<int64_t>>();
    const uint32_t item=e.at("itemsize"),type=e.at("data_type_enum");
    // Preserve Int64->Int32 cast inside original createOwnedHostTensor. Never
    // reinterpret logical 8-byte labels as a physical 4-byte Runtime port.
    if(kind=="create_owned_host")outputs.push_back(timed("createOwnedHostTensor",[&]{return createOwnedHostTensor(raw.data(),shape,stride,item,static_cast<tt::target::DataType>(type));}));
    else outputs.push_back(timed("createBorrowedHostTensor",[&]{return createBorrowedHostTensor(raw.data(),shape,stride,item,static_cast<tt::target::DataType>(type));}));
    output_device={false};++creators;
   }else if(kind=="toLayout"){
    need(e.at("inputs").size()==1,"layout source arity");std::optional<bool> retain;
    const int flag=e.at("retain_option");if(flag>=0)retain=flag!=0;
    const auto source=value(e.at("inputs").at(0));const auto desired=run.layouts.at(e.at("layout_wrapper_global_id").get<uint64_t>());
    if(measure_now){
     auto begin=std::chrono::steady_clock::now();const bool matches=hasLayout(source,desired);
     layout_probe_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count();
     if(matches)++layout_matches;else ++layout_mismatches;
    }
    outputs.push_back(timed("toLayout",[&]{return toLayout(source,device,desired,retain);}));output_device={layout_device_storage.at(e.at("layout_wrapper_global_id").get<uint64_t>())};++adapters;
   }else if(kind=="submit"){
    auto &bound=run.inflight_inputs;bound.clear();
    for(auto id:e.at("inputs"))bound.push_back(value(id.get<uint64_t>()));
    outputs=timed("submit",[&]{return submit(device,run.binaries.at(e.at("binary_id").get<uint64_t>()),e.at("program"),bound);});
    output_device=spaces(e.at("binary_id"),e.at("program"),true);
    for(size_t i=0;i<bound.size();++i){run.hold(bound[i],true);run.values.insert_or_assign(e.at("inputs").at(i).get<uint64_t>(),bound[i]);}
    ++modules;
   }else if(kind=="to_host"){
    need(e.at("inputs").size()==1&&e.at("blocking")==true,"only original blocking toHost supported");
    completed_device_readback=device_storage.at(e.at("inputs").at(0).get<uint64_t>());
    outputs=timed("toHost",[&]{return toHost(value(e.at("inputs").at(0)),e.at("untilize"),true);});
    output_device.assign(outputs.size(),false);
    need(outputs.size()==diagnostic.at("host_payloads").size(),"readback fixture arity differs");
    for(size_t i=0;i<outputs.size();++i){const auto &p=diagnostic.at("host_payloads").at(i);
     need(p.at("role")=="ORIGINAL_BLOCKING_TO_HOST_OUTPUT"&&p.at("port")==i,"readback fixture order");
     need(getTensorShape(outputs[i])==p.at("shape").get<std::vector<uint32_t>>()&&getTensorElementSize(outputs[i])==p.at("itemsize")
      &&uint64_t(getTensorDataType(outputs[i]))==p.at("data_type_enum"),"readback actual ABI differs");
     auto actual=timed("getTensorDataBuffer",[&]{return getTensorDataBuffer(outputs[i]);});
     const auto offset=deferred_words.size();deferred_words.insert(deferred_words.end(),actual.begin(),actual.end());
     compared_words+=actual.size()/p.at("itemsize").get<uint64_t>();
     records.push_back(Json{{"call_id",call},{"port",i},{"candidate_offset",offset},{"expected_offset",p.at("offset")},
      {"bytes",actual.size()},{"itemsize",p.at("itemsize")},{"data_type_enum",p.at("data_type_enum")},{"shape",p.at("shape")}});
    }
   }else throw std::runtime_error("unqualified API; extend explicit module contract first");
   need(outputs.size()==e.at("outputs").size(),"actual output arity changed");
   need(outputs.size()==output_device.size(),"static output storage arity differs");
   for(size_t i=0;i<outputs.size();++i){const uint64_t id=e.at("outputs").at(i);
    run.hold(outputs[i],true);run.values.insert_or_assign(id,outputs[i]);device_storage.insert_or_assign(id,output_device[i]);}
   if(end_steps.count(call)){
    need(completed_device_readback,"HOST-source toHost is not a device completion boundary");
    const uint64_t before=allocated(device);const size_t old_values=run.values.size();
    // Only ordinary shared-owner retirement after an original device readback.
    // No explicit deallocation, force-free, retain changes, extra wait, or CQ.
    run.inflight_inputs.clear();run.inflight_outputs.clear();run.held.clear();
    const auto &keep=completion_keep.at(e.at("call_id").get<uint64_t>());
    for(auto id:keep)need(run.values.count(id),"loop liveness requires undefined cell");
    for(auto it=run.values.begin();it!=run.values.end();){
     if(!keep.count(it->first)){
      device_storage.erase(it->first);it=run.values.erase(it);
     }else ++it;
    }
    // The unrolled final-iteration last_use map is intentionally NOT used.
    // Loop-body/carry/tail fixed-point cells remain owned. Other wrappers
    // retire only after the original completed device-loss readback.
    // No force free, inferred readonly state or physical alias credit.
    retirement.push_back(Json{{"call_id",call},{"before_DRAM_bytes",before},{"after_DRAM_bytes",allocated(device)},
      {"before_values",old_values},{"after_values",run.values.size()}});
   }
   maximum_cell_count=std::max<uint64_t>(maximum_cell_count,run.values.size());
   need(run.values.size()<=allowed_cells.size(),"recurrent cell table exceeded statically named bound");
   if(end_steps.count(call)){
    const uint64_t step=end_steps.at(call).at("step");auto finish=std::chrono::steady_clock::now();
    const double ms=std::chrono::duration<double,std::milli>(finish-starts.at(step)).count();
    timings.push_back(Json{{"step",step},{"milliseconds",ms},{"original_diagnostic_HOST_window_ns",end_steps.at(call).at("original_diagnostic_HOST_window_ns")}});
    if(step==plan.at("source_training_steps").get<uint64_t>()){
     compile_after=source_compile_snapshot();cache_after=cache_object_snapshot();
    }
   }
  }
  need(provider_calls==plan.at("source_training_steps").get<uint64_t>()&&supplied_inputs.empty(),"unconsumed/missing HOST frames");
  need(!compile_before.is_null()&&!compile_after.is_null(),"four warmups and measured step window required");
  need(compile_before.at("source_files_compiled")==compile_after.at("source_files_compiled"),"STEADY_METAL_SOURCE_COMPILATION_DETECTED");
  need(cache_before==cache_after,"ACTIVE_CACHE_OBJECT_CHANGE_DURING_MEASURED_WINDOW");
  phase="deferred_signed_word_verification_outside_all_step_clocks";
  need(records.size()==plan.at("original_HOST_readbacks").size(),"deferred record arity mismatch");
  for(size_t i=0;i<records.size();++i){const auto &r=records[i];const auto &p=plan.at("original_HOST_readbacks").at(i);
   need(r.at("call_id")==p.at("call_id")&&r.at("port")==p.at("port")&&r.at("bytes")==p.at("bytes"),"deferred fixture order mismatch");
   auto expected=read_at(source_words,p.at("offset"),p.at("bytes"));const uint64_t offset=r.at("candidate_offset");
   need(offset+expected.size()<=deferred_words.size(),"deferred output bounds");
   need(std::memcmp(deferred_words.data()+offset,expected.data(),expected.size())==0,"DEFERRED_SIGNED_WORD_MISMATCH");
  }
  candidate.append(deferred_words);
  candidate.durable();samples.push_back(allocated(device));phase="close_with_all_HOST_and_device_owners_live";run.close();
  Json API_report=Json::object();
  for(const auto &[name,row]:API)API_report[name]=Json{{"calls",row.first},{"HOST_inclusive_ns",row.second}};
  report=Json{{"status","HOST_INITIALIZED_CPP_TRAINING_API_GRAPH_SAVED_WORDS_EXACT_PENDING_REVIEW"},
   {"diagnostic_allocator_probe_added_not_clean_timing",true},{"absolute_allocator_views",allocation_views},
   {"diagnostic_measured_API_HOST_inclusive",API_report},{"diagnostic_hasLayout_matches",layout_matches},
   {"diagnostic_hasLayout_mismatches",layout_mismatches},{"diagnostic_hasLayout_probe_ns",layout_probe_ns},
   {"hasLayout_match_NOT_physical_alias_or_noop_or_conversion_elision_proof",true},
   {"no_actual_toLayout_removed_or_changed",true},
   {"API_submit_includes_setup_enqueue_backpressure_and_possible_waits_NOT_CPU_only",true},
   {"module_invocations",modules},{"layout_adapter_invocations",adapters},{"HOST_creator_invocations",creators},
   {"native_counter_submits",native_counter_submits},{"total_native_module_invocations",modules+native_counter_submits},
   {"native_counter_HOST_creators",native_counter_submits},{"native_counter_layout_adapters",native_counter_submits},
   {"dynamic_native_AdamW_counter_outputs_used_as_inputs",true},{"counter_pending_owners_published_before_validation",true},{"no_CPU_scalar_math_or_captured_device_words",true},
   {"first_step_fused_contract_preserved",true},{"all_original_initializer_calls_retained",true},
   {"native_counter_work_included_in_step_clocks",true},{"new_native_scalar_device_waits_or_readbacks",0},
   {"scalar_source_hyperparameters_specialized_NOT_dynamic_LR",true},
   {"records",records},{"diagnostic_step_windows",timings},
   {"timing_scope","real_HOST_preparation_and_complete_numerical_step_through_loss_and_owner_retirement;no_online_word_audits"},
   {"saved_words_compared",compared_words},{"saved_output_bytes",candidate.bytes},
   {"physical_device_fds",Json::parse(fds)},{"DRAM_allocator_phase_samples_bytes",samples},
   {"physical_instantaneous_peak","UNKNOWN;phase samples only"},{"device_closed",true},{"trace_replay",false},
   {"device_intermediate_words_supplied_as_inputs",0},{"additional_device_readback_calls",0},
   {"source_training_steps",plan.at("source_training_steps")},{"real_HOST_provider_calls",provider_calls},
   {"actual_dynamic_HOST_bytes",actual_supplied_bytes},{"captured_dynamic_HOST_values_used_as_inputs",false},
   {"provider_and_owned_input_copy_included_in_step_clocks",true},
   {"all_saved_word_verification_and_file_writes_deferred_until_after_step_clocks",true},
   {"no_per_step_allocator_probe",false},{"no_online_dynamic_input_word_comparison",true},
   {"Metal_source_compile_before",compile_before},{"Metal_source_compile_after",compile_after},
   {"zero_steady_Metal_source_compilation",true},{"measured_warmups",4},
   {"active_cache_objects_before",cache_before},{"active_cache_objects_after",cache_after},
   {"no_measured_cache_object_changes",true},{"telemetry_and_cache_scans_outside_step_clocks",true},
   {"loading_CPU_constant_ELF_and_AOT_NOT_proven_by_compile_counter",true},{"numerical_images_modified",false},
   {"retains_all_values_and_HOST_buffers",false},{"barrier_only_dead_wrapper_retirement",true},
   {"compiler_loop_liveness_at_original_completion",true},{"all_HOST_backings_retained",true},
   {"repeated_single_body_execution",true},{"steady_body_events",body_calls.size()},
   {"body_invocations",loop.at("iterations").size()},{"simultaneous_phi_bindings",phi_bindings},
   {"bounded_bootstrap_plus_one_body_cell_table",true},{"maximum_owned_cells",maximum_cell_count},
   {"statically_named_cell_bound",allowed_cells.size()},{"unrolled_future_last_use_NOT_used",true},
   {"getLayout_metadata_hoisted",true},{"actual_getLayout_queries",layout_queries},
   {"all_actual_toLayout_conversions_preserved",true},{"no_physical_alias_or_readonly_credit",true},
   {"all_HOST_backings_and_creator_owners_retained",true},{"no_explicit_deallocate_or_retain_flag_change",true},
   {"retirement_samples",retirement},{"inflight_mutable_bindings_retained_through_exception_drain",true},
   {"unobserved_original_waits_and_raw_pointer_memcpy","NOT_REPLAYED;one_queue_retention_and_exact_outputs_required"},{"generic_recurrent_loop_binding","NOT_QUALIFIED"},
   {"no_STRICT5_FULL_AOT_or_clean_performance_acceptance",true}}.dump();return 0;
 }catch(const std::exception &e){report=Json{{"status","FAILED"},{"phase",phase},{"error",e.what()},
   {"device_close_failure_owners_quarantined",scope_owners_quarantined},{"preparation_cache_quarantine",nlohmann::json::parse(tt_owned_phase_preparation_cache_summary())}}.dump();std::cerr<<report<<"\n";return 1;}
 catch(...){report=Json{{"status","FAILED"},{"error","nonstandard exception"},{"device_close_failure_owners_quarantined",scope_owners_quarantined}}.dump();return 2;}
}
extern "C" const char *tt_modular_training_program_report(){return report.c_str();}

extern "C" const char *tt_modular_HOST_provider_ABI(){
 static std::string abi=Json{{"abi_version",1},{"port_size",sizeof(ModularHostPort001)},
  {"frame_size",sizeof(ModularHostFrame001)},{"port_alignment",alignof(ModularHostPort001)},
  {"data_offset",offsetof(ModularHostPort001,data)},{"rank_offset",offsetof(ModularHostPort001,rank)},
  {"shape_offset",offsetof(ModularHostPort001,shape)},{"stride_offset",offsetof(ModularHostPort001,stride)},
  {"frame_ports_offset",offsetof(ModularHostFrame001,ports)}}.dump();return abi.c_str();
}

// New entrypoint only. Reuses the qualified public ABI/close helpers above.
// BEGIN NATIVE_CHECKPOINT_MICROCLOCK_HOST_CONTROL
namespace native_checkpoint_clock {
inline std::vector<uint64_t> prepared_prefix(uint64_t initial,const std::vector<uint32_t>& counts) {
 std::vector<uint64_t> result{initial};result.reserve(counts.size()+1);
 for(const auto count:counts){
  if(count==0||count>UINT64_MAX-result.back())
   throw std::runtime_error("checkpoint actual input microbatch prefix is empty or overflows");
  result.push_back(result.back()+count);
 }
 return result;
}
struct Expected {
 uint32_t value;
 uint64_t last_local_update;
};
inline uint64_t completed_microsteps(const std::vector<std::vector<uint32_t>>& actual,uint64_t completed) {
 if(completed==0||completed>actual.size()||actual.at(completed-1).empty())
  throw std::runtime_error("checkpoint actual microbatch prefix is incomplete");
 return uint64_t(actual.at(completed-1).back())+1;
}
inline Expected expected(const std::vector<std::string>& blocks,
 const std::vector<std::vector<uint32_t>>& actual,uint64_t completed,
 const std::string& block,uint32_t micro,uint32_t initialized) {
 if(completed==0||completed>blocks.size()||completed>actual.size())
  throw std::runtime_error("checkpoint microclock exceeds completed update prefix");
 Expected result{initialized,0};
 for(uint64_t epoch=0;epoch<completed;++epoch)if(blocks.at(epoch)==block) {
  if(micro>=actual.at(epoch).size())
   throw std::runtime_error("checkpoint owner microbatch is absent from actual update");
  result={actual.at(epoch).at(micro),epoch+1};
 }
 return result;
}
inline void verify(const std::vector<uint32_t>& observed,Expected expected) {
 if(observed.empty()||observed.front()!=expected.value||
    !std::all_of(observed.begin()+1,observed.end(),[](uint32_t word){return word==0;}))
  throw std::runtime_error("checkpoint original ordinal microclock or private padding differs");
}
}
// END NATIVE_CHECKPOINT_MICROCLOCK_HOST_CONTROL

namespace compact {
using namespace tt::runtime;using J=nlohmann::json;
struct HostStats {
 uint64_t current=0,peak=0,dynamic=0,dynamic_peak=0,created=0,max_live_epochs=0;
 std::map<uint64_t,uint64_t> epochs;
};
struct Bytes {
 std::shared_ptr<HostStats> stats;uint64_t epoch;native_HOST_private_source8224::Bytes data;
 Bytes(std::shared_ptr<HostStats> s,size_t n,uint64_t e):stats(std::move(s)),epoch(e),data(n){
  const uint64_t size=data.capacity();stats->current+=size;stats->peak=std::max(stats->peak,stats->current);++stats->created;
  if(epoch){stats->dynamic+=size;stats->dynamic_peak=std::max(stats->dynamic_peak,stats->dynamic);++stats->epochs[epoch];
   stats->max_live_epochs=std::max<uint64_t>(stats->max_live_epochs,stats->epochs.size());}
 }
 ~Bytes(){stats->current-=data.capacity();if(epoch){stats->dynamic-=data.capacity();if(!--stats->epochs.at(epoch))stats->epochs.erase(epoch);}}
};
using Backing=std::shared_ptr<Bytes>;using Refs=std::vector<Backing>;
// References precede Tensor: destruction releases Tensor BEFORE its backing.
struct Cell {Refs refs;Tensor tensor;bool device;Cell(Refs r,Tensor t,bool d):refs(std::move(r)),tensor(std::move(t)),device(d){}};
using Value=std::shared_ptr<Cell>;
struct Run:LiveRun {
 std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> recurrent_phi_temporary_owners; // drain before destruction on every exit
 std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> diagnostic_input_snapshot;
 std::vector<std::byte> diagnostic_input_expected;
 std::vector<recurrent_device_phase::Transfer> diagnostic_input_transfers;
 bool diagnostic_input_tiled=false;
 std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> diagnostic_forward_snapshot;
 std::unique_ptr<recurrent_device_phase::EpochIO> diagnostic_snapshot_io;
 std::unique_ptr<recurrent_device_phase::EpochIO> first_gradient_snapshot_io;
 std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> first_gradient_snapshots;
 std::vector<Value> first_gradient_sources;
 std::vector<recurrent_device_phase::Transfer> first_gradient_transfers;
 uint64_t first_gradient_control_bytes=0;
 std::vector<recurrent_device_phase::Transfer> diagnostic_snapshot_transfers;
 std::unique_ptr<frozen_device_lookup::Lookup> device_lookup;
 std::unique_ptr<frozen_device_lookup::Module> device_gather;
 std::map<uint32_t,std::unique_ptr<frozen_device_lookup::Module>> geometry_gathers;
 std::map<std::pair<uint32_t,uint32_t>,std::unique_ptr<frozen_device_lookup::Module>> window_gathers;
 std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> lookup_warm_counter;
 uint32_t lookup_counter_address=0;
 std::unique_ptr<recurrent_device_phase::EpochIO> phase_epoch;
 std::unique_ptr<native_input_window::MetalTransport> input_transport; // same retained Run; never a second engine
 std::unique_ptr<native_loss_observation::Ledger> loss_observations;
 std::unique_ptr<native_loss_observation::Ledger> evaluation_observations;
 std::unique_ptr<recurrent_device_phase::EpochIO> evaluation_epoch;
 struct EvaluationScratch {
  std::unique_ptr<recurrent_device_phase::EpochIO> io;
  std::vector<std::pair<size_t,std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>>> owners;
 };
 std::vector<EvaluationScratch> evaluation_scratch;
 std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> evaluation_counter;
 std::vector<uint32_t> evaluation_counter_backing;
 std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> evaluation_token_owners;
 std::vector<std::vector<uint32_t>> evaluation_token_backings;
 std::map<std::string,std::unique_ptr<frozen_device_lookup::Module>> evaluation_gathers;
 std::vector<std::vector<Backing>> evaluation_input_backings;
 std::vector<std::vector<std::vector<Backing>>> evaluation_event_backings;
 std::map<std::string,std::unique_ptr<resident_original_ordinal::Module>> source_ordinal_modules;
 std::map<std::string,std::unique_ptr<resident_original_probability::Module>> source_probability_modules;
 std::map<std::string,std::vector<std::unique_ptr<resident_original_ordinal::Module>>> source_ordinal_micro_modules;
 std::map<std::string,std::vector<std::unique_ptr<resident_original_probability::Module>>> source_probability_micro_modules;
 std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> source_ordinal_clock_owners;
 std::unique_ptr<autonomous_step_boundary_clock::Clock> phase_clock;
 std::unique_ptr<autonomous_module_clock::Clock> module_device_clock;
 std::unique_ptr<bounded_phi_cycle::Transport> bounded_phi_transport; // source counter and all state owners outlive completion
 std::shared_ptr<void> owned_phase_workspace; // survives cells until device-close drain
 std::vector<Value> cells,inflight_cells,scalars;Refs inflight_refs;
 Value completion_anchor; // Owned through the existing drain-before-destroy scope.
 uint64_t live=0,maximum_live=0;
 std::shared_ptr<HostStats> host=std::make_shared<HostStats>();
 void assign(size_t id,Value value){if(!cells.at(id))++live;cells[id]=std::move(value);maximum_live=std::max(maximum_live,live);}
 Value keep(Tensor t,bool device,Refs refs={}){
  setTensorRetain(t,true);auto v=std::make_shared<Cell>(std::move(refs),std::move(t),device);
  inflight_cells.push_back(v);return v;
 }
 void retain(const Value &v){need(bool(v),"missing prepared input cell");inflight_cells.push_back(v);}
};
struct Drain {
 void operator()(Run *r)const noexcept {
  try{r->close();delete r;}catch(...){scope_owners_quarantined=true;
   std::cerr<<"COMPACT_CLOSE_FAILED_OWNERS_QUARANTINED;NO_FURTHER_HARDWARE\n";}
 }
};
struct WorkspaceScopeDeclined final:std::runtime_error {
 J observation;
 explicit WorkspaceScopeDeclined(J data)
  :std::runtime_error("HOST_PHASE_WORKSPACE_HAS_NO_SAFE_CONTIGUOUS_DEVICE_HEADROOM"),
   observation(std::move(data)){}
};
struct RecordedCommandScopeDeclined final:std::runtime_error {
 J observation;
 explicit RecordedCommandScopeDeclined(J value)
  :std::runtime_error(value.contains("sdk_retained_command_limit_bytes")?
   "Recorded commands exceed the SDK trace storage counter":
   "Recorded commands exceed contiguous space in the original DRAM pool"),
   observation(std::move(value)){}
};

struct PreparedAllocationObservation {
 J observed;
};

struct CommandSealObservation {
 tt::tt_metal::distributed::MeshDevice* device;
 tt::tt_metal::distributed::MeshTraceBuffer* owner;
 uint64_t banks;
 J decline;
};
thread_local CommandSealObservation* command_seal_observation=nullptr;

// Use the same actual state extents as eager allocation. This is only a
// necessary condition. A pool that passes still needs real physical placement.
bool eager_snapshot_pool_cannot_fit(uint64_t free,uint64_t largest,uint64_t limit,const J& owners){
 if(owners.empty())return false;
 for(const auto& owner:owners){
  const auto span=owner.at("per_bank_bytes").get<uint64_t>();
  if(span>largest||span>free)return true;
  free-=span;
 }
 return free<=limit;
}

// The workspace bound covers every possible placement of one contiguous
// command placeholder in the selected mesh allocator.
std::optional<J> command_workspace_decline(
 const tt::tt_metal::detail::MemoryView& view,uint64_t command,uint64_t reserve,const J& eager_owners){
 const uint64_t banks=view.num_banks;
 if(!banks||!command||command%banks)return {};
 const uint64_t per_bank=command/banks;
 uint64_t free=0,largest=0,second=0;
 for(const auto& block:view.block_table){
  if(block.at("allocated")!="no")continue;
  const uint64_t size=std::stoull(block.at("size"));
  free+=size;
  if(size>=largest){second=largest;largest=size;}
  else if(size>second)second=size;
 }
 if(free!=view.total_bytes_free_per_bank||largest!=view.largest_contiguous_bytes_free_per_bank)return {};
 const uint64_t limit=(reserve+banks-1)/banks+4096;
 const bool command_fits=largest>=per_bank;
 const uint64_t residual=command_fits?free-per_bank:0;
 const uint64_t best_largest=command_fits?
   std::min(residual,second>=per_bank?largest:std::max(second,largest-per_bank)):0;
 const bool workspace_possible=command_fits&&best_largest>limit;
 if(workspace_possible&&!eager_snapshot_pool_cannot_fit(residual,best_largest,limit,eager_owners))return {};
 J decision={{"stage","BEFORE_COMMAND_PLACEHOLDER"},{"banks",banks},
  {"free_per_bank",free},{"largest_free_per_bank",largest},{"second_largest_free_per_bank",second},
  {"command_placeholder_possible",command_fits},{"post_command_workspace_upper_bound_per_bank",best_largest}};
 if(workspace_possible)decision["eager_snapshot_owners"]=eager_owners;
 return decision;
}
enum class Kind{Owned,Borrowed,Convert,Submit,Read};
struct Spec {std::vector<uint32_t>shape;std::vector<int64_t>stride;uint64_t bytes,item,type;std::string role;};
std::array<uint32_t,2> compact_reset_tile_shape(const Spec& spec,bool dense){
 const size_t rank=spec.shape.size();
 if(rank<2 || spec.stride.size()!=rank || spec.stride.back()!=1)return {};
 // Each outer plane of a tiled tensor pads the two innermost axes. Folding
 // the leading axes into rows is exact only when the inner rows fill tiles.
 if(rank>2 && (!dense || spec.shape[rank-2]%32))return {};
 constexpr uint64_t limit=UINT32_MAX-31;
 const uint32_t columns=spec.shape.back();
 if(!columns || columns>limit)return {};
 uint64_t rows=1;
 for(size_t axis=rank-1;axis>0;){
  --axis;
  const uint32_t extent=spec.shape[axis];
  if(!extent || rows>limit/extent || spec.stride[axis]<=0 ||
     uint64_t(spec.stride[axis])!=rows*columns)return {};
  rows*=extent;
 }
 return {uint32_t(rows),columns};
}
Spec spec(const J &j){
 Spec s;s.shape=j.at("shape").get<std::vector<uint32_t>>();s.item=j.at("itemsize");s.type=j.at("data_type_enum");s.bytes=j.at("bytes");
 if(j.contains("stride"))s.stride=j.at("stride").get<std::vector<int64_t>>();
 if(j.contains("role"))s.role=j.at("role");return s;
}
Refs merge_refs(const std::vector<Value> &inputs){
 Refs result;std::set<const Bytes*>seen;
 for(auto &v:inputs)for(auto &b:v->refs)if(seen.insert(b.get()).second)result.push_back(b);
 return result;
}
struct Instruction {
 Kind kind;std::vector<size_t>inputs,outputs;std::vector<bool>device_outputs;bool require_incoming_BF16=false;
 uint64_t source_call=UINT64_MAX,binary=0;uint32_t program=0;Layout *layout=nullptr;int retain=-1,role=-1;
 int lookup_layout=0;Spec factory;std::string initializer;uint64_t prefix_binary3080=0;bool dynamic_prefix=false,untilize=false,blocking=false;std::vector<Spec>reads;
 int evaluation_site=-1;bool evaluation_first=false,evaluation_observation=false,evaluation_last_frame=false;
};
struct Binding {size_t destination=0,source=0;int scalar=-1;};
struct Initializer{bool source_row_index=false;uint64_t row_index_rows=0,row_index_columns=0;bool source_bf16_full=false;uint16_t bf16_full_bits=0;std::string source_literal_tensor_blob;bool source_fp32_full=false;uint32_t fp32_full_bits=0;bool source_integer=false;int64_t integer_start=0,integer_step=0;uint64_t integer_count=0;bool zero;uint64_t offset,bytes;bool dense=false;uint64_t owner_namespace=0,serial=0,dtype=0,item=0;std::vector<std::byte> literal_prefix;bool recurrent_prefix=false;bool streamed=false,unit=false;uint64_t layer=0,space=0,origin_step=0,step_stride=0,step_period=0;};
uint64_t source_streamed_serial(const Initializer& recipe,uint64_t step){
 return recipe.step_period?native_periodic_seed::serial_at(recipe.serial,recipe.step_stride,recipe.origin_step,step,recipe.step_period)
  :modular_seed::serial_at(recipe.serial,recipe.step_stride,recipe.origin_step,step);
}
bool source_integer_initializer6762(const J& j){
 if(j.at("kind")!="source_declared_integer_arange_v1")return false;
 need(j.at("origin")=="EXACT_SOURCE_DECLARED_INTEGER_CREATION;NO_CAPTURED_TRAINING_VALUES"&&
      j.at("source_protocol")=="SOURCE_INT32_ARANGE_PORTS_V1"&&j.at("offset")==0&&j.at("data_type_enum")==12&&
      j.at("all_original_floating_operations_and_payloads_literal")==true,"integer initializer provenance");
 const int64_t a=j.at("start"),z=j.at("end"),s=j.at("step");const uint64_t n=j.at("count");
 need(a>=-16777216&&a<=16777216&&z>=-16777216&&z<=16777216&&s>0&&s<=16777216&&z>a&&
      n>0&&n<=(1ULL<<20)&&n==uint64_t((z-a+s-1)/s)&&j.at("bytes")==n*4,"integer initializer exact range/extent");
 need(j.contains("source_operation")&&j.contains("source_module")&&j.contains("literal_module_proof"),"integer initializer missing source seal");
 return true;
}
bool source_row_index_initializer(const J& j){
 if(j.at("kind")!="source_declared_host_int64_row_arange_v1")return false;
 need(j.at("source_protocol")==native_source_row_index::contract&&
  j.at("origin")=="EXACT_SOURCE_HOST_INT64_ROW_ARANGE;NO_CAPTURED_TRAINING_VALUES"&&
  j.at("offset")==0&&j.at("data_type_enum")==14&&j.at("itemsize")==8&&j.at("start")==0&&j.at("step")==1,
  "source int64 row-index typed provenance");
 const auto shape=j.at("shape").get<std::vector<uint64_t>>();
 need(shape.size()==2&&j.at("stride")==J::array({shape[1],uint64_t(1)})&&
  j.at("repeat_rows")==shape[0]&&j.at("columns")==shape[1],"source int64 row-index B/S layout");
 native_source_row_index::Recipe checked(shape[0],shape[1],j.at("bytes"));
 const auto& source=j.at("source_producer");
 need(source.at("contract")=="EXACT_ORIGINAL_HOST_ROW_ARANGE_CONSTANT_V1"&&
  native_typed_terminal::sha(j.at("sha256"))&&source.at("source_HOST_words_sha256")==j.at("sha256")&&
  source.at("source_call").get<uint64_t>()>0&&source.at("all_original_HOST_bytes_verified")==true&&
  native_typed_terminal::sha(source.at("source_capture").at("sha256"))&&
  native_typed_terminal::sha(source.at("source_module_input").at("sha256"))&&
  j.at("original_creator_conversion_reset_and_retirement_unchanged")==true&&
  j.at("no_alias_or_readonly_credit")==true&&j.at("existing_prelaunch_initializer_and_device_reset_owner")==true&&
  j.at("no_new_HOST_training_critical_path_work")==true,"source int64 row-index original literal/owner authority");
 return true;
}
bool compiler_zero_workspace3237(const J &j){
 if(j.at("kind")!="compiler_zero_workspace_v1")return false;
 const auto dims=j.at("physical_shape").get<std::vector<uint64_t>>();
 need(dims.size()==2&&dims[0]>=32&&dims[1]>=32&&dims[0]%32==0&&dims[1]%32==0,
      "compiler workspace aligned rank-two geometry");
 need(dims[0]<=(1ULL<<31)&&dims[1]<=(1ULL<<31)&&dims[0]*dims[1]<=(1ULL<<60),"workspace byte overflow");
 need(j.at("bytes").get<uint64_t>()==dims[0]*dims[1]*4&&j.at("offset")==0&&j.at("data_type_enum")==0,
      "compiler workspace physical FP32 extent");
 need(j.at("origin")=="COMPILER_DECLARED_ZERO_WORKSPACE;NEVER_TRAINING_VALUES"&&
      j.at("source_protocol")=="COMPILER_ZERO_WORKSPACE_V1"&&j.at("literal_prefix_bytes")==64&&
      j.at("lifetime")=="EXISTING_GENUINE_CQ_OWNER_COMPLETION"&&j.at("compiler_generated")==true,
      "compiler workspace provenance/lifetime contract");
 const std::string role=j.at("role");
 need(role=="attention_unused"||role=="attention_maximum"||role=="attention_inverse"||role=="attention_correction",
      "unqualified compiler workspace role");
 const auto prefix=j.at("literal_prefix").get<std::vector<uint32_t>>();
 need(prefix.size()==64&&std::all_of(prefix.begin(),prefix.end(),[](auto v){return v==0;}),"workspace prefix must be zero");
 return true;
}
bool source_fp32_full_initializer7670(const J&j){
 if(j.at("kind")!="source_declared_fp32_full_v1")return false;
 need(j.at("origin")=="EXACT_SOURCE_FP32_FULL;NO_CAPTURED_TRAINING_VALUES"&&j.at("source_protocol")=="SOURCE_SDK_FP32_FULL_PORTS_V1"&&j.at("offset")==0&&j.at("data_type_enum")==0,"FP32 Full provenance");
 const auto shape=j.at("shape").get<std::vector<uint32_t>>();
 need(shape.size()<=4,"Full rank");
 const uint64_t bits=j.at("bits");
 const bool aligned_positive_zero=j.at("bits").is_number_unsigned()&&bits==0&&shape.size()>=2&&
  shape[shape.size()-2]%32==0&&shape.back()%32==0;
 // Only complete, raw positive-zero Tile32 pages can use the existing
 // source_full_physical::fill 16 MiB device extent. Keep the uniform bound.
 const uint64_t max_elements=aligned_positive_zero?(16ULL<<20)/sizeof(uint32_t):1ULL<<20;
 uint64_t n=1;
 for(auto dim:shape){need(dim>0&&n<=max_elements/dim,"bounded uniform literal extent");n*=dim;}
 need(bits<=UINT32_MAX&&(bits&0x7f800000u)!=0x7f800000u&&j.at("bytes")==n*sizeof(uint32_t),"finite raw FP32 literal/extent");
 need(j.at("raw_FlatBuffer_bits_are_authority")==true&&j.at("all_noncreation_arithmetic_and_original_payload_literal")==true&&j.contains("source_module")&&j.contains("literal_module_proof"),"typed source bit authority missing");
 const auto&op=j.at("source_operation");need((op.at("type_type")=="FullOp"||op.at("type_type")=="NamedFullOp")&&op.at("type").at("dtype")=="Float32"&&op.at("type").at("shape")==shape,"source Full operation descriptor");
 need(op.at("type").at("layout")=="Tile"&&op.at("type").at("memcfg")==J{{"buffer_type","DRAM"},{"tensor_memory_layout","Interleaved"}},"source Full physical layout");
 if(n>(1ULL<<20)){
  const auto&desc=op.at("type").at("out").at("desc");
  const auto&memory=desc.at("layout").at("memory_desc");
  need(j.at("itemsize")==sizeof(uint32_t)&&desc.at("shape")==shape&&desc.at("local_shape")==shape&&
   desc.at("mesh_shape")==J::array({1,1})&&desc.at("shard_status")=="Unsharded"&&
   memory.at("storage_type")=="Device"&&memory.at("data_type")=="Float32"&&
   memory.at("tile_shape")==J{{"x",32},{"y",32}}&&memory.at("memory_config")==op.at("type").at("memcfg"),
   "source positive-zero Full requires complete original interleaved device pages");
 }
 return true;
}
bool source_bf16_full_initializer9623(const J&j){
 if(j.at("kind")!="source_declared_bf16_full_v1")return false;
 need(j.at("origin")=="EXACT_SOURCE_BF16_FULL;NO_CAPTURED_TRAINING_VALUES"&&j.at("source_protocol")=="SOURCE_SDK_BF16_FULL_PORTS_V1"&&j.at("offset")==0&&j.at("data_type_enum")==2,"FP32 Full provenance");
 const auto shape=j.at("shape").get<std::vector<uint32_t>>();need(shape.size()<=4,"Full rank");uint64_t n=1;
 for(auto dim:shape){need(dim>0&&n<=(1ULL<<20)/dim,"bounded uniform literal extent");n*=dim;}
 const uint64_t bits=j.at("bits");need(bits<=65535&&(bits&0x7f80u)!=0x7f80u&&j.at("bytes")==n*2,"finite raw FP32 literal/extent");
 need(j.at("raw_FlatBuffer_bits_are_authority")==true&&j.at("all_noncreation_arithmetic_and_original_payload_literal")==true&&j.contains("source_module")&&j.contains("literal_module_proof"),"typed source bit authority missing");
 const auto&op=j.at("source_operation");need((op.at("type_type")=="FullOp"||op.at("type_type")=="NamedFullOp")&&op.at("type").at("dtype")=="BFloat16"&&op.at("type").at("shape")==shape,"source Full operation descriptor");
 need(op.at("type").at("layout")=="Tile"&&op.at("type").at("memcfg")==J{{"buffer_type","DRAM"},{"tensor_memory_layout","Interleaved"}},"source Full physical layout");
 need(j.at("source_FP32_literal_exactly_representable_as_BF16").get<bool>()&&
  j.at("source_FP32_bits").get<uint32_t>()==uint32_t(bits<<16),"BF16 literal must exactly match original typed source value;no new rounding contract");
 return true;
}
bool source_literal_tensor_initializer8567(const J&j){
 if(j.at("kind")!="source_declared_literal_tensor_v1")return false;
 need(j.at("origin")=="EXACT_TYPED_SOURCE_CONSTANT_BYTES;NO_CAPTURED_TRAINING_VALUES"&&j.at("source_protocol")=="SOURCE_SDK_LITERAL_TENSOR_PORTS_V1"&&j.at("offset")==0,
  "source literal tensor provenance");
 const uint64_t type=j.at("data_type_enum"),item=j.at("itemsize");
 need((type==0&&item==4)||(type==2&&item==2),"source literal tensor dtype ABI");
 uint64_t elements=1;for(auto v:j.at("shape")){const uint64_t dim=v;need(dim>0&&elements<=UINT64_MAX/dim,"source literal tensor extent overflow");elements*=dim;}
 need(elements<=UINT64_MAX/item&&j.at("bytes")==elements*item,"source literal tensor byte extent");
 const auto&op=j.at("source_operation");const auto&t=op.at("type");
 need(op.at("type_type")=="ConstantOp"&&t.at("dtype")==t.at("input_dtype")&&t.at("dtype")==J(type==0?"Float32":"BFloat16")&&
  t.at("out").at("desc").at("shape")==j.at("shape")&&t.at("input").size()==elements*item,"source literal ConstantOp identity");
 need(j.at("raw_FlatBuffer_bytes_are_authority")==true&&j.contains("source_module")&&j.contains("literal_module_proof"),"source literal raw-byte authority missing");
 const auto path=j.at("literal_blob").at("path").get<std::string>();
 need(!path.empty()&&std::filesystem::file_size(path)==elements*item&&j.at("literal_blob").at("sha256").get<std::string>().size()==64,"source literal blob extent");
 return true;
}
bool source_frozen_lookup_initializer(const J&j){
 if(j.at("kind")!="source_observed_frozen_lookup_v1")return false;
 const auto&producer=j.at("source_producer");
 need(j.at("origin")=="ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS"&&
  j.at("source_protocol")=="OBSERVED_FROZEN_TABLE_FIXED_INDICES_V1"&&producer.at("source_kind")==j.at("source_protocol")&&
  producer.at("frozen_table")==true&&producer.at("token_value_independent_indices")==true&&producer.at("source_edge_plan_reused")==true,
  "frozen lookup source provenance changed");
 need(j.at("data_type_enum")==2&&j.at("itemsize")==2&&producer.at("data_type_enum")==2&&producer.at("itemsize")==2&&
  producer.at("shape")==j.at("shape")&&producer.at("bytes")==j.at("bytes")&&producer.at("sha256")==j.at("sha256"),
  "frozen lookup typed word authority changed");
 uint64_t elements=1;for(const auto&entry:j.at("shape")){const uint64_t n=entry;
  need(n>0&&elements<=UINT64_MAX/n,"frozen lookup extent overflow");elements*=n;}
 need(elements<=UINT64_MAX/2&&elements*2==j.at("bytes")&&!producer.at("source_table").get<std::string>().empty(),
  "frozen lookup source extent changed");return true;
}
bool qualified_recurrent_prefix_2803(const J &initializer){
 if(source_frozen_lookup_initializer(initializer))return true;
 if(source_row_index_initializer(initializer)||source_bf16_full_initializer9623(initializer)||compiler_zero_workspace3237(initializer)||source_integer_initializer6762(initializer)||source_fp32_full_initializer7670(initializer)||source_literal_tensor_initializer8567(initializer))return true;
 const std::string kind=initializer.at("kind");
 const std::string protocol=initializer.value("source_protocol",std::string{});
 return kind=="original_literal_prefix_zero_tail_v1"
  &&initializer.value("source_defined_recurrent_prefix",false)
  &&(protocol=="STREAMED_DESTINATION_IDENTITY_TAG_V1"||protocol=="DENSE_DESTINATION_IDENTITY_V1"
     ||protocol=="EXACT_ORIGINAL_HOST_FP32_UNIT_SCALAR");
}
std::array<std::byte,64> source_prefix_words12606(const Initializer& recipe,uint64_t step){
 std::array<std::byte,64> out{};
 if(recipe.dense)modular_dense_identity_044(out.data(),64,recipe.dtype,recipe.item,recipe.owner_namespace,recipe.serial);
 else if(recipe.streamed)modular_seed::fill(out.data(),64,recipe.dtype,recipe.layer,recipe.space,source_streamed_serial(recipe,step));
 else{need(recipe.literal_prefix.size()==64,"source prefix literal size");std::memcpy(out.data(),recipe.literal_prefix.data(),64);}
 return out;
}
struct TimedHostCpu {
 cpu_set_t previous{};bool active=false,restored=false;int selected=-1;
 explicit TimedHostCpu(int cpu):selected(cpu){
  if(cpu<0)return;CPU_ZERO(&previous);
  need(cpu<CPU_SETSIZE&&sched_getaffinity(0,sizeof(previous),&previous)==0&&CPU_ISSET(cpu,&previous),"selected benchmark CPU unavailable");
  cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpu,&mask);
  need(sched_setaffinity(0,sizeof(mask),&mask)==0,"benchmark HOST affinity bind failed");active=true;
  need(sched_getcpu()==cpu,"benchmark HOST did not reach selected CPU");
 }
 void restore(){if(active){need(sched_setaffinity(0,sizeof(previous),&previous)==0,"benchmark HOST affinity restore failed");active=false;
  cpu_set_t actual;CPU_ZERO(&actual);need(sched_getaffinity(0,sizeof(actual),&actual)==0&&std::memcmp(&actual,&previous,sizeof(actual))==0,"benchmark HOST affinity restoration differs");restored=true;}}
 ~TimedHostCpu(){if(active)sched_setaffinity(0,sizeof(previous),&previous);}
};
uint64_t ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
}
#include "source_fp32_full_physical_7690.inc"
#include "source_BF16_full_physical9623.inc"
using NativeCheckpointIO = int(*)(uint64_t,const char*,void*);
static thread_local NativeCheckpointIO native_checkpoint_io=nullptr;
static thread_local void* native_checkpoint_context=nullptr;
extern "C" int tt_modular_run_compact_training_v2(const char *path,uint64_t steps,const char *physical,
 const char *word_path,uint64_t flags,ModularHostProvider238 provider,void *context){
 using namespace compact;
 const uint64_t runtime_entered_ns=ns();
 const char*observer_env=std::getenv("TT_FINETUNE_NATIVE_ALLOCATOR_OBSERVATION");
 const bool observer_requested=observer_env&&std::string(observer_env)=="1";
 const uint64_t observer_token=observer_requested?tt_native_allocator_observation_begin(1):0;
 bool failed_stock_metadata_walk=false;
 auto observer_result=[&](bool completed){
  if(observer_requested&&!observer_token)return J{{"contract","NATIVE_PASSIVE_ALLOCATOR_EVENT_OBSERVATION_V1"},
   {"enabled",true},{"status","OBSERVER_METADATA_FAILURE"},{"reason","OBSERVER_SCOPE_NOT_OWNED"},
   {"actual_device_memory_peak_bytes",nullptr},{"is_exact_whole_invocation_peak",false}};
  return observer_requested?
  J::parse(tt_native_allocator_observation_end(observer_token,completed?1:0)):
  J{{"contract","NATIVE_PASSIVE_ALLOCATOR_EVENT_OBSERVATION_V1"},{"enabled",false}};};
 try{
  need(!scope_owners_quarantined,"prior failed drain;process reuse forbidden");
  need(provider&&steps>=1&&steps<=16777216&&flags<=2,"invalid runtime count/provider/diagnostic flags");
  const bool diagnostic=flags==1, observe_prelaunch_allocations=flags==2;
#ifdef TT_FINETUNE_SDK_PREFLIGHT
  need(observe_prelaunch_allocations&&physical&&std::string_view(physical)=="SDK_MOCK_RECORD_ONLY",
       "This controller build only collects mock resource requirements");
  tt_finetune::preflight::Session recording_preflight(word_path);
#endif
  configure();allocation_views=J::array();
  std::ifstream file(path);need(bool(file),"compact artifact missing");J plan;file>>plan;
  const bool public_training=plan.value("public_training_contract",J::object()).value("contract",std::string())=="PREPARED_NATIVE_PUBLIC_TRAINING_V1";
  const auto progress_spec=plan.value("public_committed_progress",J::object());
  const bool progress_enabled=!progress_spec.empty();
  if(progress_enabled)need(public_training&&progress_spec.at("contract")=="tt-native-committed-progress-v1"&&
   progress_spec.at("initial_optimizer_step")==plan.value("initial_optimizer_step",uint64_t(0))&&progress_spec.at("invocation_steps")==steps&&
   progress_spec.at("adds_device_synchronization")==false&&progress_spec.at("adds_numerical_HOST_dispatch")==false,
   "Native progress must observe this exact public invocation without device work");
  native_committed_progress::Log progress(progress_enabled?progress_spec.at("path").get<std::string>():std::string(),
   plan.value("initial_optimizer_step",uint64_t(0)),steps,
   progress_enabled?progress_spec.at("total_optimizer_steps").get<uint64_t>():steps,
   progress_enabled?progress_spec.at("logging_steps").get<uint64_t>():1);
  const bool source_evolving_input=plan.contains("source_evolving_module_input");
  const bool frozen_lookup=plan.contains("experimental_device_frozen_lookup");
  const bool direct_placement=plan.contains("direct_placement_scope");
  const bool direct_terminal_eval=direct_placement&&plan.contains("terminal_evaluation")&&
   plan.at("terminal_evaluation").at("contract")=="DIRECT_COMPILED_TERMINAL_FORWARD_ONLY_EVALUATION_V1";
  const bool direct_periodic_eval=direct_terminal_eval&&plan.at("terminal_evaluation").contains("events");
  struct EvaluationRecording {
   std::string body;
   const J* declaration;
   std::vector<Binding> entry;
  };
  std::vector<EvaluationRecording> terminal_recordings;
  std::map<std::string,size_t> recording_for_body;
  if(plan.contains("terminal_evaluation")){
   const auto& evaluation=plan.at("terminal_evaluation");
   auto add_recording=[&](const std::string&body,const J&declaration){
    need(recording_for_body.emplace(body,terminal_recordings.size()).second,"duplicate held-out recording body");
    terminal_recordings.push_back({body,&declaration,{}});
   };
   add_recording(evaluation.at("entry_body").get<std::string>(),evaluation);
   if(evaluation.contains("additional_recordings")){
    const auto&additional=evaluation.at("additional_recordings");
    need(direct_periodic_eval&&additional.is_object()&&!additional.empty(),"alternate held-out recordings require periodic Direct evaluation");
    for(auto it=additional.begin();it!=additional.end();++it)add_recording(it.key(),it.value());
   }
  }
  const std::string initial_evaluation_body="initialization";
  const auto initial_recording=recording_for_body.find(initial_evaluation_body);
  const bool direct_initial_eval=direct_periodic_eval&&initial_recording!=recording_for_body.end();
  std::vector<uint64_t> compiled_evaluation_updates;
  std::vector<uint32_t> resumed_window_counts;
  if(direct_placement&&(plan.contains("direct_optimizer_resume")||plan.value("initial_optimizer_step",uint64_t(0))!=0)){
   const auto initial=plan.at("initial_optimizer_step").get<uint64_t>();
   const auto& resume=plan.at("resume_identity");
   const auto& owner=plan.at("direct_optimizer_resume");
   const auto& states=plan.at("experimental_owned_forward").at("optimizer_state_cells");
   const auto precision=plan.value("source_optimizer_state_contract",J::object());
   const auto& boundaries=plan.at("direct_physical_boundaries");
   bool represented_precision=false;
   bool initialized_owners=false;
   if(plan.contains("public_typed_optimizer_terminal_owners")){
    const auto& typed=plan.at("public_typed_optimizer_terminal_owners");
    const auto& lanes=typed.at("lanes");
    const auto& saved=resume.at("physical_optimizer_lanes");
    const auto& cells=owner.at("initial_optimizer_cells");
    represented_precision=plan.contains("optimizer_data_inputs")&&
     precision.at("contract")=="ORIGINAL_DISTINCT_PARAMETER_PRECISION_LANES_V1"&&
     precision.at("source_layout")==typed.at("state_layout")&&
     lanes.size()>=2&&saved.is_array()&&saved.size()==lanes.size();
    if(represented_precision)for(size_t i=0;i<lanes.size();++i){
     const auto& actual=lanes.at(i);
     const auto& checkpoint=saved.at(i);
     for(const char* key:{"lane","tensor_key","dtype","shape"})
      represented_precision=represented_precision&&actual.at(key)==checkpoint.at(key);
     represented_precision=represented_precision&&native_typed_terminal::sha(checkpoint.at("sha256"));
    }
    initialized_owners=cells==boundaries.at("initial_optimizer_cells")&&cells.is_array()&&cells.size()==lanes.size();
    std::set<uint64_t> labels;
    for(const auto& cell:cells)initialized_owners=initialized_owners&&
     labels.insert(native_typed_terminal::integer(cell)).second&&
     std::find(states.begin(),states.end(),cell)!=states.end();
   }else{
    const auto& cell=owner.at("initial_optimizer_cell");
    const bool fp32=resume.at("physical_optimizer_dtype")=="FP32";
    represented_precision=fp32?
     plan.contains("optimizer_data_inputs")&&precision.value("dtype",std::string())=="torch.float32"&&
      precision.at("itemsize")==4&&precision.at("data_type_enum")==0&&precision.at("tile_page_bytes")==4096&&
      precision.at("descriptor_type")=="Float32"&&native_typed_terminal::sha(precision.at("source_layout").at("sha256")):
     resume.at("physical_optimizer_dtype")=="BF16"&&precision.value("dtype",std::string("torch.bfloat16"))=="torch.bfloat16";
    initialized_owners=cell==boundaries.at("initial_optimizer_cell")&&
     std::find(states.begin(),states.end(),cell)!=states.end();
   }
   const auto accumulation=plan.contains("input_window_variants")?
    plan.at("gradient_accumulation_steps").get<uint64_t>():uint64_t(1);
   const auto initial_micro=resume.at("initial_micro_step").get<uint64_t>();
   uint64_t expected_micro=initial;
   if(accumulation>1){
    const auto& counts=owner.at("absolute_window_counts");
    need(initial<=16777216&&counts.is_array()&&!counts.empty()&&counts.size()<=64,
     "Direct resume has no observed optimizer input cadence");
    uint64_t period_micro=0,tail_micro=0;
    for(size_t index=0;index<counts.size();++index){
     const auto count=counts.at(index).get<uint64_t>();
     need(count>0&&count<=accumulation&&count<=UINT32_MAX,"Direct resume has an invalid optimizer window");
     resumed_window_counts.push_back(uint32_t(count));period_micro+=count;
     if(index<initial%counts.size())tail_micro+=count;
    }
    expected_micro=(initial/counts.size())*period_micro+tail_micro;
    const auto& data=resume.at("prepared_data");
    need(data.at("completed_optimizer_updates")==initial&&data.at("completed_microbatches")==initial_micro,
     "Direct resume checkpoint changed its committed data clocks");
   }
   need(initial>0&&resume.at("initial_optimizer_step")==initial&&
    accumulation>0&&initial_micro==expected_micro&&
    represented_precision&&
    owner.at("native_packed_resume_digest")==resume.at("native_packed_resume_digest")&&
    native_typed_terminal::sha(owner.at("native_packed_resume_digest"))&&
    native_typed_terminal::sha(resume.at("checkpoint").at("sha256"))&&
    initialized_owners,
    "Direct resume needs the exact saved state and its compiler-proved initial owner");
  }
  if(observe_prelaunch_allocations){
   need(public_training&&direct_placement&&plan.at("device_schedule").at("mode")=="full_step_resident"
    &&!progress_enabled&&native_checkpoint_io==nullptr
    &&!plan.contains("evaluation_schedule")&&!plan.contains("terminal_evaluation"),
    "allocation observation requires an unstarted Full Resident invocation");
  }
  J preparation_clocks;
  if(direct_placement)preparation_clocks={{"runtime_entered",runtime_entered_ns},
                                        {"runtime_program_decoded",ns()}};
  bool direct_normalized_owned=false,direct_paged_fixed_owners=false,direct_ordinal_compiler=false,direct_static_tile=false;
  bool direct_original_output_tiles=false;
  bool direct_rms_replica=false;
  if(direct_placement){
   const auto& scope=plan.at("direct_placement_scope");
   const auto& schedule=plan.at("variant_schedule");
   const auto& compiled=plan.at("experimental_compile_load_lifetimes");
   const auto& placement=plan.at("experimental_owned_forward");
   const auto prefix=scope.at("prefix").get<uint64_t>(),period=scope.at("period").get<uint64_t>();
   const bool periodic_phased_input=plan.contains("direct_phased_input_completion");
   if(periodic_phased_input){
    const auto& proof=plan.at("direct_phased_input_completion");
    const auto& clock=plan.at("original_compiled_threefry_inputs");
    const auto& bodies=proof.at("bodies");
    const auto& witnesses=proof.at("cycle_witnesses");
    need(proof.at("contract")=="fixed_geometry_phased_input_completion_v1"&&
     proof.at("gradient_accumulation_steps")==1&&prefix>0&&period>1&&
     proof.at("prefix")==prefix&&proof.at("period")==period&&
     proof.at("symbolic_updates")==scope.at("observed_symbolic_updates")&&
     proof.at("verified_operand_joins")==scope.at("verified_operand_joins")&&
     native_typed_terminal::sha(scope.at("phased_input_completion_sha256"))&&
     clock.at("contract")=="DIRECT_COMPILED_PHASED_THREEFRY_TYPED_INPUTS_V1"&&
     !plan.contains("input_window_variants")&&!plan.contains("terminal_evaluation")&&
     !plan.contains("evaluation_schedule")&&!plan.contains("checkpoint_schedule")&&
     plan.at("device_schedule").at("mode")=="full_step_resident"&&
     witnesses.is_array()&&witnesses.size()==period&&
     std::all_of(witnesses.begin(),witnesses.end(),[](const J& count){return count.is_number_unsigned()&&count.get<uint64_t>()>=3;})&&
     bodies.is_object()&&bodies.size()==prefix+period,"unqualified fixed phased input completion");
    const auto& partitions=plan.at("direct_physical_boundaries").at("phase_partitions");
    std::map<uint64_t,std::string> images;
    for(const auto& module:plan.at("modules")){
     const auto& image=module.at("image");
     need(images.emplace(image.at("binary_id").get<uint64_t>(),image.at("sha256").get<std::string>()).second,
          "duplicate phased input compiler image ID");
    }
    auto verify_body=[&](const std::string& name){
     const auto& entry=bodies.at(name);
     const auto& forward=partitions.at(name).at(0);
     const auto& instructions=plan.at("blocks").at(name);
     const auto end=forward.at("end_event_exclusive").get<size_t>();
     need(forward.at("phase")=="forward"&&forward.at("start_event")==0&&end>0&&end<=instructions.size(),
          "phased input lies outside the original forward boundary");
     const auto marker_id=entry.at("marker_binary_id").get<uint64_t>();
     const auto& seeds=entry.at("seed_advances");
     const bool seed_count_matches=proof.contains("seed_advances_per_body")
      ? (proof.at("seed_advances_per_body").is_number_unsigned()&&
         seeds.size()==proof.at("seed_advances_per_body").get<uint64_t>())
      : !seeds.empty();
     need(seeds.is_array()&&seed_count_matches&&native_typed_terminal::sha(entry.at("marker_image_sha256"))&&
      images.at(marker_id)==entry.at("marker_image_sha256").get<std::string>(),"phased input marker image changed");
     std::vector<const J*> submitted;
     bool marker_seen=false;
     for(size_t event=0;event<end;++event){
      const auto& op=instructions.at(event);
      if(op.at("kind")!="submit")continue;
      if(op.at("binary_id")==marker_id&&op.at("program")==entry.at("marker_program")){
       need(!marker_seen&&submitted.size()>=seeds.size()&&op.at("outputs").size()==entry.at("marker_outputs"),
            "phased input marker has a different publication");
       for(size_t index=0;index<seeds.size();++index){
        const auto& actual=*submitted[submitted.size()-seeds.size()+index];
        const auto& expected=seeds.at(index);
        const auto id=expected.at("binary_id").get<uint64_t>();
        need(actual.at("binary_id")==id&&actual.at("program")==expected.at("program")&&
         actual.at("outputs").size()==1&&native_typed_terminal::sha(expected.at("image_sha256"))&&
         images.at(id)==expected.at("image_sha256").get<std::string>(),"phased seed advance differs from compiler");
       }
       marker_seen=true;
      }
      submitted.push_back(&op);
     }
     need(marker_seen,"phased input marker missing from actual forward schedule");
    };
    verify_body("first");
    for(const char* group:{"startup","cycle"})
     for(const auto& body:schedule.at(group))verify_body(body.at("block").get<std::string>());
   }
   bool original_compiler_composition=false;
   if(plan.contains("direct_original_attention_composition")){
    const auto& linked=plan.at("direct_original_attention_composition");
    const char* rms_proof_key="direct_original_RMS_row_replica_proof";
    direct_rms_replica=linked.contains(rms_proof_key)&&plan.contains(rms_proof_key)&&
     plan.contains("experimental_source_exact_RMS_row_replicas")&&
     linked.at(rms_proof_key)==plan.at(rms_proof_key)&&
     native_typed_terminal::sha(linked.at(rms_proof_key).at("sha256"))&&
     plan.at("device_schedule").at("mode")=="full_step_resident";
    need(plan.contains(rms_proof_key)==linked.contains(rms_proof_key)&&
         (!plan.contains(rms_proof_key)||direct_rms_replica),"unbound Direct RMS row replica composition");
    const bool rectangular_statistics=linked.at("contract")=="DIRECT_ORIGINAL_RECTANGULAR_STATISTICS_COMPOSITION_V1"&&
     plan.value("original_finite_streamed_reset_horizon",false)&&
     plan.value("experimental_normalization_only_rematerialization",J::object()).value("contract","")==
      "LINKER_PROVEN_DEAD_RESULT_MAX_INVERSE_ONLY_V1";
    const bool original_attention=(linked.at("contract")=="DIRECT_ORIGINAL_RESIDENT_ATTENTION_COMPOSITION_V1"||
      rectangular_statistics)&&
     placement.at("original_numerical_contract_retained_by_component_evidence")==true&&
     plan.value("experimental_attention_output_rows",false)&&
     plan.at("attention_output_rows_contract")=="RECTANGULAR_COMPLETE_OUTPUT_ROWS_UNCHANGED_ORDER_V1";
    const bool original_dense=linked.at("contract")=="DIRECT_ORIGINAL_DENSE_WINDOW_COMPOSITION_V1"&&
     (plan.value("layout_transport_contract","")=="ALIGNED_ROW_MAJOR_WINDOW_AND_EXACT_SHARED_BACKWARD_VALUES_V1"||
      (plan.value("layout_transport_contract","")==
       "ALIGNED_ROW_MAJOR_WINDOW_BEFORE_EXISTING_TTNN_TILIZE;ALL_NUMERICAL_OPS_UNCHANGED"&&
       linked.contains("original_packed_window_transport")&&
       linked.at("original_packed_window_transport")==plan.at("original_packed_window_transport")));
    const char* tiles_proof="direct_original_attention_output_tiles_proof";
    direct_original_output_tiles=linked.at("contract")=="DIRECT_ORIGINAL_ATTENTION_OUTPUT_TILES_V1"&&
     linked.contains(tiles_proof)&&plan.contains(tiles_proof)&&linked.at(tiles_proof)==plan.at(tiles_proof)&&
     native_typed_terminal::sha(linked.at(tiles_proof).at("sha256"))&&
     placement.at("original_numerical_contract_retained_by_component_evidence")==true&&
     plan.at("no_physical_alias_or_readonly_credit")==true&&
     plan.at("experimental_independent_attention_output_tiles").at("contract")==
      "INDEPENDENT_OUTPUT_TILE_SCHEDULE_V1";
    const bool phased_packed=linked.at("contract")=="DIRECT_ORIGINAL_PHASED_PACKED_WINDOW_V1"&&
     periodic_phased_input&&plan.contains("original_packed_window_transport")&&
     plan.value("experimental_layout_transport",false)&&plan.at("layout_transport_contract")==
      "ALIGNED_ROW_MAJOR_WINDOW_BEFORE_EXISTING_TTNN_TILIZE;ALL_NUMERICAL_OPS_UNCHANGED";
    direct_ordinal_compiler=linked.at("contract")=="DIRECT_ORIGINAL_ORDINAL_ATTENTION_COMPOSITION_V1"&&
     plan.contains("direct_original_ordinal_composition")&&plan.contains("ordinal_inputs")&&
     linked.at("direct_original_ordinal_composition")==plan.at("direct_original_ordinal_composition")&&
     native_typed_terminal::sha(linked.at("direct_original_ordinal_composition").at("sha256"))&&
     native_typed_terminal::sha(plan.at("ordinal_inputs").at("sha256"))&&
     placement.at("original_numerical_contract_retained_by_component_evidence")==true&&
     plan.at("no_physical_alias_or_readonly_credit")==true&&
     plan.at("layout_transport_contract")=="ALIGNED_ROW_MAJOR_WINDOW_AND_EXACT_SHARED_BACKWARD_VALUES_V1";
    direct_normalized_owned=linked.at("contract")=="DIRECT_ORIGINAL_PRIVATE_PREFIX_COMPOSITION_V1"&&
     plan.contains("original_direct_private_input_prefix")&&
     linked.at("original_direct_private_input_prefix")==plan.at("original_direct_private_input_prefix")&&
     native_typed_terminal::sha(linked.at("original_direct_private_input_prefix").at("sha256"))&&
     plan.at("module_ABI_extension").at("kind")=="normalized_private_inputs"&&
     plan.at("module_ABI_extension").at("version")==1&&
     (plan.at("original_numerical_payloads_modified")==false||direct_rms_replica)&&
     plan.at("new_transport_payloads")==true&&
     plan.at("module_private_copy_normalization")==true&&
     plan.at("normalization_word_map_sha256")=="b44c41edac24c39b0eb2897559e41280318429aaa1a99fa5727b20ae9e39ca68"&&
     plan.at("external_toLayout_APIs_and_retention_semantics_preserved")==true;
    if(linked.at("contract")=="DIRECT_ORIGINAL_PAGED_COMPOSITION_V1"){
     const auto& device_schedule=plan.at("device_schedule");
     const auto& input_transport=plan.at("public_input_transport");
     const auto& recording=plan.at("source_HOST_creation_lowering").at("original_paged_recorded_Full");
     direct_paged_fixed_owners=prefix==1&&period==1&&
      linked.at("original_direct_paged_binding")==plan.at("original_direct_paged_binding")&&
      native_typed_terminal::sha(linked.at("original_direct_paged_binding").at("sha256"))&&
      native_typed_terminal::sha(recording.at("image_sha256"))&&
      recording.at("site").at("kind")=="FullOp"&&
      device_schedule.at("mode")=="bounded_resident_regions"&&
      device_schedule.at("command_storage_policy")=="HOST_STAGED_SINGLE_REGION_COMMANDS"&&
      device_schedule.at("boundary")=="HOST_CQ0_COMPLETION_BETWEEN_REGIONS"&&
      device_schedule.at("HOST_command_transfer_between_completed_regions")==true&&
      input_transport.at("contract")=="BOUNDED_SOURCE_TYPED_INPUT_IO_V1"&&input_transport.at("window_size")==4&&
      !plan.contains("input_window_variants")&&!plan.contains("terminal_evaluation")&&
      !plan.contains("evaluation_schedule")&&!plan.contains("checkpoint_schedule")&&
      !plan.contains("experimental_epoch_disjoint_reset_targets")&&
      plan.value("initial_optimizer_step",uint64_t(0))==0;
     need(direct_paged_fixed_owners,"unqualified Direct original paged fixed owners");
    }
    const char* static_tile_proof="direct_original_static_tile_initialization";
    direct_static_tile=plan.contains(static_tile_proof)&&linked.contains(static_tile_proof)&&
     plan.at(static_tile_proof)==linked.at(static_tile_proof)&&
     native_typed_terminal::sha(linked.at(static_tile_proof).at("sha256"))&&
     plan.at("device_schedule").at("mode")=="full_step_resident";
    need(plan.contains(static_tile_proof)==linked.contains(static_tile_proof)&&
         (!plan.contains(static_tile_proof)||direct_static_tile),"unbound Direct static tile initialization");
    const bool static_tile_only=linked.at("contract")=="DIRECT_ORIGINAL_STATIC_TILE_INITIALIZATION_V1"&&direct_static_tile;
    const bool rms_only=linked.at("contract")=="DIRECT_ORIGINAL_RMS_ROW_REPLICA_COMPOSITION_V1"&&direct_rms_replica;
    original_compiler_composition=plan.at("numerical_images_modified")==true&&
     (original_attention||original_dense||direct_original_output_tiles||phased_packed||direct_normalized_owned||direct_paged_fixed_owners||
      direct_ordinal_compiler||static_tile_only||rms_only)&&
     linked.at("composition")==plan.at("original_optimization_composition")&&
     native_typed_terminal::sha(linked.at("composition").at("sha256"))&&
     linked.at("ordered_blocks_sha256")==scope.at("ordered_blocks_sha256")&&
     linked.at("phase_plan_sha256")==placement.at("phase_plan").at("sha256");
    need(original_compiler_composition,"invalid original direct compiler composition");
   }
   const bool exact_initialized_frozen_lookup=frozen_lookup&&plan.contains("original_frozen_lookup_sharing")&&
    plan.value("experimental_shared_frozen_lookup_table",J::object()).contains("direct_initialized_tiled_frozen_owner");
   need(public_training&&(frozen_lookup!=source_evolving_input)&&
    plan.at("schema")=="experimental_compact_training_program_variants_v3"&&
    scope.at("contract")=="DIRECT_COMPILED_FIXED_GEOMETRY_OWNERS_V1"&&
    plan.at("experimental_owned_forward").at("contract")==scope.at("contract")&&
    (plan.at("no_physical_alias_or_readonly_credit")==true||exact_initialized_frozen_lookup)&&
    (plan.at("numerical_images_modified")==false||original_compiler_composition)&&
    prefix==1+schedule.at("startup").size()&&period>0&&period<=64&&period==schedule.at("cycle").size()&&
    (period==1||plan.contains("input_window_variants")||periodic_phased_input)&&
    (prefix+period<=steps||plan.contains("public_short_geometry_invocation"))&&
    scope.at("observed_symbolic_updates").get<uint64_t>()>=prefix+3*period&&
    scope.at("verified_operand_joins").get<uint64_t>()>0&&
    native_typed_terminal::sha(scope.at("ordered_blocks_sha256"))&&
    native_typed_terminal::sha(scope.at("variant_schedule_sha256"))&&
    native_typed_terminal::sha(scope.at("phase_partitions_sha256"))&&
    !plan.contains("geometry_variants")&&
    !plan.contains("source_execution_variants")&&!plan.contains("experimental_owned_geometry_schedule")&&
    (!plan.contains("terminal_evaluation")||direct_terminal_eval)&&!plan.contains("evaluation_schedule")&&
    compiled.at("first_completion_keep_cells")==plan.at("completion_keep_cells").at("first")&&
    compiled.at("genuine_CQ_completion_before_release")==true,
    "unqualified compiler-derived fixed-geometry ownership");
   const auto& geometry=plan.at("geometry");const auto& bodies=plan.at("body_geometry");
   need(bodies.size()==prefix+period&&bodies.at("first")==geometry,"compiled first-body geometry differs");
   if(plan.contains("input_window_variants")){
    const auto accumulation=plan.at("gradient_accumulation_steps").get<size_t>();
    const auto& windows=plan.at("input_window_variants");
    const auto& mapping=plan.at("body_input_window_variant");
    const auto& ports=plan.at("ports");
    need(accumulation>1&&windows.is_array()&&!windows.empty()&&mapping.size()==bodies.size()&&
     plan.at("source_phase_label_contract")=="ORDERED_MICROBATCH_SOURCE_REGIONS_V1",
     "compiled optimizer window count differs");
    std::set<size_t> counts,slots;
    size_t largest_port_count=0;
    for(const auto&window:windows){
     const auto& microbatch_geometries=window.at("microbatch_geometries");
     const auto& active=window.at("ports");
     const auto count=microbatch_geometries.size();
     need(microbatch_geometries.is_array()&&count>0&&count<=accumulation&&counts.insert(count).second&&
      std::all_of(microbatch_geometries.begin(),microbatch_geometries.end(),
       [&](const auto& shape){return shape==geometry;})&&active.is_array()&&!active.empty()&&
      active.size()<=ports.size()&&std::equal(active.begin(),active.end(),ports.begin()),
      "compiled fixed-geometry optimizer window ABI differs");
     largest_port_count=std::max(largest_port_count,active.size());
    }
    for(auto it=bodies.begin();it!=bodies.end();++it){
     const auto variant=mapping.at(it.key()).get<size_t>();
     need(it.value()==geometry&&variant<windows.size(),"compiled optimizer body changed its window");
     slots.insert(variant);
    }
    need(slots.size()==windows.size()&&largest_port_count==ports.size(),
     "compiled optimizer program has an unused window or input role");
   }
   if(direct_terminal_eval){
    const auto&e=plan.at("terminal_evaluation");
    need(steps>=prefix+period,"compiled evaluation requires a completed recurring schedule");
    const auto boundary=e.at("after_optimizer_steps").get<uint64_t>();
    need((boundary>prefix||(boundary==0&&direct_initial_eval))&&boundary<=steps&&
     (direct_periodic_eval||boundary==steps),"compiled evaluation has no recurring checkpoint frontier");
    const auto&boundaries=plan.at("direct_physical_boundaries");
    const J* cycle=boundary?&schedule.at("cycle").at((boundary-prefix-1)%period):nullptr;
    const auto body=cycle?cycle->at("block").get<std::string>():initial_evaluation_body;
    const auto&state=cycle?boundaries.at("terminal_optimizer_cells").at(body):boundaries.at("initial_optimizer_cell");
    need(plan.at("device_schedule").at("mode")=="full_step_resident"&&
     !plan.contains("experimental_epoch_disjoint_reset_targets")&&
     steps>=prefix+period&&e.at("entry_body")==body&&e.at("optimizer_state_cell")==state&&
     e.at("entry_bindings")== (cycle?cycle->at("final_bindings"):J::array())&&
     e.at("heldout_input_tape_not_training_cursor")==true&&
     native_typed_terminal::sha(e.at("preparation").at("sha256"))&&
     (!cycle||std::find(cycle->at("completion_keep_cells").begin(),
                      cycle->at("completion_keep_cells").end(),state)!=cycle->at("completion_keep_cells").end()),
     "compiled terminal inference must retain the actual completed optimizer and guarded Full schedule");
    need(direct_periodic_eval==e.contains("periodic_policy")&&direct_periodic_eval==e.contains("scratch_snapshots"),
     "incomplete compiled evaluation scheduling contract");
    if(direct_periodic_eval){
     const uint64_t initial=plan.value("initial_optimizer_step",uint64_t(0));
     std::set<std::string> used_recordings;
     for(const auto&event:e.at("events")){
      const uint64_t update=event.at("after_local_updates");
      const bool ordered=update==0?compiled_evaluation_updates.empty()&&direct_initial_eval&&
       event.at("reason")=="start":update>prefix&&
       (compiled_evaluation_updates.empty()||update>compiled_evaluation_updates.back());
      need(ordered&&update<=steps&&event.at("event_id")==compiled_evaluation_updates.size()&&
       event.at("absolute_optimizer_step")==initial+update,
       "compiled evaluation changed its actual optimizer boundary");
      const auto&completed=update?schedule.at("cycle").at((update-prefix-1)%period).at("block").get_ref<const std::string&>():initial_evaluation_body;
      need(recording_for_body.count(completed)&&event.value("entry_body",body)==completed,
       "compiled evaluation changed its completed optimizer body");
      used_recordings.insert(completed);
      compiled_evaluation_updates.push_back(update);
     }
     need(!compiled_evaluation_updates.empty()&&compiled_evaluation_updates.back()==boundary&&
      used_recordings.size()==terminal_recordings.size(),
      "compiled evaluation omitted its final due boundary");
     for(const auto&recording:terminal_recordings){
      const bool at_start=recording.body==initial_evaluation_body;
      const auto&phases=schedule.at("cycle");
      auto completed=std::find_if(phases.begin(),phases.end(),[&](const J&row){return row.at("block")==recording.body;});
      need(at_start||completed!=phases.end(),"held-out recording needs a verified optimizer state owner");
      const J* live=at_start?nullptr:&completed->at("completion_keep_cells");
      const auto&owner=recording.declaration->at("optimizer_state_cell");
      need(owner==(at_start?boundaries.at("initial_optimizer_cell"):boundaries.at("terminal_optimizer_cells").at(recording.body))&&
       (!live||std::find(live->begin(),live->end(),owner)!=live->end()),"held-out recording changed the committed optimizer owner");
      std::set<uint64_t> labels;
      for(const auto&row:recording.declaration->at("scratch_snapshots")){
       const uint64_t label=row.at("cell"),bytes=row.at("bytes"),page=row.at("page_bytes");
       need((page==2048||page==4096)&&bytes>0&&bytes%page==0&&labels.insert(label).second&&label!=owner&&
        (!live||std::find(live->begin(),live->end(),label)!=live->end()),"invalid compiled evaluation scratch snapshot");
      }
     }
    }
   }
   if(plan.contains("checkpoint_schedule")){
    const bool plural=plan.contains("public_typed_optimizer_terminal_owners");
    const auto& exports=plan.at(plural?"public_typed_optimizer_terminal_owners":"public_optimizer_terminal_owners");
    const auto& owners=plan.at("direct_physical_boundaries").at("terminal_optimizer_cells");
    need(native_checkpoint_io!=nullptr&&exports.at("source_final_bindings_preserved")==true&&
     exports.at("contract")== (plural?"SOURCE_TYPED_FINAL_EXPORT_PARALLEL_PHI_OWNERS_BY_BLOCK_V1":
      "SOURCE_FINAL_EXPORT_PARALLEL_PHI_OWNER_BY_BLOCK_V1")&&owners.size()==bodies.size(),
     "Direct checkpoint requires the compiler's complete terminal state owners");
    auto check_terminal_owners=[&](const std::string& block,const J& keep){
     const auto& observed=owners.at(block);
     if(plural){
      J lanes=J::array();
      for(const auto& lane:exports.at("lanes"))lanes.push_back(lane.at("owners").at(block));
      need(lanes.size()>=2&&lanes==observed,"Direct checkpoint changed its compiled precision lanes");
      for(const auto& cell:lanes)
       need(std::find(keep.begin(),keep.end(),cell)!=keep.end(),"Direct checkpoint lane must survive CQ completion");
     }else{
      need(exports.at("owners")==owners&&std::find(keep.begin(),keep.end(),observed)!=keep.end(),
       "Direct checkpoint state must be its compiled terminal owner and survive CQ completion");
     }
    };
    check_terminal_owners("first",compiled.at("first_completion_keep_cells"));
    for(const auto* collection:{&schedule.at("startup"),&schedule.at("cycle")})
     for(const auto& body:*collection)
      check_terminal_owners(body.at("block").get<std::string>(),body.at("completion_keep_cells"));
   }
   for(const auto* collection:{&schedule.at("startup"),&schedule.at("cycle")})
    for(const auto&body:*collection){
     const auto name=body.at("block").get<std::string>();
     need(bodies.at(name)==geometry&&
      body.at("completion_keep_cells")==compiled.at("variant_completion_keep_cells").at(name),
      "compiled body geometry or completion owners differ");
    }
  }
  need(source_evolving_input!=frozen_lookup,"source input requires exactly one independently sealed producer contract");
  if(source_evolving_input){const auto&s=plan.at("source_evolving_module_input");
   need(s.at("contract")=="SOURCE_EVOLVING_MODULE_INPUT_V1"&&s.at("original_ID_conversion_and_module_math_preserved")==true&&
    s.at("generated_lookup_sources")==false&&s.at("HOST_lookup_or_cached_hidden_input")==false&&s.contains("validated_document")&&
    !plan.contains("experimental_shared_frozen_lookup_table"),"evolving module input cannot reuse frozen or cached hidden inputs");
   const auto&binding=s.at("binding");need(binding.at("sha256").get<std::string>().size()==64,"evolving source receipt pin missing");
   J document;{std::ifstream input(binding.at("path").get<std::string>());need(bool(input),"evolving source receipt absent");input>>document;}
   need(document==s.at("validated_document")&&document.at("contract")=="SOURCE_EVOLVING_MODULE_INPUT_V1"&&
    document.at("runtime_token_port")=="input_ids"&&document.at("input_dtype")=="torch.int64"&&
    document.at("HOST_lookup_or_activation_export")==false&&document.at("device_source_module_preserved")==true&&
    document.at("parameter_authority")=="SOLE_DENSE_PACKED_OPTIMIZER_STATE",
    "evolving source receipt differs from Python-verified identity or parameter authority");
   if(direct_placement){
    const auto&geometry=plan.at("geometry");
    const auto&shape=document.at("input_shape");
    need(shape.is_array()&&shape.size()==2&&shape.at(0)==geometry.at("B")&&shape.at(1)==geometry.at("S"),
     "compiled module input receipt changes physical batch or sequence");
   }
  }
  const bool checkpoint_io=plan.contains("checkpoint_schedule");
  if(checkpoint_io){
   const auto&s=plan.at("checkpoint_schedule");
   need(public_training&&native_checkpoint_io&&s.at("contract")=="NATIVE_COMPLETED_UPDATE_CHECKPOINT_IO_V1"&&
    s.at("source_state_bindings_unchanged")==true&&!s.at("events").empty(),"checkpoint I/O requires its prepared public callback contract");
   uint64_t previous=0;
   for(const auto&e:s.at("events")){
    const auto local=e.at("after_local_updates").get<uint64_t>();
    need(local>previous&&local<steps&&e.at("absolute_optimizer_step")==plan.value("initial_optimizer_step",uint64_t(0))+local&&
     e.at("absolute_micro_step").get<uint64_t>()>=e.at("absolute_optimizer_step").get<uint64_t>(),
     "checkpoint event absolute clock differs");
    if(plan.contains("public_typed_optimizer_terminal_owners"))native_typed_terminal::validate_checkpoint_event(plan,e);
    else need(plan.at("public_optimizer_terminal_owners").at("owners").at(e.at("body").get<std::string>())==e.at("state_label"),
     "checkpoint event source owner differs");previous=local;
   }
  }
  const bool clean_step_timing=plan.contains("experimental_clean_step_timing");
  need(!checkpoint_io||!clean_step_timing,"checkpoint I/O must not contaminate a clean performance benchmark");
  const bool detailed_profiling=!clean_step_timing&&(!public_training||plan.at("public_training_contract").value("profile_phases",false));
  const bool minimal_step_boundaries=clean_step_timing||(public_training&&!detailed_profiling);
  if(clean_step_timing){const auto&s=plan.at("experimental_clean_step_timing");
   need(s.at("contract")=="FOUR_WARMUP_TWENTY_MEASURED_DEVICE_BOUNDARIES_V1"&&s.at("warmup_steps")==4&&s.at("measured_steps")==20&&steps==24,
        "unqualified clean step timing contract");
  }
  uint64_t rms_target_disjoint_checks11889=0;
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
  uint64_t rms_symbolic_owner_checks=0;
#endif
  const bool rms_row_replicas11882=plan.contains("experimental_source_exact_RMS_row_replicas");
  const J rms_probe=plan.value("native_RMS_replica_source_transport_probe",J::object());
  const bool exact_rms_probe=public_training&&steps==5&&!rms_probe.empty()
   &&rms_probe.at("contract")=="DISCARDED_SOURCE_TRANSPORT_VERIFICATION_V1"
   &&rms_probe.at("steps")==steps
   &&rms_probe.at("source")==plan.at("source_compilation_capture");
  if(rms_row_replicas11882){const auto&s=plan.at("experimental_source_exact_RMS_row_replicas");
   const bool exact_direct_RMS_invocation=direct_rms_replica&&public_training&&
    !plan.contains("source")&&!plan.contains("source_compilation_capture")&&
    plan.at("experimental_owned_forward").at("training_steps")==steps;
   need(plan.at("original_numerical_payloads_modified")==true&&
    s.at("contract")=="SOURCE_LITERAL_ORDERED_RMSNORM_REDUCTION_WITH_INDEPENDENT_COLUMN_TAIL_PARTITIONS_V1"&&
    s.at("ordered_correlation_and_float_helpers_literal")==true&&
    s.at("disjoint_tail_ownership")==true&&
    s.at("actual_target_disjointness_required")==true&&s.at("target_input_ports").is_object()&&!s.at("target_input_ports").empty()&&
    s.at("original_CB_and_completion_protocol")==true&&
    s.at("no_alias_or_early_retirement_credit")==true&&
    s.at("numerical_and_physical_acceptance")=="PENDING;EXPERIMENTAL_ONLY"&&
    (steps==4||steps==24||exact_rms_probe||exact_direct_RMS_invocation),
    "unqualified experimental source-literal RMS tail partition");
  }
  const bool normalized_owned=plan.contains("experimental_exploratory_normalized_owned_binding");
  if(normalized_owned){const auto &n=plan.at("experimental_exploratory_normalized_owned_binding");
   need(n.at("contract")=="EXPLICIT_PERFORMANCE_ONLY_NORMALIZED_OWNED_V1"&&
    n.at("conservative_retention_upgrade_explicit")==true&&n.at("no_alias_or_early_retirement_credit")==true&&
    n.contains("source_native5_diagnostic")&&
    (n.contains("source_CPP5_diagnostic")||
     (n.value("source_reference_kind",std::string())=="CURRENT_NATIVE_CAPTURE"&&
      n.contains("source_reference_diagnostic")&&n.at("source_reference_diagnostic")==n.at("source_native5_diagnostic")))&&n.at("final_independent_accuracy_and_physical_acceptance")=="PENDING;NOT_ACCEPTED"&&
    plan.at("module_ABI_extension").at("kind")=="normalized_private_inputs"&&plan.at("module_ABI_extension").at("version")==1&&
    (plan.at("original_numerical_payloads_modified")==false||rms_row_replicas11882)&&plan.at("new_transport_payloads")==true&&
    plan.at("module_private_copy_normalization")==true&&plan.at("external_toLayout_APIs_and_retention_semantics_preserved")==true&&
    plan.at("normalization_word_map_sha256")=="b44c41edac24c39b0eb2897559e41280318429aaa1a99fa5727b20ae9e39ca68"&&
    (plan.at("no_physical_alias_or_readonly_credit")==true||
     (plan.at("no_physical_alias_or_readonly_credit")==false&&
      plan.contains("experimental_shared_frozen_lookup_table")&&
      plan.at("experimental_shared_frozen_lookup_table").at("contract")=="SOURCE_EXACT_READONLY_FROZEN_TILED_LOOKUP_V1"&&
      plan.at("experimental_shared_frozen_lookup_table").at("all_unknown_writes_remain_conservative")==true&&
      plan.at("experimental_shared_frozen_lookup_table").at("original_numerical_operations_unchanged")==true)),
     "unqualified owned private normalization");
  }
  std::set<uint64_t> guard_labels;
  if(normalized_owned||direct_normalized_owned)
   for(auto label:plan.at("incoming_BF16_guard_layout_labels"))guard_labels.insert(label.get<uint64_t>());
  need(!(normalized_owned||direct_normalized_owned)||!guard_labels.empty(),"missing preserved BF16 input-phase guards");uint64_t normalization_dtype_checks=0;
  const bool conservative_owned=direct_placement||normalized_owned||(plan.contains("experimental_conservative_owned_binding")&&
   plan.at("experimental_conservative_owned_binding").at("contract")=="SOURCE_BOUND_ORIGINAL_ALL_DEFINED_OWNERS_IN_OWNED_EXECUTION_V1"&&
   plan.at("experimental_conservative_owned_binding").at("original_all_defined_policy_preserved")==true&&
   plan.at("experimental_conservative_owned_binding").at("no_early_wrapper_retirement_or_alias_credit")==true);
  const bool native_scope_template=plan.at("schema")=="experimental_compact_native_device_template_scopes_v1";
  const bool variants=native_scope_template||plan.at("schema")=="experimental_compact_training_program_variants_v3";
  if(native_scope_template){
   const auto&s=plan.at("experimental_native_device_template_scopes");
   need(normalized_owned&&plan.contains("experimental_owned_forward")&&(frozen_lookup||source_evolving_input),
        "source scope translation requires the closed device-owned frozen-input path");
   need(s.at("contract")=="SOURCE_ALPHA_EQUIVALENT_HOST_SCOPES_TO_DEVICE_TEMPLATES_V1"&&
        s.at("original_source_reference_unmodified")==true&&
        s.at("source_step2_to5_graphs_identical_up_to_private_instance_IDs")==true&&
        s.at("within_step_private_Binary_instances_not_merged")==true&&
        s.at("all_actual_runtime_objects_owned_through_true_close")==true&&
        s.at("HOST_recurrent_execution_forbidden")==true&&
        s.at("finite4_or24_execution_only")==true&&
        !plan.value("runtime_MUST_reinstantiate_private_Binary_scopes_after_step2",false),
        "unqualified source scope to device-template contract");
   need(public_training||steps==4||steps==24,"source scope candidate requires evolving4 or24 updates");
   need(s.at("source_scope_rows").size()>0,"source scope ledger missing");
  }
  uint64_t native_scope_private_instances=0;
  // The compiler may select immutable, already qualified numerical programs.
  // It validates their exact Source-image correspondence before launch; keep
  // the selected image/metadata bindings explicit at this runtime ABI boundary.
  bool qualified_kernel_variants=false;
  if(plan.contains("qualified_kernel_variants")){
   const auto& records=plan.at("qualified_kernel_variants");
   need(records.is_array()&&!records.empty(),"empty qualified kernel selection");
   std::set<uint64_t> identities;
   for(const auto& record:records){
    const auto id=record.at("binary_id").get<uint64_t>();
    need(identities.insert(id).second&&record.at("contract")=="EXACT_SOURCE_IMAGE_TO_ACCEPTED_NUMERICALLY_EQUIVALENT_NATIVE_PROGRAM_V1"&&
      record.at("source_image").at("binary_id")==id&&record.at("source_image").at("sha256").get<std::string>().size()==64&&
      record.at("resource_manifest").at("sha256").get<std::string>().size()==64,"invalid qualified kernel selection contract");
    const auto& modules=plan.at("modules");
    const auto found=std::find_if(modules.begin(),modules.end(),[&](const J& module){return module.at("image").at("binary_id")==id;});
    need(found!=modules.end()&&found->at("image").at("path")==record.at("selected_image").at("path")&&
      found->at("image").at("sha256")==record.at("selected_image").at("sha256")&&
      found->at("metadata")==record.at("selected_metadata"),"qualified kernel selection/module mismatch");
   }
   qualified_kernel_variants=true;
  }
  need(!plan.contains("direct_original_static_tile_initialization")||direct_static_tile,
       "unqualified Direct static tile initialization");
  bool source_verified_packed_window=false;
  if(plan.contains("original_packed_window_transport")){
   const auto& proof=plan.at("original_packed_window_transport");
   need(conservative_owned&&plan.contains("original_optimization_composition")&&
     plan.at("numerical_images_modified")==true&&plan.at("experimental_layout_transport")==true&&
     (plan.at("layout_transport_contract")=="ALIGNED_ROW_MAJOR_WINDOW_BEFORE_EXISTING_TTNN_TILIZE;ALL_NUMERICAL_OPS_UNCHANGED"||
      (direct_ordinal_compiler&&plan.at("layout_transport_contract")=="ALIGNED_ROW_MAJOR_WINDOW_AND_EXACT_SHARED_BACKWARD_VALUES_V1"))&&
     proof.at("contract")=="SOURCE_VERIFIED_ALIGNED_PACKED_WINDOW_TRANSPORT_V1"&&
     proof.at("modules").is_array()&&!proof.at("modules").empty(),
     "unverified compiler packed-window transport");
   std::map<uint64_t,std::string> module_hashes;
   for(const auto& module:plan.at("modules")){
    const auto& image=module.at("image");
    need(module_hashes.emplace(image.at("binary_id").get<uint64_t>(),
      image.at("sha256").get<std::string>()).second,"duplicate packed-window binary instance");
   }
   std::set<uint64_t> identities;
   for(const auto& row:proof.at("modules")){
    const auto id=row.at("binary_id").get<uint64_t>();
    const auto selected=module_hashes.find(id);
    need(identities.insert(id).second&&native_typed_terminal::sha(row.at("source_sha256"))&&
      native_typed_terminal::sha(row.at("selected_sha256"))&&row.at("source_sha256")!=row.at("selected_sha256")&&
      selected!=module_hashes.end()&&selected->second==row.at("selected_sha256").get<std::string>(),
      "compiler packed-window proof differs from the selected module");
   }
   source_verified_packed_window=true;
  }
  need((variants||plan.at("schema")=="experimental_compact_training_program_v2")&&plan.at("trace_replay")==false
   &&(normalized_owned||direct_static_tile||direct_normalized_owned||qualified_kernel_variants||
      direct_ordinal_compiler||direct_original_output_tiles||
      source_verified_packed_window||direct_rms_replica||plan.at("numerical_images_modified")==false||
      (plan.value("experimental_attention_output_rows",false)&&
       plan.value("attention_output_rows_contract",std::string{})=="RECTANGULAR_COMPLETE_OUTPUT_ROWS_UNCHANGED_ORDER_V1")||
      (conservative_owned&&plan.value("experimental_layout_transport",false)&&
       plan.at("layout_transport_contract")=="ALIGNED_ROW_MAJOR_WINDOW_BEFORE_EXISTING_TTNN_TILIZE;ALL_NUMERICAL_OPS_UNCHANGED"&&
       plan.at("experimental_conservative_owned_binding").value("original_numerical_images_literal_and_independently_qualified",false)&&
       plan.at("experimental_conservative_owned_binding").contains("source_CPP_STRICT5_qualification")&&
       plan.at("experimental_conservative_owned_binding").contains("source_CPP_physical_qualification"))||
      (conservative_owned&&plan.value("experimental_layout_transport",false)&&
       plan.at("layout_transport_contract")=="ALIGNED_ROW_MAJOR_WINDOW_AND_EXACT_SHARED_BACKWARD_VALUES_V1"&&
       plan.at("experimental_shared_backward_reuse").at("exact_existing_value_and_generation")==true&&
       plan.at("experimental_shared_backward_reuse").at("no_new_allocator_alias_readonly_or_completion_permission")==true))
   &&plan.at("all_submit_inputs_MAY_READ_WRITE")==true,"unqualified compact schema/effects");
  const char* packed_owner_key = "direct_packed_optimizer_nonalias";
  const bool packed_owner_check = plan.contains(packed_owner_key);
  const auto& composition = plan.value("direct_original_attention_composition", J::object());
  need(composition.contains(packed_owner_key) == packed_owner_check, "missing sealed packed optimizer address checks");
  struct PackedRecord {
   size_t event, source_port, destination_port;
   uint64_t binary, program;
   std::set<size_t> producers;
   std::map<size_t,recurrent_device_phase::Physical> observed;
   std::optional<recurrent_device_phase::Physical> source;
   bool checked = false;
   const void* physical_device = nullptr;
   bool separate_reader_source = false;
  };
  std::map<std::string,PackedRecord> packed_records;
  J packed_address_checks = J::array();
  if (packed_owner_check) {
   const auto& proof = plan.at(packed_owner_key);
   need(direct_placement && source_verified_packed_window &&
        (composition.at("contract") == "DIRECT_ORIGINAL_PHASED_PACKED_WINDOW_V1" || direct_ordinal_compiler) &&
        composition.at(packed_owner_key) == proof &&
        proof.at("contract") == "DIRECT_PACKED_OPTIMIZER_PHYSICAL_NONALIAS_V1",
        "unbound packed optimizer physical proof");
   const auto& bodies = proof.at("bodies");
   const auto& owners = plan.at("direct_physical_boundaries");
   const auto& terminals = owners.at("terminal_optimizer_cells");
   const auto& destinations = owners.at("optimizer_destination_cells");
   need(bodies.is_object() && !bodies.empty() && bodies.size() == terminals.size() &&
        destinations.size() == terminals.size(), "incomplete packed optimizer body list");
   std::map<uint64_t,const J*> images;
   for (const auto& m : plan.at("modules"))
    need(images.emplace(m.at("image").at("binary_id").get<uint64_t>(), &m).second,
         "duplicate packed optimizer image instance");
   for (const auto& [block, row] : bodies.items()) {
    const auto& instructions = plan.at("blocks").at(block);
    const auto binary = native_typed_terminal::integer(row.at("binary_id"));
    const auto program = native_typed_terminal::integer(row.at("program"));
    const auto event = native_typed_terminal::integer(row.at("event"));
    const auto src = native_typed_terminal::integer(row.at("source_port"));
    const auto dst = native_typed_terminal::integer(row.at("destination_port"));
    const auto source = native_typed_terminal::integer(row.at("source_cell"));
    const auto destination = native_typed_terminal::integer(row.at("destination_cell"));
    const auto protected_source = row.contains("protected_source_cell")
        ? native_typed_terminal::integer(row.at("protected_source_cell")) : source;
    need(protected_source != destination, "packed reader source is the mutable AdamW destination");
    const auto& op = instructions.at(event);
    const auto& module = *images.at(binary);
    need(src != dst && source != destination && destinations.at(block) == destination &&
         op.at("kind") == "submit" && op.at("binary_id") == binary && op.at("program") == program &&
         op.at("inputs").at(src) == source && op.at("inputs").at(dst) == destination &&
         op.at("outputs") == J::array({terminals.at(block)}) &&
         native_typed_terminal::sha(row.at("image_sha256")) && row.at("image_sha256") == module.at("image").at("sha256") &&
         native_typed_terminal::sha(row.at("metadata_sha256")) && row.at("metadata_sha256") == module.at("metadata").at("sha256"),
         "packed optimizer image, descriptor, terminal, or physical input binding changed");
    PackedRecord rbody{event, src, dst, binary, program, {}, {}, {}, false};
    rbody.separate_reader_source = protected_source != source;
    std::set<uint64_t> outputs;
    const auto& protected_rows = row.at("protected");
    need(protected_rows.is_array() && !protected_rows.empty(), "empty protected packed optimizer wrapper list");
    for (const auto& wrapper : protected_rows) {
     const auto i = native_typed_terminal::integer(wrapper.at("event"));
     const auto cell = native_typed_terminal::integer(wrapper.at("cell"));
     const auto& convert = instructions.at(i);
     need(i < event && cell != source && cell != protected_source && cell != destination && convert.at("kind") == "toLayout" &&
          convert.at("retain_option") == 1 && convert.at("inputs") == J::array({protected_source}) &&
          convert.at("outputs") == J::array({cell}) && outputs.insert(cell).second && rbody.producers.insert(i).second,
          "packed optimizer wrapper is not its original retained layout conversion");
    }
    need(packed_records.emplace(block, std::move(rbody)).second, "duplicate packed optimizer body");
   }
  }
  std::unique_ptr<Run,Drain> owner(new Run);auto &r=*owner;NativePassiveAllocatorRoleScope passive_allocator_roles{observer_token};auto stats=r.host;
  std::map<uint64_t,size_t> slot;for(auto id:plan.at("cell_labels"))need(slot.emplace(id,slot.size()).second,"duplicate logical cell label");
  r.cells.resize(slot.size());
  {
   native_binary_images::Snapshots snapshots;
   if(direct_placement){
    for(const auto& row:plan.at("modules"))
     snapshots.stage(row.at("image").at("path").get<std::string>());
    snapshots.seal();
   }
   for(auto &row:plan.at("modules")){
    const auto &image=row.at("image");
    const auto path=image.at("path").get<std::string>();
    auto b=direct_placement?snapshots.load(path):Binary::loadFromPath(path.c_str());check_binary(b);
    need(r.binaries.emplace(image.at("binary_id"),std::move(b)).second,"duplicate Binary instance");
   }
   if(direct_placement)std::cerr<<"NATIVE_DIRECT_BINARY_SNAPSHOTS "<<J{
    {"immutable_payloads",snapshots.size()},{"stored_bytes",snapshots.bytes()},
    {"independent_binary_instances",r.binaries.size()}}.dump()<<"\n";
  }

  struct LiteralReplay {
   size_t producer,read,source;
   std::vector<size_t> targets;
   uint64_t parent,binary;
  };
  std::map<std::string,std::map<size_t,LiteralReplay>> literal_producers;
  std::map<std::string,std::multimap<size_t,size_t>> literal_consumers;
  size_t literal_recorded=0,literal_prepared=0,literal_count=0;
  if(plan.contains("deferred_activation_replay")){
#if !defined(TT_FINETUNE_SDK_PREFLIGHT) && !defined(TT_FINETUNE_BIND_RECORDING)
   throw std::runtime_error("Activation replay requires an approved SDK placement");
#else
   const auto& policy=plan.at("deferred_activation_replay");
   need(direct_placement&&policy.at("contract")=="LITERAL_TTNN_EXPORTED_ACTIVATION_REPLAY_V1"&&
    plan.at("device_schedule").at("mode")=="full_step_resident"&&
    !plan.contains("evaluation_schedule")&&!plan.contains("checkpoint_schedule")&&
    !plan.contains("first_gradient_observation")&&policy.at("blocks").size()==2,"activation replay ownership scope changed");
   native_binary_images::Snapshots slices;
   uint64_t next_replay_id=1;
   std::set<uint64_t> prefix_ids;
   if(plan.contains("experimental_device_prefix_initializers"))
    for(const auto& row:plan.at("experimental_device_prefix_initializers").at("modules"))
     prefix_ids.insert(row.at("binary_id").get<uint64_t>());
   for(const auto& row:policy.at("images"))slices.stage(row.at("path").get<std::string>());
   slices.seal();
   for(const auto& [name,rows]:policy.at("blocks").items()){
    const auto& block_json=plan.at("blocks").at(name);
    for(const auto& row:rows){
     const auto parent=row.at("original").get<uint64_t>();
     const auto& image=policy.at("images").at(row.at("parent").get<std::string>());
     const auto& scope=image.at("scope");
     while(next_replay_id<UINT64_MAX&&(r.binaries.count(next_replay_id)||prefix_ids.count(next_replay_id)))
      ++next_replay_id;
     need(next_replay_id<UINT64_MAX,"no independent activation binary id");
     const auto number=next_replay_id++;
     ++literal_count;
     LiteralReplay item{row.at("producer"),row.at("replay_before"),slot.at(row.at("source").get<uint64_t>()),{},parent,number};
     const auto& producer=block_json.at(item.producer);
     need(item.producer<item.read&&item.read<block_json.size()&&producer.at("binary_id")==parent&&producer.at("program")==0&&
          producer.at("outputs").at(scope.at("retained").get<size_t>())==row.at("source"),"activation replay producer changed");
     auto replay=slices.load(image.at("path").get<std::string>());
     check_binary(replay);
     auto inputs=J::parse(replay.getProgramInputsAsJson(0));
     auto outputs=J::parse(replay.getProgramOutputsAsJson(0));
     auto prior=J::parse(r.binaries.at(parent).getProgramOutputsAsJson(0));
     const auto& original=r.binaries.at(parent);
     need(original.getNumPrograms()==replay.getNumPrograms(),"literal replay private program count changed");
     for(uint32_t q=1;q<replay.getNumPrograms();++q){
      need(replay.isProgramPrivate(q)&&original.isProgramPrivate(q)&&
       original.getProgramInputsAsJson(q)==replay.getProgramInputsAsJson(q)&&
       original.getProgramOutputsAsJson(q)==replay.getProgramOutputsAsJson(q)&&
       original.getProgramOpsAsJson(q)==replay.getProgramOpsAsJson(q),"literal replay constant changed");
     }
     auto operations=J::parse(original.getProgramOpsAsJson(0));
     auto restricted=J::parse(replay.getProgramOpsAsJson(0));
     need(restricted.size()==scope.at("indices").size(),"literal replay operation count changed");
     for(size_t j=0;j<restricted.size();++j)
      need(restricted.at(j)==operations.at(scope.at("indices").at(j).get<size_t>()),"replay operation remapped");
     need(inputs.size()==1&&inputs.at(0)==prior.at(scope.at("retained").get<size_t>())&&
          outputs.size()==row.at("outputs").size()&&!outputs.empty(),"activation replay ABI mismatch");
     for(size_t i=0;i<outputs.size();++i){
      const auto output=scope.at("outputs").at(i).get<size_t>();
      need(outputs.at(i)==prior.at(output)&&producer.at("outputs").at(output)==row.at("outputs").at(i),
           "activation replay output changed");
      item.targets.push_back(slot.at(row.at("outputs").at(i).get<uint64_t>()));
     }
     need(r.binaries.emplace(number,std::move(replay)).second&&
      literal_producers[name].emplace(item.producer,item).second,"duplicate activation replay");
     literal_consumers[name].emplace(item.read,item.producer);
    }
   }
   need(literal_count>0,"empty activation replay");
#endif
  }
  const auto &scalar=plan.at("scalar_module").at("definition");const auto &variant=scalar.at("reusable_variant");
  const bool optimizer_inputs_in_body=plan.at("scalar_module").value("contract",std::string())=="NO_EXTERNAL_OPTIMIZER_SCALARS_V1";
  if(optimizer_inputs_in_body)need(plan.contains("optimizer_data_inputs")&&
   plan.at("scalar_module").at("archived_component_purpose")=="PRIVATE_COMPLETION_ANCHOR_LAYOUT_ONLY"&&
   plan.at("scalar_module").at("identical_full_executed_image_present_in_current_source")==false,
   "source-typed optimizer data lacks its explicit independent anchor contract");
  const uint64_t scalar_id=std::numeric_limits<uint64_t>::max();
  auto sb=Binary::loadFromPath(variant.at("binary").at("path").get<std::string>().c_str());check_binary(sb);
  need(r.binaries.emplace(scalar_id,std::move(sb)).second,"scalar Binary collision");
  if(native_scope_template||direct_normalized_owned){
   std::set<decltype(r.binaries.begin()->second.id())> identities;
   std::set<const void*> handles,caches;
   for(auto&[id,binary]:r.binaries){
    need(identities.insert(binary.id()).second&&handles.insert(binary.handle.get()).second&&
         caches.insert(binary.getProgramDescCache().get()).second,
         "ACTUAL_RUNTIME_SHARED_BINARY_OR_PRIVATE_CACHE_WITHIN_PREPARED_SOURCE_SCHEDULE");
    ++native_scope_private_instances;
   }
   if(native_scope_template)
    for(const auto&role:plan.at("experimental_native_device_template_scopes").at("source_scope_rows"))
     need(r.binaries.count(role.at("binary_id").get<uint64_t>())==1,"source scope role not independently instantiated");
  }
  std::map<std::pair<uint64_t,uint32_t>,std::vector<bool>> output_spaces;
  auto outputs_for=[&](uint64_t id,uint32_t program)->const std::vector<bool>&{
   auto key=std::make_pair(id,program);
   if(!output_spaces.count(key)){
    auto refs=J::parse(r.binaries.at(id).getProgramOutputsAsJson(program));std::vector<bool> spaces;
    for(auto &ref:refs){auto storage=ref.at("desc").at("layout").at("memory_desc").at("storage_type");
     need(storage=="Device"||storage=="Host","unsupported output storage");spaces.push_back(storage=="Device");}
    output_spaces.emplace(key,std::move(spaces));
   }return output_spaces.at(key);
  };
  std::map<uint64_t,bool> layout_spaces;std::set<const Layout*> tiled_source_layouts10181;std::map<uint64_t,int> lookup_layout_kinds;
  std::set<const Layout*> interleaved_row_major_source_layouts;
  size_t input_descriptor_decodes=0;
  {
  // A program's input descriptors are immutable. Decode once for all its
  // ports and keep layout objects and allocation owners scoped as before.
  std::map<std::pair<uint64_t,uint32_t>,J> input_descriptors;
  std::map<std::tuple<uint64_t,uint32_t,uint32_t>,Layout> cached_layouts;
  for(auto &row:plan.at("layouts")){
   uint64_t id=row.at("binary_id"),label=row.at("label");uint32_t program=row.at("program"),port=row.at("port");
   auto key=std::make_tuple(id,program,port);
   if(!cached_layouts.count(key))cached_layouts.emplace(key,getLayout(r.binaries.at(id),program,port));
   need(r.layouts.emplace(label,cached_layouts.at(key)).second,"duplicate layout label");
   const auto input_key=std::make_pair(id,program);
   auto inputs=input_descriptors.find(input_key);
   if(inputs==input_descriptors.end()){
    inputs=input_descriptors.emplace(input_key,J::parse(r.binaries.at(id).getProgramInputsAsJson(program))).first;
    ++input_descriptor_decodes;
   }
   const auto& memory=inputs->second.at(port).at("desc").at("layout").at("memory_desc");
   const auto& storage=memory.at("storage_type");
   const auto& tile=memory.at("tile_shape");
   need(storage=="Device"||storage=="Host","unsupported input storage");layout_spaces[label]=storage=="Device";
   if(storage=="Device"&&tile==J{{"x",32},{"y",32}})tiled_source_layouts10181.insert(&r.layouts.at(label));
   if(storage=="Device"&&tile==J{{"x",1},{"y",1}}&&memory.at("data_type")=="BFloat16"&&
      memory.value("memory_config",J()).is_object()){
    const auto& config=memory.at("memory_config");
    if(config.value("tensor_memory_layout","")=="Interleaved"&&config.value("buffer_type","")=="DRAM")
     interleaved_row_major_source_layouts.insert(&r.layouts.at(label));
   }
   lookup_layout_kinds[label]=tile==J{{"x",1},{"y",1}}?1:tile==J{{"x",32},{"y",32}}?2:0;
  }
  }
  if(direct_placement)preparation_clocks["runtime_input_layouts_bound"]=ns();
  std::vector<Spec> ports;std::map<std::string,int>role_index;
  for(auto &p:plan.at("ports")){ports.push_back(spec(p));need(role_index.emplace(ports.back().role,ports.size()-1).second,"duplicate HOST role");}
  need(!ports.empty(),"empty HOST port plan");
  const bool terminal_evaluation=plan.contains("terminal_evaluation");
  const bool event_evaluation=plan.contains("evaluation_schedule");
  need(!(terminal_evaluation&&event_evaluation),"two evaluation contracts cannot own the same schedule");
  std::vector<std::vector<Spec>> evaluation_ports;
  std::vector<std::map<std::string,int>> evaluation_role_maps;
  std::map<std::string,int> prepared_role_index=role_index;
  std::map<std::string,size_t> evaluation_site_index;
  std::map<uint64_t,size_t> evaluation_frame_index;
  std::vector<size_t> evaluation_site_frames;
  size_t total_role_count=ports.size();
  if(terminal_evaluation){
   const auto& e=plan.at("terminal_evaluation");
   need(public_training&&(e.at("contract")=="SOURCE_TERMINAL_FORWARD_ONLY_EVALUATION_V1"||direct_terminal_eval)&&
    e.at("optimizer_updates")==0&&(direct_periodic_eval||e.at("after_optimizer_steps")==steps)&&
    (direct_terminal_eval||e.at("final_generation_bindings_are_full_source_tail_frontier")==true)&&
    !e.at("frames").empty(),"terminal inference requires its separately bound source schedule");
   for(const auto& frame:e.at("frames")){
    std::vector<Spec> actual;std::map<std::string,int> roles;
    for(const auto& p:frame.at("ports")){
     actual.push_back(spec(p));need(total_role_count<INT_MAX&&
      roles.emplace(actual.back().role,int(total_role_count++)).second,"duplicate or oversized evaluation input role");
    }
    need(roles.count("input_ids")&&roles.count("labels")&&roles.count("attention_mask")&&
     (!frozen_lookup||roles.count("token_lookup_rows")),"terminal evaluation lacks its explicit input owners");
    evaluation_ports.push_back(std::move(actual));evaluation_role_maps.push_back(std::move(roles));
   }
  }
  if(event_evaluation){
   const auto&e=plan.at("evaluation_schedule");
   need(public_training&&e.at("contract")=="SOURCE_ORDERED_READ_ONLY_EVALUATION_EVENTS_V2"&&
    e.at("optimizer_updates")==0&&e.at("training_RNG_advances")==0&&
    e.value("runtime_optimizer_steps",e.at("source_training_steps").get<uint64_t>())==steps&&e.at("finite_prestaged_input_scope")==true&&
    e.at("source_instruction_order_preserved")==true,
    "evaluation events require their independently clocked finite Source schedule");
   const auto&first_event=e.at("events").empty()?e.at("source_events").at(0):e.at("events").at(0);
   for(const auto&frame:first_event.at("frames")){
    const size_t index=evaluation_ports.size();
    need(evaluation_frame_index.emplace(frame.at("frame"),index).second,"duplicate held-out frame identity");
    std::vector<Spec>actual;std::map<std::string,int>roles;
    for(const auto&p:frame.at("ports")){
     actual.push_back(spec(p));const auto&s=actual.back();const std::string scoped=p.at("scoped_role");
     need(total_role_count<INT_MAX&&roles.emplace(s.role,int(total_role_count)).second&&
      prepared_role_index.emplace(scoped,int(total_role_count++)).second,"evaluation role aliases another input owner");
    }
    need(roles.count("input_ids")&&roles.count("labels")&&roles.count("attention_mask")&&(!frozen_lookup||roles.count("token_lookup_rows")),
     "evaluation frame lacks its original typed input owners");
    evaluation_ports.push_back(std::move(actual));evaluation_role_maps.push_back(std::move(roles));
   }
   for(size_t index=0;index<e.at("sites").size();++index){
    const auto&site=e.at("sites").at(index);const std::string name=site.at("site");
    need(evaluation_site_index.emplace(name,index).second,"duplicate numerical evaluation site");
    const size_t frame=evaluation_frame_index.at(site.at("frame"));evaluation_site_frames.push_back(frame);
    const auto&reference=first_event.at("frames").at(frame);
    need(site.at("geometry")==reference.at("geometry")&&site.at("ports")==reference.at("ports"),
     "evaluation site differs from its exact frame ABI");
   }
   for(size_t event=0;event<e.at("events").size();++event){const auto&row=e.at("events").at(event);
    need(row.at("event_id")==event&&row.at("frames").size()==evaluation_ports.size(),"evaluation events omitted/reordered frames");
    for(size_t frame=0;frame<evaluation_ports.size();++frame)
     need(row.at("frames").at(frame).at("frame")==first_event.at("frames").at(frame).at("frame")&&
      row.at("frames").at(frame).at("ports")==first_event.at("frames").at(frame).at("ports")&&
      row.at("frames").at(frame).at("geometry")==first_event.at("frames").at(frame).at("geometry"),
      "evaluation event input geometry changed outside its compiled Source contract");
   }
  }
  std::vector<ModularHostPort001> expected_ports(ports.size());uint64_t expected_frame_bytes=0;
  for(size_t i=0;i<ports.size();++i){const auto &s=ports[i];auto &e=expected_ports[i];
   need(!s.role.empty()&&s.role.size()<sizeof(e.role)&&s.shape.size()<=8&&s.stride.size()==s.shape.size(),"HOST plan descriptor geometry");
   std::memcpy(e.role,s.role.c_str(),s.role.size()+1);e.bytes=s.bytes;e.itemsize=s.item;e.data_type_enum=s.type;e.rank=s.shape.size();
   for(size_t d=0;d<s.shape.size();++d){e.shape[d]=s.shape[d];e.stride[d]=s.stride[d];}
   expected_frame_bytes=modular_host_238::add(expected_frame_bytes,s.bytes);
  }
  std::map<uint64_t,Layout> prefix_layouts3080;
  std::set<uint64_t> source_prefix_modules;
  const auto prefix_contract=plan.contains("experimental_device_prefix_initializers")?
   plan.at("experimental_device_prefix_initializers").at("contract").get<std::string>():std::string{};
  const bool mixed_prefix=prefix_contract=="EXACT_TYPED_WORKSPACE_AND_DYNAMIC_SOURCE_PREFIX_V1";
  const bool dynamic_source_prefix12620=prefix_contract=="EXACT_SOURCE_DEFINED_DYNAMIC_PREFIX_DEVICE_INITIALIZATION_V3";
  const uint32_t prefix_cols12620=(dynamic_source_prefix12620||mixed_prefix)?256:32;
  if(plan.contains("experimental_device_prefix_initializers")){
   const auto &policy=plan.at("experimental_device_prefix_initializers");
   need((prefix_contract=="EXACT_DIRECT_FIRST_USE_TAGGED_ZERO_TAIL_NATIVE_PAD_V1"||prefix_contract=="EXACT_SOURCE_DEFINED_PREFIX_DEVICE_INITIALIZATION_V2"||dynamic_source_prefix12620||mixed_prefix)&&
        policy.at("original_retirement_completion_and_training_math_unchanged")==true,"prefix initializer contract");
   for(const auto &m:policy.at("modules")){
    const uint64_t id=m.at("binary_id");need(id&&id!=scalar_id,"prefix binary reserved id");
    auto b=Binary::loadFromPath(m.at("image").at("path").get<std::string>().c_str());check_binary(b);
    if(mixed_prefix){
     const auto role=m.at("role").get<std::string>();
     const bool source=role=="dynamic_source";
     need(source||role=="compiler_workspace","invalid original prefix module role");
     const auto inputs=J::parse(b.getProgramInputsAsJson(0));
     const auto outputs=J::parse(b.getProgramOutputsAsJson(0));
     need(inputs.size()==1&&outputs.size()==1,"mixed prefix requires one input and one output");
     const auto& target=outputs.at(0).at("desc");
     auto expected=target;
     expected["shape"]=expected["local_shape"]=J::array({32,source?256:32});
     need(inputs.at(0).at("desc")==expected&&target.at("shape")==m.at("shape"),
          "mixed prefix must preserve the original typed input and output descriptors");
     if(source)source_prefix_modules.insert(id);
    }
    need(r.binaries.emplace(id,b).second,"duplicate prefix Binary id");
    prefix_layouts3080.emplace(id,getLayout(r.binaries.at(id),0,0));
   }
   if(mixed_prefix)need(!source_prefix_modules.empty()&&source_prefix_modules.size()<prefix_layouts3080.size(),
                       "mixed prefix requires both original module roles");
  }
  auto prepare=[&](const J &events,const std::map<std::string,int>* alternate_roles=nullptr,
                    bool startup_body=false){
   std::vector<Instruction> result;result.reserve(events.size());
   for(auto &e:events){
    Instruction op;op.source_call=e.value("source_call",UINT64_MAX);std::string kind=e.at("kind");
    if(e.contains("evaluation")){
     need(event_evaluation,"instruction has no source evaluation authority");const auto&t=e.at("evaluation");
     op.evaluation_site=int(evaluation_site_index.at(t.at("site")));
     op.evaluation_first=t.at("first_instruction");op.evaluation_observation=t.at("observation");op.evaluation_last_frame=t.at("last_frame");
    }
    for(auto id:e.at("inputs"))op.inputs.push_back(slot.at(id));for(auto id:e.at("outputs"))op.outputs.push_back(slot.at(id));
    if(kind=="create_owned_host"||kind=="create_borrowed_host"){
     op.kind=kind=="create_owned_host"?Kind::Owned:Kind::Borrowed;op.factory=spec(e);op.device_outputs={false};
     need(op.outputs.size()==1&&op.inputs.empty(),"creator arity");
     if(e.contains("dynamic_role"))op.role=(alternate_roles?*alternate_roles:prepared_role_index).at(e.at("dynamic_role"));else op.initializer=e.at("initializer");
    }else if(kind=="toLayout"){
     op.kind=Kind::Convert;const uint64_t label=e.at("layout");op.require_incoming_BF16=guard_labels.count(label)>0;op.layout=&r.layouts.at(label);op.retain=e.at("retain_option");
     op.lookup_layout=lookup_layout_kinds.at(label);op.device_outputs={layout_spaces.at(label)};need(op.inputs.size()==1&&op.outputs.size()==1,"conversion arity");
     if(e.contains("experimental_device_prefix_initializer")){
      const auto &p=e.at("experimental_device_prefix_initializer");
      op.prefix_binary3080=p.at("binary_id");op.factory=spec(p.at("factory"));op.initializer=p.at("initializer");
      need(prefix_layouts3080.count(op.prefix_binary3080)&&op.device_outputs.at(0)&&op.retain==1,"unqualified prefix conversion layout/retain");
      const auto &j=plan.at("initializers").at(op.initializer);
      op.dynamic_prefix=dynamic_source_prefix12620||source_prefix_modules.count(op.prefix_binary3080)>0;
      const bool source_dense12606=op.dynamic_prefix||prefix_contract=="EXACT_SOURCE_DEFINED_PREFIX_DEVICE_INITIALIZATION_V2";
      if(source_dense12606){
       const bool direct_startup=direct_placement&&startup_body&&op.dynamic_prefix&&
        plan.contains("direct_original_attention_composition")&&
        plan.at("direct_original_attention_composition").at("contract")=="DIRECT_ORIGINAL_RESIDENT_ATTENTION_COMPOSITION_V1"&&
        qualified_recurrent_prefix_2803(j)&&j.at("kind")=="original_literal_prefix_zero_tail_v1"&&
        j.at("source_protocol")=="STREAMED_DESTINATION_IDENTITY_TAG_V1"&&
        j.at("literal_prefix_bytes")==64;
       const bool generated=j.at("kind")=="source_defined_dense_identity_v1"||
        (op.dynamic_prefix&&(j.at("kind")=="source_defined_streamed_identity_v1"||
          j.at("kind")=="source_defined_periodic_streamed_identity_v1"));
       need((direct_startup||generated)&&j.at("bytes")==op.factory.bytes&&
        j.at("data_type_enum")==op.factory.type&&j.at("itemsize")==op.factory.item,"source dense prefix provenance/type");
       need(op.factory.shape.size()>=2&&op.factory.shape.size()<=4&&op.factory.shape.back()>=32,"source prefix rank/columns");
       uint64_t count=1,stride=1;for(size_t at=op.factory.shape.size();at>0;--at){const auto d=at-1;need(op.factory.shape[d]>0&&count<=UINT64_MAX/op.factory.shape[d]&&op.factory.stride[d]==int64_t(stride),"source prefix contiguous geometry");count*=op.factory.shape[d];stride=count;}
       need(count<=UINT64_MAX/op.factory.item&&count*op.factory.item==op.factory.bytes,"source prefix logical extent");
      }else{
       if(mixed_prefix)need(compiler_zero_workspace3237(j),"mixed workspace prefix requires its original zero allocation");
       need(qualified_recurrent_prefix_2803(j)&&(j.at("source_protocol")=="STREAMED_DESTINATION_IDENTITY_TAG_V1"||compiler_zero_workspace3237(j))&&
            j.at("literal_prefix_bytes")==64&&j.at("bytes")==op.factory.bytes,"prefix recipe mismatch");
       need(op.factory.shape.size()==2&&op.factory.shape[0]>=32&&op.factory.shape[1]>=32&&
            op.factory.shape[0]%32==0&&op.factory.shape[1]%32==0,"prefix physical geometry");
      }
      need((op.factory.type==2&&op.factory.item==2)||(op.factory.type==0&&op.factory.item==4),"prefix physical type");
     }
    }else if(kind=="submit"){
     op.kind=Kind::Submit;op.binary=e.at("binary_id");op.program=e.at("program");op.device_outputs=outputs_for(op.binary,op.program);
    }else if(kind=="to_host"){
     op.kind=Kind::Read;op.untilize=e.at("untilize");op.blocking=e.at("blocking");need(op.blocking&&op.inputs.size()==1,"readback contract");
     for(auto &p:e.at("readbacks"))op.reads.push_back(spec(p));op.device_outputs.assign(op.reads.size(),false);
    }else throw std::runtime_error("unprepared opcode");
    need(op.device_outputs.size()==op.outputs.size(),"prepared output arity");result.push_back(std::move(op));
   }return result;
  };
  auto init=prepare(plan.at("blocks").at("initialization"));auto first=prepare(plan.at("blocks").at("first"),nullptr,true);
  const auto recurrent_name=direct_placement?plan.at("variant_schedule").at("cycle").at(0).at("block").get<std::string>():"body";
  auto body=prepare(plan.at("blocks").at(recurrent_name));auto tail=prepare(plan.at("blocks").at("finalization"));
  std::vector<Instruction> initial_evaluation_code;
  if(event_evaluation&&plan.at("blocks").contains("initial_evaluation"))
   initial_evaluation_code=prepare(plan.at("blocks").at("initial_evaluation"));
  std::vector<std::vector<Instruction>> evaluation_code;
  std::vector<const J*> terminal_frames;
  const size_t terminal_frames_per_event=terminal_evaluation?evaluation_ports.size():0;
  if(terminal_evaluation){
   const auto&primary=terminal_recordings.at(0).declaration->at("frames");
   std::set<std::string> blocks;
   for(const auto&recording:terminal_recordings){
    const auto&frames=recording.declaration->at("frames");
    need(frames.size()==terminal_frames_per_event,"held-out recording changed the frame count");
    for(size_t index=0;index<frames.size();++index){
     const auto&frame=frames.at(index);const auto&first_frame=primary.at(index);
     const auto block=frame.at("block").get<std::string>();
     need(blocks.insert(block).second&&frame.at("frame")==first_frame.at("frame")&&
      frame.at("geometry")==first_frame.at("geometry")&&frame.at("ports")==first_frame.at("ports"),
      "held-out recording changed the prepared frame ABI");
     terminal_frames.push_back(&frame);
     evaluation_code.push_back(prepare(plan.at("blocks").at(block),&evaluation_role_maps.at(index)));
    }
   }
  }
  if(event_evaluation){
   std::set<std::string>seen;
   for(const auto&site:plan.at("evaluation_schedule").at("sites")){
    const std::string block=site.at("block");
    if(plan.at("evaluation_schedule").value("terminal_evaluation_enabled",true)&&block.rfind("terminal_evaluation_",0)==0&&seen.insert(block).second)
     evaluation_code.push_back(prepare(plan.at("blocks").at(block)));
   }
  }
  for(const auto &op:body)if((op.kind==Kind::Owned||op.kind==Kind::Borrowed)&&op.role<0)
   need(plan.at("initializers").at(op.initializer).at("kind")=="zero"||plan.at("initializers").at(op.initializer).at("kind")=="source_defined_dense_identity_v1"||(plan.at("initializers").at(op.initializer).at("kind")=="source_defined_streamed_identity_v1"||plan.at("initializers").at(op.initializer).at("kind")=="source_defined_periodic_streamed_identity_v1")||plan.at("initializers").at(op.initializer).at("kind")=="invariant_original_FP32_unit"||qualified_recurrent_prefix_2803(plan.at("initializers").at(op.initializer)),
    "CAPABILITY_GAP:nonzero_recurrent_HOST_initializer_requires_explicit_generator");
  auto bindings=[&](const J &list){std::vector<Binding>out;
   for(auto &j:list){Binding b;b.destination=slot.at(j.at("destination"));
    if(j.at("kind")=="scalar"){b.scalar=j.at("port");need(b.scalar>=0&&b.scalar<3,"scalar role index");}
    else{need(j.at("kind")=="cell","binding kind");b.source=slot.at(j.at("source"));}out.push_back(b);}
   return out;
  };
  auto first_phi=direct_placement?std::vector<Binding>{}:bindings(plan.at("first_bindings"));
  auto steady_phi=direct_placement?std::vector<Binding>{}:bindings(plan.at("steady_bindings"));
  auto final_phi=direct_placement?std::vector<Binding>{}:bindings(plan.at("final_bindings"));
  auto first_final=direct_placement?std::vector<Binding>{}:bindings(plan.at("first_step_final_bindings"));
  auto keep_set=[&](const J &ids){std::vector<bool>keep(r.cells.size(),false);for(auto id:ids)keep[slot.at(id)]=true;return keep;};
  const bool source_completion_retention=plan.contains("original_source_completion_retention");
  if(source_completion_retention){
   const auto& proof=plan.at("original_source_completion_retention");
   const auto& prepared=plan.at("experimental_compile_load_lifetimes");
   const auto& clock=plan.at("original_compiled_threefry_inputs").at("contract");
   const bool original_captured=!direct_placement&&clock=="ORIGINAL_COMPILED_THREEFRY_TYPED_INPUTS_V1";
   const bool original_compiled=direct_placement&&clock=="DIRECT_COMPILED_PHASED_THREEFRY_TYPED_INPUTS_V1"&&
    plan.contains("direct_phased_input_completion")&&!plan.contains("public_input_transport")&&
    plan.at("device_schedule").at("mode")=="full_step_resident"&&
    proof.contains("compiled_phased_input_sha256")&&
    proof.at("compiled_phased_input_sha256")==plan.at("direct_placement_scope").at("phased_input_completion_sha256");
   need(variants&&conservative_owned&&(original_captured||original_compiled)&&!plan.contains("evaluation_schedule")&&
    !plan.contains("terminal_evaluation")&&!plan.contains("checkpoint_schedule")&&
    proof.at("contract")=="ORIGINAL_SOURCE_COMPLETION_FIXED_POINT_IN_NATIVE_CONTEXTS_V1"&&
    proof.at("recorded_keep_sets_match_compiler_and_preparation")==true&&
    proof.at("memory_owners_and_commands_retained_until_physical_drain")==true&&
    proof.at("no_readonly_credit_or_numerical_change")==true&&
    plan.at("variant_schedule").at("retention")=="COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT"&&
    plan.at("completion_keep_cells").at("first")==prepared.at("first_completion_keep_cells"),
    "unqualified original Source completion retention");
  }
  auto first_keep=keep_set(plan.at("completion_keep_cells").at("first"));
  auto body_keep=keep_set(direct_placement?plan.at("variant_schedule").at("cycle").at(0).at("completion_keep_cells"):plan.at("completion_keep_cells").at("body"));
  const size_t first_completion=plan.at("completion_indices").at("first");
  const size_t body_completion=direct_placement?plan.at("variant_schedule").at("cycle").at(0).at("completion_index"):plan.at("completion_indices").at("body");
  struct ScheduledBlock {
   std::string name;std::vector<Instruction> code;std::vector<Binding> enter,repeat;
   size_t completion=0;bool dynamic_scalar=false;std::vector<bool> keep;
  };
  std::vector<ScheduledBlock> startup,cycle;
  std::vector<bool> all_defined_keep(r.cells.size(),true);
  if(variants){
   const auto &schedule=plan.at("variant_schedule");
   need(schedule.at("version")==1&&(schedule.at("retention")=="COMPLETION_BOUNDARY_FIXED_POINT;NO_ALIAS_CREDIT"||
     (conservative_owned&&schedule.at("retention")=="CONSERVATIVE_ALL_DEFINED_CELLS;NO_ALIAS_CREDIT")),
    "unqualified variant ownership policy");
   if(conservative_owned&&!source_completion_retention){first_keep=all_defined_keep;body_keep=all_defined_keep;}
   auto block=[&](const J &v,bool recurring){
    ScheduledBlock out;out.name=v.at("block");
    need(out.name!="initialization"&&out.name!="finalization"&&out.name!="first","reserved variant name");
    out.code=prepare(plan.at("blocks").at(out.name),nullptr,!recurring);out.repeat=bindings(v.at("bindings"));
    out.enter=bindings(v.value("entry_bindings",v.at("bindings")));
    out.completion=v.at("completion_index");out.dynamic_scalar=v.at("dynamic_scalar");
    if(source_completion_retention)
     need(v.at("completion_keep_cells")==plan.at("experimental_compile_load_lifetimes").at("variant_completion_keep_cells").at(out.name),
      "recorded Source completion keep set differs from prepared block");
    out.keep=(conservative_owned&&!source_completion_retention)?all_defined_keep:keep_set(v.at("completion_keep_cells"));
    need(out.completion<out.code.size()&&out.code[out.completion].kind==Kind::Read,"variant loss boundary absent");
    for(const auto &op:out.code)if(recurring&&(op.kind==Kind::Owned||op.kind==Kind::Borrowed)&&op.role<0)
     need(plan.at("initializers").at(op.initializer).at("kind")=="zero"||
      plan.at("initializers").at(op.initializer).at("kind")=="source_defined_dense_identity_v1"||(plan.at("initializers").at(op.initializer).at("kind")=="source_defined_streamed_identity_v1"||plan.at("initializers").at(op.initializer).at("kind")=="source_defined_periodic_streamed_identity_v1")||plan.at("initializers").at(op.initializer).at("kind")=="invariant_original_FP32_unit"||
      qualified_recurrent_prefix_2803(plan.at("initializers").at(op.initializer)),
      "CAPABILITY_GAP:variant changing HOST initializer lacks qualified source generator");
    return out;
   };
   for(const auto &v:schedule.at("startup"))startup.push_back(block(v,false));
   for(const auto &v:schedule.at("cycle"))cycle.push_back(block(v,true));
   need(!cycle.empty()&&cycle.size()<=64&&startup.size()<=64,"unqualified schedule size");
   const bool short_prefix=public_training&&plan.contains("public_short_geometry_invocation");
   need((steps>=schedule.at("minimum_runtime_steps").get<uint64_t>()||short_prefix)&&
    schedule.at("minimum_runtime_steps").get<uint64_t>()==startup.size()+1,"unqualified short variant finalization");
  }
  auto scheduled=[&](uint64_t step)->const ScheduledBlock&{
   need(variants&&step>=2,"variant selection requires later step");
   if(step<=startup.size()+1)return startup.at(step-2);
   return cycle.at((step-startup.size()-2)%cycle.size());
  };
  struct FrameABI {std::vector<Spec> ports;std::vector<ModularHostPort001> expected;std::vector<size_t> active_global_roles;uint64_t bytes=0;};
  const bool optimizer_windows=plan.contains("input_window_variants");
  const auto input_transport_policy=plan.value("public_input_transport",J::object());
  const bool input_ring=!input_transport_policy.empty();
  uint32_t input_ring_slots=0;
  if(input_ring){
   need(public_training&&input_transport_policy.at("contract")=="BOUNDED_SOURCE_TYPED_INPUT_IO_V1"&&
    input_transport_policy.at("window_size").get<uint32_t>()>0&&!clean_step_timing,
    "bounded input I/O needs explicit unqualified public policy;not a clean benchmark");
   // Every source body still gets its original preparation prototype. W is
   // bounded by the finite source schema, never by the training horizon.
   input_ring_slots=uint32_t(std::min<uint64_t>(steps,std::max<uint64_t>(input_transport_policy.at("window_size").get<uint32_t>(),1+startup.size()+cycle.size())));
  }
  const uint64_t input_storage_epochs=input_ring?input_ring_slots:steps;
  std::vector<FrameABI> window_abis;
  if(optimizer_windows){
   need(public_training&&plan.at("gradient_accumulation_steps").get<uint64_t>()>1,
    "optimizer windows require actual public ordered input frames");
   for(const auto& row:plan.at("input_window_variants")){
    FrameABI abi;for(const auto&p:row.at("ports"))abi.ports.push_back(spec(p));
    need(!abi.ports.empty(),"optimizer window has no active typed ports");abi.expected.resize(abi.ports.size());
    std::set<size_t> unique;
    for(size_t i=0;i<abi.ports.size();++i){const auto&s=abi.ports[i];auto&e=abi.expected[i];
     auto found=role_index.find(s.role);need(found!=role_index.end(),"window role absent from global registry");
     const size_t global=found->second;need(unique.insert(global).second,"duplicate active window role");
     need(s.type==ports[global].type&&s.item==ports[global].item&&s.role.size()<sizeof(e.role)&&
      s.shape.size()<=8&&s.shape.size()==s.stride.size(),"window role precision or rank changed");
     abi.active_global_roles.push_back(global);std::memcpy(e.role,s.role.c_str(),s.role.size()+1);
     e.bytes=s.bytes;e.itemsize=s.item;e.data_type_enum=s.type;e.rank=s.shape.size();
     for(size_t d=0;d<s.shape.size();++d){e.shape[d]=s.shape[d];e.stride[d]=s.stride[d];}
     abi.bytes=modular_host_238::add(abi.bytes,s.bytes);
    }window_abis.push_back(std::move(abi));
   }need(!window_abis.empty(),"optimizer window variants are empty");
  }
  std::map<std::pair<uint32_t,uint32_t>,FrameABI> geometry_abis;
  if(plan.contains("geometry_variants"))for(const auto&row:plan.at("geometry_variants")){
   const auto&g=row.at("geometry");const uint32_t B=g.at("B"),S=g.at("S");
   need(B>0&&S>0&&g.at("R")==plan.at("geometry").at("R")&&B<=plan.at("geometry").at("B").get<uint32_t>()&&S<=plan.at("geometry").at("S").get<uint32_t>(),"geometry ABI exceeds its declared envelope");
   FrameABI abi;
   for(const auto&p:row.at("ports"))abi.ports.push_back(spec(p));
   need(abi.ports.size()==ports.size(),"geometry ABI changed its ordered roles");abi.expected.resize(ports.size());
   for(size_t i=0;i<ports.size();++i){const auto&s=abi.ports[i];auto&e=abi.expected[i];
    need(s.role==ports[i].role&&s.type==ports[i].type&&s.item==ports[i].item&&s.role.size()<sizeof(e.role)&&s.shape.size()<=8&&s.shape.size()==s.stride.size(),"geometry ABI changes role,precision or descriptor rank");
    std::memcpy(e.role,s.role.c_str(),s.role.size()+1);e.bytes=s.bytes;e.itemsize=s.item;e.data_type_enum=s.type;e.rank=s.shape.size();
    for(size_t d=0;d<s.shape.size();++d){e.shape[d]=s.shape[d];e.stride[d]=s.stride[d];}
    abi.bytes=modular_host_238::add(abi.bytes,s.bytes);
   }
   need(geometry_abis.emplace(std::make_pair(B,S),std::move(abi)).second,"duplicate geometry input ABI");
  }
  auto frame_abi=[&](uint64_t step)->const FrameABI*{
   if(optimizer_windows){
    const auto name=step==1?std::string("first"):scheduled(step).name;
    const size_t variant=plan.at("body_input_window_variant").at(name).get<size_t>();
    need(variant<window_abis.size(),"source body has no exact ordered window ABI");return &window_abis[variant];
   }
   if(geometry_abis.empty())return nullptr;
   const auto name=step==1?std::string("first"):scheduled(step).name;const auto&g=plan.at("body_geometry").at(name);
   auto found=geometry_abis.find({g.at("B").get<uint32_t>(),g.at("S").get<uint32_t>()});need(found!=geometry_abis.end(),"source body has no exact geometry ABI");return &found->second;
  };
  const auto initial_micro=plan.value("initial_optimizer_step",uint64_t(0))?
   plan.at("resume_identity").at("initial_micro_step").get<uint64_t>():0;
  auto prepared_micro_prefix=[&](){
   const auto initial=plan.value("initial_optimizer_step",uint64_t(0));
   std::vector<uint32_t> counts;counts.reserve(steps);
   for(uint64_t step=1;step<=steps;++step){
    const auto*abi=frame_abi(step);const auto&active=abi?abi->ports:ports;
    counts.push_back(std::count_if(active.begin(),active.end(),[](const auto&port){
     return port.role=="input_ids"||port.role.ends_with(".input_ids");
    }));
    if(!resumed_window_counts.empty())
     need(counts.back()==resumed_window_counts.at((initial+step-1)%resumed_window_counts.size()),
      "Direct resume compiled a different ordered optimizer-window phase");
   }
   return native_checkpoint_clock::prepared_prefix(initial_micro,counts);
  };
  if(!resumed_window_counts.empty())prepared_micro_prefix();
  if(direct_periodic_eval){
   const auto prefix=prepared_micro_prefix();
   for(const auto&event:plan.at("terminal_evaluation").at("events")){
    const uint64_t completed=event.at("after_local_updates");
    need(event.at("absolute_micro_step")==prefix.at(completed),
     "compiled evaluation changed its actual typed input prefix");
   }
  }
  if(frozen_lookup)need(plan.at("experimental_device_frozen_lookup").at("contract")=="RAW_NORMALIZED_TOKEN_IDS_TO_FROZEN_BF16_LOOKUP_V1",
       "source frozen input contract changed");
  const auto lookup_binding_path=frozen_lookup?plan.at("experimental_device_frozen_lookup").at("binding").at("path").get<std::string>():std::string();
  const int generated_lookup_role=frozen_lookup?role_index.at("token_lookup_rows"):-1;
  std::map<int,uint32_t> generated_lookup_roles;std::map<uint32_t,int> token_roles;
  if(!frozen_lookup){
   for(const auto&[name,index]:role_index){if(name=="input_ids")token_roles.emplace(0,index);
    else if(name.starts_with("micro")&&name.ends_with(".input_ids")){const auto dot=name.find('.');need(dot>5,"invalid original microbatch input role");const auto micro=std::stoul(name.substr(5,dot-5));need(micro>0&&micro<=UINT32_MAX&&token_roles.emplace(uint32_t(micro),index).second,"duplicate original microbatch ID role");}
    need(name!="token_lookup_rows"&&!name.ends_with(".token_lookup_rows"),"evolving module input cannot admit a cached hidden-state port");
   }need(!token_roles.empty(),"evolving module input lacks actual typed input IDs");
  }else{
  if(optimizer_windows){
   const auto&groups=plan.at("experimental_device_frozen_lookup").at("input_groups");
   for(size_t micro=0;micro<groups.size();++micro){const auto&group=groups.at(micro);
    need(group.at("microbatch").get<uint64_t>()==micro,"lookup input groups must be consecutive");
    const auto prefix=micro?std::string("micro")+std::to_string(micro)+".":std::string();
    need(group.at("input_role")==prefix+"input_ids"&&group.at("generated_role")==prefix+"token_lookup_rows",
     "lookup microbatch roles differ from exact wire contract");
    need(generated_lookup_roles.emplace(role_index.at(prefix+"token_lookup_rows"),micro).second&&
     token_roles.emplace(micro,role_index.at(prefix+"input_ids")).second,"duplicate frozen lookup input group");
   }
   need(!token_roles.empty(),"frozen lookup window has no active input groups");
  }else{generated_lookup_roles.emplace(generated_lookup_role,0);token_roles.emplace(0,role_index.at("input_ids"));}
  if(optimizer_windows){
   size_t maximum=0;
   for(size_t variant=0;variant<window_abis.size();++variant){const auto&abi=window_abis[variant];
    const auto&geometries=plan.at("input_window_variants").at(variant).at("microbatch_geometries");
    maximum=std::max(maximum,geometries.size());size_t observed=0;
    for(const auto&port:abi.ports){
     if(port.role=="token_lookup_rows"||(port.role.size()>18&&port.role.ends_with(".token_lookup_rows"))){
      const int global=role_index.at(port.role);need(generated_lookup_roles.count(global),"undeclared generated lookup cannot become HOST input");++observed;
     }
    }
    need(observed==geometries.size(),"window lookup groups are not exhaustive");
    for(size_t micro=0;micro<geometries.size();++micro){
     auto group=token_roles.find(uint32_t(micro));need(group!=token_roles.end(),"missing microbatch token group");
     const auto prefix=micro?std::string("micro")+std::to_string(micro)+".":std::string();
     for(const auto&name:{prefix+"input_ids",prefix+"token_lookup_rows"})
      need(std::find(abi.active_global_roles.begin(),abi.active_global_roles.end(),size_t(role_index.at(name)))!=abi.active_global_roles.end(),"window lacks paired ID/lookup roles");
    }
   }need(maximum==token_roles.size(),"unused or missing declared microbatch input group");
  }
  }
  const uint64_t envelope_token_rows=plan.at("geometry").at("B").get<uint64_t>()*plan.at("geometry").at("S").get<uint64_t>();
  need(envelope_token_rows>0&&token_roles.size()<=UINT32_MAX/envelope_token_rows,"frozen lookup token-window stride overflow");
  const uint32_t token_window_stride=uint32_t(envelope_token_rows*token_roles.size());
  std::set<size_t>generated_lookup_sources;std::map<size_t,uint32_t>lookup_source_microbatch;
  std::map<size_t,std::string> evaluation_lookup_sources;
  auto mark_lookup_sources=[&](const std::vector<Instruction>&code){for(const auto&op:code)
   if((op.kind==Kind::Owned||op.kind==Kind::Borrowed)&&generated_lookup_roles.count(op.role)){
    generated_lookup_sources.insert(op.outputs.at(0));
    auto[found,added]=lookup_source_microbatch.emplace(op.outputs.at(0),generated_lookup_roles.at(op.role));
    need(added||found->second==generated_lookup_roles.at(op.role),"lookup source changed its microbatch group");
   }};
  mark_lookup_sources(first);mark_lookup_sources(body);for(const auto&v:startup)mark_lookup_sources(v.code);for(const auto&v:cycle)mark_lookup_sources(v.code);
  if(frozen_lookup&&terminal_evaluation)for(size_t index=0;index<evaluation_code.size();++index){
   const auto role=evaluation_role_maps.at(index%terminal_frames_per_event).at("token_lookup_rows");
   const std::string block=terminal_frames.at(index)->at("block");
   size_t count=0;for(const auto&op:evaluation_code.at(index))if((op.kind==Kind::Owned||op.kind==Kind::Borrowed)&&op.role==role){
    need(generated_lookup_sources.insert(op.outputs.at(0)).second&&
     evaluation_lookup_sources.emplace(op.outputs.at(0),block).second,"evaluation lookup aliases a training input role");++count;
   }need(count==1,"held-out frame needs one actual frozen token gather");
  }
  if(frozen_lookup&&event_evaluation){
   auto mark_evaluation=[&](const std::vector<Instruction>&code){for(const auto&op:code){
    if(op.evaluation_site<0||(op.kind!=Kind::Owned&&op.kind!=Kind::Borrowed))continue;
    const auto&site=plan.at("evaluation_schedule").at("sites").at(op.evaluation_site);
    const auto&roles=evaluation_role_maps.at(evaluation_site_frames.at(op.evaluation_site));
    if(op.role!=roles.at("token_lookup_rows"))continue;
    generated_lookup_sources.insert(op.outputs.at(0));
    const std::string name=site.at("site");
    const auto[found,added]=evaluation_lookup_sources.emplace(op.outputs.at(0),name);
    need(added||found->second==name,"evaluation lookup aliases another numerical site");
   }};
   mark_evaluation(initial_evaluation_code);mark_evaluation(first);
   for(const auto&step:startup)mark_evaluation(step.code);for(const auto&step:cycle)mark_evaluation(step.code);
   for(const auto&code:evaluation_code)mark_evaluation(code);
  }
  need(frozen_lookup?!generated_lookup_sources.empty():generated_lookup_sources.empty(),"source input generation differs from its sealed producer");
  if(source_evolving_input){std::set<int> ids;for(const auto&[micro,role]:token_roles)ids.insert(role);for(const auto&roles:evaluation_role_maps)ids.insert(roles.at("input_ids"));
   auto check_ids=[&](const std::vector<Instruction>&code){for(const auto&op:code)if((op.kind==Kind::Owned||op.kind==Kind::Borrowed)&&ids.count(op.role)){
    need(op.kind==Kind::Owned&&op.factory.type==14&&op.factory.item==8&&op.factory.shape.size()==2,"evolving IDs must retain their original Int64 owned creator");size_t count=0;
    for(const auto&consumer:code)if(consumer.kind==Kind::Convert&&consumer.inputs==op.outputs&&consumer.device_outputs==std::vector<bool>{true})++count;
    need(count==1,"evolving IDs must retain exactly one original device conversion");
   }};
   check_ids(first);check_ids(body);for(const auto&v:startup)check_ids(v.code);for(const auto&v:cycle)check_ids(v.code);
   check_ids(initial_evaluation_code);for(const auto&code:evaluation_code)check_ids(code);
  }
  std::map<int,J> source_ordinal_roles;std::map<size_t,J> source_ordinal_cells;
  std::map<std::string,std::map<int,J>> source_ordinal_body_roles;
  std::map<size_t,J> source_ordinal_replay_targets;
  const J source_ordinal_plan=plan.value("experimental_device_original_ordinal_rng",J::object());
  const bool absolute_ordinal_clock=source_ordinal_plan.contains("clock");
  if(!source_ordinal_plan.empty()){
   const bool mixed_source_ordinal=source_ordinal_plan.at("contract")=="SOURCE_MIXED_ORDINAL_DEVICE_WORDS_V1";
   need((mixed_source_ordinal||source_ordinal_plan.at("contract")=="SOURCE_LINEAR_ORDINAL_DEVICE_WORDS_V1")&&
    source_ordinal_plan.at("original_MT_seed_threshold_gain_literal")==true&&
    source_ordinal_plan.at("no_prestaged_per_epoch_device_mask_reset_sources")==true,
    "unqualified source ordinal device contract");
   if(absolute_ordinal_clock){
    const auto&clock=source_ordinal_plan.at("clock");
    need(clock.at("contract")=="ABSOLUTE_ACTUAL_MICROBATCH_PREFIX_V1"&&clock.at("counter_word_bits")==32&&
     clock.at("divisor_authority")=="ACTUAL_VALIDATED_ORDERED_INPUT_FRAMES"&&clock.at("source_inputs")==plan.at("ordinal_inputs"),
     "source ordinal absolute clock lacks its actual input authority");
    const uint64_t initial=clock.at("initial_completed_microsteps");
    need(initial<=UINT32_MAX&&initial==(plan.contains("resume_identity")&&!plan.at("resume_identity").is_null()?
     plan.at("resume_identity").at("initial_micro_step").get<uint64_t>():0),"source ordinal initial microstep differs from checkpoint");
    auto collect=[&](const std::string&block,const std::vector<Instruction>&code){
     auto&bindings=source_ordinal_body_roles[block];
     for(const auto&site:source_ordinal_plan.at("body_ports").at(block)){
      const bool probability=site.at("semantic")=="ATTENTION_PROBABILITY_MT_STATE_PAGES";
      need(site.at("semantic")=="LINEAR_ACTIVATION_COEFFICIENT"||(mixed_source_ordinal&&probability),"unqualified source ordinal semantic");
      const std::string role_name=site.at("input_role");const int role=role_index.at(role_name);
      const uint32_t micro=site.at("microbatch_index"),ordinal=site.at("ordinal");
      const auto prefix=micro?std::string("micro")+std::to_string(micro)+".":std::string();
      const auto ordinal_text=std::to_string(ordinal);
      need(ordinal_text.size()<=6&&role_name==prefix+"ordinal_site_"+std::string(6-ordinal_text.size(),'0')+ordinal_text,
       "source ordinal original ordinal/microbatch role changed");
      const auto declared=spec(site);need(declared.type==(probability?12:0)&&declared.item==4,
       "source ordinal complete typed declaration changed");
      need(bindings.emplace(role,site).second,"duplicate body-specific ordinal role");
      auto [old,added]=source_ordinal_roles.emplace(role,site);
      need(added||(old->second.at("ordinal")==site.at("ordinal")&&old->second.at("microbatch_index")==site.at("microbatch_index")&&
       old->second.at("config_seed")==site.at("config_seed")&&old->second.at("semantic")==site.at("semantic")),"ordinal role identity changed between bodies");
     }
     std::set<int>observed;std::map<int,std::set<uint64_t>> replay_observed;
     for(const auto&op:code)if((op.kind==Kind::Owned||op.kind==Kind::Borrowed)&&bindings.count(op.role)){
      const auto&site=bindings.at(op.role);const auto expected=spec(site);
      bool unique_creator=false;
      if(site.contains("source_replay_targets")){
       const auto&proof=site.at("source_replay");const auto&targets=site.at("source_replay_targets");
       need(site.at("semantic")=="ATTENTION_PROBABILITY_MT_STATE_PAGES"&&
        proof.at("contract")=="SAME_SOURCE_ORDINAL_REPLAY_TARGETS_V1"&&targets==proof.at("targets")&&targets.size()==2&&
        proof.at("logical_input_roles")==1&&proof.at("additional_RNG_draws")==0&&proof.at("extra_microclock_advances")==0&&
        proof.at("physical_alias_credit")==false&&proof.at("original_creators_conversions_and_consumers_preserved")==true&&
        proof.at("ordinal_inputs")==plan.at("ordinal_inputs")&&
        proof.at("source_site").at("semantic")==site.at("semantic")&&
        proof.at("source_site").at("ordinal")==site.at("ordinal")&&
        proof.at("source_site").at("source_path")==site.at("original_site")&&
        proof.at("frame").at("micro")==site.at("microbatch_index")&&
        native_typed_terminal::sha(proof.at("source_words_sha256"))&&
        native_typed_terminal::sha(proof.at("source_capture").at("sha256"))&&
        native_typed_terminal::sha(proof.at("source_result").at("sha256")),
        "ordinal repeated targets lack exact same-input source authority");
       need(targets.at(0).at("creator_call").get<uint64_t>()<targets.at(1).at("creator_call").get<uint64_t>()&&
        targets.at(0).at("wrapper")!=targets.at(1).at("wrapper")&&
        targets.at(0).at("conversion_output")!=targets.at(1).at("conversion_output"),
        "ordinal repeated source creators/targets overlap or changed order");
       const J* target=nullptr;for(const auto&candidate:targets)if(candidate.at("creator_call")==op.source_call){
        need(!target,"ordinal replay repeated its creator identity");target=&candidate;
       }
       need(target&&op.outputs.at(0)==slot.at(target->at("wrapper").get<uint64_t>())&&
        replay_observed[op.role].insert(op.source_call).second,
        "ordinal replay creator is not its exact observed separate target");
       size_t conversions=0;for(const auto&conversion:code)if(conversion.kind==Kind::Convert&&conversion.inputs==op.outputs){
        need(conversion.source_call==target->at("conversion_call")&&
         conversion.outputs==std::vector<size_t>{slot.at(target->at("conversion_output").get<uint64_t>())}&&
         conversion.retain==target->at("retain_option"),"ordinal replay conversion target changed");++conversions;
       }
       need(conversions==1,"ordinal replay lacks exactly one literal source conversion");
       need(source_ordinal_replay_targets.emplace(op.outputs.at(0),*target).second,
        "ordinal replay target is owned by two body creators");
       unique_creator=true;observed.insert(op.role);
      }else unique_creator=observed.insert(op.role).second;
      need(op.factory.type==expected.type&&op.factory.item==expected.item&&op.factory.shape==expected.shape&&
       op.factory.stride==expected.stride&&op.factory.bytes==expected.bytes&&unique_creator,
       "ordinal creator changed its complete body-specific Source ABI");
      auto [old,added]=source_ordinal_cells.emplace(op.outputs.at(0),site);
      need(added||old->second==site,"source ordinal cell role collision");
     }
     for(const auto&[role,site]:bindings)if(site.contains("source_replay_targets"))
      need(replay_observed[role].size()==site.at("source_replay_targets").size(),"ordinal replay source target coverage incomplete");
     need(!bindings.empty()&&observed.size()==bindings.size(),"source ordinal body creator coverage incomplete");
    };
    collect("first",first);for(const auto&v:startup)collect(v.name,v.code);for(const auto&v:cycle)collect(v.name,v.code);
    need(source_ordinal_body_roles.size()==source_ordinal_plan.at("body_ports").size(),"unused ordinal source body declaration");
   }else{
   for(const auto& site:source_ordinal_plan.at("ports")){
    const bool probability=site.at("semantic")=="ATTENTION_PROBABILITY_MT_STATE_PAGES";
    need(site.at("semantic")=="LINEAR_ACTIVATION_COEFFICIENT"||(mixed_source_ordinal&&probability),"unqualified source ordinal semantic");
    const int role=role_index.at(site.at("input_role"));const auto& port=ports.at(role);
    if(probability){
     const uint64_t pages=site.at("pages").get<uint32_t>();
     need(pages>0&&port.type==12&&port.item==4&&port.shape.size()==2&&port.shape[0]==pages*32&&port.shape[1]==32&&
       port.bytes==pages*4096,"source probability Int32 page ABI changed");
    }else{
     need(port.type==0&&port.item==4&&port.shape.size()==3&&port.bytes==uint64_t(site.at("rows").get<uint32_t>())*site.at("columns").get<uint32_t>()*4&&
       uint64_t(port.shape[0])*port.shape[1]==site.at("rows")&&port.shape[2]==site.at("columns"),"source ordinal coefficient ABI changed");
    }
    need(source_ordinal_roles.emplace(role,site).second,"duplicate source ordinal role");
   }
   auto mark_ordinal=[&](const std::vector<Instruction>& code){for(const auto& op:code)
    if((op.kind==Kind::Owned||op.kind==Kind::Borrowed)&&source_ordinal_roles.count(op.role)){
     const auto& site=source_ordinal_roles.at(op.role);
     const bool probability=site.at("semantic")=="ATTENTION_PROBABILITY_MT_STATE_PAGES";
     need(op.factory.type==(probability?12:0)&&op.factory.item==4,"source ordinal creator precision changed");
     auto [it,inserted]=source_ordinal_cells.emplace(op.outputs.at(0),source_ordinal_roles.at(op.role));
     need(inserted||it->second==source_ordinal_roles.at(op.role),"source ordinal cell role collision");
    }};
   mark_ordinal(first);mark_ordinal(body);for(const auto& v:startup)mark_ordinal(v.code);for(const auto& v:cycle)mark_ordinal(v.code);
   need(!source_ordinal_roles.empty()&&!source_ordinal_cells.empty(),"source ordinal ports have no original creators");
   }
  }

  std::map<std::string,Initializer> initializers;
  for(auto &[key,j]:plan.at("initializers").items()){
   const std::string kind=j.at("kind");const bool literal_row_index=source_row_index_initializer(j);const bool workspace=compiler_zero_workspace3237(j);const bool literal_integer=source_integer_initializer6762(j);const bool literal_bf16=source_bf16_full_initializer9623(j);const bool literal_full=source_fp32_full_initializer7670(j);const bool literal_tensor=source_literal_tensor_initializer8567(j);const bool frozen_lookup=source_frozen_lookup_initializer(j);need(literal_row_index||workspace||literal_integer||literal_full||literal_bf16||literal_tensor||frozen_lookup||kind=="zero"||kind=="CPU_creator_segment"||kind=="source_defined_dense_identity_v1"||(kind=="source_defined_streamed_identity_v1"||kind=="source_defined_periodic_streamed_identity_v1")||kind=="invariant_original_FP32_unit"||kind=="original_literal_prefix_zero_tail_v1","non-CPU initializer forbidden");
   need(literal_row_index||workspace||literal_integer||literal_full||literal_bf16||literal_tensor||j.at("origin")=="ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS","initializer origin mismatch");
   Initializer value{};value.zero=workspace||kind=="zero";value.offset=j.at("offset");value.bytes=j.at("bytes");
   if(literal_row_index){value.source_row_index=true;value.row_index_rows=j.at("repeat_rows");value.row_index_columns=j.at("columns");}
   if(literal_integer){need(plan.contains("experimental_source_literal_integer_inputs")&&
       plan.at("experimental_source_literal_integer_inputs").at("contract")=="SOURCE_INT32_ARANGE_PORTS_V1"&&
       plan.at("experimental_source_literal_integer_inputs").at("all_original_floating_operations_and_payloads_literal")==true,
       "source integer module admission missing");
    value.source_integer=true;value.integer_start=j.at("start");value.integer_step=j.at("step");value.integer_count=j.at("count");}
   if(literal_tensor){need(plan.contains("experimental_source_literal_tensor_inputs")&&plan.at("experimental_source_literal_tensor_inputs").at("contract")=="SOURCE_SDK_LITERAL_TENSOR_PORTS_V1"&&plan.at("experimental_source_literal_tensor_inputs").at("no_alias_or_readonly_credit")==true,"source literal tensor port admission missing");value.source_literal_tensor_blob=j.at("literal_blob").at("path");}
   if(literal_bf16){need(plan.contains("experimental_source_literal_bf16_inputs")&&plan.at("experimental_source_literal_bf16_inputs").at("contract")=="SOURCE_SDK_BF16_FULL_PORTS_V1"&&plan.at("experimental_source_literal_bf16_inputs").at("all_noncreation_arithmetic_and_original_payload_literal").get<bool>(),"BF16 Full source port admission missing");value.source_bf16_full=true;value.bf16_full_bits=j.at("bits");}
   if(literal_full){need(plan.contains("experimental_source_literal_fp32_inputs")&&plan.at("experimental_source_literal_fp32_inputs").at("contract")=="SOURCE_SDK_FP32_FULL_PORTS_V1"&&plan.at("experimental_source_literal_fp32_inputs").at("all_noncreation_arithmetic_and_original_payload_literal")==true,"Full source port admission missing");value.source_fp32_full=true;value.fp32_full_bits=j.at("bits");}


   if(workspace)value.literal_prefix.assign(64,std::byte{0});
   if(kind=="original_literal_prefix_zero_tail_v1"){
    need(value.offset==0,"prefix initializer must not read captured DEVICE values");
    if(j.value("source_defined_recurrent_prefix",false)){
      const std::string protocol=j.at("source_protocol");
      need(protocol=="STREAMED_DESTINATION_IDENTITY_TAG_V1"||protocol=="DENSE_DESTINATION_IDENTITY_V1"
        ||protocol=="EXACT_ORIGINAL_HOST_FP32_UNIT_SCALAR","unqualified recurrent prefix source protocol");
      value.recurrent_prefix=true;
    }
    const auto &prefix=j.at("literal_prefix");
    need(prefix.is_array()&&!prefix.empty()&&prefix.size()<=64&&prefix.size()<=value.bytes
      &&prefix.size()==j.at("literal_prefix_bytes").get<size_t>(),"literal prefix bounds");
    for(const auto &byte:prefix){need(byte.is_number_unsigned()&&byte.get<uint64_t>()<=255,"literal prefix byte");
      value.literal_prefix.push_back(static_cast<std::byte>(byte.get<unsigned>()));}
   }
   if(kind=="source_defined_dense_identity_v1"){
    value.dense=true;value.owner_namespace=j.at("namespace");value.serial=j.at("serial");
    value.dtype=j.at("data_type_enum");value.item=j.at("itemsize");
    need(value.offset==0,"dense identity must not read captured training values");
   }else if((kind=="source_defined_streamed_identity_v1"||kind=="source_defined_periodic_streamed_identity_v1")){
    value.streamed=true;value.layer=j.at("layer");value.space=j.at("namespace");value.serial=j.at("serial_at_origin");
    value.origin_step=j.at("runtime_step_origin");
    if(kind=="source_defined_periodic_streamed_identity_v1"){
     const auto& proof=plan.at("source_initializer_recipe_proof");value.step_period=j.at("runtime_step_period");value.step_stride=j.at("serial_stride_per_period");
     const uint64_t prefix=proof.at("source_prefix"),observed=proof.at("observed_steps"),phase=j.at("source_body_phase");
     need(proof.at("contract")=="ALL_OBSERVED_PERIODIC_STREAMED_IDENTITIES_V1"&&proof.at("captured_training_values_used")==false&&
       proof.at("all_zero_tails_verified")==true&&proof.at("all_owner_sequences_and_typed_sites_verified")==true&&value.step_period>0&&
       variants&&prefix==startup.size()+1&&value.step_period==cycle.size()&&
       proof.at("recurring_phase_period")==value.step_period&&observed>=prefix&&value.step_period<=(observed-prefix)/2&&
       phase<value.step_period&&value.origin_step==prefix+phase+1,"periodic source identity proof");
    }else value.step_stride=j.at("serial_stride_per_step");
    value.dtype=j.at("data_type_enum");value.item=j.at("itemsize");
    need(value.offset==0,"streamed identity must not read captured training values");
    need((value.dtype==0&&value.item==4)||(value.dtype==2&&value.item==2),"streamed identity dtype/item ABI");
   }else if(kind=="invariant_original_FP32_unit"){
    value.unit=true;need(value.offset==0&&value.bytes==4,"invariant FP32 unit ABI");
   }
   initializers.emplace(key,value);
  }
  std::ifstream cpu_source(plan.at("CPU_initializer_source").at("path").get<std::string>(),std::ios::binary);
  need(bool(cpu_source),"CPU initializer source unavailable");
  auto original_HOST_source8225=std::make_shared<native_HOST_private_source8224::Source>(plan.at("CPU_initializer_source").at("path").get<std::string>().c_str());
  uint64_t mapped_original_creators8225=0,mapped_original_bytes8225=0,copied_original_bytes8225=0;
  auto bytes=[&](uint64_t count,uint64_t epoch){need(count>0&&count<=(16ULL<<30),"HOST prototype allocation bound");
   auto b=std::make_shared<Bytes>(stats,count,epoch);r.inflight_refs.push_back(b);return b;};
  std::map<const Bytes*,std::pair<Backing,uint16_t>> source_bf16_full_backings;
  std::map<const Bytes*,std::pair<Backing,uint32_t>> source_full_backings;
  auto initialize=[&](const std::string &key,uint64_t epoch,uint64_t runtime_step){const auto &i=initializers.at(key);auto b=bytes(i.bytes,epoch);
   if(i.source_row_index){native_source_row_index::Recipe(i.row_index_rows,i.row_index_columns,i.bytes).fill(b->data.data(),i.bytes);}
   else if(!i.source_literal_tensor_blob.empty()){std::ifstream literal(i.source_literal_tensor_blob,std::ios::binary);need(bool(literal),"source literal tensor blob missing");literal.read(reinterpret_cast<char*>(b->data.data()),i.bytes);need(uint64_t(literal.gcount())==i.bytes,"source literal tensor blob truncated");}
   else if(i.source_bf16_full){source_bf16_full_backings.emplace(b.get(),std::make_pair(b,i.bf16_full_bits));need(i.bytes%2==0,"BF16 Full byte extent");for(uint64_t at=0;at<i.bytes;at+=2)std::memcpy(b->data.data()+at,&i.bf16_full_bits,2);}
   else if(i.source_fp32_full){source_full_backings.emplace(b.get(),std::make_pair(b,i.fp32_full_bits));need(i.bytes%4==0,"FP32 Full byte extent");for(uint64_t at=0;at<i.bytes;at+=4)std::memcpy(b->data.data()+at,&i.fp32_full_bits,4);}
   else if(i.source_integer){for(uint64_t at=0;at<i.integer_count;++at){
    const int64_t v=i.integer_start+int64_t(at)*i.integer_step;need(v>=INT32_MIN&&v<=INT32_MAX,"source integer overflow");
    const int32_t word=int32_t(v);std::memcpy(b->data.data()+at*4,&word,4);}}
   else if(!i.literal_prefix.empty())std::memcpy(b->data.data(),i.literal_prefix.data(),i.literal_prefix.size());
   else if(i.dense){
    // Same source generator, byte-identical prefix; the newly private backing
    // already contains zero bytes in every remaining position.
    std::array<std::byte,48> prefix{};
    modular_dense_identity_044(prefix.data(),12*i.item,i.dtype,i.item,i.owner_namespace,i.serial);
    std::memcpy(b->data.data(),prefix.data(),12*i.item);
   }
   else if(i.streamed){
    const auto serial=source_streamed_serial(i,runtime_step);
    // This initializer owns a freshly zeroed vector or private anonymous
    // mapping. Write the exact original tag without faulting the zero tail.
    modular_seed::fill_fresh_zero(b->data.data(),i.bytes,i.dtype,i.layer,i.space,serial);
   }else if(i.unit){const uint32_t word=0x3f800000;std::memcpy(b->data.data(),&word,4);}
   else if(!i.zero){
    if(b->data.bind_original_source(original_HOST_source8225,i.offset)){
     ++mapped_original_creators8225;need(mapped_original_bytes8225<=UINT64_MAX-i.bytes,"HOST original mapping accounting overflow");mapped_original_bytes8225+=i.bytes;
    }else{cpu_source.clear();cpu_source.seekg(i.offset);cpu_source.read(reinterpret_cast<char*>(b->data.data()),i.bytes);
     need(uint64_t(cpu_source.gcount())==i.bytes,"CPU initializer segment truncated");copied_original_bytes8225+=i.bytes;}
   }return b;};
  std::vector<std::vector<Backing>> public_input_backings;
  std::vector<uint32_t> public_token_ids;
  uint64_t public_provider_calls=0,public_ignored_embedding_frames=0;
  if(public_training){
   phase="prepare_actual_public_input_frames";
   const auto token_role=role_index.at("input_ids");const auto& token_spec=ports.at(token_role);
   need((token_spec.type==14&&token_spec.item==8)||(token_spec.type==12&&token_spec.item==4),"actual public token source precision");
   public_input_backings.reserve(input_storage_epochs);
   for(uint64_t step=1;step<=input_storage_epochs;++step){
    ModularHostFrame238 frame{};need(provider(step,context,&frame)==0,"actual public input provider failed before device opening");
    const auto*abi=frame_abi(step);const auto&actual_ports=abi?abi->ports:ports;
    modular_host_238::validate(frame,abi?abi->expected.data():expected_ports.data(),actual_ports.size(),abi?abi->bytes:expected_frame_bytes);
    std::vector<Backing> values(total_role_count);
    for(size_t index=0;index<actual_ports.size();++index){auto value=bytes(actual_ports[index].bytes,step);
     const size_t global=abi&&!abi->active_global_roles.empty()?abi->active_global_roles[index]:index;
     if(generated_lookup_roles.count(int(global)))++public_ignored_embedding_frames;
     else std::memcpy(value->data.data(),frame.ports[index].data,value->data.size());
     values[global]=std::move(value);
    }
    if(frozen_lookup){
    if(optimizer_windows){
     need(public_token_ids.size()==(step-1)*uint64_t(token_window_stride),"window token tape cursor changed");
     public_token_ids.resize(step*uint64_t(token_window_stride),0);
     for(const auto&[micro,global]:token_roles){
      auto found=std::find(abi->active_global_roles.begin(),abi->active_global_roles.end(),size_t(global));
      if(found==abi->active_global_roles.end())continue;
      const size_t local=found-abi->active_global_roles.begin();const auto&tokens=frame.ports[local];
      need((tokens.data_type_enum==14&&tokens.itemsize==8)||(tokens.data_type_enum==12&&tokens.itemsize==4),"microbatch token precision");
      const uint64_t actual_rows=tokens.bytes/tokens.itemsize;need(actual_rows<=envelope_token_rows,"microbatch tokens exceed envelope");
      const uint64_t base=(step-1)*token_window_stride+uint64_t(micro)*envelope_token_rows;
      for(uint64_t row=0;row<actual_rows;++row){int64_t value=0;
       if(tokens.itemsize==8)std::memcpy(&value,static_cast<const uint8_t*>(tokens.data)+row*8,8);
       else{int32_t word;std::memcpy(&word,static_cast<const uint8_t*>(tokens.data)+row*4,4);value=word;}
       need(value>=0&&uint64_t(value)<=UINT32_MAX,"microbatch token cannot be represented by device gather");
       public_token_ids.at(base+row)=uint32_t(value);
      }
     }
    }else{
    const auto&tokens=frame.ports[token_role];
    for(uint64_t offset=0;offset<tokens.bytes;offset+=tokens.itemsize){
     int64_t value=0;
     if(tokens.itemsize==8)std::memcpy(&value,static_cast<const uint8_t*>(tokens.data)+offset,8);
     else{int32_t word;std::memcpy(&word,static_cast<const uint8_t*>(tokens.data)+offset,4);value=word;}
     need(value>=0&&uint64_t(value)<=UINT32_MAX,"actual token cannot be represented by the device gather");
     public_token_ids.push_back(uint32_t(value));
    }
    if(!geometry_abis.empty()){
     const uint64_t stride_rows=plan.at("geometry").at("B").get<uint64_t>()*plan.at("geometry").at("S").get<uint64_t>();
     const uint64_t actual_rows=tokens.bytes/tokens.itemsize;
     need(actual_rows<=stride_rows&&public_token_ids.size()==(step-1)*stride_rows+actual_rows,"actual token geometry or shared tape stride changed");
     public_token_ids.resize(step*stride_rows,0); // Unused token STORAGE, never padded training work.
    }
    }
    }
    public_input_backings.push_back(std::move(values));++public_provider_calls;
   }
  }
  if(terminal_evaluation){
   for(size_t index=0;index<evaluation_ports.size();++index){
    const auto&frame=plan.at("terminal_evaluation").at("frames").at(index);
    const auto&tape=frame.at("input_tape");const std::string path=tape.at("path");
    uint64_t expected=0;for(const auto&port:evaluation_ports.at(index)){
     need(port.bytes>0&&port.bytes<=UINT64_MAX-expected,"evaluation frame byte overflow");expected+=port.bytes;
    }
    need(tape.at("bytes")==expected&&tape.at("sha256").get<std::string>().size()==64&&
     std::filesystem::file_size(path)==expected,"evaluation input tape extent/provenance");
    std::ifstream stream(path,std::ios::binary);need(bool(stream),"held-out input tape missing");
    std::vector<Backing> values(total_role_count);
    for(const auto&port:evaluation_ports.at(index)){
     auto value=bytes(port.bytes,0);stream.read(reinterpret_cast<char*>(value->data.data()),port.bytes);
     need(uint64_t(stream.gcount())==port.bytes,"held-out input tape truncated");
     if(port.role=="token_lookup_rows"){
      need(std::all_of(value->data.data(),value->data.data()+value->data.size(),[](std::byte v){return v==std::byte{0};}),
       "evaluation ABI placeholder must not contain captured hidden activations");++public_ignored_embedding_frames;
     }
     values.at(evaluation_role_maps.at(index).at(port.role))=std::move(value);
    }
    need(stream.peek()==std::ifstream::traits_type::eof(),"held-out input tape has trailing bytes");
    r.evaluation_input_backings.push_back(std::move(values));
   }
  }
  if(event_evaluation){
   for(const auto&event:plan.at("evaluation_schedule").at("events")){
    std::vector<std::vector<Backing>>frames;
    for(size_t index=0;index<evaluation_ports.size();++index){
     const auto&frame=event.at("frames").at(index);const auto&tape=frame.at("input_tape");
     const std::string path=tape.at("path");uint64_t expected=0;
     for(const auto&port:evaluation_ports.at(index)){
      need(port.bytes>0&&port.bytes<=UINT64_MAX-expected,"evaluation event byte overflow");expected+=port.bytes;
     }
     need(tape.at("bytes")==expected&&tape.at("sha256").get<std::string>().size()==64&&
      std::filesystem::file_size(path)==expected,"evaluation event input extent/provenance");
     std::ifstream stream(path,std::ios::binary);need(bool(stream),"evaluation event input missing");
     std::vector<Backing>values(total_role_count);
     for(const auto&port:evaluation_ports.at(index)){
      auto value=bytes(port.bytes,0);stream.read(reinterpret_cast<char*>(value->data.data()),port.bytes);
      need(uint64_t(stream.gcount())==port.bytes,"evaluation event input truncated");
      if(port.role=="token_lookup_rows"){
       need(std::all_of(value->data.data(),value->data.data()+value->data.size(),[](std::byte v){return v==std::byte{0};}),
        "evaluation event lookup placeholder contains a model activation");++public_ignored_embedding_frames;
      }
      values.at(evaluation_role_maps.at(index).at(port.role))=std::move(value);
     }
     need(stream.peek()==std::ifstream::traits_type::eof(),"evaluation event input has trailing bytes");frames.push_back(std::move(values));
    }
    r.evaluation_event_backings.push_back(std::move(frames));
   }
  }
  if(direct_placement)preparation_clocks["runtime_HOST_inputs_and_images_prepared"]=ns();
  need(getNumAvailableDevices()==1,"one leased chip required");MeshDeviceOptions options;
  options.deviceIds={0};options.meshShape=std::vector<uint32_t>{1,1};options.numHWCQs=1;options.enableProgramCache=true;options.traceRegionSize=0;
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
  const bool full_interleaved_l1=request_full_interleaved_l1(plan);
  if(full_interleaved_l1) options.l1SmallSize=0;
#endif
  phase="open_compact_prepared_program";r.device=openMeshDevice(options);auto device=*r.device;
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
  if(full_interleaved_l1) {
    auto& opened=device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN);
    need(opened.allocator_impl()->get_config().l1_small_size==0&&
         opened.get_device(0,0)->allocator_impl()->get_config().l1_small_size==0,"inconsistent worker L1 partition");
  }
#endif
  need(getNumHwCqs(device)==1&&getTraceRegionSize(device)==0,"queue/trace contract");
#ifdef TT_FINETUNE_SDK_PREFLIGHT
  recording_preflight.opened(device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN));
  const std::string fds="[]";
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
  need(!std::filesystem::exists(std::string(word_path)+".approved.json"),"cannot apply a physical approval during discovery");
#endif
#else
  auto fds=fd_json(physical);
#endif
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
  tt_finetune::controller_placement::Guard recording_placement;
  const bool describe_only=
#ifdef TT_FINETUNE_BIND_RECORDING
    false;
#else
    !std::filesystem::exists(std::string(word_path)+".approved.json");
#endif
  recording_placement.begin(device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN),word_path,describe_only);
#endif
  if(direct_placement)preparation_clocks["runtime_device_opened"]=ns();
  {
   auto*mesh=&device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN);
   if(observer_token){
    tt_native_allocator_observation_register(mesh->allocator_impl().get(),"leased_mesh_allocator",observer_token);
    tt_native_allocator_observation_register(mesh->get_device(size_t(0),size_t(0))->allocator_impl().get(),"leased_physical_child_allocator",observer_token);
   }
   if(frozen_lookup){
    const bool select_finite_lookup=plan.value("experimental_finite_frozen_lookup",std::string())==
     "EXACT_FINITE_BF16_FROZEN_ROW_OWNERS_V1";
    const bool compact_finite_lookup=select_finite_lookup&&public_training&&!terminal_evaluation&&!event_evaluation&&!input_ring&&!optimizer_windows&&
     !plan.contains("geometry_variants")&&!plan.contains("source_execution_variants")&&
     !plan.contains("experimental_shared_frozen_lookup_table")&&
     plan.value("device_schedule",J::object()).value("mode",std::string())=="full_step_resident";
    need(!select_finite_lookup||compact_finite_lookup,"finite frozen lookup selection changed its physical input scope");
    r.device_lookup=std::make_unique<frozen_device_lookup::Lookup>(mesh,lookup_binding_path,
     public_training?&public_token_ids:nullptr,public_training?steps:0,optimizer_windows?token_window_stride:0,
     input_ring_slots,compact_finite_lookup);
    const auto& lookup_spec=r.device_lookup->specification();
    need(!select_finite_lookup||lookup_spec.contains("finite_public_lookup_storage"),
     "finite frozen lookup was selected without a reduced physical owner");
    if(select_finite_lookup){
     const uint64_t owned=lookup_spec.at("finite_public_lookup_storage").at("physical_matrix_bytes");
     const uint64_t limit=plan.at("experimental_finite_frozen_lookup_max_bytes");
     need(owned>0&&owned<=limit,"finite frozen lookup exceeds its measured arena admission budget");
    }
    if(lookup_spec.contains("finite_public_lookup_storage"))
     std::cerr<<"FINITE_PUBLIC_LOOKUP_STORAGE "<<lookup_spec.at("finite_public_lookup_storage").dump()<<"\n";
    r.device_gather=r.device_lookup->module();
   }
   tt::tt_metal::distributed::DeviceLocalBufferConfig cfg;cfg.page_size=4096;cfg.buffer_type=tt::tt_metal::BufferType::DRAM;
   r.lookup_warm_counter=tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=32768},cfg,mesh);
   std::vector<uint32_t>zero(8192,0);tt::tt_metal::detail::WriteToBuffer(*r.lookup_warm_counter->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(zero.data()),32768));
   r.lookup_counter_address=r.lookup_warm_counter->address();if(frozen_lookup){r.device_gather->bind(r.lookup_counter_address,0,false,false);r.device_gather->enqueue();
   if(optimizer_windows)for(const auto&row:plan.at("input_window_variants")){
   const auto&geometries=row.at("microbatch_geometries");
   for(size_t micro=0;micro<geometries.size();++micro){const auto&g=geometries.at(micro);
    const uint64_t active_rows=g.at("B").get<uint64_t>()*g.at("S").get<uint64_t>();
    need(active_rows&&active_rows<=envelope_token_rows,"microbatch gather geometry exceeds actual storage envelope");
    auto key=std::make_pair(uint32_t(micro),uint32_t(active_rows));if(r.window_gathers.count(key))continue;
    auto module=r.device_lookup->module(uint32_t(active_rows),uint32_t(micro*envelope_token_rows));
    module->bind(r.lookup_counter_address,0,false,false);module->enqueue();r.window_gathers.emplace(key,std::move(module));
   }
  }
  if(!geometry_abis.empty())for(const auto&[key,abi]:geometry_abis){
    const uint64_t active_rows=uint64_t(key.first)*key.second;need(active_rows<=UINT32_MAX,"lookup active row extent overflow");
    if(active_rows==r.device_lookup->rows||r.geometry_gathers.count(uint32_t(active_rows)))continue;
    auto module=r.device_lookup->module(uint32_t(active_rows));module->bind(r.lookup_counter_address,0,false,false);module->enqueue();
    r.geometry_gathers.emplace(uint32_t(active_rows),std::move(module));
   }
   }
   tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
  }
  auto scalar_layout=getLayout(r.binaries.at(scalar_id),variant.at("program"),0);
  const uint64_t initial_optimizer_step=plan.value("initial_optimizer_step",uint64_t(0));
  need(initial_optimizer_step<=16777216&&steps<=16777216-initial_optimizer_step,"optimizer counter exceeds exact FP32 integer range");
  if(initial_optimizer_step){
   need(public_training&&plan.contains("resume_identity")&&!plan.at("resume_identity").is_null()&&
    plan.at("resume_identity").at("initial_optimizer_step")==initial_optimizer_step&&
    !plan.at("resume_identity").at("checkpoint").at("path").get<std::string>().empty(),"absolute counter needs its checkpoint-bound source initialization");
   need(source_ordinal_roles.empty()||absolute_ordinal_clock,"resumed stochastic inputs need their explicit initial microbatch counter binding");
  }
  auto scalar_values=scalar.at("HOST_counter_vector").get<std::vector<float>>();const size_t scalar_slot=scalar.at("reusable_counter_slot");
  need(scalar_slot<scalar_values.size(),"counter slot");
  const uint32_t scalar_program=variant.at("program");const int scalar_retain=scalar.at("original_toLayout_retain_option");
  Spec decay;std::string decay_init;
  if(!optimizer_inputs_in_body){const auto &dc=plan.at("decay_factory");decay.shape=dc.at("shape").get<std::vector<uint32_t>>();
  decay.stride=dc.at("stride").get<std::vector<int64_t>>();decay.item=dc.at("itemsize");decay.type=dc.at("data_type_enum");
  decay_init=dc.at("initializer");decay.bytes=initializers.at(decay_init).bytes;
  need(dc.at("kind")=="create_borrowed_host"&&decay.type==2&&decay.item==2,"decay HOST ABI");
  }else need(plan.at("decay_factory").is_null(),"data-owned optimizer must not fabricate an invariant decay scalar");
  auto creator=[&](const Backing &b,const Spec &s,bool owned){
   auto &out=r.inflight_outputs;out.clear();out.reserve(1);
   if(owned)out.push_back(createOwnedHostTensor(b->data.data(),s.shape,s.stride,s.item,static_cast<tt::target::DataType>(s.type)));
   else out.push_back(createBorrowedHostTensor(b->data.data(),s.shape,s.stride,s.item,static_cast<tt::target::DataType>(s.type)));
   return r.keep(out[0],false,{b});
  };
  bool recording_owned_forward=false,building_metadata_only=false,checking_warm_forward=false;
  uint64_t stock_loss_allocation_bytes=0;
  std::map<std::pair<std::string,size_t>,std::vector<uint64_t>> stock_loss_sites;
  const bool record_final_domain_allocations=plan.value("experimental_report_final_domain_allocations",false);
  uint64_t source_full_padding_writes=0,source_full_padding_bytes=0;
  auto convert=[&](const Value &input,Layout &layout,int flag,bool device_output){
   r.retain(input);std::optional<bool> retain;if(flag>=0)retain=flag!=0;
   auto &out=r.inflight_outputs;out.clear();out.reserve(1);out.push_back(toLayout(input->tensor,device,layout,retain));
   auto value=r.keep(out[0],device_output,device_output?Refs{}:input->refs);
   if(device_output&&!input->device&&input->refs.size()==1){auto found=source_bf16_full_backings.find(input->refs.at(0).get());if(found!=source_bf16_full_backings.end()){
    need(!recording_owned_forward,"BF16 Full physical fill forbidden during capture");
    source_full_padding_bytes+=source_bf16_full_physical::fill(value->tensor,&device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN),found->second.second);++source_full_padding_writes;
   }}
   if(device_output&&!input->device&&input->refs.size()==1){auto found=source_full_backings.find(input->refs.at(0).get());if(found!=source_full_backings.end()){
    need(!recording_owned_forward,"FP32 Full physical fill forbidden during capture");
    source_full_padding_bytes+=source_full_physical::fill(value->tensor,&device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN),found->second.second);++source_full_padding_writes;
   }}return value;
  };

  std::vector<native_first_gradient::Binding> first_gradient_bindings;
  std::set<size_t> discarded_first_gradient_probe_reads;
  if(plan.contains("public_first_gradient_audit")){
   need(public_training,"first gradient audit requires an explicit public observation invocation");
   first_gradient_bindings=native_first_gradient::validate(plan);
   for(const auto&event:plan.at("public_first_gradient_audit").at("discarded_preparation_probe_reads"))discarded_first_gradient_probe_reads.insert(event.get<size_t>());
  }
  std::map<std::string,std::map<size_t,uint32_t>> device_phase_clock_cuts;
  std::function<void(const std::string&,size_t)> planned_region_boundary;
  bool hybrid_regions=false;
  std::map<std::string,std::set<size_t>> planned_region_cuts;
  J selected_device_schedule=nullptr;J source_phase_names=J::object();
  std::map<std::string,std::map<size_t,uint32_t>> device_module_slots;
  uint64_t generated_lookup_HOST_build_calls=0,ignored_HOST_embedding_frames=public_ignored_embedding_frames,warm_lookup_compared_bytes=0;
  std::vector<Value> recorded_step_losses;
  std::vector<Value> recorded_evaluation_losses;
  std::map<std::string,size_t> evaluation_observation_programs;
  std::vector<Value> retained_micro_loss_owners;
  std::map<std::pair<std::string,size_t>,size_t> loss_observation_programs;
  std::map<uint64_t,size_t> recorded_micro_loss_counts;
  std::vector<Value> source_ordinal_generated_targets;J source_ordinal_target_records=J::array();uint64_t source_ordinal_HOST_build_calls=0,source_ordinal_prelaunch_warm_calls=0;
  std::map<const Instruction*,Value> prestaged_prefix_tiles,prestaged_conversions;
  std::map<const Instruction*,Value> prestaged_creators;
  std::map<uint64_t,Value> prestaged_counter_inputs,prestaged_decay_inputs;
  uint64_t scalar_submits=0,modules=0,adapters=0,creators=0,completed=0,provider_calls=public_provider_calls,saved_words=0,max_cells=0;
  uint64_t device_prefix_submits3080=0,device_prefix_logical_source_bytes3080=0;
  auto initialize_device_prefix3080=[&](const Value &input,const Instruction &op,uint64_t step){
   need(!input->device&&input->refs.size()==1,"prefix source must be direct HOST creator");
   const auto &source=input->refs.at(0);
   need(source->data.size()==op.factory.bytes&&getTensorShape(input->tensor)==op.factory.shape&&
        uint64_t(getTensorDataType(input->tensor))==op.factory.type,"prefix source physical ABI");
   const auto &recipe=initializers.at(op.initializer);
   const auto exact_prefix12606=source_prefix_words12606(recipe,step);
   need(source->data.size()>=64&&std::memcmp(source->data.data(),exact_prefix12606.data(),64)==0,
        "prefix creator source differs from sealed original recipe");
   Value tile;
   if(recording_owned_forward){tile=prestaged_prefix_tiles.at(&op);}
   else{
    const uint32_t columns=op.dynamic_prefix?256:32;
    auto small=bytes(32*columns*op.factory.item,step);std::memcpy(small->data.data(),source->data.data(),64);
    Spec s;s.shape={32,columns};s.stride={columns,1};s.item=op.factory.item;s.type=op.factory.type;s.bytes=small->data.size();
    auto host=creator(small,s,false);tile=convert(host,prefix_layouts3080.at(op.prefix_binary3080),1,true);
   }
   r.inflight_inputs={tile->tensor};r.retain(tile);
   r.inflight_outputs=submit(device,r.binaries.at(op.prefix_binary3080),0,r.inflight_inputs);
   need(r.inflight_outputs.size()==1,"native prefix result arity");auto output=r.inflight_outputs.at(0);
   auto result=r.keep(output,true);
   need(getTensorShape(output)==op.factory.shape&&uint64_t(getTensorDataType(output))==op.factory.type&&
        hasLayout(output,*op.layout),"native prefix result shape/dtype/layout");
   ++device_prefix_submits3080;device_prefix_logical_source_bytes3080+=op.factory.bytes;
   return result;
  };
  auto scalars_for=[&](uint64_t step){
   need(!optimizer_inputs_in_body,"data-owned optimizer cannot invoke qualified fixed scalar mathematics");
   Value input;
   if(recording_owned_forward)input=prestaged_counter_inputs.at(step);
   else{
    auto raw=bytes(scalar_values.size()*sizeof(float),step);auto values=scalar_values;values[scalar_slot]=float(initial_optimizer_step+step-1);
    std::memcpy(raw->data.data(),values.data(),raw->data.size());Spec s;s.shape={uint32_t(values.size())};s.stride={1};s.item=4;s.type=0;s.bytes=raw->data.size();
    input=convert(creator(raw,s,false),scalar_layout,scalar_retain,true);
   }
   auto &args=r.inflight_inputs;args.clear();args.push_back(input->tensor);r.retain(input);
   r.inflight_outputs=submit(device,r.binaries.at(scalar_id),scalar_program,args);
   need(r.inflight_outputs.size()==2,"scalar result arity");r.scalars.clear();
   for(auto &t:r.inflight_outputs){need(getTensorShape(t)==std::vector<uint32_t>{32,32}&&getTensorDataType(t)==tt::target::DataType::Float32,"scalar output ABI");r.scalars.push_back(r.keep(t,true));}
   if(recording_owned_forward)r.scalars.push_back(prestaged_decay_inputs.at(step));
   else{auto decay_data=initialize(decay_init,step,step);r.scalars.push_back(creator(decay_data,decay,false));}++scalar_submits;
  };
  auto bind=[&](const std::vector<Binding> &list){
   std::vector<std::pair<size_t,Value>>snapshot;snapshot.reserve(list.size());
   for(auto &b:list){auto v=b.scalar>=0?r.scalars.at(b.scalar):r.cells.at(b.source);need(bool(v),"missing simultaneous phi source");snapshot.emplace_back(b.destination,v);}
   for(auto &[target,v]:snapshot)r.assign(target,v);
  };
  std::vector<std::byte> deferred;J records=J::array(),timings=J::array(),retirements=J::array();
  std::vector<Backing>frame_backings(total_role_count);
  auto retire_original_frame_backing=[&](const Instruction&op){
   const auto target=source_ordinal_replay_targets.find(op.outputs.at(0));
   if(target==source_ordinal_replay_targets.end())return true; // Original single-use behavior.
   const auto owner=source_ordinal_cells.find(op.outputs.at(0));
   need(owner!=source_ordinal_cells.end()&&owner->second.contains("source_replay_targets")&&
    target->second.at("creator_call")==op.source_call,"frame backing lacks its already-validated Source replay creator");
   const auto&targets=owner->second.at("source_replay_targets");
   need(targets.size()==2,"frame backing replay roster changed after validation");
   std::array<native_original_replay_last_use::Site,2> sites;
   for(size_t i=0;i<sites.size();++i)sites[i]={targets.at(i).at("creator_call").get<uint64_t>(),
    slot.at(targets.at(i).at("wrapper").get<uint64_t>())};
   // Retain this immutable HOST input only until its FINAL proved creator.
   // Each original creator/conversion still has its own Tensor/device owner.
   return native_original_replay_last_use::retire_after(sites,{op.source_call,op.outputs.at(0)});
  };
  auto read_capacity=[](const std::vector<Instruction> &seq){uint64_t n=0;for(auto &i:seq)for(auto &s:i.reads)n+=s.bytes;return n;};
  const bool omit_terminal_download3004=plan.value("optimization_diagnostic_no_terminal_state_download",false);
  if(omit_terminal_download3004){
   need(!plan.at("blocks").at("finalization").empty(),"no terminal audit to omit");
   for(const auto &e:plan.at("blocks").at("finalization"))
    need(e.at("kind")=="to_host"&&e.at("qualification_only_after_completed_training")==true,
         "only post-training qualification downloads may be omitted");
   for(const auto &op:tail)need(op.kind==Kind::Read,"terminal numerical operation cannot be omitted");
  }
  const uint64_t first_observed_step3004=omit_terminal_download3004?3:5;
  uint64_t expected_bytes=read_capacity(init)+read_capacity(first)+(omit_terminal_download3004?0:read_capacity(tail));
  if(variants){for(uint64_t step=2;step<=steps;++step)expected_bytes+=read_capacity(scheduled(step).code);}
  else expected_bytes+=(steps-1)*read_capacity(body);
  need(expected_bytes<=(8ULL<<30),"diagnostic saved-word HOST limit;not a production geometry limit");deferred.reserve(expected_bytes);
  ExclusiveWords words(word_path);phase="compact_initial_empty_allocator_view";allocated(device);
  J compile_before,compile_after,cache_before,cache_after;uint64_t start=0;
  struct OwnerPoint1680 {std::vector<bool> keep;};
  std::map<std::string,std::map<size_t,OwnerPoint1680>> owner_points1680;
  J owner_samples1680=J::array();
  const auto &owner_policy1680=plan.at("owner_completion_retirement");
  need(owner_policy1680.at("schema")=="streamed_owner_completion_retirement_v1"&&
       owner_policy1680.at("anchor")=="private_qualified_counter_input_copy"&&
       owner_policy1680.at("anchor_shape")==J::array({32})&&
       owner_policy1680.at("anchor_dtype")=="Float32"&&
       owner_policy1680.at("anchor_bytes")==128&&
       owner_policy1680.at("anchor_untilize")==false&&owner_policy1680.at("anchor_blocking")==true&&
       owner_policy1680.at("no_training_graph_or_numerical_input_change")==true&&
       owner_policy1680.at("original_step_and_RNG_commit_boundaries_unchanged")==true,
       "unqualified owner-completion policy");
  need(scalar_values.size()==32,"private completion anchor requires qualified32-word counter input");
  std::map<std::string,size_t> owner_sizes1680{{"initialization",init.size()},{"first",first.size()}};
  for(const auto &row:startup)owner_sizes1680.emplace(row.name,row.code.size());
  for(const auto &row:cycle)owner_sizes1680.emplace(row.name,row.code.size());
  for(const auto &point:owner_policy1680.at("points")){
   const std::string block=point.at("block");const size_t before=point.at("before_event");
   need(owner_sizes1680.count(block)&&before<=owner_sizes1680.at(block),"owner completion outside program");
   OwnerPoint1680 value;value.keep.assign(slot.size(),false);
   for(auto label:point.at("keep_cells"))value.keep.at(slot.at(label.get<uint64_t>()))=true;
   for(auto label:plan.at("bootstrap_cache_input_cells_retained_through_device_close"))
    need(value.keep.at(slot.at(label.get<uint64_t>())),"opaque cache input pin removed");
   need(owner_points1680[block].emplace(before,std::move(value)).second,"duplicate owner completion point");
  }
  need(conservative_owned||!owner_points1680.empty(),"empty owner completion policy");
  std::map<std::string,std::map<size_t,OwnerPoint1680>> metadata_owner_points8205;
  std::map<std::string,std::vector<bool>> metadata_completion_keep8205;
  if(plan.contains("experimental_compile_load_lifetimes")){
   const auto& policy=plan.at("experimental_compile_load_lifetimes");
   need(policy.at("contract")=="COMPILE_LOAD_ONLY_SOURCE_OWNER_COMPLETION_LIFETIMES_V1"&&
        policy.at("genuine_CQ_completion_before_release")==true&&
        policy.at("initial_snapshot_and_all_opaque_cache_pins_still_owned")==true&&
        policy.at("no_recorded_training_lifetime_or_numerical_change")==true,
        "unqualified compile/load lifetime policy");
   if(policy.contains("bounded_initialization_retirement_contract"))
    need(policy.at("bounded_initialization_retirement_contract")==
         "BOUNDED_SOURCE_INITIALIZER_BACKINGS_AFTER_GENUINE_CQ_V1",
         "unqualified bounded initialization retirement contract");
   auto check_pins=[&](const std::vector<bool>& keep){
    for(auto label:plan.at("bootstrap_cache_input_cells_retained_through_device_close"))
     need(keep.at(slot.at(label.get<uint64_t>())),"compile/load opaque input pin removed");
   };
   auto decode=[&](const J& labels){std::vector<bool> out(slot.size(),false);
    for(auto label:labels)out.at(slot.at(label.get<uint64_t>()))=true;
    check_pins(out);
    return out;
   };
   metadata_completion_keep8205.emplace("first",decode(policy.at("first_completion_keep_cells")));
   for(auto it=policy.at("variant_completion_keep_cells").begin();it!=policy.at("variant_completion_keep_cells").end();++it)
    metadata_completion_keep8205.emplace(it.key(),decode(it.value()));
   if(policy.contains("finite_terminal_metadata")){
    const auto& terminal=policy.at("finite_terminal_metadata");
    const auto& schedule=plan.at("variant_schedule");
    const auto block=terminal.at("block").get<std::string>();
    need(direct_placement&&plan.at("original_stock_loss_metadata_workspace").at("contract")==
          "ORIGINAL_PREPARATION_DRAM_WORKSPACE_V1"&&
         schedule.at("startup").empty()&&schedule.at("cycle").size()==1&&
         schedule.at("cycle").at(0).at("block")==block&&
         !plan.contains("terminal_evaluation")&&!plan.contains("evaluation_schedule")&&!plan.contains("checkpoint_schedule"),
         "finite metadata lifetimes must match the final compile/load body");
    const auto keep=decode(terminal.at("completion_keep_cells"));
    auto& previous=metadata_completion_keep8205.at(block);
    for(size_t i=0;i<keep.size();++i)need(!keep[i]||previous[i],"finite metadata added a completion owner");
    previous=keep;
   }
   const auto& owner_policy=policy.at("owner_policy");
   const auto encoding=owner_policy.value("keep_cell_encoding",std::string());
   need(encoding.empty()||(direct_placement&&encoding=="block_delta_v1"),
        "unqualified compile/load owner encoding");
   std::vector<bool> current(slot.size(),false);
   std::string previous_block;
   size_t previous_index=0;
   for(const auto& point:owner_policy.at("points")){
    const std::string block=point.at("block");const size_t index=point.at("before_event");
    need(owner_sizes1680.count(block)&&index<=owner_sizes1680.at(block),"compile/load owner point outside program");
    if(!encoding.empty()){
     if(block!=previous_block){
      need(!metadata_owner_points8205.count(block),"noncontiguous compile/load owner block");
      std::fill(current.begin(),current.end(),false);
     }else need(index>previous_index,"unordered compile/load owner point");
     need(!point.contains("keep_cells"),"ambiguous compile/load keep set");
     const auto& additions=point.at("add_keep_cells");
     const auto& removals=point.at("remove_keep_cells");
     need(additions.is_array()&&removals.is_array(),"invalid compile/load keep-set delta");
     for(const auto& label:additions){
      need(label.is_number_unsigned(),"invalid compile/load owner label");
      const auto cell=slot.at(label.get<uint64_t>());
      need(!current.at(cell),"compile/load delta added an existing owner");
      current.at(cell)=true;
     }
     for(const auto& label:removals){
      need(label.is_number_unsigned(),"invalid compile/load owner label");
      const auto cell=slot.at(label.get<uint64_t>());
      need(current.at(cell),"compile/load delta removed an absent owner");
      current.at(cell)=false;
     }
     check_pins(current);
     previous_block=block;
     previous_index=index;
    }
    auto keep=encoding.empty()?decode(point.at("keep_cells")):current;
    if(block=="initialization")for(const char* key:{"optimizer_state_cells","final_optimizer_state_cells"})
     for(auto label:plan.at("experimental_owned_forward").at(key))keep.at(slot.at(label.get<uint64_t>()))=true;
    need(metadata_owner_points8205[block].emplace(index,OwnerPoint1680{std::move(keep)}).second,
         "duplicate compile/load owner point");
   }
   need(!metadata_owner_points8205.empty(),"empty compile/load lifetime policy");
  }
  auto complete_owner1680=[&](const std::string &block,size_t before,uint64_t step,
                             const std::vector<uint64_t>* tail_readbacks=nullptr){
   const bool initial_retirement8252=block=="initialization"&&step==0&&
    plan.contains("experimental_compile_load_lifetimes")&&
    plan.at("experimental_compile_load_lifetimes").value("initialization_retirement_with_observer_roots",false)&&
    (before==init.size()||plan.at("experimental_compile_load_lifetimes").contains("bounded_initialization_retirement_contract"));
   auto& active_points8205=(building_metadata_only||initial_retirement8252||checking_warm_forward)&&!metadata_owner_points8205.empty()?metadata_owner_points8205:owner_points1680;
   auto b=active_points8205.find(block);if(b==active_points8205.end())return;
   auto found=b->second.find(before);if(found==b->second.end())return;
   phase="owner_completion_"+block+"_"+std::to_string(before);const uint64_t begin=ns();
   need(bool(r.completion_anchor)&&r.completion_anchor->device,"missing private device completion anchor");
   // Publish pending outputs before validation. blocking=true is the genuine
   // CQ0 completion; wait(Tensor) is deliberately not used.
   if(building_metadata_only){
    auto* prep_mesh=&device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN);
    tt::tt_metal::distributed::Finish(prep_mesh->mesh_command_queue(uint8_t(0)));
   }
   if(!recording_owned_forward&&!building_metadata_only){
   r.inflight_outputs=toHost(r.completion_anchor->tensor,false,true);
   need(r.inflight_outputs.size()==1,"private anchor shard count");
   const auto &host_anchor=r.inflight_outputs.at(0);
   need(getTensorShape(host_anchor)==std::vector<uint32_t>{32}&&
        getTensorDataType(host_anchor)==tt::target::DataType::Float32&&
        getTensorElementSize(host_anchor)==4,"private anchor output ABI");
   auto raw=getTensorDataBuffer(host_anchor);
#ifdef TT_FINETUNE_SDK_PREFLIGHT
   need(raw.size()==128,"private anchor transfer extent changed");
   recording_preflight.stage("physical_check_pending/private_completion_anchor");
#else
   need(raw.size()==128&&std::memcmp(raw.data(),scalar_values.data(),128)==0,
        "private counter anchor changed;no retirement allowed");
#endif
   } // Recorded phase retains original last-use sets; firmware owns ordering.
   const uint64_t initialization_before8252=initial_retirement8252?allocated(device):0;
   const size_t old_live=r.live;
   std::vector<bool> with_readbacks;
   if(tail_readbacks){
    // The existing partial-forward warm observation reads these exact owners
    // after this completion. They need not remain live in full-step records.
    with_readbacks=found->second.keep;
    for(auto label:*tail_readbacks){
     const auto index=slot.at(label);
     need(bool(r.cells.at(index)),"warm boundary output missing before retirement");
     with_readbacks.at(index)=true;
    }
   }
   const auto& keep=tail_readbacks?with_readbacks:found->second.keep;
   r.inflight_inputs.clear();r.inflight_outputs.clear();r.held.clear();r.inflight_cells.clear();
   for(size_t i=0;i<r.cells.size();++i)if(!keep[i]&&r.cells[i]){r.cells[i].reset();--r.live;}
   // r.scalars and the private anchor retain their independent owners. Future
   // numerical inputs, aliases and opaque cache pins receive no readonly credit.
   r.inflight_refs.clear();
   if(initial_retirement8252){
    const uint64_t after=allocated(device);
    const J observation={{"before_global_allocated_bytes",initialization_before8252},{"after_global_allocated_bytes",after},
     {"before_defined_cells",old_live},{"after_defined_cells",r.live},{"all_original_initialization_operations_retained",true},
#ifdef TT_FINETUNE_SDK_PREFLIGHT
     {"genuine_CQ_anchor_source_words_exact",nullptr},{"mock_only_retirement_order",true},
#else
     {"genuine_CQ_anchor_source_words_exact",true},
#endif
     {"private_completion_bytes",128},
     {"observer_and_future_roots_preserved",true},{"no_alias_or_readonly_credit",true},
     {"release_method","NORMAL_SHARED_OWNER_DESTRUCTION_ONLY"},{"not_full_physical_or_numerical_acceptance",true}};
    std::ofstream file(std::string(word_path)+".INITIALIZATION_RETIREMENT.json");file<<observation.dump(2);file.flush();
    std::cerr<<"INITIALIZATION_COMPLETION_LIFETIMES "<<observation.dump()<<"\n";
   }
   owner_samples1680.push_back(J{{"step",step},{"block",block},{"before_event",before},
      {"begin_monotonic_ns",begin},{"end_monotonic_ns",ns()},
      {"before_cells",old_live},{"after_cells",r.live},{"completion_readback_bytes",(recording_owned_forward||building_metadata_only)?0:128},
      {"source_counter_words_exact",!recording_owned_forward&&!building_metadata_only},{"device_ordered_retirement",recording_owned_forward},{"partial_step_or_RNG_commit",false}});
  };
  struct ModuleClock518 {uint64_t begin,end,index,binary,program,step;int kind;};
  size_t max_profile_sequence518=std::max(first.size(),body.size());
  for(const auto &b:startup)max_profile_sequence518=std::max(max_profile_sequence518,b.code.size());
  for(const auto &b:cycle)max_profile_sequence518=std::max(max_profile_sequence518,b.code.size());
  std::vector<ModuleClock518> module_clocks518;module_clocks518.reserve(2*max_profile_sequence518);
  auto execute=[&](const std::vector<Instruction> &seq,const std::string &block,uint64_t step,size_t completion,
                   const std::vector<bool> *keep,const std::vector<uint64_t>* tail_readbacks=nullptr){
#ifdef TT_FINETUNE_SDK_PREFLIGHT
   recording_preflight.stage((recording_owned_forward?"record/":"prepare/")+block);
#endif
   const bool legacy_evaluation_block=terminal_evaluation&&block.rfind("terminal_evaluation_",0)==0;
   PackedRecord* packed_record = nullptr;
   if (recording_owned_forward && packed_owner_check) {
    const auto item = packed_records.find(block);
    if (item != packed_records.end()) packed_record = &item->second;
   }
   auto packed_span = [&](const Value& v) {
    need(v && v->device, "packed optimizer check requires a live device tensor");
    auto* buffer = step_tensor_buffer(step_ttnn_tensor(v->tensor));
    auto extent = recurrent_device_phase::physical(buffer);
    const void* chip = buffer->device();
    need(chip && (!packed_record->physical_device || packed_record->physical_device == chip),
         "packed optimizer intervals belong to different devices");
    packed_record->physical_device = chip;
    // Hold a numerical interval, never a retired buffer pointer or an extra owner.
    extent.owner = nullptr;
    return extent;
   };
   const auto training_frame_backings=frame_backings;
   for(size_t index=0;index<seq.size();++index){
    const auto&op=seq[index];const bool evaluation_block=legacy_evaluation_block||op.evaluation_site>=0;
    const std::string evaluation_site_name=op.evaluation_site>=0?
     plan.at("evaluation_schedule").at("sites").at(op.evaluation_site).at("site").get<std::string>():block;
    if(op.evaluation_site>=0&&op.evaluation_first){
     const auto&site=plan.at("evaluation_schedule").at("sites").at(op.evaluation_site);
     if(recording_owned_forward){need(bool(r.evaluation_epoch),"evaluation event input transport absent");r.evaluation_epoch->enqueue_group(uint32_t(op.evaluation_site));}
     else frame_backings=r.evaluation_event_backings.at(std::min<size_t>(site.at("source_event_id").get<size_t>(),r.evaluation_event_backings.size()-1)).at(evaluation_site_frames.at(op.evaluation_site));
    }
    if(recording_owned_forward&&planned_region_boundary)planned_region_boundary(block,index);
    tt_native_resource_tag11563(block.c_str(),step,index,seq[index].kind==Kind::Submit?seq[index].binary:0);
    if(recording_owned_forward||(building_metadata_only&&(record_final_domain_allocations||stock_loss_allocation_bytes)))
     tt_owned_phase_receipt_tag(block.c_str(),step,index,seq[index].kind==Kind::Submit?seq[index].binary:0);
    if(recording_owned_forward&&detailed_profiling&&!evaluation_block){auto b=device_phase_clock_cuts.find(block);need(b!=device_phase_clock_cuts.end(),"missing source phase cut contract");auto cut=b->second.find(index);if(cut!=b->second.end())r.phase_clock->enqueue(cut->second);}
    const size_t training_begin=event_evaluation&&plan.at("evaluation_schedule").at("training_input_begin_event").contains(block)?
     plan.at("evaluation_schedule").at("training_input_begin_event").at(block).get<size_t>():0;
    if(recording_owned_forward&&!evaluation_block&&index==training_begin&&(!r.source_ordinal_modules.empty()||!r.source_probability_modules.empty()||
       !r.source_ordinal_micro_modules.empty()||!r.source_probability_micro_modules.empty())){
     if(!r.source_ordinal_modules.empty())r.source_ordinal_modules.at(block)->enqueue();
     if(!r.source_probability_modules.empty())r.source_probability_modules.at(block)->enqueue();
     if(auto found=r.source_ordinal_micro_modules.find(block);found!=r.source_ordinal_micro_modules.end())for(auto&module:found->second)module->enqueue();
     if(auto found=r.source_probability_micro_modules.find(block);found!=r.source_probability_micro_modules.end())for(auto&module:found->second)module->enqueue();
     ++source_ordinal_HOST_build_calls;
    }
    if(recording_owned_forward&&block=="first")for(size_t lane=0;lane<first_gradient_bindings.size();++lane){
     const auto&binding=first_gradient_bindings.at(lane);if(binding.event!=index)continue;
     need(r.first_gradient_snapshot_io&&lane<r.first_gradient_snapshots.size()&&!r.first_gradient_sources.at(lane),"first gradient snapshot missing or duplicated");
     auto value=r.cells.at(slot.at(binding.lane.label));need(value&&value->device,"first gradient source must be the actual current device owner");
     auto*raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));const auto&expected=binding.lane;
     need(getTensorShape(value->tensor)==expected.shape&&getTensorElementSize(value->tensor)==expected.itemsize&&
      uint32_t(getTensorDataType(value->tensor))==expected.data_type_enum&&raw&&raw->size()==expected.bytes&&
      raw->page_size()==expected.page_bytes&&raw->buffer_type()==tt::tt_metal::BufferType::DRAM&&
      raw->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
      "first gradient actual source full physical representation differs");
     const auto source=recurrent_device_phase::physical(raw),destination=recurrent_device_phase::physical(r.first_gradient_snapshots.at(lane)->get_reference_buffer());
     need(source.page==destination.page&&source.pages==destination.pages&&source.per_bank==destination.per_bank&&source.bytes==destination.bytes,
      "first gradient source/snapshot bank extents differ");
     r.first_gradient_sources.at(lane)=value;
     r.first_gradient_transfers.push_back({destination,{source},0});r.first_gradient_snapshot_io->enqueue_group(uint32_t(lane));
    }
    complete_owner1680(block,index,step);phase="step_"+std::to_string(step)+"_"+block+"_"+std::to_string(index);

    // Original completion just retired the previous interval. Recompute only
    // literal pure operations on a retained input, before its first consumer.
    if((building_metadata_only||recording_owned_forward)&&literal_consumers.count(block)){
     auto [it,end]=literal_consumers.at(block).equal_range(index);
     for(;it!=end;++it){
      const auto& region=literal_producers.at(block).at(it->second);
      const auto& operand=r.cells.at(region.source);
      need(operand&&operand->device&&getTensorDataType(operand->tensor)==tt::target::DataType::BFloat16,
           "activation replay lost its original BF16 operand");
      r.retain(operand);
      auto& args=r.inflight_inputs;
      args.clear();args.push_back(operand->tensor);
      auto* storage=step_tensor_buffer(step_ttnn_tensor(operand->tensor));
      tt_native_resource_tag11563(block.c_str(),step,index,region.binary);
      tt_owned_phase_receipt_tag(block.c_str(),step,index,region.binary);
      if(recording_owned_forward)tt_owned_phase_receipt_cell(region.source,storage);
      r.inflight_outputs=submit(device,r.binaries.at(region.binary),0,args);
      need(r.inflight_outputs.size()==region.targets.size()&&args.size()==1&&
           step_tensor_buffer(step_ttnn_tensor(args.at(0)))==storage,"literal replay changed its input storage");
      for(size_t n=0;n<region.targets.size();++n){
       auto id=region.targets.at(n);
       auto& value=r.inflight_outputs.at(n);
       need(!r.cells.at(id)&&getTensorShape(value)==getTensorShape(operand->tensor)&&
          getTensorDataType(value)==tt::target::DataType::BFloat16,"activation replay target still live or changed");
       auto* result_buffer=step_tensor_buffer(step_ttnn_tensor(value));
       need(result_buffer&&result_buffer!=storage,"activation replay aliased the saved operand");
       r.assign(id,r.keep(value,true));
       if(recording_owned_forward)tt_owned_phase_receipt_cell(id,result_buffer);
      }
      if(recording_owned_forward)++literal_recorded;
      else ++literal_prepared;
      tt_native_resource_tag11563(block.c_str(),step,index,op.kind==Kind::Submit?op.binary:0);
      tt_owned_phase_receipt_tag(block.c_str(),step,index,op.kind==Kind::Submit?op.binary:0);
     }
    }
    const bool observe_module518=!building_metadata_only&&keep&&step+1>=steps;const uint64_t module_begin518=observe_module518?ns():0;
    std::vector<Value> ins;ins.reserve(op.inputs.size());
    for(auto id:op.inputs){auto v=r.cells.at(id);need(bool(v),"prepared input cell absent");r.retain(v);ins.push_back(v);}
    auto refs=merge_refs(ins);std::vector<Value> result;
    if(op.kind==Kind::Owned||op.kind==Kind::Borrowed){
     if(recording_owned_forward){result.push_back(prestaged_creators.at(&op));}
     else{
     Backing b;
     if(op.role>=0){b=frame_backings.at(op.role);need(bool(b),"dynamic frame data missing;no captured fallback");if(retire_original_frame_backing(op))frame_backings[op.role].reset();}
     else b=initialize(op.initializer,block=="body"?step:0,step);
     result.push_back(creator(b,op.factory,op.kind==Kind::Owned));++creators;
     }
    }else if(op.kind==Kind::Convert){
     if(op.require_incoming_BF16){need(getTensorDataType(ins.at(0)->tensor)==tt::target::DataType::BFloat16,"NORMALIZED_PORT_REQUIRES_PRESERVED_BF16_INCOMING_CAST_PHASE");++normalization_dtype_checks;}
     if(recording_owned_forward&&prestaged_conversions.count(&op)){result.push_back(prestaged_conversions.at(&op));}
     else{
     need(!recording_owned_forward||ins.at(0)->device||op.prefix_binary3080,"UNLOWERED_HOST_PORT_IN_CLOSED_FORWARD");
     result.push_back(op.prefix_binary3080?initialize_device_prefix3080(ins.at(0),op,step):
         convert(ins.at(0),*op.layout,op.retain,op.device_outputs.at(0)));++adapters;}}
    else if(op.kind==Kind::Submit){
     auto &args=r.inflight_inputs;args.clear();args.reserve(ins.size());for(auto &v:ins)args.push_back(v->tensor);
     if(recording_owned_forward&&detailed_profiling&&!evaluation_block&&device_module_slots.at(block).count(index))r.module_device_clock->enqueue(device_module_slots.at(block).at(index)*2);
     if(rms_row_replicas11882){
      const auto&all=plan.at("experimental_source_exact_RMS_row_replicas").at("target_input_ports");
      const auto key=std::to_string(op.binary);const auto program_key=std::to_string(op.program);
      if(all.contains(key)&&all.at(key).contains(program_key))for(const auto&target:all.at(key).at(program_key)){
       const size_t ti=target.get<size_t>();need(ti<ins.size()&&ins.at(ti)&&ins.at(ti)->device,"RMS_REPLICA_TARGET_NOT_DEVICE");
       auto*tb=step_tensor_buffer(step_ttnn_tensor(ins.at(ti)->tensor));
       need(tb&&tb->buffer_type()==tt::tt_metal::BufferType::DRAM&&tb->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED,"RMS_REPLICA_TARGET_DOMAIN");
       const auto tp=recurrent_device_phase::physical(tb);need(tp.per_bank>0,"RMS_REPLICA_EMPTY_TARGET");
       for(size_t i=0;i<ins.size();++i){if(i==ti||!ins.at(i)||!ins.at(i)->device)continue;
        auto*ib=step_tensor_buffer(step_ttnn_tensor(ins.at(i)->tensor));need(ib,"RMS_REPLICA_INPUT_BUFFER_ABSENT");
        if(ib->buffer_type()!=tt::tt_metal::BufferType::DRAM)continue;
        need(ib->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED,"RMS_REPLICA_INPUT_DOMAIN");
        const auto ip=recurrent_device_phase::physical(ib);
        // Only the unbound DRAM walk assigns address keys one alignment apart.
        // Full bank extents at those keys may intersect even for distinct live
        // generations. Both the offset-bound walk and device must check bytes.
        if(recurrent_device_phase::overlap(tp,ip)){
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
         need(describe_only&&tb!=ib&&tb->device()==ib->device()&&tt_owned_phase_distinct_symbolic_owners(tb,ib),
              "RMS_REPLICA_TARGET_MAY_ALIAS_PUBLIC_INPUT;NO_UNSAFE_PARALLEL_READ_WRITE_ALLOWED");
         if(!rms_symbolic_owner_checks++)
          std::cerr<<"RMS_REPLICA_SYMBOLIC_OWNERS "<<J{{"block",block},{"event",index},{"binary",op.binary},
           {"target_key",tp.address},{"input_key",ip.address},{"target_per_bank",tp.per_bank},{"input_per_bank",ip.per_bank}}<<"\n";
         continue;
#else
         need(false,"RMS_REPLICA_TARGET_MAY_ALIAS_PUBLIC_INPUT;NO_UNSAFE_PARALLEL_READ_WRITE_ALLOWED");
#endif
        }
        ++rms_target_disjoint_checks11889;
       }
      }
     }
     if (packed_record && index == packed_record->event) {
      auto& record = *packed_record;
      need(!record.checked && record.source.has_value() && record.observed.size() == record.producers.size() &&
           op.binary == record.binary && op.program == record.program, "incomplete packed optimizer physical recording");
      const auto src = packed_span(ins.at(record.source_port));
      const auto dst = packed_span(ins.at(record.destination_port));
      need(!recurrent_device_phase::overlap(src, dst) &&
           !recurrent_device_phase::overlap(*record.source, dst) &&
           (record.separate_reader_source || recurrent_device_phase::same(src, *record.source)),
           "packed optimizer source generation changed or overlaps AdamW destination");
      J protected_spans = J::array();
      for (const auto& [producer, span] : record.observed) {
       need(!recurrent_device_phase::overlap(span, dst), "retained packed reader overlaps AdamW destination");
       protected_spans.push_back(J{{"event",producer},{"address",span.address},{"bytes_per_bank",span.per_bank}});
      }
      packed_address_checks.push_back(J{{"body",block},{"event",index},{"binary_id",op.binary},
       {"source_address",src.address},{"source_bytes_per_bank",src.per_bank},{"destination_address",dst.address},
       {"destination_bytes_per_bank",dst.per_bank},{"reader_source_address",record.source->address},
       {"reader_source_bytes_per_bank",record.source->per_bank},{"protected",std::move(protected_spans)}});
      record.checked = true;
     }
     const auto stock_site=building_metadata_only&&stock_loss_allocation_bytes?
      stock_loss_sites.find({block,index}):stock_loss_sites.end();
     if(stock_site!=stock_loss_sites.end())
      tt_owned_phase_stock_metadata_classes(stock_site->second.data(),stock_site->second.size());
     try{r.inflight_outputs=tt_literal_region_submit(device,r.binaries.at(op.binary),op.program,args,op.binary,recording_owned_forward);}
     catch(...){if(stock_site!=stock_loss_sites.end())tt_owned_phase_stock_metadata_classes(nullptr,0);throw;}
     if(stock_site!=stock_loss_sites.end())tt_owned_phase_stock_metadata_classes(nullptr,0);
     if(recording_owned_forward&&detailed_profiling&&!evaluation_block&&device_module_slots.at(block).count(index))r.module_device_clock->enqueue(device_module_slots.at(block).at(index)*2+1);
     need(args.size()==ins.size()&&r.inflight_outputs.size()==op.outputs.size(),"module input/output count changed");
     for(size_t i=0;i<args.size();++i)r.assign(op.inputs[i],r.keep(args[i],ins[i]->device,ins[i]->refs));
     for(size_t i=0;i<r.inflight_outputs.size();++i)result.push_back(r.keep(r.inflight_outputs[i],op.device_outputs[i],op.device_outputs[i]?Refs{}:refs));++modules;
    }else{
     if(block=="first"&&discarded_first_gradient_probe_reads.count(index)){
      need(op.inputs.size()==1&&op.outputs.size()==1&&ins.at(0)->device,"first gradient preparation read cannot affect numerical values");
      result.push_back(r.keep(ins.at(0)->tensor,true,refs));
     }else if(building_metadata_only||recording_owned_forward){
      need((evaluation_block?(op.evaluation_site>=0?op.evaluation_observation:index==completion):
           (optimizer_windows||index==completion))&&step>=1&&op.reads.size()==1&&op.reads.at(0).shape.empty()
           &&op.blocking&&ins.at(0)->device,"UNLOWERED_NONTERMINAL_HOST_READ_IN_OWNED_STEPS");
      if(evaluation_block){
       need(op.evaluation_site>=0?op.evaluation_observation:index==completion,"evaluation contains an undeclared nonterminal read");
       if(recording_owned_forward){
        need(bool(r.evaluation_observations),"evaluation scalar storage absent before capture");
        const auto& s=op.reads.at(0);const auto type=getTensorDataType(ins.at(0)->tensor);
        need((type==tt::target::DataType::BFloat16&&s.type==2&&s.item==2&&s.bytes==2)||
         (type==tt::target::DataType::Float32&&s.type==0&&s.item==4&&s.bytes==4),"held-out scalar precision changed");
        recorded_evaluation_losses.push_back(ins.at(0));
        const auto scalar=recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(ins.at(0)->tensor)));
        r.evaluation_observations->enqueue(evaluation_observation_programs.at(evaluation_site_name),scalar);
        if(op.evaluation_site>=0&&op.evaluation_last_frame)r.evaluation_epoch->enqueue_commit(uint32_t(op.evaluation_site),scalar);
       }
      }else if(optimizer_windows){
       const auto&observations=plan.at("body_loss_observations").at(block);
       auto found=std::find_if(observations.begin(),observations.end(),[&](const J&row){return row.at("event").get<size_t>()==index;});
       need(found!=observations.end(),"undeclared Source scalar observation");
       if(recording_owned_forward){
        const size_t micro=found->at("micro");need(recorded_micro_loss_counts[step]==micro,"Source scalar microbatch order changed");
        const auto&spec=op.reads.at(0);const auto type=getTensorDataType(ins.at(0)->tensor);
        need((type==tt::target::DataType::BFloat16&&spec.type==2&&spec.item==2&&spec.bytes==2)||
         (type==tt::target::DataType::Float32&&spec.type==0&&spec.item==4&&spec.bytes==4),"Source micro loss scalar precision changed");
        retained_micro_loss_owners.push_back(ins.at(0));
        auto physical=recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(ins.at(0)->tensor)));
        need(bool(r.loss_observations),"Source observation storage was not prepared before capture");
        r.loss_observations->enqueue(loss_observation_programs.at({block,index}),physical);
        ++recorded_micro_loss_counts[step];
        if(index==completion){need(micro+1==observations.size()&&recorded_step_losses.size()+1==step,"incomplete Source optimizer loss window");recorded_step_losses.push_back(ins.at(0));}
       }
      }else if(recording_owned_forward){need(recorded_step_losses.size()+1==step,"device loss epoch order");recorded_step_losses.push_back(ins.at(0));}
      result.push_back(r.keep(ins.at(0)->tensor,true));
     }else{
     r.inflight_outputs=toHost(ins.at(0)->tensor,op.untilize,true);need(r.inflight_outputs.size()==op.reads.size(),"readback arity changed");
     for(size_t i=0;i<r.inflight_outputs.size();++i){auto &t=r.inflight_outputs[i];auto &s=op.reads[i];
      need(getTensorShape(t)==s.shape&&getTensorElementSize(t)==s.item&&uint64_t(getTensorDataType(t))==s.type,"readback actual type/shape mismatch");
      auto data=getTensorDataBuffer(t);need(data.size()==s.bytes,"readback actual byte count mismatch");
      records.push_back(J{{"step",step},{"block",block},{"event",index},{"port",i},{"candidate_offset",deferred.size()},
       {"bytes",s.bytes},{"itemsize",s.item},{"data_type_enum",s.type},{"shape",s.shape}});
      deferred.insert(deferred.end(),data.begin(),data.end());saved_words+=data.size()/s.item;
      if(keep&&index==completion){need(ins.at(0)->device&&s.shape.empty(),"completion is not original device scalar loss");
       need(modular_loss_scalar_finite_001(data.data(),s.bytes,s.item,s.type),"nonfinite or unqualified completion loss ABI");}
      result.push_back(r.keep(t,false,refs));
     }
     }
    }
    need(result.size()==op.outputs.size(),"prepared result count mismatch");for(size_t i=0;i<result.size();++i)r.assign(op.outputs[i],result[i]);
    if (packed_record && packed_record->producers.count(index)) {
     const auto src = packed_span(ins.at(0));
     need(!packed_record->source || recurrent_device_phase::same(src, *packed_record->source),
          "packed reader source was rebound within the recorded body");
     packed_record->source = src;
     need(op.kind == Kind::Convert && result.size() == 1 &&
          packed_record->observed.emplace(index, packed_span(result.at(0))).second,
          "duplicated packed layout wrapper recording");
    }
    if(recording_owned_forward&&block=="first"&&index+1==plan.at("experimental_owned_forward").at("end_event_exclusive").get<size_t>()){
     need(r.diagnostic_snapshot_io&&r.diagnostic_forward_snapshot&&r.diagnostic_snapshot_transfers.empty(),"snapshot control not prepared or duplicate capture");
     const auto labels=plan.at("experimental_owned_forward").at("output_labels").get<std::vector<uint64_t>>();need(labels.size()==1,"one diagnostic boundary required");
     auto value=r.cells.at(slot.at(labels.at(0)));need(value&&value->device,"snapshot source is not a device tensor");
     auto source=recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(value->tensor)));
     auto destination=recurrent_device_phase::physical(r.diagnostic_forward_snapshot->get_reference_buffer());
     r.diagnostic_snapshot_transfers.push_back({destination,{source},0});
     r.diagnostic_snapshot_io->enqueue_group(0);
    }
    if(recording_owned_forward){
     for(auto id:op.inputs){const auto& v=r.cells.at(id);if(v&&v->device)tt_owned_phase_receipt_cell(id,step_tensor_buffer(step_ttnn_tensor(v->tensor)));}
     for(auto id:op.outputs){const auto& v=r.cells.at(id);if(v&&v->device)tt_owned_phase_receipt_cell(id,step_tensor_buffer(step_ttnn_tensor(v->tensor)));}
    }

    if(op.kind==Kind::Convert&&generated_lookup_sources.count(op.inputs.at(0))&&!building_metadata_only){
     need(result.size()==1&&result.at(0)->device&&getTensorDataType(result.at(0)->tensor)==tt::target::DataType::BFloat16,"generated lookup output port ABI");
     auto*buffer=step_tensor_buffer(step_ttnn_tensor(result.at(0)->tensor));
     const auto shape=getTensorShape(result.at(0)->tensor);uint64_t count=1;for(auto size:shape){need(size>0&&count<=UINT64_MAX/size,"generated lookup extent overflow");count*=size;}
     need(shape.size()==3&&shape.back()==r.device_lookup->width&&count/r.device_lookup->width<=UINT32_MAX,"generated lookup actual shape");
     const uint32_t active_rows=count/r.device_lookup->width;
     const bool evaluation_lookup=evaluation_lookup_sources.count(op.inputs.at(0));
     const uint32_t micro=evaluation_lookup?0:lookup_source_microbatch.at(op.inputs.at(0));
     auto*gather=evaluation_lookup?r.evaluation_gathers.at(evaluation_lookup_sources.at(op.inputs.at(0))).get():
      optimizer_windows?r.window_gathers.at({micro,active_rows}).get():
       active_rows==r.device_lookup->rows?r.device_gather.get():r.geometry_gathers.at(active_rows).get();
     need(buffer&&buffer->buffer_type()==tt::tt_metal::BufferType::DRAM&&buffer->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED&&buffer->size()==r.device_lookup->frame_bytes(active_rows)&&(op.lookup_layout==1||op.lookup_layout==2),"unqualified generated lookup physical port");
     need(buffer->page_size()==(op.lookup_layout==1?r.device_lookup->width*2:2048),"source-discovered lookup physical page differs");
     gather->bind(evaluation_lookup?uint32_t(r.evaluation_counter->address()):r.lookup_counter_address,
      buffer->address(),false,true,op.lookup_layout==1);gather->enqueue();++generated_lookup_HOST_build_calls;
     if(recording_owned_forward&&block=="first"&&micro==0&&plan.value("experimental_retain_input_diagnostic_target",true)){
      need(r.diagnostic_snapshot_io&&r.diagnostic_input_snapshot&&r.diagnostic_input_transfers.empty(),"input snapshot not prepared or duplicate");
      auto source=recurrent_device_phase::physical(buffer);
      auto destination=recurrent_device_phase::physical(r.diagnostic_input_snapshot->get_reference_buffer());
      r.diagnostic_input_transfers.push_back({destination,{source},0});
      const std::string mode=plan.value("experimental_input_boundary_mode",std::string("copy"));
      need(mode=="none"||mode=="barrier"||mode=="copy","unknown input boundary control");
      if(mode!="none")r.diagnostic_snapshot_io->enqueue_group(1);
     }
     if(!recording_owned_forward&&!evaluation_lookup){
      need(warm_lookup_compared_bytes==0,"unexpected extra actual lookup warmup");
      std::vector<uint16_t>expected;uint64_t n=0;
      if(public_training){expected=r.device_lookup->take_public_first_frame_words(active_rows);n=expected.size()*2;}
      else{
       const auto&spec=r.device_lookup->specification();J tape;{std::ifstream f(spec.at("original_tape_authority").at("path").get<std::string>());f>>tape;}
       const auto&gold=spec.at("frames").at(0).at("expected_embedding_words");n=gold.at("bytes");expected.resize(n/2);
       std::ifstream file(tape.at("data").at("path").get<std::string>(),std::ios::binary);need(bool(file),"lookup warm authority missing");file.seekg(gold.at("offset").get<uint64_t>());file.read(reinterpret_cast<char*>(expected.data()),n);need(uint64_t(file.gcount())==n,"lookup warm authority truncated");
      }
      std::vector<uint16_t>actual(n/2);
      if(op.lookup_layout==2)expected=tilize_nfaces<uint16_t>(expected,active_rows,r.device_lookup->width);
      auto*mesh=&device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN);tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
      tt::tt_metal::detail::ReadFromBuffer(*buffer,reinterpret_cast<uint8_t*>(actual.data()));
#ifdef TT_FINETUNE_SDK_PREFLIGHT
      recording_preflight.stage("physical_check_pending/lookup_warm_words");
#else
      need(actual==expected,"source-layout device lookup warm words differ");warm_lookup_compared_bytes=n;
#endif
      need(!r.diagnostic_input_snapshot&&buffer->size()==n,"input snapshot physical extent");
      tt::tt_metal::distributed::DeviceLocalBufferConfig local;local.page_size=buffer->page_size();local.buffer_type=tt::tt_metal::BufferType::DRAM;
      r.diagnostic_input_snapshot=tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=n},local,mesh);
      r.diagnostic_input_expected.resize(n);std::memcpy(r.diagnostic_input_expected.data(),expected.data(),n);r.diagnostic_input_tiled=op.lookup_layout==2;
     }
    }

    if((building_metadata_only||recording_owned_forward)&&literal_producers.count(block)&&literal_producers.at(block).count(index)){
     const auto& region=literal_producers.at(block).at(index);
     need(op.kind==Kind::Submit&&op.binary==region.parent&&r.cells.at(region.source)&&r.cells.at(region.source)->device,
          "compiled activation replay source absent");
     for(auto id:region.targets){
      const auto& target=r.cells.at(id);
      need(target&&target->device&&target!=r.cells.at(region.source)&&r.live,"invalid activation output");
      // r.keep() still owns it through the original CQ completion barrier.
      r.cells.at(id).reset();--r.live;
     }
    }
    if(observe_module518){need(module_clocks518.size()<2*max_profile_sequence518,"module observation capacity exhausted");
     module_clocks518.push_back({module_begin518,ns(),index,op.binary,op.program,step,int(op.kind)});}
    if(keep&&index==completion){
     if(building_metadata_only&&!metadata_completion_keep8205.empty()){
      auto found=metadata_completion_keep8205.find(block);
      need(found!=metadata_completion_keep8205.end(),"compile/load completion keep absent");
      keep=&found->second;
      // Prepared numerical programs have not executed. Drain all genuine
      // uploads/conversions before releasing any dead wrapper generation.
      auto* prep_mesh=&device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN);
      tt::tt_metal::distributed::Finish(prep_mesh->mesh_command_queue(uint8_t(0)));
     }
     const bool observe_completion=!building_metadata_only;
     const auto before=observe_completion&&diagnostic?J(allocated(device)):J(nullptr);const size_t before_cells=r.live;
     r.inflight_inputs.clear();r.inflight_outputs.clear();r.held.clear();r.inflight_cells.clear();
     for(size_t i=0;i<r.cells.size();++i){if((*keep)[i]){if(!variants)need(bool(r.cells[i]),"liveness requires undefined cell");}else if(r.cells[i]){r.cells[i].reset();--r.live;}}
     r.scalars.clear();r.inflight_refs.clear();const size_t after_cells=r.live;
     // Compile/load-only walks must drain uploads and retire dead owners,
     // but only execution or recording contributes a training body.
     if(observe_completion){
      const auto after=diagnostic?J(allocated(device)):J(nullptr);++completed;
      retirements.push_back(J{{"step",step},{"phase",phase},{"before_cells",before_cells},{"after_cells",after_cells},
       {"before_DRAM_bytes",before},{"after_DRAM_bytes",after},{"dynamic_HOST_payload_bytes_after",stats->dynamic}});
      const uint64_t end518=ns();
      timings.push_back(J{{"step",step},{"milliseconds",double(end518-start)/1e6},{"begin_monotonic_ns",start},{"end_monotonic_ns",end518}});
     }
    }
    if(op.evaluation_site>=0&&op.evaluation_observation&&!recording_owned_forward)frame_backings=training_frame_backings;
    max_cells=r.maximum_live;
   }
   complete_owner1680(block,seq.size(),step,tail_readbacks);
  };
  // The private128-byte counter copy is never passed to a numerical module.
  // Its owner is a Run member, so exceptional paths still drain before destroy.
  {
   phase="prepare_private_owner_completion_anchor";
   auto raw=bytes(128,0);std::memcpy(raw->data.data(),scalar_values.data(),128);
   Spec anchor;anchor.shape={32};anchor.stride={1};anchor.item=4;anchor.type=0;anchor.bytes=128;
   r.completion_anchor=convert(creator(raw,anchor,false),scalar_layout,scalar_retain,true);
   ++creators;++adapters;
  }
  // The frame array exists once. Every source creator consumes one role.
  if(event_evaluation&&!plan.at("evaluation_schedule").at("events").empty()){
   auto*mesh=&device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN);
   tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
   tt::tt_metal::distributed::DeviceLocalBufferConfig cfg;cfg.page_size=4096;cfg.buffer_type=tt::tt_metal::BufferType::DRAM;
   r.evaluation_counter=tt::tt_metal::distributed::MeshBuffer::create(
    tt::tt_metal::distributed::ReplicatedBufferConfig{.size=32768},cfg,mesh);
   r.evaluation_counter_backing.assign(8192,0);
   tt::tt_metal::detail::WriteToBuffer(*r.evaluation_counter->get_reference_buffer(),ttsl::Span<const uint8_t>(
    reinterpret_cast<const uint8_t*>(r.evaluation_counter_backing.data()),32768));
   for(size_t frame=0;frame<evaluation_ports.size();++frame){
    if(!frozen_lookup)continue;
    const auto&roles=evaluation_role_maps.at(frame);const auto&specs=evaluation_ports.at(frame);
    const auto found=std::find_if(specs.begin(),specs.end(),[](const Spec&p){return p.role=="input_ids";});
    need(found!=specs.end()&&found->shape.size()==2&&
     ((found->type==14&&found->item==8)||(found->type==12&&found->item==4)),"evaluation event token precision/shape");
    const uint64_t rows=found->bytes/found->item;
    need(rows>0&&rows<=r.device_lookup->rows&&rows%32==0,"evaluation event gather resource geometry");
    const uint64_t token_bytes=((rows*4+4095)/4096)*4096;
    auto tokens=tt::tt_metal::distributed::MeshBuffer::create(
     tt::tt_metal::distributed::ReplicatedBufferConfig{.size=token_bytes},cfg,mesh);
    r.evaluation_token_backings.emplace_back(token_bytes/4,0);auto&words=r.evaluation_token_backings.back();
    const auto&host=r.evaluation_event_backings.at(0).at(frame).at(roles.at("input_ids"));
    for(const auto&event:r.evaluation_event_backings){const auto&other=event.at(frame).at(roles.at("input_ids"));
     need(other->data.size()==host->data.size()&&std::memcmp(other->data.data(),host->data.data(),host->data.size())==0,
      "static held-out gather requires exactly identical event token inputs");
    }
    for(uint64_t row=0;row<rows;++row){int64_t value=0;
     if(found->item==8)std::memcpy(&value,host->data.data()+row*8,8);
     else{int32_t word;std::memcpy(&word,host->data.data()+row*4,4);value=word;}
     need(value>=0&&uint64_t(value)<r.device_lookup->vocab,"evaluation event token outside frozen vocabulary");words[row]=uint32_t(value);
    }
    tt::tt_metal::detail::WriteToBuffer(*tokens->get_reference_buffer(),ttsl::Span<const uint8_t>(
     reinterpret_cast<const uint8_t*>(words.data()),token_bytes));
    for(size_t site=0;site<evaluation_site_frames.size();++site){
     if(evaluation_site_frames.at(site)!=frame)continue;
     const std::string name=plan.at("evaluation_schedule").at("sites").at(site).at("site");
     auto gather=r.device_lookup->module(uint32_t(rows),0,0,false);gather->ids=uint32_t(tokens->address());gather->epochs=1;gather->id_stride_rows=uint32_t(rows);
     gather->bind(uint32_t(r.evaluation_counter->address()),uint32_t(tokens->address()),false,false);gather->enqueue();
     need(r.evaluation_gathers.emplace(name,std::move(gather)).second,"evaluation gather site reused");
    }
    r.evaluation_token_owners.push_back(std::move(tokens));
   }
   tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
  }
  execute(init,"initialization",0,std::numeric_limits<size_t>::max(),nullptr);
  std::cerr<<"NATIVE_HOST_ORIGINAL_SOURCE_BACKING "<<J{{"private_COW_creators",mapped_original_creators8225},{"private_COW_logical_bytes",mapped_original_bytes8225},{"copied_original_bytes",copied_original_bytes8225},{"every_creator_writable_and_independently_owned",true},{"RSS_NOT_logical_bytes",true}}.dump()<<"\n";
  need(plan.contains("experimental_owned_forward"),"isolated forward entry requires explicit closed-phase contract");
  {
   const auto &experiment=plan.at("experimental_owned_forward");
   // Ordinary input data has no precomputed expected training losses. Keep
   // every historical qualification comparison in the original branch; the
   // public boundary only exports completed state and reports its own losses.
   if(public_training){
    need(!plan.contains("experimental_terminal_state_reference")&&!plan.contains("experimental_terminal_state_references"),"public training cannot reuse fixture terminal-state expectations");
    need(plan.at("public_training_contract").at("export_terminal_state")==true,"public training requires complete terminal state export");
   }
   const bool bounded_phi_enabled=plan.contains("experimental_bounded_physical_phi_cycles");
   if(bounded_phi_enabled){need(plan.at("experimental_bounded_physical_phi_cycles").at("contract")=="BOUNDED_L1_EXACT_PHYSICAL_PERMUTATION_V1"&&
    !experiment.value("preallocate_persistent_state_phi_snapshots",false)&&experiment.value("device_reset_prelude_enabled",true),"unqualified bounded physical cycle policy");}
   need(direct_placement||experiment.at("contract")=="EXPLICIT_SOURCE_SCHEDULED_MULTISTEP_OWNED_PROGRAM_V1","unqualified whole-step contract");
   const size_t end=experiment.at("end_event_exclusive");need(end>0&&end<=first.size(),"forward boundary");
   const auto labels=experiment.at("output_labels").get<std::vector<uint64_t>>();need(!labels.empty(),"forward output boundary absent");
   const uint64_t closed_steps=experiment.at("training_steps");need(closed_steps==steps&&
    (public_training?(steps>0&&steps<=16777216):(steps==2||steps==4||steps==24)),"closed evolving step count");
   struct ClosedStep {uint64_t ordinal;std::string block;std::vector<Instruction> code;std::vector<Binding> bindings;std::vector<bool> keep;size_t completion;bool scalar;};
   std::vector<ClosedStep> program_steps;program_steps.reserve(steps);
   program_steps.push_back({1,"first",first,{},first_keep,first_completion,false});
   const bool geometry_variants=direct_placement||plan.contains("geometry_variants")||optimizer_windows||plan.contains("source_execution_variants");
   if(geometry_variants&&!direct_placement){
    const auto&scope=plan.at("experimental_owned_geometry_schedule");const auto&proof=scope.at("exact_source_join_proof");
    need(scope.at("contract")=="SOURCE_PROVEN_PERIODIC_BODIES_WITH_PRIVATE_RESET_PHI_BANKS_V1"&&
     scope.at("arbitrary_unobserved_transitions_admitted")==false&&scope.at("actual_geometry_preserved_without_padded_numerical_work")==true&&
     proof.at("prefix")==startup.size()+1&&proof.at("period")==cycle.size()&&proof.at("observed_steps").get<uint64_t>()>=5&&
     proof.at("all_observed_input_joins").get<uint64_t>()>0&&!proof.at("wrong_phi_negative").get<std::string>().empty()&&
     proof.at("symbolic_observed_expansion_exact")==true&&proof.at("arbitrary_unobserved_transitions_admitted")==false,
     "source geometry schedule has no exact observed carry/negative-control proof");
    const uint64_t witnessed=proof.at("observed_steps");const uint64_t source_start=proof.at("prefix"),source_period=proof.at("period");
    need(witnessed>=source_start+2*source_period||steps<=witnessed,"geometry future execution exceeds its fully observed source scope");
   }
   need(!cycle.empty(),"CAPABILITY_GAP:owned schedule needs an explicit repeating source period");
   need(geometry_variants||(startup.empty()&&cycle.size()==1),"multiple numerical bodies need their explicit geometry contract");
   const bool short_geometry=geometry_variants&&public_training&&plan.contains("public_short_geometry_invocation");
   if(short_geometry){
    const auto&proof=plan.at("public_short_geometry_invocation");
    std::vector<std::string>complete={"first"};for(const auto&v:startup)complete.push_back(v.name);for(const auto&v:cycle)complete.push_back(v.name);
    const size_t count=size_t(steps);need(steps>0&&count<complete.size(),"short geometry invocation is not a strict source prefix");
    const std::vector<std::string>prepared(complete.begin(),complete.begin()+count);
    need(proof.at("contract")=="EXACT_SOURCE_PREFIX_WITH_UNREACHABLE_PROTOTYPES_OMITTED_V1"&&
     proof.at("complete_source_bodies")==complete&&proof.at("prepared_source_bodies")==prepared&&proof.at("actual_updates")==steps&&
     proof.at("source_schedule_and_carry_proof_unchanged")==true&&proof.at("inactive_input_frames_fabricated")==false&&
     (plan.contains("public_optimizer_terminal_owners")||plan.contains("public_typed_optimizer_terminal_owners")),"short geometry source/terminal contract differs");
   }
   const bool direct_fixed_state_transfer=bounded_phi_enabled&&direct_placement&&
    !short_geometry&&startup.empty()&&cycle.size()==1&&!optimizer_windows&&
    !plan.contains("geometry_variants")&&!plan.contains("input_window_variants")&&
    !plan.contains("source_execution_variants")&&!plan.contains("public_input_transport")&&
    !plan.contains("terminal_evaluation")&&!plan.contains("evaluation_schedule")&&
    !plan.contains("checkpoint_schedule")&&plan.value("initial_optimizer_step",uint64_t(0))==0&&
    plan.at("device_schedule").at("mode")=="full_step_resident"&&
    plan.at("device_schedule").at("boundary")=="none_inside_training"&&
    plan.at("experimental_bounded_physical_phi_cycles").contains("direct_fixed_state_pair")&&
    experiment.contains("direct_original_phi_snapshot_cells")&&
    experiment.at("direct_original_phi_snapshot_cells").size()==2&&
    plan.at("experimental_bounded_physical_phi_cycles").at("direct_fixed_state_pair")==
      experiment.at("direct_original_phi_snapshot_cells");
   need(!geometry_variants||((!bounded_phi_enabled||direct_paged_fixed_owners||direct_fixed_state_transfer)&&
                             (short_geometry||steps>=startup.size()+cycle.size()+1)),
        "geometry schedule needs its source prefix and separately owned phi banks");
   for(const auto&body:cycle){
    need(body.dynamic_scalar!=optimizer_inputs_in_body,"source cycle scalar contract differs from its actual optimizer data owner");
    if(optimizer_inputs_in_body){
     for(const auto* list:{&body.enter,&body.repeat})for(const auto& binding:*list)
      need(binding.scalar<0,"data-owned optimizer contains an undeclared external scalar binding");
    }
   }
   for(uint64_t step=2;step<=(short_geometry?steps:1+startup.size()+cycle.size());++step){
    need(variants,"multistep requires explicit source variant schedule");const auto& v=scheduled(step);
    const bool first_occurrence=step<startup.size()+2+cycle.size();
    program_steps.push_back({step,v.name,v.code,first_occurrence?v.enter:v.repeat,v.keep,v.completion,v.dynamic_scalar});
   }
   const size_t source_prefix=1+startup.size();
   auto body_index=[&](uint64_t epoch)->size_t{return epoch<source_prefix?size_t(epoch):source_prefix+(epoch-source_prefix)%cycle.size();};
   std::vector<std::string> epoch_blocks;epoch_blocks.reserve(steps);
   for(uint64_t epoch=0;epoch<steps;++epoch)epoch_blocks.push_back(program_steps.at(body_index(epoch)).block);
   std::vector<native_typed_terminal::Lane> typed_terminal_lanes;
   if(plan.contains("public_typed_optimizer_terminal_owners")){
    need(public_training,"plural typed terminal export is an explicit public source contract");
    const auto&pin=plan.at("public_typed_optimizer_terminal_owners").at("state_layout");
    std::ifstream layout_stream(pin.at("path").get<std::string>());need(bool(layout_stream),"typed source state layout unreadable");
    J source_layout;layout_stream>>source_layout;
    typed_terminal_lanes=native_typed_terminal::validate(plan,source_layout,epoch_blocks.back());
   }
   std::vector<ClosedStep> evaluation_steps;evaluation_steps.reserve(evaluation_code.size());
   std::vector<ClosedStep> prefix_evaluation_steps;
   if(event_evaluation&&!initial_evaluation_code.empty())
    prefix_evaluation_steps.push_back({1,"initial_evaluation",std::move(initial_evaluation_code),{}, {},std::numeric_limits<size_t>::max(),false});
   std::vector<Binding> evaluation_entry;
   if(terminal_evaluation){
    const auto&e=plan.at("terminal_evaluation");
    const auto boundary=e.at("after_optimizer_steps").get<uint64_t>();
    need(boundary<=steps&&(boundary?e.at("entry_body")==epoch_blocks.at(boundary-1):
      direct_initial_eval&&e.at("entry_body")==initial_evaluation_body),
     "evaluation entry is not the actual committed update generation");
    terminal_recordings.at(0).entry=bindings(e.at("entry_bindings"));
    const auto&cycle_rows=plan.at("variant_schedule").at("cycle");
    for(size_t index=1;index<terminal_recordings.size();++index){
     auto&recording=terminal_recordings.at(index);
     if(recording.body==initial_evaluation_body)continue;
     const auto phase=std::find_if(cycle_rows.begin(),cycle_rows.end(),[&](const J&row){return row.at("block")==recording.body;});
     need(phase!=cycle_rows.end(),"alternate held-out recording is missing its final phi");
     recording.entry=bindings(phase->at("final_bindings"));
    }
    for(const auto&recording:terminal_recordings)for(const auto&entry:recording.entry)
     need(entry.scalar<0,"evaluation cannot fabricate optimizer scalar state");
    for(size_t index=0;index<evaluation_code.size();++index){
     const auto&frame=*terminal_frames.at(index);const std::string block=frame.at("block");
     const size_t completion=frame.at("completion_index");
     need(block.rfind("terminal_evaluation_",0)==0&&completion+1==evaluation_code.at(index).size()&&
      evaluation_code.at(index).back().kind==Kind::Read,"evaluation requires its one final original scalar");
     const auto&entry=terminal_recordings.at(index/terminal_frames_per_event).entry;
     evaluation_steps.push_back({steps+1,block,std::move(evaluation_code.at(index)),
      index%terminal_frames_per_event==0?entry:std::vector<Binding>{}, {},completion,false});
    }
   }
   if(event_evaluation){
    for(auto&code:evaluation_code){
     need(!code.empty()&&code.back().kind==Kind::Read&&code.back().evaluation_observation,"terminal event lacks its actual final scalar");
     const auto&site=plan.at("evaluation_schedule").at("sites").at(code.back().evaluation_site);
     const std::string block=site.at("block");const size_t completion=code.size()-1;
     evaluation_steps.push_back({steps+1,block,std::move(code),{}, {},completion,false});
    }
    if(!evaluation_steps.empty()){
     const auto&schedule=plan.at("variant_schedule");const auto&last=epoch_blocks.back();
     if(last=="first")evaluation_entry=bindings(schedule.at("startup_final_bindings_by_step").at("1"));
     else{
      bool found=false;for(const auto&row:schedule.at("startup"))if(row.at("block")==last){
       evaluation_entry=bindings(schedule.at("startup_final_bindings_by_step").at(std::to_string(steps)));found=true;}
      for(const auto&row:schedule.at("cycle"))if(row.at("block")==last){evaluation_entry=bindings(row.at("final_bindings"));found=true;}
      need(found,"evaluation final entry lacks a Source-proven completed generation");
     }
    }
   }
   uint64_t expected_step_modules=0,total_source_events=0;
   for(const auto& step:program_steps){need(step.completion+1==step.code.size()&&step.code.back().kind==Kind::Read,"only original terminal scalar loss may be deferred");
    total_source_events+=step.code.size();for(const auto& op:step.code)if(op.kind==Kind::Submit)++expected_step_modules;
   }
   std::vector<Instruction> forward(first.begin(),first.begin()+end);
   const auto state_labels=experiment.at("optimizer_state_cells").get<std::vector<uint64_t>>();
   need(!state_labels.empty(),"original physical optimizer output identities absent");
   for(const auto &op:forward)need(op.kind!=Kind::Read,"HOST read inside closed forward");
   auto* mesh=&device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN);
   auto initial_cells=r.cells;const auto initial_live=r.live;
   std::vector<std::vector<Backing>> input_tape_backings=std::move(public_input_backings);input_tape_backings.reserve(steps);
   if(!public_training)for(uint64_t step=1;step<=steps;++step){
    ModularHostFrame238 frame{};need(provider(step,context,&frame)==0,"prelaunch actual input frame failed");++provider_calls;
    const auto*abi=frame_abi(step);const auto&actual_ports=abi?abi->ports:ports;
    modular_host_238::validate(frame,abi?abi->expected.data():expected_ports.data(),actual_ports.size(),abi?abi->bytes:expected_frame_bytes);
    std::vector<Backing> values(total_role_count);for(size_t i=0;i<actual_ports.size();++i){auto b=bytes(actual_ports[i].bytes,step);const size_t global=abi&&!abi->active_global_roles.empty()?abi->active_global_roles[i]:i;if(!generated_lookup_roles.count(int(global)))std::memcpy(b->data.data(),frame.ports[i].data,b->data.size());else ++ignored_HOST_embedding_frames;values[global]=std::move(b);}input_tape_backings.push_back(std::move(values));
   }
   const auto input_backings=input_tape_backings.front();frame_backings=input_backings;
   auto execute_initial_evaluation=[&](){for(const auto&step:prefix_evaluation_steps)
    execute(step.code,step.block,step.ordinal,step.completion,nullptr);};
   auto execute_evaluation_metadata=[&](size_t recording){
    if(evaluation_steps.empty())return;
    bind(terminal_evaluation?terminal_recordings.at(recording).entry:evaluation_entry);
    const size_t start=terminal_evaluation?recording*terminal_frames_per_event:0;
    const size_t end=terminal_evaluation?start+terminal_frames_per_event:evaluation_steps.size();
    for(size_t index=start;index<end;++index){
     const auto&step=evaluation_steps.at(index);if(terminal_evaluation)frame_backings=r.evaluation_input_backings.at(index-start);
     execute(step.code,step.block,step.ordinal,step.completion,nullptr);
    }
   };
   auto prepare_training_metadata=[&](){
    execute_initial_evaluation();
    if(direct_initial_eval){
     execute_evaluation_metadata(initial_recording->second);
     tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
     r.inflight_inputs.clear();r.inflight_outputs.clear();r.held.clear();
     r.inflight_cells.clear();r.inflight_refs.clear();
     r.cells=initial_cells;r.live=initial_live;
    }
    for(const auto&step:program_steps){
     frame_backings=input_tape_backings.at(std::min(step.ordinal,steps)-1);
     if(step.scalar)scalars_for(step.ordinal);if(step.ordinal>1)bind(step.bindings);
     execute(step.code,step.block,step.ordinal,step.completion,&step.keep);
     auto recording=recording_for_body.find(step.block);
     if(evaluation_steps.empty()||(terminal_evaluation?recording==recording_for_body.end():step.block!=program_steps.back().block))continue;
     const size_t index=terminal_evaluation?recording->second:0;
     if(step.block==program_steps.back().block){execute_evaluation_metadata(index);continue;}
     // Prepare at the live completion frontier and retire the inference
     // preparation before advancing to the next training body.
     auto training_cells=r.cells;const auto training_live=r.live;
     execute_evaluation_metadata(index);
     tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
     r.inflight_inputs.clear();r.inflight_outputs.clear();r.held.clear();
     r.inflight_cells.clear();r.inflight_refs.clear();
     r.cells=std::move(training_cells);r.live=training_live;
    }
   };
   tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0))); // drain genuine initialization before suppressing HOST cuts
   // Read 32 bank-aligned groups spread over the actual packed optimizer
   // destination. This is a bounded mutation sanity check,not an AdamW oracle.
   struct StateSample {uint64_t label,address,bytes,page,per_bank_bytes;std::vector<uint64_t> groups;std::vector<std::byte> words;};
   const auto actual_banks=getMemoryView(device).at(MemoryBufferType::DRAM).numBanks;
   auto install_workspace_offsets=[&](const char* field){
    const auto& p=plan.at(field);
    need(p.at("contract")=="SOURCE_BOUND_FIXED_OFFSETS_ONLY_V1"&&p.at("no_lifetime_alias_math_or_capacity_change")==true,
     "unqualified offset compilation");
    std::ifstream input(p.at("offset_plan").at("path").get<std::string>());
    need(bool(input),"offset plan missing");J offsets;input>>offsets;
    tt_owned_phase_workspace_set_offset_plan(offsets.dump().c_str());
   };
   auto reserve_workspace_segments=[&](uint64_t remaining,uint64_t reserve_per_bank){
    while(remaining>=4096){
     const auto current=getMemoryView(device).at(MemoryBufferType::DRAM);
     need(current.numBanks==actual_banks&&current.totalBytesFreePerBank>=reserve_per_bank,
          "workspace reserve accounting mismatch");
     const uint64_t span=std::min<uint64_t>(remaining,current.largestContiguousBytesFreePerBank)/4096*4096;
     if(span<4096)break;
     tt_owned_phase_workspace_add_segment(span);remaining-=span;
    }
   };
   auto preserve_cached_reshape_span=[&](const J& policy,uint64_t safety_per_bank,
       uint64_t minimum_scratch_per_bank)->std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>{
    if(!policy.contains("cached_reshape_headroom"))return {};
    const auto& bound=policy.at("cached_reshape_headroom");
    need(bound.at("contract")=="INTERLEAVED_TILED_RESHAPE_COMPILED_CALL_BOUND_V1",
     "unsupported cached reshape map resource contract");
    const auto alignment=bound.at("dram_alignment_bytes").get<uint64_t>();
    const auto& classes=bound.at("map_classes");
    need(alignment&&classes.is_array()&&!classes.empty(),"invalid cached reshape map resource classes");
    uint64_t total=0,previous=0;
    for(const auto& entry:classes){
     need(entry.is_array()&&entry.size()==2,"invalid cached reshape map resource row");
     const auto bytes=entry.at(0).get<uint64_t>(),calls=entry.at(1).get<uint64_t>();
     need(bytes>previous&&bytes%alignment==0&&calls>0&&calls<=(UINT64_MAX-total)/bytes,
      "invalid cached reshape allocation extent");
     total+=bytes*calls;previous=bytes;
    }
    need(total==bound.at("upper_bound_per_bank_bytes")&&total<=UINT64_MAX-4095,
     "cached reshape map extent differs from its compiled call bound");
    const auto extent=(total+4095)/4096*4096;
    const auto memory=getMemoryView(device).at(MemoryBufferType::DRAM);
    const auto mesh_view=tt::tt_metal::detail::GetMemoryView(mesh,tt::tt_metal::BufferType::DRAM);
    tt::tt_metal::Allocator allocator(mesh->allocator_impl().get());
    const bool fits=actual_banks&&memory.numBanks==actual_banks&&mesh_view.num_banks==actual_banks&&
     allocator.get_alignment(tt::tt_metal::BufferType::DRAM)==alignment&&
     mesh_view.total_bytes_free_per_bank==memory.totalBytesFreePerBank&&
     mesh_view.largest_contiguous_bytes_free_per_bank==memory.largestContiguousBytesFreePerBank&&
     extent<=UINT64_MAX/actual_banks&&memory.largestContiguousBytesFreePerBank>=extent&&
     memory.totalBytesFreePerBank>=extent&&memory.totalBytesFreePerBank-extent>=safety_per_bank&&
     memory.largestContiguousBytesFreePerBank-extent>=minimum_scratch_per_bank&&
     memory.totalBytesFreePerBank-extent-safety_per_bank>=minimum_scratch_per_bank;
    std::cerr<<"CACHED_RESHAPE_MAP_HEADROOM "<<J{{"reserved",fits},{"banks",actual_banks},
     {"upper_bound_per_bank_bytes",total},{"placeholder_per_bank_bytes",extent},
     {"largest_free_per_bank",memory.largestContiguousBytesFreePerBank},
     {"minimum_scratch_per_bank",minimum_scratch_per_bank},
     {"scratch_lifetimes_unchanged",true},{"cache_sharing_credit",false}}.dump()<<"\n";
    // The bound makes no sharing assumption. An unplaceable bound cannot
    // reject a request whose actual cached owners can still fit.
    if(!fits)return {};
    tt::tt_metal::distributed::DeviceLocalBufferConfig geometry;
    geometry.page_size=4096;geometry.buffer_type=tt::tt_metal::BufferType::DRAM;
    auto holder=tt::tt_metal::distributed::MeshBuffer::create(
     tt::tt_metal::distributed::ReplicatedBufferConfig{.size=extent*actual_banks},geometry,mesh);
    need(holder->get_reference_buffer()->aligned_size_per_bank()==extent,
     "cached reshape span changed its physical bank extent");
    return holder;
   };
   auto export_typed_lane=[&](const native_typed_terminal::Lane&lane,const Value&value,
      const std::string&suffix,uint64_t completed,bool terminal)->J{
     need(value&&value->device,"typed completed source owner missing");
     auto*raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));
     const auto type=getTensorDataType(value->tensor);
     need(type==(lane.itemsize==4?tt::target::DataType::Float32:tt::target::DataType::BFloat16)&&
       getTensorShape(value->tensor)==lane.shape,"typed terminal actual precision/shape differs from original source");
     need(raw&&raw->page_size()==lane.page_bytes&&raw->buffer_type()==tt::tt_metal::BufferType::DRAM&&
       raw->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED&&raw->size()==lane.bytes&&
       raw->aligned_size_per_bank()*actual_banks==lane.bytes,"typed terminal physical layout/bank padding not fully represented");
     ExclusiveWords saved((std::string(word_path)+suffix).c_str());
     constexpr uint64_t maximum_chunk=8*1024*1024;
     const uint64_t bank_group=actual_banks*lane.page_bytes;
     const uint64_t chunk_bytes=(maximum_chunk/bank_group)*bank_group;
     need(chunk_bytes>0&&lane.bytes%bank_group==0,"typed terminal chunk has no full actual bank group");
     for(uint64_t offset=0;offset<lane.bytes;){
      const uint64_t count=std::min<uint64_t>(chunk_bytes,lane.bytes-offset);
      need(offset%bank_group==0&&count%bank_group==0,"typed terminal chunk bank phase differs");
      auto view=tt::tt_metal::Buffer::create(raw->device(),uint64_t(raw->address())+offset/actual_banks,
        count,lane.page_bytes,tt::tt_metal::BufferType::DRAM);
      std::vector<std::byte>observed(count);
      tt::tt_metal::detail::ReadFromBuffer(*view,reinterpret_cast<uint8_t*>(observed.data()));
      native_typed_terminal::finite_words(observed,lane.itemsize);saved.append(observed);offset+=count;
     }
     saved.durable();
     J receipt={{"lane",lane.lane},{"state_label",lane.label},{"tensor_key",lane.tensor_key},
       {"parameter_names",lane.parameter_names},{"dtype",lane.dtype},{"shape",lane.shape},
       {"file",std::filesystem::path(word_path).filename().string()+suffix},{"steps",completed},{"bytes",lane.bytes},
       {"layout",lane.itemsize==4?"TILE32_FACE16_FP32_WORDS":"TILE32_FACE16_BF16_WORDS"},
       {"itemsize",lane.itemsize},{"data_type_enum",lane.data_type_enum},{"physical_page_bytes",lane.page_bytes},
       {"all_physical_words_finite",true},{"includes_internal_rank_parameter_and_moment_padding",true},
       {"independent_numerical_acceptance",false}};
     receipt[terminal?"observed_after_real_terminal_CQ_completion":"observed_after_real_CQ_completion"]=true;
     return receipt;
   };
   auto sample_value=[&](uint64_t label,const Value& value){
    need(value&&value->device,"optimizer sample is not a real device owner");
    auto* raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));need(raw&&raw->buffer_type()==tt::tt_metal::BufferType::DRAM
     &&raw->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED,"unlowered optimizer sample layout");
    const uint64_t pages=raw->num_pages(),page=raw->page_size();
    need(actual_banks>0&&pages>0&&page>0&&page<=4096&&page%4==0&&
     pages<=UINT64_MAX/page&&raw->size()==pages*page&&raw->aligned_page_size()>=page,
     "packed-state sample bounded physical page geometry");
    const uint64_t groups=1+(pages-1)/actual_banks;
    StateSample out{label,raw->address(),raw->size(),page,raw->aligned_size_per_bank()};
    const uint64_t count=std::min<uint64_t>(32,groups);out.words.reserve(count*actual_banks*page);
    for(uint64_t i=0;i<count;++i){const auto group=count==1?0:i*(groups-1)/(count-1);out.groups.push_back(group);
     const auto bank_address=uint64_t(raw->address())+group*raw->aligned_page_size();
     need(bank_address<=std::numeric_limits<uint32_t>::max(),"sample address overflow");
     need(group<=UINT64_MAX/actual_banks&&group*actual_banks<pages,"sample page group overflow");
     const uint64_t valid_pages=std::min<uint64_t>(actual_banks,pages-group*actual_banks);
     need(group<=UINT64_MAX/raw->aligned_page_size()&&
      group*raw->aligned_page_size()<=raw->aligned_size_per_bank()&&
      raw->aligned_page_size()<=raw->aligned_size_per_bank()-group*raw->aligned_page_size(),
      "state sample exceeds its physical per-bank owner");
     auto view=tt::tt_metal::Buffer::create(raw->device(),bank_address,valid_pages*page,page,tt::tt_metal::BufferType::DRAM);
     const auto offset=out.words.size();out.words.resize(offset+valid_pages*page);
     tt::tt_metal::detail::ReadFromBuffer(*view,reinterpret_cast<uint8_t*>(out.words.data()+offset));
    }return out;
   };
   auto sample_state=[&](uint64_t label){return sample_value(label,r.cells.at(slot.at(label)));};
   // A tiled tensor may end in a partial DRAM bank group. Preserve every
   // tensor page; allocator alignment outside raw->size() is not AdamW state.
   auto require_public_state_extent=[&](auto* raw,uint64_t extent,uint64_t page){
    need(raw&&actual_banks>0&&page>0&&extent>0&&extent%page==0,
     "public state has no complete tensor pages");
    const uint64_t pages=extent/page,groups=1+(pages-1)/actual_banks;
    need(raw->size()==extent&&raw->num_pages()==pages&&raw->page_size()==page&&
     raw->aligned_page_size()==page&&groups<=UINT64_MAX/page&&
     raw->aligned_size_per_bank()==groups*page,
     "public state tensor pages differ from their physical bank owners");
   };
   auto require_public_state_chunk=[&](auto* raw,uint64_t extent,uint64_t page,uint64_t offset,uint64_t count){
    require_public_state_extent(raw,extent,page);
    need(actual_banks<=UINT64_MAX/page,"public state bank span overflow");
    const uint64_t span=actual_banks*page;
    need(offset<=extent&&count>0&&count<=extent-offset&&offset%span==0&&count%page==0&&
     (count%span==0||count==extent-offset),"public state chunk bank phase differs");
    const uint64_t groups=1+(count/page-1)/actual_banks,start=offset/actual_banks;
    need(groups<=UINT64_MAX/page&&start<=raw->aligned_size_per_bank()&&
     groups*page<=raw->aligned_size_per_bank()-start,
     "public state chunk exceeds its physical per-bank owner");
   };
   // Include terminal-role buffers that genuinely exist in initialization.
   // Do not turn an undefined future output into an accepted initial owner.
   std::set<uint64_t> observed_initial_state_labels(state_labels.begin(),state_labels.end());
   for(auto label:experiment.at("final_optimizer_state_cells").get<std::vector<uint64_t>>()){
    auto found=slot.find(label);
    if(found!=slot.end()&&initial_cells.at(found->second)&&initial_cells.at(found->second)->device)
     observed_initial_state_labels.insert(label);
   }
   std::vector<StateSample> initial_state_samples;
   for(auto label:observed_initial_state_labels)initial_state_samples.push_back(sample_value(label,initial_cells.at(slot.at(label))));
   J initial_owner_observations=J::array();
   for(const auto&item:initial_state_samples)initial_owner_observations.push_back(J{{"label",item.label},{"address",item.address},{"physical_bytes",item.bytes},{"page_bytes",item.page},{"per_bank_bytes",item.per_bank_bytes},{"sample_bytes",item.words.size()}});
   std::cerr<<"OBSERVED_INITIAL_PACKED_OWNERS "<<initial_owner_observations.dump()<<"\n";
   J initial_state_exports=nullptr;
   if(plan.contains("public_initial_state_audit")){
    need(public_training,"initial optimizer audit requires its explicit public invocation contract");
    const auto pin=native_initial_audit::source_pin(plan);
    std::ifstream source_stream(pin.at("path").get<std::string>());need(bool(source_stream),"initial source layout unreadable");
    J source_layout;source_stream>>source_layout;
    const auto initial_owners=native_initial_audit::validate(plan,source_layout,typed_terminal_lanes);
    const auto clocks=native_initial_audit::clocks(plan);J lanes=J::array();
    for(const auto&owner:initial_owners){
     auto lane=owner.lane;Value value;
     // Only original initialization outputs already ready at this CQ boundary.
     // Never execute a first-step conversion or select a future terminal alias.
     for(const auto label:owner.candidates){
      const auto found=slot.find(label);
      if(found!=slot.end()&&initial_cells.at(found->second)&&initial_cells.at(found->second)->device){
       lane.label=label;value=initial_cells.at(found->second);break;
      }
     }
     need(bool(value),"CAPABILITY_GAP:original initialized state has no completed physical device view");
     const auto suffix=".INITIAL_STATE.lane_"+std::to_string(lane.lane)+".bin";
     auto row=export_typed_lane(lane,value,suffix,clocks.first,false);
     row["initialized_source_root"]=owner.initialized_root;row["original_merge_input"]=owner.merge_input;
     row["invocation_generation"]=0;row["initial_optimizer_step"]=clocks.first;row["initial_micro_step"]=clocks.second;
     lanes.push_back(std::move(row));
    }
    // The index is durable only when every original p/m/v lane is durable.
    // Partial raw exports remain failed evidence, never a complete initial audit.
    initial_state_exports=J{{"contract","SOURCE_COMPLETED_INITIAL_OPTIMIZER_WORDS_V1"},{"state_layout",pin},
      {"invocation_generation",0},{"initial_optimizer_step",clocks.first},{"initial_micro_step",clocks.second},
      {"observed_after_real_initialization_CQ_completion",true},{"observed_before_metadata_preparation_and_forward",true},
      {"all_numerical_owners_retained",true},{"all_physical_words_finite",true},{"maximum_chunk_bytes",8*1024*1024},
      {"independent_numerical_acceptance",false},{"lanes",lanes}};
    ExclusiveWords receipt((std::string(word_path)+".INITIAL_STATES.json").c_str());
    const auto text=initial_state_exports.dump(2)+"\n";std::vector<std::byte>payload(text.size());
    std::memcpy(payload.data(),text.data(),text.size());receipt.append(payload);receipt.durable();
    const auto parent=std::filesystem::path(word_path).parent_path();
    const int directory=open((parent.empty()?std::filesystem::path("."):parent).c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    need(directory>=0,"initial audit directory open failed");const int synced=fsync(directory);close(directory);
    need(synced==0,"initial audit directory fsync failed");
   }
   const auto before_prepare_submissions=tt_owned_phase_submissions();
   const char* metadata_offsets="experimental_stock_metadata_workspace_offsets";
   const bool use_metadata_offsets=plan.contains(metadata_offsets);
   bool metadata_DRAM_routed=false;
   bool planned_metadata_offsets=false;
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
   size_t metadata_walk=0;
   auto plan_metadata_walk=[&](bool existing){
    planned_metadata_offsets=recording_placement.install_metadata(existing,tt_owned_phase_workspace_set_offset_plan);
#ifdef TT_FINETUNE_SDK_PREFLIGHT
    recording_preflight.stage("metadata_begin/"+std::to_string(metadata_walk+1));
#endif
   };
   auto finish_metadata_walk=[&](){
    const auto file=std::string(word_path)+".metadata-"+std::to_string(++metadata_walk)+".json";
    need(!std::filesystem::exists(file),"metadata receipts already exist");
    std::ofstream output(file);
    const auto summary=J::parse(tt_owned_phase_workspace_summary());
    output<<summary.dump()<<std::endl;
    need(output.good(),"metadata lifetime receipts unavailable");
    recording_placement.check_metadata(summary);
#ifdef TT_FINETUNE_SDK_PREFLIGHT
    recording_preflight.stage("metadata_end/"+std::to_string(metadata_walk));
#endif
   };
#endif
   auto end_metadata_routing=[&](){
    if(metadata_DRAM_routed){
     tt_owned_phase_workspace_metadata_DRAM(0,nullptr);
     metadata_DRAM_routed=false;
    }
   };
   auto restore_stock_metadata_owners=[&](){
    r.inflight_inputs.clear();r.inflight_outputs.clear();r.held.clear();r.inflight_cells.clear();r.inflight_refs.clear();
    r.cells=initial_cells;r.live=initial_live;frame_backings=input_backings;r.scalars.clear();
    if(stock_loss_allocation_bytes){
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
     finish_metadata_walk();
#endif
     tt_owned_phase_workspace_finish_metadata(use_metadata_offsets||planned_metadata_offsets);
     planned_metadata_offsets=false;
     stock_loss_allocation_bytes=0;
     r.owned_phase_workspace.reset();
    }
   };
   building_metadata_only=true;tt_owned_phase_prepare_only_on_mesh(1,mesh);
   try{
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> cached_reshape_span;
    need(!use_metadata_offsets||plan.contains("original_stock_loss_metadata_workspace"),
     "metadata offsets require their owning compile/load workspace");
    if(plan.contains("original_stock_loss_metadata_workspace")){
     const auto& policy=plan.at("original_stock_loss_metadata_workspace");
     const bool complete=policy.at("contract")=="ORIGINAL_PREPARATION_DRAM_WORKSPACE_V1";
     need(direct_placement&&public_training&&program_steps.size()==2&&
      plan.at("device_schedule").at("mode")=="full_step_resident"&&
      (complete||policy.at("contract")=="ORIGINAL_STOCK_LOSS_METADATA_WORKSPACE_V1"),"unqualified metadata workspace");
     const auto banks=policy.at("banks").get<uint32_t>();
     const auto per_bank=policy.at("per_bank_bytes").get<uint64_t>();
     const auto slots=policy.at("slot_count").get<uint64_t>();
     const auto bytes=policy.at("allocation_bytes").get<uint64_t>();
     need(banks&&banks==actual_banks&&per_bank&&per_bank%4096==0&&per_bank<=UINT64_MAX/banks&&
      bytes==banks*per_bank&&slots>=2&&slots<=UINT64_MAX/per_bank&&policy.at("page_bytes")==4096,
      "stock loss workspace request differs from its actual bank geometry");
     const auto& sites=policy.at("sites");
     need(sites.is_array()&&sites.size()>=program_steps.size()&&
          (!complete||sites.size()==program_steps.size()),"metadata workspace seed count");
     for(size_t cursor=0;cursor<sites.size();++cursor){
      const auto& site=sites.at(cursor);
      const auto step=std::find_if(program_steps.begin(),program_steps.end(),[&](const auto& row){
       return site.at("block")==row.block;
      });
      need(step!=program_steps.end(),"stock loss workspace body changed");
      const auto index=site.at("event").get<size_t>();const auto binary=site.at("binary").get<uint64_t>();
      need(index<step->completion&&index<step->code.size()&&step->code[index].kind==Kind::Submit&&
       step->code[index].program==0&&step->code[index].binary==binary,"stock loss workspace site changed");
      std::vector<uint64_t> classes{4096,bytes};
      if(cursor<program_steps.size()){
       need(step==program_steps.begin()+cursor&&!site.contains("classes"),
        "stock loss workspace seeds must retain body order and allocation class");
      }else{
       const auto seed=std::distance(program_steps.begin(),step);
       need(index>sites.at(size_t(seed)).at("event").get<size_t>(),"stock loss workspace consumer precedes loss output");
       if(site.contains("classes")){
        const auto& receipts=site.at("classes");
        need(receipts.is_array(),"invalid private metadata allocation classes");
        classes.clear();
        std::set<std::pair<uint64_t,uint64_t>> seen;
        for(const auto& entry:receipts){
         const auto page=entry.at("page_bytes").get<uint64_t>();
         const auto size=entry.at("allocation_bytes").get<uint64_t>();
         need((page==2048||page==4096)&&size&&size<=bytes&&size%(uint64_t(4096)*banks)==0&&
          seen.emplace(page,size).second,"invalid private metadata allocation class");
         classes.push_back(page);
         classes.push_back(size);
        }
        need(seen.count({4096,bytes}),"private metadata allocation classes lost the loss plane");
       }
      }
      need(complete||stock_loss_sites.emplace(std::make_pair(step->block,index),std::move(classes)).second,
       "duplicate stock loss workspace site");
     }
     const auto reserve=experiment.at("actual_allocator_safety_reserve_bytes").get<uint64_t>();
     const auto reserve_per_bank=reserve/banks+(reserve%banks!=0);
     const auto minimum_capacity=per_bank*slots;
     if(complete)cached_reshape_span=preserve_cached_reshape_span(policy,reserve_per_bank,minimum_capacity);
     const auto memory=getMemoryView(device).at(MemoryBufferType::DRAM);
     const auto mesh_memory=tt::tt_metal::detail::GetMemoryView(mesh,tt::tt_metal::BufferType::DRAM);
     // The early arena covers the compile/load walk only. Its root retires
     // before the guarded command and recurrent workspace reservations.
     const auto budget=memory.totalBytesFreePerBank>reserve_per_bank
      ?memory.totalBytesFreePerBank-reserve_per_bank:0;
     const auto capacity=complete
      ?std::min<uint64_t>(budget,memory.largestContiguousBytesFreePerBank)/4096*4096
      :minimum_capacity;
     const bool fits=memory.numBanks==banks&&mesh_memory.num_banks==banks&&
      mesh_memory.total_bytes_free_per_bank==memory.totalBytesFreePerBank&&
      mesh_memory.largest_contiguous_bytes_free_per_bank==memory.largestContiguousBytesFreePerBank&&
      capacity>=minimum_capacity&&capacity<=memory.largestContiguousBytesFreePerBank&&capacity<=budget;
     need(!use_metadata_offsets||(complete&&fits),"fixed metadata offsets require compatible owned DRAM roots");
     if(fits){
      phase="reserve_stock_loss_metadata_workspace";
      r.owned_phase_workspace=std::shared_ptr<void>(tt_owned_phase_workspace_open(mesh,banks,capacity),
       tt_owned_phase_workspace_close);
      stock_loss_allocation_bytes=bytes;
      if(complete){
       reserve_workspace_segments(budget-capacity,reserve_per_bank);
       std::cerr<<"METADATA_DRAM_SEGMENT_RESERVATIONS "<<tt_owned_phase_workspace_summary()<<"\n";
       if(use_metadata_offsets)install_workspace_offsets(metadata_offsets);
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
       plan_metadata_walk(use_metadata_offsets);
#endif
       tt_owned_phase_workspace_metadata_DRAM(1,policy.at("cached_HOST_literal_functions").dump().c_str());
       metadata_DRAM_routed=true;
      }
     }
     std::cerr<<"STOCK_LOSS_METADATA_WORKSPACE "<<J{{"reserved",fits},{"banks",banks},{"per_bank_bytes",capacity},
      {"free_per_bank",memory.totalBytesFreePerBank},{"largest_free_per_bank",memory.largestContiguousBytesFreePerBank},
      {"all_owned_interleaved_DRAM_in_both_bodies",complete&&fits},{"safety_reserve_global_bytes",reserve},
      {"allocation_class_bytes",bytes},{"slot_count",slots}}.dump()<<"\n";
    }
    // Leave the physical span available to the SDK before it materializes
    // the persistent cache owners. The scratch segments cannot claim it.
    cached_reshape_span.reset();
    prepare_training_metadata();
    if(use_metadata_offsets){
     const auto workspace=J::parse(tt_owned_phase_workspace_summary());
     need(workspace.at("fixed_offset_matched_requests")==plan.at(metadata_offsets).at("planned_requests"),
      "metadata preparation did not replay the verified allocation prefix");
    }
   }
   catch(...){
    const auto original_failure=std::current_exception();
    try{
     end_metadata_routing();
     tt_owned_phase_prepare_only_on_mesh(0,mesh);
     if(stock_loss_allocation_bytes)restore_stock_metadata_owners();
    }
    catch(...){r.close_failed=true;scope_owners_quarantined=true;
     const auto cleanup_failure=std::current_exception();
     try{std::rethrow_exception(cleanup_failure);}
     catch(const std::exception& error){std::cerr<<"STOCK_METADATA_PREPARATION_CLEANUP "<<error.what()<<"\n";}
     catch(...){}
     std::cerr<<"STOCK_METADATA_PREPARATION_DRAIN_FAILED_OWNERS_QUARANTINED;NO_FURTHER_HARDWARE\n";
     std::rethrow_exception(original_failure);
    }
    building_metadata_only=false;
    failed_stock_metadata_walk=tt_owned_phase_submissions()==before_prepare_submissions;
    std::rethrow_exception(original_failure);
   }
   try{
    end_metadata_routing();
    tt_owned_phase_prepare_only_on_mesh(0,mesh);building_metadata_only=false;
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
   }catch(...){
    r.close_failed=true;scope_owners_quarantined=true;
    std::cerr<<"STOCK_METADATA_PREPARATION_DRAIN_FAILED_OWNERS_QUARANTINED;NO_FURTHER_HARDWARE\n";
    throw;
   }
   need(tt_owned_phase_prepared_programs()>0&&tt_owned_phase_submissions()==before_prepare_submissions,
        "compile/load-only preparation submitted numerical work");
   std::cerr<<"PREPARATION_CACHE_SCOPE "<<tt_owned_phase_preparation_cache_summary()<<"\n";
   const auto private_L1_preparation=J::parse(tt_owned_phase_L1_preparation_summary());
   std::cerr<<"PRIVATE_L1_PREPARATION_REQUESTS "<<private_L1_preparation.dump()<<"\n";
   // Only GlobalTensorCache owns consteval TENSOR values. Those unexecuted
   // outputs were quarantined and discarded above. Binary::ProgramDescCache
   // instead holds numerical PROGRAM DESCRIPTORS and its pointer participates
   // in the SDK program hash. Preserve it and the Binary/mapped Flatbuffer.
   // The unchanged SDK overrideArgs refreshes addresses/CB bindings for new
   // inputs. Reloading Binary here would invalidate prepared code identity.
   try{restore_stock_metadata_owners();}
   catch(...){
    if(stock_loss_allocation_bytes){
     r.close_failed=true;scope_owners_quarantined=true;
     std::cerr<<"STOCK_METADATA_WORKSPACE_OWNERS_QUARANTINED;NO_FURTHER_HARDWARE\n";
    }
    throw;
   }
   execute_initial_evaluation();
   checking_warm_forward=plan.contains("experimental_compile_load_lifetimes")&&
    plan.at("experimental_compile_load_lifetimes").value("synchronized_warm_forward_completion_lifetimes",false);
   if(checking_warm_forward)need(metadata_owner_points8205.count("first")>0,"missing verified warm forward owner points");
   execute(forward,"first",1,std::numeric_limits<size_t>::max(),nullptr,&labels);
   checking_warm_forward=false;
   std::vector<std::vector<std::byte>> warm_outputs;
   for(auto label:labels){need(bool(r.cells.at(slot.at(label))),"warm boundary cell absent");warm_outputs.push_back(blocking_words(r.cells.at(slot.at(label))->tensor));}
   tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
   need(warm_outputs.size()==1,"prepared control requires explicit one-port prior authority");
   std::vector<std::byte> prior_data;
   if(public_training){
    prior_data=warm_outputs.at(0); // Ownership/copy control only; never an accuracy oracle.
   }else{
    const auto prior=experiment.at("prior_qualified_forward_words").get<std::string>();
    std::ifstream prior_words(prior,std::ios::binary);need(bool(prior_words),"prior forward words missing");
    prior_data.resize(warm_outputs.at(0).size());prior_words.read(reinterpret_cast<char*>(prior_data.data()),prior_data.size());
    need(size_t(prior_words.gcount())==prior_data.size()&&prior_words.peek()==std::ifstream::traits_type::eof(),"prior forward word extent");
    compare(warm_outputs.at(0),prior_data.data(),prior_data.size());
   }
   const bool retain_input_diagnostic_target=frozen_lookup&&plan.value("experimental_retain_input_diagnostic_target",true);
   need(!frozen_lookup||retain_input_diagnostic_target||plan.value("experimental_input_boundary_mode",std::string("copy"))=="none","released diagnostic target requires no input copy or barrier");
   if(!retain_input_diagnostic_target)r.diagnostic_input_snapshot.reset();
   std::vector<std::byte> diagnostic_expected_snapshot=prior_data;bool diagnostic_snapshot_is_tiled=false;uint32_t diagnostic_snapshot_item=0;
   {
    auto* raw=step_tensor_buffer(step_ttnn_tensor(r.cells.at(slot.at(labels.at(0)))->tensor));
    const auto shape=getTensorShape(r.cells.at(slot.at(labels.at(0)))->tensor);
    const auto dtype=getTensorDataType(r.cells.at(slot.at(labels.at(0)))->tensor);
    need(dtype==tt::target::DataType::BFloat16||dtype==tt::target::DataType::Float32,"unqualified forward boundary precision");diagnostic_snapshot_item=dtype==tt::target::DataType::BFloat16?2:4;
    need(shape.size()>=2&&shape.size()<=4&&raw&&raw->size()==warm_outputs.at(0).size(),"diagnostic snapshot logical byte extent");
    const auto& boundary_op=first.at(end-1);
    J descriptor;
    if(boundary_op.kind==Kind::Submit){
     const auto it=std::find(boundary_op.outputs.begin(),boundary_op.outputs.end(),slot.at(labels.at(0)));need(it!=boundary_op.outputs.end(),"diagnostic output slot absent");
     const size_t output_index=size_t(it-boundary_op.outputs.begin());
     descriptor=J::parse(r.binaries.at(boundary_op.binary).getProgramOutputsAsJson(boundary_op.program)).at(output_index).at("desc");
    }else if(direct_placement){
     need(boundary_op.kind==Kind::Convert&&boundary_op.inputs.size()==1&&
          generated_lookup_sources.count(boundary_op.inputs.at(0))&&boundary_op.outputs.size()==1&&
          boundary_op.outputs.at(0)==slot.at(labels.at(0))&&labels.size()==1,
          "compiled input observation must use its actual frozen lookup");
     const auto& event=plan.at("blocks").at("first").at(end-1);
     const auto layout_label=event.at("layout");
     const auto& layouts=plan.at("layouts");
     const auto found=std::find_if(layouts.begin(),layouts.end(),[&](const J& row){return row.at("label")==layout_label;});
     need(found!=layouts.end(),"compiled input observation lacks its device layout");
     descriptor=J::parse(r.binaries.at(found->at("binary_id").get<uint64_t>()).getProgramInputsAsJson(found->at("program").get<uint32_t>())).at(found->at("port").get<size_t>()).at("desc");
     const auto& memory=descriptor.at("layout").at("memory_desc");
     need(descriptor.at("shape")==shape&&memory.at("storage_type")=="Device"&&
          memory.at("data_type")=="BFloat16"&&dtype==tt::target::DataType::BFloat16,
          "compiled input observation changed its actual BF16 shape or placement");
    }else{
     need(boundary_op.kind==Kind::Convert&&plan.contains("experimental_original_input_port_diagnostic"),"diagnostic boundary must be an original module output or explicitly bound experimental input");
     const auto& policy=plan.at("experimental_original_input_port_diagnostic");
     need(plan.at("experimental_exploratory_normalized_owned_binding").at("contract")=="EXPLICIT_PERFORMANCE_ONLY_NORMALIZED_OWNED_V1"&&
          policy.at("contract")=="SOURCE_EXACT_MODULE_INPUT_DIAGNOSTIC_ONLY_V1"&&
          policy.at("boundary_scope")=="EMBEDDING_INPUT_ONLY;NOT_DECODER_FORWARD_OR_GRADIENT_ACCURACY","input diagnostic is not a numerical acceptance authority");
     need(boundary_op.outputs.size()==1&&boundary_op.outputs.at(0)==slot.at(labels.at(0))&&
          policy.at("end_event_exclusive")==end&&policy.at("label")==labels.at(0),"input diagnostic boundary identity");
     const auto& source_event=plan.at("blocks").at("first").at(end-1);
     need(source_event.at("kind")=="toLayout"&&source_event.at("outputs")==J::array({labels.at(0)}),"input diagnostic source conversion");
     const uint64_t original_layout=source_event.at("layout");
     const auto& layouts=plan.at("layouts");
     const auto found=std::find_if(layouts.begin(),layouts.end(),[&](const J& row){return row.at("label")==original_layout;});
     need(found!=layouts.end(),"input diagnostic original layout absent");
     descriptor=J::parse(r.binaries.at(found->at("binary_id").get<uint64_t>()).getProgramInputsAsJson(found->at("program").get<uint32_t>())).at(found->at("port").get<size_t>()).at("desc");
     need(descriptor==policy.at("original_input_descriptor")&&descriptor.at("shape")==shape&&
          descriptor.at("layout").at("memory_desc").at("storage_type")=="Device","input diagnostic descriptor or physical shape mismatch");
     const auto declared=descriptor.at("layout").at("memory_desc").at("data_type");
     need((dtype==tt::target::DataType::BFloat16&&declared=="BFloat16")||
          (dtype==tt::target::DataType::Float32&&declared=="Float32"),"input diagnostic dtype mismatch");
    }
    const auto tile=descriptor.at("layout").at("memory_desc").at("tile_shape");
    const bool tiled=tile==J{{"x",32},{"y",32}},row_major=tile==J{{"x",1},{"y",1}};
    need((tiled&&raw->page_size()==1024*diagnostic_snapshot_item)||(row_major&&raw->page_size()==uint64_t(shape.back())*diagnostic_snapshot_item),"unqualified diagnostic physical layout");
    if(tiled){
     uint64_t rows64=1;for(size_t axis=0;axis+1<shape.size();++axis){need(shape.at(axis)>0&&rows64<=UINT32_MAX/shape.at(axis),"diagnostic snapshot row extent overflow");rows64*=shape.at(axis);}
     need(shape.back()>0,"diagnostic snapshot zero width");const uint32_t rows=rows64,width=shape.back();need(rows%32==0&&width%32==0,"diagnostic tile padding requires an explicit word map");
     if(diagnostic_snapshot_item==2){
      std::vector<uint16_t> logical(prior_data.size()/2);std::memcpy(logical.data(),prior_data.data(),prior_data.size());
      auto packed=tilize_nfaces<uint16_t>(logical,rows,width);need(packed.size()*2==prior_data.size(),"diagnostic tiling extent");
      std::memcpy(diagnostic_expected_snapshot.data(),packed.data(),prior_data.size());
     }else{
      std::vector<uint32_t> logical(prior_data.size()/4);std::memcpy(logical.data(),prior_data.data(),prior_data.size());
      auto packed=tilize_nfaces<uint32_t>(logical,rows,width);need(packed.size()*4==prior_data.size(),"diagnostic FP32 tiling extent");
      std::memcpy(diagnostic_expected_snapshot.data(),packed.data(),prior_data.size());
     }diagnostic_snapshot_is_tiled=true;
    }
    tt::tt_metal::distributed::DeviceLocalBufferConfig local;local.page_size=raw->page_size();local.buffer_type=tt::tt_metal::BufferType::DRAM;
    r.diagnostic_forward_snapshot=tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=raw->size()},local,mesh);
    r.diagnostic_snapshot_io=std::make_unique<recurrent_device_phase::EpochIO>(mesh,4,2);
   }
   if(!first_gradient_bindings.empty()){
    const auto source_pin=native_initial_audit::source_pin(plan);std::ifstream input(source_pin.at("path").get<std::string>());
    need(bool(input),"first gradient source state layout absent");J layout;input>>layout;
    std::vector<J> expected_lanes;
    if(layout.contains("source_typed_optimizer_lanes"))for(const auto&lane:layout.at("source_typed_optimizer_lanes").at("lanes"))expected_lanes.push_back(lane);
    else{std::vector<std::string>names;for(const auto&row:layout.at("regions"))if(!row.at("parameter_name").is_null())names.push_back(row.at("parameter_name").get<std::string>());
     expected_lanes.push_back(J{{"dtype",layout.value("state_dtype",std::string("torch.bfloat16"))},{"parameter_names",names}});}
    need(expected_lanes.size()==first_gradient_bindings.size(),"first gradient diagnostic omits an original state precision lane");
    const auto diagnostic_memory=getMemoryView(device).at(MemoryBufferType::DRAM);
    const uint64_t planned_control_bytes=native_first_gradient::epoch_control_bytes(first_gradient_bindings.size());
    const uint64_t planned_diagnostic_bytes=plan.at("public_first_gradient_audit").at("additional_total_diagnostic_DRAM_bytes").get<uint64_t>();
    const uint64_t reserve_per_bank=(experiment.at("actual_allocator_safety_reserve_bytes").get<uint64_t>()+actual_banks-1)/actual_banks;
    need(diagnostic_memory.numBanks==actual_banks&&planned_diagnostic_bytes%actual_banks==0&&
     diagnostic_memory.totalBytesFreePerBank>=planned_diagnostic_bytes/actual_banks&&
     diagnostic_memory.totalBytesFreePerBank-planned_diagnostic_bytes/actual_banks>=reserve_per_bank&&
     diagnostic_memory.largestContiguousBytesFreePerBank>=(planned_control_bytes-2*32768)/actual_banks,
     "FIRST_GRADIENT_DIAGNOSTIC_SNAPSHOT_CAPACITY_EXCLUDED;NOT_MODEL_UNSUPPORTED;ORIGINAL_SAFETY_RESERVE_PRESERVED");
    r.first_gradient_snapshot_io=std::make_unique<recurrent_device_phase::EpochIO>(mesh,4,uint32_t(first_gradient_bindings.size()),uint32_t(first_gradient_bindings.size()),1);
    r.first_gradient_control_bytes=r.first_gradient_snapshot_io->control_owner_bytes();
    need(r.first_gradient_control_bytes==planned_control_bytes,"first gradient actual control owners differ from reserved physical extent");
    r.first_gradient_sources.resize(first_gradient_bindings.size());
    for(size_t index=0;index<first_gradient_bindings.size();++index){const auto&lane=first_gradient_bindings.at(index).lane;
     need(expected_lanes.at(index).at("dtype")==lane.dtype&&expected_lanes.at(index).at("parameter_names")==lane.parameter_names,
      "first gradient source dtype/parameter roster differs from original optimizer lane");
     const auto memory=getMemoryView(device).at(MemoryBufferType::DRAM);
     need(memory.numBanks==actual_banks&&lane.bytes%actual_banks==0,"first gradient snapshot physical bank extent");
     const uint64_t reserve=(experiment.at("actual_allocator_safety_reserve_bytes").get<uint64_t>()+actual_banks-1)/actual_banks;
     const uint64_t per_bank=lane.bytes/actual_banks;
     need(memory.totalBytesFreePerBank>=per_bank&&memory.totalBytesFreePerBank-per_bank>=reserve&&
      memory.largestContiguousBytesFreePerBank>=per_bank,
      "FIRST_GRADIENT_DIAGNOSTIC_SNAPSHOT_CAPACITY_EXCLUDED;NOT_MODEL_UNSUPPORTED;ORIGINAL_SAFETY_RESERVE_PRESERVED");
     tt::tt_metal::distributed::DeviceLocalBufferConfig local;local.page_size=lane.page_bytes;local.buffer_type=tt::tt_metal::BufferType::DRAM;
     auto owner=tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=lane.bytes},local,mesh);
     need(owner->get_reference_buffer()->aligned_size_per_bank()*actual_banks==lane.bytes,"first gradient snapshot has unrepresented physical bank padding");
     r.first_gradient_snapshots.push_back(std::move(owner));
    }
   }
   r.inflight_inputs.clear();r.inflight_outputs.clear();r.held.clear();r.inflight_cells.clear();r.inflight_refs.clear();
   r.cells=initial_cells;r.live=initial_live;frame_backings=input_backings;
   // A distinct real L1 root, never a DRAM reinterpretation. Keep the root
   // and a foreign owner alive across every phase and every terminal Finish.
   std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> private_L1_foreign;
   std::vector<uint32_t> private_L1_foreign_words;
   J private_L1_plan={{"enabled",false}};
   auto reserve_final_L1=[&](){
    const bool adaptive_L1=plan.contains("experimental_adaptive_L1_workspace");
    need(!(adaptive_L1&&plan.contains("experimental_private_L1_workspace")),"one normal L1 policy authority");
    if(adaptive_L1)need(private_L1_preparation.at("observed_L1_SMALL_requests")==0,
     "adaptive normal L1 does not own Small pool requests");
    if(plan.contains("experimental_private_L1_workspace")||
       (adaptive_L1&&(private_L1_preparation.at("requests").get<uint64_t>()>0||
        plan.at("experimental_adaptive_L1_workspace").value("observe_zero_request_ownership",false)))){
     J policy;
     if(adaptive_L1){
      policy=plan.at("experimental_adaptive_L1_workspace");
      need(policy.at("contract")=="ACTUAL_PREPARATION_REQUESTS_AND_ALLOCATOR_L1_GEOMETRY_V1"&&
       policy.at("actual_allocator_geometry_at_preparation")==true&&policy.at("require_zero_L1_SMALL_requests")==true&&
       !plan.contains("experimental_zero_request_sharded_small_L1_guards"),"adaptive normal L1 policy or competing small guard");
      need(private_L1_preparation.at("observed_L1_SMALL_requests")==0,"adaptive normal L1 does not own Small pool requests");
      tt::tt_metal::Allocator allocator(mesh->allocator_impl().get());
      const uint64_t base=allocator.get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
      const uint64_t physical_end=allocator.get_worker_l1_size();
      const uint64_t bank_bytes=allocator.get_bank_size(tt::tt_metal::BufferType::L1);
      need(base<physical_end&&bank_bytes>0&&bank_bytes<=physical_end-base,"actual normal L1 allocator geometry");
      // The public banking allocator excludes Small from its normal bank size.
      // Derive that pool boundary without dereferencing an absent Small manager.
      const uint64_t top=base+bank_bytes;
      const uint64_t alignment=allocator.get_alignment(tt::tt_metal::BufferType::DRAM);
      need(alignment>0,"actual CB allocation alignment");uint64_t bound=0;
      for(const auto& row:policy.at("CB_frontier_terms")){
       const uint64_t bytes=row.at("total_descriptor_bytes"),count=row.at("descriptors");
       need(alignment==1||count<=(UINT64_MAX-bytes)/(alignment-1),"CB bound alignment overflow");
       bound=std::max(bound,bytes+count*(alignment-1));
      }
      policy["contract"]="OBSERVED_REQUESTS_REAL_L1_ROOT_AND_SOURCE_CB_FRONTIER_V1";
      policy["adaptive_origin_contract"]="ACTUAL_PREPARATION_REQUESTS_AND_ALLOCATOR_L1_GEOMETRY_V1";
      policy["source_unreserved_CB_base"]=base;policy["largest_known_CB_bytes_per_core"]=bound;
      policy["observed_normal_L1_top_address"]=top;policy["actual_physical_L1_end"]=physical_end;
      policy["actual_CB_alignment"]=alignment;policy["actual_L1_allocator_banks"]=allocator.get_num_banks(tt::tt_metal::BufferType::L1);
     }else policy=plan.at("experimental_private_L1_workspace");
     need(policy.at("contract")=="OBSERVED_REQUESTS_REAL_L1_ROOT_AND_SOURCE_CB_FRONTIER_V1","private L1 policy contract");
     const uint64_t peak=private_L1_preparation.at("peak_rounded4096_bytes_per_core");
     const uint64_t maximum=private_L1_preparation.at("maximum_rounded4096_request_per_core");
     const uint64_t requests_L1=private_L1_preparation.at("requests");
     need(peak>=maximum&&((requests_L1>0&&maximum>0)||(requests_L1==0&&peak==0&&maximum==0)),"inconsistent private L1 preparation request profile");
     need(peak<=UINT64_MAX-4096&&maximum<=(UINT64_MAX-peak-4096)/2,"private L1 request bound overflow");
     uint64_t capacity_L1=peak+2*maximum+4096;
     need(capacity_L1%4096==0,"private L1 physical page alignment");
     const uint64_t cb_base=policy.at("source_unreserved_CB_base"),cb_bytes=policy.at("largest_known_CB_bytes_per_core");
     need(cb_bytes<=UINT64_MAX-cb_base,"source CB frontier overflow");const auto cb_end=cb_base+cb_bytes;
     const uint64_t normal_top=policy.at("observed_normal_L1_top_address");
     const bool small_zero_guards=plan.contains("experimental_zero_request_sharded_small_L1_guards");
     const uint64_t routed_minimum=policy.value("minimum_routed_L1_bytes_per_core",uint64_t(0));
     if(routed_minimum){
      need(adaptive_L1&&!small_zero_guards&&requests_L1>0&&routed_minimum%4096==0,
       "observed routed L1 bound requires the existing adaptive normal L1 pool");
      need(cb_end<normal_top&&normal_top-cb_end>8192,
       "no normal L1 extent after the CB frontier and guard pages");
      // Preserve one gap page and the independent foreign holder page.
      const uint64_t safe_ceiling=(normal_top-cb_end-8192)/4096*4096;
      need(routed_minimum<=safe_ceiling,"observed routed L1 demand exceeds the safe normal pool");
      capacity_L1=std::max(capacity_L1,safe_ceiling);
     }
     uint64_t small_physical_end=0;
     if(small_zero_guards){
      const auto& selected=plan.at("experimental_zero_request_sharded_small_L1_guards");
      need(selected.at("contract")=="ZERO_REQUEST_SHARDED_SMALL_L1_GUARDS_V1"&&
        selected.at("source_resource_report")==policy.at("source_resource_report")&&
        selected.at("source_static_L1_and_small_tensor_outputs_absent")==true&&
        selected.at("normal_L1_pool_top")==normal_top&&requests_L1==0&&peak==0&&maximum==0&&
        private_L1_preparation.at("observed_L1_SMALL_requests")==0,
        "small L1 guards require exact zero-request source and pool geometry");
      small_physical_end=selected.at("physical_L1_end");
      need(small_physical_end>normal_top&&small_physical_end-normal_top>=8192&&cb_end<small_physical_end,
        "small guard pool or source CB frontier does not fit");
     }else need(cb_end<normal_top&&capacity_L1<normal_top-cb_end,"private L1 root conflicts with known whole-program CB frontier");
     const auto before=getMemoryView(device).at(MemoryBufferType::L1);
     need(before.numBanks>0&&before.numBanks<=UINT64_MAX/4096,"actual L1 bank geometry");
     if(adaptive_L1)need(before.numBanks==policy.at("actual_L1_allocator_banks"),"normal L1 physical bank count differs");
     tt::tt_metal::distributed::DeviceLocalBufferConfig local_L1;local_L1.page_size=4096;local_L1.buffer_type=tt::tt_metal::BufferType::L1;
     bool interleaved_guards=false;
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
     if(small_zero_guards){
      tt::tt_metal::Allocator allocator(mesh->allocator_impl().get());
      const uint64_t base=allocator.get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
      const uint64_t end=allocator.get_worker_l1_size();
      need(full_interleaved_l1&&base==cb_base&&end==small_physical_end&&
       end>base&&normal_top>base&&allocator.get_bank_size(tt::tt_metal::BufferType::L1)==end-base,
       "zero-request guard window differs from the actual interleaved SRAM bank");
      interleaved_guards=true;
     }
#endif
     if(small_zero_guards)private_L1_foreign=native_zero_l1_small::reserve(mesh,before.numBanks,interleaved_guards);
     else private_L1_foreign=tt::tt_metal::distributed::MeshBuffer::create(
      tt::tt_metal::distributed::ReplicatedBufferConfig{.size=uint64_t(before.numBanks)*4096},local_L1,mesh);
     if(adaptive_L1){
      const uint64_t address=private_L1_foreign->address(),bytes=private_L1_foreign->get_backing_buffer()->aligned_size_per_bank();
      need(address>=cb_end&&address<=normal_top&&bytes<=normal_top-address,"foreign L1 owner overlaps CB frontier or normal pool boundary");
     }
     private_L1_foreign_words.resize(uint64_t(before.numBanks)*4096/4);
     for(size_t i=0;i<private_L1_foreign_words.size();++i)private_L1_foreign_words[i]=i%2?0x80000000u:0x719a0000u+uint32_t(i);
     tt::tt_metal::detail::WriteToBuffer(*private_L1_foreign->get_reference_buffer(),ttsl::Span<const uint8_t>(
      reinterpret_cast<const uint8_t*>(private_L1_foreign_words.data()),private_L1_foreign_words.size()*4));
     tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
     const auto available_L1=getMemoryView(device).at(MemoryBufferType::L1);
     need(available_L1.numBanks==before.numBanks&&available_L1.largestContiguousBytesFreePerBank>=capacity_L1,
      "PRIVATE_L1_ROOT_CAPACITY_EXCLUDED;NOT_A_NUMERICAL_OR_MODEL_UNSUPPORTED_RESULT");
     if(small_zero_guards)tt_owned_phase_workspace_reserve_small_L1_guards(before.numBanks,
      private_L1_foreign->get_reference_buffer(),normal_top,small_physical_end,cb_end);
     else tt_owned_phase_workspace_reserve_L1(before.numBanks,capacity_L1);
     private_L1_plan=J::parse(tt_owned_phase_workspace_L1_summary());
     for(const auto& segment:private_L1_plan.at("physical_segments_base_and_per_core_bytes")){
      const uint64_t address=segment.at(0),bytes=segment.at(1);
      const uint64_t guard_top=small_zero_guards?small_physical_end:normal_top;
      need(address>=cb_end&&address<=guard_top&&bytes<=guard_top-address,"actual private L1 root overlaps source CB frontier");
      const uint64_t other=private_L1_foreign->address(),other_bytes=private_L1_foreign->get_backing_buffer()->aligned_size_per_bank();
      need(!(address<other+other_bytes&&other<address+bytes),"private L1 root overlaps foreign physical owner");
     }
     private_L1_plan["source_policy"]=policy;private_L1_plan["observed_preparation_requests"]=private_L1_preparation;
     private_L1_plan["selected_bytes_per_core"]=capacity_L1;
     private_L1_plan["zero_observed_request_profile"]=requests_L1==0;
     private_L1_plan["zero_profile_requires_zero_capture_requests"]=true;
     private_L1_plan["capacity_rule"]=routed_minimum?"OBSERVED_ROUTED_MINIMUM_WITH_CURRENT_ALLOCATOR_CB_FRONTIER":"PEAK_ROUNDED4096_PLUS_TWO_MAXIMUM_REQUESTS_PLUS_ONE_PAGE";
     private_L1_plan["actual_L1_banks"]=before.numBanks;
     private_L1_plan["foreign_holder_bytes_per_core"]=4096;
     private_L1_plan["SDK_hidden_CB_peak_qualification"]="OPEN;SDK_RUNTIME_CAPACITY_CHECKS_RETAINED";
     std::cerr<<"OWNED_PRIVATE_L1_RESERVATIONS "<<private_L1_plan.dump()<<"\n";
    }
   };
   const bool explicit_final_domain=plan.value("experimental_final_domain_metadata_preparation",false);
   auto prepare_final_domain=[&](bool temporary_DRAM){
    const bool final_L1_changes_program_keys=tt_owned_phase_program_cache_needs_final_L1();
    if(!explicit_final_domain&&!final_L1_changes_program_keys)return;
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
    if(!explicit_final_domain)plan_metadata_walk(false);
#endif
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
    auto saved_cells12720=r.cells;const auto saved_live12720=r.live;auto saved_scalars12720=r.scalars;auto saved_frames12720=frame_backings;
    auto saved_held12720=std::move(r.held);auto saved_inputs12720=std::move(r.inflight_inputs);auto saved_outputs12720=std::move(r.inflight_outputs);auto saved_refs12720=std::move(r.inflight_refs);auto saved_inflight_cells12720=std::move(r.inflight_cells);
    r.cells=initial_cells;r.live=initial_live;r.scalars.clear();const auto before12720=tt_owned_phase_submissions();
    tt_owned_phase_prepare_only_on_mesh(1,mesh);building_metadata_only=true;
    if(temporary_DRAM)tt_owned_phase_workspace_metadata_DRAM(1,
     plan.at("original_stock_loss_metadata_workspace").at("cached_HOST_literal_functions").dump().c_str());
    tt_owned_phase_workspace_routing(1);
    try{prepare_training_metadata();}catch(...){
     const auto original_failure12792=std::current_exception();std::string cause12792="NON_STD_EXCEPTION";
     try{std::rethrow_exception(original_failure12792);}catch(const std::exception&e){cause12792=e.what();}catch(...){}
     std::cerr<<"FINAL_DOMAIN_METADATA_PREPARATION_FAILED "<<J{{"phase",phase},{"original_error",cause12792}}.dump()<<"\n";
     // Mode teardown performs a real Finish before private cache owners retire.
     // Restore routing first so an exceptional teardown cannot mask the cause
     // with the unrelated workspace-close routing guard.
     tt_owned_phase_workspace_routing(0);
     if(temporary_DRAM)tt_owned_phase_workspace_metadata_DRAM(0,nullptr);
     try{tt_owned_phase_prepare_only_on_mesh(0,mesh);}
     catch(...){r.close_failed=true;scope_owners_quarantined=true;
      std::cerr<<"FINAL_DOMAIN_PREPARATION_DRAIN_FAILED_OWNERS_QUARANTINED;NO_FURTHER_HARDWARE\n";
      std::rethrow_exception(original_failure12792);}
     building_metadata_only=false;std::rethrow_exception(original_failure12792);
    }
    if(temporary_DRAM){tt_owned_phase_workspace_routing(0);tt_owned_phase_workspace_metadata_DRAM(0,nullptr);}
    tt_owned_phase_prepare_only_on_mesh(0,mesh);building_metadata_only=false;
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
    r.inflight_inputs.clear();r.inflight_outputs.clear();r.inflight_refs.clear();r.inflight_cells.clear();r.held.clear();
    r.cells=std::move(saved_cells12720);r.live=saved_live12720;r.scalars=std::move(saved_scalars12720);frame_backings=std::move(saved_frames12720);
    r.held=std::move(saved_held12720);r.inflight_inputs=std::move(saved_inputs12720);r.inflight_outputs=std::move(saved_outputs12720);r.inflight_refs=std::move(saved_refs12720);r.inflight_cells=std::move(saved_inflight_cells12720);
    tt_owned_phase_workspace_routing(0);need(tt_owned_phase_submissions()==before12720,"final-domain metadata preparation executed numerical work");
    std::cerr<<"FINAL_DOMAIN_METADATA_PREPARATION "<<J{{"source_blocks_prepared",program_steps.size()},{"actual_numerical_submissions",0},{"final_L1_and_DRAM_domains_present",true},{"automatic_matmul_selected_with_final_L1",final_L1_changes_program_keys},{"all_original_cells_scalars_and_pending_owners_restored",true},{"no_step_or_RNG_commit",true},{"temporary_DRAM_before_input_staging",temporary_DRAM}}.dump()<<"\n";
    if(!explicit_final_domain){
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
     finish_metadata_walk();
#endif
     tt_owned_phase_workspace_finish_metadata(planned_metadata_offsets);
     planned_metadata_offsets=false;
    }
   };
   // The complete cache-only walk owns temporary DRAM. It can use
   // the final L1 arena before training inputs and command roots occupy DRAM.
   const auto workspace_policy=plan.find("original_stock_loss_metadata_workspace");
   const bool cache_prepared_before_staging=workspace_policy!=plan.end()&&
    workspace_policy->at("contract")=="ORIGINAL_PREPARATION_DRAM_WORKSPACE_V1"&&
    !explicit_final_domain&&!plan.contains("experimental_compiled_workspace_offsets")&&
    tt_owned_phase_prepared_automatic_matmul()&&
    plan.contains("experimental_adaptive_L1_workspace")&&private_L1_preparation.at("requests").get<uint64_t>()>0;
   if(cache_prepared_before_staging){
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
    const auto reserve=experiment.at("actual_allocator_safety_reserve_bytes").get<uint64_t>();
    const uint64_t per_bank_reserve=reserve/actual_banks+(reserve%actual_banks!=0);
    auto cached_reshape_span=preserve_cached_reshape_span(*workspace_policy,per_bank_reserve,4096);
    const auto free=getMemoryView(device).at(MemoryBufferType::DRAM);
    const auto mesh_free=tt::tt_metal::detail::GetMemoryView(mesh,tt::tt_metal::BufferType::DRAM);
    need(free.numBanks==actual_banks&&mesh_free.num_banks==actual_banks&&
         mesh_free.total_bytes_free_per_bank==free.totalBytesFreePerBank&&
         mesh_free.largest_contiguous_bytes_free_per_bank==free.largestContiguousBytesFreePerBank&&
         free.totalBytesFreePerBank>per_bank_reserve,"final cache preparation workspace has no safe DRAM capacity");
    const uint64_t budget=free.totalBytesFreePerBank-per_bank_reserve;
    const uint64_t capacity=std::min<uint64_t>(budget,free.largestContiguousBytesFreePerBank)/4096*4096;
    need(capacity>=4096,"final cache preparation workspace has no safe contiguous DRAM span");
    r.owned_phase_workspace=std::shared_ptr<void>(tt_owned_phase_workspace_open(mesh,actual_banks,capacity),
      tt_owned_phase_workspace_close);
    reserve_workspace_segments(budget-capacity,per_bank_reserve);
    reserve_final_L1();
    need(tt_owned_phase_program_cache_needs_final_L1(),"final cache preparation did not bind its L1 cache keys");
    cached_reshape_span.reset();
    prepare_final_domain(true);
    tt_owned_phase_workspace_release_metadata_DRAM();
   }
   // Every literal creator and HOST upload is performed before recording/launch.
   // Prefix pad arithmetic remains the existing qualified native module.
   struct ResetPort {Value target;std::vector<Value> sources;std::vector<uint32_t> compact_offsets;uint32_t prefix_rows=0,prefix_columns=0,prefix_words=0;size_t body=1;
    uint32_t row_major_reset_rows=0;
    Value prototype_host;const Instruction* input_factory=nullptr;const Instruction* prefix_recipe=nullptr;int logical_role=-1;bool scalar_counter=false;uint64_t prototype_step=0;
   };
   std::vector<ResetPort> reset_ports;
   std::vector<ResetPort> evaluation_reset_ports;
   struct EpochResetTarget9369 {size_t first_event,cycle_event,first_slot,cycle_slot;uint64_t bytes;Value target;bool used=false;};
   // Only immutable reset *sources* may be shared. Numerical ports still
   // have separate writable destinations. Epoch zero dies before first reset.
   const auto finite_masks=plan.value("finite_mask_reset_storage",J::object());
   std::map<const Instruction*,std::pair<int,int>> mask_roles;
   std::map<int,std::pair<size_t,const Instruction*>> mask_sources;
   uint64_t mask_target_bytes=0,mask_staging_bytes=0;
   if(!finite_masks.empty())need(plan.contains("experimental_epoch_disjoint_reset_targets")&&
     finite_masks.at("contract")=="FINITE_GENERATION_EXACT_MASK_UPLOAD_V1"&&
     plan.at("original_splitmix_inputs").at("contract")=="DIRECT_SPLITMIX_RESIDUAL_MASK_PORTS_V1"&&
     public_training&&!input_ring&&!optimizer_windows&&steps>=2&&
     !plan.contains("public_input_transport")&&!plan.contains("checkpoint_schedule")&&
     !plan.contains("geometry_variants")&&!plan.contains("source_execution_variants")&&
     !plan.contains("terminal_evaluation")&&!plan.contains("evaluation_schedule"),"finite mask storage scope changed");
   std::vector<EpochResetTarget9369> epoch_reset_targets9369;
   std::map<const Instruction*,size_t> first_reset_targets9369,cycle_reset_targets9369;
   std::vector<bool> epoch_numeric_first_keep9369;
   uint64_t avoided_reset_target_bytes9369=0;
   J epoch_reset_reuse9369={{"enabled",false}};
   const bool compact_literal_source_resets9466=plan.value("experimental_compact_source_identity_resets",false);
   const bool compact_streamed_resets=plan.value("experimental_compact_streamed_identity_resets",false)||compact_literal_source_resets9466;
   bool row_major_epoch_resets=false;
   need(!compact_literal_source_resets9466||(!input_ring&&plan.value("experimental_compact_padded_identity_resets",false)&&
        plan.contains("experimental_epoch_disjoint_reset_targets")), "dense compact reset requires its finite padded ownership plan");
   if(plan.contains("experimental_epoch_disjoint_reset_targets")){
    need(program_steps.size()==2&&source_prefix==1&&!hybrid_regions&&!input_ring&&
         prefix_evaluation_steps.empty()&&evaluation_steps.empty(),
         "epoch-disjoint reset targets require the original finite bootstrap and single recurrent body");
    const auto& policy=plan.at("experimental_epoch_disjoint_reset_targets");
    const bool full_literal_reset_epoch9419=policy.at("contract")=="WRAPPER_RETAINED_FULL_RESET_SOURCE_DEAD_EPOCH_REUSE_V3";
    row_major_epoch_resets=policy.value("original_row_major_reset_transport",false);
    need(!row_major_epoch_resets||(!full_literal_reset_epoch9419&&compact_streamed_resets),
         "row-major epoch resets require their streamed identity plan");
    need(((full_literal_reset_epoch9419&&compact_literal_source_resets9466)||
      (policy.at("contract")=="WRAPPER_RETAINED_SOURCE_DEAD_EPOCH_RESET_TARGET_REUSE_V2"&&plan.value("experimental_compact_streamed_identity_resets",false)))&&
      policy.at("cycle_block")==program_steps.at(1).block,
      "unqualified epoch-disjoint reset target policy");
    need(policy.at("actual_future_live_physical_overlap_check_required_before_first_recurrent_capture").get<bool>()&&
      policy.at("no_readonly_or_simultaneous_alias_credit").get<bool>(),"epoch target proof requirements absent");
    need(policy.at("source_numerical_first_keep_cells")==plan.at("completion_keep_cells").at("first")&&
      policy.at("conservative_CPP_wrapper_retention_unchanged").get<bool>()&&policy.at("no_original_owner_reference_retirement").get<bool>(),
      "epoch reuse must preserve all wrapper ownership and use the exact qualified source numerical mask");
    epoch_numeric_first_keep9369=keep_set(policy.at("source_numerical_first_keep_cells"));

    std::set<size_t> selected_first,selected_cycle;
    auto reset_pairs=policy.at("pairs");
    if(!finite_masks.empty()){
     need(finite_masks.at("steps")==steps&&!finite_masks.at("pairs").empty(),"mask source horizon changed");
     for(const auto& pair:finite_masks.at("pairs"))reset_pairs.push_back(pair);
    }
    for(const auto& row:reset_pairs){
     const size_t fi=row.at("first_event"),ci=row.at("cycle_event");
     const auto& f=program_steps.at(0).code.at(fi);const auto& c=program_steps.at(1).code.at(ci);
     need(f.kind==Kind::Convert&&c.kind==Kind::Convert&&f.inputs.size()==1&&c.inputs.size()==1&&f.outputs.size()==1&&c.outputs.size()==1,
       "epoch reset pair must name original one-port conversions");
     const size_t fs=slot.at(row.at("first_output").get<uint64_t>()),cs=slot.at(row.at("cycle_output").get<uint64_t>());
     need(f.outputs.at(0)==fs&&c.outputs.at(0)==cs&&selected_first.insert(fs).second&&selected_cycle.insert(cs).second,
       "epoch reset pair source identity or uniqueness changed");
     need(!epoch_numeric_first_keep9369.at(fs)&&!initial_cells.at(fs),"epoch reset target is an initial or numerically future-live source owner");
     for(const auto& b:program_steps.at(1).bindings)if(b.scalar<0)need(b.source!=fs,"epoch reset target is a recurrent entry source");
     for(const auto& b:cycle.at(0).repeat)if(b.scalar<0)need(b.source!=fs,"epoch reset target is a repeating phi source");
     if(row.contains("mask_role")){
      const int role=role_index.at(row.at("mask_role").get<std::string>());
      const int seed=role_index.at(row.at("mask_leader").get<std::string>());
      const auto& desc=ports.at(role);
      need(!finite_masks.empty()&&fi&&ci&&desc.role.starts_with("splitmix_mask_")&&
       ports.at(seed).role.starts_with("splitmix_mask_")&&f.layout==c.layout&&f.retain==c.retain&&
       f.device_outputs.at(0)&&c.device_outputs.at(0)&&!f.prefix_binary3080&&!c.prefix_binary3080&&
       desc.type==2&&desc.item==2&&desc.bytes==row.at("bytes").get<uint64_t>()&&
       desc.shape.size()==2&&desc.shape[0]==32&&desc.shape[1]%32==0&&desc.bytes==uint64_t(64)*desc.shape[1]&&
       desc.stride==std::vector<int64_t>{int64_t(desc.shape[1]),1},"mask upload layout mismatch");
      auto verify_creator=[&](const Instruction& producer,const Instruction& conversion){
       need(producer.kind==Kind::Owned&&producer.role==role&&producer.outputs==conversion.inputs&&
        producer.factory.type==desc.type&&producer.factory.item==desc.item&&producer.factory.shape==desc.shape&&
        producer.factory.bytes==desc.bytes&&producer.factory.stride==desc.stride,"mask input generation mismatch");
      };
      verify_creator(program_steps.at(0).code.at(fi-1),f);
      verify_creator(program_steps.at(1).code.at(ci-1),c);
      need(mask_roles.emplace(&c,std::pair{role,seed}).second,"repeated mask reset");
      mask_target_bytes+=desc.bytes;
     }
     const size_t index=epoch_reset_targets9369.size();epoch_reset_targets9369.push_back({fi,ci,fs,cs,row.at("bytes").get<uint64_t>()});
     need(first_reset_targets9369.emplace(&f,index).second&&cycle_reset_targets9369.emplace(&c,index).second,"duplicate epoch reset operation");
    }
    need(!epoch_reset_targets9369.empty(),"empty epoch reset reuse policy");
    epoch_reset_reuse9369={{"enabled",true},{"contract",policy.at("contract")},{"planned_targets",epoch_reset_targets9369.size()},
      {"first_contents_not_overwritten_during_preparation",true},{"no_added_DEVICE_transfer_HOST_sync_or_early_release",true}};
   }
   uint64_t streamed_reset_sources=0,streamed_reset_source_bytes=0;
   std::vector<uint8_t> compact_tag_data;
   std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> compact_tag_tape;
   uint64_t compact_reset_owners=0,compact_original_bytes_per_epoch=0,row_major_compact_reset_owners=0;
   uint64_t tiled_reset_source_uploads_elided=0;
   uint64_t partial_bank_dense_reset_owners=0,multidimensional_dense_reset_owners=0;
   auto legacy_compact_eligible=[&](const Instruction& factory,const Value& target){
    const auto& f=factory.factory;const auto&i=initializers.at(factory.initializer);
    if(!compact_streamed_resets || !(i.streamed||(compact_literal_source_resets9466&&i.dense)) || f.shape.size()!=2 || f.shape[0]<32 || f.shape[1]<32 || f.shape[0]%32 || f.shape[1]%32 || f.stride!=std::vector<int64_t>{int64_t(f.shape[1]),1})return false;
    if((f.type!=0 && f.type!=2) || f.item!=(f.type==0?4:2) || i.dtype!=f.type || i.bytes!=f.bytes || f.bytes<32768 || f.bytes!=uint64_t(f.shape[0])*f.shape[1]*f.item)return false;
    if(uint64_t(getTensorDataType(target->tensor))!=f.type || getTensorShape(target->tensor)!=f.shape)return false;
    auto* raw=step_tensor_buffer(step_ttnn_tensor(target->tensor));const auto p=recurrent_device_phase::physical(raw);
    return p.address%32==0 && p.page==1024*f.item && p.bytes==f.bytes && p.pages==raw->num_pages() && p.bytes==p.per_bank*8;
   };
   auto full_literal_reset_geometry9419=[&](const Instruction& factory,const Value& target,const Value& immutable){
    const auto& f=factory.factory;const auto& recipe=initializers.at(factory.initializer);
    if(!recipe.dense||f.shape.size()!=2||f.shape[0]<32||f.shape[1]<32||f.shape[0]%32||f.shape[1]%32||f.stride!=std::vector<int64_t>{int64_t(f.shape[1]),1})return false;
    if((f.type!=0&&f.type!=2)||f.item!=(f.type==0?4:2)||recipe.dtype!=f.type||recipe.bytes!=f.bytes||f.bytes<32768||f.bytes!=uint64_t(f.shape[0])*f.shape[1]*f.item)return false;
    if(!target||!immutable||!target->device||!immutable->device||uint64_t(getTensorDataType(target->tensor))!=f.type||getTensorShape(target->tensor)!=f.shape)return false;
    auto* raw=step_tensor_buffer(step_ttnn_tensor(target->tensor));
    auto* src=step_tensor_buffer(step_ttnn_tensor(immutable->tensor));
    if(raw->buffer_type()!=tt::tt_metal::BufferType::DRAM||src->buffer_type()!=tt::tt_metal::BufferType::DRAM)return false;
    const auto p=recurrent_device_phase::physical(raw),q=recurrent_device_phase::physical(src);
    return p.address%32==0&&p.page==1024*f.item&&p.bytes==f.bytes&&p.pages==raw->num_pages()&&p.bytes==p.per_bank*8&&
      q.page==p.page&&q.bytes==p.bytes&&q.per_bank==p.per_bank&&!(p.address<q.address+q.per_bank&&q.address<p.address+p.per_bank);
   };
   const bool padded_identity_enabled10181=plan.value("experimental_compact_padded_identity_resets",false);
   auto compact_eligible=[&](const Instruction& factory,const Value& target,const Layout* target_layout){
    if(legacy_compact_eligible(factory,target))return true;
    if(!padded_identity_enabled10181||!compact_streamed_resets)return false;
    const auto&f=factory.factory;const auto&i=initializers.at(factory.initializer);
    const auto [rows,columns]=compact_reset_tile_shape(f,i.dense);
    if(!(i.streamed||(compact_literal_source_resets9466&&i.dense))||!rows||!columns||
       (f.type!=0&&f.type!=2)||f.item!=(f.type==0?4:2)||i.dtype!=f.type||i.bytes!=f.bytes||
       f.bytes%f.item||f.bytes/f.item!=uint64_t(rows)*columns||f.bytes/f.item<(i.dense?12:11))return false;
    if(uint64_t(getTensorDataType(target->tensor))!=f.type||getTensorShape(target->tensor)!=f.shape)return false;
    if(!target_layout||!tiled_source_layouts10181.count(target_layout))return false;
    auto*raw=step_tensor_buffer(step_ttnn_tensor(target->tensor));const auto p=recurrent_device_phase::physical(raw);
    const uint64_t tiles=uint64_t((rows+31)/32)*((columns+31)/32);
    if(p.address%32||p.page!=1024*f.item||tiles>UINT64_MAX/p.page||p.bytes!=tiles*p.page)return false;
    if(p.pages==raw->num_pages()&&p.bytes==p.per_bank*8)return true;
    return compact_literal_source_resets9466&&i.dense&&rows%32==0&&columns%32==0&&
           recurrent_device_phase::complete_partial_bank_tiles(p,tiles);
   };
   auto compact_row_major_reset=[&](const Instruction& factory,const Value& target,const Layout* layout){
    const auto& spec=factory.factory;
    const auto& recipe=initializers.at(factory.initializer);
    if(!row_major_epoch_resets||!recipe.streamed||!layout||
       !interleaved_row_major_source_layouts.count(layout)||spec.type!=2||spec.item!=2||
       recipe.dtype!=spec.type||recipe.item!=spec.item||recipe.bytes!=spec.bytes||
       spec.shape.size()!=2||!spec.shape[0]||spec.shape[0]%8!=0||
       spec.stride!=std::vector<int64_t>{int64_t(spec.shape[1]),1}||
       uint64_t(getTensorDataType(target->tensor))!=spec.type||getTensorShape(target->tensor)!=spec.shape)
     return false;
    const uint64_t row_bytes=uint64_t(spec.shape[1])*spec.item;
    if(row_bytes<64||row_bytes>UINT32_MAX||row_bytes%32!=0||row_bytes*spec.shape[0]!=spec.bytes)
     return false;
    auto* raw=step_tensor_buffer(step_ttnn_tensor(target->tensor));
    if(!raw||raw->buffer_type()!=tt::tt_metal::BufferType::DRAM||
       raw->buffer_layout()!=tt::tt_metal::TensorMemoryLayout::INTERLEAVED||raw->root_buffer_region().offset!=0)
     return false;
    const auto physical=recurrent_device_phase::physical(raw);
    return physical.page==row_bytes&&raw->page_size()==row_bytes&&physical.pages==spec.shape[0]&&
           raw->num_pages()==physical.pages&&physical.bytes==spec.bytes&&
           physical.bytes==physical.per_bank*8&&physical.address%32==0;
   };
   auto compact_offset=[&](const Instruction& factory,uint64_t epoch){
    const auto&i=initializers.at(factory.initializer);const auto serial=i.dense?uint64_t(0):source_streamed_serial(i,epoch);
    need(compact_tag_data.size()<=(1ULL<<30)-64,"compact identity tag tape overflow");
    const auto at=uint32_t(compact_tag_data.size());compact_tag_data.resize(size_t(at)+64,0);
    if(i.dense)modular_dense_identity_044(compact_tag_data.data()+at,64,i.dtype,i.item,i.owner_namespace,i.serial);
    else modular_seed::fill(compact_tag_data.data()+at,64,i.dtype,i.layer,i.space,serial);return at;
   };
   std::set<size_t> touched_by_planned_numerical_work;
   std::vector<const ClosedStep*> staging_steps;
   for(const auto&step:prefix_evaluation_steps)staging_steps.push_back(&step);
   for(const auto&step:program_steps)staging_steps.push_back(&step);
   for(const auto&step:evaluation_steps)staging_steps.push_back(&step);
   std::vector<size_t> staged_host_use_counts(r.cells.size());
   auto count_uses=[&](const std::vector<Instruction>& code){
    for(const auto&op:code)for(auto input:op.inputs)++staged_host_use_counts.at(input);
   };
   count_uses(init);count_uses(tail);
   for(const auto*step:staging_steps){
    count_uses(step->code);
    for(const auto&binding:step->bindings)if(binding.scalar<0)++staged_host_use_counts.at(binding.source);
   }
   for(const auto&variant:cycle)for(const auto&binding:variant.repeat)
    if(binding.scalar<0)++staged_host_use_counts.at(binding.source);
   uint64_t private_upload_owners=0, private_upload_bytes=0;
   auto exact_private_upload=[&](const Instruction&op,const Instruction*consumer,const Backing&backing){
    if(op.kind!=Kind::Owned||op.role>=0||op.evaluation_site>=0||!consumer||!backing->data.private_zero_mapping()
       ||staged_host_use_counts.at(op.outputs.at(0))!=1||consumer->kind!=Kind::Convert
       ||consumer->inputs!=op.outputs||consumer->prefix_binary3080||consumer->retain!=1
       ||consumer->device_outputs!=std::vector<bool>{true})return false;
    const auto&recipe=initializers.at(op.initializer);
    return recipe.streamed&&recipe.bytes==op.factory.bytes&&recipe.dtype==op.factory.type
       &&recipe.item==op.factory.item;
   };
   auto account_private_upload=[&](const Instruction&op){
    need(private_upload_bytes<=UINT64_MAX-op.factory.bytes,"private upload byte accounting overflow");
    ++private_upload_owners;private_upload_bytes+=op.factory.bytes;
   };
   for(size_t stage_index=0;stage_index<staging_steps.size();++stage_index){
    const auto&step=*staging_steps.at(stage_index);
    const bool evaluation_stage=stage_index<prefix_evaluation_steps.size()||stage_index>=prefix_evaluation_steps.size()+program_steps.size();
    const size_t reset_begin=reset_ports.size(),body=evaluation_stage?0:size_t(step.ordinal-1);
    std::map<size_t,int> cycle_frame_roles;
    std::map<size_t,const Instruction*> cycle_source_initializers;
    for(const auto&op:step.code)if(op.kind==Kind::Owned||op.kind==Kind::Borrowed){
     if(op.role>=0)need(cycle_frame_roles.emplace(op.outputs.at(0),op.role).second,"ambiguous recurring frame role");
     else need(cycle_source_initializers.emplace(op.outputs.at(0),&op).second,"ambiguous recurring source initializer");
    }
    if(evaluation_stage)frame_backings=terminal_evaluation?r.evaluation_input_backings.at((stage_index-program_steps.size())%terminal_frames_per_event):std::vector<Backing>(total_role_count);
    else frame_backings=input_tape_backings.at(std::min(step.ordinal,steps)-1);
    const auto stage_training_backings=frame_backings;
    if(step.scalar){
     auto raw=bytes(scalar_values.size()*sizeof(float),step.ordinal);auto values=scalar_values;values[scalar_slot]=float(initial_optimizer_step+step.ordinal-1);
     std::memcpy(raw->data.data(),values.data(),raw->data.size());Spec spec;spec.shape={uint32_t(values.size())};spec.stride={1};spec.item=4;spec.type=0;spec.bytes=raw->data.size();
     prestaged_counter_inputs.emplace(step.ordinal,convert(creator(raw,spec,false),scalar_layout,scalar_retain,true));
     prestaged_decay_inputs.emplace(step.ordinal,creator(initialize(decay_init,step.ordinal,step.ordinal),decay,false));
    }
    // Parallel phi semantics for the prelaunch effect walk. No numerical output
    // is assumed known. Scalar0/1 are DEVICE outputs produced by the native
    // counter module INSIDE the recorded program;only its HOST input is staged.
    struct BindingEffect {size_t destination;Value value;bool tainted;};std::vector<BindingEffect> effects;
    for(const auto& b:step.bindings){
     if(b.scalar>=0){if(b.scalar==2)effects.push_back({b.destination,prestaged_decay_inputs.at(step.ordinal),false});else effects.push_back({b.destination,{},true});}
     else{auto value=r.cells.at(b.source);effects.push_back({b.destination,value,touched_by_planned_numerical_work.count(b.source)||!value});}
    }
    for(const auto& e:effects){if(e.tainted)touched_by_planned_numerical_work.insert(e.destination);else{touched_by_planned_numerical_work.erase(e.destination);r.assign(e.destination,e.value);}}
    for(size_t event=0;event<step.code.size();++event){
    const auto&op=step.code[event];
    if(op.evaluation_site>=0&&op.evaluation_first){const auto&site=plan.at("evaluation_schedule").at("sites").at(op.evaluation_site);
     frame_backings=r.evaluation_event_backings.at(std::min<size_t>(site.at("source_event_id").get<size_t>(),r.evaluation_event_backings.size()-1)).at(evaluation_site_frames.at(op.evaluation_site));
    }
    if(op.kind==Kind::Submit){
     touched_by_planned_numerical_work.insert(op.inputs.begin(),op.inputs.end());
     touched_by_planned_numerical_work.insert(op.outputs.begin(),op.outputs.end());
     continue;
    }
    if(op.kind==Kind::Owned||op.kind==Kind::Borrowed){
     touched_by_planned_numerical_work.erase(op.outputs.at(0));
     Backing b;if(op.role>=0){b=frame_backings.at(op.role);need(bool(b),"prelaunch frame role missing");if(retire_original_frame_backing(op))frame_backings[op.role].reset();}
     else b=initialize(op.initializer,0,step.ordinal);
     const auto* consumer=event+1<step.code.size()?&step.code[event+1]:nullptr;
     const bool private_upload=exact_private_upload(op,consumer,b);
     // The private writable mapping is already owned by this Cell. The SDK
     // only reads it for the sole device upload, so an SDK-side copy of the
     // same bytes adds no ownership. Keep the backing through terminal drain.
     auto value=creator(b,op.factory,op.kind==Kind::Owned&&!private_upload);
     if(private_upload)account_private_upload(op);
     prestaged_creators.emplace(&op,value);r.assign(op.outputs.at(0),value);
    }else if(op.kind==Kind::Convert){
     if(touched_by_planned_numerical_work.count(op.inputs.at(0))){
      touched_by_planned_numerical_work.insert(op.outputs.begin(),op.outputs.end());continue;
     }
     auto input=r.cells.at(op.inputs.at(0));
     if(input&&op.require_incoming_BF16){need(getTensorDataType(input->tensor)==tt::target::DataType::BFloat16,"NORMALIZED_PRESTAGED_PORT_REQUIRES_PRESERVED_BF16_INCOMING_CAST_PHASE");++normalization_dtype_checks;}
     if(!input||input->device){
      touched_by_planned_numerical_work.insert(op.outputs.begin(),op.outputs.end());continue;
     }
     phase="prelaunch_input_staging_"+step.block+"_source_"+std::to_string(op.source_call);
     if(op.prefix_binary3080){
      need(input->refs.size()==1,"prefix HOST owner ambiguity");auto source=input->refs.at(0);
      const auto& recipe=initializers.at(op.initializer);const auto exact_prefix12606=source_prefix_words12606(recipe,step.ordinal);
      need(source->data.size()==op.factory.bytes&&std::memcmp(source->data.data(),exact_prefix12606.data(),64)==0,"prelaunch prefix bytes differ");
      const uint32_t columns=op.dynamic_prefix?256:32;
      auto small=bytes(32*columns*op.factory.item,0);std::memcpy(small->data.data(),source->data.data(),64);
      Spec s;s.shape={32,columns};s.stride={columns,1};s.item=op.factory.item;s.type=op.factory.type;s.bytes=small->data.size();
      auto tile=convert(creator(small,s,false),prefix_layouts3080.at(op.prefix_binary3080),1,true);
      if(!evaluation_stage&&op.evaluation_site<0&&step.ordinal>source_prefix){
       if(op.dynamic_prefix){
        auto found=cycle_source_initializers.find(op.inputs.at(0));need(found!=cycle_source_initializers.end(),"dynamic prefix lacks original source factory");
        auto* raw=step_tensor_buffer(step_ttnn_tensor(tile->tensor));const auto physical=recurrent_device_phase::physical(raw);
        need(physical.bytes==uint64_t(8*1024)*op.factory.item&&physical.bytes==physical.per_bank*8&&physical.pages==raw->num_pages()&&physical.pages==8,"dynamic prefix must own eight complete physical bank pages");
        ResetPort reset;reset.target=tile;reset.prefix_recipe=found->second;reset.prototype_step=step.ordinal;for(uint64_t epoch=0;epoch<input_storage_epochs;++epoch)reset.compact_offsets.push_back(compact_offset(*found->second,initializers.at(found->second->initializer).step_period&&body_index(epoch)!=body?step.ordinal:std::max(step.ordinal,epoch+1)));reset_ports.push_back(std::move(reset));
       }else{auto immutable=tile;tile=convert(creator(small,s,false),prefix_layouts3080.at(op.prefix_binary3080),1,true);reset_ports.push_back({tile,{immutable}});}
      }
      prestaged_prefix_tiles.emplace(&op,tile);
      touched_by_planned_numerical_work.insert(op.outputs.begin(),op.outputs.end());
     }else{
      const auto epoch_target=cycle_reset_targets9369.find(&op);
      auto epoch_factory=cycle_source_initializers.end();
      Value compact_epoch_target;
      if(epoch_target!=cycle_reset_targets9369.end()){
       epoch_factory=cycle_source_initializers.find(op.inputs.at(0));
       const auto& prior=epoch_reset_targets9369.at(epoch_target->second).target;
       if(mask_roles.contains(&op)){
        need(prior&&prior->device&&step.ordinal==2&&body==1&&!evaluation_stage&&
         cycle_frame_roles.at(op.inputs.at(0))==mask_roles.at(&op).first&&
         !generated_lookup_sources.count(op.inputs.at(0))&&!source_ordinal_cells.count(op.inputs.at(0)),
         "finite mask binding lost its original target");
        compact_epoch_target=prior;
       }else if(interleaved_row_major_source_layouts.count(op.layout)){
        need(prior&&epoch_factory!=cycle_source_initializers.end()&&
             compact_row_major_reset(*epoch_factory->second,prior,op.layout),
             "row-major epoch reuse requires the original full physical reset contract");
        compact_epoch_target=prior;
       }else if(prior&&epoch_factory!=cycle_source_initializers.end()&&
                !evaluation_stage&&step.ordinal>source_prefix&&
                !generated_lookup_sources.count(op.inputs.at(0))&&!source_ordinal_cells.count(op.inputs.at(0))&&
                tiled_source_layouts10181.count(op.layout)){
        const auto& factory=*epoch_factory->second;
        const auto& recipe=initializers.at(factory.initializer);
        if(recipe.streamed&&legacy_compact_eligible(factory,prior)){
         auto* raw=step_tensor_buffer(step_ttnn_tensor(prior->tensor));
         if(raw->buffer_type()==tt::tt_metal::BufferType::DRAM&&
            raw->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED&&
            raw->root_buffer_region().offset==0){
          compact_epoch_target=prior;
          ++tiled_reset_source_uploads_elided;
         }
        }
       }
      }
      // Compact resets write the exact generated tag and zero tail. Keep the
      // first owner's contents until that existing recurrent device command.
      auto value=compact_epoch_target?compact_epoch_target:
        convert(input,*op.layout,op.retain,op.device_outputs.at(0));
      if(op.evaluation_site>=0&&value->device&&!generated_lookup_sources.count(op.inputs.at(0))){
       ResetPort reset;reset.body=size_t(op.evaluation_site);reset.target=convert(input,*op.layout,op.retain,true);
       const auto dynamic=cycle_frame_roles.find(op.inputs.at(0));
       if(dynamic!=cycle_frame_roles.end()){
        const Instruction*factory=nullptr;for(const auto&candidate:step.code)
         if((candidate.kind==Kind::Owned||candidate.kind==Kind::Borrowed)&&candidate.outputs.at(0)==op.inputs.at(0))factory=&candidate;
        need(factory&&factory->evaluation_site==op.evaluation_site,"evaluation upload lacks its original typed input factory");
        const size_t frame=evaluation_site_frames.at(op.evaluation_site);
        for(const auto&event:r.evaluation_event_backings){
         auto host=creator(event.at(frame).at(dynamic->second),factory->factory,factory->kind==Kind::Owned);
         reset.sources.push_back(convert(host,*op.layout,op.retain,true));
        }
       }else reset.sources.push_back(value);
       value=reset.target;evaluation_reset_ports.push_back(std::move(reset));
      }else if(!evaluation_stage&&step.ordinal>source_prefix&&value->device&&!generated_lookup_sources.count(op.inputs.at(0))&&!source_ordinal_cells.count(op.inputs.at(0))){
       if(mask_roles.contains(&op)){
        auto& row=epoch_reset_targets9369.at(epoch_target->second);
        auto [role,leader]=mask_roles.at(&op);
        ResetPort reset;reset.target=row.target;
        need(!row.used&&reset.target==value,"mask reset destination changed");
        if(role==leader){
         need(mask_sources.emplace(role,std::pair{reset_ports.size(),&op}).second,"duplicate immutable mask source");
         const auto& factory=step.code.at(row.cycle_event-1);
         for(uint64_t e=0;e<steps;++e){
          if(!e||e==step.ordinal-1){
           if(!e)reset.sources.push_back(convert(input,*op.layout,op.retain,true));
           else reset.sources.push_back(reset.sources.front());
          }else{
           need(body_index(e)==body,"finite mask body changed");
           auto host=creator(input_tape_backings.at(e).at(role),factory.factory,true);
           reset.sources.push_back(convert(host,*op.layout,op.retain,true));
          }
         }
        }else{
         const auto [source_index,binding]=mask_sources.at(leader);
         const auto& source=reset_ports.at(source_index);
         const auto& desc=ports.at(leader);
         need(desc.shape==ports.at(role).shape&&desc.stride==ports.at(role).stride&&
            desc.bytes==row.bytes&&source.sources.size()==steps&&source.target!=value&&
            binding->layout==op.layout&&binding->retain==op.retain,"mask leader physical ABI changed");
         for(uint64_t e=1;e<steps;++e){
          const auto& a=input_tape_backings.at(e).at(role);const auto& b=input_tape_backings.at(e).at(leader);
          need(a&&b&&a->data.size()==row.bytes&&b->data.size()==row.bytes&&
            std::memcmp(a->data.data(),b->data.data(),row.bytes)==0,"nonidentical immutable mask words");
          mask_staging_bytes+=row.bytes;
         }
         reset.sources=source.sources;
        }
        row.used=true;reset_ports.push_back(std::move(reset));
       }else{
       ResetPort reset;reset.sources.push_back(value);
       if(epoch_target!=cycle_reset_targets9369.end()){
        auto& row=epoch_reset_targets9369.at(epoch_target->second);
        need(row.target&&epoch_factory!=cycle_source_initializers.end()&&
          (compact_epoch_target||compact_eligible(*epoch_factory->second,row.target,op.layout)||
           (compact_literal_source_resets9466&&full_literal_reset_geometry9419(*epoch_factory->second,row.target,value))),
          "epoch target lacks exact full-write factory/physical geometry or immutable-source isolation");
        need(getTensorShape(row.target->tensor)==getTensorShape(value->tensor)&&getTensorDataType(row.target->tensor)==getTensorDataType(value->tensor),
          "epoch target differs from original source conversion shape/dtype");
        reset.target=row.target;row.used=true;avoided_reset_target_bytes9369+=row.bytes;
       }else reset.target=convert(input,*op.layout,op.retain,true);
       auto dynamic=cycle_frame_roles.find(op.inputs.at(0));
       if(dynamic!=cycle_frame_roles.end()){
        reset.sources.clear();const Instruction*factory=nullptr;
        for(const auto&candidate:step.code)if((candidate.kind==Kind::Owned||candidate.kind==Kind::Borrowed)&&candidate.role==dynamic->second){need(!factory,"ambiguous dynamic HOST creator");factory=&candidate;}
        need(factory,"dynamic upload lacks its original creator");
        if(input_ring){reset.prototype_host=input;reset.input_factory=factory;reset.logical_role=dynamic->second;reset.prototype_step=step.ordinal;}
        for(uint64_t epoch=0;epoch<input_storage_epochs;++epoch){
         if(input_ring){reset.sources.push_back(convert(input,*op.layout,op.retain,true));continue;}
         if(body_index(epoch)!=body||epoch==step.ordinal-1){reset.sources.push_back(value);continue;}
         auto host=creator(input_tape_backings.at(epoch).at(dynamic->second),factory->factory,factory->kind==Kind::Owned);
         reset.sources.push_back(convert(host,*op.layout,op.retain,true));
        }
       }else if(auto found=cycle_source_initializers.find(op.inputs.at(0));found!=cycle_source_initializers.end()&&
         (initializers.at(found->second->initializer).streamed||(compact_literal_source_resets9466&&initializers.at(found->second->initializer).dense))){
        const auto* factory=found->second;
        const bool row_major=compact_row_major_reset(*factory,reset.target,op.layout);
        if(row_major||compact_eligible(*factory,reset.target,op.layout)){
         const auto&i=initializers.at(factory->initializer);
         auto expected=source_prefix_words12606(i,step.ordinal);
         need(input->refs.size()==1 && input->refs[0]->data.size()>=64 && std::memcmp(expected.data(),input->refs[0]->data.data(),64)==0,"compact reset prefix differs from original epoch2 creator");
         reset.sources.clear();reset.prefix_recipe=factory;reset.prototype_step=step.ordinal;for(uint64_t e=0;e<input_storage_epochs;++e)reset.compact_offsets.push_back(compact_offset(*factory,initializers.at(factory->initializer).step_period&&body_index(e)!=body?step.ordinal:std::max(step.ordinal,e+1)));
         if(row_major){
          // The original byte-prefix transfer already writes contiguous words
          // into page zero and zeroes the remaining complete physical pages.
          reset.row_major_reset_rows=factory->factory.shape.at(0);
          ++row_major_compact_reset_owners;
         }else if(!legacy_compact_eligible(*factory,reset.target)){
          const auto [rows,columns]=compact_reset_tile_shape(factory->factory,i.dense);
          need(rows&&columns,"compact reset lost its validated tile geometry");
          reset.prefix_rows=rows;reset.prefix_columns=columns;reset.prefix_words=i.dense?12:11;
          if(factory->factory.shape.size()>2)++multidimensional_dense_reset_owners;
          const auto target=recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(reset.target->tensor)));
          if(target.pages!=target.owner->num_pages())++partial_bank_dense_reset_owners;
         }
         ++compact_reset_owners;compact_original_bytes_per_epoch+=factory->factory.bytes;
        }else{
         reset.sources.clear();
         if(input_ring){reset.prototype_host=input;reset.input_factory=factory;reset.prototype_step=step.ordinal;}
         for(uint64_t epoch=0;epoch<input_storage_epochs;++epoch){
          if(input_ring){reset.sources.push_back(convert(input,*op.layout,op.retain,true));continue;}
          if(body_index(epoch)!=body||epoch==step.ordinal-1){reset.sources.push_back(value);continue;}
          auto backing=initialize(factory->initializer,0,epoch+1);
          const bool private_upload=exact_private_upload(*factory,&op,backing);
          auto host=creator(backing,factory->factory,factory->kind==Kind::Owned&&!private_upload);
          if(private_upload)account_private_upload(*factory);
          reset.sources.push_back(convert(host,*op.layout,op.retain,true));
          need(streamed_reset_source_bytes<=UINT64_MAX-factory->factory.bytes,"streamed reset byte overflow");
          streamed_reset_source_bytes+=factory->factory.bytes;++streamed_reset_sources;
         }
         need(reset.sources.size()==input_storage_epochs,"exact original source identity epoch count");
        }
       }else for(const auto& backing:input->refs)need(backing->epoch==0||input==prestaged_decay_inputs.at(step.ordinal),"CAPABILITY_GAP:changing HOST upload without explicit source role or original constant decay recipe");
       value=reset.target;reset_ports.push_back(std::move(reset));
       }
      }
      auto first_target=first_reset_targets9369.find(&op);
      if(first_target!=first_reset_targets9369.end()){
       auto& row=epoch_reset_targets9369.at(first_target->second);
       need(!row.target&&value&&value->device,"epoch target must be a new original first upload");
       auto p=recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(value->tensor)));
       need(p.bytes==row.bytes,"first epoch reset target physical byte extent mismatch");row.target=value;
      }
      prestaged_conversions.emplace(&op,value);r.assign(op.outputs.at(0),value);}

    }
    if(op.evaluation_site>=0&&op.evaluation_observation)frame_backings=stage_training_backings;
   }
    for(auto &b:frame_backings)need(!b,"unrepresented prelaunch role");
    if(evaluation_stage)need(reset_ports.size()==reset_begin,"one-shot evaluation cannot enter recurrent training resets");
    for(size_t index=reset_begin;index<reset_ports.size();++index)reset_ports[index].body=body;
   }
   if(private_upload_owners)std::cerr<<"PRELAUNCH_STREAMED_PRIVATE_HOST_BACKINGS "<<
    J{{"sole_device_uploads",private_upload_owners},{"duplicate_SDK_copy_bytes_elided",private_upload_bytes},
      {"private_writable_backings_retained_through_terminal_drain",true}}.dump()<<"\n";

   if(!finite_masks.empty()){
    need(mask_target_bytes==finite_masks.at("targets_bytes")&&mask_staging_bytes==finite_masks.at("shared_bytes")&&
     mask_roles.size()==finite_masks.at("pairs").size()&&mask_sources.size()==finite_masks.at("immutable_groups"),
     "mask storage plan does not match the actual immutable uploads");
    std::cerr<<"FINITE_MASK_RESET_STORAGE "<<J{{"separate_destinations",mask_roles.size()},
     {"distinct_source_groups",mask_sources.size()},{"reused_first_bytes",mask_target_bytes},
     {"byte_compared_source_bytes",mask_staging_bytes}}.dump()<<"\n";
   }
   auto check_epoch_reset_future_owners9369=[&](){
    if(epoch_reset_targets9369.empty())return;
    std::vector<std::pair<uint64_t,uint64_t>> future_ranges;
    auto retain_range=[&](const Value& value){
     if(!value||!value->device)return;
     auto*raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));need(raw,"future owner lacks physical buffer");
     if(raw->buffer_type()!=tt::tt_metal::BufferType::DRAM)return;
     future_ranges.emplace_back(raw->address(),uint64_t(raw->address())+raw->aligned_size_per_bank());
    };
    for(size_t i=0;i<epoch_numeric_first_keep9369.size();++i)if(epoch_numeric_first_keep9369.at(i))retain_range(r.cells.at(i));
    for(const auto& b:program_steps.at(1).bindings)if(b.scalar<0)retain_range(r.cells.at(b.source));
    for(const auto& b:cycle.at(0).repeat)if(b.scalar<0)retain_range(r.cells.at(b.source));
    epoch_reset_reuse9369["conservative_CPP_wrapper_keep_policy_unchanged"]=true;
    epoch_reset_reuse9369["no_wrapper_or_Buffer_owner_reference_retired_by_target_reuse"]=true;
    epoch_reset_reuse9369["qualified_source_numeric_keep_not_conservative_wrapper_keep"]=true;

    for(const auto& value:initial_cells)retain_range(value);
    for(const auto& value:recorded_step_losses)retain_range(value);
    for(const auto& row:epoch_reset_targets9369){
     auto p=recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(row.target->tensor)));
     for(const auto& live:future_ranges)need(!(p.address<live.second&&live.first<p.address+p.per_bank),
       "EPOCH_RESET_TARGET_OVERLAPS_ACTUAL_FUTURE_LIVE_SOURCE_OWNER");
    }
    epoch_reset_reuse9369["actual_future_live_ranges_checked"]=future_ranges.size();
    epoch_reset_reuse9369["actual_future_live_overlap_rejected"]=true;
    epoch_reset_reuse9369["guard_ran_after_original_first_completion_before_recurrent_reset_capture"]=true;
   };
   // Stage actual scalar INPUT vectors;the unchanged scalar numerical module
   // still executes on-device every repeating step. No HOST pow/div/sqrt.
   if(steps>1)for(size_t body=1;body<program_steps.size();++body){
    if(!program_steps[body].scalar)continue;
    const auto ordinal=program_steps[body].ordinal;auto original=prestaged_counter_inputs.at(ordinal);
    ResetPort reset;reset.body=body;reset.scalar_counter=input_ring;reset.prototype_step=ordinal;
    for(uint64_t epoch=0;epoch<input_storage_epochs;++epoch){
     if(epoch==ordinal-1){reset.sources.push_back(original);continue;}
     auto raw=bytes(scalar_values.size()*sizeof(float),epoch+1);auto values=scalar_values;values[scalar_slot]=float(initial_optimizer_step+(input_ring?ordinal-1:epoch));
     std::memcpy(raw->data.data(),values.data(),raw->data.size());Spec spec;spec.shape={uint32_t(values.size())};spec.stride={1};spec.item=4;spec.type=0;spec.bytes=raw->data.size();
     auto host=creator(raw,spec,false);if(input_ring)reset.prototype_host=host;reset.sources.push_back(convert(host,scalar_layout,scalar_retain,true));
    }
    auto raw=bytes(scalar_values.size()*sizeof(float),ordinal);auto values=scalar_values;values[scalar_slot]=float(initial_optimizer_step+ordinal-1);
    std::memcpy(raw->data.data(),values.data(),raw->data.size());Spec spec;spec.shape={uint32_t(values.size())};spec.stride={1};spec.item=4;spec.type=0;spec.bytes=raw->data.size();
    auto scalar_host=creator(raw,spec,false);if(input_ring)reset.prototype_host=scalar_host;reset.target=convert(scalar_host,scalar_layout,scalar_retain,true);
    prestaged_counter_inputs.at(ordinal)=reset.target;
    need(reset.sources.size()==input_storage_epochs,"actual scalar input tape length");reset_ports.push_back(std::move(reset));
   }
   // Both numerical bodies are prepared even for one requested update. Their
   // repeating reset records are then unused by the bootstrap, but still need
   // the exact single-epoch descriptor extent. Numerical programs are intact.
   if(steps==1)for(auto&reset:reset_ports)if(reset.sources.size()>1)reset.sources.resize(1);
   uint64_t repeat_bindings=0;if(!short_geometry)for(const auto&body:cycle){need(body.repeat.size()<=(UINT64_MAX-repeat_bindings)/2,"phi descriptor capacity overflow");repeat_bindings+=body.repeat.size();}
   need(repeat_bindings<=(UINT64_MAX-reset_ports.size())/2,"phi descriptor capacity overflow");
   std::map<std::pair<std::string,uint32_t>,std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> ordinal_micro_counters;
   std::map<std::pair<std::string,uint32_t>,uint32_t> ordinal_initial_values;
   std::vector<std::vector<uint32_t>> ordinal_initial_backings;
#ifdef TT_FINETUNE_SDK_PREFLIGHT
   std::map<std::pair<std::string,uint32_t>,size_t> ordinal_uploads;
#endif
   std::map<size_t,std::vector<recurrent_device_phase::Transfer>> ordinal_clock_resets;
   std::vector<std::vector<uint32_t>> actual_ordinal_microsteps;
   uint64_t ordinal_terminal_microstep=0,ordinal_clock_descriptors=0;
   struct RingOrdinalTags{size_t body;uint32_t micro,initial;std::vector<uint32_t> offsets;};std::vector<RingOrdinalTags> ring_ordinal_tags;
   if(absolute_ordinal_clock){
    // Raw Metal WriteToBuffer is not ordered behind pending TTNN uploads or
    // preparation work. Complete that queue before allocating/initializing
    // private control owners; a later Finish cannot undo an overwritten clock.
    // This is preparation-only, never a synchronization inside training.
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
    uint64_t current=source_ordinal_plan.at("clock").at("initial_completed_microsteps");
    for(uint64_t epoch=0;epoch<steps;++epoch){
     const auto*abi=frame_abi(epoch+1);const auto&active=abi?abi->ports:ports;uint64_t count=0;
     for(const auto&port:active)if(port.role=="input_ids"||port.role.ends_with(".input_ids"))++count;
     need(count>0&&current<=UINT32_MAX&&count<=uint64_t(UINT32_MAX)+1-current,"actual ordinal microbatch prefix exceeds uint32");
     std::vector<uint32_t>row;for(uint64_t micro=0;micro<count;++micro)row.push_back(uint32_t(current+micro));
     actual_ordinal_microsteps.push_back(std::move(row));current+=count;
    }ordinal_terminal_microstep=current;
    for(size_t body=0;body<program_steps.size();++body){const auto&step=program_steps[body];std::set<uint32_t>micros;
     for(const auto&[role,site]:source_ordinal_body_roles.at(step.block))micros.insert(site.at("microbatch_index").get<uint32_t>());
     need(micros.size()==actual_ordinal_microsteps.at(step.ordinal-1).size(),"ordinal actual microbatch coverage differs from Source body");
     for(uint32_t micro:micros){
      need(micro<micros.size(),"ordinal source microbatch indices must be consecutive");
      tt::tt_metal::distributed::DeviceLocalBufferConfig cfg;cfg.page_size=4096;cfg.buffer_type=tt::tt_metal::BufferType::DRAM;
      auto owner=tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=32768},cfg,mesh);
      ordinal_initial_backings.emplace_back(8192,0);auto&initial=ordinal_initial_backings.back();
      initial[0]=actual_ordinal_microsteps.at(step.ordinal-1).at(micro);
#ifdef TT_FINETUNE_SDK_PREFLIGHT
      need(ordinal_uploads.emplace(std::make_pair(step.block,micro),ordinal_initial_backings.size()-1).second,
           "duplicate ordinal upload identity");
#endif
      tt::tt_metal::detail::WriteToBuffer(*owner->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(initial.data()),32768));
      need(ordinal_micro_counters.emplace(std::make_pair(step.block,micro),owner).second,"duplicate original ordinal microclock owner");
      ordinal_initial_values.emplace(std::make_pair(step.block,micro),initial[0]);
      r.source_ordinal_clock_owners.push_back(owner);
      if(step.ordinal<=source_prefix)continue; // First/startup execute once with their exact initialized M.
      recurrent_device_phase::Transfer transfer{recurrent_device_phase::physical(owner->get_reference_buffer()),{},uint32_t(body)};
      transfer.prefix_bytes=64;
      for(uint64_t epoch=0;epoch<input_storage_epochs;++epoch){
       const uint32_t value=body_index(epoch)==body?actual_ordinal_microsteps.at(epoch).at(micro):initial[0];
       need(compact_tag_data.size()%64==0&&compact_tag_data.size()<=UINT32_MAX-64,"ordinal compact clock tape overflow/alignment");
       transfer.prefix_offsets.push_back(uint32_t(compact_tag_data.size()));
       const auto offset=compact_tag_data.size();compact_tag_data.resize(offset+64,0);std::memcpy(compact_tag_data.data()+offset,&value,4);
      }
      if(input_ring)ring_ordinal_tags.push_back({body,micro,initial[0],transfer.prefix_offsets});
      ordinal_clock_resets[body].push_back(std::move(transfer));++ordinal_clock_descriptors;
     }
    }
   }
   need(ordinal_clock_descriptors<=UINT64_MAX-reset_ports.size()-2*repeat_bindings,"ordinal clock descriptor capacity overflow");
   if(!compact_tag_data.empty()){
    const uint64_t size=(compact_tag_data.size()+32767)/32768*32768;compact_tag_data.resize(size,0);
    tt::tt_metal::distributed::DeviceLocalBufferConfig cfg;cfg.page_size=4096;cfg.buffer_type=tt::tt_metal::BufferType::DRAM;
    compact_tag_tape=tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=size},cfg,mesh);
    tt::tt_metal::detail::WriteToBuffer(*compact_tag_tape->get_reference_buffer(),ttsl::Span<const uint8_t>(compact_tag_data.data(),compact_tag_data.size()));
   }
   tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0))); // finish pending prelaunch uploads before new control storage
   auto audit_ordinal_clock_initializers=[&](const char* stage){
    J observations=J::array();
    for(const auto&[key,owner]:ordinal_micro_counters){
     auto*counter=owner->get_reference_buffer();std::vector<uint32_t>observed(8192);
     tt::tt_metal::detail::ReadFromBuffer(*counter,reinterpret_cast<uint8_t*>(observed.data()));
     const uint32_t expected=ordinal_initial_values.at(key);
#ifdef TT_FINETUNE_SDK_PREFLIGHT
     // Mock dispatch constructs the transfer but has no device bytes to read.
     // Validate its actual upload backing, retain the address checks below,
     // and leave both physical readbacks mandatory on the execution worker.
     const auto&upload=ordinal_initial_backings.at(ordinal_uploads.at(key));
     need(counter->size()==upload.size()*sizeof(uint32_t)&&upload.size()==observed.size()&&
          upload.front()==expected&&std::all_of(upload.begin()+1,upload.end(),[](uint32_t word){return word==0;}),
          "original ordinal microclock upload extent, initial step or padding changed");
     recording_preflight.stage(std::string("physical_check_pending/ordinal_clock/")+stage+
                               "/"+key.first+"/"+std::to_string(key.second)+"/"+std::to_string(expected));
     observations.push_back(J{{"block",key.first},{"microbatch_index",key.second},{"address",counter->address()},
       {"expected",expected},{"upload_verified",true},{"physical_readback_pending",true}});
#else
     observations.push_back(J{{"block",key.first},{"microbatch_index",key.second},{"address",counter->address()},
       {"expected",expected},{"observed",observed[0]}});
     if(observed[0]!=expected||!std::all_of(observed.begin()+1,observed.end(),[](uint32_t word){return word==0;}))
      throw std::runtime_error(std::string("original ordinal clock initializer changed before launch: ")+stage+" "+observations.dump());
#endif
     auto disjoint=[&](const Value&value,uint64_t label){
      if(!value||!value->device)return;
      auto*raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));
      if(!raw||raw->buffer_type()!=tt::tt_metal::BufferType::DRAM)return;
      if(uint64_t(counter->address())<uint64_t(raw->address())+raw->aligned_size_per_bank()&&
         uint64_t(raw->address())<uint64_t(counter->address())+counter->aligned_size_per_bank())
       throw std::runtime_error(std::string("original ordinal clock overlaps a numerical owner: ")+stage+" "+
        J{{"block",key.first},{"microbatch_index",key.second},{"cell",label},{"clock_address",counter->address()},
          {"tensor_address",raw->address()},{"tensor_bytes_per_bank",raw->aligned_size_per_bank()}}.dump());
     };
     for(size_t label=0;label<r.cells.size();++label)disjoint(r.cells.at(label),label);
     for(const auto&[operation,value]:prestaged_conversions)disjoint(value,operation->outputs.at(0));
    }
    std::cerr<<"ORIGINAL_ORDINAL_CLOCK_INITIALIZERS "<<stage<<" "<<observations.dump()<<"\n";
   };
   if(absolute_ordinal_clock)audit_ordinal_clock_initializers("completed_uploads");
   r.phase_epoch=std::make_unique<recurrent_device_phase::EpochIO>(mesh,steps,std::max<uint64_t>(1,reset_ports.size()+2*repeat_bindings+ordinal_clock_descriptors),uint32_t(std::max<size_t>(1,(program_steps.size()-1)*9)),uint32_t(program_steps.size()),input_ring_slots,input_ring&&frozen_lookup?r.device_lookup->shared_input_control():std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>{});auto*epoch_io=r.phase_epoch.get();
   if(optimizer_windows){
    r.loss_observations=std::make_unique<native_loss_observation::Ledger>(mesh,uint32_t(steps),uint32_t(token_roles.size()),epoch_io->physical_counter_owner(),input_ring_slots,epoch_io->input_window_control_address());
    const auto dummy=recurrent_device_phase::physical(const_cast<tt::tt_metal::Buffer*>(&epoch_io->physical_counter_owner()));
    for(const auto&step:program_steps){const auto&rows=plan.at("body_loss_observations").at(step.block);
     need(!rows.empty()&&rows.size()<=token_roles.size(),"Source update has an invalid scalar observation count");
     for(size_t micro=0;micro<rows.size();++micro){const auto&row=rows.at(micro);const size_t event=row.at("event");
      need(row.at("micro").get<size_t>()==micro&&event<step.code.size()&&step.code[event].kind==Kind::Read&&
       ((micro+1==rows.size())==(event==step.completion)),"Source scalar observation does not match its exact Read/completion");
      need(loss_observation_programs.emplace(std::make_pair(step.block,event),r.loss_observations->prepare(dummy,uint32_t(micro))).second,
       "duplicate Source scalar observation program");
     }
    }
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0))); // disabled preparation only
   }

   r.lookup_counter_address=epoch_io->counter_address();
   if(bounded_phi_enabled){r.bounded_phi_transport=std::make_unique<bounded_phi_cycle::Transport>(mesh,&epoch_io->physical_counter_owner(),steps);
    need(epoch_io->read_counter()==0,"bounded-cycle disabled warmup changed source epoch");}
   if(!source_ordinal_roles.empty()){
    std::ifstream file(source_ordinal_plan.at("kernel").at("path").get<std::string>());
    need(bool(file),"qualified source ordinal kernel missing");
    std::string kernel((std::istreambuf_iterator<char>(file)),{});need(!kernel.empty(),"empty source ordinal kernel");
    std::string probability_kernel;
    if(source_ordinal_plan.at("contract")=="SOURCE_MIXED_ORDINAL_DEVICE_WORDS_V1"){
     std::ifstream source(source_ordinal_plan.at("state_page_kernel").at("path").get<std::string>());
     need(bool(source),"qualified probability state-page kernel missing");
     probability_kernel.assign(std::istreambuf_iterator<char>(source),{});
     need(!probability_kernel.empty(),"empty probability state-page kernel");
    }
    std::vector<tt::tt_metal::Buffer*> spans;
    for(const auto& step:program_steps){
     if(absolute_ordinal_clock){
      std::map<uint32_t,std::vector<resident_original_ordinal::Port>> linear;
      std::map<uint32_t,std::vector<resident_original_probability::Port>> probability;
      std::vector<std::pair<uint32_t,resident_original_probability::Port>> probability_replays;
      std::set<std::pair<uint32_t,uint32_t>>identities;std::set<size_t>replay_targets;size_t observed=0,expected_targets=0;
      for(const auto&[role,site]:source_ordinal_body_roles.at(step.block))
       expected_targets+=site.contains("source_replay_targets")?site.at("source_replay_targets").size():1;
      for(const auto&op:step.code)if(op.kind==Kind::Convert&&source_ordinal_cells.count(op.inputs.at(0))){
       const auto&site=source_ordinal_cells.at(op.inputs.at(0));auto value=prestaged_conversions.at(&op);
       const bool pages=site.at("semantic")=="ATTENTION_PROBABILITY_MT_STATE_PAGES";
       const uint32_t micro=site.at("microbatch_index"),ordinal=site.at("ordinal");
       need(value&&value->device&&getTensorDataType(value->tensor)==(pages?tt::target::DataType::Int32:tt::target::DataType::Float32),"ordinal typed device target changed");
       auto*raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));need(raw,"ordinal physical target absent");
       for(auto*other:spans)need(uint64_t(raw->address())>=uint64_t(other->address())+other->aligned_size_per_bank()||
        uint64_t(other->address())>=uint64_t(raw->address())+raw->aligned_size_per_bank(),"ordinal target owners overlap across bodies or micros");
       spans.push_back(raw);
       if(site.contains("source_replay_targets")){
        const auto target=source_ordinal_replay_targets.find(op.inputs.at(0));
        need(pages&&target!=source_ordinal_replay_targets.end()&&target->second.at("conversion_call")==op.source_call&&
         replay_targets.insert(op.inputs.at(0)).second,"ordinal same-input physical target lost its exact conversion identity");
        // Separate original owners; one unchanged Module per repeated target.
        // Every Module reads the SAME absolute microclock/site. No extra site,
        // stochastic stream offset, input role or RNG epoch is introduced.
        probability_replays.push_back({micro,{value,raw,site.at("config_seed"),ordinal,site.at("pages"),site.at("tokens"),site.at("row_major")}});
       }else{
        need(identities.emplace(micro,ordinal).second,"duplicate original ordinal inside one actual microbatch");
        if(pages)probability[micro].push_back({value,raw,site.at("config_seed"),ordinal,site.at("pages"),site.at("tokens"),site.at("row_major")});
        else linear[micro].push_back({value,raw,site.at("config_seed"),ordinal,site.at("rows"),site.at("columns"),site.at("keep_threshold"),site.at("gain_bits"),site.at("row_major")});
       }
       source_ordinal_generated_targets.push_back(value);++observed;
       source_ordinal_target_records.push_back(J{{"block",step.block},{"microbatch_index",micro},{"semantic",site.at("semantic")},
        {"ordinal",ordinal},{"base_per_bank",raw->address()},{"actual_per_bank_bytes",raw->aligned_size_per_bank()},
        {"logical_bytes",raw->size()},{"actual_page_bytes",raw->page_size()},{"row_major",site.at("row_major")}});
      }
      need(observed==expected_targets,"ordinal body-specific producer coverage incomplete");
      for(auto&[micro,bindings]:linear){
       auto module=std::make_unique<resident_original_ordinal::Module>(mesh,kernel,std::move(bindings));
       module->bind_epoch(*ordinal_micro_counters.at({step.block,micro})->get_reference_buffer());module->enqueue();
       r.source_ordinal_micro_modules[step.block].push_back(std::move(module));
      }
      for(auto&[micro,bindings]:probability){
       auto module=std::make_unique<resident_original_probability::Module>(mesh,probability_kernel,std::move(bindings));
       module->bind_epoch(*ordinal_micro_counters.at({step.block,micro})->get_reference_buffer());module->enqueue();
       r.source_probability_micro_modules[step.block].push_back(std::move(module));
      }
      for(auto&[micro,binding]:probability_replays){
       std::vector<resident_original_probability::Port> one;one.push_back(std::move(binding));
       auto module=std::make_unique<resident_original_probability::Module>(mesh,probability_kernel,std::move(one));
       module->bind_epoch(*ordinal_micro_counters.at({step.block,micro})->get_reference_buffer());module->enqueue();
       r.source_probability_micro_modules[step.block].push_back(std::move(module));
      }
      ++source_ordinal_prelaunch_warm_calls;
      tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
      need(epoch_io->read_counter()==0,"ordinal preparation committed an optimizer epoch");
      continue;
     }
     std::vector<resident_original_ordinal::Port> bindings;
     std::vector<resident_original_probability::Port> probability_bindings;std::set<uint32_t> ordinals;
     for(const auto& op:step.code)if(op.kind==Kind::Convert&&source_ordinal_cells.count(op.inputs.at(0))){
      const auto& site=source_ordinal_cells.at(op.inputs.at(0));auto value=prestaged_conversions.at(&op);
      const bool probability=site.at("semantic")=="ATTENTION_PROBABILITY_MT_STATE_PAGES";
      need(value&&value->device&&getTensorDataType(value->tensor)==(probability?tt::target::DataType::Int32:tt::target::DataType::Float32),"device ordinal target must preserve source dtype");
      auto* raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));need(raw,"source ordinal physical target absent");
      for(auto* other:spans)need(uint64_t(raw->address())>=uint64_t(other->address())+other->aligned_size_per_bank()||
       uint64_t(other->address())>=uint64_t(raw->address())+raw->aligned_size_per_bank(),"source ordinal target owners overlap across bodies");
      spans.push_back(raw);need(ordinals.insert(site.at("ordinal").get<uint32_t>()).second,"multiple ordinal transports need an explicit shared-word owner");
      if(probability)probability_bindings.push_back({value,raw,site.at("config_seed"),site.at("ordinal"),site.at("pages"),site.at("tokens"),site.at("row_major")});
      else bindings.push_back({value,raw,site.at("config_seed"),site.at("ordinal"),site.at("rows"),site.at("columns"),site.at("keep_threshold"),site.at("gain_bits"),site.at("row_major")});
      source_ordinal_generated_targets.push_back(value);
      source_ordinal_target_records.push_back(J{{"block",step.block},{"semantic",site.at("semantic")},{"ordinal",site.at("ordinal")},{"base_per_bank",raw->address()},
       {"actual_per_bank_bytes",raw->aligned_size_per_bank()},{"logical_bytes",raw->size()},{"actual_page_bytes",raw->page_size()},{"row_major",site.at("row_major")}});
     }
     need(bindings.size()+probability_bindings.size()==source_ordinal_roles.size(),"source ordinal body incomplete");
     need(epoch_io->read_counter()==0,"source RNG preparation epoch changed");
     if(!bindings.empty()){
      auto module=std::make_unique<resident_original_ordinal::Module>(mesh,kernel,std::move(bindings));
      module->bind_epoch(epoch_io->physical_counter_owner());module->enqueue();
      need(r.source_ordinal_modules.emplace(step.block,std::move(module)).second,"source ordinal body repeated without an explicit generation identity");
     }
     if(!probability_bindings.empty()){
      auto module=std::make_unique<resident_original_probability::Module>(mesh,probability_kernel,std::move(probability_bindings));
      module->bind_epoch(epoch_io->physical_counter_owner());module->enqueue();
      need(r.source_probability_modules.emplace(step.block,std::move(module)).second,"source probability body repeated without an explicit generation identity");
     }
     ++source_ordinal_prelaunch_warm_calls;
     tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
     need(epoch_io->read_counter()==0,"source RNG warmup committed an epoch");
    }
   }

   {
    J phases;std::ifstream source(experiment.at("phase_plan").at("path").get<std::string>());need(bool(source),"source phase plan absent");source>>phases;
    std::array<std::string,4> names={"forward","head_loss_and_top_gradient","backward_with_rematerialization","gradient_processing_clipping_and_AdamW"};
    if(optimizer_windows){
     need(plan.at("source_phase_label_contract")=="ORDERED_MICROBATCH_SOURCE_REGIONS_V1","window phases lack actual Source scope");
     names={"first_microbatch_forward","first_microbatch_head_loss_and_top_gradient",
      "first_backward_and_remaining_microbatch_training_accumulation","gradient_processing_clipping_and_AdamW"};
    }
    for(const auto&step:program_steps)source_phase_names[step.block]=names;
    for(const auto&step:program_steps){const auto&parts=phases.at("phase_partitions").at(step.block);need(parts.size()==names.size(),"phase count changed");size_t expected_start=0;
     for(size_t i=0;i<parts.size();++i){const auto&part=parts.at(i);need(part.at("phase")==names[i]&&part.at("start_event").get<size_t>()==expected_start,"phase identity/order changed");const auto end=part.at("end_event_exclusive").get<size_t>();need(end>expected_start&&end<=step.code.size(),"phase event extent");if(i<3)need(device_phase_clock_cuts[step.block].emplace(end,uint32_t(i+2)).second,"duplicate phase cut");expected_start=end;}
     need(expected_start==step.code.size(),"phase plan omitted source events");
    }
    if(plan.contains("device_schedule")){
     selected_device_schedule=plan.at("device_schedule");
     need(selected_device_schedule.at("schema")=="native_device_schedule_v1"&&
       selected_device_schedule.at("no_arithmetic_precision_RNG_or_optimizer_change")==true&&
       selected_device_schedule.at("tensor_ownership")=="SHARED_PHYSICAL_ROOT_RETAINED_THROUGH_TERMINAL_COMPLETION"&&
       selected_device_schedule.at("actual_allocator_and_ownership_checks_required")==true,
       "unrepresented main-planner device schedule");
     const auto mode=selected_device_schedule.at("mode").get<std::string>();
     need(mode=="full_step_resident"||mode=="bounded_resident_regions","unknown planned Resident scope");
     hybrid_regions=mode=="bounded_resident_regions";
     const auto& geometry=selected_device_schedule.at("geometry");
     for(const char* key:{"R","B"})need(geometry.at(key)==plan.at("geometry").at(key),"planned geometry changed");
     need(geometry.at("physical_S")==plan.at("geometry").at("S")&&
       geometry.at("actual_S").get<uint64_t>()<=geometry.at("physical_S").get<uint64_t>(),"planned actual sequence changed");
     need(selected_device_schedule.at("regions").size()==(short_geometry?source_prefix+cycle.size():program_steps.size()),"unplanned source body");
     for(const auto& step:program_steps){size_t cursor=0;
      const auto& rows=selected_device_schedule.at("regions").at(step.block);need(!rows.empty(),"empty planned body");
      for(const auto& region:rows){const size_t begin=region.at("start_event"),end=region.at("end_event_exclusive");
       need(begin==cursor&&end>begin&&end<=step.code.size()&&region.at("execution")=="device_owned","planned regions changed source instruction order");
       if(begin)planned_region_cuts[step.block].insert(begin);cursor=end;
      }need(cursor==step.code.size(),"planned body omitted a numerical or commit instruction");
      if(!hybrid_regions)need(rows.size()==1,"full Resident scope contains HOST cuts");
     }
     need(!hybrid_regions||!clean_step_timing,"hybrid clean timing requires a separately qualified timing protocol");
    }
    r.phase_clock=std::make_unique<autonomous_step_boundary_clock::Clock>(mesh,epoch_io->counter_address(),steps,minimal_step_boundaries,clean_step_timing,input_ring_slots,epoch_io->input_window_control_address());
    need(program_steps.size()==(short_geometry?steps:source_prefix+cycle.size())&&program_steps.at(0).ordinal==1,"module clock source-period contract");
    if(!direct_placement||detailed_profiling){
     const auto&spec=plan.at("experimental_device_module_clock");need(spec.at("contract")=="SOURCE_BOUND_ORDERED_DEVICE_MODULE_CLOCK_V1","module probe contract");
     std::map<uint64_t,std::string>selected;
     for(const auto&item:spec.at("selected_modules"))need(selected.emplace(item.at("binary_id").get<uint64_t>(),item.at("label").get<std::string>()).second,"duplicate module probe");
     J entries=J::object();
     for(const auto&step:program_steps){auto&rows=entries[step.block]=J::array();device_module_slots[step.block];
      for(size_t i=0;i<step.code.size();++i){const auto&op=step.code.at(i);if(op.kind!=Kind::Submit||!selected.count(op.binary))continue;
       device_module_slots.at(step.block).emplace(i,uint32_t(rows.size()));rows.push_back(J{{"event",i},{"binary_id",op.binary},{"program",op.program},{"label",selected.at(op.binary)}});
      }need(!rows.empty(),"module probe omitted source block");
     }
     if(detailed_profiling||!public_training)r.module_device_clock=std::make_unique<autonomous_module_clock::Clock>(mesh,epoch_io->counter_address(),steps,entries,epoch_blocks,input_ring_slots,epoch_io->input_window_control_address());
    }
   }
   J shared_frozen_lookup_status12762={{"enabled",false}};
   if(plan.contains("experimental_shared_frozen_lookup_table")){
    const auto& reuse=plan.at("experimental_shared_frozen_lookup_table");
    need(reuse.at("contract")=="SOURCE_EXACT_READONLY_FROZEN_TILED_LOOKUP_V1"&&
     reuse.at("all_unknown_writes_remain_conservative")==true&&reuse.at("original_numerical_operations_unchanged")==true,
     "unqualified shared frozen lookup policy");
    const auto& source_recipe=plan.at("initializers").at(reuse.at("source_initializer").get<std::string>());
    const auto& lookup_spec=r.device_lookup->specification();
    const auto& lookup_slice=lookup_spec.at("BF16_weight_slice");
    const bool initialized_source=reuse.contains("direct_initialized_tiled_frozen_owner");
    need(source_recipe.at("kind")=="CPU_creator_segment"&&source_recipe.at("sha256")==reuse.at("source_words_sha256")&&
     source_recipe.at("bytes").get<uint64_t>()==r.device_lookup->matrix_bytes,
     "shared lookup original full CPU word identity differs");
    const auto source_slot=slot.at(reuse.at("source_device_cell").get<uint64_t>());
    const auto host_slot=slot.at(reuse.at("source_cpu_cell").get<uint64_t>());
    Value shared;
    bool first_body_source=false;
    if(initialized_source){
     const auto& source=reuse.at("direct_initialized_tiled_frozen_owner");
     const auto block=source.value("conversion_block",std::string("initialization"));
     first_body_source=block=="first";
     const auto site=source.at("conversion_event").get<size_t>();
     need(block=="initialization"||(first_body_source&&
      plan.value("original_direct_prestaged_frozen_lookup",false)),
      "unqualified packed frozen matrix upload boundary");
     const auto& event=plan.at("blocks").at(block).at(site);
     need(direct_placement&&plan.contains("original_frozen_lookup_sharing")&&
      source.at("matrix_storage")==lookup_spec.at("matrix_storage")&&
      source.at("matrix_storage")==plan.at("CPU_initializer_source")&&
      source.at("byte_offset")==lookup_slice.at("byte_offset")&&source.at("byte_offset")==source_recipe.at("offset")&&
      source.at("bytes")==lookup_slice.at("bytes")&&source.at("bytes")==source_recipe.at("bytes")&&
      event.at("kind")=="toLayout"&&event.at("retain_option")==1&&
      event.at("inputs")==J::array({reuse.at("source_cpu_cell")})&&
      event.at("outputs")==J::array({reuse.at("source_device_cell")}),
      "qualified frozen matrix no longer matches the exact packed CPU slice");
     if(first_body_source){
      need(!initial_cells.at(source_slot)&&program_steps.front().block==block,
       "prestaged frozen matrix already has an initialization owner");
      const auto& conversion=program_steps.front().code.at(site);
      const auto staged=prestaged_conversions.find(&conversion);
      need(conversion.kind==Kind::Convert&&conversion.retain==1&&
       conversion.inputs==std::vector<size_t>{host_slot}&&conversion.outputs==std::vector<size_t>{source_slot}&&
       staged!=prestaged_conversions.end()&&staged->second==r.cells.at(source_slot),
       "qualified packed frozen matrix lacks the original prestaged conversion");
      shared=staged->second;
     }else{
      need(r.cells.at(source_slot)==initial_cells.at(source_slot),
       "qualified initialized frozen matrix changed physical owner");
      shared=initial_cells.at(source_slot);
     }
    }else{
     need(lookup_spec.at("matrix_storage").at("sha256")==reuse.at("source_words_sha256"),
      "shared lookup original matrix word identity differs");
     for(const auto&[op,value]:prestaged_conversions)if(op->outputs==std::vector<size_t>{source_slot}){
      need(!shared&&op->inputs==std::vector<size_t>{host_slot}&&op->retain==1,"ambiguous shared frozen source conversion");shared=value;
     }
    }
    need(shared&&shared->device&&getTensorDataType(shared->tensor)==tt::target::DataType::BFloat16&&
     getTensorShape(shared->tensor)==std::vector<uint32_t>{r.device_lookup->vocab,r.device_lookup->width},
     "shared frozen original source dtype/shape differs");
    auto* shared_buffer=step_tensor_buffer(step_ttnn_tensor(shared->tensor));
    const auto before_share=getMemoryView(device).at(MemoryBufferType::DRAM);
    need(shared_buffer,"shared original source Buffer absent");
    std::cerr<<"ORIGINAL_SHARED_FROZEN_SOURCE_BUFFER "<<J{{"is_mesh_root",shared_buffer->device()==mesh},
     {"is_selected_physical_member",shared_buffer->device()==mesh->get_device(size_t(0),size_t(0))},
     {"buffer_type",int(shared_buffer->buffer_type())},{"buffer_layout",int(shared_buffer->buffer_layout())},
     {"page_bytes",shared_buffer->page_size()},{"bytes",shared_buffer->size()},
     {"aligned_per_bank",shared_buffer->aligned_size_per_bank()}}.dump()<<"\n";
    r.device_lookup->share_source_exact_tiled_matrix(shared_buffer,shared,*r.device_gather,initialized_source);
    for(auto&[rows,module]:r.geometry_gathers)r.device_lookup->refresh_module_sources(*module);
    for(auto&[key,module]:r.window_gathers)r.device_lookup->refresh_module_sources(*module);
    const auto after_share=getMemoryView(device).at(MemoryBufferType::DRAM);
    need(before_share.numBanks==after_share.numBanks&&after_share.totalBytesFreePerBank>=before_share.totalBytesFreePerBank&&
     (after_share.totalBytesFreePerBank-before_share.totalBytesFreePerBank)*after_share.numBanks+r.device_lookup->exact_row_physical_bytes()>=r.device_lookup->matrix_bytes,
     "old independent lookup table was not actually released");
    need(r.diagnostic_input_expected.size()==r.device_lookup->frame_bytes(),
     "actual original first-frame warm words are required for shared lookup");
    tt::tt_metal::distributed::DeviceLocalBufferConfig verification_config12788;
    verification_config12788.page_size=r.diagnostic_input_tiled?2048:r.device_lookup->width*2;
    verification_config12788.buffer_type=tt::tt_metal::BufferType::DRAM;
    auto shared_lookup_verification12788=tt::tt_metal::distributed::MeshBuffer::create(
     tt::tt_metal::distributed::ReplicatedBufferConfig{.size=r.device_lookup->frame_bytes()},verification_config12788,mesh);
    need(!r.device_lookup->sources_overlap(shared_lookup_verification12788->address(),
     shared_lookup_verification12788->get_backing_buffer()->aligned_size_per_bank()),"shared lookup verification aliases source storage");
    r.device_gather->bind(r.lookup_warm_counter->address(),shared_lookup_verification12788->address(),false,true,!r.diagnostic_input_tiled);
    r.device_gather->enqueue();tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
    std::vector<std::byte> actual(r.diagnostic_input_expected.size());
    tt::tt_metal::detail::ReadFromBuffer(*shared_lookup_verification12788->get_reference_buffer(),reinterpret_cast<uint8_t*>(actual.data()));
#ifdef TT_FINETUNE_SDK_PREFLIGHT
    recording_preflight.stage("physical_check_pending/first_input_bytes");
#else
    if(actual!=r.diagnostic_input_expected){
     J differences12800=J::array();uint64_t different12800=0;
     for(size_t byte=0;byte<actual.size();byte+=2){uint16_t observed,expected;
      std::memcpy(&observed,actual.data()+byte,2);std::memcpy(&expected,r.diagnostic_input_expected.data()+byte,2);
      if(observed!=expected){++different12800;if(differences12800.size()<8)differences12800.push_back(J{{"byte",byte},{"actual_raw16",observed},{"expected_raw16",expected}});}
     }
     frozen_device_lookup::Mapping source12800(lookup_spec.at("matrix_storage").at("path"));
     uint32_t first_token12800;
     if(public_training)first_token12800=public_token_ids.at(0);
     else{
      frozen_device_lookup::Mapping ids12800(lookup_spec.at("integer_token_tape").at("path"));
      std::memcpy(&first_token12800,ids12800.data,4);
     }
     const uint64_t source_offset12800=lookup_slice.at("byte_offset");
     J source_pages12800=J::array();const uint64_t banks12800=before_share.numBanks;
     need(first_token12800<r.device_lookup->vocab&&shared_buffer->page_size()==2048&&banks12800==8,"lookup diagnostic physical extent");
     for(uint64_t column12800=0;column12800<2;++column12800){
      const uint64_t page12800=(uint64_t(first_token12800)/32)*(r.device_lookup->width/32)+column12800;
      const uint64_t address12800=shared_buffer->address()+(page12800/banks12800)*shared_buffer->aligned_page_size();
      auto view12800=tt::tt_metal::Buffer::create(shared_buffer->device(),address12800,banks12800*2048,2048,tt::tt_metal::BufferType::DRAM);
      std::vector<uint16_t> pages12800(banks12800*1024);tt::tt_metal::detail::ReadFromBuffer(*view12800,reinterpret_cast<uint8_t*>(pages12800.data()));
      const auto* observed12800=pages12800.data()+(page12800%banks12800)*1024;uint64_t mismatch12800=0;J examples12800=J::array();
      for(uint64_t y12800=0;y12800<32;++y12800)for(uint64_t x12800=0;x12800<32;++x12800){
       const uint64_t logical12800=((uint64_t(first_token12800)/32*32+y12800)*r.device_lookup->width+column12800*32+x12800)*2;
       need(source_offset12800<=source12800.bytes&&logical12800+2<=source12800.bytes-source_offset12800,
        "lookup diagnostic source row extent");uint16_t expected12800;
       std::memcpy(&expected12800,static_cast<const uint8_t*>(source12800.data)+source_offset12800+logical12800,2);
       const uint64_t physical12800=(y12800/16)*512+(x12800/16)*256+(y12800%16)*16+x12800%16;
       if(observed12800[physical12800]!=expected12800){++mismatch12800;if(examples12800.size()<8)examples12800.push_back(J{{"row",y12800},{"column",x12800},{"actual_raw16",observed12800[physical12800]},{"expected_raw16",expected12800}});}
      }
      source_pages12800.push_back(J{{"source_page",page12800},{"mismatched_raw16_words",mismatch12800},{"examples",examples12800}});
     }
     std::cerr<<"ACTUAL_SHARED_LOOKUP_MISMATCH_LOCALIZATION "<<J{{"first_token",first_token12800},{"output_mismatched_raw16_words",different12800},
      {"output_examples",differences12800},{"source_pages_against_original_CPU_words",source_pages12800},{"exact_gate_unchanged",true}}.dump()<<"\n";
    }
    need(actual==r.diagnostic_input_expected,"shared tiled lookup actual original input words differ");
#endif
    shared_lookup_verification12788.reset(); // genuine Finish and blocking read completed above
    shared_frozen_lookup_status12762={{"enabled",true},{"source_cpu_cell",reuse.at("source_cpu_cell")},
     {"source_device_cell",reuse.at("source_device_cell")},{"source_words_sha256",reuse.at("source_words_sha256")},
     {"actual_released_physical_bytes",(after_share.totalBytesFreePerBank-before_share.totalBytesFreePerBank)*after_share.numBanks},
     {"exact_original_signed_zero_row_transport",r.device_lookup->exact_row_summary()},{"actual_original_first_input_bytes_exact",actual.size()},{"shared_owner_retained_until_lookup_destruction",true},
     {"sharing_prepared_before_workspace_reservations",true},{"training_HOST_work_or_numerical_math_added",false}};
    if(first_body_source)shared_frozen_lookup_status12762["packed_matrix_from_first_body_staging"]=true;
    std::cerr<<"SHARED_SOURCE_EXACT_FROZEN_LOOKUP "<<shared_frozen_lookup_status12762.dump()<<"\n";
   }
   if(terminal_evaluation){
    need(!hybrid_regions&&!clean_step_timing,"terminal evaluation requires one autonomous source schedule; separate timing qualification remains pending");
    need(!direct_periodic_eval||!input_ring,"periodic evaluation needs the complete finite device input schedule");
    // Raw control/token writes must follow genuine TTNN preparation completion.
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
    tt::tt_metal::distributed::DeviceLocalBufferConfig cfg;cfg.page_size=4096;cfg.buffer_type=tt::tt_metal::BufferType::DRAM;
    r.evaluation_counter=tt::tt_metal::distributed::MeshBuffer::create(
     tt::tt_metal::distributed::ReplicatedBufferConfig{.size=32768},cfg,mesh);
    r.evaluation_counter_backing.assign(8192,0);
    tt::tt_metal::detail::WriteToBuffer(*r.evaluation_counter->get_reference_buffer(),ttsl::Span<const uint8_t>(
     reinterpret_cast<const uint8_t*>(r.evaluation_counter_backing.data()),32768));
    const auto& observation_clock=direct_periodic_eval?epoch_io->physical_counter_owner():*r.evaluation_counter->get_reference_buffer();
    r.evaluation_observations=std::make_unique<native_loss_observation::Ledger>(
     mesh,direct_periodic_eval?uint32_t(steps+1):1,uint32_t(terminal_frames_per_event),observation_clock);
    const auto dummy=recurrent_device_phase::physical(r.evaluation_counter->get_reference_buffer());
    r.evaluation_token_backings.reserve(terminal_frames_per_event);
    for(size_t index=0;index<evaluation_steps.size();++index){
     const auto frame=index%terminal_frames_per_event;
     const auto&step=evaluation_steps.at(index);
     if(!frozen_lookup){
      evaluation_observation_programs.emplace(step.block,r.evaluation_observations->prepare(dummy,uint32_t(frame)));
      continue;
     }
     const auto&roles=evaluation_role_maps.at(frame);
     const auto&specifications=evaluation_ports.at(frame);
     const auto found=std::find_if(specifications.begin(),specifications.end(),[](const Spec&p){return p.role=="input_ids";});
     need(found!=specifications.end()&&found->shape.size()==2&&
      ((found->type==14&&found->item==8)||(found->type==12&&found->item==4)),"held-out token precision/shape");
     const uint64_t rows=found->bytes/found->item;
     need(rows>0&&rows<=r.device_lookup->rows&&rows%32==0,"held-out lookup exceeds its prepared resource geometry");
     const uint64_t token_bytes=((rows*4+4095)/4096)*4096;
     if(index==frame){
      auto tokens=tt::tt_metal::distributed::MeshBuffer::create(
       tt::tt_metal::distributed::ReplicatedBufferConfig{.size=token_bytes},cfg,mesh);
      r.evaluation_token_backings.emplace_back(token_bytes/4,0);auto&words=r.evaluation_token_backings.back();
      const auto&host=r.evaluation_input_backings.at(frame).at(roles.at("input_ids"));
      for(uint64_t row=0;row<rows;++row){int64_t value=0;
       if(found->item==8)std::memcpy(&value,host->data.data()+row*8,8);
       else{int32_t word;std::memcpy(&word,host->data.data()+row*4,4);value=word;}
       need(value>=0&&uint64_t(value)<r.device_lookup->vocab,"held-out token outside frozen vocabulary");words[row]=uint32_t(value);
      }
      tt::tt_metal::detail::WriteToBuffer(*tokens->get_reference_buffer(),ttsl::Span<const uint8_t>(
       reinterpret_cast<const uint8_t*>(words.data()),token_bytes));
      r.evaluation_token_owners.push_back(std::move(tokens));
     }
     const auto&tokens=r.evaluation_token_owners.at(frame);
     auto gather=r.device_lookup->module(uint32_t(rows),0,0,false);
     need(tokens->address()<=UINT32_MAX&&gather->mesh==mesh,"held-out token ownership/address");
     gather->ids=uint32_t(tokens->address());gather->epochs=1;gather->id_stride_rows=uint32_t(rows);
     gather->bind(uint32_t(r.evaluation_counter->address()),uint32_t(tokens->address()),false,false);
     gather->enqueue(); // Disabled preparation: no read or write of model state.
     r.evaluation_gathers.emplace(step.block,std::move(gather));
     evaluation_observation_programs.emplace(step.block,r.evaluation_observations->prepare(dummy,uint32_t(frame)));
    }
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
   }
   if(event_evaluation&&!plan.at("evaluation_schedule").at("events").empty()){
    need(!hybrid_regions&&!clean_step_timing,"evaluation events require one complete autonomous Source schedule");
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
    const uint32_t events=uint32_t(plan.at("evaluation_schedule").at("events").size());
    const uint32_t sites=uint32_t(evaluation_site_frames.size());
    r.evaluation_epoch=std::make_unique<recurrent_device_phase::EpochIO>(mesh,events,
     std::max<uint64_t>(1,evaluation_reset_ports.size()),sites,sites);
    r.evaluation_observations=std::make_unique<native_loss_observation::Ledger>(mesh,events,uint32_t(evaluation_ports.size()),
     r.evaluation_epoch->physical_counter_owner());
    const auto dummy=recurrent_device_phase::physical(const_cast<tt::tt_metal::Buffer*>(&r.evaluation_epoch->physical_counter_owner()));
    for(size_t index=0;index<sites;++index){
     const std::string name=plan.at("evaluation_schedule").at("sites").at(index).at("site");
     evaluation_observation_programs.emplace(name,r.evaluation_observations->prepare(dummy,uint32_t(evaluation_site_frames.at(index))));
     std::vector<recurrent_device_phase::Transfer>transfers;
     for(const auto&reset:evaluation_reset_ports)if(reset.body==index){
      recurrent_device_phase::Transfer transfer{recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(reset.target->tensor))),{},0};
      for(const auto&source:reset.sources){need(source&&source->device,"evaluation reset input owner missing");
       transfer.sources.push_back(recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(source->tensor))));}
      transfers.push_back(std::move(transfer));
     }
     r.evaluation_epoch->set_group(uint32_t(index),std::move(transfers));
    }
    r.evaluation_epoch->seal_and_upload();
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
   }
   std::vector<Value> recurrent_entry_pins;
   std::map<std::string,std::vector<std::pair<size_t,Value>>> recurrent_entry_values;
   std::map<std::string,std::vector<Value>> post_body_cells;
   // Reset actual bindings before command construction. Prepared staging maps
   // own only literal creators/uploads,not future parameter or gradient values.
   r.inflight_inputs.clear();r.inflight_outputs.clear();r.held.clear();r.inflight_cells.clear();r.inflight_refs.clear();
   r.cells=initial_cells;r.live=initial_live;r.scalars.clear();completed=0;module_clocks518.clear();
   tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
   // This placeholder is NEVER submitted to any program or view. It reserves
   // a real contiguous command-storage hole BEFORE graph workspaces consume
   // free fragments. At end_mesh_trace the unused placeholder is released and
   // the unchanged SDK acquires the actual owning command buffer in that hole.
   const uint64_t command_bound=experiment.at("command_storage_bound_bytes");
   const uint64_t command_alignment=actual_banks*4096;
   const uint64_t command_reserved=(command_bound+command_alignment-1)/command_alignment*command_alignment;
   need(command_reserved>0,"actual command-storage reservation is required");
   const uint64_t reserve=experiment.at("actual_allocator_safety_reserve_bytes");
   const uint64_t eager_workspace_limit=(reserve+actual_banks-1)/actual_banks+4096;
   const bool eager_snapshots=!short_geometry&&experiment.value("preallocate_persistent_state_phi_snapshots",false);
   std::vector<const StateSample*> eager_snapshot_roots;
   J eager_owners=J::array();
   if(eager_snapshots){
    std::set<std::pair<uint64_t,uint64_t>> unique_initial_ranges;
    const char* snapshot_cells="direct_original_phi_snapshot_cells";
    std::set<uint64_t> selected_snapshot_roots;
    if(experiment.contains(snapshot_cells)){
     const auto requested=experiment.at(snapshot_cells).get<std::vector<uint64_t>>();
     selected_snapshot_roots.insert(requested.begin(),requested.end());
     need(direct_placement&&selected_snapshot_roots.size()==2&&requested.size()==2,
          "Direct packed phi snapshot scope changed");
    }
    size_t observed_snapshot_roots=0;
    for(const auto& item:initial_state_samples){
     if(!selected_snapshot_roots.empty()&&!selected_snapshot_roots.contains(item.label))continue;
     ++observed_snapshot_roots;
     if(!unique_initial_ranges.emplace(item.address,item.per_bank_bytes).second)continue;
     eager_snapshot_roots.push_back(&item);
     eager_owners.push_back(J{{"label",item.label},{"address",item.address},{"per_bank_bytes",item.per_bank_bytes}});
    }
    need(selected_snapshot_roots.empty()||
         (observed_snapshot_roots==selected_snapshot_roots.size()&&eager_owners.size()==selected_snapshot_roots.size()),
         "Direct packed phi snapshots lack verified distinct initialized owners");
   }
   auto decline_before_workspace=[&](J decision){
    need(completed==0&&words.bytes==0,"workspace selection preceded by an update");
    decision.update(J{{"contract","ORIGINAL_PRE_EXECUTION_WORKSPACE_ADMISSION_V1"},
     {"safety_reserve_global_bytes",reserve},{"required_strictly_more_than_per_bank",eager_workspace_limit},
     {"command_placeholder_bytes",command_reserved},{"scope",selected_device_schedule.at("mode")},
     {"workspace_allocation_attempted",false},{"numerical_command_recording_started",false},
     {"completed_updates",completed}});
    throw WorkspaceScopeDeclined(std::move(decision));
   };
   if(selected_device_schedule.is_object()){
    const auto before=getMemoryView(device).at(MemoryBufferType::DRAM);
    const auto mesh_view=tt::tt_metal::detail::GetMemoryView(mesh,tt::tt_metal::BufferType::DRAM);
    // Require the same pool geometry as the existing staged guard. A foreign
    // or non-interleaved allocator view cannot prove this rejection.
    if(mesh_view.num_banks==actual_banks&&before.numBanks==actual_banks&&
       mesh_view.total_bytes_free_per_bank==before.totalBytesFreePerBank&&
       mesh_view.largest_contiguous_bytes_free_per_bank==before.largestContiguousBytesFreePerBank){
     auto decision=command_workspace_decline(mesh_view,command_reserved,reserve,eager_owners);
     if(decision){
      (*decision)["command_placeholder_attempted"]=false;
      decline_before_workspace(std::move(*decision));
     }
    }
   }
   std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> foreign;
   auto reserve_foreign_guards=[&](){
    need(foreign.empty(),"foreign guards already reserved");
    tt::tt_metal::distributed::DeviceLocalBufferConfig local;local.page_size=4096;local.buffer_type=tt::tt_metal::BufferType::DRAM;
    for(uint32_t i=0;i<48;++i)
     foreign.push_back(tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=32768},local,mesh));
   };
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
   // Account for all sentinel owners before sizing the arena. Metal marks
   // allocations unsafe after recording. Keep poisoning and readback in place.
   reserve_foreign_guards();
#endif
   tt::tt_metal::distributed::DeviceLocalBufferConfig command_config;command_config.page_size=4096;command_config.buffer_type=tt::tt_metal::BufferType::DRAM;
   const auto phase_before_command_reservation = phase;
   if(direct_placement)preparation_clocks["runtime_before_command_reservation"]=ns();
   phase = "prelaunch_command_storage_reservation";
   auto command_placeholder=tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=command_reserved},command_config,mesh);
   phase = phase_before_command_reservation;
   std::cerr<<"PRE_RESERVED_UNUSED_COMMAND_STORAGE "<<command_reserved<<" bytes\n";
   size_t evaluation_snapshot_count=0;
   if(direct_periodic_eval){
    r.evaluation_scratch.resize(terminal_recordings.size());
    for(size_t index=0;index<terminal_recordings.size();++index){
     auto&scratch=r.evaluation_scratch.at(index);
     const auto&rows=terminal_recordings.at(index).declaration->at("scratch_snapshots");
     for(const auto&row:rows){
      const uint64_t bytes=row.at("bytes"),page=row.at("page_bytes");
      const uint64_t per_bank=(bytes/page+actual_banks-1)/actual_banks*page;
      const auto available=getMemoryView(device).at(MemoryBufferType::DRAM);
      need(available.numBanks==actual_banks&&available.totalBytesFreePerBank>per_bank+eager_workspace_limit&&
       available.largestContiguousBytesFreePerBank>=per_bank,"periodic evaluation scratch exceeds the guarded workspace budget");
      auto config=command_config;config.page_size=page;
      auto snapshot=tt::tt_metal::distributed::MeshBuffer::create(
       tt::tt_metal::distributed::ReplicatedBufferConfig{.size=bytes},config,mesh);
      scratch.owners.emplace_back(slot.at(row.at("cell")),std::move(snapshot));
     }
     evaluation_snapshot_count+=rows.size();
     if(!rows.empty())scratch.io=std::make_unique<recurrent_device_phase::EpochIO>(mesh,1,2*rows.size(),2,1);
    }
   }
   std::vector<recurrent_device_phase::Physical> preallocated_phi_pool;
   std::vector<bool> preallocated_phi_claimed;
   uint64_t preallocated_phi_bytes=0;
   if(eager_snapshots){
    const auto before=getMemoryView(device).at(MemoryBufferType::DRAM);
    need(before.numBanks==actual_banks,"preallocated phi bank geometry changed");
    if(selected_device_schedule.is_object()&&
       eager_snapshot_pool_cannot_fit(before.totalBytesFreePerBank,
        before.largestContiguousBytesFreePerBank,eager_workspace_limit,eager_owners)){
     decline_before_workspace(J{{"stage","BEFORE_EAGER_STATE_SNAPSHOTS"},{"banks",actual_banks},
      {"free_per_bank",before.totalBytesFreePerBank},{"largest_free_per_bank",before.largestContiguousBytesFreePerBank},
      {"command_placeholder_attempted",true},{"eager_snapshot_owners",eager_owners}});
    }
    for(const auto* root:eager_snapshot_roots){
     const auto& item=*root;
     const auto available=getMemoryView(device).at(MemoryBufferType::DRAM);
     need(available.numBanks==actual_banks,"preallocated phi bank geometry changed");
     const uint64_t reserve=experiment.at("actual_allocator_safety_reserve_bytes").get<uint64_t>();
     const uint64_t per_bank_reserve=(reserve+actual_banks-1)/actual_banks;
     need(available.totalBytesFreePerBank>=item.per_bank_bytes&&available.totalBytesFreePerBank-item.per_bank_bytes>=per_bank_reserve,
      "PREALLOCATED_PHI_TEMPORARY_HAS_NO_SAFE_PHYSICAL_HEADROOM");
     tt::tt_metal::distributed::DeviceLocalBufferConfig cfg;cfg.page_size=item.page;cfg.buffer_type=tt::tt_metal::BufferType::DRAM;
     auto owner=tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=item.bytes},cfg,mesh);
     const auto value=recurrent_device_phase::physical(owner->get_reference_buffer());
     need(value.page==item.page&&value.bytes==item.bytes&&value.per_bank==item.per_bank_bytes,"preallocated phi differs from actual persistent-state geometry");
     need(preallocated_phi_bytes<=UINT64_MAX-value.per_bank*actual_banks,"preallocated phi byte accounting overflow");
     preallocated_phi_bytes+=value.per_bank*actual_banks;
     preallocated_phi_pool.push_back(value);preallocated_phi_claimed.push_back(false);
     r.recurrent_phi_temporary_owners.push_back(std::move(owner));
    }
    std::cerr<<"PRE_RESERVED_PHI_SNAPSHOTS "<<J{{"owners",preallocated_phi_pool.size()},{"physical_bytes",preallocated_phi_bytes},
     {"source","ACTUAL_UNIQUE_INITIAL_PERSISTENT_STATE_BANK_PAGE_GEOMETRY"},{"before_workspace_and_trace",true}}.dump()<<"\n";
   }

   const auto memory=getMemoryView(device).at(MemoryBufferType::DRAM);
   const uint64_t per_bank_reserve=(reserve+memory.numBanks-1)/memory.numBanks;
   const uint64_t available=std::min<uint64_t>(memory.totalBytesFreePerBank,memory.largestContiguousBytesFreePerBank);
   if(available<=per_bank_reserve+4096){
    need(selected_device_schedule.is_object(),"HOST_PHASE_WORKSPACE_HAS_NO_SAFE_CONTIGUOUS_DEVICE_HEADROOM");
    need(completed==0&&words.bytes==0,"workspace selection preceded by an update");
    throw WorkspaceScopeDeclined(J{{"contract","ORIGINAL_PRE_EXECUTION_WORKSPACE_ADMISSION_V1"},
     {"banks",memory.numBanks},{"free_per_bank",memory.totalBytesFreePerBank},
     {"largest_free_per_bank",memory.largestContiguousBytesFreePerBank},
     {"safety_reserve_global_bytes",reserve},{"required_strictly_more_than_per_bank",per_bank_reserve+4096},
     {"command_placeholder_bytes",command_reserved},{"scope",selected_device_schedule.at("mode")},
     {"workspace_allocation_attempted",false},{"numerical_command_recording_started",false},
     {"completed_updates",completed}});
   }
   const uint64_t total_workspace_budget=(memory.totalBytesFreePerBank-per_bank_reserve)/4096*4096;
   const char* plain_loss_workspace="original_public_logits_workspace_admission";
   if(plan.contains(plain_loss_workspace)){
    const auto& loss=plan.at(plain_loss_workspace);
    const auto& geometry=plan.at("geometry");
    need(direct_placement&&selected_device_schedule.is_object()&&
         selected_device_schedule.at("mode")=="full_step_resident"&&
         loss.at("contract")=="ORIGINAL_PUBLIC_LOGITS_PRIVATE_WORKSPACE_V1"&&
         loss.at("batch")==geometry.at("B")&&loss.at("sequence")==geometry.at("S")&&
         loss.at("batch").get<uint64_t>()>1&&memory.numBanks==loss.at("banks").get<uint32_t>()&&
         memory.numBanks==actual_banks,
         "Native public logits loss workspace differs from its physical contract");
    const uint64_t private_bytes=loss.at("private_loss_plane_reserve_bytes").get<uint64_t>();
    need(private_bytes>0&&total_workspace_budget<=UINT64_MAX/memory.numBanks,
         "Native public logits loss workspace has invalid geometry");
    const uint64_t aggregate_workspace_bytes=total_workspace_budget*memory.numBanks;
    const auto mesh_view=tt::tt_metal::detail::GetMemoryView(mesh,tt::tt_metal::BufferType::DRAM);
    const bool matching_interleaved_pool=mesh_view.num_banks==memory.numBanks&&
     mesh_view.total_bytes_free_per_bank==memory.totalBytesFreePerBank&&
     mesh_view.largest_contiguous_bytes_free_per_bank==memory.largestContiguousBytesFreePerBank;
    if(matching_interleaved_pool&&aggregate_workspace_bytes<private_bytes){
     decline_before_workspace(J{{"stage","AFTER_INITIAL_OWNERS_BEFORE_PUBLIC_LOGITS_WORKSPACE"},
      {"banks",memory.numBanks},{"free_per_bank",memory.totalBytesFreePerBank},
      {"largest_free_per_bank",memory.largestContiguousBytesFreePerBank},
      {"command_placeholder_attempted",true},
      {"loss_geometry",J{{"batch",loss.at("batch")},{"sequence",loss.at("sequence")},
                         {"vocabulary",loss.at("vocabulary")}}},
      {"aggregate_workspace_budget_bytes",aggregate_workspace_bytes},
      {"required_private_loss_bytes",private_bytes}});
    }
   }
   const uint64_t capacity=std::min<uint64_t>(total_workspace_budget,memory.largestContiguousBytesFreePerBank)/4096*4096;
   std::cerr<<"PRELAUNCH_MEMORY "<<J{{"banks",memory.numBanks},{"free_per_bank",memory.totalBytesFreePerBank},
    {"largest_free_per_bank",memory.largestContiguousBytesFreePerBank},{"owned_arena_per_bank",capacity},
    {"safety_reserve_global_bytes",reserve}}.dump()<<"\n";
   if(cache_prepared_before_staging)tt_owned_phase_workspace_add_segment(capacity);
   else r.owned_phase_workspace=std::shared_ptr<void>(tt_owned_phase_workspace_open(mesh,memory.numBanks,capacity),tt_owned_phase_workspace_close);
   reserve_workspace_segments(total_workspace_budget-capacity,per_bank_reserve);
   const bool has_fixed_workspace_offsets=plan.contains("experimental_compiled_workspace_offsets");
   if(!has_fixed_workspace_offsets&&workspace_policy!=plan.end()&&
      workspace_policy->at("contract")=="ORIGINAL_PREPARATION_DRAM_WORKSPACE_V1")
    tt_owned_phase_workspace_size_placement();
   auto install_recording_offsets=[&](){
    install_workspace_offsets("experimental_compiled_workspace_offsets");
   };
   std::cerr<<"OWNED_SEGMENT_RESERVATIONS "<<tt_owned_phase_workspace_summary()<<"\n";
   // The explicit final-domain metadata walk and recording share one
   // generation counter. Bind its offsets before the first routed allocation.
   auto bind_recording_workspace=[&](){
    if(has_fixed_workspace_offsets)install_recording_offsets();
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
    recording_placement.install_workspace(has_fixed_workspace_offsets,tt_owned_phase_workspace_set_offset_plan);
#endif
#ifdef TT_FINETUNE_SDK_PREFLIGHT
    // Allocation ownership begins at binding, which may precede record/first.
    recording_preflight.stage("recording_workspace_begin");
#endif
   };
   if(explicit_final_domain)bind_recording_workspace();
   const auto memory_after_reservations=getMemoryView(device).at(MemoryBufferType::DRAM);
   need(memory_after_reservations.totalBytesFreePerBank>=per_bank_reserve,"physical safety reserve consumed by segment allocations");
   // All real workspace parents are now owned. Release the never-used hole
   // placeholder BEFORE capture resets DRAM activity tracking. Every workspace
   // allocation during capture is routed into those parents,so this hole is
   // untouched until the unchanged SDK creates its actual command-buffer owner.
   if(!cache_prepared_before_staging){
    reserve_final_L1();
    prepare_final_domain(false);
   }
   // Automatic cache warming has its own fully retired allocation sequence.
   // A fixed recording prefix starts with the first actual recorded request.
   if(!explicit_final_domain)bind_recording_workspace();
   if(!epoch_reset_targets9369.empty()){
    std::map<uint64_t,uint64_t> selected_ranges;
    for(const auto& row:epoch_reset_targets9369){
     need(row.target&&row.used,"epoch target missing original first upload or recurrent binding");
     auto p=recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(row.target->tensor)));
     need(p.bytes==row.bytes&&!tt_owned_phase_workspace_overlaps(p.address,p.per_bank),"epoch source target must retain its independent physical root");
     auto at=selected_ranges.lower_bound(p.address);
     if(at!=selected_ranges.end())need(p.address+p.per_bank<=at->first,"reused reset targets overlap each other");
     if(at!=selected_ranges.begin()){auto prior=std::prev(at);need(prior->second<=p.address,"reused reset targets overlap each other");}
     need(selected_ranges.emplace(p.address,p.address+p.per_bank).second,"duplicate physical reset root");
    }
    need(avoided_reset_target_bytes9369==plan.at("experimental_epoch_disjoint_reset_targets").at("predicted_avoided_target_bytes").get<uint64_t>(),"epoch target actual byte accounting mismatch");
    epoch_reset_reuse9369["actual_avoided_device_target_bytes"]=avoided_reset_target_bytes9369;
    epoch_reset_reuse9369["tiled_source_uploads_elided"]=tiled_reset_source_uploads_elided;
    epoch_reset_reuse9369["all_selected_actual_physical_roots_disjoint"]=true;
   }
   auto bind_heldout_scratch=[&](size_t group,const std::vector<Value>& cells){
    auto&scratch=r.evaluation_scratch.at(group);
    auto* scratch_io=scratch.io.get();
    if(!scratch_io)return;
    std::vector<recurrent_device_phase::Transfer> save_scratch,restore_scratch;
    const auto state_cell=terminal_recordings.at(group).declaration->at("optimizer_state_cell").get<uint64_t>();
    const auto&state=cells.at(slot.at(state_cell));
    need(state&&state->device,"compiled held-out optimizer unavailable after completion");
    const auto optimizer=recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(state->tensor)));
    for(const auto&[index,snapshot]:scratch.owners){
     const auto&value=cells.at(index);
     need(value&&value->device,"compiled evaluation scratch owner unavailable at completion");
     const auto owner=recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(value->tensor)));
     const auto backup=recurrent_device_phase::physical(snapshot->get_reference_buffer());
     need(owner.bytes==backup.bytes&&owner.page==backup.page&&owner.pages==backup.pages&&
      owner.per_bank==backup.per_bank&&!recurrent_device_phase::overlap(owner,backup),"compiled evaluation scratch changed its full physical copy ABI");
     for(const auto&other:restore_scratch)
      need(!recurrent_device_phase::overlap(owner,other.destination),"compiled evaluation scratch destinations overlap");
     need(!recurrent_device_phase::overlap(owner,optimizer),"compiled evaluation scratch overlaps the committed optimizer");
     save_scratch.push_back({backup,{owner}});
     restore_scratch.push_back({owner,{backup}});
    }
    scratch_io->set_group(0,std::move(save_scratch));
    scratch_io->set_group(1,restore_scratch);
    scratch_io->seal_and_upload();
   };
   if(direct_initial_eval)bind_heldout_scratch(initial_recording->second,initial_cells);
   command_placeholder.reset();
   auto trace=mesh->begin_mesh_trace(0);bool trace_sealed=false,trace_released=false,launch_in_flight=false;
   std::vector<decltype(trace)> closed_region_traces;
   std::map<std::string,std::vector<decltype(trace)>> region_traces;
   std::string recording_region_block;
   const bool paged_commands=hybrid_regions&&selected_device_schedule.value("command_storage_policy",std::string("retained"))=="HOST_STAGED_SINGLE_REGION_COMMANDS";
   uint64_t paged_command_peak_bytes=0,paged_command_serialized_bytes=0;
   uint64_t paged_command_loads=0,paged_command_load_bytes=0,paged_command_allocations=0,paged_command_retirements=0;
   auto evict_command_storage=[&](const auto& id){
    auto record=mesh->get_mesh_trace(id);
    need(record&&record->desc&&record->mesh_buffer,"paged command has no original SDK owner");
    need(record->mesh_buffer.use_count()==1,"paged command buffer still has an external owner");
    const auto before=mesh->get_trace_buffers_size();const auto bytes=record->mesh_buffer->size();
    need(before==bytes,"single-region command ownership was violated");
    auto retired=std::make_shared<tt::tt_metal::distributed::MeshTraceBuffer>();
    retired->mesh_buffer=std::move(record->mesh_buffer);
    retired.reset(); // Original SDK destructor accounts and retires the device allocation.
    need(mesh->get_trace_buffers_size()==0&&!record->mesh_buffer,"command buffer did not retire through its SDK owner");
   };
   J actual_region_command_bytes=J::array();uint64_t command_bytes_at_last_seal=mesh->get_trace_buffers_size();
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
   uint64_t deferred_command_bytes=0;
#endif
   auto seal_region=[&](bool check_capacity=true){
    auto sdk_owner=mesh->get_mesh_trace(trace);
    CommandSealObservation seal{mesh,sdk_owner.get(),actual_banks,J(nullptr)};
    if(check_capacity&&public_training&&!hybrid_regions&&!launch_in_flight&&
       !words.bytes&&options.traceRegionSize==0&&selected_device_schedule.is_object()&&
       selected_device_schedule.at("mode")=="full_step_resident"){
     need(sdk_owner&&!sdk_owner->mesh_buffer&&!command_seal_observation,"original command seal owner is not private");
     command_seal_observation=&seal;
    }
    try { mesh->end_mesh_trace(0,trace); }
    catch (...) { command_seal_observation=nullptr;throw; }
    command_seal_observation=nullptr;
    trace_sealed=true;
#ifdef TT_FINETUNE_SDK_PREFLIGHT
    recording_preflight.stage("trace_sealed/"+recording_region_block);
#endif
    if(!seal.decline.is_null()){
     // SDK recording ended. This owner has no command buffer or submitted
     // work. Release it through the SDK and never reseal it in teardown.
     try{
      need(!sdk_owner->mesh_buffer&&mesh->get_trace_buffers_size()==command_bytes_at_last_seal&&
       !launch_in_flight&&!words.bytes,"command decline followed allocation or execution");
      sdk_owner.reset();
      mesh->release_mesh_trace(trace);
      need(!mesh->get_mesh_trace(trace),"unallocated command descriptor did not retire");
     }catch(...){scope_owners_quarantined=true;throw;}
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
     // Descriptor bytes have already been encoded by the SDK. Delay *all*
     // full-body uploads so the second body sees the same storage contract.
     need(describe_only&&check_capacity&&!paged_commands&&command_bytes_at_last_seal==0&&
          seal.decline.value("deferred_storage",false),"unverified command collection scope");
     auto storage=seal.decline.at("padded_bytes").get<uint64_t>();
     need(storage&&storage<=UINT64_MAX-deferred_command_bytes,"invalid deferred command extent");
     deferred_command_bytes+=storage;
     actual_region_command_bytes.push_back(J{{"block",recording_region_block},
        {"command_bytes",storage},{"unbound_storage",seal.decline}});
     return;
#endif
     seal.decline.update(J{{"contract","ORIGINAL_RECORDED_COMMAND_DRAM_ADMISSION_V1"},
      {"scope","full_step_resident"},{"scope_block",recording_region_block},
      {"command_bytes_retained_at_seal",command_bytes_at_last_seal},
      {"requested_command_placeholder_global_bytes",command_reserved},
      {"routed_workspace_at_seal",J::parse(tt_owned_phase_workspace_summary())},
      {"original_SDK_recording_completed",true},{"command_allocation_attempted",false},
      {"unallocated_command_descriptor_retired",true},{"completed_updates",0}});
     throw RecordedCommandScopeDeclined(std::move(seal.decline));
    }
    sdk_owner.reset();
    closed_region_traces.push_back(trace);
    region_traces[recording_region_block].push_back(trace);
    const uint64_t bytes=mesh->get_trace_buffers_size();need(bytes>=command_bytes_at_last_seal,"command storage counter decreased during recording");
    actual_region_command_bytes.push_back(J{{"block",recording_region_block},{"command_bytes",bytes-command_bytes_at_last_seal}});
    need(!check_capacity||!direct_terminal_eval||bytes<=command_reserved,
     "compiled training and terminal inference exceed the admitted command reservation");
    command_bytes_at_last_seal=bytes;
    if(paged_commands){
     paged_command_peak_bytes=std::max(paged_command_peak_bytes,bytes);
     paged_command_serialized_bytes+=bytes;
     tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
     evict_command_storage(trace);command_bytes_at_last_seal=0;
    }
   };
   int guard_token=0;
   auto teardown=[&](int*)noexcept{
    if(trace_released||launch_in_flight)return; // in-flight resources stay with the device-close drain
    try{recording_owned_forward=false;tt_owned_phase_workspace_routing(0);
     if(!trace_sealed){command_placeholder.reset();seal_region(false);}
     for(const auto& region:closed_region_traces)mesh->release_mesh_trace(region);trace_released=true;
    }catch(...){scope_owners_quarantined=true;}
   };
   std::unique_ptr<int,decltype(teardown)> capture_guard(&guard_token,teardown);
   const auto modules_before_capture=modules;
   auto bootstrap_trace=trace;

   if(hybrid_regions)planned_region_boundary=[&](const std::string& block,size_t index){
    need(block==recording_region_block,"region source body changed during recording");
    if(!planned_region_cuts.at(block).count(index))return;
    tt_owned_phase_workspace_routing(0);seal_region();
    trace=mesh->begin_mesh_trace(0);trace_sealed=false;tt_owned_phase_workspace_routing(1);
   };
   auto record_heldout=[&](size_t group){
    need(!hybrid_regions,"terminal inference cannot silently introduce HOST region boundaries");
    const auto&body=terminal_evaluation?terminal_recordings.at(group).body:program_steps.back().block;
    const bool at_start=direct_initial_eval&&body==initial_evaluation_body;
    const bool restore_training_cells=at_start||terminal_recordings.size()>1||body!=program_steps.back().block;
    const auto training_live=r.live;
    std::vector<Value> training_cells;
    if(restore_training_cells){
     training_cells=std::move(r.cells);
     r.cells=at_start?initial_cells:post_body_cells.at(body);
     r.live=std::count_if(r.cells.begin(),r.cells.end(),[](const Value& value){return bool(value);});
    }
    bind(terminal_evaluation?terminal_recordings.at(group).entry:evaluation_entry);
    auto* scratch_io=direct_periodic_eval?r.evaluation_scratch.at(group).io.get():nullptr;
    if(scratch_io&&!at_start)bind_heldout_scratch(group,r.cells);
    const size_t start=group*terminal_frames_per_event;
    const size_t end=terminal_evaluation?start+terminal_frames_per_event:evaluation_steps.size();
    for(size_t index=start;index<end;++index){
     const auto&step=evaluation_steps.at(index);recording_region_block=step.block;
     if(trace_sealed){trace=mesh->begin_mesh_trace(0);trace_sealed=false;}
     tt_owned_phase_workspace_routing(1);
     if(scratch_io&&index==start)scratch_io->enqueue_group(0);
     execute(step.code,step.block,step.ordinal,step.completion,nullptr);
     if(scratch_io&&index+1==end)scratch_io->enqueue_group(1);
     tt_owned_phase_workspace_routing(0);seal_region();
    }
    if(restore_training_cells){r.cells=std::move(training_cells);r.live=training_live;}
   };
   tt_owned_phase_workspace_routing(1);recording_owned_forward=true;
   for(const auto&step:prefix_evaluation_steps){
    recording_region_block=step.block;
    execute(step.code,step.block,step.ordinal,step.completion,nullptr);
    tt_owned_phase_workspace_routing(0);seal_region();trace=mesh->begin_mesh_trace(0);trace_sealed=false;tt_owned_phase_workspace_routing(1);
   }
   // Record initial numerical producers before any later training body can
   // publish their cached device values. Replay uses the same dependency order.
   if(direct_initial_eval){
    record_heldout(initial_recording->second);
    trace=mesh->begin_mesh_trace(0);trace_sealed=false;tt_owned_phase_workspace_routing(1);
   }
   const auto modules_before_training_capture=modules;
   for(const auto& step:program_steps){
    if(step.ordinal==1)recording_region_block=step.block;
    if(step.ordinal==1)r.phase_clock->enqueue(0);
    if(step.ordinal>1){
     if(step.ordinal==2)check_epoch_reset_future_owners9369();
     tt_owned_phase_workspace_routing(0);
     seal_region();recording_region_block=step.block;
     trace=mesh->begin_mesh_trace(0);trace_sealed=false;
     tt_owned_phase_workspace_routing(1);
     r.phase_clock->enqueue(0);
     if(step.ordinal>source_prefix&&experiment.value("device_reset_prelude_enabled",true)){
      const uint32_t bank=uint32_t(step.ordinal-2)*9;
      for(uint32_t g=1;g<9;++g)epoch_io->enqueue_group(bank+g); // own conditional parallel-phi stages
      if(r.bounded_phi_transport)r.bounded_phi_transport->enqueue(); // singleton only, guarded above
      epoch_io->enqueue_group(bank); // actual frame,literal reset,and native-counter INPUT
     }
    }
    if(step.scalar)scalars_for(step.ordinal);if(step.ordinal>1)bind(step.bindings);
    if(step.ordinal>1)for(const auto& b:step.bindings)if(b.scalar<0){
     auto value=r.cells.at(b.destination);need(value&&value->device,"CAPABILITY_GAP:HOST carry port in reusable cycle");
     recurrent_entry_values[step.block].emplace_back(b.destination,value);recurrent_entry_pins.push_back(value);
    }
    r.phase_clock->enqueue(1);
    execute(step.code,step.block,step.ordinal,step.completion,&step.keep);
    r.phase_clock->enqueue(5);
    const auto loss_type=getTensorDataType(recorded_step_losses.back()->tensor);
    const auto& loss_spec=step.code.back().reads.at(0);
    need((loss_type==tt::target::DataType::BFloat16&&loss_spec.type==2&&loss_spec.item==2&&loss_spec.bytes==2)||(loss_type==tt::target::DataType::Float32&&loss_spec.type==0&&loss_spec.item==4&&loss_spec.bytes==4),"CAPABILITY_GAP:ledger scalar precision must match original source readback");
    auto p=recurrent_device_phase::physical(step_tensor_buffer(step_ttnn_tensor(recorded_step_losses.back()->tensor)));
    epoch_io->enqueue_commit(uint32_t(step.ordinal-1),p);
    // The original completion policy already proves the one-time
    // prefix lifetimes. Recurrent phi reads only recurrent exits, and
    // the policy's guard above excludes checkpoints and evaluation.
    // Keep the recurring and checkpoint-capable snapshots intact.
    if(!source_completion_retention||short_geometry||step.ordinal>source_prefix)
     post_body_cells.emplace(step.block,r.cells);
    r.phase_clock->enqueue(6,true);
   }
   if(literal_count){
    need(literal_prepared==literal_count&&literal_recorded==literal_count,"activation replay coverage changed");
    std::cerr<<"LITERAL_ACTIVATION_REPLAYS "<<J{{"prepared",literal_prepared},{"recorded",literal_recorded}}.dump()<<"\n";
   }
   // The sealed nonalias proof describes the full source period. A verified
   // short invocation records only its reachable prefix. Check identity as
   // well as count, including that no inactive prototype was observed.
   if (packed_owner_check) {
    std::set<std::string> required;
    for (const auto& step : program_steps)
     need(required.insert(step.block).second && packed_records.count(step.block),
          "missing or duplicate packed optimizer recording body");
    if (short_geometry) {
     const auto& all = plan.at("public_short_geometry_invocation").at("complete_source_bodies");
     need(all.size() == packed_records.size(), "short invocation lost a packed optimizer prototype");
     for (const auto& block : all)
      need(packed_records.count(block.get<std::string>()), "unknown packed optimizer prototype");
    } else {
     need(required.size() == packed_records.size(), "packed optimizer source period changed");
    }
    for (const auto& [name, record] : packed_records)
     need(record.checked == (required.count(name) != 0), "packed optimizer physical proof coverage changed");
   }
   need(packed_address_checks.size() == (packed_owner_check ? program_steps.size() : 0),
        "packed optimizer physical proof omitted a recorded body");
   need(recorded_step_losses.size()==program_steps.size()&&completed==program_steps.size()&&modules-modules_before_training_capture==expected_step_modules,
        "original evolving numerical graph,optimizer or final loss is missing");
   if(!evaluation_steps.empty()){
    const size_t recordings=terminal_evaluation?terminal_recordings.size():1;
    for(size_t group=0;group<recordings;++group){
     if(direct_initial_eval&&group==initial_recording->second)continue;
     if(!trace_sealed){tt_owned_phase_workspace_routing(0);seal_region();}
     record_heldout(group);
    }
    size_t expected=evaluation_steps.size();
    if(event_evaluation){expected=0;for(const auto*list:{&prefix_evaluation_steps,&program_steps,&evaluation_steps})for(const auto&step:*list)
     for(const auto&op:step.code)if(op.evaluation_observation)++expected;}
    need(recorded_evaluation_losses.size()==expected,"held-out inference omitted its original scalar observations");
   }
   recording_owned_forward=false;planned_region_boundary={};tt_owned_phase_workspace_routing(0);
   if(!trace_sealed)seal_region();
   if(direct_placement)preparation_clocks["runtime_commands_recorded"]=ns();
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
   // Both command bodies have been constructed. Transfers between their
   // physical owners require a placement and are checked by the bound pass.
   // Never run the physical cycle proof on address keys.
   need(describe_only&&!launch_in_flight&&!words.bytes&&completed==program_steps.size(),
        "demand collection cannot launch or accept a placement");
   recording_preflight.ready();
   recording_placement.finish();
   throw PreparedAllocationObservation{J{
    {"contract","SDK_MOCK_SYMBOLIC_DEMAND_ONLY"},{"admission",false},
    {"symbolic_addresses_are_not_storage",true},{"physical_transfer_proof_pending",true},
    {"observed_planned_steps",steps},{"completed_updates",0},{"physical_devices_opened",0},
    {"physical_workspace",J::parse(tt_owned_phase_workspace_summary())},
    {"command_buffer_bytes",deferred_command_bytes+mesh->get_trace_buffers_size()},
    {"command_storage_pending_bytes",deferred_command_bytes},
    {"sdk_trace_counter_limit_bytes",UINT32_MAX},
    {"actual_region_command_bytes",actual_region_command_bytes},
    {"private_L1_workspace",private_L1_plan},
    {"private_L1_allocation_receipts",J::parse(tt_owned_phase_workspace_L1_summary())},
    {"physical_data_checks_pending",true},{"recorded_bodies",completed}
   }};
#endif
   using recurrent_device_phase::physical;using recurrent_device_phase::Transfer;
   std::vector<Transfer> phi_transfers;uint64_t same_physical_carry_ports=0;
   uint64_t phi_epochs=0,phi_temporary_bytes=preallocated_phi_bytes,reset_descriptor_count=0;
   J phi_dependency_observation=J::array();
   std::vector<std::set<size_t>> cycle_definitions(cycle.size()),cycle_touches(cycle.size());
   std::set<size_t> cycle_phi_destinations;
   if(!short_geometry)for(size_t phase=0;phase<cycle.size();++phase){
    for(const auto& op:program_steps.at(source_prefix+phase).code){
     cycle_definitions[phase].insert(op.outputs.begin(),op.outputs.end());
     cycle_touches[phase].insert(op.outputs.begin(),op.outputs.end());
     // All inputs remain MAY_READ_WRITE; conversions are conservative too.
     cycle_touches[phase].insert(op.inputs.begin(),op.inputs.end());
    }
    for(const auto* bindings:{&cycle.at(phase).enter,&cycle.at(phase).repeat})
     for(const auto& b:*bindings)cycle_phi_destinations.insert(b.destination);
   }
   if(!short_geometry)for(size_t body=source_prefix;body<program_steps.size();++body){
   const uint32_t bank=uint32_t(body-1)*9;
   const auto&entries=recurrent_entry_values.at(program_steps.at(body).block);
   // A body consumes the last generation of its actual predecessor in the
   // source-proved period, not whichever cell happens to remain after all
   // command bodies have been recorded.
   const size_t predecessor=body==source_prefix?program_steps.size()-1:body-1;
   const auto&prior=post_body_cells.at(program_steps.at(predecessor).block);
   std::vector<Transfer> body_phi_transfers;uint64_t body_same_physical_carry_ports=0;
   for(const auto& b:cycle.at(body-source_prefix).repeat)if(b.scalar<0){
    auto found=std::find_if(entries.begin(),entries.end(),[&](const auto&p){return p.first==b.destination;});
    need(found!=entries.end(),"repeating phi has no fixed entry port");auto source=prior.at(b.source);
    if(!source){
     // A later canonical body can own the last generation of its previous
     // occurrence. Never replace a nonnull predecessor (including HOST data),
     // and never infer a value from arbitrary latest-snapshot or shape matches.
     const auto owner=native_previous_occurrence::owner(b.source,body-source_prefix,
       cycle_definitions,cycle_touches,cycle_phi_destinations);
     source=post_body_cells.at(program_steps.at(source_prefix+owner).block).at(b.source);
    }
    need(source&&source->device,"repeating source owner missing");
    need(getTensorShape(source->tensor)==getTensorShape(found->second->tensor)&&getTensorDataType(source->tensor)==getTensorDataType(found->second->tensor),"recurrent phi logical ABI");
    auto dst=physical(step_tensor_buffer(step_ttnn_tensor(found->second->tensor)));auto src=physical(step_tensor_buffer(step_ttnn_tensor(source->tensor)));
    if(recurrent_device_phase::same(dst,src))++body_same_physical_carry_ports;else body_phi_transfers.push_back({dst,{src},uint32_t(body+cycle.size())});
   }
   auto phi_physical_json=[](const recurrent_device_phase::Physical& p){
    return J{{"address",p.address},{"page",p.page},{"pages",p.pages},{"bytes",p.bytes},{"per_bank",p.per_bank}};
   };
   auto phi_transfer_json=[&](const recurrent_device_phase::Transfer& t){
    need(t.sources.size()==1,"physical phi observation source count");
    return J{{"destination",phi_physical_json(t.destination)},{"source",phi_physical_json(t.sources.at(0))},{"minimum_epoch",t.minimum_epoch}};
   };
   J phi_source_graph=J::array();for(const auto& t:body_phi_transfers)phi_source_graph.push_back(phi_transfer_json(t));
   bool phi_acyclic=false;J phi_acyclic_groups=J::array();
   try {
    auto proof=recurrent_device_phase::parallel_phi(body_phi_transfers);
    for(const auto& group:proof){J rows=J::array();for(const auto& t:group)rows.push_back(phi_transfer_json(t));phi_acyclic_groups.push_back(rows);}
    phi_acyclic=true;
   } catch(const std::runtime_error& error) {
    need(std::string(error.what())=="CAPABILITY_GAP:cyclic physical phi requires an owned temporary","unexpected physical phi proof rejection");
   }
   std::cerr<<"ACTUAL_PRELAUNCH_PHI_SOURCE_GRAPH "<<J{{"transfers",phi_source_graph},{"snapshot_free_graph_accepted",phi_acyclic}}.dump()<<"\n";
   uint64_t phi_snapshot_requests=0;
   auto phi_allocate=[&](const recurrent_device_phase::Physical& source){
    ++phi_snapshot_requests;
    const auto available=getMemoryView(device).at(MemoryBufferType::DRAM);
    std::cerr<<"ACTUAL_PRELAUNCH_PHI_SNAPSHOT_REQUEST "<<J{{"request",phi_snapshot_requests},{"source",phi_physical_json(source)},
     {"free_per_bank",available.totalBytesFreePerBank},{"largest_per_bank",available.largestContiguousBytesFreePerBank},
     {"actual_banks",available.numBanks},{"original_safety_reserve_bytes",experiment.at("actual_allocator_safety_reserve_bytes")},
     {"preallocated_owners",preallocated_phi_pool.size()}}.dump()<<"\n";
    std::cerr<<"ACTUAL_PRELAUNCH_PHI_WORKSPACE_STATE "<<tt_owned_phase_workspace_summary()<<"\n";
    const uint64_t reserve_per_bank=(experiment.at("actual_allocator_safety_reserve_bytes").get<uint64_t>()+available.numBanks-1)/available.numBanks;
    if(auto pooled=recurrent_device_phase::claim_snapshot(preallocated_phi_pool,preallocated_phi_claimed,source)){
     need(available.totalBytesFreePerBank>=reserve_per_bank,"preallocated phi use consumed the unchanged physical safety reserve");
     need(!tt_owned_phase_workspace_overlaps(pooled->address,pooled->per_bank),"preallocated phi overlaps a recorded workspace segment");
     return *pooled;
    }
    need(available.totalBytesFreePerBank>=source.per_bank&&available.totalBytesFreePerBank-source.per_bank>=reserve_per_bank,"OWNED_PHI_TEMPORARY_HAS_NO_SAFE_PHYSICAL_HEADROOM");
    need(source.owner&&source.owner->page_size()>0,"phi snapshot source owner/page absent");
    tt::tt_metal::distributed::DeviceLocalBufferConfig cfg;cfg.page_size=source.owner->page_size();cfg.buffer_type=tt::tt_metal::BufferType::DRAM;
    auto owner=tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=source.bytes},cfg,mesh);
    const auto value=recurrent_device_phase::physical(owner->get_reference_buffer());
    need(!tt_owned_phase_workspace_overlaps(value.address,value.per_bank),"phi temporary overlaps a reserved recorded workspace segment");
    need(value.per_bank==source.per_bank&&value.page==source.page&&value.pages==source.pages&&value.bytes==source.bytes,"phi temporary differs from actual source bank geometry");
    r.recurrent_phi_temporary_owners.push_back(std::move(owner));phi_temporary_bytes+=value.per_bank*available.numBanks;return value;
   };
   bounded_phi_cycle::Plan<recurrent_device_phase::Physical,recurrent_device_phase::Transfer> bounded_phi_plan;
   std::vector<std::vector<recurrent_device_phase::Transfer>> phi_groups;
   J bounded_phi_cycles_json=J::array(),bounded_transport_json;
   if(bounded_phi_enabled){
    bounded_phi_plan=bounded_phi_cycle::partition<recurrent_device_phase::Physical,recurrent_device_phase::Transfer>(body_phi_transfers,actual_banks);
    phi_groups=bounded_phi_plan.groups;need(bool(r.bounded_phi_transport),"bounded phi control owner absent");
    for(const auto&cycle:bounded_phi_plan.cycles){J nodes=J::array();for(const auto&node:cycle.nodes){
     need(node.owner&&(node.owner->device()==mesh||node.owner->device()==mesh->get_device(size_t(0),size_t(0))),"bounded phi owner belongs to another physical card");
     nodes.push_back(phi_physical_json(node));}bounded_phi_cycles_json.push_back(J{{"nodes",nodes},{"minimum_epoch",cycle.minimum_epoch}});}
    r.bounded_phi_transport->seal(bounded_phi_plan.cycles);
    bounded_transport_json=J{{"contract","BOUNDED_L1_EXACT_PHYSICAL_PERMUTATION_V1"},{"DRAM_snapshot_bytes",0},
     {"control_owner_bytes",r.bounded_phi_transport->control_owner_bytes()},{"declared_CB_bytes_per_core",bounded_phi_cycle::Transport::declared_CB_bytes_per_core},
     {"actual_nodes_preserve_original_owners",true},{"descriptor_upload_completed_before_ready",true}};
   }else phi_groups=recurrent_device_phase::parallel_phi_with_owned_temporaries(body_phi_transfers,phi_allocate);
   const uint64_t body_phi_epochs=phi_groups.size()+uint64_t(!bounded_phi_plan.cycles.empty());
   J phi_actual_groups=J::array();
   for(const auto& group:phi_groups){J rows=J::array();for(const auto& t:group)rows.push_back(phi_transfer_json(t));phi_actual_groups.push_back(rows);}
   if(phi_acyclic)need(phi_snapshot_requests==0&&phi_acyclic_groups==phi_actual_groups,"acyclic phi must use the original snapshot-free topological schedule");
   J body_phi_dependency_observation={{"contract","ACTUAL_PHYSICAL_PHI_GRAPH_AND_ORIGINAL_SCHEDULE_V1"},
     {"source_transfers",phi_source_graph},{"actual_groups",phi_actual_groups},
     {"original_snapshot_free_planner_accepted",phi_acyclic},{"snapshot_allocator_requests",phi_snapshot_requests},
     {"prepared_before_launch_no_execution_callbacks",true},{"numerical_and_owner_schedule_unchanged",true}};
   if(bounded_phi_enabled){
    body_phi_dependency_observation["contract"]="ACTUAL_PARALLEL_PHI_BOUNDED_PHYSICAL_CYCLES_V1";
    body_phi_dependency_observation.erase("numerical_and_owner_schedule_unchanged");
    body_phi_dependency_observation["parallel_source_state_semantics_preserved"]=true;
    body_phi_dependency_observation["numerical_source_operations_and_RNG_unchanged"]=true;
    body_phi_dependency_observation["old_all_snapshot_copy_schedule_replaced"]=true;
    body_phi_dependency_observation["bounded_cycles"]=bounded_phi_cycles_json;body_phi_dependency_observation["bounded_transport"]=bounded_transport_json;
   }
   need(body_phi_epochs<=8,"CAPABILITY_GAP:physical phi exceeds preplanned synchronization epochs");
   std::cerr<<"OWNED_PHI_SCHEDULE "<<J{{"transfers",body_phi_transfers.size()},{"groups",phi_groups.size()},{"temporary_owners",r.recurrent_phi_temporary_owners.size()},{"temporary_reserved_bytes",phi_temporary_bytes}}.dump()<<"\n";
   for(size_t i=0;i<phi_groups.size();++i)epoch_io->set_group(bank+i+1,phi_groups[i]);
   std::vector<Transfer> resets;
   for(const auto& reset:reset_ports)if(reset.body==body){Transfer t{physical(step_tensor_buffer(step_ttnn_tensor(reset.target->tensor))),{},uint32_t(body)};
    if(!reset.compact_offsets.empty()){
     need(compact_tag_tape && reset.sources.empty() && reset.compact_offsets.size()==input_storage_epochs,"compact reset owner/tape missing");
     t.prefix_tape=physical(compact_tag_tape->get_reference_buffer());t.prefix_offsets=reset.compact_offsets;t.prefix_bytes=64;
     t.prefix_rows=reset.prefix_rows;t.prefix_columns=reset.prefix_columns;t.prefix_words=reset.prefix_words;
     t.row_major_reset_rows=reset.row_major_reset_rows;
    }else for(const auto& source:reset.sources){need(source&&source->device,"immutable reset source missing");t.sources.push_back(physical(step_tensor_buffer(step_ttnn_tensor(source->tensor))));}
    for(const auto& old:resets)need(!recurrent_device_phase::overlap(old.destination,t.destination),"CAPABILITY_GAP:overlapping reset destinations need a schedule");resets.push_back(std::move(t));
   }
   if(auto found=ordinal_clock_resets.find(body);found!=ordinal_clock_resets.end())for(auto transfer:found->second){
    need(compact_tag_tape&&transfer.prefix_offsets.size()==input_storage_epochs,"ordinal exact compact microclock tape missing");
    transfer.prefix_tape=physical(compact_tag_tape->get_reference_buffer());
    for(const auto&old:resets)need(!recurrent_device_phase::overlap(old.destination,transfer.destination),"ordinal microclock reset overlaps an original reset owner");
    resets.push_back(std::move(transfer));
   }
   std::cerr<<"OWNED_ORIGINAL_STREAMED_IDENTITY_RESETS "<<J({{"additional_source_owners",streamed_reset_sources},{"additional_source_logical_bytes",streamed_reset_source_bytes},{"source_serial_generator_unchanged",true},{"all_prepared_before_launch",true}}).dump()<<"\n";
   std::cerr<<"COMPACT_STREAMED_IDENTITY_RESETS "<<J({{"enabled",compact_streamed_resets},{"selected_owners",compact_reset_owners},{"row_major_streamed_owners",row_major_compact_reset_owners},{"partial_bank_dense_owners",partial_bank_dense_reset_owners},{"multidimensional_dense_owners",multidimensional_dense_reset_owners},{"original_logical_bytes_per_epoch",compact_original_bytes_per_epoch},{"tag_tape_physical_bytes",compact_tag_tape?compact_tag_tape->size():0},{"source_generation_unchanged",true}}).dump()<<"\n";
   reset_descriptor_count+=resets.size();epoch_io->set_group(bank,std::move(resets));
   phi_epochs+=body_phi_epochs;same_physical_carry_ports+=body_same_physical_carry_ports;
   phi_transfers.insert(phi_transfers.end(),body_phi_transfers.begin(),body_phi_transfers.end());
   if(geometry_variants)phi_dependency_observation.push_back(J{{"block",program_steps.at(body).block},{"bank",bank},{"proof",body_phi_dependency_observation}});
   else phi_dependency_observation=body_phi_dependency_observation;
   }
   const uint64_t phi_temporary_count=r.recurrent_phi_temporary_owners.size();
   epoch_io->seal_and_upload();
   struct RingPacking{uint32_t id,slot;size_t body;int role;const Instruction* factory;bool scalar;uint64_t prototype_step;Value owner;::ttnn::TensorSpec device_spec;std::vector<uint8_t> original_physical;};
   std::vector<RingPacking> ring_packings;std::vector<native_input_window::InputOwner> ring_input_owners;
   uint32_t ring_tag_owner_id=0;
   if(input_ring){
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
    const auto authority=plan.at("public_training_contract").at("template").at("sha256").get<std::string>();
    for(const auto&reset:reset_ports)if(reset.prototype_host){
     need(reset.sources.size()==input_ring_slots,"ring data source slots incomplete");
     for(uint32_t ring_slot=0;ring_slot<input_ring_slots;++ring_slot){const auto&value=reset.sources.at(ring_slot);auto*raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));const auto p=recurrent_device_phase::physical(raw);
      const uint64_t extent=p.per_bank*8;std::vector<uint8_t>original(extent);
      auto view=tt::tt_metal::Buffer::create(raw->device(),p.address,extent,p.page,tt::tt_metal::BufferType::DRAM);
      tt::tt_metal::detail::ReadFromBuffer(*view,original.data());
      const auto&prototype=*static_cast<const ::ttnn::Tensor*>(step_ttnn_tensor(reset.prototype_host->tensor));
      const auto&target=*static_cast<const ::ttnn::Tensor*>(step_ttnn_tensor(value->tensor));
      auto packed=native_input_window::sdk_host_pack(prototype,target.tensor_spec(),original);
      need(packed==original,"SDK_HOST_INPUT_PACKING_DIFFERS_FROM_ORIGINAL_PREPARED_PHYSICAL_WORDS");
      const uint32_t id=uint32_t(ring_packings.size()+1);
      ring_packings.push_back({id,ring_slot,reset.body,reset.logical_role,reset.input_factory,reset.scalar_counter,reset.prototype_step,value,target.tensor_spec(),original});
      ring_input_owners.push_back({id,p,value,authority,{}});
     }
    }
    if(compact_tag_tape){ring_tag_owner_id=uint32_t(ring_packings.size()+1);ring_input_owners.push_back({ring_tag_owner_id,recurrent_device_phase::physical(compact_tag_tape->get_reference_buffer()),compact_tag_tape,authority,{}});}
   }

   need(r.diagnostic_snapshot_transfers.size()==1,"original first forward boundary was not recorded");
   need(r.diagnostic_input_transfers.size()==(retain_input_diagnostic_target?1u:0u),"diagnostic input transfer count differs from retention control");
   if(r.first_gradient_snapshot_io){
    need(r.first_gradient_transfers.size()==first_gradient_bindings.size(),"first gradient snapshot did not observe every original source lane");
    for(size_t lane=0;lane<first_gradient_bindings.size();++lane)r.first_gradient_snapshot_io->set_group(uint32_t(lane),{r.first_gradient_transfers.at(lane)});
    r.first_gradient_snapshot_io->seal_and_upload();
   }
   r.diagnostic_snapshot_io->set_group(0,r.diagnostic_snapshot_transfers);if(plan.value("experimental_input_boundary_mode",std::string("copy"))=="barrier")r.diagnostic_snapshot_io->set_group(1,{});
   else r.diagnostic_snapshot_io->set_group(1,r.diagnostic_input_transfers);r.diagnostic_snapshot_io->seal_and_upload();
   if(retain_input_diagnostic_target){
    auto* target=r.diagnostic_input_snapshot->get_reference_buffer();need(target->size()%4==0,"input poison extent");std::vector<uint32_t> poison(target->size()/4,0x7fc01234u);
    tt::tt_metal::detail::WriteToBuffer(*target,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(poison.data()),target->size()));
   }
   if(r.first_gradient_snapshot_io){
    for(size_t index=0;index<first_gradient_bindings.size();++index){const auto&lane=first_gradient_bindings.at(index).lane;
     auto*raw=r.first_gradient_snapshots.at(index)->get_reference_buffer();const uint64_t group=actual_banks*lane.page_bytes;
     const uint64_t chunk=(8*1024*1024/group)*group;need(chunk>0&&lane.bytes%group==0,"first gradient poison physical bank extent");
     for(uint64_t at=0;at<lane.bytes;){const uint64_t count=std::min<uint64_t>(chunk,lane.bytes-at);
      auto view=tt::tt_metal::Buffer::create(raw->device(),uint64_t(raw->address())+at/actual_banks,count,lane.page_bytes,tt::tt_metal::BufferType::DRAM);
      need(view->aligned_size_per_bank()==count/actual_banks,"first gradient poison escapes actual snapshot");
      std::vector<uint32_t>payload(count/4,lane.itemsize==4?0x7fc01234u:0x7fc17fc1u);
      tt::tt_metal::detail::WriteToBuffer(*view,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(payload.data()),count));at+=count;
     }
    }
    tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
   }
   auto arena_summary=J::parse(tt_owned_phase_workspace_summary());
   need(arena_summary.at("fixed_offset_prefix_requests")==arena_summary.at("fixed_offset_matched_requests"),
        "RECORDED_WORKSPACE_OFFSET_PREFIX_NOT_FULLY_PREPARED");
   if(r.first_gradient_snapshot_io){
    arena_summary["optional_first_preclip_gradient_snapshot_DRAM_bytes"]=plan.at("public_first_gradient_audit").at("extra_snapshot_DRAM_bytes");
    arena_summary["optional_first_preclip_gradient_control_DRAM_bytes"]=r.first_gradient_control_bytes;
    arena_summary["optional_first_preclip_gradient_total_DRAM_bytes"]=plan.at("public_first_gradient_audit").at("additional_total_diagnostic_DRAM_bytes");
    arena_summary["optional_first_preclip_gradient_declared_CB_bytes_per_core"]=12288;
    arena_summary["snapshot_allocation_preceded_workspace_sizing_and_preserved_original_reserve"]=true;
    arena_summary["snapshot_lifetime"]=plan.at("public_first_gradient_audit").at("lifetime");
   }
#if defined(TT_FINETUNE_SDK_PREFLIGHT) || defined(TT_FINETUNE_BIND_RECORDING)
    recording_placement.seal(arena_summary,actual_region_command_bytes);
#endif
#ifdef TT_FINETUNE_SDK_PREFLIGHT
    need(!launch_in_flight&&!words.bytes&&completed==program_steps.size(),"mock preflight must terminate before any replay");
    recording_preflight.ready();
    recording_placement.finish();
    throw PreparedAllocationObservation{J{
     {"contract","SDK_MOCK_ENCODED_PRELAUNCH_ONLY"},{"admission",false},
     {"observed_planned_steps",steps},{"completed_updates",0},{"physical_devices_opened",0},
     {"physical_workspace",std::move(arena_summary)},{"command_buffer_bytes",mesh->get_trace_buffers_size()},
     {"actual_region_command_bytes",actual_region_command_bytes},
     {"allocator_views",allocation_views},{"private_L1_workspace",private_L1_plan},
     {"private_L1_allocation_receipts",J::parse(tt_owned_phase_workspace_L1_summary())},
     {"physical_data_checks_pending",true},{"recorded_bodies",completed}
    }};
#endif
   const auto poisoned=tt_owned_phase_workspace_poison();need(poisoned>0,"no actual recorded workspace writes");
   const auto private_L1_receipts=J::parse(tt_owned_phase_workspace_L1_summary());
   uint64_t private_L1_poisoned=private_L1_foreign?tt_owned_phase_workspace_L1_poison():0;
   const bool zero_guard_receipt=private_L1_plan.value("zero_request_sharded_small_guard",false)||
    private_L1_plan.value("zero_request_interleaved_guard",false);
   if(private_L1_foreign&&zero_guard_receipt){
    need(private_L1_receipts.at("SDK_allocations_routed").get<uint64_t>()==0&&
      private_L1_poisoned==private_L1_plan.at("actual_L1_banks").get<uint64_t>()*4096,
      "entire zero-request small L1 root must be poisoned without SDK tensor allocations");
    private_L1_plan["empty_reserved_root_fully_poisoned_before_launch"]=true;
   }else if(private_L1_foreign&&private_L1_plan.value("zero_observed_request_profile",false)){
    need(private_L1_receipts.at("SDK_allocations_routed").get<uint64_t>()==0&&private_L1_poisoned==0,
      "zero L1 preparation profile changed during capture");
    const uint64_t banks_L1=private_L1_plan.at("actual_L1_banks");
    for(const auto& segment:private_L1_plan.at("physical_segments_base_and_per_core_bytes")){
     const uint64_t address=segment.at(0),per_core=segment.at(1);
     need(per_core==4096&&banks_L1>0&&banks_L1<=UINT64_MAX/per_core,"empty L1 root must retain one guarded page per core");
     const uint64_t bytes_L1=banks_L1*per_core;std::vector<uint32_t> poison_L1(bytes_L1/4,0x7fc01234u);
     auto view=tt::tt_metal::Buffer::create(private_L1_foreign->get_reference_buffer()->device(),address,
       bytes_L1,4096,tt::tt_metal::BufferType::L1);
     tt::tt_metal::detail::WriteToBuffer(*view,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(poison_L1.data()),bytes_L1));
     tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
     private_L1_poisoned+=bytes_L1;
    }
    private_L1_plan["empty_reserved_root_fully_poisoned_before_launch"]=true;
   }
   if(private_L1_foreign)need(private_L1_poisoned>0,"private L1 captured storage was not poisoned");
   uint64_t generated_lookup_poison_bytes=0;J generated_lookup_ports=J::array();std::set<uint32_t>generated_target_addresses;
   for(const auto&[op,value]:prestaged_conversions)if(generated_lookup_sources.count(op->inputs.at(0))){
    auto*raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));need(raw&&raw->root_buffer_region().offset==0&&(op->lookup_layout==1||op->lookup_layout==2),"lookup poison owner/page ABI");
    need(generated_target_addresses.insert(raw->address()).second,"unexpected alias between fixed generated lookup ports");
    const uint64_t extent=raw->aligned_size_per_bank(),poison_page=raw->alignment();std::vector<uint32_t>payload(1<<18,0x7fc01234u);
    need(poison_page>0&&poison_page%32==0&&extent%poison_page==0,"lookup poison actual bank alignment");
    const uint64_t poison_chunk=(payload.size()*4/actual_banks)/poison_page*poison_page;
    need(poison_chunk>=poison_page,"lookup poison staging capacity");
    for(uint64_t at=0;at<extent;){const uint64_t span=std::min<uint64_t>(extent-at,poison_chunk);
     auto view=tt::tt_metal::Buffer::create(raw->device(),uint64_t(raw->address())+at,span*actual_banks,poison_page,tt::tt_metal::BufferType::DRAM);
     need(view->aligned_page_size()==poison_page&&view->aligned_size_per_bank()==span&&at+span<=extent,"lookup poison view exceeds actual owning bank span");
     tt::tt_metal::detail::WriteToBuffer(*view,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(payload.data()),span*actual_banks));at+=span;generated_lookup_poison_bytes+=span*actual_banks;
    }
    auto sample=tt::tt_metal::Buffer::create(raw->device(),raw->address(),actual_banks*poison_page,poison_page,tt::tt_metal::BufferType::DRAM);std::vector<uint32_t>before(actual_banks*poison_page/4);
    need(sample->aligned_size_per_bank()<=extent,"lookup poison verification exceeds owner");
    tt::tt_metal::detail::ReadFromBuffer(*sample,reinterpret_cast<uint8_t*>(before.data()));need(std::all_of(before.begin(),before.end(),[](uint32_t w){return w==0x7fc01234u;}),"generated input was not poisoned before launch");
    generated_lookup_ports.push_back(J{{"base_per_bank",raw->address()},{"physical_bytes",extent*actual_banks},{"logical_bytes",raw->size()},{"prelaunch_poison_verified",true},{"poison_page_matches_actual_allocator_alignment",poison_page},{"poison_writes_bounded_by_actual_owner_per_bank_bytes",extent},{"source_layout_kind",op->lookup_layout}});
   }
   uint64_t expected_prototype_lookups=program_steps.size(),expected_input_lookups=steps;
   if(optimizer_windows){expected_prototype_lookups=0;expected_input_lookups=0;
    for(const auto&step:program_steps)expected_prototype_lookups+=plan.at("input_window_variants").at(plan.at("body_input_window_variant").at(step.block).get<size_t>()).at("microbatch_geometries").size();
    for(uint64_t epoch=1;epoch<=steps;++epoch){const auto name=epoch==1?std::string("first"):scheduled(epoch).name;
     expected_input_lookups+=plan.at("input_window_variants").at(plan.at("body_input_window_variant").at(name).get<size_t>()).at("microbatch_geometries").size();}
   }
   expected_prototype_lookups+=evaluation_steps.size();expected_input_lookups+=terminal_frames_per_event;
   if(event_evaluation){
    auto count_lookups=[&](const std::vector<Instruction>&code){uint64_t count=0;for(const auto&op:code)
     if(op.kind==Kind::Convert&&generated_lookup_sources.count(op.inputs.at(0)))++count;return count;};
    expected_prototype_lookups=0;expected_input_lookups=0;
    for(const auto&step:program_steps)expected_prototype_lookups+=count_lookups(step.code);
    for(uint64_t epoch=0;epoch<steps;++epoch)expected_input_lookups+=count_lookups(program_steps.at(body_index(epoch)).code);
    for(const auto*list:{&prefix_evaluation_steps,&evaluation_steps})for(const auto&step:*list){
     const auto count=count_lookups(step.code);expected_prototype_lookups+=count;expected_input_lookups+=count;
    }
   }
   if(!frozen_lookup){expected_prototype_lookups=0;expected_input_lookups=0;}
   uint64_t expected_prelaunch_embedding_frames=expected_input_lookups;
   if(input_ring)for(uint64_t epoch=input_storage_epochs;epoch<steps;++epoch){const auto*abi=frame_abi(epoch+1);const auto&active=abi?abi->ports:ports;
    for(const auto&p:active)if(generated_lookup_roles.count(role_index.at(p.role))){need(expected_prelaunch_embedding_frames>0,"bounded generated-port coverage underflow");--expected_prelaunch_embedding_frames;}
   }
   need(generated_lookup_ports.size()==expected_prototype_lookups&&ignored_HOST_embedding_frames==expected_prelaunch_embedding_frames,"prepared source-period raw-token producer coverage");

   auto progress_loss_words=[&](uint32_t epoch,const std::vector<uint32_t>&losses,const std::vector<uint32_t>&micros){
    std::vector<native_committed_progress::LossWord> values;
    if(optimizer_windows){const auto&step=program_steps.at(body_index(epoch));const auto&rows=plan.at("body_loss_observations").at(step.block);
     for(size_t micro=0;micro<rows.size();++micro){const size_t event=rows.at(micro).at("event");const auto&spec=step.code.at(event).reads.at(0);
      values.push_back({micros.at(uint64_t(epoch)*token_roles.size()+micro),spec.item,spec.type});}
    }else{const auto&spec=program_steps.at(body_index(epoch)).code.back().reads.at(0);values.push_back({losses.at(epoch),spec.item,spec.type});}
    return values;
   };
   uint64_t source_ordinal_poisoned_bytes=0;
   for(const auto& value:source_ordinal_generated_targets){
    auto* raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));
    const uint64_t extent=raw->aligned_size_per_bank(),page=raw->alignment();std::vector<uint32_t>payload(1<<18,0x7fc01234u);
    need(page>0&&page%32==0&&extent%page==0,"ordinal poison actual bank alignment");
    const uint64_t chunk=(payload.size()*4/actual_banks)/page*page;need(chunk>=page,"ordinal poison staging capacity");
    for(uint64_t at=0;at<extent;){const uint64_t span=std::min<uint64_t>(extent-at,chunk);
     auto view=tt::tt_metal::Buffer::create(raw->device(),uint64_t(raw->address())+at,span*actual_banks,page,tt::tt_metal::BufferType::DRAM);
     need(view->aligned_page_size()==page&&view->aligned_size_per_bank()==span&&at+span<=extent,"ordinal poison exceeds actual owning bank span");
     tt::tt_metal::detail::WriteToBuffer(*view,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(payload.data()),span*actual_banks));
     at+=span;source_ordinal_poisoned_bytes+=span*actual_banks;
    }
    auto sample=tt::tt_metal::Buffer::create(raw->device(),raw->address(),actual_banks*page,page,tt::tt_metal::BufferType::DRAM);
    need(sample->aligned_size_per_bank()<=extent,"ordinal poison sample exceeds owner");std::vector<uint32_t>before(actual_banks*page/4);
    tt::tt_metal::detail::ReadFromBuffer(*sample,reinterpret_cast<uint8_t*>(before.data()));
    need(std::all_of(before.begin(),before.end(),[](uint32_t word){return word==0x7fc01234u;}),"source ordinal target not poisoned before launch");
   }
   need(source_ordinal_roles.empty()||(source_ordinal_poisoned_bytes>0&&source_ordinal_HOST_build_calls==program_steps.size()),"source ordinal ready-gated body coverage absent");

#if !defined(TT_FINETUNE_SDK_PREFLIGHT) && !defined(TT_FINETUNE_BIND_RECORDING)
   reserve_foreign_guards();
#endif
   std::vector<std::vector<uint32_t>> foreign_words;
   for(uint32_t i=0;i<foreign.size();++i){
    const auto& h=foreign.at(i);
    need(!tt_owned_phase_workspace_overlaps(h->address(),h->get_backing_buffer()->aligned_size_per_bank()),"foreign buffer overlaps phase lease");
    foreign_words.emplace_back(8192);for(size_t j=0;j<8192;++j)foreign_words.back()[j]=j%2?0x80000000u:0x3f000000u+(i<<14)+j;
    tt::tt_metal::detail::WriteToBuffer(*h->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(foreign_words.back().data()),32768));
   }
   for(const auto& before:initial_state_samples){auto current=sample_value(before.label,initial_cells.at(slot.at(before.label)));
    need(current.address==before.address&&current.bytes==before.bytes&&current.groups==before.groups&&current.words==before.words,
         "preparation or forward warmup modified sampled initial optimizer state");}
   std::vector<StateSample> final_state_before_launch;std::vector<std::string> final_state_before_kind;
   std::set<uint64_t> final_state_addresses;
   for(auto label:experiment.at("final_optimizer_state_cells").get<std::vector<uint64_t>>()){
    auto value=sample_state(label);need(final_state_addresses.insert(value.address).second,"source final packed state roles alias unexpectedly");
    const bool owned_future=tt_owned_phase_workspace_contains(value.address,value.per_bank_bytes);
    auto old=std::find_if(initial_state_samples.begin(),initial_state_samples.end(),[&](const auto& x){return x.address==value.address&&x.bytes==value.bytes;});
    need(owned_future||old!=initial_state_samples.end(),"final state has no verified initial or owned-workspace lifetime");
    if(owned_future){for(size_t i=0;i<value.words.size();i+=4){uint32_t word;std::memcpy(&word,value.words.data()+i,4);need(word==0x7fc01234u,"future state sample must contain the explicit prelaunch poison");}}
    else need(old->words==value.words,"initial physical state changed before launch");
    final_state_before_kind.push_back(owned_future?"POISONED_UNEXECUTED_FUTURE_OUTPUT":"UNCHANGED_INITIAL_PHYSICAL_STATE");final_state_before_launch.push_back(std::move(value));
   }
   {const auto old_phase=phase;phase="owned_ready_allocator_view";allocated(device);phase=old_phase;}
   const auto trace_command_bytes=mesh->get_trace_buffers_size();
   if(observe_prelaunch_allocations){
    need(!launch_in_flight&&!words.bytes&&epoch_io->read_counter()==0,
         "allocation observation crossed the training launch boundary");
    phase="close_prelaunch_allocation_observation";
#ifdef TT_FINETUNE_BIND_RECORDING
    recording_placement.finish();
#endif
    throw PreparedAllocationObservation{J{
     {"contract","ORIGINAL_NATIVE_PRELAUNCH_ALLOCATION_OBSERVATION_V1"},
     {"observed_planned_steps",steps},{"completed_updates",0},{"device_epoch",0},
     {"physical_workspace",std::move(arena_summary)},{"command_buffer_bytes",trace_command_bytes},
     {"actual_region_command_bytes",actual_region_command_bytes},
     {"absolute_allocator_views_outside_execution_window",allocation_views},
     {"physical_device_fds",J::parse(fds)},{"private_L1_workspace",private_L1_plan},
     {"private_L1_allocation_receipts",private_L1_receipts}
    }};
   }
   const auto programs_before=tt_owned_phase_submissions(),alloc_before=tt_owned_phase_allocation_calls(),free_before=tt_owned_phase_retirement_calls();
   need(programs_before>0,"positive HOST submission observer calibration absent");
   auto* physical_device=mesh->get_device(size_t(0),size_t(0));auto& sysmem=physical_device->sysmem_manager();
   const auto timing_spec=plan.value("experimental_clean_step_timing",J::object());
   const bool split_clean_timing=clean_step_timing&&timing_spec.value("split_after_four_warmup_updates",false);
   if(split_clean_timing)need(steps==24&&timing_spec.contains("selected_host_cpu"),"matched HOST timing requires explicit CPU and4+20 updates");
   TimedHostCpu timing_cpu(split_clean_timing?timing_spec.at("selected_host_cpu").get<int>():-1);
   if(absolute_ordinal_clock)audit_ordinal_clock_initializers("prepared_before_ready");
   auto audit_evaluation_counter=[&](uint32_t completed_events=0){
    if(!terminal_evaluation&&!event_evaluation)return;
    if(event_evaluation&&plan.at("evaluation_schedule").at("events").empty()){
     need(!r.evaluation_epoch&&!r.evaluation_counter&&completed_events==0,"inactive evaluation unexpectedly owns device state");return;
    }
    std::vector<uint32_t> actual(8192);
    tt::tt_metal::detail::ReadFromBuffer(*r.evaluation_counter->get_reference_buffer(),reinterpret_cast<uint8_t*>(actual.data()));
    need(std::all_of(actual.begin(),actual.end(),[](uint32_t word){return word==0;}),
     "private read-only evaluation clock or its physical padding changed");
    if(event_evaluation){
     tt::tt_metal::detail::ReadFromBuffer(const_cast<tt::tt_metal::Buffer&>(r.evaluation_epoch->physical_counter_owner()),reinterpret_cast<uint8_t*>(actual.data()));
     need(actual.at(0)==completed_events&&std::all_of(actual.begin()+1,actual.end(),[](uint32_t word){return word==0;}),
      "independent evaluation event count or physical padding differs");
    }
   };
   audit_evaluation_counter();
   launch_in_flight=true;bool closed_macro_gate=false;
   uint64_t begin=0,end_ns=0,first_batch_completed_ns=0;J clean_wall_timing=nullptr,ready_batches=J::array();
   uint64_t actual_HOST_region_launches=0,actual_HOST_region_completions=0;
   uint64_t checkpoint_batches=0;J checkpoint_receipts=J::array();
   std::vector<uint32_t> ring_loss_words;uint64_t input_window_launches=0,input_window_macros=0;J input_window_receipts=J::array();
   // Preparation-only count of the ACTUAL per-update typed input ports. A
   // completed device update commits the entire captured body/window, not a
   // guessed G*step count. No RNG counter is invented for deterministic work.
   std::vector<uint64_t> checkpoint_input_micro_prefix;
   if(checkpoint_io){
    const auto&events=plan.at("checkpoint_schedule").at("events");
    const bool required=std::any_of(events.begin(),events.end(),[](const auto&e){return e.value("source_microbatch_prefix_required",false);});
    if(required)checkpoint_input_micro_prefix=prepared_micro_prefix();
   }
   auto due_heldout=[&](uint64_t completed){
    return direct_periodic_eval&&std::binary_search(compiled_evaluation_updates.begin(),compiled_evaluation_updates.end(),completed);
   };
   auto stage_finite_batch=[&](uint64_t first,uint64_t stop){
    const auto heldout_macros=direct_periodic_eval?
     terminal_frames_per_event*(std::upper_bound(compiled_evaluation_updates.begin(),compiled_evaluation_updates.end(),stop)-
      std::upper_bound(compiled_evaluation_updates.begin(),compiled_evaluation_updates.end(),first)):
     (stop==steps?evaluation_steps.size():0);
    const uint64_t count=stop-first+(first==0?prefix_evaluation_steps.size()+
     (direct_initial_eval?terminal_frames_per_event:0):0)+heldout_macros;
    need(count>0&&count<=UINT32_MAX,"finite training and held-out macro count overflow");
    tt_prefetch_batch_arm(&sysmem,0,uint32_t(count));closed_macro_gate=true;
    auto replay=[&](const std::string&block){
     const auto&chunks=region_traces.at(block);
     need(chunks.size()==1,"finite schedule requires one recorded command per training or evaluation body");
     mesh->replay_mesh_trace(0,chunks.at(0),false);
    };
    auto stage_heldout=[&](size_t group){
     const size_t start=group*terminal_frames_per_event;
     const size_t end=terminal_evaluation?start+terminal_frames_per_event:evaluation_steps.size();
     for(size_t index=start;index<end;++index)replay(evaluation_steps.at(index).block);
    };
    if(first==0)for(const auto&step:prefix_evaluation_steps)replay(step.block);
    if(first==0&&direct_initial_eval)stage_heldout(initial_recording->second);
    for(uint64_t epoch=first;epoch<stop;++epoch){
     const auto&block=epoch_blocks.at(epoch);
     replay(block);
     if(due_heldout(epoch+1))stage_heldout(recording_for_body.at(block));
    }
    if(!direct_periodic_eval&&stop==steps&&!evaluation_steps.empty())stage_heldout(0);
    need(tt_prefetch_batch_first_ready()==0&&epoch_io->read_counter()==first,
     "finite training batch ran before its ready publication");
    need(J::parse(tt_prefetch_batch_summary()).at("native_macros_staged_before_ready")==count,
     "finite training and held-out macro count differs");
   };
   auto publish_checkpoint=[&](uint64_t completed){
    if(!checkpoint_io)return;
    const auto&events=plan.at("checkpoint_schedule").at("events");
    if(checkpoint_receipts.size()>=events.size()||events.at(checkpoint_receipts.size()).at("after_local_updates")!=completed)return;
    const auto&event=events.at(checkpoint_receipts.size());const auto block=event.at("body").get<std::string>();
    need(!launch_in_flight&&epoch_io->read_counter()==completed&&epoch_blocks.at(completed-1)==block,
     "checkpoint needs actual complete CQ and exact body generation");
    J checkpoint_micro_prefix=nullptr;
    if(event.value("source_microbatch_prefix_required",false)){
     need(checkpoint_input_micro_prefix.size()==steps+1&&
      checkpoint_input_micro_prefix.at(completed)==event.at("absolute_micro_step").get<uint64_t>(),
      "checkpoint microbatch cursor differs from actual completed typed input windows");
     checkpoint_micro_prefix=J{{"contract","SOURCE_COMPLETED_TYPED_INPUT_MICROBATCH_PREFIX_V1"},
      {"initial_completed_microbatches",checkpoint_input_micro_prefix.at(0)},
      {"absolute_completed_microsteps",checkpoint_input_micro_prefix.at(completed)},
      {"after_local_updates",completed},{"completed_typed_input_frames",completed},
      {"actual_input_id_ports_counted",true},{"device_completed_update_counter_verified",true}};
    }
    J checkpoint_microclock=nullptr;
    const bool require_microclock=event.value("source_rng_microclock_required",false);
    need(require_microclock==absolute_ordinal_clock,
     "checkpoint stochastic clock declaration differs from actual source owners");
    if(require_microclock){
     need(!ordinal_micro_counters.empty(),"checkpoint stochastic state has no physical microclock owners");
     const uint64_t absolute_micro=native_checkpoint_clock::completed_microsteps(actual_ordinal_microsteps,completed);
     need(absolute_micro==event.at("absolute_micro_step").get<uint64_t>(),
      "checkpoint absolute microbatch prefix differs from actual staged windows");
     J observations=J::array();
     for(const auto&[key,owner]:ordinal_micro_counters){
      const auto expected=native_checkpoint_clock::expected(epoch_blocks,actual_ordinal_microsteps,completed,
       key.first,key.second,ordinal_initial_values.at(key));
      std::vector<uint32_t>observed(8192);
      tt::tt_metal::detail::ReadFromBuffer(*owner->get_reference_buffer(),reinterpret_cast<uint8_t*>(observed.data()));
      native_checkpoint_clock::verify(observed,expected);
      observations.push_back(J{{"block",key.first},{"microbatch_index",key.second},
       {"physical_counter_address",owner->address()},{"observed_absolute_microstep",observed.at(0)},
       {"expected_absolute_microstep",expected.value},{"last_local_update",expected.last_local_update},
       {"executed_in_completed_prefix",expected.last_local_update!=0},{"padding_unchanged",true}});
     }
     checkpoint_microclock=J{{"contract","SOURCE_ORIGINAL_ORDINAL_CHECKPOINT_MICROCLOCK_V1"},
      {"after_local_updates",completed},{"absolute_completed_microsteps",absolute_micro},
      {"all_prepared_owners_checked",true},{"private_padding_unchanged",true},
      {"physical_owner_observations",observations}};
    }else need(source_ordinal_roles.empty(),"stochastic checkpoint requires actual source microclock ownership");
    // The body retains every original wrapper/private owner through terminal
    // completion. Select the proven output generation, not the final prepared
    // r.cells binding of an unrelated body.
    J receipt;
    if(!typed_terminal_lanes.empty()){
     native_typed_terminal::validate_checkpoint_event(plan,event);
     const auto&authority=plan.at("public_typed_optimizer_terminal_owners");
     J exported=J::array();
     for(const auto&original:typed_terminal_lanes){auto lane=original;
      lane.label=authority.at("lanes").at(lane.lane).at("owners").at(block).get<uint64_t>();
      auto value=post_body_cells.at(block).at(slot.at(lane.label));
      const auto suffix=".CHECKPOINT_"+std::to_string(completed)+".lane_"+std::to_string(lane.lane)+".bin";
      exported.push_back(export_typed_lane(lane,value,suffix,completed,false));
     }
     receipt=J{{"contract","NATIVE_COMPLETED_UPDATE_CHECKPOINT_IO_V1"},{"event",event},
      {"source_identity",authority.at("source_identity")},{"terminal_layout_sha256",authority.at("terminal_layout_sha256")},
      {"lanes",exported},{"device_epoch_counter",completed},{"source_rng_microclock",checkpoint_microclock},
      {"source_completed_microbatch_prefix",checkpoint_micro_prefix},{"observed_after_real_CQ_completion",true},
      {"all_numerical_owners_retained",true},{"all_physical_words_finite",true},{"device_closed",false}};
    }else{
    const auto label=event.at("state_label").get<uint64_t>();
    auto value=post_body_cells.at(block).at(slot.at(label));
    need(value&&value->device,"checkpoint generation has no retained device owner");
    auto*raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));auto shape=getTensorShape(value->tensor);
    const auto type=getTensorDataType(value->tensor);const bool fp32=type==tt::target::DataType::Float32;
    need(fp32||type==tt::target::DataType::BFloat16,"checkpoint source state precision is unrepresented");
    const uint64_t itemsize=fp32?4:2,page_bytes=itemsize*1024;const uint32_t code=fp32?0:2;
    if(plan.contains("source_optimizer_state_contract")){
     const auto&t=plan.at("source_optimizer_state_contract");
     need(t.at("itemsize")==itemsize&&t.at("data_type_enum")==code&&t.at("tile_page_bytes")==page_bytes,
      "checkpoint source state precision contract differs");
    }else need(!fp32,"FP32 checkpoint requires explicit source precision");
    need(shape.size()==2&&shape.at(0)>0&&shape.at(1)==32&&shape.at(0)%32==0&&raw&&raw->page_size()==page_bytes&&
     raw->buffer_type()==tt::tt_metal::BufferType::DRAM&&raw->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
     "checkpoint generation physical ABI differs");
    const uint64_t extent=uint64_t(shape.at(0))*32*itemsize;
    require_public_state_extent(raw,extent,page_bytes);
    const auto suffix=".CHECKPOINT_"+std::to_string(completed)+".bin";
    ExclusiveWords saved((std::string(word_path)+suffix).c_str());
    constexpr uint64_t chunk_bytes=8*1024*1024;
    for(uint64_t offset=0;offset<extent;){
     const uint64_t count=std::min<uint64_t>(chunk_bytes,extent-offset);
     require_public_state_chunk(raw,extent,page_bytes,offset,count);
     auto view=tt::tt_metal::Buffer::create(raw->device(),uint64_t(raw->address())+offset/actual_banks,count,page_bytes,tt::tt_metal::BufferType::DRAM);
     std::vector<std::byte>observed(count);
     tt::tt_metal::detail::ReadFromBuffer(*view,reinterpret_cast<uint8_t*>(observed.data()));
     for(size_t at=0;at<observed.size();at+=itemsize){
      if(fp32){uint32_t word;std::memcpy(&word,observed.data()+at,4);need((word&0x7f800000u)!=0x7f800000u,"nonfinite checkpoint FP32 physical state");}
      else{uint16_t word;std::memcpy(&word,observed.data()+at,2);need((word&0x7f80u)!=0x7f80u,"nonfinite checkpoint BF16 physical state");}
     }saved.append(observed);offset+=count;
    }saved.durable();
    receipt=J{{"contract","NATIVE_COMPLETED_UPDATE_CHECKPOINT_IO_V1"},{"event",event},
     {"file",std::filesystem::path(word_path).filename().string()+suffix},{"shape",shape},{"bytes",extent},
     {"itemsize",itemsize},{"data_type_enum",code},{"physical_page_bytes",page_bytes},
     {"device_epoch_counter",completed},{"source_rng_microclock",checkpoint_microclock},
     {"source_completed_microbatch_prefix",checkpoint_micro_prefix},
     {"observed_after_real_CQ_completion",true},
     {"all_numerical_owners_retained",true},{"all_physical_words_finite",true},{"device_closed",false}};
    }
    const auto before_submits=tt_owned_phase_submissions(),before_alloc=tt_owned_phase_allocation_calls(),before_free=tt_owned_phase_retirement_calls();
    const auto encoded=receipt.dump();need(native_checkpoint_io(completed,encoded.c_str(),native_checkpoint_context)==0,"checkpoint publication callback failed;previous checkpoints preserved");
    need(tt_owned_phase_submissions()==before_submits&&tt_owned_phase_allocation_calls()==before_alloc&&
     tt_owned_phase_retirement_calls()==before_free&&epoch_io->read_counter()==completed,
     "checkpoint I/O performed numerical dispatch or changed device ownership/clocks");
    receipt["published_before_training_continued"]=true;checkpoint_receipts.push_back(std::move(receipt));
   };
   auto execute_planned_region_window=[&](uint64_t window_first,uint64_t window_stop,bool publish_events){
     for(uint64_t epoch=window_first;epoch<window_stop;++epoch){
      const auto& block=epoch_blocks.at(epoch);
      const auto& chunks=region_traces.at(block);
      need(chunks.size()==selected_device_schedule.at("regions").at(block).size(),"recorded region count differs from main planner");
      for(const auto& chunk:chunks){
       if(paged_commands){
        launch_in_flight=false;tt_owned_phase_execution_window(0);
        auto record=mesh->get_mesh_trace(chunk);
        need(record&&record->desc&&!record->mesh_buffer&&mesh->get_trace_buffers_size()==0,"command load lacks its original empty SDK slot");
        const auto a=tt_owned_phase_allocation_calls(),f=tt_owned_phase_retirement_calls(),s=tt_owned_phase_submissions();
        tt::tt_metal::distributed::MeshTrace::populate_mesh_buffer(mesh->mesh_command_queue(uint8_t(0)),record);
        need(tt_owned_phase_allocation_calls()==a+1&&tt_owned_phase_retirement_calls()==f&&tt_owned_phase_submissions()==s,"command load performed unexpected allocation or numerical work");
        need(record->mesh_buffer&&record->mesh_buffer->size()<=command_reserved,"command region exceeds its original physical allowance");
        const auto* raw=record->mesh_buffer->get_reference_buffer();
        need(raw&&!tt_owned_phase_workspace_overlaps(raw->address(),raw->aligned_size_per_bank()),"command storage overlaps retained numerical workspace");
        paged_command_peak_bytes=std::max<uint64_t>(paged_command_peak_bytes,mesh->get_trace_buffers_size());
        ++paged_command_loads;++paged_command_allocations;paged_command_load_bytes+=record->mesh_buffer->size();
        tt_owned_phase_execution_window(1);launch_in_flight=true;
       }
       tt_prefetch_batch_arm(&sysmem,0,1);closed_macro_gate=true;
       mesh->replay_mesh_trace(0,chunk,false);
       need(tt_prefetch_batch_first_ready()==0,"bounded region ran before ready publication");
       tt_prefetch_batch_launch();closed_macro_gate=false;++actual_HOST_region_launches;
       tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));++actual_HOST_region_completions;
       if(paged_commands){
        launch_in_flight=false;tt_owned_phase_execution_window(0);
        const auto a=tt_owned_phase_allocation_calls(),f=tt_owned_phase_retirement_calls(),s=tt_owned_phase_submissions();
        evict_command_storage(chunk);
        need(tt_owned_phase_allocation_calls()==a&&tt_owned_phase_retirement_calls()==f+1&&tt_owned_phase_submissions()==s,"command retirement performed unexpected allocation or numerical work");
        ++paged_command_retirements;tt_owned_phase_execution_window(1);launch_in_flight=true;
       }
      }
      // Hybrid numerical boundaries already finish each region. The public
      // I/O callback occurs only after the complete optimizer update.
      if(checkpoint_io&&publish_events){launch_in_flight=false;tt_owned_phase_execution_window(0);publish_checkpoint(epoch+1);
       launch_in_flight=true;tt_owned_phase_execution_window(1);}
     }
   };
   try{
    if(hybrid_regions&&!input_ring){
     // Literal recorded modules keep their physical arena and all private
     // cached owners. Only planned boundaries return control to the HOST.
     begin=ns();tt_owned_phase_execution_window(1);
     execute_planned_region_window(0,steps,true);
     end_ns=ns();tt_owned_phase_execution_window(0);launch_in_flight=false;
    }else if(input_ring){
     // Continue the SAME Run/phi/RNG/numerical owners. HOST returns only for
     // bounded input I/O and separately requested completed-update checkpoints.
     launch_in_flight=false;tt_owned_phase_execution_window(0);
     std::vector<std::vector<uint8_t>> ring_frame_words;std::vector<uint8_t> ring_controls;
     std::vector<native_input_window::PhysicalPayload> ring_frame_payloads;
     std::vector<uint32_t> ring_frame_tokens(frozen_lookup?token_window_stride:0,0);
     std::vector<Backing> ring_current_backings;uint32_t ring_command_first=0,ring_command_count=0;
     native_input_window::Hooks hooks;
     hooks.counters=[](){return native_input_window::Counters{tt_owned_phase_submissions(),tt_owned_phase_allocation_calls(),tt_owned_phase_retirement_calls()};};
     hooks.next_count=[&](uint32_t first,uint32_t width){uint64_t stop=std::min<uint64_t>(steps,uint64_t(first)+width);
      if(checkpoint_io)for(const auto&e:plan.at("checkpoint_schedule").at("events")){const uint64_t at=e.at("after_local_updates");if(at>first){stop=std::min(stop,at);break;}}
      return uint32_t(stop-first);};
     hooks.active_physical_ports=[&](uint32_t epoch){std::vector<uint32_t> out;const auto body=body_index(epoch);
      for(const auto&p:ring_packings)if(p.body==body&&p.slot==epoch%input_ring_slots)out.push_back(p.id);return out;};
     hooks.actual_input_id_ports=[&](uint32_t epoch){const auto*abi=frame_abi(epoch+1);const auto&active=abi?abi->ports:ports;uint32_t count=0;
      for(const auto&p:active)if(p.role=="input_ids"||p.role.ends_with(".input_ids"))++count;return count;};
     hooks.original_control_payloads=[&](const std::vector<native_input_window::FrameClock>& frames){
      std::vector<native_input_window::PhysicalPayload> out;if(!ring_tag_owner_id)return out;ring_controls=compact_tag_data;
      for(const auto&frame:frames){const auto epoch=frame.epoch,ring_slot=frame.slot;
       for(const auto&reset:reset_ports)if(reset.prefix_recipe){const auto&factory=*reset.prefix_recipe;const auto&i=initializers.at(factory.initializer);
        const auto source_step=i.step_period&&body_index(epoch)!=reset.body?reset.prototype_step:std::max<uint64_t>(reset.prototype_step,uint64_t(epoch)+1);
        const uint32_t offset=reset.compact_offsets.at(ring_slot);need(uint64_t(offset)+64<=ring_controls.size(),"source ring prefix exceeds original tag owner");
        if(i.dense)modular_dense_identity_044(ring_controls.data()+offset,64,i.dtype,i.item,i.owner_namespace,i.serial);
        else modular_seed::fill(ring_controls.data()+offset,64,i.dtype,i.layer,i.space,source_streamed_serial(i,source_step));
       }
       for(const auto&clock:ring_ordinal_tags){const uint32_t value=body_index(epoch)==clock.body?actual_ordinal_microsteps.at(epoch).at(clock.micro):clock.initial;
        const auto offset=clock.offsets.at(ring_slot);need(uint64_t(offset)+64<=ring_controls.size(),"ordinal ring tag owner overflow");
        std::fill_n(ring_controls.data()+offset,64,uint8_t(0));std::memcpy(ring_controls.data()+offset,&value,4);
       }
       if(absolute_ordinal_clock){need(actual_ordinal_microsteps.at(epoch).size()==frame.microbatches&&actual_ordinal_microsteps.at(epoch).at(0)==frame.micro_begin,
        "ring source RNG prefix differs from actual ordered typed inputs");}
      }
      out.push_back({ring_tag_owner_id,ring_controls.data(),ring_controls.size()});return out;
     };
     hooks.stage_closed_ready_gate=[&](uint32_t first,uint32_t count){const uint64_t stop=uint64_t(first)+count;
      ring_command_first=first;ring_command_count=count;
      if(paged_commands){need(hybrid_regions&&epoch_io->read_counter()==first,"paged input window lost original command IO scope");return;}
      uint64_t macros=0;
      if(first==0)for(const auto&step:prefix_evaluation_steps)macros+=region_traces.at(step.block).size();
      for(uint64_t epoch=first;epoch<stop;++epoch)macros+=region_traces.at(epoch_blocks.at(epoch)).size();
      if(stop==steps)for(const auto&step:evaluation_steps)macros+=region_traces.at(step.block).size();
      need(macros>0&&macros<=UINT32_MAX,"input window command count overflow");
      tt_prefetch_batch_arm(&sysmem,0,uint32_t(macros));closed_macro_gate=true;input_window_macros+=macros;
      if(first==0)for(const auto&step:prefix_evaluation_steps)for(const auto&chunk:region_traces.at(step.block))mesh->replay_mesh_trace(0,chunk,false);
      for(uint64_t epoch=first;epoch<stop;++epoch)for(const auto&chunk:region_traces.at(epoch_blocks.at(epoch)))mesh->replay_mesh_trace(0,chunk,false);
      if(stop==steps)for(const auto&step:evaluation_steps)for(const auto&chunk:region_traces.at(step.block))mesh->replay_mesh_trace(0,chunk,false);
      need(tt_prefetch_batch_first_ready()==0&&epoch_io->read_counter()==first&&J::parse(tt_prefetch_batch_summary()).at("native_macros_staged_before_ready")==macros,
       "input window ran before actual readiness or staged wrong body count");
     };
     hooks.launch_ready_gate=[&](){launch_in_flight=true;tt_owned_phase_execution_window(1);++input_window_launches;if(paged_commands){const auto before_regions=actual_HOST_region_launches;execute_planned_region_window(ring_command_first,uint64_t(ring_command_first)+ring_command_count,false);input_window_macros+=actual_HOST_region_launches-before_regions;}else{tt_prefetch_batch_launch();closed_macro_gate=false;}};
     hooks.observe_loss_words=[&](const std::vector<uint32_t>& values){launch_in_flight=false;tt_owned_phase_execution_window(0);
      ring_loss_words.insert(ring_loss_words.end(),values.begin(),values.end());const uint32_t stop=uint32_t(ring_loss_words.size()),first=stop-uint32_t(values.size());
      if(optimizer_windows)r.loss_observations->drain_input_window(first,uint32_t(values.size()));
      r.phase_clock->drain_input_window(first,uint32_t(values.size()));if(detailed_profiling)r.module_device_clock->drain_input_window(first,uint32_t(values.size()));
     };
     hooks.quarantine_runtime_owners=[&](){owner.release();scope_owners_quarantined=true;};
     r.input_transport=std::make_unique<native_input_window::MetalTransport>(mesh,*epoch_io,r.device_lookup.get(),std::move(hooks),std::move(ring_input_owners));
     const uint64_t initial_micro=initial_optimizer_step?plan.at("resume_identity").at("initial_micro_step").get<uint64_t>():0;
     native_input_window::Transport<native_input_window::MetalTransport> input_loop(*r.input_transport,input_ring_slots,uint32_t(steps),initial_optimizer_step,initial_micro);
     auto next_input=[&](uint32_t epoch){
      const auto*abi=frame_abi(epoch+1);const auto&actual_ports=abi?abi->ports:ports;
      if(epoch<input_storage_epochs)ring_current_backings=input_tape_backings.at(epoch);
      else{ModularHostFrame238 frame{};need(provider(uint64_t(epoch)+1,context,&frame)==0,"bounded actual public input provider failed");
       modular_host_238::validate(frame,abi?abi->expected.data():expected_ports.data(),actual_ports.size(),abi?abi->bytes:expected_frame_bytes);
       ring_current_backings.assign(total_role_count,{});
       for(size_t index=0;index<actual_ports.size();++index){const size_t global=abi&&!abi->active_global_roles.empty()?abi->active_global_roles[index]:index;
        if(generated_lookup_roles.count(int(global))){++ignored_HOST_embedding_frames;continue;}
        auto value=bytes(actual_ports[index].bytes,epoch+1);std::memcpy(value->data.data(),frame.ports[index].data,value->data.size());ring_current_backings[global]=std::move(value);
       }++provider_calls;
      }
      std::fill(ring_frame_tokens.begin(),ring_frame_tokens.end(),uint32_t(0));
      if(frozen_lookup)for(const auto&[micro,global]:token_roles){const auto found=std::find_if(actual_ports.begin(),actual_ports.end(),[&](const auto&p){return p.role==ports.at(global).role;});if(found==actual_ports.end())continue;
       const auto&tokens=ring_current_backings.at(global);need(tokens&&found->item&&(found->type==12||found->type==14),"bounded token logical precision");
       const uint64_t rows=found->bytes/found->item;need(rows<=envelope_token_rows,"bounded token rows exceed actual envelope");
       for(uint64_t row=0;row<rows;++row){int64_t value=0;if(found->item==8)std::memcpy(&value,tokens->data.data()+row*8,8);else{int32_t word;std::memcpy(&word,tokens->data.data()+row*4,4);value=word;}
        need(value>=0&&uint64_t(value)<r.device_lookup->vocab,"bounded token outside actual vocabulary");ring_frame_tokens.at(uint64_t(micro)*envelope_token_rows+row)=uint32_t(value);
       }
      }
      ring_frame_words.clear();ring_frame_payloads.clear();
      for(const auto&p:ring_packings)if(p.body==body_index(epoch)&&p.slot==epoch%input_ring_slots){Backing source;Spec source_spec;bool owned=false;
       if(p.scalar){source=bytes(scalar_values.size()*sizeof(float),epoch+1);auto values=scalar_values;values[scalar_slot]=float(initial_optimizer_step+epoch);std::memcpy(source->data.data(),values.data(),source->data.size());
        source_spec.shape={uint32_t(values.size())};source_spec.stride={1};source_spec.item=4;source_spec.type=0;source_spec.bytes=source->data.size();
       }else{need(p.factory,"ring source lacks original HOST creator");source_spec=p.factory->factory;owned=p.factory->kind==Kind::Owned;
        source=p.role>=0?ring_current_backings.at(p.role):initialize(p.factory->initializer,0,std::max<uint64_t>(p.prototype_step,uint64_t(epoch)+1));
       }
       need(source&&source->data.size()==source_spec.bytes,"bounded input source differs from original typed creator");
       auto host=owned?createOwnedHostTensor(source->data.data(),source_spec.shape,source_spec.stride,source_spec.item,static_cast<tt::target::DataType>(source_spec.type)):
        createBorrowedHostTensor(source->data.data(),source_spec.shape,source_spec.stride,source_spec.item,static_cast<tt::target::DataType>(source_spec.type));
       const auto&logical=*static_cast<const ::ttnn::Tensor*>(step_ttnn_tensor(host));ring_frame_words.push_back(native_input_window::sdk_host_pack(logical,p.device_spec,p.original_physical));
       const auto&packed=ring_frame_words.back();ring_frame_payloads.push_back({p.id,packed.data(),packed.size()});
      }
      return native_input_window::Frame{epoch,0,ring_frame_tokens.data(),ring_frame_tokens.size(),ring_frame_payloads.data(),uint32_t(ring_frame_payloads.size())};
     };
     // The hook object has moved into the retained adapter. Count the actual
     // active typed ports again here, without G*step or independent RNG draws.
     auto typed_next_input=[&](uint32_t epoch){auto frame=next_input(epoch);const auto*abi=frame_abi(epoch+1);const auto&active=abi?abi->ports:ports;
      for(const auto&p:active)if(p.role=="input_ids"||p.role.ends_with(".input_ids"))++frame.actual_input_id_ports;return frame;};
     begin=ns();input_loop.run(typed_next_input,[&](const native_input_window::Receipt& receipt){
      need(!launch_in_flight&&receipt.real_CQ_completed&&receipt.owners_retained&&receipt.completed_epoch==epoch_io->read_counter(),"bounded data prefix lacks real CQ completion");
      if(progress.enabled()){
       const auto times=r.phase_clock->completed_input_window_ms(receipt.first_epoch,receipt.frames);
       const auto&micro_words=optimizer_windows?r.loss_observations->completed_input_prefix_words():ring_loss_words;
       for(uint32_t epoch=receipt.first_epoch;epoch<receipt.completed_epoch;++epoch)
        progress.completed(uint64_t(epoch)+1,progress_loss_words(epoch,ring_loss_words,micro_words),times.at(epoch-receipt.first_epoch),receipt.first_epoch,receipt.completed_epoch,true,optimizer_windows);
      }
      const auto prior_checkpoints=checkpoint_receipts.size();publish_checkpoint(receipt.completed_epoch);input_window_receipts.push_back(J{{"completed_updates",receipt.completed_epoch},{"absolute_optimizer_step",receipt.absolute_optimizer_step},{"absolute_micro_step",receipt.absolute_micro_step},{"generation",receipt.generation},{"state_restore_or_reinitialization_between_windows",false},{"explicit_requested_checkpoint_IO",checkpoint_receipts.size()!=prior_checkpoints}});
      ready_batches.push_back(J::parse(tt_prefetch_batch_summary()));
     });end_ns=ns();need(input_loop.clock().done()&&!r.input_transport->in_flight_or_unretired(),"bounded input transport did not finish its genuine update prefix");
    }else if(checkpoint_io){
     // Reuse complete-body command staging, with HOST returns only at planned
     // checkpoint I/O boundaries. No reinitialization/recompile/state reset.
     uint64_t completed=0;begin=ns();
     std::vector<uint64_t>ends;for(const auto&e:plan.at("checkpoint_schedule").at("events"))ends.push_back(e.at("after_local_updates"));ends.push_back(steps);
     for(const auto stop:ends){
      stage_finite_batch(completed,stop);
      launch_in_flight=true;tt_owned_phase_execution_window(1);tt_prefetch_batch_launch();closed_macro_gate=false;
      tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));tt_owned_phase_execution_window(0);launch_in_flight=false;
      need(epoch_io->read_counter()==stop,"checkpoint batch did not commit its full updates");
      ++checkpoint_batches;ready_batches.push_back(J::parse(tt_prefetch_batch_summary()));publish_checkpoint(stop);completed=stop;
     }end_ns=ns();
    }else if(!split_clean_timing){
     stage_finite_batch(0,steps);
     tt_owned_phase_execution_window(1);begin=ns();tt_prefetch_batch_launch();closed_macro_gate=false;
     tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));end_ns=ns();tt_owned_phase_execution_window(0);launch_in_flight=false;
     if(!checkpoint_io)first_batch_completed_ns=end_ns;
    }else{
     auto stage_batch=[&](uint32_t count,bool bootstrap,uint64_t completed){
      tt_prefetch_batch_arm(&sysmem,0,count);closed_macro_gate=true;
      for(uint32_t i=0;i<count;++i){
       const auto&chunks=region_traces.at(epoch_blocks.at(completed+i));
       need(chunks.size()==1,"clean timing epoch has multiple regions");
       mesh->replay_mesh_trace(0,chunks.at(0),false);
      }
      need(tt_prefetch_batch_first_ready()==0&&epoch_io->read_counter()==completed,"benchmark batch ran before explicit ready or changed completed state");
      const auto gate=J::parse(tt_prefetch_batch_summary());need(gate.at("native_macros_staged_before_ready")==count,"benchmark staged macro count mismatch");
     };
     stage_batch(4,true,0);const int warm_cpu=sched_getcpu();need(warm_cpu==timing_cpu.selected,"warmup CPU policy changed");
     tt_owned_phase_execution_window(1);begin=ns();tt_prefetch_batch_launch();closed_macro_gate=false;
     tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));const uint64_t warm_end=ns();tt_owned_phase_execution_window(0);launch_in_flight=false;
     first_batch_completed_ns=warm_end;
     need(epoch_io->read_counter()==4,"benchmark warmup did not perform four genuine updates");ready_batches.push_back(J::parse(tt_prefetch_batch_summary()));
     stage_batch(20,false,4);const int measured_cpu=sched_getcpu();need(measured_cpu==timing_cpu.selected,"measured CPU policy changed");
     launch_in_flight=true;tt_owned_phase_execution_window(1);const uint64_t measured_begin=ns();tt_prefetch_batch_launch();closed_macro_gate=false;
     tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));end_ns=ns();tt_owned_phase_execution_window(0);launch_in_flight=false;
     const int completed_cpu=sched_getcpu();need(completed_cpu==timing_cpu.selected,"completion CPU policy changed");
     ready_batches.push_back(J::parse(tt_prefetch_batch_summary()));
     clean_wall_timing=J{{"contract","FOUR_EVOLVING_WARMUP_THEN_TWENTY_AUTONOMOUS_UPDATES_HOST_WALL_V1"},
      {"warmup_steps",4},{"measured_steps",20},{"warmup_wall_ms",double(warm_end-begin)/1e6},
      {"measured20_wall_ms",double(end_ns-measured_begin)/1e6},{"mean_full_step_wall_ms",double(end_ns-measured_begin)/1e6/20.},
      {"HOST_cpu",timing_cpu.selected},{"actual_warmup_launch_CPU",warm_cpu},{"actual_measured_launch_CPU",measured_cpu},{"actual_terminal_completion_CPU",completed_cpu},
      {"one_HOST_ready_for_all20_measured_updates",true},{"HOST_coordination_between_measured_updates",0},
      {"HOST_warmup_to_measurement_boundary_outside_timed_window",true},{"initialization_input_preparation_and_macro_staging_outside_timed_window",true},
      {"two_device_boundary_markers_per_step_cost_included",true},{"all_training_math_and_physical_owners_unchanged",true}};
    }
   }catch(...){if(closed_macro_gate||(r.input_transport&&r.input_transport->in_flight_or_unretired())){owner.release();scope_owners_quarantined=true;}throw;}
   timing_cpu.restore();if(split_clean_timing){need(timing_cpu.restored,"timed HOST affinity not restored");clean_wall_timing["original_HOST_affinity_restored"]=true;}
   {const auto old_phase=phase;phase="owned_terminal_allocator_view";allocated(device);phase=old_phase;}
   need(epoch_io->read_counter()==steps,"device committed fewer actual training steps");
   audit_evaluation_counter(event_evaluation?uint32_t(plan.at("evaluation_schedule").at("events").size()):0);
   J evaluation_receipt=nullptr;
   J evaluation_event_receipt=nullptr;
   if(terminal_evaluation){
    const auto values=r.evaluation_observations->read_completed();
    const size_t frames=terminal_frames_per_event;
    need(values.size()==frames*(direct_periodic_eval?steps+1:1),"incomplete held-out scalar ledger");
    const auto&evaluation=plan.at("terminal_evaluation");
    ExclusiveWords file((std::string(word_path)+".EVALUATION_WORDS.bin").c_str());uint64_t offset=0;
    auto read_event=[&](uint64_t completed){
     J observations=J::array();
     const size_t group=direct_periodic_eval?recording_for_body.at(
      completed?epoch_blocks.at(completed-1):initial_evaluation_body):0;
     for(size_t index=0;index<frames;++index){
      const auto&step=evaluation_steps.at(group*frames+index);const auto&spec=step.code.back().reads.at(0);
      const auto&frame=evaluation.at("frames").at(index);const auto&word=values.at(completed*frames+index);
      need(word!=0x7fc01234u,"due held-out observation still contains poison");
      std::vector<std::byte> raw(spec.bytes);std::memcpy(raw.data(),&word,spec.bytes);
      const bool finite=modular_loss_scalar_finite_001(raw.data(),raw.size(),spec.item,spec.type);
      if(!finite&&direct_initial_eval){
       std::cerr<<"NATIVE_HELDOUT_NONFINITE "<<J{
        {"failed_local_update",completed},{"heldout_frame",index},{"recorded_body",step.block},
        {"completed_optimizer_updates",steps},{"heldout_ledger_raw32",values},
        {"training_ledger_raw32",epoch_io->read_ledger()},{"element_type",spec.type},{"item_bytes",spec.item}
       }.dump()<<"\n";
      }
      need(finite,"nonfinite held-out evaluation loss");
      file.append(raw);observations.push_back(J{{"frame",frame.at("frame")},
       {"block",step.block},{"offset",offset},{"bytes",spec.bytes},{"itemsize",spec.item},{"data_type_enum",spec.type},
       {"supervised_tokens",frame.at("supervised_tokens")},{"finite",true}});offset+=spec.bytes;
     }
     return observations;
    };
    if(direct_periodic_eval){
     for(uint64_t completed=0;completed<=steps;++completed){
      if(std::binary_search(compiled_evaluation_updates.begin(),compiled_evaluation_updates.end(),completed))continue;
      for(size_t index=0;index<frames;++index)
       need(values.at(completed*frames+index)==0x7fc01234u,"held-out evaluation wrote at an unscheduled update");
     }
     J observed=J::array();
     for(auto event:evaluation.at("events")){
      event["batches"]=read_event(event.at("after_local_updates"));
      observed.push_back(std::move(event));
     }
     evaluation_event_receipt=J{{"contract","NATIVE_ORDERED_READ_ONLY_EVALUATION_EVENTS_V2"},{"events",observed},
      {"additional_optimizer_updates",0},{"additional_training_RNG_updates",0},{"private_counter_and_padding_exact",true},
      {"all_observed_after_real_terminal_CQ_completion",true},{"same_ready_publication_as_training",true},
      {"finite_prestaged_inputs",true},{"scratch_snapshot_owners",evaluation_snapshot_count},
      {"unscheduled_loss_slots_remained_poisoned",true}};
    }else{
     evaluation_receipt=J{{"contract","NATIVE_TERMINAL_FORWARD_ONLY_EVALUATION_V1"},{"batches",read_event(0)},
      {"after_completed_optimizer_updates",steps},{"additional_optimizer_updates",0},{"private_counter_and_padding_unchanged",true},
      {"all_observed_after_real_terminal_CQ_completion",true},{"evaluation_inputs_separate_from_training_cursor",true},
      {"same_ready_publication_as_complete_training_schedule",true},{"numerical_and_physical_acceptance",false}};
    }
    file.durable();
    std::ofstream receipt(std::string(word_path)+".EVALUATION.json");
    receipt<<(direct_periodic_eval?evaluation_event_receipt:evaluation_receipt).dump(2)<<"\n";
   }
   if(event_evaluation){
    const auto&e=plan.at("evaluation_schedule");const auto values=r.evaluation_observations?r.evaluation_observations->read_completed():std::vector<uint32_t>{};
    need(values.size()==e.at("events").size()*evaluation_ports.size(),"incomplete evaluation event scalar ledger");
    ExclusiveWords file((std::string(word_path)+".EVALUATION_WORDS.bin").c_str());J observations=J::array();uint64_t offset=0;
    for(size_t event=0;event<e.at("events").size();++event){const auto&source=e.at("events").at(event);J batches=J::array();
     for(size_t frame=0;frame<evaluation_ports.size();++frame){
      const auto found=std::find(evaluation_site_frames.begin(),evaluation_site_frames.end(),frame);
      need(found!=evaluation_site_frames.end(),"evaluation frame has no source observation site");
      const auto&site=e.at("sites").at(size_t(found-evaluation_site_frames.begin()));
      const auto&op=plan.at("blocks").at(site.at("block").get<std::string>()).at(site.at("completion_index").get<size_t>());
      const auto spec=compact::spec(op.at("readbacks").at(0));
      std::vector<std::byte>raw(spec.bytes);std::memcpy(raw.data(),&values.at(event*evaluation_ports.size()+frame),spec.bytes);
      need(modular_loss_scalar_finite_001(raw.data(),raw.size(),spec.item,spec.type),"nonfinite evaluation event loss");
      file.append(raw);batches.push_back(J{{"frame",source.at("frames").at(frame).at("frame")},{"offset",offset},
       {"bytes",spec.bytes},{"itemsize",spec.item},{"data_type_enum",spec.type},
       {"supervised_tokens",source.at("frames").at(frame).at("supervised_tokens")},{"finite",true}});offset+=spec.bytes;
     }
     observations.push_back(J{{"event_id",event},{"after_local_updates",source.at("after_local_updates")},
      {"absolute_optimizer_step",source.at("absolute_optimizer_step")},{"absolute_micro_step",source.at("absolute_micro_step")},
      {"reason",source.at("reason")},{"batches",batches}});
    }file.durable();
    evaluation_event_receipt=J{{"contract","NATIVE_ORDERED_READ_ONLY_EVALUATION_EVENTS_V2"},{"events",observations},
     {"additional_optimizer_updates",0},{"additional_training_RNG_updates",0},{"private_counter_and_padding_exact",true},
     {"all_observed_after_real_terminal_CQ_completion",true},{"same_ready_publication_as_training",true},
     {"finite_prestaged_inputs",true},{"ongoing_streaming_acceptance",false}};
    std::ofstream receipt(std::string(word_path)+".EVALUATION.json");receipt<<evaluation_event_receipt.dump(2)<<"\n";
   }
   if(r.first_gradient_snapshot_io){
    J lanes=J::array();const auto&policy=plan.at("public_first_gradient_audit");
    for(size_t index=0;index<first_gradient_bindings.size();++index){const auto&lane=first_gradient_bindings.at(index).lane;
     need(bool(r.first_gradient_sources.at(index)),"first gradient retained source is absent before completed export");
     auto*raw=r.first_gradient_snapshots.at(index)->get_reference_buffer();
     need(raw->size()==lane.bytes&&raw->aligned_size_per_bank()*actual_banks==lane.bytes,"first gradient full physical snapshot changed");
     const std::string suffix=".FIRST_GRADIENT.lane_"+std::to_string(index)+".bin";
     ExclusiveWords saved((std::string(word_path)+suffix).c_str());native_first_gradient::WordCounts counts;
     const uint64_t group=actual_banks*lane.page_bytes,chunk=(8*1024*1024/group)*group;
     need(chunk>0&&lane.bytes%group==0,"first gradient bounded export requires complete actual bank groups");
     for(uint64_t at=0;at<lane.bytes;){const uint64_t count=std::min<uint64_t>(chunk,lane.bytes-at);
      auto view=tt::tt_metal::Buffer::create(raw->device(),uint64_t(raw->address())+at/actual_banks,count,lane.page_bytes,tt::tt_metal::BufferType::DRAM);
      need(view->aligned_size_per_bank()==count/actual_banks,"first gradient bounded view escapes its physical bank span");
      std::vector<std::byte>words(count);tt::tt_metal::detail::ReadFromBuffer(*view,reinterpret_cast<uint8_t*>(words.data()));
      saved.append(words);counts.add(words,lane.itemsize);at+=count;
     }saved.durable();
     lanes.push_back(J{{"lane",index},{"source_label",lane.label},{"dtype",lane.dtype},{"shape",lane.shape},{"parameter_names",lane.parameter_names},
      {"bytes",lane.bytes},{"itemsize",lane.itemsize},{"physical_page_bytes",lane.page_bytes},{"layout",lane.itemsize==4?"TILE32_FACE16_FP32_WORDS":"TILE32_FACE16_BF16_WORDS"},
      {"file",std::filesystem::path(word_path).filename().string()+suffix},{"physical_word_counts",counts.document()},
      {"all_physical_words_finite",counts.nonfinite==0},{"any_magnitude_nonzero_word",counts.nonzero>0},
      {"observed_current_Native_first_update_before_clipping",true},{"observed_after_real_terminal_CQ_completion",true}});
    }
    J receipt={{"contract","NATIVE_FIRST_PRECLIP_PHYSICAL_GRADIENT_WORDS_V1"},{"policy",policy},{"lanes",lanes},
     {"source_preparation_probe_words_NOT_current_Native_observation",true},{"no_HOST_interstep_numerical_coordination_added",true},
     {"additional_device_snapshot_bytes",policy.at("extra_snapshot_DRAM_bytes")},{"actual_control_owner_bytes",r.first_gradient_control_bytes},
     {"additional_total_diagnostic_DRAM_bytes",policy.at("additional_total_diagnostic_DRAM_bytes")},
     {"all_diagnostic_owners_allocated_before_workspace_sizing",true},{"full_physical_word_export",true},{"all_snapshot_words_prelaunch_poisoned",true}};
    ExclusiveWords saved((std::string(word_path)+".FIRST_GRADIENTS.json").c_str());const auto text=receipt.dump(2)+"\n";
    std::vector<std::byte>bytes(text.size());std::memcpy(bytes.data(),text.data(),text.size());saved.append(bytes);saved.durable();
    auto parent=std::filesystem::path(word_path).parent_path();if(parent.empty())parent=".";
    const int directory=open(parent.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);need(directory>=0,"first gradient audit directory open failed");
    const int durable=fsync(directory);close(directory);need(durable==0,"first gradient audit directory fsync failed");
   }
   auto device_phase_envelopes=r.phase_clock->read_after_terminal_completion();
   if(optimizer_windows){
    for(auto&row:device_phase_envelopes.at("steps"))if(row.contains("phases")){
     const uint64_t step=row.at("step");need(step>=1&&step<=steps,"phase report update index");
     auto&phases=row.at("phases");need(phases.size()==6,"Source phase envelope count changed");
     const auto&names=source_phase_names.at(program_steps.at(body_index(step-1)).block);
     for(size_t index=0;index<4;++index)phases[index+1]["name"]=names[index];
    }
    device_phase_envelopes["phase_attribution"]="SOURCE_REGIONS_WITH_ORDERED_MICROBATCHES;NOT_EXCLUSIVE_COMPUTE";
   }

   if(input_ring){device_phase_envelopes["HOST_input_IO_boundaries"]=input_window_launches;device_phase_envelopes["input_IO_and_upload_time_is_outside_device_markers"]=true;device_phase_envelopes["whole_invocation_wall_time_includes_input_IO"]=true;}
   if(hybrid_regions){
    device_phase_envelopes["HOST_phase_synchronizations_or_reads_during_execution"]=actual_HOST_region_completions;
    device_phase_envelopes["HOST_region_gaps_included_in_envelopes"]=true;
   }
   const auto device_module_envelopes=detailed_profiling?r.module_device_clock->read_after_terminal_completion():
    J{{"status",public_training?"NO_DETAILED_PROFILE_KERNELS_OR_LEDGER_IN_ORDINARY_TRAINING":"DETAILED_MODULE_CLOCKS_SUPPRESSED;OWNERS_AND_ALLOCATIONS_RETAINED"}};
   const auto loss_ledger=input_ring?ring_loss_words:epoch_io->read_ledger();
   const auto micro_loss_ledger=optimizer_windows?r.loss_observations->read_completed():std::vector<uint32_t>();
   if(progress.enabled()){
    if(!input_ring)for(uint32_t epoch=0;epoch<steps;++epoch){const auto&timing=device_phase_envelopes.at("steps").at(epoch);
     const double milliseconds=timing.contains("milliseconds")?timing.at("milliseconds").get<double>():timing.at("step_marker_envelope_ms").get<double>();
     progress.completed(uint64_t(epoch)+1,progress_loss_words(epoch,loss_ledger,micro_loss_ledger),milliseconds,0,steps,false,optimizer_windows);
    }
    progress.durable();
   }
   {
    std::ofstream receipt(std::string(word_path)+".INPUT_TARGET_LIFETIME.json");
    receipt<<J{{"unused_input_diagnostic_target_retained",retain_input_diagnostic_target},
      {"actual_input_copy_or_boundary_enqueued",false},
      {"control_mode",plan.value("experimental_input_boundary_mode",std::string("copy"))},
      {"original_training_graph_unchanged",true},
      {"retention_only_causal_control",true},{"clean_performance",false}}.dump(2)<<"\n";
   }
   if(retain_input_diagnostic_target){
    auto* raw=r.diagnostic_input_snapshot->get_reference_buffer();std::vector<std::byte> observed(raw->size());
    tt::tt_metal::detail::ReadFromBuffer(*raw,reinterpret_cast<uint8_t*>(observed.data()));
    ExclusiveWords file((std::string(word_path)+".INPUT_SNAPSHOT.bin").c_str());file.append(observed);file.durable();
    need(observed.size()==r.diagnostic_input_expected.size(),"input snapshot byte extent changed");uint64_t mismatch=0,nonfinite=0,poison_pairs=0;
    for(size_t i=0;i<observed.size();i+=2){uint16_t v;std::memcpy(&v,observed.data()+i,2);nonfinite+=((v&0x7f80u)==0x7f80u);if(std::memcmp(observed.data()+i,r.diagnostic_input_expected.data()+i,2))++mismatch;}
    for(size_t i=0;i<observed.size();i+=4){uint32_t v;std::memcpy(&v,observed.data()+i,4);poison_pairs+=(v==0x7fc01234u);}
    std::ofstream report_file(std::string(word_path)+".INPUT_SNAPSHOT.json");report_file<<J{{"source_step",1},{"source_role","token_lookup_rows"},{"bytes",observed.size()},
     {"mismatched_BF16_words",mismatch},{"actual_nonfinite_BF16_words",nonfinite},{"untouched_poison_u32_words",poison_pairs},{"same_original_input_words",mismatch==0},{"control_mode",plan.value("experimental_input_boundary_mode",std::string("copy"))},
     {"actual_input_data_copy_issued",plan.value("experimental_input_boundary_mode",std::string("copy"))=="copy"},
     {"poisoned_target_not_an_input_observation_in_none_or_barrier_mode",plan.value("experimental_input_boundary_mode",std::string("copy"))!="copy"},
     {"source_is_tiled",r.diagnostic_input_tiled},{"page_bytes",raw->page_size()},{"reference","EXISTING_PINNED_INPUT_TAPE;NOT_CURRENT_WARM_OUTPUT"},
     {"device_byte_copy_after_original_gather",true},{"clean_performance",false}}.dump(2)<<"\n";report_file.close();
   }
   {
    auto* raw=r.diagnostic_forward_snapshot->get_reference_buffer();std::vector<std::byte> observed(raw->size());
    tt::tt_metal::detail::ReadFromBuffer(*raw,reinterpret_cast<uint8_t*>(observed.data()));
    ExclusiveWords snapshot_file((std::string(word_path)+".FORWARD_SNAPSHOT.bin").c_str());snapshot_file.append(observed);snapshot_file.durable();
    uint64_t mismatch=0;need(observed.size()==diagnostic_expected_snapshot.size(),"snapshot comparison byte extent");
    for(size_t i=0;i<observed.size();i+=2)if(std::memcmp(observed.data()+i,diagnostic_expected_snapshot.data()+i,2))++mismatch;
    std::ofstream report_file(std::string(word_path)+".FORWARD_SNAPSHOT.json");
    report_file<<J{{"source_step",1},{"source_block","first"},{"end_event_exclusive",end},{"bytes",observed.size()},{"mismatched_saved16_words",mismatch},{"source_itemsize",diagnostic_snapshot_item},
      {"same_original_forward_boundary",mismatch==0},{"source_layout_from_actual_binary_is_tiled",diagnostic_snapshot_is_tiled},{"actual_page_bytes",raw->page_size()},{"reference_layout_conversion_is_word_permutation_only",true},{"device_byte_copy_only",true},{"no_HOST_boundary_during_training",!input_ring},{"no_HOST_boundary_within_each_update",true},{"clean_performance",false}}.dump(2)<<"\n";report_file.close();
   }
   {J debug{{"raw_loss_ledger_words",loss_ledger},{"committed_epochs",epoch_io->read_counter()},
      {"reset_prelude",experiment.value("device_reset_prelude_enabled",true)},{"carry_same",same_physical_carry_ports},
      {"phi_copy_count",phi_transfers.size()},{"reset_descriptors",reset_descriptor_count},
      {"diagnostic_execution_ms",double(end_ns-begin)/1e6},{"command_bytes",trace_command_bytes},
      {"workspace",arena_summary},{"ready_gate",J::parse(tt_prefetch_batch_summary())}};
    std::ofstream dump(std::string(word_path)+".REUSE_DEBUG.json");need(bool(dump),"diagnostic ledger unavailable");dump<<debug.dump(2)<<"\n";need(bool(dump),"diagnostic ledger write failed");}
   need(tt_owned_phase_submissions()==programs_before&&tt_owned_phase_allocation_calls()==alloc_before+paged_command_allocations&&tt_owned_phase_retirement_calls()==free_before+paged_command_retirements,"unplanned HOST numerical coordination or resource mutation during forward");
   if(paged_commands)need(paged_command_loads==actual_HOST_region_launches&&paged_command_allocations==paged_command_retirements&&mesh->get_trace_buffers_size()==0,"command storage generation accounting did not close");
   J checks=J::array();uint64_t compared=0;
   std::ifstream expected_loss;
   if(!public_training){
    const auto loss_file=experiment.at("existing_native_loss_words").get<std::string>();
    expected_loss.open(loss_file,std::ios::binary);need(bool(expected_loss),"existing Native evolving loss authority missing");
   }
   for(size_t i=0;i<steps;++i){
    if(optimizer_windows){
     const auto&step=program_steps.at(body_index(i));const auto&rows=plan.at("body_loss_observations").at(step.block);J items=J::array();uint64_t total=0;
     for(size_t micro=0;micro<rows.size();++micro){const size_t event=rows.at(micro).at("event");const auto&spec=step.code.at(event).reads.at(0);
      need((spec.type==2&&spec.item==2&&spec.bytes==2)||(spec.type==0&&spec.item==4&&spec.bytes==4),"micro-loss observation ABI changed");
      std::vector<std::byte> raw(spec.bytes);const uint32_t bits=micro_loss_ledger.at(i*token_roles.size()+micro);std::memcpy(raw.data(),&bits,spec.bytes);
      need(modular_loss_scalar_finite_001(raw.data(),raw.size(),spec.item,spec.type),"nonfinite microbatch training loss");
      words.append(raw);total+=raw.size();
      items.push_back(J{{"micro",micro},{"event",event},{"bytes",spec.bytes},{"itemsize",spec.item},{"data_type_enum",spec.type},{"finite",true}});
     }
     checks.push_back(J{{"scope","ORDERED_SOURCE_MICROBATCH_LOSS_WORDS"},{"step",i+1},{"bytes",total},{"finite",true},{"microbatch_observations",items},{"signed_words_exact",nullptr}});
     continue;
    }
    const auto& spec=program_steps.at(body_index(i)).code.back().reads.at(0);
    need((spec.type==2&&spec.item==2&&spec.bytes==2)||(spec.type==0&&spec.item==4&&spec.bytes==4),"qualified BF16/FP32 source scalar ledger ABI");std::vector<std::byte> actual_loss(spec.bytes);
    const uint32_t loss_bits=loss_ledger.at(i);std::memcpy(actual_loss.data(),&loss_bits,spec.bytes);
    need(modular_loss_scalar_finite_001(actual_loss.data(),actual_loss.size(),spec.item,spec.type),"nonfinite evolving loss");
    if(!public_training){
     std::vector<std::byte> expected(actual_loss.size());expected_loss.read(reinterpret_cast<char*>(expected.data()),expected.size());need(size_t(expected_loss.gcount())==expected.size(),"Native evolving loss authority extent");
     compare(actual_loss,expected.data(),expected.size());compared+=actual_loss.size();
    }
    words.append(actual_loss);
    checks.push_back(J{{"scope","EVOLVING_TRAINING_LOSS_ONLY"},{"step",i+1},{"bytes",actual_loss.size()},{"finite",true},{"signed_words_exact",public_training?J(nullptr):J(true)}});
   }
   if(!public_training)need(expected_loss.peek()==std::ifstream::traits_type::eof(),"Native loss authority has unexpected epochs");
   J state_samples=J::array();uint64_t changed_sample_words=0;
   for(size_t index=0;index<final_state_before_launch.size();++index){
    const auto& before=final_state_before_launch[index];const auto label=before.label;auto after=sample_state(label);
    need(before.address==after.address&&before.bytes==after.bytes&&before.groups==after.groups,"final physical owner changed during device-only execution");
    uint64_t changed=0;for(size_t i=0;i<before.words.size();i+=2)if(std::memcmp(before.words.data()+i,after.words.data()+i,2))++changed;
    changed_sample_words+=changed;words.append(before.words);words.append(after.words);
    state_samples.push_back(J{{"label",label},{"before_launch_kind",final_state_before_kind[index]},{"future_owner_within_reserved_workspace",final_state_before_kind[index]=="POISONED_UNEXECUTED_FUTURE_OUTPUT"},{"actual_arena_bytes",before.bytes},{"physical_base_per_bank",before.address},
     {"page_bytes",before.page},{"sampled_bank_groups",before.groups},{"sample_bytes_each_generation",before.words.size()},
     {"initial_samples_unchanged_until_launch",true},{"updated_sample_16bit_words",changed},{"scope","RAW_MUTATION_SANITY;NOT_FULL_PARAMETER_OR_ADAMW_ACCURACY"}});
    if(!typed_terminal_lanes.empty()){
     const auto&lane=typed_terminal_lanes.at(index);need(lane.label==label,"typed physical sample lane owner differs");
     state_samples.back()["lane"]=lane.lane;state_samples.back()["tensor_key"]=lane.tensor_key;
     state_samples.back()["dtype"]=lane.dtype;
     state_samples.back()["terminal_layout_sha256"]=plan.at("public_typed_optimizer_terminal_owners").at("terminal_layout_sha256");
    }
   }
   if(!public_training)need(changed_sample_words>0,"complete graph did not change any sampled physical optimizer state word");
   for(size_t i=0;i<foreign.size();++i){std::vector<uint32_t> actual(8192);tt::tt_metal::detail::ReadFromBuffer(*foreign[i]->get_reference_buffer(),reinterpret_cast<uint8_t*>(actual.data()));
    need(actual==foreign_words[i],"unrelated holder corrupted during complete forward");}
   if(private_L1_foreign){
    std::vector<uint32_t> observed(private_L1_foreign_words.size());
    tt::tt_metal::detail::ReadFromBuffer(*private_L1_foreign->get_reference_buffer(),reinterpret_cast<uint8_t*>(observed.data()));
    need(observed==private_L1_foreign_words,"foreign L1 holder corrupted across complete autonomous training");
    if(zero_guard_receipt){
     tt_owned_phase_small_L1_verify();
     const auto actual=J::parse(tt_owned_phase_workspace_L1_summary());
     need(actual.at("full_private_guard_words_preserved_after_execution")==true&&
       actual.at("actual_CB_program_checks").get<uint64_t>()>0&&actual.at("actual_CB_intervals_checked").get<uint64_t>()>0,
       "small L1 guard requires real CB validation and terminal full private-word equality");
     private_L1_plan["actual_small_guard_execution_checks"]=actual;
    }
   }
   if(plan.contains("experimental_terminal_state_reference")||plan.contains("experimental_terminal_state_references")){
    const bool multiple=plan.contains("experimental_terminal_state_references");
    need(!(multiple&&plan.contains("experimental_terminal_state_reference")),"ambiguous terminal reference contracts");
    const J terminal_specs=multiple?plan.at("experimental_terminal_state_references"):J::array({plan.at("experimental_terminal_state_reference")});
    need(terminal_specs.is_array()&&!terminal_specs.empty()&&terminal_specs.size()<=32,"bounded nonempty terminal reference list");
    std::set<uint64_t> terminal_labels;
    for(const auto&spec:terminal_specs){
    need(terminal_labels.insert(spec.at("state_label").get<uint64_t>()).second,"duplicate terminal owner reference");
    need(steps==24&&spec.at("steps")==steps,"terminal state reference step contract");
    const uint64_t label=spec.at("state_label");auto value=r.cells.at(slot.at(label));
    need(value&&value->device,"terminal physical optimizer owner missing");
    auto*raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));
    const auto shape=getTensorShape(value->tensor);
    need(shape.size()==2&&shape.at(1)==32&&shape.at(0)%256==0,"terminal packed tile geometry");
    need(getTensorDataType(value->tensor)==tt::target::DataType::BFloat16&&raw&&raw->page_size()==2048
      &&raw->buffer_type()==tt::tt_metal::BufferType::DRAM&&raw->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
      "terminal physical state layout differs from the explicit reference ABI");
    const uint64_t bytes=uint64_t(shape.at(0))*shape.at(1)*2;
    need(spec.at("shape")==shape&&spec.at("bytes")==bytes&&raw->size()==bytes
      &&raw->aligned_size_per_bank()*actual_banks==bytes,"terminal full physical extent or padding differs");
    need(spec.at("reference_layout")=="ROW_MAJOR_BF16_WORDS"&&spec.at("actual_layout")=="TILE32_BF16_WORDS",
      "terminal reference layout contract");
    std::ifstream reference(spec.at("words").at("path").get<std::string>(),std::ios::binary);
    need(bool(reference),"terminal reference file missing");reference.seekg(spec.at("offset").get<uint64_t>());
    const std::string terminal_suffix=multiple?(".STATE_"+std::to_string(label)):std::string();
    ExclusiveWords saved((std::string(word_path)+terminal_suffix+".FULL_PACKED_STATE.bin").c_str());
    uint64_t mismatches=0,first_mismatch=~uint64_t(0),observed=0;
    constexpr uint64_t chunk_bytes=8*1024*1024;
    while(observed<bytes){
     const uint64_t extent=std::min<uint64_t>(chunk_bytes,bytes-observed);
     need(extent%(actual_banks*2048)==0&&observed%(actual_banks*2048)==0,"terminal chunk bank phase");
     std::vector<uint16_t> logical(extent/2),actual(extent/2);
     reference.read(reinterpret_cast<char*>(logical.data()),extent);need(uint64_t(reference.gcount())==extent,"terminal reference truncated");
     auto expected=tilize_nfaces<uint16_t>(logical,uint32_t(extent/64),32);
     auto view=tt::tt_metal::Buffer::create(raw->device(),uint64_t(raw->address())+observed/actual_banks,
       extent,2048,tt::tt_metal::BufferType::DRAM);
     tt::tt_metal::detail::ReadFromBuffer(*view,reinterpret_cast<uint8_t*>(actual.data()));
     std::vector<std::byte> actual_bytes(extent);std::memcpy(actual_bytes.data(),actual.data(),extent);saved.append(actual_bytes);
     need(expected.size()==actual.size(),"terminal expected physical extent changed");
     for(uint64_t j=0;j<actual.size();++j)if(actual[j]!=expected[j]){
      ++mismatches;if(first_mismatch==~uint64_t(0))first_mismatch=observed/2+j;
     }
     observed+=extent;
    }
    saved.durable();
    std::ofstream receipt(std::string(word_path)+terminal_suffix+".FULL_PACKED_STATE.json");
    receipt<<J{{"steps",steps},{"state_label",label},{"shape",shape},{"bytes",bytes},
      {"all_physical_words_including_internal_rank_padding_compared",true},
      {"physical_page_bytes",raw->page_size()},{"actual_base_per_bank",raw->address()},
      {"mismatched_signed16_words",mismatches},{"first_mismatch_word",first_mismatch==~uint64_t(0)?J(nullptr):J(first_mismatch)},
      {"reference",spec},{"reference_conversion","WORD_ONLY_32X32_FACE_PERMUTATION;NO_FLOAT_ARITHMETIC"},
      {"observation_after_real_terminal_CQ_completion",true},{"training_critical_path_unchanged",true},
      {"no_per_step_gradient_or_FULL_lifecycle_acceptance",true}}.dump(2)<<"\n";receipt.close();
    need(observed==bytes&&mismatches==0,"terminal full physical optimizer state differs from saved qualified Native24");
    }
   }
   J terminal_export=nullptr,terminal_exports=nullptr;
   if(public_training&&!typed_terminal_lanes.empty()){
    // The original terminal CQ and epoch guards above have genuinely completed.
    // All original lane owners remain retained until every physical word is read.
    const auto&authority=plan.at("public_typed_optimizer_terminal_owners");
    J exported=J::array();
    for(const auto&lane:typed_terminal_lanes){
     const auto suffix=".TERMINAL_STATE.lane_"+std::to_string(lane.lane)+".bin";
     exported.push_back(export_typed_lane(lane,r.cells.at(slot.at(lane.label)),suffix,steps,true));
    }
    // Publish a complete receipt only after every original precision lane is
    // durably exported. Partial files never confer a completed checkpoint.
    terminal_exports=J{{"contract","COMPLETE_SOURCE_TYPED_OPTIMIZER_LANES_V1"},
      {"source_identity",authority.at("source_identity")},{"terminal_layout_sha256",authority.at("terminal_layout_sha256")},
      {"observed_after_real_terminal_CQ_completion",true},{"lanes",exported},{"independent_numerical_acceptance",false}};
    ExclusiveWords receipt((std::string(word_path)+".TERMINAL_STATES.json").c_str());
    const auto text=terminal_exports.dump(2)+"\n";std::vector<std::byte>payload(text.size());
    std::memcpy(payload.data(),text.data(),text.size());receipt.append(payload);receipt.durable();
   }
   if(public_training&&typed_terminal_lanes.empty()){
    const auto terminal_labels=experiment.at("final_optimizer_state_cells").get<std::vector<uint64_t>>();
    need(terminal_labels.size()==1,"public packed optimizer has one complete terminal owner");
    const auto label=terminal_labels.at(0);auto value=r.cells.at(slot.at(label));
    need(value&&value->device,"public terminal optimizer owner missing");
    auto*raw=step_tensor_buffer(step_ttnn_tensor(value->tensor));const auto shape=getTensorShape(value->tensor);
    const auto state_type=getTensorDataType(value->tensor);
    need(state_type==tt::target::DataType::BFloat16||state_type==tt::target::DataType::Float32,
      "public terminal optimizer has an unrepresented source precision");
    const bool fp32_state=state_type==tt::target::DataType::Float32;
    const uint64_t itemsize=fp32_state?4:2,page_bytes=itemsize*1024;
    const uint32_t data_type_enum=fp32_state?0:2;
    // Legacy BF16 plans retain their ABI. FP32 requires an explicit source seal;
    // neither capacity nor the observed allocation may choose parameter precision.
    need(!fp32_state||plan.contains("source_optimizer_state_contract"),
      "FP32 terminal state requires its original source precision contract");
    if(plan.contains("source_optimizer_state_contract")){
     const auto&typed=plan.at("source_optimizer_state_contract");
     need(typed.at("dtype")== (fp32_state?"torch.float32":"torch.bfloat16")&&
       typed.at("itemsize")==itemsize&&typed.at("data_type_enum")==data_type_enum&&
       typed.at("tile_page_bytes")==page_bytes&&
       typed.at("descriptor_type")== (fp32_state?"Float32":"BFloat16")&&
       typed.at("source_layout").contains("path")&&typed.at("source_layout").contains("sha256"),
       "terminal state precision differs from the sealed source layout");
    }
    need(shape.size()==2&&shape.at(0)>0&&shape.at(1)==32&&shape.at(0)%32==0&&
      raw&&raw->page_size()==page_bytes&&
      raw->buffer_type()==tt::tt_metal::BufferType::DRAM&&raw->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
      "public terminal optimizer physical ABI differs");
    const uint64_t extent=uint64_t(shape.at(0))*shape.at(1)*itemsize;
    require_public_state_extent(raw,extent,page_bytes);
    ExclusiveWords saved((std::string(word_path)+".TERMINAL_STATE.bin").c_str());
    constexpr uint64_t chunk_bytes=8*1024*1024;
    for(uint64_t offset=0;offset<extent;){
     const uint64_t count=std::min<uint64_t>(chunk_bytes,extent-offset);
     require_public_state_chunk(raw,extent,page_bytes,offset,count);
     auto view=tt::tt_metal::Buffer::create(raw->device(),uint64_t(raw->address())+offset/actual_banks,
       count,page_bytes,tt::tt_metal::BufferType::DRAM);
     std::vector<std::byte> observed(count);
     tt::tt_metal::detail::ReadFromBuffer(*view,reinterpret_cast<uint8_t*>(observed.data()));
     for(size_t at=0;at<observed.size();at+=itemsize){
      if(fp32_state){uint32_t word;std::memcpy(&word,observed.data()+at,4);
       need((word&0x7f800000u)!=0x7f800000u,"nonfinite FP32 physical parameter or AdamW moment");}
      else{uint16_t word;std::memcpy(&word,observed.data()+at,2);
       need((word&0x7f80u)!=0x7f80u,"nonfinite public physical parameter or AdamW moment");}
     }
     saved.append(observed);offset+=count;
    }
    saved.durable();
    terminal_export=J{{"contract",fp32_state?"COMPLETE_TILED_FP32_OPTIMIZER_STATE_V1":"COMPLETE_TILED_BF16_OPTIMIZER_STATE_V1"},{"state_label",label},
      {"steps",steps},{"shape",shape},{"bytes",extent},{"physical_page_bytes",raw->page_size()},
      {"layout",fp32_state?"TILE32_FACE16_FP32_WORDS":"TILE32_FACE16_BF16_WORDS"},
      {"itemsize",itemsize},{"data_type_enum",data_type_enum},{"all_physical_words_finite",true},
      {"includes_internal_rank_parameter_and_moment_padding",true},
      {"observed_after_real_terminal_CQ_completion",true},{"independent_numerical_acceptance",false}};
    ExclusiveWords receipt((std::string(word_path)+".TERMINAL_STATE.json").c_str());
    const auto text=terminal_export.dump(2)+"\n";std::vector<std::byte> payload(text.size());
    std::memcpy(payload.data(),text.data(),text.size());receipt.append(payload);receipt.durable();
   }
   for(const auto& region:closed_region_traces)mesh->release_mesh_trace(region);trace_released=true;foreign.clear();private_L1_foreign.reset();words.durable();
   const auto elapsed=double(end_ns-begin)/1e6;const auto prefix_tiles=prestaged_prefix_tiles.size(),conversions=prestaged_conversions.size();
   J ordinal_clock_observations=J::array();
   if(absolute_ordinal_clock)for(const auto&[key,owner]:ordinal_micro_counters){
    uint64_t last=UINT64_MAX;
    for(uint64_t epoch=0;epoch<steps;++epoch)if(epoch_blocks.at(epoch)==key.first)last=epoch;
    std::vector<uint32_t>observed(8192);
    tt::tt_metal::detail::ReadFromBuffer(*owner->get_reference_buffer(),reinterpret_cast<uint8_t*>(observed.data()));
    if(last!=UINT64_MAX&&observed[0]!=actual_ordinal_microsteps.at(last).at(key.second))
     throw std::runtime_error("terminal original ordinal microclock differs from actual window prefix: "+
      J{{"block",key.first},{"microbatch_index",key.second},{"last_epoch",last},
        {"observed",observed[0]},{"expected",actual_ordinal_microsteps.at(last).at(key.second)},
        {"address",owner->address()}}.dump());
    need(std::all_of(observed.begin()+1,observed.end(),[](uint32_t word){return word==0;}),"ordinal private counter padding changed");
    ordinal_clock_observations.push_back(J{{"block",key.first},{"microbatch_index",key.second},{"physical_counter_address",owner->address()},
     {"observed_absolute_microstep",observed[0]},{"executed_in_this_invocation",last!=UINT64_MAX},{"padding_unchanged",true}});
   }
   r.source_ordinal_modules.clear();r.source_probability_modules.clear();
   r.source_ordinal_micro_modules.clear();r.source_probability_micro_modules.clear();source_ordinal_generated_targets.clear();
   prestaged_prefix_tiles.clear();prestaged_conversions.clear();prestaged_creators.clear();initial_cells.clear();recorded_step_losses.clear();prestaged_counter_inputs.clear();prestaged_decay_inputs.clear();
   J ring_memory=nullptr;if(input_ring){uint64_t bytes=0;for(const auto&input:ring_input_owners)bytes+=input.physical.per_bank*8;ring_memory=J{{"private_input_source_physical_bytes",bytes},{"token_id_physical_bytes",frozen_lookup?r.device_lookup->input_token_physical_bytes():uint64_t(0)},{"epoch_table_counter_loss_and_shared_input_control_physical_bytes",epoch_io->control_owner_bytes()},{"scope","ACTUAL_RESERVED_INPUT_OWNERS;NOT_WHOLE_TRAINING_PEAK"}};}
   if(input_ring){need(!r.input_transport->in_flight_or_unretired(),"terminal ring input source owner still live");r.input_transport.reset();ring_packings.clear();ring_input_owners.clear();}
   const auto device_lookup_weight_bytes=frozen_lookup?r.device_lookup->matrix_bytes:uint64_t(0);
   const J finite_lookup_storage=r.device_lookup
    ?r.device_lookup->specification().value("finite_public_lookup_storage",J(nullptr)):J(nullptr);
   r.module_device_clock.reset();r.phase_clock.reset();r.loss_observations.reset();retained_micro_loss_owners.clear();r.geometry_gathers.clear();r.window_gathers.clear();r.device_gather.reset();r.device_lookup.reset();r.lookup_warm_counter.reset();
   r.evaluation_scratch.clear();
   recurrent_entry_pins.clear();recurrent_entry_values.clear();post_body_cells.clear();reset_ports.clear();epoch_reset_targets9369.clear();r.bounded_phi_transport.reset();r.phase_epoch.reset();r.recurrent_phi_temporary_owners.clear(); // after true terminal completion and trace release
   r.first_gradient_transfers.clear();r.first_gradient_snapshot_io.reset();r.first_gradient_sources.clear();r.first_gradient_snapshots.clear();
   r.diagnostic_snapshot_transfers.clear();r.diagnostic_snapshot_io.reset();r.diagnostic_forward_snapshot.reset();
   r.diagnostic_input_transfers.clear();r.diagnostic_input_expected.clear();r.diagnostic_input_snapshot.reset();
#ifdef TT_FINETUNE_BIND_RECORDING
   recording_placement.finish();
#endif
   passive_allocator_roles.retire();owner.reset();need(!scope_owners_quarantined,"forward failed to drain before owner destruction");
   uint64_t actual_scalar_module_calls=0,actual_source_body_reuses=0;std::set<std::string>observed_epoch_bodies;
   for(uint64_t epoch=0;epoch<steps;++epoch){const auto&selected=program_steps.at(body_index(epoch));
    actual_scalar_module_calls+=selected.scalar?1:0;if(!observed_epoch_bodies.insert(selected.block).second)++actual_source_body_reuses;
   }
   const uint64_t direct_initial_macros=direct_initial_eval?terminal_frames_per_event:0;
   const uint64_t actual_heldout_macros=direct_periodic_eval?
    terminal_frames_per_event*compiled_evaluation_updates.size()-direct_initial_macros:evaluation_steps.size();
   uint64_t actual_evolving_module_calls=0,actual_evolving_source_events=0;
   for(uint64_t epoch=0;epoch<steps;++epoch){const auto&code=program_steps.at(body_index(epoch)).code;
    actual_evolving_source_events+=code.size();actual_evolving_module_calls+=std::count_if(code.begin(),code.end(),[](const auto&op){return op.kind==Kind::Submit;});}
   report=J{{"passive_allocator_observation",observer_result(true)},{"status",public_training?"PUBLIC_PREPARED_NATIVE_TRAINING_COMPLETE;INTEGRATION_CANDIDATE":hybrid_regions?"BOUNDED_RESIDENT_REGIONS_EVOLVING_TRAINING_LOSS_AND_STATE_SANITY_PASS;EXPERIMENTAL":"RAW_TOKEN_DEVICE_LOOKUP_AND_EVOLVING_TRAINING_ONE_READY_LOSS_AND_STATE_SANITY_PASS;EXPERIMENTAL"},
     {"committed_training_progress",J{{"enabled",progress.enabled()},{"emitted_events",progress.emitted()},
      {"path",progress_enabled?progress_spec.at("path"):J(nullptr)},
      {"publication_scope",input_ring?"AFTER_EXISTING_COMPLETED_INPUT_WINDOWS":"AFTER_EXISTING_TERMINAL_CQ_COMPLETION_ONLY"},
      {"additional_device_reads_synchronizations_or_numerical_submissions",0},
      {"within_window_live_per_step_polling",false},{"events_are_not_checkpoint_acceptance",true}}},
     {"public_training_contract_selected",public_training},{"initial_state_exports",initial_state_exports},{"terminal_state_export",terminal_export},{"terminal_state_exports",terminal_exports},
     {"source_scopes_compiled_to_device_templates",native_scope_template},
     {"source_scope_actual_independent_prepared_Binary_instances",native_scope_private_instances},
     {"source_scope_HOST_recurrent_execution",false},
     {"device_schedule",selected_device_schedule},{"bounded_Resident_regions",hybrid_regions},
     {"actual_region_command_bytes",actual_region_command_bytes},
     {"HOST_region_launches",actual_HOST_region_launches},{"HOST_region_completions",actual_HOST_region_completions},
     {"no_HOST_numerical_submissions_inside_each_region",true},
    {"device_phase_envelopes",device_phase_envelopes},{"device_module_envelopes",device_module_envelopes},
    {"normalized_owned_execution",normalized_owned||direct_normalized_owned},{"normalized_input_dtype_checks",normalization_dtype_checks},{"RMS_replica_actual_public_target_disjoint_checks",rms_target_disjoint_checks11889},
    {"packed_optimizer_actual_disjoint_intervals",packed_address_checks},
    {"prelaunch_generated_lookup_source_layout_words_exact_bytes",warm_lookup_compared_bytes},{"HOST_embedding_lookup_during_initialization_or_execution",public_training&&frozen_lookup},
    {"HOST_embedding_lookup_scope",source_evolving_input?"NONE;ORIGINAL_DEVICE_MODULE_READS_EVOLVING_PACKED_PARAMETER_AUTHORITY":public_training?"ONE_FIRST_FRAME_WORD_COPY_DURING_PREPARATION_ONLY;NONE_ON_TRAINING_CRITICAL_PATH":"EXTERNAL_PREPARED_AUTHORITY_ONLY"},
    {"actual_provider_token_tape_bound",public_training&&frozen_lookup},{"historical_token_tape_used_for_training",!public_training&&frozen_lookup},{"source_evolving_module_input",source_evolving_input},{"HOST_embedding_payload_frames_ignored",ignored_HOST_embedding_frames},
    {"device_source_ordinal_RNG",J{{"enabled",!source_ordinal_roles.empty()},{"source_sites",source_ordinal_roles.size()},{"mixed_FP32_and_Int32_source_contract",source_ordinal_plan.value("contract",std::string())=="SOURCE_MIXED_ORDINAL_DEVICE_WORDS_V1"},{"prelaunch_warm_calls_completed_before_output_poison",source_ordinal_prelaunch_warm_calls},{"captured_body_build_calls",source_ordinal_HOST_build_calls},{"device_generation_epochs",source_ordinal_roles.empty()?0:steps},{"physical_targets",source_ordinal_target_records},{"poisoned_before_launch_bytes",source_ordinal_poisoned_bytes},{"no_prestaged_per_epoch_device_mask_reset_sources",true},{"MT_seed_threshold_gain_and_FP32_words_contract_preserved",true},{"ongoing_input_streaming_and_RNG_checkpoint_acceptance",false},{"absolute_actual_microbatch_clock",absolute_ordinal_clock},{"declared_terminal_microstep",absolute_ordinal_clock?J(ordinal_terminal_microstep):J(nullptr)},{"terminal_physical_microclock_observations",ordinal_clock_observations}}},{"device_frozen_gather_executions_inside_training_program",frozen_lookup?expected_input_lookups-(terminal_evaluation?terminal_frames_per_event:evaluation_steps.size()):uint64_t(0)},{"device_frozen_gather_executions_inside_terminal_evaluation",frozen_lookup&&!direct_periodic_eval?evaluation_steps.size():uint64_t(0)},{"device_frozen_gather_executions_inside_periodic_evaluation",frozen_lookup&&direct_periodic_eval?actual_heldout_macros:uint64_t(0)},{"device_gather_HOST_build_invocations_including_warm_control",generated_lookup_HOST_build_calls},
    {"actual_frozen_embedding_weight_bytes",device_lookup_weight_bytes},{"shared_source_exact_frozen_lookup",shared_frozen_lookup_status12762},{"generated_embedding_ports",generated_lookup_ports},{"all_generated_embedding_storage_poisoned_before_launch_bytes",generated_lookup_poison_bytes},
    {"actual_input_origin",source_evolving_input?"ORIGINAL_TYPED_INPUT_IDS_AND_DEVICE_MODULE_USING_PACKED_TRAINABLE_STATE":"NORMALIZED_INTEGER_TOKENS_AND_PINNED_FROZEN_BF16_CHECKPOINT;HOST_EMBEDDING_PAYLOAD_NOT_READ"},
    {"physical_carry_ports_reusing_identical_storage",same_physical_carry_ports},{"physical_phi_byte_transfers",phi_transfers.size()},{"ordered_phi_transfer_epochs",phi_epochs},
    {"recurrent_phi_temporary_owners",phi_temporary_count},{"recurrent_phi_temporary_reserved_bytes",phi_temporary_bytes},{"recurrent_phi_temporaries_owned_until_true_terminal_completion",true},
    {"physical_phi_dependency_schedule",phi_dependency_observation},
    {"phi_snapshot_preallocation",J{{"enabled",experiment.value("preallocate_persistent_state_phi_snapshots",false)},
      {"actual_reserved_owner_count",preallocated_phi_pool.size()},{"actual_reserved_bytes",preallocated_phi_bytes},
      {"used_preallocated_owners",std::count(preallocated_phi_claimed.begin(),preallocated_phi_claimed.end(),true)},
      {"additional_unplanned_owners",phi_temporary_count-preallocated_phi_pool.size()},
      {"all_preallocated_owners_created_before_workspace_and_trace",true},{"safety_reserve_unchanged",true}}},
    {"immutable_reset_and_dynamic_input_descriptors",reset_descriptor_count},{"numerical_command_bodies",closed_region_traces.size()},{"reused_cycle_executions",actual_source_body_reuses},{"nonbootstrap_updates",steps-1},
    {"native_queue_macros_staged_BEFORE_ready",input_ring?ready_batches.back().at("native_macros_staged_before_ready").get<uint64_t>():hybrid_regions?uint64_t(1):(split_clean_timing?uint64_t(20):steps+actual_heldout_macros+direct_initial_macros+prefix_evaluation_steps.size())},{"total_numerical_macros_across_all_benchmark_batches",input_ring?input_window_macros:hybrid_regions?actual_HOST_region_launches:steps+actual_heldout_macros+direct_initial_macros+prefix_evaluation_steps.size()},{"training_update_macros",steps},{"initial_evaluation_macros",prefix_evaluation_steps.size()+direct_initial_macros},{"terminal_evaluation_macros",direct_periodic_eval?0:actual_heldout_macros},{"periodic_evaluation_macros",direct_periodic_eval?actual_heldout_macros:0},{"ready_batches",ready_batches},{"device_epoch_counter_after_execution",steps},{"ready_gate",J::parse(tt_prefetch_batch_summary())},{"ready_gate_scope",input_ring?"FINAL_BOUNDED_INPUT_WINDOW;NOT_ENTIRE_INVOCATION":hybrid_regions?"FINAL_BOUNDED_REGION_ONLY":"FINAL_AUTONOMOUS_BATCH"},
    {"two_captured_bodies_independent_of_epoch_count",program_steps.size()==2},{"source_body_schedule",epoch_blocks},{"source_numerical_bodies",program_steps.size()},{"actual_evolving_numerical_module_invocations",actual_evolving_module_calls},
    {"scope","NO_GENERAL_RNG_OR_FULL_STATE_ACCURACY_ACCEPTANCE;NO_CLEAN_PERFORMANCE_SPEEDUP_CLAIM"},
    {"forward_events",forward.size()},{"source_training_events",actual_evolving_source_events},{"distinct_body_source_events",total_source_events},{"original_numerical_module_calls",expected_step_modules},
    {"physical_optimizer_samples",state_samples},{"changed_sample_16bit_words",changed_sample_words},{"command_buffer_bytes",trace_command_bytes},{"pre_reserved_unused_command_hole_bytes",command_reserved},
    {"compile_load_only_programs_prepared",tt_owned_phase_prepared_programs()},{"numerical_programs_executed_during_preparation",0},
    {"unexecuted_global_consteval_tensor_outputs_quarantined_and_discarded",true},{"prepared_Binary_and_ProgramDescCache_identity_preserved",true},{"preparation_cache_quarantine",nlohmann::json::parse(tt_owned_phase_preparation_cache_summary())},{"ordered_MAY_READ_WRITE_hoisting",true},
    {"positive_observer_submissions_before_launch",programs_before},{"prior4187_forward_boundary_words_exact",public_training?J(nullptr):J(true)},
    {"HOST_launches",input_ring&&!paged_commands?input_window_launches:hybrid_regions?actual_HOST_region_launches:(checkpoint_io?checkpoint_batches:(split_clean_timing?2:1))},{"matched_HOST_wall4plus20_timing",clean_wall_timing},{"HOST_hardware_workload_submissions_during_execution",actual_HOST_region_launches},{"HOST_allocations_or_retirements_during_execution",paged_command_allocations+paged_command_retirements},
    {"command_storage_policy",paged_commands?"HOST_STAGED_SINGLE_REGION_COMMANDS":"retained"},
    {"total_serialized_command_bytes",paged_command_serialized_bytes},{"peak_physical_command_bytes",paged_command_peak_bytes},
    {"HOST_command_loads_between_completed_regions",paged_command_loads},{"HOST_command_upload_bytes",paged_command_load_bytes},
    {"HOST_command_allocations_between_regions",paged_command_allocations},{"HOST_command_retirements_between_regions",paged_command_retirements},
    {"HOST_numerical_tensor_allocations_or_retirements_during_execution",0},
    {"all_numerical_tensor_roots_retained_until_terminal_completion",true},
    {"terminal_CQ_completions",input_ring&&!paged_commands?input_window_launches:hybrid_regions?actual_HOST_region_completions:(checkpoint_io?checkpoint_batches:(split_clean_timing?2:1))},{"actual_complete_program_diagnostic_ms_NOT_clean_performance",elapsed},
    {"checkpoint_IO_boundaries",checkpoint_receipts},{"checkpoint_IO_included_in_diagnostic_wall_time",checkpoint_io},
    {"HOST_checkpoint_IO_callbacks",checkpoint_receipts.size()},{"autonomy_scope",input_ring?(paged_commands?"EXISTING_PLANNED_RESIDENT_REGIONS_WITH_COMMAND_AND_INPUT_IO_BOUNDARIES":"DEVICE_OWNED_BETWEEN_EXPLICIT_INPUT_AND_CHECKPOINT_IO_BOUNDARIES"):checkpoint_io?"BETWEEN_EXPLICIT_CHECKPOINT_IO_BOUNDARIES":"ORIGINAL_SCHEDULE"},
    {"finite_public_frozen_lookup_storage",finite_lookup_storage},
    {"mean_ms_per_training_step_NOT_clean_benchmark",(terminal_evaluation||event_evaluation)?J(nullptr):J(elapsed/steps)},
    {"direct_preparation_monotonic_ns",preparation_clocks},
    {"input_layout_descriptor_decodes",input_descriptor_decodes},
    {"direct_first_training_batch",direct_placement&&!hybrid_regions&&!input_ring&&first_batch_completed_ns?
       J{{"before_ready_publication",begin},{"after_CQ_completion",first_batch_completed_ns},
         {"updates",split_clean_timing?uint64_t(4):steps}}:J(nullptr)},
    {"direct_finite_publication_monotonic_ns",direct_placement&&!hybrid_regions&&!input_ring&&!split_clean_timing?
       J{{"before_ready_publication",begin},{"after_terminal_CQ_completion",end_ns}}:J(nullptr)},
    {"terminal_evaluation",evaluation_receipt},{"evaluation_events",evaluation_event_receipt},{"job_wall_includes_terminal_evaluation",terminal_evaluation||event_evaluation},
    {"prelaunch_native_prefix_input_tiles",prefix_tiles},{"prelaunch_other_HOST_conversions",conversions},{"physical_workspace",arena_summary},
    {"private_L1_workspace",private_L1_plan},{"private_L1_allocation_receipts",private_L1_receipts},
    {"private_L1_poisoned_before_launch_bytes",private_L1_poisoned},
    {"foreign_L1_holder_preserved",private_L1_plan.at("enabled")},
    {"absolute_allocator_views_outside_execution_window",allocation_views},{"allocator_view_scope","SDK_ALLOCATOR_RESIDENT_RESERVATIONS;NOT_PREPARATION_PEAK_OR_KERNEL_LOCAL_L1_CB_OCCUPANCY"},
    {"all_used_workspace_poisoned_BEFORE_launch_bytes",poisoned},{"boundary_checks",checks},{"compared_bytes",compared},
    {"all48_foreign_holders_preserved",true},{"device_closed",true},{"model_training_steps",steps},{"disjoint_epoch_compact_reset_target_reuse",epoch_reset_reuse9369},{ "compact_streamed_identity_resets",J{{"enabled",compact_streamed_resets},{"selected_owners",compact_reset_owners},{"original_logical_bytes_per_epoch",compact_original_bytes_per_epoch},{"tag_tape_physical_bytes",compact_tag_tape?compact_tag_tape->size():0},{"source_generation_unchanged",true}}},{"dynamic_source_prefix_initialization",J{{"enabled",dynamic_source_prefix12620||mixed_prefix},{"tiny_input_columns",prefix_cols12620},{"source_serials_generated_by_original_generator",true},{"finite_prepared_epoch_tape_NOT_unrestricted_streaming",!input_ring},{"finite_invocation_bounded_input_windows",input_ring}}},{"prelaunch_source_full_padding_writes",source_full_padding_writes},{"prelaunch_source_full_padding_bytes",source_full_padding_bytes},{"source_full_padding_writes_during_capture_or_execution",0},{"actual_input_frames_staged_before_launch",input_ring?input_storage_epochs:provider_calls},{"input_window_transport",J{{"enabled",input_ring},{"window_slots",input_ring_slots},{"physical_owners",ring_memory},{"launches",input_window_launches},{"receipts",input_window_receipts},{"device_owned_between_explicit_input_IO",input_ring&&!paged_commands},{"existing_planned_command_IO_between_regions",input_ring&&paged_commands},{"unrestricted_streaming",false},{"HOST_numerical_dispatch_during_device_windows",0}}},{"native_scalar_modules_inside_device_program",actual_scalar_module_calls},{"complete_original_forward_loss_backward_remat_clipping_AdamW_graph_executed",true},
    {"whole_backward_included",true},{"complete_step_one_launch",!hybrid_regions},
    {"multistep_autonomy",!hybrid_regions&&!checkpoint_io&&(!input_ring||input_window_launches==1)},
    {"multistep_autonomy_between_checkpoint_IO_boundaries",!hybrid_regions&&checkpoint_io&&(!input_ring||input_window_launches==1)},
    {"multistep_autonomy_between_explicit_input_IO_boundaries",input_ring&&!hybrid_regions},
    {"HOST_input_IO_windows",input_ring?input_window_launches:uint64_t(0)},
    {"HOST_input_IO_callbacks",input_ring&&input_window_launches?input_window_launches-1:uint64_t(0)},
    {"whole_invocation_device_owned_without_HOST_IO",!hybrid_regions&&!checkpoint_io&&(!input_ring||input_window_launches==1)},
    {"HOST_hardware_workload_submission_scope","NUMERICAL_COMMAND_REGIONS;INPUT_READY_PUBLICATIONS_AND_CHECKPOINT_IO_REPORTED_SEPARATELY"},
    {"source_simultaneous_phi_and_completion_keep_sets_preserved",true},
    {"no_interstep_HOST_decisions",!hybrid_regions&&!split_clean_timing&&!checkpoint_io&&(!input_ring||input_window_launches==1)},
    {"no_interstep_HOST_decisions_within_input_windows",input_ring&&!hybrid_regions},{"no_interstep_HOST_decisions_within_measured20",!hybrid_regions&&split_clean_timing},{"full_numerical_and_memory_acceptance",false},
    {"unchanged_production_Trace_Replay",false},{"isolated_Metal_Trace_EXEC_BUF_transport",true}}.dump();return 0;
  }
  for(uint64_t step=1;step<=steps;++step){
   if(step==first_observed_step3004){compile_before=source_compile_snapshot();cache_before=cache_object_snapshot();}
   start=ns();ModularHostFrame238 frame{};need(provider(step,context,&frame)==0,"HOST provider failed before new step submission");++provider_calls;
   modular_host_238::validate(frame,expected_ports.data(),expected_ports.size(),expected_frame_bytes);
   need(frame.abi_version==2&&frame.port_count==ports.size(),"HOST frame ABI count");
   for(size_t i=0;i<ports.size();++i){auto &p=frame.ports[i];auto &s=ports[i];const size_t len=strnlen(p.role,sizeof(p.role));
    need(len<sizeof(p.role)&&std::string(p.role,len)==s.role&&p.data&&p.bytes==s.bytes&&p.itemsize==s.item&&p.data_type_enum==s.type,"HOST frame role/precision");
    need(p.rank==s.shape.size()&&p.rank==s.stride.size()&&p.rank<=8,"HOST rank");
    for(size_t d=0;d<p.rank;++d)need(p.shape[d]==s.shape[d]&&p.stride[d]==s.stride[d],"HOST actual physical geometry");
   }
   for(size_t i=0;i<ports.size();++i){auto b=bytes(ports[i].bytes,step);std::memcpy(b->data.data(),frame.ports[i].data,b->data.size());frame_backings[i]=std::move(b);}
   if(!variants){
    if(step>=2){scalars_for(step);bind(step==2?first_phi:steady_phi);}
    execute(step==1?first:body,step==1?"first":"body",step,step==1?first_completion:body_completion,step==1?&first_keep:&body_keep);
   }else if(step==1){execute(first,"first",step,first_completion,&first_keep);}
   else{
    const auto &selected=scheduled(step);
    if(selected.dynamic_scalar)scalars_for(step);
    const uint64_t first_cycle_step=startup.size()+2;
    const bool first_occurrence=step<first_cycle_step+cycle.size();
    bind(first_occurrence?selected.enter:selected.repeat);
    execute(selected.code,selected.name,step,selected.completion,&selected.keep);
   }
   for(auto &b:frame_backings)need(!b,"unconsumed HOST frame role");
   if(step==steps&&step>=first_observed_step3004){compile_after=source_compile_snapshot();cache_after=cache_object_snapshot();}
  }
  if(variants){
   const auto &schedule=plan.at("variant_schedule");
   if(steps==startup.size()+1)bind(bindings(schedule.at("startup_final_bindings")));
   else bind(bindings(schedule.at("cycle").at((steps-startup.size()-2)%cycle.size()).at("final_bindings")));
  }else bind(steps==1?first_final:final_phi);
  if(!omit_terminal_download3004)execute(tail,"finalization",steps,std::numeric_limits<size_t>::max(),nullptr);
  need(completed==steps&&provider_calls==steps&&deferred.size()==expected_bytes,"incomplete compact execution");
  if(steps>=first_observed_step3004&&!omit_terminal_download3004){need(compile_before.at("source_files_compiled")==compile_after.at("source_files_compiled"),"warm Metal compilation");need(cache_before==cache_after,"warm cache metadata changed");}
  phase="compact_final_allocator_view";allocated(device);words.append(deferred);words.durable();
  const uint64_t host_peak=stats->peak,dynamic_peak=stats->dynamic_peak,epochs_peak=stats->max_live_epochs;
  phase="close_compact_with_all_owners_live";passive_allocator_roles.retire();r.close();owner.reset();
  need(stats->current==0&&stats->dynamic==0,"external HOST backing survived closed run");
  J module_clock_rows518=J::array();for(auto &v:module_clocks518)module_clock_rows518.push_back({{"begin_monotonic_ns",v.begin},{"end_monotonic_ns",v.end},{"event",v.index},{"binary_id",v.binary},{"program",v.program},{"kind",v.kind},{"step",v.step}});
  report=J{{"passive_allocator_observation",observer_result(true)},{"status","COMPACT_RUNTIME_SELECTED_TRAINING_COMPLETE_PENDING_INDEPENDENT_REVIEW"},{"numerical_images_modified",plan.at("numerical_images_modified")},{"experimental_attention_output_rows",plan.value("experimental_attention_output_rows",false)},
   {"native_prefix_initialization_submits",device_prefix_submits3080},
   {"native_prefix_logical_source_bytes_NOT_measured_bus_bytes",device_prefix_logical_source_bytes3080},
   {"steps",steps},{"completed_steps",completed},{"provider_calls",provider_calls},{"qualification_only_terminal_downloads_omitted",omit_terminal_download3004},{"final_optimizer_state_NOT_audited",omit_terminal_download3004},{"all_training_instructions_and_completion_retirement_preserved",true},
   {"owner_completion_retirement_samples",owner_samples1680},
   {"additional_owner_CQ_readback_bytes",128*owner_samples1680.size()},
   {"private_owner_anchor_upload_bytes",128},{"private_anchor_never_used_as_training_input",true},
   {"owner_retirement_math_modules_and_step_commit_unchanged",true},
   {"module_invocations",modules},{"layout_adapter_invocations",adapters},{"HOST_creator_invocations",creators},
   {"native_counter_submits",scalar_submits},{"records",records},{"step_windows",timings},{"retirement_samples",retirements},{ "last_two_steps_module_API_clocks",module_clock_rows518},{"module_API_clocks_are_inclusive_HOST_calls_not_exclusive_DEVICE_compute",true},
   {"saved_words",saved_words},{"saved_bytes",words.bytes},{"physical_device_fds",J::parse(fds)},
   {"registered_cell_slots",slot.size()},{"maximum_live_cells",max_cells},{"runtime_expanded_instruction_vector",false},
   {"HOST_payload_peak_bytes",host_peak},{"dynamic_HOST_payload_peak_bytes",dynamic_peak},{"dynamic_HOST_max_live_epochs",epochs_peak},
   {"HOST_payload_bytes_after_close",stats->current},{"HOST_payload_scope","CXX_OWNED_INPUT_PAYLOAD_CAPACITY;NOT_PROCESS_RSS_OR_METRICS"},
   {"all_nonworkspace_CPU_source_segments_are_original_HOST_creators",true},{"compiler_workspace_initializers_explicitly_distinct",true},{"captured_DEVICE_tensor_words_used_as_inputs",false},
   {"all_frames_consumed_without_captured_fallback",true},{"counter_pending_owners_published_before_validation",true},
   {"normalized_owned_execution",normalized_owned||direct_normalized_owned},{"normalized_input_dtype_checks",normalization_dtype_checks},{"RMS_replica_actual_public_target_disjoint_checks",rms_target_disjoint_checks11889},
    {"packed_optimizer_actual_disjoint_intervals",packed_address_checks},
   {"all_submit_inputs_MAY_READ_WRITE",true},{"no_physical_alias_or_readonly_credit",true},{"no_new_device_readback_or_wait",true},
   {"device_closed",true},{"trace_replay",false},{"diagnostic_allocator_snapshots",diagnostic},{"absolute_allocator_views",allocation_views},
   {"Metal_source_compile_before",compile_before},{"Metal_source_compile_after",compile_after},
   {"zero_steady_Metal_source_compilation",steps>=first_observed_step3004?J(compile_before.at("source_files_compiled")==compile_after.at("source_files_compiled")):J(nullptr)},
   {"active_cache_objects_before",cache_before},{"active_cache_objects_after",cache_after},
   {"no_measured_cache_object_changes",steps>=first_observed_step3004?J(cache_before==cache_after):J(nullptr)},
   {"not_public_FULL_lifecycle_or_AOT",true},{"clean_performance_acceptance",false},
   {"explicit_variant_schedule",variants},{"startup_variants",startup.size()},{"periodic_variants",cycle.size()},
   {"variant_retention",conservative_owned?"ORIGINAL_CONSERVATIVE_ALL_DEFINED_CELLS;NO_EARLY_REUSE":variants?"FIXED_POINT_WRAPPER_RETIREMENT_AT_EXISTING_BLOCKING_CQ0_LOSS;PHYSICAL_FIT_REQUIRES_AUDIT":"QUALIFIED_LEGACY_FIXED_POINT"}}.dump();return 0;
 }catch(PreparedAllocationObservation &observation){
  const bool closed=!scope_owners_quarantined;
  observation.observed.update(J{{"status",closed?"PRELAUNCH_ALLOCATION_OBSERVED":"FAILED"},
   {"device_closed",closed},{"device_close_failure_owners_quarantined",!closed},
   {"passive_allocator_observation",observer_result(closed)}});
#ifdef TT_FINETUNE_SDK_PREFLIGHT
  observation.observed["status"]=closed?"MOCK_RECORDING_ONLY":"FAILED";
#endif
  report=observation.observed.dump();return closed?0:1;
 }catch(const RecordedCommandScopeDeclined &decision){report=J{{"passive_allocator_observation",observer_result(false)},
  {"status","PRE_EXECUTION_COMMAND_DECLINED"},{"phase",phase},{"error",decision.what()},
  {"command_admission",decision.observation},
  {"device_closed",!scope_owners_quarantined},{"device_close_failure_owners_quarantined",scope_owners_quarantined}}.dump();
  std::cerr<<report<<"\n";return 1;
 }catch(const WorkspaceScopeDeclined &decision){report=J{{"passive_allocator_observation",observer_result(false)},
  {"status","PRE_EXECUTION_WORKSPACE_DECLINED"},{"phase",phase},{"error",decision.what()},
  {"workspace_admission",decision.observation},
  {"device_closed",!scope_owners_quarantined},{"device_close_failure_owners_quarantined",scope_owners_quarantined},
  {"preparation_cache_quarantine",nlohmann::json::parse(tt_owned_phase_preparation_cache_summary())}}.dump();
  std::cerr<<report<<"\n";return 1;
 }catch(const std::exception &e){
  J result={{"passive_allocator_observation",observer_result(false)},{"status","FAILED"},{"phase",phase},{"error",e.what()},
   {"device_close_failure_owners_quarantined",scope_owners_quarantined},{"preparation_cache_quarantine",J::parse(tt_owned_phase_preparation_cache_summary())}};
  if(failed_stock_metadata_walk&&!scope_owners_quarantined)
   result["compile_load_failure"]={{"contract","ORIGINAL_STOCK_METADATA_PREPARATION_BOUNDARY_V1"},
    {"phase",phase},{"genuine_CQ_drain",true},{"numerical_submissions",0}};
  report=result.dump();std::cerr<<report<<"\n";return 1;}
 catch(...){report=J{{"status","FAILED"},{"error","nonstandard compact exception"},{"passive_allocator_observation",observer_result(false)}}.dump();return 2;}
}

// The pinned SDK seals its HOST descriptor and ends high-water tracking
// before calling this exported storage function. Keep the stock path for
// every fitting or unrepresented request.
namespace tt::tt_metal::trace_dispatch {
std::size_t compute_interleaved_trace_buf_page_size(uint32_t,uint32_t);
}
namespace tt::tt_metal::distributed {
void MeshTrace::populate_mesh_buffer(MeshCommandQueue& queue,std::shared_ptr<MeshTraceBuffer>& buffer,
 DeviceAddr alloc_high_water,DeviceAddr free_high_water){
 using Populate=void(*)(MeshCommandQueue&,std::shared_ptr<MeshTraceBuffer>&,DeviceAddr,DeviceAddr);
 static const auto original=reinterpret_cast<Populate>(dlsym(RTLD_NEXT,
  "_ZN2tt8tt_metal11distributed9MeshTrace20populate_mesh_bufferERNS1_16MeshCommandQueueERSt10shared_ptrINS1_15MeshTraceBufferEEmm"));
 if(!original)throw std::runtime_error("Original SDK command storage owner is unavailable");
 auto* observed=compact::command_seal_observation;
 if(observed&&queue.device()==observed->device&&buffer.get()==observed->owner&&
    buffer->desc&&!buffer->mesh_buffer){
  const uint64_t unpadded=buffer->desc->total_trace_size;
  const auto pools=tt::tt_metal::detail::GetMemoryView(observed->device,BufferType::DRAM);
  const auto& allocator=observed->device->allocator();
  if(unpadded&&unpadded<=UINT32_MAX&&pools.num_banks==observed->banks&&
     pools.num_banks==allocator->get_num_banks(BufferType::DRAM)&&
     pools.largest_contiguous_bytes_free_per_bank<=pools.total_bytes_free_per_bank){
   const auto page=trace_dispatch::compute_interleaved_trace_buf_page_size(unpadded,pools.num_banks);
   const auto alignment=allocator->get_alignment(BufferType::DRAM);
   if(page&&alignment&&page<=UINT32_MAX){
    const uint64_t padded=(unpadded+page-1)/page*page;
    const uint64_t per_bank=tt::tt_metal::detail::calculate_bank_size_spread(padded,page,pools.num_banks,alignment);
    const uint64_t retained = observed->device->get_trace_buffers_size();
    const bool counter_overflow = padded > UINT32_MAX-retained;
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
    {
#else
    if(counter_overflow||per_bank>pools.largest_contiguous_bytes_free_per_bank){
#endif
     observed->decline=compact::J{{"banks",pools.num_banks},{"pool","DRAM"},
      {"unpadded_bytes",unpadded},{"page_bytes",page},{"padded_bytes",padded},
      {"alignment_bytes",alignment},{"required_per_bank",per_bank},
      {"free_per_bank",pools.total_bytes_free_per_bank},
      {"largest_free_per_bank",pools.largest_contiguous_bytes_free_per_bank}};
     if(counter_overflow)observed->decline["sdk_retained_command_limit_bytes"]=UINT32_MAX;
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
     observed->decline["deferred_storage"]=true;
#endif
     return;
    }
   }
  }
 }
 // The SDK page selector and retained-byte counter both take uint32_t.
 // Apply this limit to all original recording modes, including paged regions.
 if(buffer->desc&&!buffer->mesh_buffer){
  const uint64_t unpadded=buffer->desc->total_trace_size;
  if(unpadded>UINT32_MAX)throw std::runtime_error("A single recording exceeds the SDK command descriptor width");
  if(unpadded){
   const auto page=trace_dispatch::compute_interleaved_trace_buf_page_size(
    unpadded,queue.device()->allocator()->get_num_banks(BufferType::DRAM));
   const uint64_t padded=page?(unpadded+page-1)/page*page:0;
   if(padded>UINT32_MAX-uint64_t(queue.device()->get_trace_buffers_size()))
    throw std::runtime_error("Recorded commands exceed the SDK trace storage counter");
  }
 }
 original(queue,buffer,alloc_high_water,free_high_water);
}
}  // namespace tt::tt_metal::distributed

extern "C" int tt_modular_run_compact_training_checkpoint_v1(const char*path,uint64_t steps,const char*physical,
 const char*words,uint64_t flags,ModularHostProvider238 provider,void*context,NativeCheckpointIO callback,void*checkpoint_context){
 if(!callback||native_checkpoint_io)return 1;
 native_checkpoint_io=callback;native_checkpoint_context=checkpoint_context;
 const int code=tt_modular_run_compact_training_v2(path,steps,physical,words,flags,provider,context);
 native_checkpoint_io=nullptr;native_checkpoint_context=nullptr;return code;
}

extern "C" const char *tt_modular_HOST_provider_ABI_v2(){
 static const std::string result=nlohmann::json{{"abi_version",2},{"port_size",sizeof(ModularHostPort001)},
  {"frame_size",sizeof(ModularHostFrame238)},{"port_alignment",alignof(ModularHostPort001)},
  {"data_offset",offsetof(ModularHostPort001,data)},{"rank_offset",offsetof(ModularHostPort001,rank)},
  {"shape_offset",offsetof(ModularHostPort001,shape)},{"stride_offset",offsetof(ModularHostPort001,stride)},
  {"frame_ports_offset",offsetof(ModularHostFrame238,ports)},{"descriptor_storage","borrowed_contiguous_array"},
  {"arity","exact_qualified_plan;no_fixed_eight_port_limit"}}.dump();return result.c_str();
}

// Tiny raw-word roundtrip through the candidate arena, not a training gate.
extern "C" int tt_owned_workspace_alignment_probe(const char* physical) {
 using namespace tt::runtime;
 std::unique_ptr<LiveRun,DrainBeforeDestroy> owner(new LiveRun);
 void* workspace=nullptr;
 try {
  configure();phase="workspace_alignment_open";
  need(getNumAvailableDevices()==1,"one leased chip required");
  MeshDeviceOptions options;options.deviceIds={0};options.meshShape=std::vector<uint32_t>{1,1};
  options.numHWCQs=1;options.enableProgramCache=true;options.traceRegionSize=0;
  owner->device=openMeshDevice(options);auto device=*owner->device;
  const auto fds=fd_json(physical);
  auto* mesh=&device.as<tt::tt_metal::distributed::MeshDevice>(DeviceRuntime::TTNN);
  const uint32_t banks=mesh->num_dram_channels();
  need(banks>0,"actual DRAM bank count absent");
  using tt::tt_metal::Buffer;using tt::tt_metal::BufferType;
  auto foreign=Buffer::create(mesh,uint64_t(banks)*4096,4096,BufferType::DRAM);
  std::vector<uint32_t> sentinel(banks*4096/4,0x81234567u),foreign_after(sentinel.size());
  tt::tt_metal::detail::WriteToBuffer(*foreign,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(sentinel.data()),sentinel.size()*4));
  workspace=tt_owned_phase_workspace_open(mesh,banks,32ULL<<20);
  const auto arena_view=nlohmann::json::parse(tt_owned_phase_workspace_summary());const uint64_t arena_base=arena_view.at("physical_segments_base_and_per_bank_bytes").at(0).at(0);
  need(!tt_owned_phase_workspace_overlaps(foreign->address(),foreign->aligned_size_per_bank()),"foreign owner overlaps reserved arena");
  nlohmann::json rows=nlohmann::json::array();
  {
   tt_owned_phase_workspace_routing(1);
   auto lead=Buffer::create(mesh,uint64_t(banks)*4096,4096,BufferType::DRAM);
   for(uint32_t generation=0;generation<2;++generation)for(uint64_t page:{32ULL,96ULL,2048ULL,4096ULL,4861952ULL}){
    phase="workspace_alignment_raw_roundtrip";
    const uint64_t bytes=uint64_t(banks)*2*page;
    auto buffer=Buffer::create(mesh,bytes,page,BufferType::DRAM);
    need((buffer->address()-arena_base)%4096==0&&buffer->address()%buffer->alignment()==0,"required address alignment violated");
    need(tt_owned_phase_workspace_contains(buffer->address(),buffer->aligned_size_per_bank()),"buffer escaped owning physical segment");
    if(page==4861952)need(buffer->address()%page!=0,"probe did not exercise non-page-aligned legal base");
    std::vector<uint32_t> input(bytes/4),output(bytes/4);
    for(size_t i=0;i<input.size();++i)input[i]=(i%5==0)?0x80000000u:(i%7==0)?0x7fc01234u:uint32_t(i*2654435761u)^(generation*0x91e10da5u);
    tt::tt_metal::detail::WriteToBuffer(*buffer,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(input.data()),bytes));
    tt::tt_metal::detail::ReadFromBuffer(*buffer,reinterpret_cast<uint8_t*>(output.data()));
    need(input==output,"raw signed-zero/NaN/payload words changed");
    rows.push_back(nlohmann::json{{"generation",generation},{"page_bytes",page},{"logical_bytes",bytes},
     {"actual_base_per_bank",buffer->address()},{"actual_bank_span",buffer->aligned_size_per_bank()},
     {"actual_SDK_address_alignment",buffer->alignment()},{"base_mod_page",buffer->address()%page},{"all_raw_words_exact",true}});
    buffer.reset();
   }
   lead.reset();tt_owned_phase_workspace_routing(0);
  }
  const auto summary=nlohmann::json::parse(tt_owned_phase_workspace_summary());
  need(summary.at("SDK_allocations_routed")==summary.at("SDK_logical_retirements"),"logical arena owner leak");
  tt_owned_phase_workspace_close(workspace);workspace=nullptr;
  tt::tt_metal::detail::ReadFromBuffer(*foreign,reinterpret_cast<uint8_t*>(foreign_after.data()));
  need(sentinel==foreign_after,"foreign owner corrupted");foreign.reset();owner->close();
  report=nlohmann::json{{"status","SDK_ADDRESS_ALIGNED_ARENA_RAW_WORD_COMPONENT_PASS"},{"cases",rows},
   {"physical_device_fds",nlohmann::json::parse(fds)},{"actual_DRAM_banks",banks},{"workspace",summary},
   {"foreign_holder_preserved",true},{"device_closed",owner->closed},{"training_or_full_qualification",false}}.dump();
  return 0;
 }catch(const std::exception& e){
  try{tt_owned_phase_workspace_routing(0);if(workspace)tt_owned_phase_workspace_close(workspace);}catch(...){scope_owners_quarantined=true;}
  try{owner->close();}catch(...){scope_owners_quarantined=true;}
  return fail(e);
 }
}

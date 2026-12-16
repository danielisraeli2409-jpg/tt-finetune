// Explicit experimental allocator bridge; original binaries stay unchanged.
// Full numerical graph qualification is separate from the transport primitive.
#include "owned_workspace_placement12261.hpp"
#include "native_zero_L1_small_guards9005.hpp"
#include "native_allocator_observation.hpp"
#include <tt-metalium/allocator.hpp>
#include <sys/syscall.h>
#include <unistd.h>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/workload_descriptor.hpp>
extern "C" uint8_t phase_binary_status(const void*,size_t)asm("_ZNK2tt8tt_metal11distributed16MeshWorkloadImpl25get_program_binary_statusEm");
extern "C" void phase_binary_commit(void*,size_t,uint8_t)asm("_ZN2tt8tt_metal11distributed16MeshWorkloadImpl25set_program_binary_statusEmNS0_19ProgramBinaryStatusE");
#include <nlohmann/json.hpp>
#include "tt/runtime/detail/ttnn/types/global_tensor_cache.h"
#include <unordered_map>
#include <mutex>
#include <dlfcn.h>
#include <atomic>
#include <tt_stl/span.hpp>
#include <iostream>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
namespace tt::tt_metal::detail {void WriteToBuffer(Buffer&,ttsl::Span<const uint8_t>);void ReadFromBuffer(Buffer&,uint8_t*);}
using tt::tt_metal::Buffer;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshWorkload;
using experimental_device_phase::OwnedWorkspaceArena;
namespace {
OwnedWorkspaceArena* arena=nullptr;std::unique_ptr<OwnedWorkspaceArena> L1_arena;uint32_t private_L1_banks=0;
std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> small_L1_guard;
Buffer* small_L1_foreign=nullptr;
uint64_t small_L1_end=0,small_L1_preparation_requests=0,small_L1_CB_checks=0,small_L1_CB_buffers=0,small_L1_CB_peak_end=0;
bool small_L1_guard_verified_after_execution=false;
std::map<Buffer*,uint64_t> preparation_L1_live;uint64_t preparation_L1_bytes=0,preparation_L1_peak=0,preparation_L1_max_request=0,preparation_L1_requests=0;
MeshDevice* current_mesh=nullptr;
bool prepare_only=false;std::atomic<uint64_t> prepared_programs{0};
std::atomic<bool> automatic_matmul_config_prepared_before_workspace{false};
bool routing=false,metadata_DRAM_routing=false;std::atomic<bool> executing{false};std::atomic<uint64_t> submissions{0},allocations{0},retirements{0};
thread_local bool loading_SDK_kernel_binaries=false;
thread_local bool creating_SDK_reshape_cache_mapping=false;
thread_local bool certified_literal_cache_call=false;
thread_local bool retaining_real_literal_cache_storage=false;
std::set<std::string> cached_HOST_literal_functions;
thread_local std::span<const uint64_t> stock_metadata_classes;
std::atomic<uint64_t> stock_metadata_allocations{0};
uint64_t separate_SDK_kernel_binary_owners=0,separate_SDK_kernel_binary_bytes=0;
uint64_t separate_SDK_reshape_mapping_owners=0,separate_SDK_reshape_mapping_bytes=0;
std::string summary,preparation_summary;
std::string failed_allocation_snapshot;
MeshDevice* preparation_mesh=nullptr;
// Keys and vector element ABIs come from the exact installed runtime headers.
// No access to the foreign singleton's private object layout is performed.
using PrepCache=std::unordered_map<tt::runtime::CacheKey,std::vector<tt::runtime::Tensor>,tt::runtime::CacheKeyHasher>;
PrepCache preparation_cache;std::mutex preparation_mutex;
std::atomic<uint64_t> private_cache_stores{0},private_cache_hits{0},real_cache_readthrough_hits{0};
uint64_t private_cache_discarded_entries=0,executed_HOST_constants_preserved=0;
std::unordered_map<tt::runtime::CacheKey,std::array<uint64_t,3>,tt::runtime::CacheKeyHasher> preparation_misses;
nlohmann::json HOST_constant_certificates=nlohmann::json::array();
using CacheGet=const std::vector<tt::runtime::Tensor>*(*)(const void*,const tt::runtime::CacheKey&);
using CacheStore=void(*)(void*,tt::runtime::CacheKey,std::vector<tt::runtime::Tensor>&,const std::vector<tt::runtime::Tensor>&);
CacheGet original_cache_get(){static auto f=reinterpret_cast<CacheGet>(dlsym(RTLD_NEXT,"_ZNK2tt7runtime17GlobalTensorCache6getAllERKNS0_8CacheKeyE"));if(!f)throw std::runtime_error("original consteval cache lookup absent");return f;}
CacheStore original_cache_store(){static auto f=reinterpret_cast<CacheStore>(dlsym(RTLD_NEXT,"_ZN2tt7runtime17GlobalTensorCache5storeENS0_8CacheKeyERSt6vectorINS0_6TensorESaIS4_EERKS6_"));if(!f)throw std::runtime_error("original consteval cache store absent");return f;}
void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
}
#include "native_dram_matmul_cb_selection.hpp"

extern "C" bool tt_owned_phase_program_cache_needs_final_L1() {
    return automatic_matmul_config_prepared_before_workspace && (L1_arena || small_L1_guard);
}
extern "C" bool tt_owned_phase_prepared_automatic_matmul() {
    return automatic_matmul_config_prepared_before_workspace;
}

// Passive observation owns only numeric metadata. Construct the SDK public
// Allocator view from the real member-call self, never a retired Buffer device.
namespace {
native_allocator_observation::Ledger allocator_observation;
void allocator_sample(void*self,tt::tt_metal::BufferType pool,const char*edge,uint64_t requested=0,uint64_t token=0)noexcept{
 if(!token||allocator_observation.current_token()!=token)return;
 if(!self){allocator_observation.query_failure(token);return;}
 static thread_local bool sampling=false;if(sampling){allocator_observation.query_failure(token);return;}
 sampling=true;
 try{
  const char*name=nullptr;using T=tt::tt_metal::BufferType;
  switch(pool){case T::DRAM:name="DRAM";break;case T::L1:name="L1";break;case T::L1_SMALL:name="L1_SMALL";break;case T::TRACE:name="TRACE";break;default:break;}
  if(!name)allocator_observation.query_failure(token);else{
   tt::tt_metal::Allocator view(static_cast<tt::tt_metal::AllocatorImpl*>(self));
   const auto stats=view.get_statistics(pool);
   native_allocator_observation::Sample value;
   value.allocator=reinterpret_cast<uintptr_t>(self);value.tid=uint64_t(syscall(SYS_gettid));value.pool=name;
   value.banks=view.get_num_banks(pool);value.bank_extent=view.get_bank_size(pool);
   value.capacity=stats.total_allocatable_size_bytes;value.allocated=stats.total_allocated_bytes;
   value.free=stats.total_free_bytes;value.largest_free=stats.largest_free_block_bytes;
   allocator_observation.sample(value,edge,requested,token);
  }
 }catch(...){allocator_observation.query_failure(token);}
 sampling=false;
}
thread_local std::string allocator_observation_report;
}
extern "C" uint64_t tt_native_allocator_observation_begin(int enabled){return allocator_observation.begin(enabled!=0);}
extern "C" void tt_native_allocator_observation_register(void*self,const char*role,uint64_t token){
 if(!token||allocator_observation.current_token()!=token)return;
 allocator_observation.role(reinterpret_cast<uintptr_t>(self),role,token);
 using T=tt::tt_metal::BufferType;
 // Baseline only universally initialized pools. SMALL/TRACE are sampled at
 // their actual buffer events, never by dereferencing an optional manager.
 for(auto type:{T::DRAM,T::L1})allocator_sample(self,type,"registered_allocator_baseline",0,token);
}
extern "C" void tt_native_allocator_observation_retire_roles(uint64_t token){if(token)allocator_observation.retire_roles(token);}
extern "C" const char*tt_native_allocator_observation_end(uint64_t token,int completed){
 const bool ended=token&&allocator_observation.end(completed!=0,token);
 try{allocator_observation_report=(ended?allocator_observation.report(true,token):nlohmann::json{
  {"contract","NATIVE_PASSIVE_ALLOCATOR_EVENT_OBSERVATION_V1"},{"enabled",true},{"status","OBSERVER_METADATA_FAILURE"},
  {"reason","OBSERVER_SCOPE_NOT_OWNED"},{"actual_device_memory_peak_bytes",nullptr},{"is_exact_whole_invocation_peak",false}}).dump();}
 catch(...){allocator_observation_report="{\"contract\":\"NATIVE_PASSIVE_ALLOCATOR_EVENT_OBSERVATION_V1\",\"enabled\":true,\"status\":\"OBSERVER_METADATA_FAILURE\",\"actual_device_memory_peak_bytes\":null,\"is_exact_whole_invocation_peak\":false}";}
 return allocator_observation_report.c_str();
}
// Quarantine is bounded to a single preparation walk. Real initialized
// entries may be read but are never replaced by unexecuted output tensors.
const std::vector<tt::runtime::Tensor>* tt::runtime::GlobalTensorCache::getAll(const tt::runtime::CacheKey& key) const {
 if(prepare_only){std::lock_guard<std::mutex> lock(preparation_mutex);
  auto found=preparation_cache.find(key);if(found!=preparation_cache.end()){++private_cache_hits;return &found->second;}
  auto* actual=original_cache_get()(this,key);if(actual)++real_cache_readthrough_hits;
  else{
   preparation_misses.insert_or_assign(key,std::array<uint64_t,3>{prepared_programs.load(),private_cache_hits.load(),stock_metadata_allocations.load()});
   if(certified_literal_cache_call&&key.inputVersions.empty()&&cached_HOST_literal_functions.contains(key.funcHash))
    retaining_real_literal_cache_storage=true;
  }
  return actual;
 }return original_cache_get()(this,key);
}
void tt::runtime::GlobalTensorCache::store(tt::runtime::CacheKey key,std::vector<tt::runtime::Tensor>& inputs,const std::vector<tt::runtime::Tensor>& outputs){
 if(prepare_only){std::lock_guard<std::mutex> lock(preparation_mutex);
  auto miss=preparation_misses.find(key);
  // Zero inputs excludes dependence on changing/unexecuted device values.
  // No suppressed program AND no tainted cache read over the whole nested
  // function walk proves this output was actually constructed/uploaded,not a
  // tensor whose numerical program was skipped. Numerical HOST reads remain
  // forbidden. This is a preparation effect certificate,not a model label.
  // A real HOST constant can outlive preparation only if its calculation
  // neither ran on synthetic data nor allocated from the temporary arena.
  const bool real_constant=inputs.empty()&&key.inputVersions.empty()&&miss!=preparation_misses.end()
   &&miss->second[0]==prepared_programs.load()&&miss->second[1]==private_cache_hits.load()
   &&miss->second[2]==stock_metadata_allocations.load();
  if(miss!=preparation_misses.end())preparation_misses.erase(miss);
  if(real_constant){
   HOST_constant_certificates.push_back({{"device_id",key.deviceId},{"function_hash",key.funcHash},
    {"inputs",0},{"suppressed_numerical_programs",0},{"unexecuted_cache_inputs",0},{"output_count",outputs.size()},
    {"scope","ACTUALLY_CONSTRUCTED_HOST_CONSTANT;UPLOAD_COMPLETION_REQUIRED_BEFORE_RECORDING"}});
   original_cache_store()(this,std::move(key),inputs,outputs);++executed_HOST_constants_preserved;return;
  }
  preparation_cache.insert_or_assign(std::move(key),outputs);++private_cache_stores;return;
 }original_cache_store()(this,std::move(key),inputs,outputs);
}
extern "C" const char* tt_owned_phase_workspace_summary();
extern "C" const char* tt_owned_phase_workspace_L1_summary();
namespace tt::target::ttnn {struct LoadCachedOp;}
namespace tt::runtime::ttnn {class ProgramContext;}
using LoadCached=void(const tt::target::ttnn::LoadCachedOp*,tt::runtime::ttnn::ProgramContext&);
#define PHASE_LOAD_CACHED "_ZN2tt7runtime4ttnn10operations5cache3runEPKNS_6target4ttnn12LoadCachedOpERNS1_14ProgramContextE"
extern "C" LoadCached phase_load_cached asm(PHASE_LOAD_CACHED);
extern "C" void phase_load_cached(const tt::target::ttnn::LoadCachedOp* op,
 tt::runtime::ttnn::ProgramContext& context){
 static const auto original=reinterpret_cast<LoadCached*>(dlsym(RTLD_NEXT,PHASE_LOAD_CACHED));
 need(original,"pinned SDK consteval cache handler is unavailable");
 if(!metadata_DRAM_routing||!prepare_only)return original(op,context);
 struct CacheOwnerScope{
  bool previous_call=certified_literal_cache_call,previous_storage=retaining_real_literal_cache_storage;
  CacheOwnerScope(){certified_literal_cache_call=true;retaining_real_literal_cache_storage=false;}
  ~CacheOwnerScope(){certified_literal_cache_call=previous_call;retaining_real_literal_cache_storage=previous_storage;}
 } scope;
 original(op,context);
}
#undef PHASE_LOAD_CACHED
namespace ttnn::prim {
struct ReshapeViewParams;
struct ReshapeViewInputs;
}
using ReshapeDescriptor=tt::tt_metal::WorkloadDescriptor(
 const ttnn::prim::ReshapeViewParams&,const ttnn::prim::ReshapeViewInputs&,
 tt::tt_metal::Tensor&,const tt::tt_metal::distributed::MeshCoordinateRangeSet&);
#define PHASE_RESHAPE_FACTORY "_ZN4ttnn4prim30ReshapeViewTiledProgramFactory26create_workload_descriptorERKNS0_17ReshapeViewParamsERKNS0_17ReshapeViewInputsERN2tt8tt_metal6TensorERKNS9_11distributed22MeshCoordinateRangeSetE"
extern "C" ReshapeDescriptor phase_reshape_descriptor asm(PHASE_RESHAPE_FACTORY);
extern "C" tt::tt_metal::WorkloadDescriptor phase_reshape_descriptor(
 const ttnn::prim::ReshapeViewParams& params,const ttnn::prim::ReshapeViewInputs& inputs,
 tt::tt_metal::Tensor& output,const tt::tt_metal::distributed::MeshCoordinateRangeSet& coords){
 static const auto original=reinterpret_cast<ReshapeDescriptor*>(dlsym(RTLD_NEXT,PHASE_RESHAPE_FACTORY));
 need(original,"pinned SDK tiled reshape workload factory is unavailable");
 if(!metadata_DRAM_routing||!prepare_only)return original(params,inputs,output,coords);
 // The factory uploads the shape mapping and stores its genuine Tensor on
 // WorkloadDescriptor::buffers. That owner survives in the SDK program cache.
 // Input and output tensors are allocated by the caller, outside this scope.
 struct CacheOwnerScope{
  CacheOwnerScope(){need(!creating_SDK_reshape_cache_mapping,"nested reshape cache owner");creating_SDK_reshape_cache_mapping=true;}
  ~CacheOwnerScope(){creating_SDK_reshape_cache_mapping=false;}
 } scope;
 return original(params,inputs,output,coords);
}
#undef PHASE_RESHAPE_FACTORY
extern "C" void phase_load_binaries(void*,tt::tt_metal::distributed::MeshCommandQueue&)
 asm("_ZN2tt8tt_metal11distributed16MeshWorkloadImpl13load_binariesERNS1_16MeshCommandQueueE");
extern "C" void phase_load_binaries(void* workload,tt::tt_metal::distributed::MeshCommandQueue& cq){
 using Loader=void(*)(void*,tt::tt_metal::distributed::MeshCommandQueue&);
 static const auto original=reinterpret_cast<Loader>(dlsym(RTLD_NEXT,
  "_ZN2tt8tt_metal11distributed16MeshWorkloadImpl13load_binariesERNS1_16MeshCommandQueueE"));
 need(original,"original SDK kernel binary loader absent");
 if((!routing&&!metadata_DRAM_routing&&stock_metadata_classes.empty())||!prepare_only){original(workload,cq);return;}
 need(!executing&&!loading_SDK_kernel_binaries,"nested SDK kernel binary load during final-domain metadata preparation");
 struct CodeOwnerScope {
  CodeOwnerScope(){loading_SDK_kernel_binaries=true;}
  ~CodeOwnerScope(){loading_SDK_kernel_binaries=false;}
 } scope;
 original(workload,cq);
}
extern "C" uint64_t phase_allocate(void*,Buffer*)asm("_ZN2tt8tt_metal13AllocatorImpl15allocate_bufferEPNS0_6BufferE");
extern "C" uint64_t phase_allocate(void* self,Buffer* buffer){
 const auto observation_token=allocator_observation.current_token();
 ++allocations;need(!executing,"unplanned allocation in autonomous execution window");
 // The SDK owns its uploaded executable until its MeshWorkload retires.
 // Training workspace is reused and poisoned before launch.
 const bool code_owner=loading_SDK_kernel_binaries;
 const bool mapping_owner=creating_SDK_reshape_cache_mapping&&buffer->buffer_type()==tt::tt_metal::BufferType::DRAM;
 const bool literal_owner=retaining_real_literal_cache_storage&&buffer->buffer_type()==tt::tt_metal::BufferType::DRAM;
 const bool metadata_DRAM_request=metadata_DRAM_routing&&prepare_only&&!code_owner&&!mapping_owner&&!literal_owner&&
    buffer->buffer_type()==tt::tt_metal::BufferType::DRAM&&
    buffer->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED&&
    buffer->device()==current_mesh&&self==current_mesh->allocator_impl().get();
 bool stock_metadata_request=false;
 if(!code_owner&&!stock_metadata_classes.empty()&&prepare_only&&
    buffer->buffer_type()==tt::tt_metal::BufferType::DRAM&&
    buffer->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED){
  for(size_t i=0;i<stock_metadata_classes.size();i+=2){
   if(buffer->page_size()==stock_metadata_classes[i]&&buffer->size()==stock_metadata_classes[i+1]){
    stock_metadata_request=true;
    break;
   }
  }
 }
 if((routing||metadata_DRAM_request||stock_metadata_request)&&!code_owner&&!mapping_owner&&!literal_owner){need(arena,"phase arena absent");
  if(small_L1_guard&&(buffer->buffer_type()==tt::tt_metal::BufferType::L1||buffer->buffer_type()==tt::tt_metal::BufferType::L1_SMALL))
   throw std::runtime_error("ZERO_REQUEST_SMALL_L1_GUARD_REJECTED_UNEXPECTED_SDK_TENSOR_ALLOCATION");
  try{uint64_t address;if(buffer->buffer_type()==tt::tt_metal::BufferType::L1){need(bool(L1_arena),"PRIVATE_L1_WORKSPACE_NOT_PLANNED;actual L1 buffer must never route through DRAM");address=L1_arena->allocate(self,buffer);}else address=arena->allocate(self,buffer);
   if(stock_metadata_request||metadata_DRAM_request)++stock_metadata_allocations;
   allocator_observation.routed(false,observation_token);return address;}
  catch(...){
   // Prelaunch metadata only. Copy before exceptional teardown retires live
   // owners. The original exception and all capacity guards remain unchanged.
   try{
    if(buffer->buffer_type()==tt::tt_metal::BufferType::L1&&L1_arena){
     auto local=nlohmann::json::parse(tt_owned_phase_workspace_L1_summary());
     local["allocation_receipt_columns"]={"kind","block","step","event","binary","cell","generation","address_per_bank","bytes_per_bank","requested_SDK_per_bank","alignment","segment","serial_epoch"};
     local["allocation_receipt_kind"]={{"allocate",0},{"retire",1},{"bind_cell",2}};
     failed_allocation_snapshot=local.dump();
    }else failed_allocation_snapshot=tt_owned_phase_workspace_summary();
   }
   catch(...){failed_allocation_snapshot="{\"status\":\"SNAPSHOT_UNAVAILABLE\"}";}
   throw;
  }
 }
 using F=uint64_t(*)(void*,Buffer*);static auto f=reinterpret_cast<F>(dlsym(RTLD_NEXT,"_ZN2tt8tt_metal13AllocatorImpl15allocate_bufferEPNS0_6BufferE"));
 need(f,"original allocator absent");
 if(code_owner)need(arena&&(routing||metadata_DRAM_routing||!stock_metadata_classes.empty())&&buffer->buffer_type()==tt::tt_metal::BufferType::DRAM,
  "SDK kernel executable must have an independent DRAM owner");
 const bool observe=observation_token!=0;
 if(observe)allocator_sample(self,buffer->buffer_type(),"before_original_allocation",buffer->size(),observation_token);
 uint64_t address;try{address=f(self,buffer);}catch(...){if(observe)allocator_observation.allocation_failed(observation_token);throw;}
 if(code_owner||mapping_owner||literal_owner){
  need(!arena->overlaps(address,buffer->aligned_size_per_bank()),"independent SDK owner overlaps routed workspace");
  if(code_owner){++separate_SDK_kernel_binary_owners;separate_SDK_kernel_binary_bytes+=buffer->size();}
  if(mapping_owner){++separate_SDK_reshape_mapping_owners;separate_SDK_reshape_mapping_bytes+=buffer->size();}
 }
 if(observe)allocator_sample(self,buffer->buffer_type(),"after_original_allocation",buffer->size(),observation_token);
 if(prepare_only&&buffer->buffer_type()==tt::tt_metal::BufferType::L1_SMALL)++small_L1_preparation_requests;
 if(prepare_only&&buffer->buffer_type()==tt::tt_metal::BufferType::L1&&!tt::tt_metal::is_sharded(buffer->buffer_layout())){
  const uint64_t alignment=std::lcm(uint64_t(4096),uint64_t(buffer->alignment()));const auto n=(buffer->aligned_size_per_bank()+alignment-1)/alignment*alignment;
  need(preparation_L1_live.emplace(buffer,n).second,"duplicate preparation L1 allocation");preparation_L1_bytes+=n;preparation_L1_peak=std::max(preparation_L1_peak,preparation_L1_bytes);preparation_L1_max_request=std::max(preparation_L1_max_request,n);++preparation_L1_requests;
 }return address;
}
extern "C" void phase_deallocate(void*,Buffer*)asm("_ZN2tt8tt_metal13AllocatorImpl17deallocate_bufferEPNS0_6BufferE");
extern "C" void phase_deallocate(void* self,Buffer* buffer){
 const auto observation_token=allocator_observation.current_token();
 ++retirements;need(!executing,"buffer retirement before autonomous terminal completion");
 if(arena&&arena->retire(buffer)){allocator_observation.routed(true,observation_token);return;}
 if(L1_arena&&L1_arena->retire(buffer)){allocator_observation.routed(true,observation_token);return;}
 if(auto it=preparation_L1_live.find(buffer);it!=preparation_L1_live.end()){need(preparation_L1_bytes>=it->second,"preparation L1 accounting underflow");preparation_L1_bytes-=it->second;preparation_L1_live.erase(it);}
 using F=void(*)(void*,Buffer*);static auto f=reinterpret_cast<F>(dlsym(RTLD_NEXT,"_ZN2tt8tt_metal13AllocatorImpl17deallocate_bufferEPNS0_6BufferE"));
 need(f,"original deallocator absent");
 // Buffer remains live here. Do not touch it after the original retirement.
 const bool observe=observation_token!=0;const auto pool=observe?buffer->buffer_type():tt::tt_metal::BufferType::DRAM;
 if(observe)allocator_sample(self,pool,"before_original_retirement",buffer->size(),observation_token);
 f(self,buffer);if(observe)allocator_sample(self,pool,"after_original_retirement",0,observation_token);
}
extern "C" void tt_native_resource_workload11563(tt::tt_metal::distributed::MeshWorkload&);
extern "C" void phase_enqueue(void*,MeshWorkload&,bool)asm("_ZN2tt8tt_metal11distributed18FDMeshCommandQueue21enqueue_mesh_workloadERNS1_12MeshWorkloadEb");
extern "C" void phase_enqueue(void* self,MeshWorkload& work,bool blocking){
 using F=void(*)(void*,MeshWorkload&,bool);static auto f=reinterpret_cast<F>(dlsym(RTLD_NEXT,"_ZN2tt8tt_metal11distributed18FDMeshCommandQueue21enqueue_mesh_workloadERNS1_12MeshWorkloadEb"));
 need(!executing,"HOST numerical submission in autonomous execution window");
 tt_native_resource_workload11563(work);
 if(small_L1_guard){
  need(small_L1_foreign,"small L1 foreign owner disappeared before command preparation");
  const auto observed=native_zero_l1_small::validate_workload(work,small_L1_guard->address(),small_L1_foreign->address(),small_L1_end);
  small_L1_CB_checks+=observed.programs;small_L1_CB_buffers+=observed.buffers;
  small_L1_CB_peak_end=std::max(small_L1_CB_peak_end,observed.largest_end);
 }
 if(prepare_only){
  auto* cq=static_cast<tt::tt_metal::distributed::MeshCommandQueue*>(self);
  const auto id=cq->device()->id();const auto status=phase_binary_status(&work.impl(),id);
  need(status==1||status==2,"metadata preparation reached an unloaded numerical program");
  if(status==1){
   // Unlike normal enqueue,we do not execute a program that would commit this
   // state. Prove the actual kernel-code uploads complete before marking2.
   tt::tt_metal::distributed::Finish(*cq);phase_binary_commit(&work.impl(),id,uint8_t(2));
  }
  work.set_last_used_command_queue_for_testing(cq);++prepared_programs;return;
 } // numerical program itself is NOT enqueued
 need(f,"original enqueue absent");f(self,work,blocking);++submissions;
 if(routing&&arena)arena->serial_completion_epoch(submissions.load());if(routing&&L1_arena)L1_arena->serial_completion_epoch(submissions.load());
}
namespace {
struct ForbidUnexecutedReads final:tt::tt_metal::IGraphHooks {
 bool hook_allocate(const Buffer*)override{return false;}
 bool hook_deallocate(Buffer*)override{return false;}
 bool hook_program(tt::tt_metal::Program*)override{return false;}
 bool hook_write_to_device(const Buffer*)override{return false;}
 bool hook_write_to_device(const tt::tt_metal::distributed::MeshBuffer*)override{return false;}
 bool hook_read_from_device(Buffer*)override{throw std::runtime_error("COMPILE_ONLY_PREPARATION_CANNOT_READ_UNEXECUTED_DEVICE_VALUES");}
 bool hook_read_from_device(const tt::tt_metal::distributed::MeshBuffer*)override{throw std::runtime_error("COMPILE_ONLY_PREPARATION_CANNOT_READ_UNEXECUTED_DEVICE_VALUES");}
};
}
extern "C" void tt_owned_phase_prepare_only_on_mesh(int enabled,void* mesh){
 auto& tracker=tt::tt_metal::GraphTracker::instance();
 if(enabled){need(!prepare_only&&!routing&&!metadata_DRAM_routing&&!executing&&!tracker.get_hook(),"nested or competing graph preparation hook");
  need(mesh&&!preparation_mesh&&preparation_cache.empty(),"preparation cache scope or mesh mismatch");
  if(!arena){
   automatic_matmul_config_prepared_before_workspace=false;
   need(preparation_L1_live.empty()&&preparation_L1_bytes==0,"previous preparation still owns L1 allocations");
   preparation_L1_peak=0;preparation_L1_max_request=0;preparation_L1_requests=0;small_L1_preparation_requests=0;
  }
  preparation_mesh=static_cast<MeshDevice*>(mesh);
  need(tracker.add_hook(std::make_shared<ForbidUnexecutedReads>()),"graph read guard installation failed");prepare_only=true;
 }else{need(prepare_only&&mesh==preparation_mesh,"preparation was not active on this mesh");
  // HOST/code uploads must really finish before their backing owners retire.
  tt::tt_metal::distributed::Finish(preparation_mesh->mesh_command_queue(uint8_t(0)));
  prepare_only=false;tracker.clear_hook();
  {std::lock_guard<std::mutex> lock(preparation_mutex);private_cache_discarded_entries+=preparation_cache.size();preparation_cache.clear();preparation_misses.clear();}
  preparation_mesh=nullptr;
 }
}
extern "C" uint64_t tt_owned_phase_prepared_programs(){return prepared_programs.load();}
extern "C" void tt_owned_phase_workspace_size_placement(){
 need(arena&&!routing&&!executing,"original size placement requires a quiescent owned workspace");
 // Original replay_workspace_placement9802 separates the large aligned
 // planes from frequent smaller scratch when intervals interleave.
 arena->set_large_high_placement(4*1024*1024);
}
extern "C" void tt_owned_phase_workspace_metadata_DRAM(int enabled,const char* literal_functions){
 need(arena&&prepare_only&&!routing&&!executing&&stock_metadata_classes.empty()&&
      metadata_DRAM_routing!=bool(enabled),"metadata DRAM routing requires one isolated compile/load walk");
 if(enabled){
  need(literal_functions&&cached_HOST_literal_functions.empty(),"missing independent HOST literal cache scope");
  for(const auto& value:nlohmann::json::parse(literal_functions)){
   const auto key=value.get<std::string>();
   need(key.size()==64&&key.find_first_not_of("0123456789abcdef")==std::string::npos&&
        cached_HOST_literal_functions.insert(key).second,"invalid independent HOST literal cache key");
  }
  tt_owned_phase_workspace_size_placement();
 }else cached_HOST_literal_functions.clear();
 metadata_DRAM_routing=enabled!=0;
}
extern "C" void tt_owned_phase_stock_metadata_classes(const uint64_t* classes,size_t words){
 need(arena&&prepare_only&&!routing&&!metadata_DRAM_routing&&!executing&&bool(classes)==bool(words)&&words%2==0&&
  bool(words)==stock_metadata_classes.empty(),
  "stock metadata allocation class requires one active compile-only module");
 stock_metadata_classes=std::span<const uint64_t>(classes,words);
}
extern "C" void tt_native_resource_tag11563(const char*,uint64_t,uint64_t,uint64_t);
extern "C" void tt_owned_phase_receipt_tag(const char*block,uint64_t step,uint64_t event,uint64_t binary){tt_native_resource_tag11563(block,step,event,binary);if(arena)arena->tag_receipt(block,step,event,binary);if(L1_arena)L1_arena->tag_receipt(block,step,event,binary);}
extern "C" void tt_owned_phase_receipt_cell(uint64_t cell,Buffer* buffer){if(arena&&routing){if(buffer&&buffer->buffer_type()==tt::tt_metal::BufferType::L1){need(bool(L1_arena),"L1 cell has no owned root");L1_arena->bind_receipt(cell,buffer);}else arena->bind_receipt(cell,buffer);}}

extern "C" void* tt_owned_phase_workspace_open(void* mesh,uint32_t banks,uint64_t per_bank_bytes){
 need(!arena&&!routing,"one active owned phase scope");auto before=allocations.load();failed_allocation_snapshot.clear();
 separate_SDK_kernel_binary_owners=0;separate_SDK_kernel_binary_bytes=0;
 separate_SDK_reshape_mapping_owners=0;separate_SDK_reshape_mapping_bytes=0;
 auto value=std::make_unique<OwnedWorkspaceArena>(static_cast<MeshDevice*>(mesh),banks,per_bank_bytes);
 need(allocations.load()>before,"allocator interposition inactive");current_mesh=static_cast<MeshDevice*>(mesh);arena=value.release();return arena;
}
extern "C" void tt_owned_phase_workspace_set_offset_plan(const char* payload){
 need(arena&&!routing&&!executing,"offset plan requires an unstarted owned scope");const auto p=nlohmann::json::parse(payload);
 need(p.at("contract")=="SOURCE_BOUND_FIXED_WORKSPACE_OFFSETS_V1"&&p.at("exact_SDK_free_sequence_retained")==true,"unqualified fixed offset plan");
 std::vector<std::array<uint64_t,5>> rows;
 for(const auto&r:p.at("requests"))rows.push_back({r.at("generation"),r.at("bytes_per_bank"),r.at("alignment"),r.at("segment"),r.at("offset_per_bank")});
 std::vector<uint64_t> capacities;for(const auto&c:p.at("segments_per_bank"))capacities.push_back(c.get<uint64_t>());
 arena->set_offset_plan(std::move(rows),capacities);
}
extern "C" void tt_owned_phase_workspace_finish_metadata(int discard_metadata_offsets){
 need(arena&&!routing&&!metadata_DRAM_routing&&!executing&&!prepare_only&&stock_metadata_classes.empty(),"metadata completion requires a quiescent arena");
 std::cerr<<"METADATA_ONLY_WORKSPACE "<<nlohmann::json{{"DRAM_routed_requests",arena->allocations()},
  {"DRAM_peak_live_bytes",arena->peak_live_global_bytes()},{"DRAM_reserved_bytes",arena->reserved_global_bytes()},
  {"fixed_offset_prefix_requests",arena->offset_plan_size()},{"fixed_offset_matched_requests",arena->offset_plan_checks()},
  {"independent_SDK_code_owners",separate_SDK_kernel_binary_owners},
  {"independent_SDK_code_logical_bytes",separate_SDK_kernel_binary_bytes},
  {"independent_SDK_reshape_mapping_owners",separate_SDK_reshape_mapping_owners},
  {"independent_SDK_reshape_mapping_logical_bytes",separate_SDK_reshape_mapping_bytes}}.dump()<<"\n";
 if(!arena->all_logical_wrappers_retired()){
  const auto live=arena->live_generations();
  nlohmann::json owners=nlohmann::json::array();
  for(const auto& row:arena->receipts())if(row[0]==0&&std::binary_search(live.begin(),live.end(),row[6]))
   owners.push_back(row);
  std::cerr<<"METADATA_DRAM_POST_DRAIN_OWNERS "<<nlohmann::json{
   {"allocation_receipt_blocks",arena->receipt_blocks()},{"remaining_allocations",owners}}.dump()<<"\n";
 }
 arena->finish_metadata_observation(discard_metadata_offsets!=0);
}
extern "C" void tt_owned_phase_workspace_add_segment(uint64_t bytes){need(arena&&!routing&&!executing,"reserve segments before graph construction");arena->add_segment(bytes);}
extern "C" void tt_owned_phase_workspace_release_metadata_DRAM(){
 need(arena&&L1_arena&&!routing&&!metadata_DRAM_routing&&!prepare_only&&!executing&&stock_metadata_classes.empty(),
  "final cache preparation must finish before releasing its temporary DRAM");
 // Only DRAM changes parent generations here. The private L1 parents
 // survive recording, so their journal, generation numbers and high-water
 // marks must cover the final-domain preparation as well as both bodies.
 L1_arena->verify_metadata_drain();
 arena->release_metadata_segments();
}
extern "C" void tt_owned_phase_workspace_close(void* value){
 need(value==arena&&!routing&&!metadata_DRAM_routing&&!executing&&stock_metadata_classes.empty(),"phase ownership teardown mismatch");L1_arena.reset();small_L1_guard.reset();small_L1_foreign=nullptr;small_L1_end=0;private_L1_banks=0;arena=nullptr;current_mesh=nullptr;delete static_cast<OwnedWorkspaceArena*>(value);
}
extern "C" void tt_owned_phase_workspace_routing(int enabled){need(arena,"phase scope not prepared");routing=enabled!=0;}
extern "C" void tt_owned_phase_execution_window(int enabled){need(arena&&!routing,"phase command construction not sealed");executing=enabled!=0;}
extern "C" uint64_t tt_owned_phase_submissions(){return submissions.load();}
extern "C" uint64_t tt_owned_phase_allocation_calls(){return allocations.load();}
extern "C" uint64_t tt_owned_phase_retirement_calls(){return retirements.load();}
extern "C" int tt_owned_phase_workspace_overlaps(uint64_t address,uint64_t per_bank_bytes){
 need(arena,"phase scope absent");return arena->overlaps(address,per_bank_bytes);
}
extern "C" uint64_t tt_owned_phase_workspace_poison(){
 need(arena&&current_mesh&&!routing&&!executing,"poison only while quiescent and sealed");
 auto* physical=current_mesh->get_device(size_t(0),size_t(0));const auto banks=current_mesh->num_dram_channels();
 std::vector<uint32_t> poison(1<<18,0x7fc01234u);uint64_t total=0;
 for(const auto& [base,extent]:arena->used_spans())for(uint64_t offset=0;offset<extent;){
  auto span=std::min<uint64_t>(extent-offset,poison.size()*4/banks);
  auto view=Buffer::create(physical,base+offset,span*banks,4096,tt::tt_metal::BufferType::DRAM);
  tt::tt_metal::detail::WriteToBuffer(*view,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(poison.data()),span*banks));offset+=span;total+=span*banks;
 }return total;
}

extern "C" const char* tt_owned_phase_workspace_summary(){
 need(arena,"phase scope not prepared");
 summary=nlohmann::json{{"memory_domain","DRAM"},{"SDK_allocations_routed",arena->allocations()},{"SDK_logical_retirements",arena->retirements()},
  {"reserved_global_bytes",arena->reserved_global_bytes()},{"physical_segments_base_and_per_bank_bytes",arena->reserved_spans()},{"peak_live_routed_workspace_bytes_NOT_total_device_peak",arena->peak_live_global_bytes()},{"workspace_high_water_bytes",arena->high_water_global_bytes()},
  {"independent_SDK_kernel_binary_owners_allocated",separate_SDK_kernel_binary_owners},
  {"independent_SDK_kernel_binary_logical_bytes_allocated",separate_SDK_kernel_binary_bytes},
  {"fixed_offset_prefix_requests",arena->offset_plan_size()},{"fixed_offset_matched_requests",arena->offset_plan_checks()},{"fixed_offsets_change_retirement",false},
  {"allocation_receipt_blocks",arena->receipt_blocks()},{"allocation_receipt_columns",{"kind","block","step","event","binary","cell","generation","address_per_bank","bytes_per_bank","requested_SDK_per_bank","alignment","segment","serial_epoch"}},
  {"allocation_receipts",arena->receipts()},{"allocation_receipt_kind",{{"allocate",0},{"retire",1},{"bind_cell",2}}},
  {"receipt_scope","ACTUAL_PRELAUNCH_ROUTED_REQUESTS_AND_LIVE_GENERATION_BINDS;NOT_DEVICE_EXECUTION_CALLBACKS"},
  {"scope","EXPERIMENTAL_INTERLEAVED_DRAM;COMPLETE_GRAPH_NUMERICAL_AND_LIFETIME_QUALIFICATION_PENDING"}}.dump();
 return summary.c_str();
}

extern "C" const char* tt_owned_phase_preparation_cache_summary(){
 std::lock_guard<std::mutex> lock(preparation_mutex);
 preparation_summary=nlohmann::json{{"quarantined_cache_stores",private_cache_stores.load()},
  {"quarantine_hits",private_cache_hits.load()},{"real_initialized_cache_readthrough_hits",real_cache_readthrough_hits.load()},
  {"quarantined_entries_discarded_after_upload_completion",private_cache_discarded_entries},
  {"quarantined_entries_still_live",preparation_cache.size()},
  {"unexecuted_outputs_published_to_global_cache",0},{"real_initialization_cache_preserved",true},{"actually_constructed_no_input_HOST_constants_preserved",executed_HOST_constants_preserved},{"HOST_constant_effect_certificates",HOST_constant_certificates}}.dump();return preparation_summary.c_str();
}

extern "C" int tt_owned_phase_workspace_contains(uint64_t address,uint64_t span){
 need(arena,"physical owner scope absent");
 for(const auto& [base,bytes]:arena->reserved_spans())if(span>0&&address>=base&&span<=bytes&&address-base<=bytes-span)return 1;
 return 0;
}

// Symbolic DRAM keys have one alignment unit per live allocation. Full
// byte extents apply within a generation, but not across distinct keys.
// A real (including bound mock) recording always checks actual bank ranges.
extern "C" bool tt_owned_phase_distinct_symbolic_owners(Buffer* a,Buffer* b){
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
 if(arena){
  need(!executing,"symbolic alias check after launch");
  auto resolve=[](Buffer* value){
   uint64_t segment=~uint64_t(0);
   const auto generation=arena->symbolic_generation(value,segment);
   if(!generation)need(!arena->overlaps(value->address(),value->aligned_size_per_bank()),
                       "external literal operand intersects symbolic workspace");
   return generation;
  };
  const auto first=resolve(a),second=resolve(b);
  return first!=second;
 }
#endif
 return false;
}

extern "C" uint64_t tt_owned_phase_source_allocation_generation(Buffer* buffer){
 need(arena&&routing&&!executing,"source generation requires prelaunch owned routing");return arena->source_allocation_generation(buffer);
}
extern "C" uint64_t tt_owned_phase_source_allocation_cursor(){
 need(arena&&routing&&!executing,"allocation cursor requires prelaunch owned routing");return arena->allocations();
}

extern "C" const char* tt_owned_phase_failed_allocation_snapshot(){return failed_allocation_snapshot.c_str();}

// New opt-in ABI. No L1 allocation is made for existing DRAM-only callers.
extern "C" const char* tt_owned_phase_L1_preparation_summary(){
 static std::string value;value=nlohmann::json{{"requests",preparation_L1_requests},
  {"peak_rounded4096_bytes_per_core",preparation_L1_peak},{"maximum_rounded4096_request_per_core",preparation_L1_max_request},
  {"current_rounded4096_bytes_per_core",preparation_L1_bytes},
  {"observed_L1_SMALL_requests",small_L1_preparation_requests},{"scope","OBSERVED_NORMAL_PREPARATION_ALLOCATOR_REQUESTS;NOT_KERNEL_CB_MEMORY"}}.dump();return value.c_str();
}
extern "C" void tt_owned_phase_workspace_reserve_L1(uint32_t banks,uint64_t per_core){
 need(arena&&current_mesh&&!routing&&!executing&&!L1_arena&&!small_L1_guard,"L1 roots must be reserved once before command construction");
 L1_arena=std::make_unique<OwnedWorkspaceArena>(current_mesh,banks,per_core,tt::tt_metal::BufferType::L1);private_L1_banks=banks;
}
extern "C" void tt_owned_phase_workspace_reserve_small_L1_guards(uint32_t banks,void* foreign,uint64_t pool_base,uint64_t physical_end,uint64_t cb_end){
 need(arena&&current_mesh&&!routing&&!executing&&!L1_arena&&!small_L1_guard,"one quiescent small L1 guard scope");
 need(preparation_L1_requests==0&&preparation_L1_peak==0&&preparation_L1_max_request==0&&small_L1_preparation_requests==0,
   "small L1 guards require zero observed normal and small L1 tensor allocations");
 auto* other=static_cast<Buffer*>(foreign);
 using namespace tt::tt_metal;
 const bool interleaved=other&&other->buffer_type()==BufferType::L1&&
   other->buffer_layout()==TensorMemoryLayout::INTERLEAVED;
 need(other&&(interleaved||(other->buffer_type()==BufferType::L1_SMALL&&is_sharded(other->buffer_layout())))&&
   other->page_size()==4096&&other->aligned_size_per_bank()==4096&&other->size()==uint64_t(banks)*4096,
   "foreign guard must be a complete one-page-per-core L1 owner");
 small_L1_guard=native_zero_l1_small::reserve(current_mesh,banks,interleaved);private_L1_banks=banks;
 const uint64_t own=small_L1_guard->address(),peer=other->address();
 need(pool_base<physical_end&&own>=pool_base&&peer>=pool_base&&own<=physical_end-4096&&peer<=physical_end-4096,
   "small L1 guards lie outside the actual qualified SRAM pool");
 need((uint64_t(own)>=uint64_t(peer)+4096||uint64_t(peer)>=uint64_t(own)+4096)&&cb_end<=std::min(own,peer),
   "small L1 guards overlap each other or the known source CB frontier");
 small_L1_foreign=other;small_L1_end=physical_end;
 small_L1_guard_verified_after_execution=false;
}
extern "C" void tt_owned_phase_small_L1_verify(){
 need(small_L1_guard&&current_mesh&&!routing&&!executing,"small guard verification requires genuine terminal completion");
 std::vector<uint32_t> actual(small_L1_guard->size()/4);
 tt::tt_metal::detail::ReadFromBuffer(*small_L1_guard->get_reference_buffer(),reinterpret_cast<uint8_t*>(actual.data()));
 need(std::all_of(actual.begin(),actual.end(),[](uint32_t word){return word==0x7fc01234u;}),
   "small private L1 guard changed during execution");
 small_L1_guard_verified_after_execution=true;
}
extern "C" const char* tt_owned_phase_workspace_L1_summary(){
 static std::string value;
 if(small_L1_guard){
  auto* raw=small_L1_guard->get_reference_buffer();
  const bool interleaved=raw->buffer_type()==tt::tt_metal::BufferType::L1;
  value=nlohmann::json{{"enabled",true},{"memory_domain",interleaved?"L1":"L1_SMALL"},
   {"SDK_allocations_routed",0},{"SDK_logical_retirements",0},
   {"reserved_global_bytes",small_L1_guard->size()},
   {"physical_segments_base_and_per_core_bytes",nlohmann::json::array({nlohmann::json::array({raw->address(),raw->aligned_size_per_bank()})})},
   {"peak_live_routed_bytes",0},{"allocation_receipt_blocks",nlohmann::json::object()},
   {"allocation_receipts",nlohmann::json::array()},
   {"real_MeshBuffer_roots_retained_until_terminal_close",true},
   {"zero_request_sharded_small_guard",!interleaved},{"zero_request_interleaved_guard",interleaved},
   {"actual_CB_program_checks",small_L1_CB_checks},
   {"actual_CB_intervals_checked",small_L1_CB_buffers},{"actual_CB_peak_end",small_L1_CB_peak_end},
   {"full_private_guard_words_preserved_after_execution",small_L1_guard_verified_after_execution}}.dump();return value.c_str();
 }
 if(!L1_arena){value="{\"enabled\":false}";return value.c_str();}
 value=nlohmann::json{{"enabled",true},{"memory_domain","L1"},
  {"SDK_allocations_routed",L1_arena->allocations()},{"SDK_logical_retirements",L1_arena->retirements()},
  {"reserved_global_bytes",L1_arena->reserved_global_bytes()},{"physical_segments_base_and_per_core_bytes",L1_arena->reserved_spans()},
  {"peak_live_routed_bytes",L1_arena->peak_live_global_bytes()},
  {"allocation_receipt_blocks",L1_arena->receipt_blocks()},{"allocation_receipts",L1_arena->receipts()},
  {"real_MeshBuffer_roots_retained_until_terminal_close",true}}.dump();return value.c_str();
}
extern "C" uint64_t tt_owned_phase_workspace_L1_poison(){
 if(small_L1_guard){
  need(current_mesh&&!routing&&!executing&&!L1_arena,"small L1 poison requires quiescent real ownership");
  std::vector<uint32_t> poison(small_L1_guard->size()/4,0x7fc01234u);
  tt::tt_metal::detail::WriteToBuffer(*small_L1_guard->get_reference_buffer(),ttsl::Span<const uint8_t>(
   reinterpret_cast<const uint8_t*>(poison.data()),poison.size()*4));
  tt::tt_metal::distributed::Finish(current_mesh->mesh_command_queue(uint8_t(0)));
  return poison.size()*4;
 }
 need(L1_arena&&current_mesh&&!routing&&!executing,"L1 poison requires quiescent real roots");
 auto* physical=current_mesh->get_device(size_t(0),size_t(0));
 const auto banks=private_L1_banks;need(banks>0,"L1 reserved bank geometry missing");
 std::vector<uint32_t> poison(1<<18,0x7fc01234u);uint64_t total=0;
 for(const auto&[base,extent]:L1_arena->used_spans())for(uint64_t offset=0;offset<extent;){
  const auto chunk=(poison.size()*4/banks)/4096*4096;need(chunk>=4096,"L1 poison staging cannot hold one bank group");const auto span=std::min<uint64_t>(extent-offset,chunk);
  need(span%4096==0,"L1 poison bank/page alignment");
  auto view=Buffer::create(physical,base+offset,span*banks,4096,tt::tt_metal::BufferType::L1);
  tt::tt_metal::detail::WriteToBuffer(*view,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(poison.data()),span*banks));offset+=span;total+=span*banks;
 }return total;
}

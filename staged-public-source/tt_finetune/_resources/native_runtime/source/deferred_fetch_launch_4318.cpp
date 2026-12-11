// Isolated experiment:stage native top-level queue macros before one ready
// publication. No nested EXEC_BUF,private object layout,or numerical changes.
#include "impl/dispatch/system_memory_manager.hpp"
#include <nlohmann/json.hpp>
#include <umd/device/types/core_coordinates.hpp>
#include <umd/device/types/xy_pair.hpp>
#include <umd/device/driver_atomics.hpp>
// Exact public exported signatures from the pinned installed SDK. Opaque
// receiver pointers avoid unavailable private-header dependencies. No private
// object fields or guessed layouts are read or written.
namespace tt::tt_metal {enum class CommandQueueDeviceAddrType:uint8_t;}
extern "C" void* queue_context(tt::tt_metal::ContextId)asm("_ZN2tt8tt_metal12MetalContext8instanceEN4ttsl10StrongTypeIiNS0_12ContextIdTagEEE");
extern "C" void* queue_cluster(void*)asm("_ZN2tt8tt_metal12MetalContext11get_clusterEv");
extern "C" void* queue_core_manager(void*)asm("_ZN2tt8tt_metal12MetalContext25get_dispatch_core_managerEv");
extern "C" const void* queue_map(const void*)asm("_ZNK2tt8tt_metal12MetalContext16dispatch_mem_mapEv");
extern "C" uint32_t queue_entries(const void*)asm("_ZNK2tt8tt_metal14DispatchMemMap18prefetch_q_entriesEv");
extern "C" uint32_t queue_entry_bytes(const void*)asm("_ZNK2tt8tt_metal14DispatchMemMap27prefetch_q_entry_size_bytesEv");
extern "C" uint32_t queue_base(const void*,const tt::tt_metal::CommandQueueDeviceAddrType&)asm("_ZNK2tt8tt_metal14DispatchMemMap29get_device_command_queue_addrERKNS0_26CommandQueueDeviceAddrTypeE");
extern "C" const tt::cxy_pair* queue_prefetch_core(void*,int,uint16_t,uint8_t)asm("_ZN2tt8tt_metal21dispatch_core_manager15prefetcher_coreEith");
extern "C" tt::CoreType queue_core_type(void*)asm("_ZN2tt8tt_metal21dispatch_core_manager22get_dispatch_core_typeEv");
extern "C" tt::cxy_pair queue_virtual_core(const void*,tt::cxy_pair,const tt::CoreType&)asm("_ZNK2tt7Cluster47get_virtual_coordinate_from_logical_coordinatesENS_8cxy_pairERKNS_8CoreTypeE");
extern "C" void queue_core_read(const void*,void*,uint32_t,tt::cxy_pair,uint64_t)asm("_ZNK2tt7Cluster9read_coreEPvjNS_8cxy_pairEm");
extern "C" void queue_core_write_immediate(const void*,const void*,uint32_t,tt::cxy_pair,uint64_t)asm("_ZNK2tt7Cluster20write_core_immediateEPKvjNS_8cxy_pairEm");
#include <atomic>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
using tt::tt_metal::SystemMemoryManager;
namespace {
using Key=std::pair<uintptr_t,uint8_t>;
std::map<Key,uint64_t> native_publications;std::mutex mutex;
struct Batch {
 SystemMemoryManager* manager=nullptr;uint8_t cq=0;
 const void* cluster=nullptr;tt::cxy_pair core{};
 uint32_t slot=0,entry_bytes=0,entry_value=0,entries=0;
 uint64_t writes_before=0,staged=0;
 bool armed=false,held=false,opened=false;
 std::thread::id compiler;
} batch;
std::string summary;
void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
uint32_t encode(uint32_t bytes,bool stall,uint32_t width){
 need((width==2||width==4)&&bytes>0&&bytes%16==0,"invalid command-ready entry encoding");
 const uint32_t shift=width*8-1;const uint32_t value=bytes>>4 // pinned DispatchSettings::PREFETCH_Q_LOG_MINSIZE=4
;
 need(value>0&&value<(1u<<shift),"command-ready entry overflow");return value|(stall?(1u<<shift):0);
}
uint32_t read_entry(){uint32_t word=0;queue_core_read(batch.cluster,&word,4,batch.core,batch.slot&~uint32_t(3));return batch.entry_bytes==2?(word>>((batch.slot&2)*8))&65535u:word;}
}
extern "C" void batch_fetch_write(void*,uint32_t,uint8_t,bool)asm("_ZN2tt8tt_metal19SystemMemoryManager17fetch_queue_writeEjhb");
extern "C" void batch_fetch_write(void* self,uint32_t bytes,uint8_t cq,bool stall){
 using F=void(*)(void*,uint32_t,uint8_t,bool);static auto original=reinterpret_cast<F>(dlsym(RTLD_NEXT,"_ZN2tt8tt_metal19SystemMemoryManager17fetch_queue_writeEjhb"));need(original,"original fetch queue writer absent");
 auto* manager=static_cast<SystemMemoryManager*>(self);
 if(manager->get_bypass_mode()){original(self,bytes,cq,stall);return;}
 std::lock_guard<std::mutex> lock(mutex);auto& count=native_publications[{reinterpret_cast<uintptr_t>(self),cq}];
 if(batch.armed){
  need(manager==batch.manager&&cq==batch.cq&&std::this_thread::get_id()==batch.compiler,"unexpected publisher during closed batch preparation");
  need(batch.staged+2<batch.entries,"preloaded macro list exceeds physical FetchQ capacity");
  if(!batch.held){
   need(count==batch.writes_before&&read_entry()==0,"tracked first command slot is not empty/quiescent");
   batch.entry_value=encode(bytes,stall,batch.entry_bytes);
   // Preserve the unchanged native writer's pointer bookkeeping while writing
   // an EMPTY entry. Positive byte size1 encodes zero;stall must remain false.
   // Installed firmware stops at fetch_size==0 and cannot pass this entry.
   original(self,1,cq,false);need(read_entry()==0,"deferred first entry became ready");batch.held=true;
  }else original(self,bytes,cq,stall);
  ++batch.staged;
 }else original(self,bytes,cq,stall);
 ++count;
}
extern "C" void tt_prefetch_batch_arm(void* opaque,uint8_t cq,uint32_t macros){
 std::lock_guard<std::mutex> lock(mutex);need(!batch.armed&&!batch.held,"nested or uncommitted launch batch");
 auto* manager=static_cast<SystemMemoryManager*>(opaque);need(manager&&!manager->get_bypass_mode(),"batch needs actual quiescent native queue");
 auto* context=queue_context(manager->get_context_id());auto* cluster=queue_cluster(context);auto* core_manager=queue_core_manager(context);auto* map=queue_map(context);
 const auto entries=queue_entries(map),width=queue_entry_bytes(map);need(macros>=1&&macros+4<entries,"macro schedule does not fit FetchQ");
 need(manager->get_channel_offset()==0,"CAPABILITY_GAP:prototype requires verified single visible device/channel0");
 const auto count=native_publications[{reinterpret_cast<uintptr_t>(manager),cq}];need(count>0,"positive native queue publication observer absent");
 const auto type=queue_core_type(core_manager);const auto* logical=queue_prefetch_core(core_manager,manager->get_device_id(),0,cq);need(logical,"actual native prefetch core absent");
 const auto physical=queue_virtual_core(cluster,*logical,type);
 constexpr auto unreserved=static_cast<tt::tt_metal::CommandQueueDeviceAddrType>(14); // pinned command_queue_common.hpp
 const auto base=queue_base(map,unreserved);
 batch=Batch{};batch.manager=manager;batch.cq=cq;batch.cluster=cluster;batch.core=physical;batch.entries=entries;batch.entry_bytes=width;
 batch.slot=base+(count%entries)*width;batch.writes_before=count;batch.compiler=std::this_thread::get_id();
 need(read_entry()==0,"first batch slot must be empty before staging");batch.armed=true;
}
extern "C" uint32_t tt_prefetch_batch_first_ready(){std::lock_guard<std::mutex> lock(mutex);need(batch.armed&&batch.held,"no deferred batch");return read_entry();}
extern "C" void tt_prefetch_batch_launch(){
 std::lock_guard<std::mutex> lock(mutex);need(batch.armed&&batch.held&&!batch.opened&&batch.staged>0,"no complete staged launch batch");
 need(read_entry()==0,"device started before explicit ready publication");
 // Use the exact native driver's ordering barrier and public actual Window.
 tt_driver_atomics::sfence();
 uint32_t ready_word=batch.entry_value;const auto aligned=batch.slot&~uint32_t(3);
 if(batch.entry_bytes==2){queue_core_read(batch.cluster,&ready_word,4,batch.core,aligned);const auto shift=(batch.slot&2)*8;ready_word=(ready_word&~(65535u<<shift))|(batch.entry_value<<shift);}
 queue_core_write_immediate(batch.cluster,&ready_word,4,batch.core,aligned);
 batch.opened=true;batch.armed=false;batch.held=false;
}
extern "C" const char* tt_prefetch_batch_summary(){
 std::lock_guard<std::mutex> lock(mutex);summary=nlohmann::json{{"positive_native_publications_before_staging",batch.writes_before},
  {"native_macros_staged_before_ready",batch.staged},{"physical_prefetch_entries",batch.entries},{"first_ready_slot",batch.slot},
  {"entry_bytes",batch.entry_bytes},{"one_explicit_ready_publication",batch.opened},{"nested_EXEC_BUF_used",false},
  {"native_queue_pointer_bookkeeping_preserved",true},{"scope","EXPERIMENTAL_PREFETCH_READY_GATE;HARDWARE_PROOF_PENDING"}}.dump();return summary.c_str();
}

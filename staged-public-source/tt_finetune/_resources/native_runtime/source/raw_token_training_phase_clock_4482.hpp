// Experimental device-only phase envelopes. No numerical tensor is read/changed.
#pragma once
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt_stl/span.hpp>
#include <nlohmann/json.hpp>
#include <array>
#include <memory>
#include <stdexcept>
namespace autonomous_phase_clock {
using namespace tt::tt_metal;
using namespace tt::tt_metal::distributed;
using J=nlohmann::json;
inline void require(bool b,const char*s){if(!b)throw std::runtime_error(s);}
const std::string source=R"KERNEL(
#include "api/dataflow/dataflow_api.h"
#include "tensix.h"
void kernel_main(){
 if(!get_arg_val<uint32_t>(5))return;
 const uint32_t ledger_base=get_arg_val<uint32_t>(0),counter_base=get_arg_val<uint32_t>(1);
 const uint32_t slot=get_arg_val<uint32_t>(2),after_commit=get_arg_val<uint32_t>(3),epochs=get_arg_val<uint32_t>(4);
 constexpr uint32_t align=NOC_DRAM_READ_ALIGNMENT_BYTES-1;
 const InterleavedAddrGen<true> counter={.bank_base_address=counter_base,.page_size=4096};
 const InterleavedAddrGen<true> ledger={.bank_base_address=ledger_base,.page_size=4096};
 cb_reserve_back(0,1);const uint32_t base=(get_write_ptr(0)+align)&~align;
 const uint64_t origin=get_noc_addr(0,counter);const uint32_t control=base+128+(uint32_t(origin)&align);
 noc_async_read(origin,control,4);noc_async_read_barrier();
 const uint32_t committed=*reinterpret_cast<volatile uint32_t*>(control);
 ASSERT(committed>=after_commit);const uint32_t epoch=committed-after_commit;ASSERT(epoch<epochs&&slot<7);
 volatile uint32_t* low=reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_0);
 volatile uint32_t* high=reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_1);
 uint32_t h0,h1,l;
 do{h0=*high;l=*low;h1=*high;}while(h0!=h1);
 volatile uint32_t* data=reinterpret_cast<volatile uint32_t*>(base);
 data[0]=l;data[1]=h1;data[2]=epoch;data[3]=slot;data[4]=0x5048434bu;
 for(uint32_t i=5;i<16;++i)data[i]=0;
 const uint32_t offset=(epoch*7+slot)*64;
 const uint64_t destination=get_noc_addr(offset/4096,ledger)+(offset%4096);
 ASSERT(((uint32_t(destination)^base)&(NOC_DRAM_WRITE_ALIGNMENT_BYTES-1))==0);
 noc_async_write(base,destination,64);noc_async_write_barrier();
 cb_push_back(0,1);cb_wait_front(0,1);cb_pop_front(0,1);
}
)KERNEL";
class Clock {
 MeshDevice* mesh;
 std::shared_ptr<MeshBuffer> ledger;
 std::unique_ptr<MeshWorkload> workload;
 KernelHandle kernel;
 uint32_t counter,epochs;
 int mhz;
 void bind(uint32_t slot,bool after_commit,bool enabled){
  auto& p=workload->get_programs().begin()->second;
  SetRuntimeArgs(p,kernel,CoreCoord{0,0},{ledger->address(),counter,slot,uint32_t(after_commit),epochs,uint32_t(enabled)});
 }
public:
 Clock(MeshDevice*m,uint32_t counter_address,uint32_t count):mesh(m),counter(counter_address),epochs(count),mhz(m->get_clock_rate_mhz()){
  require(epochs>0&&uint64_t(epochs)*7*64<=32768&&mhz>0,"phase clock geometry/frequency");
  DeviceLocalBufferConfig local;local.page_size=4096;local.buffer_type=BufferType::DRAM;
  ledger=MeshBuffer::create(ReplicatedBufferConfig{.size=32768},local,mesh);
  std::vector<uint32_t> poison(8192,0xddddddddu);
  tt::tt_metal::detail::WriteToBuffer(*ledger->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(poison.data()),32768));
  auto p=CreateProgram();CoreRange core({0,0},{0,0});
  CreateCircularBuffer(p,core,CircularBufferConfig(8192,{{0,tt::DataFormat::Float32}}).set_page_size(0,8192));
  kernel=CreateKernelFromString(p,source,core,DataMovementConfig{.processor=DataMovementProcessor::RISCV_0,.noc=NOC::NOC_0});
  workload=std::make_unique<MeshWorkload>();workload->add_program(MeshCoordinateRange(MeshCoordinate(0,0),MeshCoordinate(0,0)),std::move(p));
  bind(0,false,false);EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*workload,false);
  Finish(mesh->mesh_command_queue(uint8_t(0)));
 }
 void enqueue(uint32_t slot,bool after_commit=false){
  require(slot<7,"phase clock slot overflow");bind(slot,after_commit,true);
  EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*workload,false);
 }
 J read_after_terminal_completion(){
  std::vector<uint32_t> words(8192);tt::tt_metal::detail::ReadFromBuffer(*ledger->get_reference_buffer(),reinterpret_cast<uint8_t*>(words.data()));
  const std::array<const char*,6> names={"input_reset_phi_and_native_scalars","forward_including_device_embedding","head_loss_and_top_gradient","backward_including_rematerialization","gradient_processing_clipping_AdamW","loss_ledger_and_epoch_commit"};
  J steps=J::array();uint64_t previous=0,first=0,last=0;
  for(uint32_t epoch=0;epoch<epochs;++epoch){
   std::array<uint64_t,7> ticks;J phases=J::array();
   for(uint32_t slot=0;slot<7;++slot){const auto* p=words.data()+(epoch*7+slot)*16;
    require(p[2]==epoch&&p[3]==slot&&p[4]==0x5048434bu,"phase clock missing/incorrect device record");
    ticks[slot]=(uint64_t(p[1])<<32)|p[0];require(ticks[slot]>previous,"phase clock nonmonotonic source clock");previous=ticks[slot];
   }
   if(!epoch)first=ticks[0];last=ticks[6];
   for(uint32_t i=0;i<6;++i)phases.push_back(J{{"name",names[i]},{"device_clock_cycles",ticks[i+1]-ticks[i]},{"envelope_ms",double(ticks[i+1]-ticks[i])/(double(mhz)*1000.)}});
   steps.push_back(J{{"step",epoch+1},{"ticks",ticks},{"phases",phases},{"step_marker_envelope_ms",double(ticks[6]-ticks[0])/(double(mhz)*1000.)}});
  }
  return J{{"status","ALL_DEVICE_PHASE_CLOCK_RECORDS_PRESENT_AND_MONOTONIC"},{"device_reported_clock_MHz",mhz},{"steps",steps},
   {"whole_marker_span_ms",double(last-first)/(double(mhz)*1000.)},{"ledger_bytes",32768},{"L1_CB_bytes_on_one_core",8192},
   {"markers_per_step",7},{"HOST_phase_synchronizations_or_reads_during_execution",0},
   {"scope","ORDERED_DEVICE_PHASE_ENVELOPES_INCLUDE_DISPATCH_TRANSPORT_AND_WAITS;NOT_EXCLUSIVE_COMPUTE;NOT_CLEAN_PERFORMANCE"}};
 }
};
}

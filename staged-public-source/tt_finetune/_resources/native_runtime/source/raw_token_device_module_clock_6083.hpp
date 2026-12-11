// Diagnostic source-bound DEVICE module intervals, no HOST execution callbacks.
#pragma once
#include "raw_token_training_phase_clock_4482.hpp"
#include "module_clock_geometry_6083.hpp"
namespace autonomous_module_clock {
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
 const uint32_t slot=get_arg_val<uint32_t>(2),after_commit=get_arg_val<uint32_t>(3),epochs=get_arg_val<uint32_t>(4),slots=get_arg_val<uint32_t>(6);
 constexpr uint32_t align=NOC_DRAM_READ_ALIGNMENT_BYTES-1;
 const InterleavedAddrGen<true> counter={.bank_base_address=counter_base,.page_size=4096};
 const InterleavedAddrGen<true> ledger={.bank_base_address=ledger_base,.page_size=4096};
 cb_reserve_back(0,1);const uint32_t base=(get_write_ptr(0)+align)&~align;
 const uint64_t origin=get_noc_addr(0,counter);const uint32_t control=base+128+(uint32_t(origin)&align);
 noc_async_read(origin,control,4);noc_async_read_barrier();
 const uint32_t committed=*reinterpret_cast<volatile uint32_t*>(control);
 ASSERT(committed>=after_commit);const uint32_t epoch=committed-after_commit;ASSERT(epoch<epochs&&slot<slots);
 volatile uint32_t* low=reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_0);
 volatile uint32_t* high=reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_1);
 uint32_t h0,h1,l;
 do{h0=*high;l=*low;h1=*high;}while(h0!=h1);
 volatile uint32_t* data=reinterpret_cast<volatile uint32_t*>(base);
 data[0]=l;data[1]=h1;data[2]=epoch;data[3]=slot;data[4]=0x5048434bu;
 for(uint32_t i=5;i<16;++i)data[i]=0;
 const uint32_t offset=(epoch*slots+slot)*64;
 const uint64_t destination=get_noc_addr(offset/4096,ledger)+(offset%4096);
 ASSERT(((uint32_t(destination)^base)&(NOC_DRAM_WRITE_ALIGNMENT_BYTES-1))==0);
 noc_async_write(base,destination,64);noc_async_write_barrier();
 cb_push_back(0,1);cb_wait_front(0,1);cb_pop_front(0,1);
}
)KERNEL";

class Clock {
 MeshDevice*mesh;std::shared_ptr<MeshBuffer>ledger;std::unique_ptr<MeshWorkload>workload;
 KernelHandle kernel;uint32_t counter,epochs,slots,ledger_bytes;int mhz;
 uint32_t window_epochs=0,input_control=0,drained_epochs=0;std::vector<uint32_t> collected_words;
 J entries;std::vector<std::string>epoch_blocks;
 void bind(uint32_t slot,bool enabled){
  auto&p=workload->get_programs().begin()->second;
  auto args=std::vector<uint32_t>{uint32_t(ledger->address()),counter,slot,0,epochs,uint32_t(enabled),slots};if(window_epochs){args.push_back(input_control);args.push_back(window_epochs);}SetRuntimeArgs(p,kernel,CoreCoord{0,0},args);
 }
public:
 Clock(MeshDevice*m,uint32_t address,uint32_t count,J blocks,std::vector<std::string>names,uint32_t bounded_input_epochs=0,uint32_t input_window_control=0):mesh(m),counter(address),epochs(count),mhz(m->get_clock_rate_mhz()),entries(std::move(blocks)),epoch_blocks(std::move(names)){

  window_epochs=bounded_input_epochs;input_control=input_window_control;
  require(!window_epochs||(window_epochs<=epochs&&input_control),"rolling clock needs actual input window control");
  require(epochs>0&&mhz>0&&epoch_blocks.size()==epochs,"module clock epoch contract");
  uint64_t maximum_entries=0;for(const auto&name:epoch_blocks)maximum_entries=std::max(maximum_entries,uint64_t(entries.at(name).size()));
  const auto geometry=autonomous_module_clock_geometry::extent(window_epochs?window_epochs:epochs,maximum_entries);slots=geometry.first;ledger_bytes=geometry.second;
  DeviceLocalBufferConfig local;local.page_size=4096;local.buffer_type=BufferType::DRAM;
  ledger=MeshBuffer::create(ReplicatedBufferConfig{.size=ledger_bytes},local,mesh);
  std::vector<uint32_t>poison(ledger_bytes/4,0xddddddddu);
  tt::tt_metal::detail::WriteToBuffer(*ledger->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(poison.data()),ledger_bytes));
  auto p=CreateProgram();CoreRange core({0,0},{0,0});
  CreateCircularBuffer(p,core,CircularBufferConfig(8192,{{0,tt::DataFormat::Float32}}).set_page_size(0,8192));
  auto code=source;
  if(window_epochs){native_input_window::replace_once(code,"ASSERT(epoch<epochs&&slot<slots);","ASSERT(epoch<epochs&&slot<slots);"+native_input_window::device_guard(7,8,"base"));native_input_window::replace_once(code,"(epoch*slots+slot)","(input_slot*slots+slot)");}
  kernel=CreateKernelFromString(p,code,core,DataMovementConfig{.processor=DataMovementProcessor::RISCV_0,.noc=NOC::NOC_0});
  workload=std::make_unique<MeshWorkload>();workload->add_program(MeshCoordinateRange(MeshCoordinate(0,0),MeshCoordinate(0,0)),std::move(p));
  bind(0,false);EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*workload,false);Finish(mesh->mesh_command_queue(uint8_t(0)));
 }
 void enqueue(uint32_t slot){require(slot<slots,"module clock slot overflow");bind(slot,true);EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*workload,false);}
 void drain_input_window(uint32_t first,uint32_t count){
  require(window_epochs&&first==drained_epochs&&count>0&&count<=window_epochs&&first<=epochs-count,"rolling clock completed prefix");
  std::vector<uint32_t> words(ledger->size()/4);tt::tt_metal::detail::ReadFromBuffer(*ledger->get_reference_buffer(),reinterpret_cast<uint8_t*>(words.data()));
  for(uint32_t e=first;e<first+count;++e){const auto at=uint64_t(e%window_epochs)*slots*16;
   collected_words.insert(collected_words.end(),words.begin()+at,words.begin()+at+uint64_t(slots)*16);}
  drained_epochs+=count;
 }
 J read_after_terminal_completion(){
  std::vector<uint32_t>words;if(window_epochs){require(drained_epochs==epochs,"rolling module clock incomplete");words=collected_words;}else{words.resize(ledger_bytes/4);tt::tt_metal::detail::ReadFromBuffer(*ledger->get_reference_buffer(),reinterpret_cast<uint8_t*>(words.data()));}
  J steps=J::array();uint64_t previous=0;size_t records=0;
  for(uint32_t epoch=0;epoch<epochs;++epoch){J modules=J::array();const auto&selected=entries.at(epoch_blocks.at(epoch));
   for(uint32_t ordinal=0;ordinal<selected.size();++ordinal){uint64_t ticks[2];
    for(uint32_t edge=0;edge<2;++edge){uint32_t slot=ordinal*2+edge;const auto*p=words.data()+(epoch*slots+slot)*16;
     require(p[2]==epoch&&p[3]==slot&&p[4]==0x5048434bu,"missing module device clock record");
     ticks[edge]=(uint64_t(p[1])<<32)|p[0];require(ticks[edge]>previous,"nonmonotonic module device clock");previous=ticks[edge];++records;
    }
    J row=selected.at(ordinal);row["begin_ticks"]=ticks[0];row["end_ticks"]=ticks[1];row["envelope_ms"]=double(ticks[1]-ticks[0])/(double(mhz)*1000.);modules.push_back(std::move(row));
   }
   steps.push_back(J{{"step",epoch+1},{"block",epoch_blocks.at(epoch)},{"modules",modules}});
  }
  return J{{"status","ALL_DEVICE_MODULE_CLOCK_RECORDS_PRESENT_AND_MONOTONIC"},{"device_reported_clock_MHz",mhz},{"steps",steps},{"records",records},{"ledger_bytes",ledger_bytes},{"L1_CB_bytes_on_one_core",8192},{"HOST_module_synchronizations_or_reads_during_execution",0},{"scope","ORDERED_DEVICE_MODULE_ENVELOPES_INCLUDE_DISPATCH_TRANSPORT_AND_WAITS;NOT_EXCLUSIVE_COMPUTE;INSTRUMENTATION_PERTURBATION_MUST_BE_MEASURED"}};
 }
};
}

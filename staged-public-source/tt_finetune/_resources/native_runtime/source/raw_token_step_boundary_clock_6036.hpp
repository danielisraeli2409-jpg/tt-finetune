// Experimental device-only phase envelopes. No numerical tensor is read/changed.
#pragma once
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt_stl/span.hpp>
#include <nlohmann/json.hpp>
#include <array>
#include <algorithm>
#include <memory>
#include <stdexcept>
namespace autonomous_step_boundary_clock {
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
 uint32_t window_epochs=0,input_control=0,drained_epochs=0;std::vector<uint32_t> collected_words;
 bool boundaries_only=false;
 bool fixed_benchmark_contract=true;
 int mhz;
 void bind(uint32_t slot,bool after_commit,bool enabled){
  auto& p=workload->get_programs().begin()->second;
  auto args=std::vector<uint32_t>{uint32_t(ledger->address()),counter,slot,uint32_t(after_commit),epochs,uint32_t(enabled)};if(window_epochs){args.push_back(input_control);args.push_back(window_epochs);}SetRuntimeArgs(p,kernel,CoreCoord{0,0},args);
 }
public:
 Clock(MeshDevice*m,uint32_t counter_address,uint32_t count,bool minimal=false,bool benchmark_contract=true,uint32_t bounded_input_epochs=0,uint32_t input_window_control=0):mesh(m),counter(counter_address),epochs(count),boundaries_only(minimal),fixed_benchmark_contract(benchmark_contract),mhz(m->get_clock_rate_mhz()){

  window_epochs=bounded_input_epochs;input_control=input_window_control;
  require(!window_epochs||(window_epochs<=epochs&&input_control),"rolling clock needs actual input window control");
  require(epochs>0&&uint64_t(epochs)*7*64<=UINT32_MAX,"phase clock physical byte extent");
#ifdef TT_FINETUNE_SDK_PREFLIGHT
  // The frequency only enters the conversion of completed ticks to time.
  // A recording-only mock allocates and encodes the real clock, with no ticks.
  require(tt::tt_metal::experimental::get_mock_allocator(*mesh),"resource clock requires mock allocator");
#else
  require(mhz>0,"phase clock frequency");
#endif
  DeviceLocalBufferConfig local;local.page_size=4096;local.buffer_type=BufferType::DRAM;
  const uint64_t bytes=std::max<uint64_t>(32768,((uint64_t(window_epochs?window_epochs:epochs)*7*64+32767)/32768)*32768);
  ledger=MeshBuffer::create(ReplicatedBufferConfig{.size=bytes},local,mesh);
  std::vector<uint32_t> poison(bytes/4,0xddddddddu);
  tt::tt_metal::detail::WriteToBuffer(*ledger->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(poison.data()),bytes));
  auto p=CreateProgram();CoreRange core({0,0},{0,0});
  CreateCircularBuffer(p,core,CircularBufferConfig(8192,{{0,tt::DataFormat::Float32}}).set_page_size(0,8192));
  auto code=source;
  if(window_epochs){native_input_window::replace_once(code,"ASSERT(epoch<epochs&&slot<7);","ASSERT(epoch<epochs&&slot<7);"+native_input_window::device_guard(6,7,"base"));native_input_window::replace_once(code,"(epoch*7+slot)","(input_slot*7+slot)");}
  kernel=CreateKernelFromString(p,code,core,DataMovementConfig{.processor=DataMovementProcessor::RISCV_0,.noc=NOC::NOC_0});
  workload=std::make_unique<MeshWorkload>();workload->add_program(MeshCoordinateRange(MeshCoordinate(0,0),MeshCoordinate(0,0)),std::move(p));
  bind(0,false,false);EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*workload,false);
  Finish(mesh->mesh_command_queue(uint8_t(0)));
 }
 void enqueue(uint32_t slot,bool after_commit=false){
  require(slot<7,"phase clock slot overflow");if(boundaries_only&&slot!=0&&slot!=6)return;bind(slot,after_commit,true);
  EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*workload,false);
 }
 void drain_input_window(uint32_t first,uint32_t count){
  require(window_epochs&&first==drained_epochs&&count>0&&count<=window_epochs&&first<=epochs-count,"rolling clock completed prefix");
  std::vector<uint32_t> words(ledger->size()/4);tt::tt_metal::detail::ReadFromBuffer(*ledger->get_reference_buffer(),reinterpret_cast<uint8_t*>(words.data()));
  for(uint32_t e=first;e<first+count;++e){const auto at=uint64_t(e%window_epochs)*7*16;
   collected_words.insert(collected_words.end(),words.begin()+at,words.begin()+at+uint64_t(7)*16);}
  drained_epochs+=count;
 }
 std::vector<double> completed_input_window_ms(uint32_t first,uint32_t count)const{
  require(mhz>0,"cannot report timing from an unclocked recording");
  require(window_epochs&&count>0&&first<=drained_epochs&&count<=drained_epochs-first,"progress clock precedes actual completed drain");
  require(collected_words.size()==uint64_t(drained_epochs)*7*16,"completed clock prefix extent differs");
  std::vector<double> values;values.reserve(count);uint64_t previous=0;
  for(uint32_t epoch=first;epoch<first+count;++epoch){uint64_t ticks[2];size_t edge=0;
   for(uint32_t slot:{0u,6u}){const auto*p=collected_words.data()+(uint64_t(epoch)*7+slot)*16;
    require(p[2]==epoch&&p[3]==slot&&p[4]==0x5048434bu,"completed progress clock signature differs");
    ticks[edge]=(uint64_t(p[1])<<32)|p[0];require(ticks[edge]>previous,"completed progress clock is not monotonic");previous=ticks[edge++];}
   values.push_back(double(ticks[1]-ticks[0])/(double(mhz)*1000.));
  }return values; // No SDK call; use already-drained original marker words.
 }
 J read_after_terminal_completion(){
  require(mhz>0,"cannot report timing from an unclocked recording");
  std::vector<uint32_t> words;if(window_epochs){require(drained_epochs==epochs,"rolling step clock incomplete");words=collected_words;}else{words.resize(ledger->size()/4);tt::tt_metal::detail::ReadFromBuffer(*ledger->get_reference_buffer(),reinterpret_cast<uint8_t*>(words.data()));}
  if(boundaries_only){
   if(!fixed_benchmark_contract){
    J rows=J::array();uint64_t previous=0;double total=0;
    for(uint32_t epoch=0;epoch<epochs;++epoch){uint64_t ticks[2];
     for(uint32_t edge=0;edge<2;++edge){const uint32_t slot=edge?6:0;const auto*p=words.data()+(uint64_t(epoch)*7+slot)*16;
      require(p[2]==epoch&&p[3]==slot&&p[4]==0x5048434bu,"public step boundary record missing or wrong epoch");
      ticks[edge]=(uint64_t(p[1])<<32)|p[0];require(ticks[edge]>previous,"public step boundary clock not monotonic");previous=ticks[edge];
     }
     const double ms=double(ticks[1]-ticks[0])/(double(mhz)*1000.);total+=ms;
     rows.push_back(J{{"step",epoch+1},{"begin_tick",ticks[0]},{"end_tick",ticks[1]},{"milliseconds",ms}});
    }
    return J{{"status","COMPLETED_NATIVE_TRAINING_STEP_BOUNDARIES"},{"steps",rows},{"mean_ms",total/epochs},
     {"device_reported_clock_MHz",mhz},{"markers_per_step",2},{"ledger_bytes",ledger->size()},
     {"scope","COMPLETE_DEVICE_STEP_BOUNDARIES;NO_PHASE_OR_MODULE_PROFILING;NOT_CLEAN_BENCHMARK_ACCEPTANCE"}};
   }
   require(epochs==24,"qualified clean timing requires four warmups plus twenty measured updates");
   J rows=J::array();std::vector<double> measured;uint64_t previous=0,measured_begin=0,last=0;
   for(uint32_t epoch=0;epoch<epochs;++epoch){
    uint64_t begin=0,end=0;
    for(uint32_t slot:{0u,6u}){const auto*p=words.data()+(epoch*7+slot)*16;
     require(p[2]==epoch&&p[3]==slot&&p[4]==0x5048434bu,"step boundary record missing or wrong epoch");
     const uint64_t tick=(uint64_t(p[1])<<32)|p[0];require(tick>previous,"step boundary clock not monotonic");previous=tick;
     if(slot==0)begin=tick;else end=tick;
    }
    const double ms=double(end-begin)/(double(mhz)*1000.);
    rows.push_back(J{{"step",epoch+1},{"begin_tick",begin},{"end_tick",end},{"milliseconds",ms},{"measured",epoch>=4}});
    if(epoch>=4){if(epoch==4)measured_begin=begin;measured.push_back(ms);}last=end;
   }
   require(measured.size()==20,"clean measurement count changed");
   auto sorted=measured;std::sort(sorted.begin(),sorted.end());double sum=0;for(auto x:measured)sum+=x;
   return J{{"status","MINIMAL_DEVICE_STEP_BOUNDARIES_4_WARMUP_20_MEASURED"},
    {"steps",rows},{"warmup_steps",4},{"measured_steps",20},{"median_ms",(sorted[9]+sorted[10])/2},
    {"mean_ms",sum/20},{"synchronized20_window_mean_ms",double(last-measured_begin)/(double(mhz)*1000.*20.)},
    {"device_reported_clock_MHz",mhz},{"markers_per_step",2},
    {"detailed_phase_and_module_probe_programs_during_training",0},
    {"measurement_marker_cost_included_not_subtracted",true},
    {"allocation_order_and_probe_owners_retained",true},
    {"scope","COMPLETE_DEVICE_OWNED_STEPS_WITH_TWO_BOUNDARY_MARKERS;NO_PHASE_ATTRIBUTION"}};
  }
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
   {"whole_marker_span_ms",double(last-first)/(double(mhz)*1000.)},{"ledger_bytes",ledger->size()},{"L1_CB_bytes_on_one_core",8192},
   {"markers_per_step",7},{"HOST_phase_synchronizations_or_reads_during_execution",0},
   {"scope","ORDERED_DEVICE_PHASE_ENVELOPES_INCLUDE_DISPATCH_TRANSPORT_AND_WAITS;NOT_EXCLUSIVE_COMPUTE;NOT_CLEAN_PERFORMANCE"}};
 }
};
}

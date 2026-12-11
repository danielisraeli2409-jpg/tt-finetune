// Transport-only Source scalar observations; NEVER commits an optimizer epoch.
// Candidate: not installed or accepted until full signed-word/ownership proof.
#pragma once
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt_stl/span.hpp>
#include <stdexcept>
#include <string>
#include "native_epoch_counter_owner8544.hpp"

namespace native_loss_observation {
using namespace tt::tt_metal;
using namespace tt::tt_metal::distributed;
using recurrent_device_phase::Physical;
inline void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}

inline const std::string observation_source=R"KERNEL(
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 if(!get_arg_val<uint32_t>(7))return;
 const uint32_t loss_addr=get_arg_val<uint32_t>(0),loss_page=get_arg_val<uint32_t>(1);
 const uint32_t counter_addr=get_arg_val<uint32_t>(2),ledger_addr=get_arg_val<uint32_t>(3);
 const uint32_t epochs=get_arg_val<uint32_t>(4),micros=get_arg_val<uint32_t>(5),micro=get_arg_val<uint32_t>(6);
 const InterleavedAddrGen<true> counter={.bank_base_address=counter_addr,.page_size=4096};
 const InterleavedAddrGen<true> ledger={.bank_base_address=ledger_addr,.page_size=4096};
 const InterleavedAddrGen<true> loss={.bank_base_address=loss_addr,.page_size=loss_page};
 cb_reserve_back(0,1);
 constexpr uint32_t read_mask=NOC_DRAM_READ_ALIGNMENT_BYTES-1,write_mask=NOC_DRAM_WRITE_ALIGNMENT_BYTES-1;
 const uint32_t scratch=(get_write_ptr(0)+read_mask)&~read_mask;
 const uint64_t counter_noc=get_noc_addr(0,counter),loss_noc=get_noc_addr(0,loss);
 const uint32_t counter_l1=scratch+128+(uint32_t(counter_noc)&read_mask);
 const uint32_t loss_l1=scratch+(uint32_t(loss_noc)&read_mask);
 noc_async_read(counter_noc,counter_l1,4);noc_async_read_barrier();
 const uint32_t epoch=*reinterpret_cast<volatile uint32_t*>(counter_l1);
 ASSERT(epoch<epochs && micro<micros);
 const uint64_t offset=(uint64_t(epoch)*micros+micro)*64;
 const uint64_t destination=get_noc_addr(uint32_t(offset/4096),ledger)+uint32_t(offset%4096);
 ASSERT(((loss_l1^uint32_t(destination))&write_mask)==0);
 noc_async_read(loss_noc,loss_l1,4);noc_async_read_barrier();
 noc_async_write(loss_l1,destination,4);noc_async_write_barrier();
 // In particular, NEVER write the counter. Only final EpochIO commit owns it.
 cb_push_back(0,1);cb_wait_front(0,1);cb_pop_front(0,1);
}
)KERNEL";

class Ledger {
 struct Work {std::unique_ptr<MeshWorkload> workload;KernelHandle kernel;Physical source;uint32_t micro;};
 MeshDevice* mesh;
 const uint32_t epochs,micros,counter;
 uint32_t window_epochs=0,input_control=0,drained_epochs=0;std::vector<uint32_t> collected;
 std::shared_ptr<MeshBuffer> storage;
 std::vector<Work> programs;
 void arguments(Work& work,bool enabled){
  auto& program=work.workload->get_programs().begin()->second;
  auto args=std::vector<uint32_t>{work.source.address,work.source.page,counter,uint32_t(storage->address()),epochs,micros,work.micro,uint32_t(enabled)};
  if(window_epochs){args.push_back(input_control);args.push_back(window_epochs);}SetRuntimeArgs(program,work.kernel,CoreCoord{0,0},args);
 }
public:
 Ledger(MeshDevice* device,uint32_t epoch_count,uint32_t maximum_microbatches,const Buffer& counter_owner,uint32_t bounded_input_epochs=0,uint32_t input_window_control=0)
  :mesh(device),epochs(epoch_count),micros(maximum_microbatches),counter(uint32_t(counter_owner.address())){
  require(mesh&&epochs&&micros&&counter_owner.address()<=UINT32_MAX,
   "source observation requires its actual device epoch owner");
  window_epochs=bounded_input_epochs;input_control=input_window_control;
  require(!window_epochs||(window_epochs<=epochs&&input_control),"rolling micro-loss needs actual input window control");
  const uint64_t slots=uint64_t(window_epochs?window_epochs:epochs)*micros;
  require(slots<=(UINT64_MAX-32767)/64,"source observation ledger extent overflow");
  const uint64_t bytes=(slots*64+32767)/32768*32768;
  DeviceLocalBufferConfig config;config.page_size=4096;config.buffer_type=BufferType::DRAM;
  storage=MeshBuffer::create(ReplicatedBufferConfig{.size=bytes},config,mesh);
  require(storage->address()<=UINT32_MAX,"source observation ledger address overflow");
  const auto source=recurrent_device_phase::physical(const_cast<Buffer*>(&counter_owner));
  require(!recurrent_device_phase::overlap(source,recurrent_device_phase::physical(storage->get_reference_buffer())),
   "source observation ledger overlaps optimizer epoch counter");
  std::vector<uint32_t> poison(storage->size()/4,0x7fc01234u);
  tt::tt_metal::detail::WriteToBuffer(*storage->get_reference_buffer(),
   ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(poison.data()),storage->size()));
 }
 size_t prepare(Physical source,uint32_t micro){
  require(source.owner&&micro<micros&&source.page>=4&&source.per_bank>=4&&
   recurrent_device_phase::same(source,recurrent_device_phase::physical(source.owner)),
   "source scalar observation changed its actual physical owner");
  require(!recurrent_device_phase::overlap(source,recurrent_device_phase::physical(storage->get_reference_buffer())),
   "source scalar observation overlaps its ledger");
  auto program=CreateProgram();const CoreCoord core{0,0};
  CreateCircularBuffer(program,core,CircularBufferConfig(8192,{{0,tt::DataFormat::Float32}}).set_page_size(0,8192));
  auto code=observation_source;
  if(window_epochs){native_input_window::replace_once(code,"ASSERT(epoch<epochs && micro<micros);","ASSERT(epoch<epochs && micro<micros);"+native_input_window::device_guard(8,9,"scratch"));native_input_window::replace_once(code,"(uint64_t(epoch)*micros+micro)","(uint64_t(input_slot)*micros+micro)");}
  const auto kernel=CreateKernelFromString(program,code,core,
   DataMovementConfig{.processor=DataMovementProcessor::RISCV_0,.noc=NOC::NOC_0});
  auto workload=std::make_unique<MeshWorkload>();
  workload->add_program(MeshCoordinateRange(MeshCoordinate(0,0),MeshCoordinate(0,0)),std::move(program));
  programs.push_back({std::move(workload),kernel,source,micro});
  auto& work=programs.back();arguments(work,false);
  // Preparation only; disabled warmup cannot read/write any numerical state.
  EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*work.workload,false);
  return programs.size()-1;
 }
 void enqueue(size_t index,Physical source){
  require(index<programs.size(),"unprepared source scalar observation");
  require(source.owner&&source.page>=4&&source.per_bank>=4&&
   recurrent_device_phase::same(source,recurrent_device_phase::physical(source.owner))&&
   !recurrent_device_phase::overlap(source,recurrent_device_phase::physical(storage->get_reference_buffer())),
   "source scalar observation lost its actual physical owner");
  auto& work=programs[index];work.source=source;arguments(work,true);
  EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*work.workload,false);
 }
 void drain_input_window(uint32_t first,uint32_t count){
  require(window_epochs&&first==drained_epochs&&count>0&&count<=window_epochs&&first<=epochs-count,"rolling micro-loss completion prefix");
  std::vector<uint32_t> words(storage->size()/4);tt::tt_metal::detail::ReadFromBuffer(*storage->get_reference_buffer(),reinterpret_cast<uint8_t*>(words.data()));
  for(uint32_t e=first;e<first+count;++e)for(uint32_t micro=0;micro<micros;++micro)collected.push_back(words[((e%window_epochs)*micros+micro)*16]);
  drained_epochs+=count;
 }
 std::vector<uint32_t> read_completed(){
  if(window_epochs){require(drained_epochs==epochs&&collected.size()==uint64_t(epochs)*micros,"rolling micro-loss did not drain every completed update");return collected;}
  // Caller must prove terminal completion before invoking this HOST boundary.
  std::vector<uint32_t> words(storage->size()/4);
  tt::tt_metal::detail::ReadFromBuffer(*storage->get_reference_buffer(),reinterpret_cast<uint8_t*>(words.data()));
  std::vector<uint32_t> result;result.reserve(uint64_t(epochs)*micros);
  for(uint64_t i=0;i<uint64_t(epochs)*micros;++i)result.push_back(words[i*16]);
  return result;
 }
 const std::vector<uint32_t>& completed_input_prefix_words()const{
  require(window_epochs&&collected.size()==uint64_t(drained_epochs)*micros,"completed micro-loss prefix is not drained");
  return collected; // HOST vector already read at existing completed input I/O.
 }
 uint64_t physical_bytes()const{return storage->size();}
};
}

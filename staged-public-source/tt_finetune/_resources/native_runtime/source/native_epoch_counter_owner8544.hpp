// Experimental byte transport and commit modules for an explicit source cycle.
// No numerical arithmetic, opaque object layouts, or nested EXEC_BUF.
#pragma once
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <array>
#include <memory>
#include <vector>
#include <limits>
#include "native_input_window.hpp"
namespace tt::tt_metal::detail {void WriteToBuffer(Buffer&,ttsl::Span<const uint8_t>);void ReadFromBuffer(Buffer&,uint8_t*);}
namespace tt::tt_metal::distributed {void Finish(MeshCommandQueue&,ttsl::Span<const SubDeviceId> = {});}
namespace recurrent_device_phase {
using namespace tt::tt_metal;
using namespace tt::tt_metal::distributed;
inline void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
struct Physical {
 uint32_t address,page,pages;uint64_t bytes,per_bank;Buffer* owner;
};
inline Physical physical(Buffer* b){
 require(b&&b->buffer_type()==BufferType::DRAM&&b->buffer_layout()==TensorMemoryLayout::INTERLEAVED,"CAPABILITY_GAP:recurrent transfer needs interleaved DRAM");
 require(b->root_buffer_region().offset==0,"CAPABILITY_GAP:recurrent transfer subview offset");
 // Interleaved storage strides by the actual aligned page,not a logical
 // scalar's2-byte page. Copy complete reserved bank pages,including padding;
 // do not read/write beyond aligned_size_per_bank on ANY bank.
 const uint64_t page=b->aligned_page_size(),per_bank=b->aligned_size_per_bank();
 require(page>0&&page%32==0&&page<=UINT32_MAX&&per_bank>0&&per_bank%page==0,"CAPABILITY_GAP:physical bank page extent");
 const uint64_t pages=(per_bank/page)*8;
 require(b->num_pages()<=pages&&pages<=UINT32_MAX&&b->address()<=UINT32_MAX,"recurrent physical extent overflow");
 require(b->device()->num_dram_channels()==8,"physical transfer bank count differs from qualified geometry");
 return {uint32_t(b->address()),uint32_t(page),uint32_t(pages),b->size(),per_bank,b};
}
inline bool same(const Physical&a,const Physical&b){return a.address==b.address&&a.page==b.page&&a.pages==b.pages&&a.bytes==b.bytes&&a.per_bank==b.per_bank;}
inline bool overlap(const Physical&a,const Physical&b){return uint64_t(a.address)<uint64_t(b.address)+b.per_bank&&uint64_t(b.address)<uint64_t(a.address)+a.per_bank;}
struct Transfer {Physical destination;std::vector<Physical> sources;uint32_t minimum_epoch=0;Physical prefix_tape{};std::vector<uint32_t> prefix_offsets;uint32_t prefix_bytes=0;uint32_t prefix_rows=0,prefix_columns=0,prefix_words=0;uint32_t row_major_reset_rows=0;};
inline bool complete_partial_bank_tiles(const Physical& dst, uint64_t tile_pages) {
 const auto* owner=dst.owner;
 return owner && owner->buffer_type()==BufferType::DRAM &&
  owner->buffer_layout()==TensorMemoryLayout::INTERLEAVED && owner->root_buffer_region().offset==0 &&
  (dst.page==2048||dst.page==4096) && dst.address%32==0 &&
  tile_pages>0 && tile_pages<dst.pages && dst.pages-tile_pages<8 &&
  owner->page_size()==dst.page && owner->num_pages()==tile_pages &&
  dst.bytes==tile_pages*dst.page && dst.per_bank*8==uint64_t(dst.pages)*dst.page;
}
inline uint32_t compact_reset_write_pages(const Transfer& transfer) {
 const auto& dst=transfer.destination;
 if(dst.owner->num_pages()==dst.pages&&dst.bytes==dst.per_bank*8)return dst.pages;
 // The tail consists of reserved bank alignment beyond the tensor's last
 // complete tile. Keep it in ownership/alias checks and out of the write.
 require(transfer.prefix_words==12 && !transfer.row_major_reset_rows &&
  transfer.prefix_rows>0 && transfer.prefix_rows%32==0 &&
  transfer.prefix_columns>0 && transfer.prefix_columns%32==0,
  "partial-bank compact reset requires a complete dense tile geometry");
 const uint64_t tiles=uint64_t(transfer.prefix_rows/32)*(transfer.prefix_columns/32);
 require(complete_partial_bank_tiles(dst,tiles),"partial-bank compact reset exceeds tensor pages");
 return uint32_t(tiles);
}
inline void validate_compact_reset_page(const Transfer& transfer) {
 const auto& destination=transfer.destination;
 if(transfer.row_major_reset_rows){
  require(!transfer.prefix_rows&&!transfer.prefix_columns&&!transfer.prefix_words&&
   destination.page>=64&&destination.page%32==0&&destination.owner->page_size()==destination.page&&
   destination.pages==transfer.row_major_reset_rows&&
   uint64_t(destination.pages)*destination.page==destination.bytes&&destination.address%32==0,
   "compact row-major prefix requires whole unpadded DRAM rows");
 }else require((destination.page==2048||destination.page==4096)&&destination.address%32==0,
              "compact prefix destination tile page");
}
// Preserve simultaneous phi assignment: consume any old source before another
// assignment overwrites it. Cycles/partial overlaps require a planned temporary
// owner and are rejected by this first version, never silently serialized.
inline std::vector<std::vector<Transfer>> parallel_phi(const std::vector<Transfer>& input){
 std::vector<Transfer> pending;
 for(const auto&t:input){require(t.sources.size()==1,"phi source generation count");const auto&s=t.sources[0];
  require(s.bytes==t.destination.bytes&&s.page==t.destination.page&&s.pages==t.destination.pages,"phi physical ABI mismatch");
  if(same(s,t.destination))continue;require(!overlap(s,t.destination),"CAPABILITY_GAP:partially overlapping phi assignment");
  bool duplicate=false;
  for(const auto&old:pending)if(overlap(old.destination,t.destination)){
   require(same(old.destination,t.destination)&&same(old.sources[0],s),"conflicting overlapping phi destinations");duplicate=true;
  }if(!duplicate)pending.push_back(t);
 }
 std::vector<std::vector<Transfer>> groups;
 while(!pending.empty()){
  std::vector<size_t> ready;
  for(size_t i=0;i<pending.size();++i){bool hazard=false;
   for(size_t j=0;j<pending.size();++j)if(i!=j&&overlap(pending[i].destination,pending[j].sources[0]))hazard=true;
   if(!hazard)ready.push_back(i);
  }
  require(!ready.empty(),"CAPABILITY_GAP:cyclic physical phi requires an owned temporary");groups.emplace_back();
  for(auto i:ready)groups.back().push_back(pending[i]);
  for(auto i=ready.rbegin();i!=ready.rend();++i)pending.erase(pending.begin()+*i);
 }return groups;
}
template<class Allocate> inline std::vector<std::vector<Transfer>> parallel_phi_with_owned_temporaries(const std::vector<Transfer>& input,Allocate allocate){
 std::vector<Transfer> pending;
 for(const auto&t:input){require(t.sources.size()==1,"phi source generation count");const auto&s=t.sources[0];
  require(s.bytes==t.destination.bytes&&s.page==t.destination.page&&s.pages==t.destination.pages,"phi physical ABI mismatch");
  if(same(s,t.destination))continue;require(!overlap(s,t.destination),"CAPABILITY_GAP:partially overlapping phi assignment");
  bool duplicate=false;
  for(const auto&old:pending)if(overlap(old.destination,t.destination)){
   require(same(old.destination,t.destination)&&same(old.sources[0],s),"conflicting overlapping phi destinations");duplicate=true;
  }if(!duplicate)pending.push_back(t);
 }
 std::vector<std::vector<Transfer>> groups;
 while(!pending.empty()){
  std::vector<size_t> ready;
  for(size_t i=0;i<pending.size();++i){bool hazard=false;
   for(size_t j=0;j<pending.size();++j)if(i!=j&&overlap(pending[i].destination,pending[j].sources[0]))hazard=true;
   if(!hazard)ready.push_back(i);
  }
  if(ready.empty()){
   std::vector<Transfer> snapshots;
   for(auto &t:pending){const auto source=t.sources.at(0);
    auto found=std::find_if(snapshots.begin(),snapshots.end(),[&](const auto&s){return same(s.sources.at(0),source);});
    if(found==snapshots.end()){
     const auto temporary=allocate(source);
     require(temporary.bytes==source.bytes&&temporary.page==source.page&&temporary.pages==source.pages&&temporary.per_bank==source.per_bank,"owned phi temporary physical ABI mismatch");
     for(const auto&v:input){require(!overlap(temporary,v.destination),"owned phi temporary overlaps original destination");for(const auto&s:v.sources)require(!overlap(temporary,s),"owned phi temporary overlaps original source");}
     for(const auto&s:snapshots)require(!overlap(temporary,s.destination),"owned phi temporaries overlap");
     snapshots.push_back({temporary,{source},t.minimum_epoch});
    }else found->minimum_epoch=std::min(found->minimum_epoch,t.minimum_epoch);
   }
   require(!snapshots.empty(),"empty cyclic phi snapshot plan");
   for(auto &t:pending){const auto source=t.sources.at(0);const auto found=std::find_if(snapshots.begin(),snapshots.end(),[&](const auto&s){return same(s.sources.at(0),source);});require(found!=snapshots.end(),"cyclic phi source was not snapshotted");t.sources.at(0)=found->destination;}
   groups.push_back(std::move(snapshots));continue;
  }
  groups.emplace_back();
  for(auto i:ready)groups.back().push_back(pending[i]);
  for(auto i=ready.rbegin();i!=ready.rend();++i)pending.erase(pending.begin()+*i);
 }return groups;
}
const std::string transfer_source=R"KERNEL(
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 if(!get_arg_val<uint32_t>(5))return;
 const uint32_t table_addr=get_arg_val<uint32_t>(0),epoch_addr=get_arg_val<uint32_t>(1),group=get_arg_val<uint32_t>(2);
 const uint32_t worker=get_arg_val<uint32_t>(3),workers=get_arg_val<uint32_t>(4),epochs=get_arg_val<uint32_t>(6);
 const InterleavedAddrGen<true> table={.bank_base_address=table_addr,.page_size=4096};
 const InterleavedAddrGen<true> counter={.bank_base_address=epoch_addr,.page_size=4096};
 cb_reserve_back(0,1);cb_reserve_back(1,1);
 constexpr uint32_t read_mask=NOC_DRAM_READ_ALIGNMENT_BYTES-1,write_mask=NOC_DRAM_WRITE_ALIGNMENT_BYTES-1;
 const uint32_t scratch=(get_write_ptr(0)+read_mask)&~read_mask,meta_base=(get_write_ptr(1)+read_mask)&~read_mask;
 const uint64_t table_noc=get_noc_addr(0,table),counter_noc=get_noc_addr(0,counter);
 const uint32_t meta=meta_base+(uint32_t(table_noc)&read_mask),counter_l1=meta_base+256+(uint32_t(counter_noc)&read_mask);
 const uint32_t header_offset=group*8,header_aligned=header_offset&~read_mask;
 noc_async_read(table_noc+header_aligned,meta,NOC_DRAM_READ_ALIGNMENT_BYTES);noc_async_read_barrier();
 const uint32_t header_l1=meta+(header_offset&read_mask);
 const uint32_t first=*reinterpret_cast<volatile uint32_t*>(header_l1),count=*reinterpret_cast<volatile uint32_t*>(header_l1+4);
 noc_async_read(counter_noc,counter_l1,4);noc_async_read_barrier();
 const uint32_t epoch=*reinterpret_cast<volatile uint32_t*>(counter_l1);ASSERT(epoch<epochs);
 // Only this worker touches its reserved CB0. After the write barrier
 // [dirty_end, zero_end) in its compact scratch is still known zero.
 uint32_t dirty_end=0,zero_end=0;
 for(uint32_t di=first;di<first+count;++di){
  const uint32_t offset=4096+di*128;
  noc_async_read(get_noc_addr(offset/4096,table)+(offset%4096),meta,128);noc_async_read_barrier();
  volatile uint32_t* d=reinterpret_cast<volatile uint32_t*>(meta);
  if(epoch<d[27])continue;
  const uint32_t src=d[epoch],dst=d[24],page=d[25],pages=d[26];
  const InterleavedAddrGen<true> source={.bank_base_address=src,.page_size=page};
  const InterleavedAddrGen<true> destination={.bank_base_address=dst,.page_size=page};
  uint32_t pending_zero_writes=0;
  for(uint32_t p=worker;p<pages;p+=workers)for(uint32_t at=0;at<page;at+=4096){
   const uint32_t n=(page-at)<4096?(page-at):4096;
   const uint64_t source_noc=d[28]?0:get_noc_addr(p,source)+at,destination_noc=get_noc_addr(p,destination)+at;
   const uint32_t data_l1=scratch+(uint32_t(source_noc)&read_mask);
   ASSERT(((data_l1^uint32_t(destination_noc))&write_mask)==0);
   if(d[28]){
    ASSERT((d[28]&65535)==64 && n%4==0 && (d[epoch]%64)==0 && d[30]==4096);
    ASSERT(data_l1==scratch && dirty_end<=zero_end && zero_end<=4096);
    // Restore the previous tag and initialize newly exposed words only.
    for(uint32_t z=0;z<dirty_end;z+=4)*reinterpret_cast<volatile uint32_t*>(data_l1+z)=0;
    for(uint32_t z=zero_end;z<n;z+=4)*reinterpret_cast<volatile uint32_t*>(data_l1+z)=0;
    if(n>zero_end)zero_end=n;
    dirty_end=0;
    if(p==0 && at==0){
     const InterleavedAddrGen<true> tags={.bank_base_address=d[29],.page_size=d[30]};
     const uint32_t off=d[epoch];
     if(d[31]){
      // Exact original typed identity words, scattered into the first
      // tile face according to the logical source row width. No FP arithmetic.
      const uint32_t tag_l1=meta_base+512;
      noc_async_read(get_noc_addr(off/4096,tags)+(off%4096),tag_l1,64);noc_async_read_barrier();
      const uint32_t item=page/1024,columns=d[31];ASSERT(item==2||item==4);
      const uint32_t words=d[28]>>16;ASSERT(words==11||words==12);
      dirty_end=16*16*item; // All scattered words lie in the first face.
      for(uint32_t i=0;i<words;++i){const uint32_t row=i/columns,col=i%columns;
       ASSERT(row<16&&col<16);const uint32_t physical=row*16+col;
       if(item==2)*reinterpret_cast<volatile uint16_t*>(data_l1+physical*2)=*reinterpret_cast<volatile uint16_t*>(tag_l1+i*2);
       else *reinterpret_cast<volatile uint32_t*>(data_l1+physical*4)=*reinterpret_cast<volatile uint32_t*>(tag_l1+i*4);
      }
     }else{noc_async_read(get_noc_addr(off/4096,tags)+(off%4096),data_l1,64);noc_async_read_barrier();dirty_end=64;}
    }
   }else{
    // The ordinary transfer can overwrite any part of the shared scratch.
    dirty_end=zero_end=0;
    noc_async_read(source_noc,data_l1,n);noc_async_read_barrier();
   }
   noc_async_write(data_l1,destination_noc,n);
   // Successive, disjoint full pages after the prefix all read the same
   // immutable zero bytes. Bound outstanding writes to one DRAM stripe.
   // Drain the tagged page, copies, multi-chunk rows and each worker's
   // final page before scratch, metadata or descriptor ownership changes.
   if(d[28] && p>0 && page<=4096 && pages-p>workers &&
      ++pending_zero_writes<NUM_DRAM_BANKS)continue;
   noc_async_write_barrier();
   pending_zero_writes=0;
  }
 }
 cb_push_back(0,1);cb_wait_front(0,1);cb_pop_front(0,1);
 cb_push_back(1,1);cb_wait_front(1,1);cb_pop_front(1,1);
}
)KERNEL";
const std::string commit_source=R"KERNEL(
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 if(!get_arg_val<uint32_t>(4))return;
 const uint32_t loss_addr=get_arg_val<uint32_t>(0),loss_page=get_arg_val<uint32_t>(1),epoch_addr=get_arg_val<uint32_t>(2),ledger_addr=get_arg_val<uint32_t>(3);
 const uint32_t epochs=get_arg_val<uint32_t>(5);
 const InterleavedAddrGen<true> counter={.bank_base_address=epoch_addr,.page_size=4096};
 const InterleavedAddrGen<true> ledger={.bank_base_address=ledger_addr,.page_size=4096};
 const InterleavedAddrGen<true> loss={.bank_base_address=loss_addr,.page_size=loss_page};
 cb_reserve_back(0,1);constexpr uint32_t read_mask=NOC_DRAM_READ_ALIGNMENT_BYTES-1,write_mask=NOC_DRAM_WRITE_ALIGNMENT_BYTES-1;
 const uint32_t scratch=(get_write_ptr(0)+read_mask)&~read_mask;
 const uint64_t counter_noc=get_noc_addr(0,counter),loss_noc=get_noc_addr(0,loss);
 const uint32_t counter_l1=scratch+128+(uint32_t(counter_noc)&read_mask),loss_l1=scratch+(uint32_t(loss_noc)&read_mask);
 noc_async_read(counter_noc,counter_l1,4);noc_async_read_barrier();
 const uint32_t epoch=*reinterpret_cast<volatile uint32_t*>(counter_l1);ASSERT(epoch<epochs);
 noc_async_read(loss_noc,loss_l1,4);noc_async_read_barrier();
 const uint64_t ledger_noc=get_noc_addr(0,ledger)+epoch*64;
 ASSERT(((loss_l1^uint32_t(ledger_noc))&write_mask)==0);
 noc_async_write(loss_l1,ledger_noc,4);noc_async_write_barrier();
 *reinterpret_cast<volatile uint32_t*>(counter_l1)=epoch+1;
 noc_async_write(counter_l1,counter_noc,4);noc_async_write_barrier();
 cb_push_back(0,1);cb_wait_front(0,1);cb_pop_front(0,1);
}
)KERNEL";
class EpochIO {
 const uint32_t groups;uint64_t capacity;
 MeshDevice* mesh;uint32_t epochs;std::vector<uint32_t> table_words;
 bool expanded_epochs=false;
 uint32_t window_epochs=0,window_start=0,window_count=0;
 bool input_editing=false,input_drained=true;
 std::shared_ptr<MeshBuffer> input_control;
 std::shared_ptr<MeshBuffer> table,counter,ledger;
 struct Work {std::unique_ptr<MeshWorkload> workload;KernelHandle kernel;CoreCoord core;};
 std::vector<Work> transfers,commits;std::vector<std::vector<Transfer>> pending;
 std::shared_ptr<MeshBuffer> buffer(uint64_t bytes){DeviceLocalBufferConfig local;local.page_size=4096;local.buffer_type=BufferType::DRAM;
  bytes=(bytes+32767)/32768*32768;return MeshBuffer::create(ReplicatedBufferConfig{.size=bytes},local,mesh);}
 void write(MeshBuffer&b,const std::vector<uint32_t>&data){require(data.size()*4==b.size(),"epoch table upload extent");
  tt::tt_metal::detail::WriteToBuffer(*b.get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(data.data()),data.size()*4));}
 std::string transfer_kernel()const{
  if(!expanded_epochs)return transfer_source;
  // One bounded128-byte descriptor read per transfer, as in the accepted
  // layout. Longer runs select a per-epoch row instead of growing L1 scratch
  // or adding a second source-address read on the training critical path.
  std::string code=transfer_source;
  auto replace_once=[&](const std::string&old,const std::string&value){auto at=code.find(old);require(at!=std::string::npos&&code.find(old,at+old.size())==std::string::npos,"epoch descriptor kernel source changed");code.replace(at,old.size(),value);};
  replace_once("const uint32_t offset=4096+di*128;","const uint32_t offset=4096+(epoch*get_arg_val<uint32_t>(7)+di)*128;");
  for(size_t at=0;(at=code.find("d[epoch]",at))!=std::string::npos;at+=4)code.replace(at,8,"d[0]");
  if(window_epochs){
   native_input_window::replace_once(code,"ASSERT(epoch<epochs);","ASSERT(epoch<epochs);"+native_input_window::device_guard(8,9,"meta_base"));
   native_input_window::replace_once(code,"(epoch*get_arg_val<uint32_t>(7)+di)","(input_slot*get_arg_val<uint32_t>(7)+di)");
  }
  return code;
 }
 std::string commit_kernel()const{
  if(!expanded_epochs)return commit_source;
  std::string code=commit_source;const std::string old="const uint64_t ledger_noc=get_noc_addr(0,ledger)+epoch*64;";
  auto at=code.find(old);require(at!=std::string::npos,"epoch commit ledger source changed");
  code.replace(at,old.size(),"const uint32_t ledger_offset=epoch*64;const uint64_t ledger_noc=get_noc_addr(ledger_offset/4096,ledger)+(ledger_offset%4096);");
  if(window_epochs){
   native_input_window::replace_once(code,"ASSERT(epoch<epochs);","ASSERT(epoch<epochs);"+native_input_window::device_guard(6,7,"scratch"));
   native_input_window::replace_once(code,"ledger_offset=epoch*64","ledger_offset=input_slot*64");
  }
  return code;
 }
 std::vector<uint32_t> transfer_args(uint32_t group,uint32_t worker,uint32_t workers,bool enabled)const{
  std::vector<uint32_t>out={uint32_t(table->address()),uint32_t(counter->address()),group,worker,workers,uint32_t(enabled),epochs};
  if(expanded_epochs)out.push_back(uint32_t(capacity));if(window_epochs){out.push_back(uint32_t(input_control->address()));out.push_back(window_epochs);}return out;
 }
 Work make_commit(){auto p=CreateProgram();CoreCoord core{0,0};CreateCircularBuffer(p,core,CircularBufferConfig(8192,{{0,tt::DataFormat::Float32}}).set_page_size(0,8192));
  auto k=CreateKernelFromString(p,commit_kernel(),core,DataMovementConfig{.processor=DataMovementProcessor::RISCV_0,.noc=NOC::NOC_0});
  auto args=std::vector<uint32_t>{0,2048,uint32_t(counter->address()),uint32_t(ledger->address()),0,epochs};
  if(window_epochs){args.push_back(uint32_t(input_control->address()));args.push_back(window_epochs);}SetRuntimeArgs(p,k,core,args);
  auto w=std::make_unique<MeshWorkload>();w->add_program(MeshCoordinateRange(MeshCoordinate(0,0),MeshCoordinate(0,0)),std::move(p));return {std::move(w),k,core};}
public:
 EpochIO(MeshDevice*m,uint32_t n,uint64_t descriptor_capacity,uint32_t transfer_groups=9,uint32_t commit_count=2,uint32_t bounded_input_epochs=0,std::shared_ptr<MeshBuffer> shared_input_control={}):groups(transfer_groups),capacity(descriptor_capacity),mesh(m),epochs(n),pending(groups){
  window_epochs=bounded_input_epochs;require(!window_epochs||(window_epochs<=n&&window_epochs>0),"bounded input window extent");
  require(groups>0&&uint64_t(groups)*2<=1024&&commit_count>0,"epoch group/header/commit extent");
  require(n>0&&uint64_t(n)*64<=UINT32_MAX,"epoch ledger physical byte extent overflow");
  expanded_epochs=n>24||window_epochs;const uint64_t rows=window_epochs?window_epochs:(expanded_epochs?n:1);
  require(capacity>0&&capacity<=(UINT32_MAX-4096ULL)/(128*rows),"physical control descriptor byte extent overflow");
  require(mesh->num_dram_channels()==8,"epoch table physical8bank layout");
  table=buffer(4096+capacity*128*rows);counter=buffer(32768);ledger=buffer(std::max<uint64_t>(32768,uint64_t(window_epochs?window_epochs:n)*64));
  if(window_epochs){input_control=shared_input_control?shared_input_control:buffer(32768);require(input_control->size()==32768&&input_control->address()<=UINT32_MAX,"shared input control physical extent");if(!shared_input_control)write(*input_control,std::vector<uint32_t>(8192,0));}table_words.resize(table->size()/4,0);
  write(*table,table_words);write(*counter,std::vector<uint32_t>(8192,0));write(*ledger,std::vector<uint32_t>(ledger->size()/4,0x7fc01234u));
  const auto grid=mesh->compute_with_storage_grid_size();const CoreRange cores({0,0},{grid.x-1,grid.y-1});
  for(uint32_t g=0;g<groups;++g){auto p=CreateProgram();
   CreateCircularBuffer(p,cores,CircularBufferConfig(8192,{{0,tt::DataFormat::Float32}}).set_page_size(0,8192));
   CreateCircularBuffer(p,cores,CircularBufferConfig(4096,{{1,tt::DataFormat::Float32}}).set_page_size(1,4096));
   auto k=CreateKernelFromString(p,transfer_kernel(),cores,DataMovementConfig{.processor=DataMovementProcessor::RISCV_0,.noc=NOC::NOC_0});
   for(uint32_t y=0;y<grid.y;++y)for(uint32_t x=0;x<grid.x;++x)SetRuntimeArgs(p,k,CoreCoord{x,y},transfer_args(g,y*grid.x+x,grid.x*grid.y,false));
   auto w=std::make_unique<MeshWorkload>();w->add_program(MeshCoordinateRange(MeshCoordinate(0,0),MeshCoordinate(0,0)),std::move(p));transfers.push_back({std::move(w),k,{0,0}});
  }
  for(uint32_t index=0;index<commit_count;++index)commits.push_back(make_commit());
  // Real code initialization only: disabled programs cannot read/mutate any
  // numerical state. Later capture changes runtime arguments,not code.
  for(auto&w:transfers)EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*w.workload,false);
  for(auto&w:commits)EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*w.workload,false);
  Finish(mesh->mesh_command_queue(uint8_t(0)));
 }
 void set_group(uint32_t i,std::vector<Transfer>v){require(i<groups,"unplanned epoch transfer group");pending[i]=std::move(v);}
 void enqueue_group(uint32_t group){require(group<groups,"epoch group bounds");auto&w=transfers[group];auto grid=mesh->compute_with_storage_grid_size();
  auto&program=w.workload->get_programs().begin()->second;
  for(uint32_t y=0;y<grid.y;++y)for(uint32_t x=0;x<grid.x;++x)SetRuntimeArgs(program,w.kernel,CoreCoord{x,y},transfer_args(group,y*grid.x+x,grid.x*grid.y,true));
  EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*w.workload,false);
 }
 void enqueue_commit(uint32_t which,Physical loss){require(which<commits.size(),"unplanned loss commit");auto&w=commits[which];
  auto&program=w.workload->get_programs().begin()->second;auto args=std::vector<uint32_t>{loss.address,loss.page,uint32_t(counter->address()),uint32_t(ledger->address()),1,epochs};
  if(window_epochs){args.push_back(uint32_t(input_control->address()));args.push_back(window_epochs);}SetRuntimeArgs(program,w.kernel,w.core,args);
  EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*w.workload,false);
 }
 void seal_and_upload(){const uint32_t storage_epochs=window_epochs?window_epochs:epochs;uint32_t at=0;
  std::vector<Physical> dests;
  for(uint32_t g=0;g<groups;++g){table_words[g*2]=at;table_words[g*2+1]=pending[g].size();
   for(const auto&t:pending[g]){require(at<capacity,"epoch descriptor capacity");
    if(expanded_epochs){
     const auto&dst=t.destination;
     uint32_t write_pages=dst.pages;
     if(t.prefix_bytes){const auto&s=t.prefix_tape;
      require(t.prefix_bytes==64&&t.sources.empty()&&t.prefix_offsets.size()==storage_epochs,"compact prefix descriptor/source generations");
      require(s.owner&&same(s,physical(s.owner))&&s.page==4096&&!overlap(s,dst)&&dst.owner&&same(dst,physical(dst.owner)),"compact prefix physical extent or alias");
      validate_compact_reset_page(t);
      write_pages=compact_reset_write_pages(t);
     }else{require(t.prefix_rows==0&&t.prefix_columns==0&&!t.row_major_reset_rows,"copy descriptor cannot declare compact geometry");require(!t.sources.empty()&&(t.sources.size()==1||t.sources.size()==storage_epochs),"epoch descriptor source generations");}
     for(uint32_t epoch=0;epoch<storage_epochs;++epoch){
      const uint64_t base=1024+(uint64_t(epoch)*capacity+at)*32;
      if(t.prefix_bytes){const auto off=t.prefix_offsets.at(epoch);const auto&s=t.prefix_tape;
       require(off%64==0&&uint64_t(off)+64<=s.bytes,"compact prefix tape bounds/alignment");
     if(t.prefix_columns){
      require(t.prefix_rows>0&&t.prefix_rows<=UINT32_MAX-31&&t.prefix_columns<=UINT32_MAX-31,
              "padded compact logical geometry overflow");
      require((t.prefix_words==11||t.prefix_words==12)&&uint64_t(t.prefix_rows)*t.prefix_columns>=t.prefix_words,"padded compact source signature does not fit");
      const uint64_t tiles=uint64_t((t.prefix_rows+31)/32)*((t.prefix_columns+31)/32);
      require(tiles<=UINT64_MAX/dst.page&&tiles*dst.page==dst.bytes,
              "padded compact physical tile extent mismatch");
      table_words[base+31]=t.prefix_columns;
     }else require(t.prefix_rows==0&&t.prefix_words==0,"padded compact rows/words require columns");
       table_words.at(base)=off;table_words.at(base+28)=64|(t.prefix_words<<16);table_words.at(base+29)=s.address;table_words.at(base+30)=s.page;
      }else{const auto&s=t.sources.at(t.sources.size()==1?0:epoch);
       require(s.page==dst.page&&s.pages==dst.pages&&s.bytes==dst.bytes,"epoch physical transfer ABI");require(!overlap(s,dst),"immutable epoch source overlaps destination");require((s.address%16)==(dst.address%16),"NoC byte-copy write endpoint alignment");
       table_words.at(base)=s.address;
      }
      table_words.at(base+24)=dst.address;table_words.at(base+25)=dst.page;table_words.at(base+26)=write_pages;table_words.at(base+27)=t.minimum_epoch;
     }
     ++at;continue;
    }
    const auto&dst=t.destination;const uint32_t base=1024+at*32;
    uint32_t write_pages=dst.pages;
    table_words[base+28]=0;table_words[base+29]=0;table_words[base+30]=0;table_words[base+31]=0;
    if(t.prefix_bytes){
     require(t.prefix_bytes==64 && t.sources.empty() && t.prefix_offsets.size()==epochs,"compact prefix descriptor/source generations");
     const auto&s=t.prefix_tape;
     require(s.owner && same(s,physical(s.owner)) && s.page==4096 && !overlap(s,dst) && dst.owner && same(dst,physical(dst.owner)),"compact prefix physical extent or alias");
     validate_compact_reset_page(t);
     write_pages=compact_reset_write_pages(t);
     for(uint32_t e=0;e<24;++e){auto off=t.prefix_offsets.at(std::min(e,epochs-1));require(off%64==0 && uint64_t(off)+64<=s.bytes,"compact prefix tape bounds/alignment");table_words[base+e]=off;}
     if(t.prefix_columns){
      require(t.prefix_rows>0&&t.prefix_rows<=UINT32_MAX-31&&t.prefix_columns<=UINT32_MAX-31,
              "padded compact logical geometry overflow");
      require((t.prefix_words==11||t.prefix_words==12)&&uint64_t(t.prefix_rows)*t.prefix_columns>=t.prefix_words,"padded compact source signature does not fit");
      const uint64_t tiles=uint64_t((t.prefix_rows+31)/32)*((t.prefix_columns+31)/32);
      require(tiles<=UINT64_MAX/dst.page&&tiles*dst.page==dst.bytes,
              "padded compact physical tile extent mismatch");
      table_words[base+31]=t.prefix_columns;
     }else require(t.prefix_rows==0&&t.prefix_words==0,"padded compact rows/words require columns");
     table_words[base+28]=64|(t.prefix_words<<16);table_words[base+29]=s.address;table_words[base+30]=s.page;
    }else{
     require(t.prefix_rows==0&&t.prefix_columns==0&&!t.row_major_reset_rows,"copy descriptor cannot declare compact geometry");
     require(!t.sources.empty()&&(t.sources.size()==1||t.sources.size()==epochs),"epoch descriptor source generations");
     for(uint32_t e=0;e<24;++e){auto&s=t.sources.size()==1?t.sources[0]:t.sources.at(std::min(e,epochs-1));
      require(s.page==dst.page&&s.pages==dst.pages&&s.bytes==dst.bytes,"epoch physical transfer ABI");require(!overlap(s,dst),"immutable epoch source overlaps destination");require((s.address%16)==(dst.address%16),"NoC byte-copy write endpoint alignment");table_words[base+e]=s.address;}
    }
    table_words[base+24]=dst.address;table_words[base+25]=dst.page;table_words[base+26]=write_pages;table_words[base+27]=t.minimum_epoch;++at;
   }
  }write(*table,table_words);Finish(mesh->mesh_command_queue(uint8_t(0)));
 }
 // Ring refill is legal only at a complete update I/O boundary. The same
 // counter, phi, RNG and numerical owners survive every refill. No reset/reinit.
 void begin_input_window(uint32_t first,uint32_t count){
  require(window_epochs&&count>0&&count<=window_epochs&&first<=epochs-count&&input_drained&&!input_editing,"input ring outstanding generation or window extent");
  Finish(mesh->mesh_command_queue(uint8_t(0)));
  require(read_counter()==first,"input refill before real CQ completion or wrong global epoch");
  window_start=first;window_count=count;input_editing=true;
 }
 void publish_input_window(uint32_t first,uint32_t count,uint64_t generation){
  require(input_editing&&first==window_start&&count==window_count&&generation>0&&generation<=UINT32_MAX,"input ring readiness generation");
  // Every prior write (tokens, exact physical inputs, source tags) completes
  // before readiness is published. The subsequent FetchQ gate remains closed.
  Finish(mesh->mesh_command_queue(uint8_t(0)));
  require(read_counter()==first,"input publication altered source update clock");
  std::vector<uint32_t> words(8192,0);words[0]=0x49313157u;words[1]=window_epochs;
  words[2]=first;words[3]=count;words[4]=uint32_t(generation);words[5]=1;
  write(*input_control,words);Finish(mesh->mesh_command_queue(uint8_t(0)));
  input_editing=false;input_drained=false;
 }
 void retire_input_window(){
  require(window_epochs&&!input_editing&&!input_drained&&read_counter()==window_start+window_count,"input ring retirement before completed device update window");
  input_drained=true;
 }
 uint32_t input_window_control_address()const{return input_control?uint32_t(input_control->address()):0;}
 uint32_t input_window_slots()const{return window_epochs;}
 std::vector<uint32_t> read_ledger(){
  if(window_epochs)require(!input_editing&&!input_drained&&read_counter()==window_start+window_count,"rolling loss read before complete CQ window");
  std::vector<uint32_t>v(ledger->size()/4);tt::tt_metal::detail::ReadFromBuffer(*ledger->get_reference_buffer(),reinterpret_cast<uint8_t*>(v.data()));
  std::vector<uint32_t> out;if(window_epochs){for(uint32_t e=window_start;e<window_start+window_count;++e)out.push_back(v[(e%window_epochs)*16]);}
  else for(uint32_t e=0;e<epochs;++e)out.push_back(v[e*16]);return out;
 }
 uint32_t read_counter(){std::vector<uint32_t>v(8192);tt::tt_metal::detail::ReadFromBuffer(*counter->get_reference_buffer(),reinterpret_cast<uint8_t*>(v.data()));return v[0];}
 uint32_t counter_address()const{return counter->address();}
 const Buffer& physical_counter_owner()const{return *counter->get_reference_buffer();}
 uint64_t control_owner_bytes()const{return table->size()+counter->size()+ledger->size()+(input_control?input_control->size():0);}
};
}

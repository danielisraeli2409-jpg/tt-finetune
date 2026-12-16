// Experimental globally-owned interleaved DRAM workspace. Every segment is
// reserved from the actual Mesh allocator. Serial GO completion epochs and
// original source last-use cuts,not HOST submission return,justify slot reuse.
#pragma once
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <algorithm>
#include <map>
#include <array>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
#include <cstdlib>
#include <cstring>
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/mesh_device.hpp>
#endif
namespace experimental_device_phase {
class OwnedWorkspaceArena {
 using Buffer=tt::tt_metal::Buffer;
 struct Span {uint64_t offset,bytes;};
 struct Segment {std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> owner;uint64_t bytes,high_water=0;std::vector<Span> free;};
 struct Live {size_t segment;Span span;uint64_t generation;uint64_t extent;};
 std::vector<Segment> segments_;
 tt::tt_metal::distributed::MeshDevice* mesh_;void* allocator_;uint32_t banks_;tt::tt_metal::BufferType pool_;
 uint64_t epoch_=0,allocations_=0,retirements_=0,live_bytes_=0,peak_live_bytes_=0;
 uint64_t large_high_threshold_=0;
 std::thread::id compiler_thread_=std::this_thread::get_id();
 std::map<Buffer*,Live> live_;bool in_flight_=false;
 // Diagnostic metadata only: emitted during graph construction,never after
 // launch. Real allocator requests/addresses/lifetimes are unchanged.
 using Receipt=std::array<uint64_t,13>;
 std::vector<Receipt> receipts_;
 std::vector<std::array<uint64_t,5>> offset_plan_;uint64_t offset_checks_=0;
 std::map<std::string,uint64_t> block_ids_;
 uint64_t receipt_block_=0,receipt_step_=0,receipt_event_=0,receipt_binary_=0;
 void receipt(uint64_t kind,uint64_t cell,uint64_t generation,uint64_t address,uint64_t bytes,uint64_t requested,uint64_t alignment,uint64_t segment){
  need(!in_flight_,"allocation receipt attempted while device execution is live");
  need(receipts_.size()<2000000,"bounded allocation receipt capacity exceeded");
  receipts_.push_back({kind,receipt_block_,receipt_step_,receipt_event_,receipt_binary_,cell,generation,address,bytes,requested,alignment,segment,epoch_});
 }

 void need(bool b,const char*s)const{if(!b)throw std::runtime_error(s);}
 void thread()const{need(std::this_thread::get_id()==compiler_thread_,"workspace allocation from unplanned HOST thread");}
 static uint64_t up(uint64_t x,uint64_t a){return (x+a-1)/a*a;}
public:
 OwnedWorkspaceArena(tt::tt_metal::distributed::MeshDevice* mesh,uint32_t banks,uint64_t bytes,tt::tt_metal::BufferType pool=tt::tt_metal::BufferType::DRAM):
  mesh_(mesh),allocator_(mesh->allocator_impl().get()),banks_(banks),pool_(pool){need(banks>0,"workspace bank count");need(pool==tt::tt_metal::BufferType::DRAM||pool==tt::tt_metal::BufferType::L1,"unqualified workspace memory domain");add_segment(bytes);}
 void add_segment(uint64_t bytes){
  thread();need(!in_flight_&&live_.empty(),"workspace segments must be owned before graph construction");
  need(bytes>0&&bytes%4096==0,"owned segment must be bank aligned");
  tt::tt_metal::distributed::DeviceLocalBufferConfig local;local.page_size=4096;local.buffer_type=pool_;
  auto owner=tt::tt_metal::distributed::MeshBuffer::create(tt::tt_metal::distributed::ReplicatedBufferConfig{.size=banks_*bytes},local,mesh_);
  need(owner->get_backing_buffer()!=nullptr,"segment needs actual owning MeshBuffer reservation");
  const uint64_t actual=owner->get_backing_buffer()->aligned_size_per_bank();need(actual==bytes,"segment bank allocation differs from requested capacity");
  for(const auto& segment:segments_)need(!(owner->address()<segment.owner->address()+segment.bytes&&segment.owner->address()<owner->address()+actual),"owned workspace segments overlap");
  segments_.push_back(Segment{std::move(owner),actual,0,{{0,actual}}});
 }
 void set_large_high_placement(uint64_t threshold){
  thread();need(pool_==tt::tt_metal::BufferType::DRAM&&allocations_==0&&!in_flight_&&
   threshold>0&&threshold%4096==0,"size-oriented placement requires a fresh DRAM arena");
  large_high_threshold_=threshold;
 }
 void set_offset_plan(std::vector<std::array<uint64_t,5>> rows,const std::vector<uint64_t>& capacities){
  thread();need(pool_==tt::tt_metal::BufferType::DRAM&&!in_flight_&&live_.empty()&&allocations_==0,"offset plan must precede DRAM graph allocation");
  need(!rows.empty()&&rows.size()<2000000&&capacities.size()==segments_.size(),"offset plan schema mismatch");
  for(size_t i=0;i<capacities.size();++i)need(capacities[i]==segments_[i].bytes,"offset plan capacity mismatch");
  for(size_t i=0;i<rows.size();++i){const auto&p=rows[i];need(p[0]==i+1&&p[1]>0&&p[2]>0&&p[3]<segments_.size(),"offset request schema mismatch");
   need(p[4]%p[2]==0&&p[4]<=segments_[p[3]].bytes&&p[1]<=segments_[p[3]].bytes-p[4],"offset plan outside owned/aligned root");}
  offset_plan_=std::move(rows);
 }
 void verify_metadata_drain(bool discard_scope_offsets=false){
  thread();need(!in_flight_&&live_.empty()&&live_bytes_==0&&allocations_==retirements_&&
   (discard_scope_offsets||(offset_plan_.empty()&&offset_checks_==0)),"metadata preparation still owns recording workspace");
  for(auto& segment:segments_){
   need(segment.free.size()==1&&segment.free[0].offset==0&&segment.free[0].bytes==segment.bytes,
    "metadata preparation did not return the full workspace span");
  }
 }
 void finish_metadata_observation(bool discard_scope_offsets=false){
  verify_metadata_drain(discard_scope_offsets);
  for(auto& segment:segments_)segment.high_water=0;
  offset_plan_.clear();offset_checks_=0;
  allocations_=0;retirements_=0;peak_live_bytes_=0;receipts_.clear();block_ids_.clear();
  receipt_block_=receipt_step_=receipt_event_=receipt_binary_=0;
 }
 void release_metadata_segments(){
  finish_metadata_observation();
  segments_.clear();
  large_high_threshold_=0;
 }
 uint64_t offset_plan_size()const{return offset_plan_.size();}
 uint64_t offset_plan_checks()const{return offset_checks_;}
 void serial_completion_epoch(uint64_t epoch){thread();need(!in_flight_&&epoch>=epoch_,"invalid device serial completion epoch");epoch_=epoch;}
 uint64_t allocate(void* allocator,Buffer* buffer){
  thread();need(!in_flight_,"HOST workspace allocation during execution");
  need(allocator==allocator_&&buffer->device()==mesh_,"workspace belongs to another allocator/device");
  if(buffer->buffer_type()!=pool_||tt::tt_metal::is_sharded(buffer->buffer_layout())){std::ostringstream e;e<<"unlowered workspace layout/type;expected_pool="<<int(pool_)<<";actual_pool="<<int(buffer->buffer_type())<<";layout="<<int(buffer->buffer_layout())<<";bytes="<<buffer->size()<<";page="<<buffer->page_size();throw std::runtime_error(e.str());}
  need(!live_.count(buffer),"duplicate live buffer identity");
  const uint64_t alignment=std::lcm(uint64_t(4096),uint64_t(buffer->alignment()));
  const uint64_t extent=up(buffer->aligned_size_per_bank(),alignment);need(extent>0,"empty workspace allocation");
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
  // Disjoint *keys* for the metadata-only operation walk. They are never
  // storage. Preserve actual rounded extents for the lifetime solver and
  // re-record its result with real offsets before any physical admission.
  need(tt::tt_metal::experimental::get_mock_allocator(*mesh_) && offset_plan_.empty(),
       "symbolic discovery requires an unbound SDK mock");
  const uint64_t bytes=pool_==tt::tt_metal::BufferType::DRAM?alignment:extent;
#else
  const uint64_t bytes=extent;
#endif
  // Only physical DRAM placement changes. L1 and the default path retain
  // the original best-fit/high algorithm, extents, lifetimes and all guards.
  const char* placement=std::getenv("TT_FINETUNE_EXPERIMENTAL_WORKSPACE_PLACEMENT");
  need(!placement||std::strcmp(placement,"best_high")==0||std::strcmp(placement,"address_low")==0||std::strcmp(placement,"best_low")==0,"unknown experimental workspace placement");
  const bool address_low=pool_==tt::tt_metal::BufferType::DRAM&&placement&&std::strcmp(placement,"address_low")==0;
  const bool best_low=pool_==tt::tt_metal::BufferType::DRAM&&placement&&std::strcmp(placement,"best_low")==0;
  // Best fit across physical segments keeps large contiguous holes available.
  size_t chosen_segment=segments_.size(),chosen_free=0;uint64_t chosen_offset=0,best_waste=~uint64_t(0),total_free=0,largest=0;
  const bool planned=allocations_<offset_plan_.size();
  if(planned){const auto&p=offset_plan_.at(allocations_);
   need(p[0]==allocations_+1&&p[1]==bytes&&p[2]==alignment,"RECORDED_WORKSPACE_OFFSET_REQUEST_MISMATCH");
   const auto si=p[3],at=p[4];++offset_checks_;
   for(size_t k=0;k<segments_.size();++k)for(size_t i=0;i<segments_[k].free.size();++i){
    const auto span=segments_[k].free[i];total_free+=span.bytes;largest=std::max(largest,span.bytes);
    if(k==si&&at>=span.offset&&at<=span.offset+span.bytes&&bytes<=span.offset+span.bytes-at){chosen_segment=k;chosen_free=i;chosen_offset=at;}}
   need(chosen_segment<segments_.size(),"RECORDED_WORKSPACE_OFFSET_NOT_CURRENTLY_FREE;NO_ALIAS_PERMISSION");
  }else
  for(size_t si=0;si<segments_.size();++si)for(size_t i=0;i<segments_[si].free.size();++i){
   const auto span=segments_[si].free[i];total_free+=span.bytes;largest=std::max(largest,span.bytes);
   // Same best-fit selection, but place at the highest aligned address.
   // This is a physical placement decision only; request sizes, generations,
   // retirement epochs, arena owners and all capacity guards stay unchanged.
   if(bytes>span.bytes)continue;
   const bool low=large_high_threshold_?bytes<large_high_threshold_:address_low||best_low;
   const auto offset=low?up(span.offset,alignment):(span.offset+span.bytes-bytes)/alignment*alignment;
   if(offset<span.offset||offset>span.offset+span.bytes||bytes>span.offset+span.bytes-offset)continue;
   const auto waste=address_low&&!large_high_threshold_?uint64_t(segments_[si].owner->address())+offset:span.bytes-bytes;if(waste<best_waste){best_waste=waste;chosen_segment=si;chosen_free=i;chosen_offset=offset;}
  }
  if(chosen_segment==segments_.size()){
   std::ostringstream out;out<<"OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM"
    <<";requested_global_bytes="<<buffer->size()<<";requested_aligned_per_bank="<<bytes<<";alignment="<<alignment
    <<";reserved_per_bank="<<reserved_global_bytes()/banks_<<";free_per_bank="<<total_free<<";largest_free_per_bank="<<largest
    <<";live_per_bank="<<live_bytes_<<";banks="<<banks_<<";segments="<<segments_.size()<<";live_buffers="<<live_.size()<<";serial_epoch="<<epoch_;
   throw std::runtime_error(out.str());
  }
  auto& segment=segments_[chosen_segment];const auto span=segment.free[chosen_free];segment.free.erase(segment.free.begin()+chosen_free);
  if(chosen_offset>span.offset)segment.free.push_back({span.offset,chosen_offset-span.offset});
  if(chosen_offset+bytes<span.offset+span.bytes)segment.free.push_back({chosen_offset+bytes,span.offset+span.bytes-chosen_offset-bytes});
  live_.emplace(buffer,Live{chosen_segment,Span{chosen_offset,bytes},allocations_+1,extent});++allocations_;live_bytes_+=extent;peak_live_bytes_=std::max(peak_live_bytes_,live_bytes_);
  receipt(0,~uint64_t(0),allocations_,segment.owner->address()+chosen_offset,extent,buffer->aligned_size_per_bank(),alignment,chosen_segment);
  segment.high_water=std::max(segment.high_water,chosen_offset+bytes);return segment.owner->address()+chosen_offset;
 }
 bool retire(Buffer* buffer){
  auto it=live_.find(buffer);if(it==live_.end())return false;thread();need(!in_flight_,"workspace retired before terminal device completion");
  auto& segment=segments_[it->second.segment];
  receipt(1,~uint64_t(0),it->second.generation,segment.owner->address()+it->second.span.offset,it->second.extent,buffer->aligned_size_per_bank(),0,it->second.segment);
  segment.free.push_back(it->second.span);live_bytes_-=it->second.extent;live_.erase(it);++retirements_;
  std::sort(segment.free.begin(),segment.free.end(),[](auto a,auto b){return a.offset<b.offset;});
  std::vector<Span> joined;for(auto span:segment.free){if(!joined.empty()&&joined.back().offset+joined.back().bytes==span.offset)joined.back().bytes+=span.bytes;else joined.push_back(span);}segment.free=std::move(joined);return true;
 }
 bool overlaps(uint64_t lo,uint64_t bytes)const{for(const auto& s:segments_)if(lo<uint64_t(s.owner->address())+s.bytes&&s.owner->address()<lo+bytes)return true;return false;}
 void launch(){thread();need(live_.empty()&&!in_flight_,"workspace not sealed or duplicate launch");in_flight_=true;}
 void terminal_device_completion(){thread();in_flight_=false;}
 uint64_t allocations()const{return allocations_;}uint64_t retirements()const{return retirements_;}
 uint64_t high_water_global_bytes()const{uint64_t total=0;for(const auto& s:segments_)total+=s.high_water;return total*banks_;}
 uint64_t reserved_global_bytes()const{uint64_t total=0;for(const auto& s:segments_)total+=s.bytes;return total*banks_;}
 uint64_t peak_live_global_bytes()const{return peak_live_bytes_*banks_;}
 std::vector<std::pair<uint64_t,uint64_t>> used_spans()const{std::vector<std::pair<uint64_t,uint64_t>> out;for(const auto& s:segments_)out.emplace_back(s.owner->address(),s.high_water);return out;}
 std::vector<std::pair<uint64_t,uint64_t>> reserved_spans()const{std::vector<std::pair<uint64_t,uint64_t>> out;for(const auto& s:segments_)out.emplace_back(s.owner->address(),s.bytes);return out;}
 std::vector<uint64_t> live_generations()const{
  std::vector<uint64_t> keys;keys.reserve(live_.size());
  for(const auto& entry:live_)keys.push_back(entry.second.generation);
  std::sort(keys.begin(),keys.end());return keys;
 }
 bool all_logical_wrappers_retired()const{return live_.empty();}
 void tag_receipt(const char* block,uint64_t step,uint64_t event,uint64_t binary){
  thread();need(!in_flight_,"HOST receipt tag on training critical path");
  auto[it,inserted]=block_ids_.emplace(std::string(block),block_ids_.size()+1);
  receipt_block_=it->second;receipt_step_=step;receipt_event_=event;receipt_binary_=binary;
 }
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
 // Only unbound DRAM discovery uses address keys. Resolve views to the
 // owning generation before comparing ranges. No key grants physical storage.
 uint64_t symbolic_generation(Buffer* buffer,uint64_t& segment)const{
   thread();need(!in_flight_&&pool_==tt::tt_metal::BufferType::DRAM,
                 "symbolic generation outside DRAM discovery");
   const uint64_t address=buffer->address(),extent=buffer->aligned_size_per_bank();
   uint64_t generation=0;size_t matches=0;
   auto parent=buffer->root_buffer();
   const uint64_t key=parent->address();
   for(const auto&[ptr,live]:live_){
    const uint64_t base=segments_[live.segment].owner->address()+live.span.offset;
    if(key!=base)continue;
    need(address>=key&&extent>0&&extent<=live.extent&&address-key<=live.extent-extent,
         "symbolic alias escapes actual owning extent");
    generation=live.generation;segment=live.segment;++matches;
   }
   need(matches<=1&&(matches==1||!overlaps(key,1)),"unresolved symbolic cell generation");
   return generation;
 }
#endif
 void bind_receipt(uint64_t cell,Buffer* buffer){
  thread();need(!in_flight_,"HOST cell receipt on training critical path");
  if(!buffer)return;
  const uint64_t address=buffer->address(),extent=buffer->aligned_size_per_bank();
  uint64_t generation=0,segment=~uint64_t(0);size_t matches=0;
#ifdef TT_FINETUNE_SYMBOLIC_WORKSPACE
  if(pool_==tt::tt_metal::BufferType::DRAM){
   generation=symbolic_generation(buffer,segment);
   receipt(2,cell,generation,address,extent,extent,buffer->alignment(),segment);
   return;
  }
#endif
  for(const auto&[ptr,live]:live_){const uint64_t base=segments_[live.segment].owner->address()+live.span.offset;
   if(extent>0&&address>=base&&extent<=live.extent&&address-base<=live.extent-extent){generation=live.generation;segment=live.segment;++matches;}}
  need(matches<=1,"ambiguous live backing generation in allocation receipt");
  receipt(2,cell,generation,address,extent,extent,buffer->alignment(),segment);
 }
 uint64_t source_allocation_generation(Buffer* buffer)const{
  thread();need(!in_flight_,"source generation query after launch");
  auto it=live_.find(buffer);return it==live_.end()?0:it->second.generation;
 }
 const auto& receipts()const{return receipts_;}
 const auto& receipt_blocks()const{return block_ids_;}

};
}

// Candidate I11 adapter for existing retained EpochIO/Lookup/recorded Native bodies.
// Never selected by default. This header does not implement a training engine.
#pragma once
#include "native_input_window.hpp"
#include "native_epoch_counter_owner8544.hpp"
#include "frozen_embedding_signed_zero_rows12806.hpp"
#include <functional>
#include <map>
#include <set>

namespace native_input_window {
using namespace tt::tt_metal;
using namespace tt::tt_metal::distributed;
struct Counters {uint64_t submissions=0,allocations=0,retirements=0;
 bool operator==(const Counters&)const=default;};
struct Hooks {
 // These are the EXISTING retained Run/ready-gate functions. They never rebuild
 // a training object, restore a HOST state arena, select a new model or invoke
 // numerical operations. Input I/O is explicitly outside the execution window.
 std::function<Counters()> counters;
 std::function<uint32_t(uint32_t,uint32_t)> next_count;
 std::function<std::vector<uint32_t>(uint32_t)> active_physical_ports;
 std::function<uint32_t(uint32_t)> actual_input_id_ports;
 // Existing original source scalar/compact-prefix/ordinal recipes. All returned
 // buffers use the exact previously prepared physical source packing contract.
 // Storage survives this return until the NEXT control callback (copied here).
 std::function<std::vector<PhysicalPayload>(const std::vector<FrameClock>&)> original_control_payloads;
 std::function<void(uint32_t,uint32_t)> stage_closed_ready_gate;
 std::function<void()> launch_ready_gate;
 std::function<void(const std::vector<uint32_t>&)> observe_loss_words;
 std::function<void()> quarantine_runtime_owners;
};
struct InputOwner {
 uint32_t id=0;
 recurrent_device_phase::Physical physical{};
 std::shared_ptr<void> lifetime;
 std::string original_packing_authority;
 std::shared_ptr<Buffer> full_bank_view;
};
class MetalTransport {
 MeshDevice* mesh_;
 recurrent_device_phase::EpochIO& epoch_;
 frozen_device_lookup::Lookup* lookup_;
 Hooks hooks_;
 std::map<uint32_t,InputOwner> owners_;
 std::vector<uint32_t> token_words_;
 // Payload memory may be reused by the provider on its next callback. Retain
 // private bounded HOST copies through real upload completion.
 std::vector<std::vector<uint8_t>> uploads_;
 std::vector<std::shared_ptr<void>> live_input_owners_;
 uint32_t width_,first_=0,count_=0,uploaded_=0;
 uint64_t generation_=0;
 Counters io_before_;
 bool editing_=false,live_=false;
 std::vector<uint32_t> losses_;
 std::set<uint32_t> written_owners_;
 void queue_input_payload(const PhysicalPayload& payload){
   require(written_owners_.insert(payload.owner_id).second,"same physical input owner written twice in one live window;aggregate shared tags before one upload");
   auto& owner=owners_.at(payload.owner_id);
   require(recurrent_device_phase::same(owner.physical,recurrent_device_phase::physical(owner.physical.owner)),"input source generation moved after preparation");
   require(payload.bytes&&payload.byte_count==owner.physical.per_bank*8,"input payload must contain full original physical pages/padding");
   uploads_.emplace_back(payload.bytes,payload.bytes+payload.byte_count);const auto&copy=uploads_.back();
   live_input_owners_.push_back(owner.lifetime);
   tt::tt_metal::detail::WriteToBuffer(*owner.full_bank_view,ttsl::Span<const uint8_t>(copy.data(),copy.size()));
 }
 void unchanged()const{require(hooks_.counters()==io_before_,"input I/O performed numerical submission/allocation/retirement");}
public:
 MetalTransport(MeshDevice* mesh,recurrent_device_phase::EpochIO& epoch,
                frozen_device_lookup::Lookup* lookup,Hooks hooks,std::vector<InputOwner> owners):
  mesh_(mesh),epoch_(epoch),lookup_(lookup),hooks_(std::move(hooks)),width_(epoch.input_window_slots()){
  require(mesh_&&width_&&(!lookup_||width_==lookup_->input_window_epochs),"bounded transport owner geometry mismatch");
  require(hooks_.counters&&hooks_.next_count&&hooks_.active_physical_ports&&hooks_.actual_input_id_ports&&hooks_.original_control_payloads&&hooks_.stage_closed_ready_gate&&hooks_.launch_ready_gate&&hooks_.observe_loss_words&&hooks_.quarantine_runtime_owners,"bounded transport missing existing owner hook");
  token_words_.resize(uint64_t(width_)*(lookup_?lookup_->token_stride_rows:0),0);
  for(auto& owner:owners){
   require(owner.id&&owner.lifetime&&owner.original_packing_authority.size()==64,"physical input missing original source packing authority");
   require(std::all_of(owner.original_packing_authority.begin(),owner.original_packing_authority.end(),[](char c){return(c>='0'&&c<='9')||(c>='a'&&c<='f');}),"physical input source packing seal is not SHA256");
   const auto actual=recurrent_device_phase::physical(owner.physical.owner);
   require(recurrent_device_phase::same(actual,owner.physical),"physical input owner differs from original prepared source");
   for(const auto&[id,old]:owners_)require(!recurrent_device_phase::overlap(owner.physical,old.physical),"mutable ring input owners overlap");
   // This view covers every actual bank page, including original padding. It
   // is created ONCE before launch; the real source wrapper stays retained.
   const uint64_t physical_bytes=owner.physical.per_bank*8;
   require(physical_bytes==uint64_t(owner.physical.pages)*owner.physical.page,"physical input page padding extent");
   owner.full_bank_view=Buffer::create(owner.physical.owner->device(),owner.physical.address,physical_bytes,owner.physical.page,BufferType::DRAM);
   require(owners_.emplace(owner.id,std::move(owner)).second,"duplicate physical ring owner id");
  }
 }
 MetalTransport(MeshDevice* mesh,recurrent_device_phase::EpochIO& epoch,
                frozen_device_lookup::Lookup& lookup,Hooks hooks,std::vector<InputOwner> owners):
  MetalTransport(mesh,epoch,&lookup,std::move(hooks),std::move(owners)){}
 // No destructor may terminate a live device window. Main Run cleanup must
 // perform real CQ completion before destroying this adapter or its owners.
 // Exceptions after ready publication are deliberately not auto-retried.
 bool in_flight_or_unretired()const{return live_;}
 uint32_t next_count(uint32_t completed,uint32_t limit){return hooks_.next_count(completed,limit);}
 void begin_input_io(uint32_t first,uint32_t count,uint64_t generation){
  require(!editing_&&!live_,"input source owner still live");io_before_=hooks_.counters();
  epoch_.begin_input_window(first,count);unchanged();
  first_=first;count_=count;generation_=generation;uploaded_=0;editing_=true;
  uploads_.clear();live_input_owners_.clear();losses_.clear();written_owners_.clear();
 }
 void upload(const FrameClock& stamp,const Frame& frame){
  require(editing_&&frame.epoch==first_+uploaded_&&stamp.epoch==frame.epoch&&stamp.slot==frame.epoch%width_,"input upload global epoch/slot ordering");
  require(frame.actual_input_id_ports==hooks_.actual_input_id_ports(frame.epoch),"input microbatch count differs from actual original typed ABI ports");
  if(lookup_){require(frame.token_ids&&frame.token_count==lookup_->token_stride_rows,"input token envelope extent");
   std::copy_n(frame.token_ids,frame.token_count,token_words_.begin()+uint64_t(stamp.slot)*lookup_->token_stride_rows);
  }else require(frame.token_count==0,"direct typed input transport cannot silently bind a frozen token tape");
  auto expected=hooks_.active_physical_ports(frame.epoch);std::set<uint32_t> required(expected.begin(),expected.end());
  require(required.size()==expected.size()&&(frame.port_count==0||frame.ports),"input physical ABI duplicate or null payload");
  require(frame.port_count==required.size(),"input frame missing exact original physical ports");
  for(uint32_t index=0;index<frame.port_count;++index){const auto& payload=frame.ports[index];
   require(required.erase(payload.owner_id)==1,"input payload inactive,duplicate or wrong slot owner");
   queue_input_payload(payload);
  }
  require(required.empty(),"input frame omitted original physical port");++uploaded_;unchanged();
 }
 void finalize_control_frames(const std::vector<FrameClock>& frames){
  require(editing_&&uploaded_==count_&&frames.size()==count_,"source control tags require complete actual input window");
  for(const auto&payload:hooks_.original_control_payloads(frames)){queue_input_payload(payload);}
  unchanged();
 }
 void finish_uploads(){
  require(editing_&&uploaded_==count_,"input upload window incomplete");
  if(lookup_)lookup_->upload_input_window_tokens(token_words_);
  Finish(mesh_->mesh_command_queue(uint8_t(0)));unchanged();
 }
 void publish(uint32_t first,uint32_t count,uint64_t generation){
  require(editing_&&first==first_&&count==count_&&generation==generation_,"input publish identity mismatch");
  epoch_.publish_input_window(first,count,generation);unchanged();editing_=false;live_=true;
 }
 void stage(uint32_t first,uint32_t count){require(live_&&first==first_&&count==count_,"input gate stage mismatch");hooks_.stage_closed_ready_gate(first,count);}
 void launch(){require(live_,"input ready gate lacks live sources");hooks_.launch_ready_gate();}
 uint32_t finish_and_read_epoch(){
  require(live_,"input completion without live source owners");
  Finish(mesh_->mesh_command_queue(uint8_t(0)));
  const auto actual=epoch_.read_counter();require(actual==first_+count_,"input window incomplete device counter");return actual;
 }
 void drain_input_io(uint32_t first,uint32_t count){
  require(live_&&first==first_&&count==count_&&epoch_.read_counter()==first+count,"input loss drain before completed update prefix");
  losses_=epoch_.read_ledger();require(losses_.size()==count,"input rolling loss ledger count");hooks_.observe_loss_words(losses_);
 }
 void retire_input_generations(){
  require(live_,"input generations not live");epoch_.retire_input_window();
  live_=false;uploads_.clear();live_input_owners_.clear();
 }
 void abandon_unpublished(){
  require(!live_,"cannot abandon input owners after ready publication");
  // Raw DMA copies may still be queued; Finish before freeing HOST staging.
  Finish(mesh_->mesh_command_queue(uint8_t(0)));editing_=false;uploads_.clear();live_input_owners_.clear();
 }
 void failure_with_live_owners(){live_=true;hooks_.quarantine_runtime_owners();}
 uint64_t bounded_token_logical_bytes()const{return lookup_?lookup_->token_bytes:0;}
 uint64_t bounded_token_physical_bytes()const{return lookup_?lookup_->input_token_physical_bytes():0;}
 uint64_t bounded_control_bytes()const{return epoch_.control_owner_bytes();}
};
// Store this member on the EXISTING Run, before ready launch. Its lifetime is
// the retained numerical owner lifetime, including raw-failure quarantine.
// It is a transport adapter over EpochIO/Lookup; no numerical module is added.
class RetainedTransport {
 MetalTransport backend_;
 ABIProvider provider_;
 Transport<MetalTransport> transport_;
public:
 RetainedTransport(MeshDevice* mesh,recurrent_device_phase::EpochIO& epoch,
  frozen_device_lookup::Lookup* lookup,Hooks hooks,std::vector<InputOwner> owners,
  uint32_t total_updates,uint64_t initial_update,uint64_t initial_micro,
  TTNativeInputWindowProviderV1 provider,void* context,std::atomic<bool>* cancel=nullptr):
  backend_(mesh,epoch,lookup,std::move(hooks),std::move(owners)),
  provider_(provider,context,initial_update,initial_micro),
  transport_(backend_,epoch.input_window_slots(),total_updates,initial_update,initial_micro,cancel){}
 RetainedTransport(MeshDevice* mesh,recurrent_device_phase::EpochIO& epoch,
  frozen_device_lookup::Lookup& lookup,Hooks hooks,std::vector<InputOwner> owners,
  uint32_t total_updates,uint64_t initial_update,uint64_t initial_micro,
  TTNativeInputWindowProviderV1 provider,void* context,std::atomic<bool>* cancel=nullptr):
  RetainedTransport(mesh,epoch,&lookup,std::move(hooks),std::move(owners),total_updates,initial_update,initial_micro,provider,context,cancel){}
 void run(TTNativeInputWindowCompletedV1 complete,void* context){
  require(complete,"bounded transport needs completed-prefix publication");
  transport_.run(provider_,[&](const Receipt& r){
   require(complete(r.completed_epoch,r.absolute_optimizer_step,r.absolute_micro_step,context)==0,
    "bounded completed-input-prefix publication failed;do not replay this window");
  });
 }
 bool has_unretired_owners()const{return backend_.in_flight_or_unretired();}
 const Clock& clock()const{return transport_.clock();}
};
} // namespace native_input_window

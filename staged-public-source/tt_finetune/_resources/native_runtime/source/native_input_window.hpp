// Candidate I11: bounded transport only. No training arithmetic or HOST numerical dispatch.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "native_input_window_abi.h"

namespace native_input_window {
inline void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
inline uint64_t checked_add(uint64_t a,uint64_t b){require(b<=UINT64_MAX-a,"input clock overflow");return a+b;}
struct FrameClock {
 uint32_t epoch=0; // Original invocation epoch, never modulo W.
 uint64_t optimizer_step=0,micro_begin=0,micro_end=0;
 uint32_t slot=0,microbatches=0;
};
enum class State {Idle,Filling,Uploaded,Published,InFlight,Completed,Cancelled};
// One owner for all slots. In particular, cancellation is a request while a
// window is live, not permission to retire inputs still being read by device.
class Clock {
 uint32_t width_,total_,next_=0,count_=0;
 uint64_t initial_update_,micro_,generation_=0;
 std::vector<FrameClock> frames_;
 State state_=State::Idle;
 bool cancel_=false;
public:
 Clock(uint32_t width,uint32_t total,uint64_t initial_update=0,uint64_t initial_micro=0):
  width_(width),total_(total),initial_update_(initial_update),micro_(initial_micro){
  require(width>0&&total>0&&width<=total,"input ring window extent");
  checked_add(initial_update,total);
 }
 State state()const{return state_;}uint32_t width()const{return width_;}
 uint32_t completed()const{return next_;}uint64_t completed_microsteps()const{return micro_;}
 uint64_t completed_optimizer_steps()const{return initial_update_+next_;}
 uint64_t generation()const{return generation_;}
 uint32_t start()const{return next_;}uint32_t count()const{return count_;}
 const std::vector<FrameClock>& frames()const{return frames_;}
 bool done()const{return next_==total_;}bool cancelled()const{return cancel_;}
 bool can_release_inputs()const{return state_!=State::InFlight&&state_!=State::Published;}
 void begin(uint32_t count){
  require(state_==State::Idle&&!cancel_&&!done(),"input window still owned or cancelled");
  require(count>0&&count<=width_&&count<=total_-next_,"input window exceeds ring or horizon");
  count_=count;frames_.clear();state_=State::Filling;++generation_;
 }
 FrameClock append(uint32_t epoch,uint32_t actual_input_id_ports){
  require(state_==State::Filling&&frames_.size()<count_,"input frame outside filling window");
  require(epoch==next_+frames_.size()&&actual_input_id_ports>0,"input frame epoch or actual microbatch ports");
  uint64_t begin=frames_.empty()?micro_:frames_.back().micro_end;
  FrameClock result{epoch,initial_update_+epoch,begin,checked_add(begin,actual_input_id_ports),epoch%width_,actual_input_id_ports};
  frames_.push_back(result);return result;
 }
 void uploads_completed(){require(state_==State::Filling&&frames_.size()==count_&&!cancel_,"input window incomplete or cancelled before upload completion");state_=State::Uploaded;}
 void published(){require(state_==State::Uploaded&&!cancel_,"input readiness before completed uploads");state_=State::Published;}
 void launched(){require(state_==State::Published,"input launch before publication");state_=State::InFlight;}
 // Caller MUST invoke after real CQ Finish and counter/physical ledger read.
 // A HOST event, wait(tensor), wall time or planned count is not a witness.
 void cq_completed(uint32_t device_epoch){
  require(state_==State::InFlight&&device_epoch==next_+count_,"input completion lacks exact device epoch");
  state_=State::Completed;
 }
 void retired(){
  require(state_==State::Completed,"input generations retired before real CQ completion");
  micro_=frames_.back().micro_end;next_+=count_;frames_.clear();count_=0;
  state_=cancel_?State::Cancelled:State::Idle;
 }
 void request_cancel(){
  cancel_=true;
  if(state_!=State::Published&&state_!=State::InFlight&&state_!=State::Completed){frames_.clear();count_=0;state_=State::Cancelled;}
 }
};

// Exact integer source-ordinal input tags from the ACTUAL typed microbatch
// prefix. This is the existing source-clock byte recipe, not a RNG algorithm.
// RNG numerical owners remain live and unchanged; global M never becomes slot.
struct OrdinalRole {uint32_t body=0,micro=0,initial_value=0;};
inline uint32_t ordinal_tag_offset(uint32_t role,uint32_t width,uint32_t slot){
 require(width&&slot<width&&uint64_t(role)*width+slot<=UINT32_MAX/64,"ordinal ring tag offset overflow");
 return uint32_t((uint64_t(role)*width+slot)*64);
}
template<class OriginalBodyIndex>std::vector<uint8_t> ordinal_window_tags(uint32_t width,
 const std::vector<FrameClock>& frames,const std::vector<OrdinalRole>& roles,OriginalBodyIndex body_index){
 require(width&&frames.size()>0&&frames.size()<=width&&!roles.empty(),"ordinal ring frame/role extent");
 const uint64_t bytes=uint64_t(width)*roles.size()*64;
 require(bytes<=UINT32_MAX-32767,"ordinal ring tag physical extent overflow");
 std::vector<uint8_t> result((bytes+32767)/32768*32768,0);std::vector<bool> used(width,false);
 for(const auto&frame:frames){
  require(frame.slot==frame.epoch%width&&!used.at(frame.slot),"ordinal ring duplicate slot");used[frame.slot]=true;
  require(frame.micro_end==checked_add(frame.micro_begin,frame.microbatches),"ordinal ring actual micro prefix");
  for(uint32_t role=0;role<roles.size();++role){const auto&r=roles[role];uint64_t value=r.initial_value;
   if(body_index(frame.epoch)==r.body){require(r.micro<frame.microbatches,"ordinal ring active source role missing microbatch");value=checked_add(frame.micro_begin,r.micro);}
   require(value<=UINT32_MAX,"original source ordinal exceeds uint32");
   auto at=ordinal_tag_offset(role,width,frame.slot);const auto word=uint32_t(value);
   // Exact source little-endian uint32 is the qualified x86/Blackhole ABI.
   for(uint32_t byte=0;byte<4;++byte)result[at+byte]=uint8_t(word>>(byte*8));
  }
 }
 return result;
}

// Wire ABI for a fixed, already planned physical upload. Dtype/layout conversion
// is NOT performed here. Each payload contains original physical words AND
// bank/tile padding. Pointers live through finish_uploads(). Source IDs identify
// the immutable original preparation mapping, not a checkpoint/model name.
struct PhysicalPayload {
 uint32_t owner_id=0;
 const uint8_t* bytes=nullptr;
 uint64_t byte_count=0;
};
struct Frame {
 uint32_t epoch=0,actual_input_id_ports=0;
 const uint32_t* token_ids=nullptr;uint64_t token_count=0;
 const PhysicalPayload* ports=nullptr;uint32_t port_count=0;
};
// Existing typed data preparation supplies raw words via this stable bridge.
// Its speculative provider cursor is NOT the completed data cursor. Only the
// post-CQ receipt may acknowledge it to PreparedData.
class ABIProvider {
 TTNativeInputWindowProviderV1 provider_;void* context_;
 uint32_t next_=0;uint64_t initial_update_,prepared_micro_;
 std::vector<PhysicalPayload> ports_;
public:
 ABIProvider(TTNativeInputWindowProviderV1 provider,void* context,uint64_t initial_update=0,uint64_t initial_micro=0):
  provider_(provider),context_(context),initial_update_(initial_update),prepared_micro_(initial_micro){require(provider_,"bounded input provider absent");}
 Frame operator()(uint32_t epoch){
  require(epoch==next_,"bounded ABI provider cannot replay or skip frames");
  TTNativeInputWindowFrameV1 wire{};
  require(provider_(epoch,context_,&wire)==0,"bounded input provider failed");
  require(wire.abi_version==TT_FINETUNE_INPUT_WINDOW_ABI_VERSION&&wire.struct_bytes==sizeof(wire)&&wire.reserved_zero==0,
   "bounded input ABI version/extent/reserved word");
  require(wire.invocation_epoch==epoch&&wire.absolute_optimizer_step==checked_add(initial_update_,epoch)&&
   wire.absolute_micro_begin==prepared_micro_&&wire.actual_input_id_ports>0,
   "bounded input ABI original update/micro clock differs");
  require((wire.token_count==0||wire.token_ids)&&(wire.port_count==0||wire.ports),"bounded input ABI payload absent");
  ports_.clear();ports_.reserve(wire.port_count);
  for(uint32_t i=0;i<wire.port_count;++i){const auto&port=wire.ports[i];
   require(port.owner_id&&port.reserved_zero==0&&port.bytes&&port.byte_count>0,"bounded input ABI physical port invalid");
   ports_.push_back({port.owner_id,port.bytes,port.byte_count});
  }
  prepared_micro_=checked_add(prepared_micro_,wire.actual_input_id_ports);++next_;
  return {epoch,wire.actual_input_id_ports,wire.token_ids,wire.token_count,ports_.data(),uint32_t(ports_.size())};
 }
};
struct Receipt {
 uint32_t first_epoch=0,completed_epoch=0,frames=0;
 uint64_t generation=0,absolute_optimizer_step=0,absolute_micro_step=0;
 bool real_CQ_completed=false,owners_retained=false;
};
// Backend is the retained Native owner, not a separate execution engine. Its
// seven methods are I/O/ready-gate operations and literal recorded-body staging.
// stage() is called while publication is CLOSED and is not numerical dispatch.
// There are no operations submitted between device-owned updates in a window.
// A caller can supply further changing frames from the existing data owner.
// A finite invocation can exceed W; this does not claim unbounded service/RNG.
template<class Backend> class Transport {
 Clock clock_;Backend& backend_;
 std::atomic<bool>* cancellation_;
public:
 Transport(Backend& backend,uint32_t width,uint32_t total,uint64_t initial_update=0,
           uint64_t initial_micro=0,std::atomic<bool>* cancellation=nullptr):
  clock_(width,total,initial_update,initial_micro),backend_(backend),cancellation_(cancellation){}
 const Clock& clock()const{return clock_;}
 template<class Provider,class Observe> void run(Provider&& provider,Observe&& observe){
  while(!clock_.done()&&!clock_.cancelled()){
   if(cancellation_&&cancellation_->load()){clock_.request_cancel();break;}
   const auto count=backend_.next_count(clock_.completed(),clock_.width());
   clock_.begin(count);
   // Any failure before launch leaves only private input writes. It never
   // advances the authoritative cursor or publishes an incomplete window.
   try{
    backend_.begin_input_io(clock_.start(),count,clock_.generation());
    for(uint32_t i=0;i<count;++i){
     if(cancellation_&&cancellation_->load()){clock_.request_cancel();backend_.abandon_unpublished();return;}
     const auto frame=provider(clock_.start()+i);
     const auto stamp=clock_.append(frame.epoch,frame.actual_input_id_ports);
     backend_.upload(stamp,frame);
    }
    backend_.finalize_control_frames(clock_.frames());
    backend_.finish_uploads();clock_.uploads_completed();
    if(cancellation_&&cancellation_->load()){clock_.request_cancel();backend_.abandon_unpublished();return;}
    backend_.publish(clock_.start(),count,clock_.generation());clock_.published();
    backend_.stage(clock_.start(),count); // closed FetchQ ready gate
    // Conservatively mark InFlight before the external call. A throw after
    // partial publication must not permit source-owner destruction.
    clock_.launched();backend_.launch();
    const auto actual=backend_.finish_and_read_epoch();clock_.cq_completed(actual);
    backend_.drain_input_io(clock_.start(),count); // bounded losses, not optimizer arenas
    Receipt result{clock_.start(),actual,count,clock_.generation(),
      clock_.frames().back().optimizer_step+1,clock_.frames().back().micro_end,true,true};
    // Publish only a completed data prefix. Failure retains the exact state;
    // caller must not retry this window or treat the data cursor as committed.
    observe(result);
    if(cancellation_&&cancellation_->load())clock_.request_cancel();
    backend_.retire_input_generations();clock_.retired();
   }catch(...){
    if(clock_.state()!=State::Published&&clock_.state()!=State::InFlight&&clock_.state()!=State::Completed){
     clock_.request_cancel();
     try{backend_.abandon_unpublished();}catch(...){backend_.failure_with_live_owners();}
    }else{
     // Existing raw cleanup quarantines an armed/in-flight retained Run. Never
     // destroy source owners or attempt recovery from an unproven completion.
     backend_.failure_with_live_owners();
    }
    throw;
   }
  }
 }
};

// Literal kernel source edits only change input-storage addressing and add a
// readiness guard. Original epoch, scalar/RNG clocks and arithmetic are intact.
inline void replace_once(std::string& code,const std::string& before,const std::string& after){
 const auto at=code.find(before);require(at!=std::string::npos&&code.find(before,at+before.size())==std::string::npos,"input window original kernel seam changed");code.replace(at,before.size(),after);
}
inline std::string device_guard(uint32_t header_arg,uint32_t width_arg,const char* scratch){
 return "\n const uint32_t input_header=get_arg_val<uint32_t>("+std::to_string(header_arg)+"),input_width=get_arg_val<uint32_t>("+std::to_string(width_arg)+");\n"
  " ASSERT(input_header && input_width);\n"
  " const InterleavedAddrGen<true> input_control={.bank_base_address=input_header,.page_size=4096};\n"
  " const uint64_t input_noc=get_noc_addr(0,input_control);\n"
  " const uint32_t input_l1="+scratch+"+512+(uint32_t(input_noc)&(NOC_DRAM_READ_ALIGNMENT_BYTES-1));\n"
  " noc_async_read(input_noc,input_l1,32);noc_async_read_barrier();\n"
  " volatile uint32_t* input_meta=reinterpret_cast<volatile uint32_t*>(input_l1);\n"
  " ASSERT(input_meta[0]==0x49313157u && input_meta[1]==input_width && input_meta[4] && input_meta[5]==1);\n"
  " ASSERT(epoch>=input_meta[2] && epoch-input_meta[2]<input_meta[3]);\n"
  " const uint32_t input_slot=epoch%input_width;\n";
}
} // namespace native_input_window

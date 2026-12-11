// Opt-in passive HOST allocator metadata only. No Tensor/Buffer ownership,
// device dispatch, synchronization, memory mutation or readback lives here.
// SDK sampling is supplied by the existing all-thread allocator interposer.
#pragma once
#include <nlohmann/json.hpp>
#include <algorithm>
#include <limits>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <tuple>

namespace native_allocator_observation {
using J=nlohmann::json;
inline constexpr const char*contract="NATIVE_PASSIVE_ALLOCATOR_EVENT_OBSERVATION_V1";
struct Sample {
 uint64_t allocator=0,tid=0,banks=0,bank_extent=0,capacity=0,allocated=0,free=0,largest_free=0;
 std::string pool;
};
class Ledger {
 struct Domain {J first,last,maximum,minimum_free,minimum_largest_free;bool layout_stable=true;uint64_t samples=0;std::set<uint64_t> threads;std::set<std::string> roles;};
 std::mutex mutex_;
 std::atomic<uint64_t> active_token_{0};
 std::atomic<bool> failed_{false};
 std::map<std::tuple<uint64_t,std::string,uint64_t>,Domain> domains_;
 std::map<uint64_t,std::set<std::string>> roles_;
 std::map<uint64_t,uint64_t> role_epochs_;bool roles_retired_=false;
 J events_=J::array();uint64_t generation_=0,sequence_=0,events_dropped_=0;
 uint64_t original_allocations_=0,original_retirements_=0,failed_allocations_=0;
 uint64_t routed_views_=0,routed_retirements_=0,query_failures_=0;
 bool completed_=false;uint64_t stale_callbacks_=0;
 static constexpr size_t event_limit=256,domain_limit=256;
 // Called only while mutex_ is held. Old asynchronous callbacks cannot bind
 // themselves to a fresh generation by observing its current active flag.
 bool accept(uint64_t expected)noexcept{
  const auto token=active_token_.load(std::memory_order_relaxed);
  if(!token||!expected||expected!=token){if(expected)++stale_callbacks_;return false;}return true;
 }
public:
 bool active()const noexcept{return current_token()!=0;}
 uint64_t current_token()const noexcept{return active_token_.load(std::memory_order_relaxed);}
 void failure()noexcept{failed_.store(true,std::memory_order_relaxed);}
 uint64_t begin(bool enabled)noexcept{
  try{std::lock_guard lock(mutex_);if(active()){failure();return 0;}failed_=false;
   if(generation_==std::numeric_limits<uint64_t>::max()){failure();return 0;}
   domains_.clear();roles_.clear();role_epochs_.clear();roles_retired_=false;events_=J::array();++generation_;sequence_=events_dropped_=0;
   original_allocations_=original_retirements_=failed_allocations_=0;
   routed_views_=routed_retirements_=query_failures_=0;completed_=false;stale_callbacks_=0;active_token_=enabled?generation_:0;return enabled?generation_:0;
  }catch(...){failure();active_token_=0;return 0;}
 }
 void role(uint64_t allocator,const char*name,uint64_t expected=0)noexcept{
  if(!active())return;
  try{std::lock_guard lock(mutex_);if(!accept(expected))return;if(allocator==0||(!roles_.count(allocator)&&roles_.size()>=domain_limit)){failure();return;}
   auto&names=roles_[allocator];if(names.insert(name).second)++role_epochs_[allocator];
  }catch(...){failure();}
 }
 void retire_roles(uint64_t expected)noexcept{
  try{std::lock_guard lock(mutex_);if(!accept(expected))return;
   for(const auto&[id,names]:roles_)if(!names.empty())++role_epochs_[id];
   roles_.clear();roles_retired_=true;
  }catch(...){failure();}
 }
 void query_failure(uint64_t expected=0)noexcept{
  try{std::lock_guard lock(mutex_);if(!accept(expected))return;failure();++query_failures_;}catch(...){failure();}
 }
 void routed(bool retirement,uint64_t expected=0)noexcept{
  if(!active())return;
  try{std::lock_guard lock(mutex_);if(!accept(expected))return;if(retirement)++routed_retirements_;else ++routed_views_;}
  catch(...){failure();}
 }
 void allocation_failed(uint64_t expected=0)noexcept{
  if(!active())return;
  try{std::lock_guard lock(mutex_);if(!accept(expected))return;++failed_allocations_;}catch(...){failure();}
 }
 void sample(const Sample&s,const char*edge,uint64_t requested_bytes=0,uint64_t expected=0)noexcept{
  if(!active())return;
  try{std::lock_guard lock(mutex_);if(!accept(expected))return;
   if(!s.allocator||s.pool.empty()||!s.banks||s.allocated>s.capacity||s.free>s.capacity||
      s.free!=s.capacity-s.allocated||s.largest_free>s.free||s.capacity>s.bank_extent||s.bank_extent>std::numeric_limits<uint64_t>::max()/s.banks){failure();++query_failures_;return;}
   const auto epoch=role_epochs_.count(s.allocator)?role_epochs_.at(s.allocator):0;
   auto key=std::make_tuple(s.allocator,s.pool,epoch);
   if(!domains_.count(key)&&domains_.size()>=domain_limit){failure();++query_failures_;return;}
   auto&d=domains_[key];if(d.samples==0&&roles_.count(s.allocator))d.roles=roles_.at(s.allocator);
   J row={{"sequence",++sequence_},{"allocator_identity",s.allocator},{"pool",s.pool},
    {"tid",s.tid},{"allocator_registration_epoch",epoch},{"registered_allocator_roles_at_sample",d.roles},{"edge",edge},{"bank_count",s.banks},{"bank_extent_bytes",s.bank_extent},
    {"allocatable_bytes_per_bank",s.capacity},{"allocated_bytes_per_bank",s.allocated},
    {"free_bytes_per_bank",s.free},{"largest_free_bytes_per_bank",s.largest_free},
    {"unavailable_bytes_within_bank_extent",s.bank_extent-s.capacity},
    {"requested_buffer_logical_bytes_NOT_physical_cost",requested_bytes},
    {"SDK_Statistics_allocator_id",0},{"per_core_L1_allocator_ids_NOT_in_shared_statistics",true}};
   if(d.samples==0)d.first=row;
   else if(d.first.at("bank_count")!=s.banks||d.first.at("bank_extent_bytes")!=s.bank_extent||d.first.at("allocatable_bytes_per_bank")!=s.capacity)d.layout_stable=false;
   if(d.samples==0||s.allocated*s.banks>d.maximum.at("allocated_bytes_per_bank").get<uint64_t>()*d.maximum.at("bank_count").get<uint64_t>())d.maximum=row;
   if(d.samples==0||s.free<d.minimum_free.at("free_bytes_per_bank").get<uint64_t>())d.minimum_free=row;
   if(d.samples==0||s.largest_free<d.minimum_largest_free.at("largest_free_bytes_per_bank").get<uint64_t>())d.minimum_largest_free=row;
   d.last=row;++d.samples;if(d.threads.count(s.tid)||d.threads.size()<256)d.threads.insert(s.tid);else failure();
   const std::string phase=edge;
   if(phase=="after_original_allocation")++original_allocations_;
   if(phase=="before_original_retirement")++original_retirements_;
   if(events_.size()<event_limit)events_.push_back(row);else ++events_dropped_;
  }catch(...){failure();}
 }
 bool end(bool completed,uint64_t expected=0)noexcept{
  try{std::lock_guard lock(mutex_);if(!accept(expected))return false;active_token_=0;completed_=completed;return true;}
  catch(...){failure();return false;}
 }
 J report(bool requested,uint64_t expected=0){
  try{std::lock_guard lock(mutex_);if(!requested)return J{{"contract",contract},{"enabled",false}};
   if(expected&&expected!=generation_)return J{{"contract",contract},{"enabled",true},{"status","OBSERVER_METADATA_FAILURE"},
    {"reason","STALE_OBSERVATION_SESSION"},{"actual_device_memory_peak_bytes",nullptr},{"is_exact_whole_invocation_peak",false}};
   J domains=J::array();uint64_t mesh_max=0;bool mesh_seen=false,child_dram=false,unknown=false;
   for(const auto&[key,d]:domains_){const auto&[allocator,pool,epoch]=key;J roles=J::array();
    for(const auto&name:d.roles)roles.push_back(name);
    if(d.roles.empty())unknown=true;
    const auto maximum=d.maximum.at("allocated_bytes_per_bank").get<uint64_t>();
    const auto banks=d.maximum.at("bank_count").get<uint64_t>();
    if(d.roles.count("leased_mesh_allocator")&&pool=="DRAM"){
     mesh_seen=true;mesh_max=std::max(mesh_max,maximum*banks);
    }else if(d.roles.count("leased_physical_child_allocator")&&pool=="DRAM"&&maximum)child_dram=true;
    domains.push_back(J{{"allocator_identity",allocator},{"allocator_registration_epoch",epoch},{"roles",roles},{"pool",pool},{"samples",d.samples},
     {"observed_HOST_thread_ids",d.threads},{"baseline",d.first},{"last",d.last},{"maximum_observed",d.maximum},
     {"maximum_observed_domain_allocated_bytes",maximum*banks},
     {"observed_bank_layout_and_capacity_invariant",d.layout_stable},
     {"capacity_upper_bound_of_THIS_shared_allocator_domain_bytes",d.layout_stable?J(d.first.at("allocatable_bytes_per_bank").get<uint64_t>()*d.first.at("bank_count").get<uint64_t>()):J(nullptr)},
     {"minimum_observed_free",d.minimum_free},{"minimum_observed_largest_free",d.minimum_largest_free},
     {"capacity_bound_scope","SDK_SHARED_BANK_MANAGER_ALLOCATOR_ID0_ONLY;NOT_DEVICE_TOTAL_PEAK"},
     {"identity_scope","PROCESS_LOCAL_MEMBER_SELF_ADDRESS_PLUS_REGISTRATION_EPOCH;NOT_GLOBAL_DEVICE_ID"},
     {"baseline_scope","FIRST_OBSERVED_SDK_ALLOCATOR_SAMPLE;NOT_PRIOR_PROCESS_HISTORY"}});
   }
   return J{{"contract",contract},{"enabled",true},{"generation",generation_},
    {"status",failed_?"OBSERVER_INCOMPLETE":"PASSIVE_ALLOCATOR_SAMPLES_RECORDED"},
    {"completed_native_invocation",completed_},{"registered_roles_retired_before_existing_owner_close",roles_retired_},{"stale_session_callbacks_rejected",stale_callbacks_},{"domains",domains},{"bounded_event_prefix",events_},
    {"event_prefix_limit",event_limit},{"event_prefix_rows_dropped",events_dropped_},
    {"all_domain_aggregates_updated_after_event_prefix_limit",true},{"original_allocation_samples",original_allocations_},
    {"original_retirement_samples",original_retirements_},{"original_failed_allocations",failed_allocations_},
    {"routed_arena_view_allocations_NOT_new_physical_owners",routed_views_},
    {"routed_arena_view_retirements_NOT_physical_frees",routed_retirements_},{"query_failures",query_failures_},
    {"registered_mesh_DRAM_observed",mesh_seen},
    {"maximum_observed_registered_mesh_DRAM_allocated_bytes",mesh_seen?J(mesh_max):J(nullptr)},
    {"other_child_DRAM_allocator_has_observed_live_bytes",child_dram},{"unclassified_allocator_observed",unknown},
    {"actual_device_memory_peak_bytes",nullptr},{"is_exact_whole_invocation_peak",false},
    {"exact_peak_conditions",J{{"all_physical_mutators_observed",false},{"mutation_and_sample_atomic",false},{"complete_baseline_for_every_physical_domain",false},{"mesh_child_alias_relation_fully_proven",false}}},
    {"sampling_atomic_with_original_allocator_mutation",false},{"all_thread_interposer_NOT_threadlocal_GraphTracker",true},
    {"new_device_synchronizations",0},{"device_tensor_reads_or_writes",0},{"changes_allocation_or_retirement_decisions",false},
    {"SDK_address_high_water_mark_NOT_used",true},{"board_reserved_bytes",nullptr},{"safety_reserve_bytes",nullptr},
    {"L1_statistics_do_NOT_certify_per_core_CB_capacity",true},
    {"coverage","INVOCATION_BEFORE_OPEN_ATTEMPT_THROUGH_EXISTING_SUCCESS_OR_FAILURE_BOUNDARY;INTERCEPTED_ALLOCATOR_BUFFER_EVENTS_AND_BASELINES"},
    {"limitations",J::array({"Concurrent allocator mutation can occur between the original call and its sample; this is a maximum actually OBSERVED, not an exact peak.",
     "Bulk allocator resets/state overrides and per-core mirror mutations are not buffer callbacks.",
     "Mesh/physical-child domains are separate; their byte maxima are never summed or used to double-count alias storage.",
     "Role registration never relabels earlier samples; owner-close callbacks are unclassified and pointer reuse is not an allocator lifetime proof.",
     "Public SDK Statistics are shared allocator ID0; per-core L1 allocator IDs and CB resources remain outside these pool samples.",
     "A failed or quarantined invocation does not certify completed teardown or released owners."})},
    {"independent_numerical_or_physical_acceptance",false}};
  }catch(...){return J{{"contract",contract},{"enabled",requested},{"status","OBSERVER_METADATA_FAILURE"},
   {"actual_device_memory_peak_bytes",nullptr},{"is_exact_whole_invocation_peak",false}};}
 }
};
} // namespace native_allocator_observation

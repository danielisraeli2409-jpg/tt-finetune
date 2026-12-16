// Isolated PJRT resource control. Physical checks are compiled separately.
#include "recording_preflight.hpp"
#include "pjrt_event_words.hpp"
#include "controller_placement.hpp"
#include "impl/graph/worker_resource_scope.hpp"
#ifdef TTF_PJRT_PLANNED_EXECUTION
#include "impl/dispatch/system_memory_manager.hpp"
#endif
#include <tt-metalium/mesh_command_queue.hpp>
#include <unordered_set>
#include <chrono>
namespace {
namespace sdk=tt::tt_metal;
namespace pre=tt_finetune::preflight;
namespace ct=tt_finetune::controller_placement;
using J=nlohmann::json;
#if defined(TTF_PJRT_COMPONENT_DEVICE_CHECK) || defined(TTF_PJRT_PLANNED_EXECUTION)
constexpr bool physical = true;
#else
constexpr bool physical = false;
#endif
class WorkerEvents final : public sdk::IResourceConstructionProcessor {
    pre::Events sink{"pjrt.resources.jsonl"};
    std::mutex gate;
    std::unordered_set<size_t> views;
    std::atomic<bool> failed{false};
    // Some TTMLIR op constraints construct tensors before entering the SDK
    // interception scope. These own storage on a separate compiler mock. Track
    // the real allocation/retirement pair, never fold it into training storage.
    std::unordered_set<size_t> pending_queries, live_queries, query_views;
    size_t query_count=0, query_retired=0, query_alias_count=0;
    // The final XLA buffer destructor may race the host partition return.
    // Count only real storage releases, never compiler queries or view ends.
    // A released owner is covered either by a global queue drain, or by
    // retaining its entire address range until the next certified drain.
    size_t released=0, covered=0, confirmations=0, extra_drains=0, deferred_returns=0;
    std::vector<size_t> retained_at, retained_late_at;
    uint64_t extra_drain_ns=0;
    bool allow_late=false;
    bool retained_next=false;
    bool confirm_next=false;
public:
    void query(const sdk::Buffer& b) {
        std::lock_guard lock(gate);
        ct::require(pending_queries.insert(b.unique_id()).second, "Duplicate mock query buffer");
    }
    void track_allocate(const sdk::Buffer* b) override {
        std::lock_guard lock(gate);
        if (pending_queries.erase(b->unique_id())) {
            ct::require(live_queries.insert(b->unique_id()).second, "Reallocated live mock tensor");
            ++query_count;
            return;
        }
        ct::require(!confirm_next || covered==released, "Owner retired during fenced allocation");
        confirm_next=false;
        sink.append_encoded(pre::words::allocate,b->address(),b->alignment(),b->bottom_up(),b->size(),
            reinterpret_cast<uintptr_t>(b->device()),b->unique_id(),static_cast<unsigned>(b->buffer_layout()),
            b->page_size(),b->aligned_size_per_bank(),static_cast<unsigned>(b->buffer_type()));
    }
    void track_deallocate(sdk::Buffer* b) override {
        std::lock_guard lock(gate);
        if (live_queries.erase(b->unique_id())) {
            ++query_retired;
            return;
        }
        sink.append_encoded(pre::words::retire,b->address(),b->unique_id());
        ++released;
    }
    void track_allocate_cb(const CoreRangeSet& s,uint64_t addr,uint64_t bytes,bool global,
                           const sdk::IDevice* d) override {sink.track_allocate_cb(s,addr,bytes,global,d);}
    void track_deallocate_cb(const sdk::IDevice* d) override {sink.track_deallocate_cb(d);}
    void track_buffer_description(const sdk::Buffer* b,const sdk::Buffer* owner,bool borrowed) override {
        std::lock_guard lock(gate);
        if (owner && (live_queries.contains(owner->unique_id()) || query_views.contains(owner->unique_id()))) {
            // MeshBuffer lends a view of the mock root to the one device
            // inside that mesh. Slices must stay in their owner's domain.
            auto domain=owner->device()->get_mesh_device();
            ct::require(domain && domain->num_devices()==1 && sdk::experimental::get_mock_allocator(*domain) &&
                        (b->device()==owner->device() || (borrowed && b->device()==domain->get_device(0,0))) &&
                        b->buffer_type()==owner->buffer_type() && b->address()==owner->address() &&
                        b->size()<=owner->size() && query_views.insert(b->unique_id()).second,
                        "Unexpected mock query alias");
            ++query_alias_count;
            return;
        }
        ct::require(views.insert(b->unique_id()).second,"Duplicate observed buffer view");
        sink.append_encoded(pre::words::alias,b->address(),b->alignment(),borrowed,b->size(),b->unique_id(),
            static_cast<unsigned>(b->buffer_layout()),b->root_buffer_region().offset,
            owner?std::optional<uint64_t>(owner->unique_id()):std::nullopt,
            b->page_size(),b->aligned_size_per_bank(),static_cast<unsigned>(b->buffer_type()));
    }
    void track_buffer_retirement(const sdk::Buffer* b) noexcept override {
        try {
            std::lock_guard lock(gate);
            if (query_views.erase(b->unique_id())) return;
            if(views.erase(b->unique_id()))
                sink.append_encoded(pre::words::end_alias,b->unique_id());
        } catch(...) {failed.store(true);}
    }
    void stage(std::string_view name){sink.stage(name);}
    size_t release_count() {
        std::lock_guard lock(gate);
        return released;
    }
    void boundary(std::string_view name,size_t before,size_t held_at,bool single_queue_retention) {
        std::lock_guard lock(gate);
        retained_next=held_at!=0;
        if(retained_next) {
            ++deferred_returns;
            if(retained_at.empty() || retained_at.back()!=held_at) retained_at.push_back(held_at);
        }
        allow_late=single_queue_retention && retained_next;
        // Boundary insertion and releases are serialized by gate. Every
        // release preceding a held boundary is covered by the same interval.
        covered=allow_late?released:before;
        confirm_next=true;
        sink.stage(name);
    }
    // Called in the existing before-allocation hook, before the SDK selects
    // an address. A destructor observed after the last drain needs its own
    // completion proof. Never wait for a CQ under the observer mutex.
    template<class Drain>
    void confirm_allocation(Drain drain,size_t held_at,bool pressure) {
        std::unique_lock lock(gate);
        if (pressure) {
            // This is a new completion INSIDE a partition. It is never a
            // retained return. Require real destructor progress and wait for
            // every mesh queue before allowing the approved address reuse.
            ct::require(!confirm_next && !held_at && released>covered,
                        "Pressure drain without an intervening retirement");
            confirm_next=true;
            retained_next=allow_late=false;
        }
        if (!confirm_next) return;
        if (covered!=released && allow_late) {
            // This is still the very same allocation ordinal. A late XLA
            // destructor has no power to shorten a certified SDK interval.
            // The allocator keeps its address until the next real drain,
            // including across all intervening held returns. track_allocate
            // still fails closed on a release racing the allocation itself.
            ct::require(retained_next && held_at && !retained_at.empty() &&
                        held_at==retained_at.back(),"Unproven late retirement");
            retained_late_at.push_back(held_at);
            covered=released;
        }
        while (covered!=released) {
            const auto before=released;
            lock.unlock();
            const auto start=std::chrono::steady_clock::now();
            drain();
            const auto elapsed=std::chrono::steady_clock::now()-start;
            lock.lock();
            extra_drain_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
            covered=before;
            ++extra_drains;
        }
        // The allocation journal keeps the original XLA boundaries. The
        // binding receipt certifies additional completions separately.
        if (pressure) return;
        ++confirmations;
        sink.stage(retained_next ? "allocation-retained" : "allocation-fenced");
    }
    void check(){
        sink.check();
        ct::require(!failed.load(),"Lost alias retirement");
        std::lock_guard lock(gate);
        ct::require(pending_queries.empty() && live_queries.empty() && query_views.empty() && query_count==query_retired,
                    "Compiler mock ownership escaped a worker stage");
    }
    void finish() {
        check();
        std::ofstream f("MOCK_QUERIES.json");
        f << J{{"allocation_fence_version",!retained_late_at.empty()?3:retained_at.empty()?1:2},{"confirmations",confirmations},
               {"retained_at",retained_at},{"deferred_returns",deferred_returns},
               {"retained_late_at",retained_late_at},{"extra_drain_ns",extra_drain_ns},
               {"extra_drains",extra_drains},{"released",released},
               {"allocated",query_count},{"retired",query_retired},
               {"aliases",query_alias_count},{"live_aliases",query_views.size()}}.dump();
        f.close();
        ct::require(bool(f), "Lost mock query receipt");
    }
};
struct Worker {
    std::shared_ptr<WorkerEvents> events;
    std::unique_ptr<sdk::WorkerResourceScope> observer;
    std::shared_ptr<ct::Mesh> mesh;
    J plan;
    std::mutex guard;
    bool bound=false, child_bound=false, closed_early=false;
    size_t owners=0;
    std::unordered_set<size_t> pressure;
    std::vector<size_t> completed_pressure;
#ifdef TTF_PJRT_PLANNED_EXECUTION
    size_t next_stage=0;
    std::unordered_set<size_t> retained;
    void check_queues() {
        // PJRT streams into SDK-owned system memory rings. No recording
        // reservation can be inferred from the mock device's ring sizes.
        auto& manager=mesh->get_device(0,0)->sysmem_manager();
        ct::require(!manager.is_dram_backed() && mesh->num_hw_cqs()>0, "Unsupported PJRT dispatch storage");
        J queues=J::array();
        for (unsigned i=0;i<mesh->num_hw_cqs();++i) {
            auto issue=manager.get_issue_queue_size(i), completion=manager.get_completion_queue_size(i);
            auto size=manager.get_cq_size();
            ct::require(issue && completion && uint64_t(issue)+completion<=size,"Invalid SDK dispatch ring");
            queues.push_back({{"issue",issue},{"completion",completion},{"bytes",size}});
        }
        std::ofstream output("DISPATCH.json");
        output<<queues.dump(); output.close();
        ct::require(bool(output),"Dispatch proof missing");
    }
#endif
    Worker() {
        if (physical) {
            ct::require(!std::getenv("TT_METAL_TESTING_CAPTURE_MOCK_WRITES") &&
                        std::getenv("TT_VISIBLE_DEVICES") && std::getenv("TT_FINETUNE_PHYSICAL_CARD_INDEX"),
                        "Missing physical worker binding");
#ifdef TTF_PJRT_PLANNED_EXECUTION
            std::ifstream f("APPROVED.json"); f>>plan;
            ct::require(plan.at("contract")=="PJRT_FENCED_TRAINING_V1" &&
                        plan.at("admission").get<bool>() && plan.at("bound").at("unexpected")==0 &&
                        plan.at("bound").at("allocated")==plan.at("roots").size() &&
                        !plan.at("bound").at("hardware_run").get<bool>() &&
                        !plan.at("barriers").empty(), "No verified dry placement");
            if(plan.contains("retained_at")) {
                for(const auto& at:plan.at("retained_at")) {
                    auto n=at.get<size_t>();
                    ct::require(n && n<plan.at("roots").size() && retained.insert(n).second,
                                "Invalid grouped return in approved placement");
                }
            }
#else
            std::ifstream f("COMPONENT.json"); f>>plan;
            ct::require(plan.at("contract")=="PJRT_BOUND_COMPONENT_CHECK_V1" &&
                        !plan.at("admission").get<bool>() && plan.at("bound").at("unexpected")==0 &&
                        plan.at("bound").at("allocated")==plan.at("roots").size() &&
                        !plan.at("bound").at("hardware_run").get<bool>(), "Need verified component");
#endif
        } else {
            pre::reject_physical_descriptors();
            ct::require(std::getenv("TT_METAL_TESTING_CAPTURE_MOCK_WRITES") &&
                        std::string_view(std::getenv("TT_METAL_TESTING_CAPTURE_MOCK_WRITES"))=="1","No mock interception");
            sdk::experimental::configure_mock_mode(tt::ARCH::BLACKHOLE,1);
        }
        if (!physical && std::filesystem::exists("PROPOSED.json")) {
            std::ifstream f("PROPOSED.json"); f>>plan;
            ct::require(plan.at("contract")=="PJRT_PREPARATION_CONTROL_V1" &&
                        !plan.at("admission").get<bool>(),"Need a proposal only");
        }
        if(plan.contains("pressure_drains")) {
            size_t prev=0;
            for(const auto& at:plan.at("pressure_drains")) {
                auto n=at.get<size_t>();
                ct::require(at.is_number_unsigned() && n>prev && n<plan.at("roots").size() &&
                            pressure.insert(n).second, "Invalid pressure drain in placement");
                prev=n;
            }
        }
        events=std::make_shared<WorkerEvents>();
        observer=std::make_unique<sdk::WorkerResourceScope>(events,!physical,[this](const sdk::Buffer& b){open(b);},
            [this](ct::Mesh& closing) {
                std::lock_guard g(guard);
                if (mesh.get()!=&closing) return;
                closed_early=true;
                // PJRT can close synchronously while unwinding Execute. Never
                // issue a positive receipt after early teardown or retry here.
                if (bound) closing.allocator_impl()->abandon_failed_placement();
                if (child_bound) closing.get_device(0,0)->allocator_impl()->abandon_failed_placement();
                bound=child_bound=false;
            });
        // The placement contract admits only interleaved DRAM and L1 roots.
        // Ask the real allocator for that partition before creating the client.
        // Discovery, address binding and execution must observe the same split.
        observer->require_interleaved_l1();
    }
    void open(const sdk::Buffer& b) {
        std::lock_guard g(guard);
        ct::require(!closed_early,"Cannot reopen an aborted PJRT resource scope");
        ct::require((b.buffer_type()==sdk::BufferType::L1 || b.buffer_type()==sdk::BufferType::DRAM) &&
                    b.buffer_layout()==sdk::TensorMemoryLayout::INTERLEAVED,
                    "Placement worker requires interleaved L1 or DRAM");
        if (!mesh) {
            mesh=b.device()->get_mesh_device();
            ct::require(mesh && bool(sdk::experimental::get_mock_allocator(*mesh))!=physical && mesh->num_devices()==1,
                        "Unexpected PJRT allocator or device count");
            ct::require(mesh->allocator_impl()->get_config().l1_small_size==0 &&
                        mesh->get_device(0,0)->allocator_impl()->get_config().l1_small_size==0,
                        "Unverified PJRT small L1 reservation");
            auto domains=ct::domains(*mesh);
#ifdef TTF_PJRT_PLANNED_EXECUTION
            check_queues();
#endif
            std::ofstream f("DOMAINS.json"); f<<domains.dump(); f.close();
            ct::require(bool(f),"Loss of domain observations");
            if (plan.is_null()) {
                ct::require(!physical, "An unbound worker cannot run on hardware");
                sdk::WorkerResourceScope::discover_dram(*mesh);
                std::ofstream discovery("UNBOUND.json");
                discovery << R"({"storage":false,"address_keys_only":true,"admission":false})";
                discovery.close();
                ct::require(bool(discovery),"Missing discovery receipt");
            }
            if (!plan.is_null()) {
                ct::require(plan.at("domains")==domains,"Wrong physical envelope");
                std::vector<ct::Allocator::ApprovedInterval> rows;
                for(const auto& e:plan.at("roots"))
                    rows.push_back({rows.size()+1,static_cast<sdk::BufferType>(e.at("pool").get<int>()),
                        e.at("address"),e.at("bytes"),e.at("page"),e.at("per_bank"),
                        e.at("alignment"),e.at("bottom_up"),rows.size(),e.at("death")});
                ct::require(!rows.empty(),"Empty placement");
                auto* child=mesh->get_device(0,0)->allocator_impl().get();
                ct::require(child!=mesh->allocator_impl().get(),"Aliased child allocator");
                child->begin_placement({},child->get_base_allocator_addr(sdk::HalMemType::L1),true);
                child_bound=true;
                mesh->allocator_impl()->begin_placement(rows,plan.at("l1_floor"),true);
                bound=true;
            }
        }
        if (b.device()!=mesh.get()) {
            // A second physical device, a child buffer, a submesh backed by
            // the worker or an allocator override must still be rejected.
            auto other=b.device()->get_mesh_device();
            ct::require(other && b.device()==other.get() && other->num_devices()==1 &&
                        sdk::experimental::get_mock_allocator(*other) &&
                        b.allocator()==other->allocator().get() &&
                        other->allocator_impl()!=mesh->allocator_impl() &&
                        other->allocator_impl()!=mesh->get_device(0,0)->allocator_impl() &&
                        other->get_device(0,0)!=mesh->get_device(0,0),
                        "Non-mesh or alternate allocator");
            events->query(b);
            return;
        }
        ct::require(b.allocator()==mesh->allocator().get(), "Alternate training allocator");
        size_t held_at=0;
#ifdef TTF_PJRT_PLANNED_EXECUTION
        ct::require(next_stage<plan.at("barriers").size() &&
                    owners<plan.at("barriers").at(next_stage).at(1).get<size_t>(),
                    "Allocation before approved PJRT completion");
        if(retained.contains(owners) && mesh->num_hw_cqs()==1) held_at=owners;
#endif
        const bool extra=!pressure.empty() && pressure.contains(owners);
        events->confirm_allocation([this]{ drain_queues(*mesh); },held_at,extra);
        if(extra) completed_pressure.push_back(owners);
        ++owners;
    }
    static void drain_queues(ct::Mesh& active) {
        auto count=active.num_hw_cqs();
        ct::require(count>0,"Mesh has no queues to drain");
        for(unsigned i=0;i<count;++i) active.mesh_command_queue(i).finish();
    }
    void stage(std::string_view name) {
        const bool completion=name=="drained" || name=="finish" || name=="local-partition-return";
        size_t through=0, held_at=0;
        bool single_queue_retention=false;
        if(completion) {
            // Awaiting a tensor only establishes that partition's results.
            // Drain all prior mesh submissions before making retired
            // intervals available for other XLA partitions.
            std::shared_ptr<ct::Mesh> active;
            {
                std::lock_guard g(guard);
                ct::require(!closed_early,"Completion requested on a closed client");
                active=mesh;
#ifdef TTF_PJRT_PLANNED_EXECUTION
                // The approved intervals keep every address unavailable at
                // these ordinals. XLA's operation waits remain unchanged.
                if(name=="local-partition-return" && retained.contains(owners)) held_at=owners;
#endif
            }
            through=events->release_count();
            // Multiple hardware queues retain the stronger global wait.
            single_queue_retention=active && held_at && active->num_hw_cqs()==1;
            if(active && !single_queue_retention) drain_queues(*active);
        }
#ifdef TTF_PJRT_PLANNED_EXECUTION
        {
            std::lock_guard g(guard);
            const auto& stage=plan.at("barriers").at(next_stage);
            ct::require(stage.at(0)==std::string(name) && stage.at(1)==owners,
                        "PJRT completion at a different owner boundary");
            ++next_stage;
            if(name=="finish") ct::require(next_stage==plan.at("barriers").size(),"Incomplete PJRT execution");
        }
#endif
        if(completion) events->boundary(name,through,held_at,single_queue_retention);
        else events->stage(name);
        events->check();
    }
    void done() {
        ct::require(!closed_early && mesh && bool(sdk::experimental::get_mock_allocator(*mesh))!=physical,
                    "Wrong or prematurely closed PJRT client");
        if(!physical) pre::reject_physical_descriptors();
        if(bound) {
            auto* owner=mesh->allocator_impl().get();
            auto* child=mesh->get_device(0,0)->allocator_impl().get();
            owner->seal_recorded_placement();
            child->seal_recorded_placement();
            auto r=owner->finish_drained_placement();
            bound=false;
            auto c=child->finish_drained_placement();
            child_bound=false;
            // The SDK verifies the exact identities of all terminal owners
            // at this fence. They are never reusable in the recorded scope.
            ct::require(!c.allocated && !c.unexpected && !r.unexpected &&
                        r.allocated==r.retired+r.live_until_close &&
                        r.live_until_close==plan.at("live_until_close").size(),
                        "Unexpected work or incorrect terminal owner set");
            J out={{"allocated",r.allocated},{"retired",r.retired},{"peak_per_bank",r.peak_per_bank},
                   {"unexpected",r.unexpected},{"live_until_close",r.live_until_close},{"hardware_run",physical}};
            ct::require(completed_pressure.size()==pressure.size(), "Incomplete planned pressure drains");
            if(!completed_pressure.empty()) out["pressure_drains"]=completed_pressure;
            std::ofstream f("BOUND.json"); f<<out.dump(); f.close();
            ct::require(bool(f),"Lost binding proof");
        }
        observer.reset();
        events->finish();
        ct::require(!sdk::WorkerResourceScope::collect_mock_dispatch(),"Observer not detached");
    }
};
std::unique_ptr<Worker> instance;
std::string error;
}
extern "C" const char* resource_stage(const char* stage) noexcept {
    try {
        if (!instance) {
            if(std::string_view(stage)!="start") return "observer not open";
            instance=std::make_unique<Worker>();
        }
        instance->stage(stage);
        if(std::string_view(stage)=="finish"){
            instance->done();
            instance.reset();
        }
        return nullptr;
    } catch(const std::exception& e) {error=e.what();return error.c_str();}
}

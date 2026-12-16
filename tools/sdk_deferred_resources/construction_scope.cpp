// Resource events from ordinary SDK constructors; no numerical execution.
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>

using namespace tt::tt_metal;
namespace mock=tt::tt_metal::experimental;
namespace {
size_t checks=0;
void check(bool value,const char* why) { ++checks; if(!value) throw std::runtime_error(why); }
template<class F> void rejects(F f,const char* why) {
    bool rejected=false; try { f(); } catch(const std::exception&) { rejected=true; } check(rejected,why);
}
class Observer final: public IResourceConstructionProcessor {
public:
    std::mutex mutex;
    nlohmann::json events=nlohmann::json::array();
    std::map<size_t,size_t> begin;
    std::set<size_t> retired;
    bool callback_error=false;
    void track_buffer_description(const Buffer* buffer,const Buffer* owner,bool borrowed) override {
        std::lock_guard lock(mutex);
        if(begin.contains(buffer->unique_id())) throw std::runtime_error("duplicate description");
        if(owner && !begin.contains(owner->unique_id())) throw std::runtime_error("unknown physical owner");
        begin[buffer->unique_id()]=events.size();
        events.push_back({{"event","describe"},{"id",buffer->unique_id()},
            {"owner",owner?nlohmann::json(owner->unique_id()):nlohmann::json(nullptr)},
            {"borrowed",borrowed},{"bytes",buffer->size()},{"page_bytes",buffer->page_size()},
            {"alignment",buffer->alignment()},{"bytes_per_bank",buffer->aligned_size_per_bank()},
            {"pool",static_cast<int>(buffer->buffer_type())},
            {"layout",static_cast<int>(buffer->buffer_layout())},
            {"allocator_identity",reinterpret_cast<uintptr_t>(buffer->device()->allocator_impl().get())},
            {"offset",buffer->root_buffer_region().offset}});
    }
    void track_buffer_retirement(const Buffer* buffer) noexcept override {
        try {
            std::lock_guard lock(mutex);
            if(!begin.contains(buffer->unique_id()) || !retired.insert(buffer->unique_id()).second) {
                callback_error=true; return;
            }
            events.push_back({{"event","retire"},{"id",buffer->unique_id()}});
        } catch(...) { callback_error=true; }
    }
};
class Scope {
public:
    explicit Scope(const std::shared_ptr<Observer>& observer) {
        check(!GraphTracker::instance().resource_construction_processor(), "unexpected nested construction scope");
        GraphTracker::instance().push_processor(observer);
    }
    ~Scope() { GraphTracker::instance().pop_processor(); }
};
}

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device=distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device),"SDK mock required");
    auto live=[&] { return mock::extract_mock_allocator_state(*device).total_allocated_size(); };
    const auto initial=live();
    Allocator allocator(device->allocator_impl().get());
    const auto capacity=allocator.get_statistics(BufferType::DRAM).total_allocatable_size_bytes;
    check(allocator.get_statistics(BufferType::DRAM).total_allocated_bytes==0,
          "component planning domain is not initially empty");
    std::ofstream("RESOURCE_DOMAIN.json") << nlohmann::json{
        {"name","sdk-mock-interleaved-dram"},{"buffer_type",static_cast<int>(BufferType::DRAM)},
        {"memory_layout",static_cast<int>(TensorMemoryLayout::INTERLEAVED)},
        {"base_per_bank",allocator.get_base_allocator_addr(HalMemType::DRAM)},
        {"capacity_per_bank",capacity},{"bank_count",allocator.get_num_banks(BufferType::DRAM)},
        {"allocator_identity",reinterpret_cast<uintptr_t>(device->allocator_impl().get())},
        {"alignment",allocator.get_alignment(BufferType::DRAM)}}.dump(2) << '\n';
    DeviceAddr described=0;
    auto observer=std::make_shared<Observer>();
    {
        Scope scope(observer);
        check(!GraphTracker::instance().is_enabled(),"resource observer changed legacy graph-capture state");
        {
            const TensorSpec spec(Shape{1,32768,16384},
                TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG));
            std::vector<Tensor> tensors;
            for(int i=0;i<40;++i) {
                // The existing ordinary TTNN constructor is deliberately used.
                auto t=create_device_tensor(spec,device.get());
                check(t.mesh_tensor().mesh_buffer().is_deferred() && !t.is_allocated(),
                      "ordinary TTNN construction bypassed the deferred scope");
                described+=t.mesh_tensor().mesh_buffer().get_backing_buffer()->aligned_size_per_bank();
                tensors.push_back(std::move(t));
            }
            check(described>capacity && live()==initial,"ordinary constructors allocated oversized descriptions");
            check(observer->begin.size()==80,"mesh owners and borrowed device mirrors were not both captured");
            rejects([&] { tensors[0].device_storage().get_mesh_tensor().materialize(); },
                    "resource construction allowed physical materialization");
            bool isolated=false;
            std::thread worker([&] {
                check(!GraphTracker::instance().resource_construction_processor(),"resource scope leaked to another thread");
                auto b=Buffer::create(device.get(),4096,2048,BufferType::DRAM,std::nullopt);
                isolated=b->is_allocated();
            });
            worker.join();
            check(isolated && live()==initial,"unrelated thread's ordinary allocation was changed or leaked");
        }
        check(observer->retired.size()==80 && live()==initial,"Tensor descriptions did not retire completely");
        {
            auto root=Buffer::create(device.get(),8192,2048,BufferType::DRAM,std::nullopt);
            const auto root_id=root->unique_id();
            auto view=root->view(BufferRegion{2048,4096});
            const auto view_id=view->unique_id();
            auto cached_owner=root;
            root.reset();
            check(!observer->retired.contains(root_id),"ordinary cache owner did not retain physical root identity");
            view.reset();
            check(observer->retired.contains(view_id) && !observer->retired.contains(root_id),
                  "alias retirement prematurely retired a cached root");
            cached_owner.reset();
            check(observer->retired.contains(root_id),"last cache owner retirement was not captured");
            auto explicit_retire=Buffer::create(device.get(),4096,2048,BufferType::DRAM,std::nullopt);
            const auto id=explicit_retire->unique_id();
            DeallocateBuffer(*explicit_retire); DeallocateBuffer(*explicit_retire);
            check(observer->retired.contains(id) && !explicit_retire->is_deferred(),
                  "explicit retirement remained eligible for materialization");
            rejects([&] { explicit_retire->materialize(); },"retired description could be resurrected");
            rejects([&] { Buffer::create(device.get(),DeviceAddr{0x100000},DeviceAddr{4096},DeviceAddr{2048},
                                        BufferType::DRAM,std::nullopt); },
                    "raw address view silently lost its ownership contract during collection");
        }
        check(!observer->callback_error && observer->retired.size()==observer->begin.size(),
              "allocation/retirement representation is incomplete");
    }
    check(!GraphTracker::instance().resource_construction_processor(),"construction observer survived its scope");
    {
        auto outer=std::make_shared<Observer>(), inner=std::make_shared<Observer>();
        std::shared_ptr<Buffer> root, child, nested_owner;
        {
            Scope scope(outer);
            root=Buffer::create(device.get(),8192,2048,BufferType::DRAM,std::nullopt);
            GraphTracker::instance().push_processor(inner);
            nested_owner=Buffer::create(device.get(),4096,2048,BufferType::DRAM,std::nullopt);
            child=root->view(BufferRegion{2048,4096});
            GraphTracker::instance().pop_processor();
            check(outer->begin.size()==2 && inner->begin.size()==1,
                  "nested alias was attributed to the wrong physical ownership graph");
        }
        root.reset(); nested_owner.reset(); child.reset();
        check(!outer->callback_error && !inner->callback_error && outer->retired.size()==2 && inner->retired.size()==1,
              "retirement after scope exit lost its original observer attribution");
        auto cross_thread=std::make_shared<Observer>();
        {
            Scope scope(cross_thread);
            root=Buffer::create(device.get(),4096,2048,BufferType::DRAM,std::nullopt);
            const auto descriptions=cross_thread->begin.size();
            rejects([&] { Buffer::create(device.get(),4097,2048,BufferType::DRAM,std::nullopt); },
                    "invalid geometry bypassed original constructor validation");
            check(cross_thread->begin.size()==descriptions && cross_thread->retired.empty(),
                  "unpublished invalid geometry produced a lifetime event");
        }
        root->materialize();
        std::thread retire([owner=std::move(root)]() mutable { owner.reset(); });
        retire.join();
        check(!cross_thread->callback_error && cross_thread->retired.size()==1 && live()==initial,
              "materialized resource retirement on another thread lost its original observer");
    }
    {
        auto ordinary=Buffer::create(device.get(),4096,2048,BufferType::DRAM,std::nullopt);
        check(ordinary->is_allocated() && live()>initial,"ordinary allocation did not resume after construction");
    }
    check(live()==initial,"resource collection leaked allocator state");
    std::ofstream("BUFFER_RESOURCE_EVENTS.json") << observer->events.dump(2) << '\n';
    {
        // A second actual SDK ownership graph for the original interval packer.
        // It contains both a retained cache-like owner and a subregion alias.
        auto planned=std::make_shared<Observer>();
        {
            Scope scope(planned);
            auto root=Buffer::create(device.get(),32768,2048,BufferType::DRAM,std::nullopt);
            auto alias=root->view(BufferRegion{2048,8192});
            auto cache_owner=root;
            root.reset();
            auto scratch=Buffer::create(device.get(),16384,2048,BufferType::DRAM,std::nullopt);
            scratch.reset();
            alias.reset();
            cache_owner.reset();
            auto subsequent=Buffer::create(device.get(),65536,2048,BufferType::DRAM,std::nullopt);
        }
        check(!planned->callback_error && planned->begin.size()==planned->retired.size(),
              "plannable SDK ownership graph is incomplete");
        std::ofstream("PLANNABLE_BUFFER_RESOURCE_EVENTS.json") << planned->events.dump(2) << '\n';
    }
    device->close();
    std::cout << nlohmann::json{{"status","PASS"},{"checks",checks},
        {"described_live_bytes_per_bank",described},{"mock_capacity_bytes_per_bank",capacity},
        {"resource_objects",observer->begin.size()},{"resource_events",observer->events.size()},
        {"physical_devices_opened",0},{"training_updates",0},
        {"scope","NORMAL_TTNN_CONSTRUCTION_AND_BUFFER_LIFETIMES;NOT_COMPLETE_RECORDING"}}.dump() << '\n';
}

// Focused lifetime, region and cumulative HOST-budget checks on real SDK objects.
#include "resource_collector.hpp"
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/tensor/impl/tensor_impl.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/types.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <thread>

using namespace tt::tt_metal;
using namespace tt_finetune::physical_resources;
namespace mock = tt::tt_metal::experimental;
namespace {
size_t checks=0;
void check(bool value,const char* why) { ++checks; if(!value) throw std::runtime_error(why); }
template<class F> void rejects(F action,const char* why) {
    bool rejected=false; try { action(); } catch(const std::exception&) { rejected=true; }
    check(rejected,why);
}
}

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device=distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device),"Real SDK mock is required");
    const auto live=[&] { return mock::extract_mock_allocator_state(*device).total_allocated_size(); };
    const auto initial=live();
    Allocator allocator(device->allocator_impl().get());
    check(allocator.get_statistics(BufferType::DRAM).total_allocated_bytes==0,
          "Component planning domain is not initially empty");
    std::ofstream("RESOURCE_DOMAIN.json") << nlohmann::json{
        {"name","actual-over-capacity-resource-dram"},{"buffer_type",static_cast<int>(BufferType::DRAM)},
        {"memory_layout",static_cast<int>(TensorMemoryLayout::INTERLEAVED)},
        {"base_per_bank",allocator.get_base_allocator_addr(HalMemType::DRAM)},
        {"capacity_per_bank",allocator.get_statistics(BufferType::DRAM).total_allocatable_size_bytes},
        {"bank_count",allocator.get_num_banks(BufferType::DRAM)},
        {"allocator_identity",reinterpret_cast<uintptr_t>(device->allocator_impl().get())},
        {"alignment",allocator.get_alignment(BufferType::DRAM)}}.dump(2) << '\n';
    auto collector=std::make_shared<ResourceCollector>(ResourceCollector::Limits{1000,10000,100,0});
    std::shared_ptr<Buffer> root,alias;
    size_t root_id;
    {
        ResourceConstructionScope scope(collector);
        root=Buffer::create(device.get(),32768,2048,BufferType::DRAM,std::nullopt);
        root_id=root->unique_id();
        alias=root->view({2048,8192});
        check(collector->resource_owner_id(*alias)==root_id,"Alias lost its actual physical root");
        collector->boundary("startup-to-recurrent");
        check(collector->snapshot()["live_roots"]==nlohmann::json::array({root_id}),
              "Region boundary changed the actual retained owner");
        std::vector<std::shared_ptr<Buffer>> huge;
        for(size_t i=0;i<40;++i) huge.push_back(Buffer::create(
            device.get(),uint64_t{1024}*1024*1024,2048,BufferType::DRAM,std::nullopt));
        check(live()==initial && collector->snapshot()["live_roots"].size()==41,
              "Complete over-capacity construction consumed physical memory");
    }
    root.reset();
    check(!collector->retired(root_id),"Value-only collector changed alias ownership");
    std::thread release([owner=std::move(alias)]() mutable { owner.reset(); });
    release.join();
    collector->boundary("terminal");
    const auto graph=collector->snapshot();
    check(graph["live_roots"].empty() && collector->resource_buffer(root_id).expired(),
          "Cross-thread retirement after scope exit was lost");
    check(graph["buffer_events"].size()==84 && graph["events"].size()==86,
          "Description/alias/boundary/retirement order is incomplete");
    for(size_t i=0;i<graph["events"].size();++i) {
        check(graph["events"][i]["ordinal"]==i,"Resource event order is not total");
    }
    std::ofstream("RESOURCE_GRAPH.json") << graph.dump(2) << '\n';

    const TensorSpec spec(Shape{1,3,37},
        TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG));
    const auto topology=TensorTopology::create_fully_replicated_tensor_topology(device->shape());
    auto packed=tensor_impl::allocate_host_buffer(spec);
    auto bytes=packed.view_bytes();
    for(size_t i=0;i<bytes.size();++i) bytes[i]=std::byte((i*19+7)&255);
    const std::vector<std::byte> original(bytes.begin(),bytes.end());
    auto distributed=DistributedHostBuffer::create(device->get_view());
    distributed.emplace_shard(distributed::MeshCoordinate{0,0},[&] { return packed; });
    const auto host=HostTensor::from_buffer(std::move(distributed),spec,topology);
    const auto budget=2*original.size();
    auto uploads=std::make_shared<ResourceCollector>(ResourceCollector::Limits{100,1000,100,budget});
    {
        ResourceConstructionScope scope(uploads);
        auto a=MeshTensor::allocate_on_device(*device,spec,topology);
        auto b=MeshTensor::allocate_on_device(*device,spec,topology);
        enqueue_write_tensor(device->mesh_command_queue(),host,a);
        enqueue_write_tensor(device->mesh_command_queue(),host,b);
        check(uploads->snapshot_bytes()==budget && uploads->upload_count()==2,
              "Cumulative snapshot budget did not charge both original uploads");
    }
    std::fill(bytes.begin(),bytes.end(),std::byte{0x7f});
    for(size_t i=0;i<uploads->upload_count();++i) uploads->upload(i).visit_snapshot_shards(
        [&](const auto&,std::span<const std::byte> snapshot) {
            check(std::equal(snapshot.begin(),snapshot.end(),original.begin(),original.end()),
                  "Collector changed packed initialization bytes after source mutation");
        });
    check(uploads->snapshot()["live_roots"].empty(),"Snapshot bytes retained a destination Buffer");
    auto insufficient=std::make_shared<ResourceCollector>(ResourceCollector::Limits{100,1000,100,budget-1});
    {
        ResourceConstructionScope scope(insufficient);
        auto a=MeshTensor::allocate_on_device(*device,spec,topology);
        auto b=MeshTensor::allocate_on_device(*device,spec,topology);
        enqueue_write_tensor(device->mesh_command_queue(),host,a);
        rejects([&] { enqueue_write_tensor(device->mesh_command_queue(),host,b); },
                "Concurrent/cumulative upload budget could be reused");
    }
    rejects([&] { insufficient->snapshot(); },"An incomplete resource graph was published after a callback failure");
    auto interrupted=std::make_shared<ResourceCollector>(ResourceCollector::Limits{100,1000,100,0});
    try {
        ResourceConstructionScope scope(interrupted);
        throw std::runtime_error("actual controller preparation interrupted");
    } catch(const std::runtime_error&) {}
    rejects([&] { interrupted->snapshot(); },"A partial controller scope was published as a valid resource graph");
    check(live()==initial,"Collector controls leaked physical storage");
    device->close();
    std::cout << nlohmann::json{{"status","PASS"},{"checks",checks},
        {"physical_devices_opened",0},{"training_updates",0},
        {"scope","ACTUAL_SDK_RESOURCE_COLLECTOR;NOT_COMPLETE_TRAINING_RECORDING"}}.dump() << '\n';
}

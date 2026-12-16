// Deferred lockstep placement must preserve the original HYBRID exclusions.
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <nlohmann/json.hpp>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace tt::tt_metal;
namespace mock=tt::tt_metal::experimental;
namespace per_core=tt::tt_metal::experimental::per_core_allocation;
namespace {
size_t checks=0;
void check(bool value,const char* why) { ++checks; if(!value) throw std::runtime_error(why); }
}
int main() {
    ::setenv("TT_METAL_ALLOCATOR_MODE_HYBRID","1",1);
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device=distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device),"SDK mock required");
    Allocator allocator(device->allocator_impl().get());
    const DeviceAddr per_bank=65536;
    const auto banks=allocator.get_num_banks(BufferType::L1);
    const auto initial=mock::extract_mock_allocator_state(*device).total_allocated_size();
    DeviceAddr original_address=0, deferred_address=0, occupied_address=0;
    {
        const CoreRangeSet core({CoreRange({0,0},{0,0})});
        BufferShardingArgs sharding(
            ShardSpecBuffer(core,{1024,32},ShardOrientation::ROW_MAJOR,{32,32},{32,1}),
            TensorMemoryLayout::HEIGHT_SHARDED);
        per_core::set_per_core_allocation(sharding,true);
        auto occupied=Buffer::create(device->get_device(0),per_bank,2048,BufferType::L1,sharding,false);
        check(per_core::is_per_core_allocation(*occupied),"fixture did not use actual per-core allocation");
        occupied_address=per_core::get_per_core_address(*occupied,{0,0});
        distributed::ReplicatedBufferConfig global{.size=per_bank*banks};
        distributed::DeviceLocalBufferConfig local{.page_size=2048,.buffer_type=BufferType::L1,.bottom_up=false};
        {
            auto original=distributed::MeshBuffer::create(global,local,device.get());
            original_address=original->address();
            check(original_address+per_bank<=occupied_address || occupied_address+per_bank<=original_address,
                  "ordinary SDK lockstep placement overlapped per-core storage");
        }
        auto deferred=distributed::MeshBuffer::create_deferred(global,local,device.get());
        check(deferred->is_deferred(),"deferred fixture allocated immediately");
        deferred->materialize(); deferred_address=deferred->address();
        check(deferred_address==original_address,"deferred placement lost the original HYBRID exclusions");
        deferred.reset();
        // An impossible request exercises cleanup of the original exclusion list.
        auto impossible=distributed::MeshBuffer::create_deferred(
            distributed::ReplicatedBufferConfig{.size=1ull<<30},local,device.get());
        bool declined=false;
        try { impossible->materialize(); } catch(const std::exception&) { declined=true; }
        check(declined && impossible->is_deferred(),"impossible L1 placement was accepted or marked allocated");
        impossible.reset();
        auto after_decline=distributed::MeshBuffer::create_deferred(global,local,device.get());
        after_decline->materialize();
        check(after_decline->address()==original_address,"failed materialization left changed exclusion/allocator state");
    }
    check(mock::extract_mock_allocator_state(*device).total_allocated_size()==initial,"HYBRID check leaked lockstep storage");
    device->close();
    std::cout << nlohmann::json{{"checks",checks},{"status","PASS"},{"training_updates",0},
        {"physical_devices_opened",0},{"per_core_address",occupied_address},
        {"ordinary_lockstep_address",original_address},{"deferred_lockstep_address",deferred_address},
        {"scope","DEFERRED_HYBRID_EXCLUSIONS;NOT_FULL_PHYSICAL_PLAN"}}.dump() << '\n';
}

// Explicit sharded L1_SMALL guards for schedules with zero L1 tensor requests.
// This does not route tensors to another memory domain or alter computation.
#pragma once
#include <memory>
#include <cstdint>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_workload.hpp>
// These exact member ABIs are exported by the pinned libtt_metal.so. Use
// opaque objects plus the public CircularBuffer wrapper; never inspect a
// ProgramImpl/CircularBufferImpl private layout or require unavailable headers.
#include <tt-metalium/program.hpp>
#include <tt-metalium/circular_buffer.hpp>
#include <span>
namespace tt::tt_metal {class CircularBufferImpl;}
extern "C" std::span<const std::shared_ptr<tt::tt_metal::CircularBufferImpl>>
 native_guard_actual_program_CBs(const void*)
 asm("_ZNK2tt8tt_metal6detail11ProgramImpl16circular_buffersEv");
extern "C" uint32_t native_guard_actual_CB_address(const void*)
 asm("_ZNK2tt8tt_metal18CircularBufferImpl7addressEv");
#include <array>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <stdexcept>

namespace native_zero_l1_small {
inline void require(bool okay,const char* message){if(!okay)throw std::runtime_error(message);}

inline std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> reserve(
        tt::tt_metal::distributed::MeshDevice* mesh,uint32_t banks,bool interleaved=false) {
    using namespace tt::tt_metal;
    using namespace tt::tt_metal::distributed;
    require(mesh&&banks>0,"small guard requires actual mesh and banks");
    const auto grid=mesh->compute_with_storage_grid_size();
    require(uint64_t(grid.x)*grid.y==banks&&banks<=UINT32_MAX/32,
        "small guard must cover every actual compute L1 bank");
    if(interleaved) {
        require(Allocator(mesh->allocator_impl().get()).get_num_banks(BufferType::L1)==banks,
            "interleaved guard bank geometry differs");
        DeviceLocalBufferConfig local;
        local.page_size=4096;
        local.buffer_type=BufferType::L1;
        auto root=MeshBuffer::create(ReplicatedBufferConfig{.size=uint64_t(banks)*4096},local,mesh);
        auto* raw=root->get_reference_buffer();
        require(raw->buffer_type()==BufferType::L1&&raw->buffer_layout()==TensorMemoryLayout::INTERLEAVED&&
            raw->page_size()==4096&&raw->aligned_size_per_bank()==4096&&raw->size()==uint64_t(banks)*4096,
            "interleaved guard must own exactly one page per core");
        return root;
    }
    require(Allocator(mesh->allocator_impl().get()).get_num_banks(BufferType::L1_SMALL)==banks,
        "normal and small L1 bank geometries differ");
    const CoreRangeSet cores(std::set<CoreRange>{CoreRange({0,0},{grid.x-1,grid.y-1})});
    // One 4096-byte raw page per core, not a Tensor precision conversion.
    ShardSpecBuffer shard(cores,{32,32},ShardOrientation::ROW_MAJOR,{32,32},{banks,1});
    DeviceLocalBufferConfig local;local.page_size=4096;local.buffer_type=BufferType::L1_SMALL;
    local.sharding_args=BufferShardingArgs(shard,TensorMemoryLayout::HEIGHT_SHARDED);
    auto root=MeshBuffer::create(ReplicatedBufferConfig{.size=uint64_t(banks)*4096},local,mesh);
    auto* raw=root->get_reference_buffer();
    require(raw->buffer_type()==BufferType::L1_SMALL&&is_sharded(raw->buffer_layout())&&
        raw->page_size()==4096&&raw->aligned_size_per_bank()==4096&&raw->size()==uint64_t(banks)*4096,
        "small guard actual sharded physical extent differs");
    return root;
}

inline void interval(uint64_t address,uint64_t bytes,uint64_t private_address,
                     uint64_t foreign_address,uint64_t physical_end) {
    require(address>0&&bytes>0&&address<=physical_end&&bytes<=physical_end-address,
        "actual CB physical extent exceeds L1");
    for(auto root:{private_address,foreign_address})
        require(!(address<root+4096&&root<address+bytes),
            "actual CB overlaps retained sharded L1_SMALL guard");
}

struct CBObservation {uint64_t programs=0,buffers=0,largest_end=0;};
inline CBObservation validate_workload(tt::tt_metal::distributed::MeshWorkload& work,
        uint64_t private_address,uint64_t foreign_address,uint64_t physical_end) {
    CBObservation result;
    for(const auto&[range,program]:work.get_programs()) {
        ++result.programs;
        for(const auto& cb:native_guard_actual_program_CBs(&program.impl())) {
            const tt::tt_metal::CircularBuffer public_CB(cb.get());
            const uint64_t address=native_guard_actual_CB_address(cb.get()),bytes=public_CB.size();
            interval(address,bytes,private_address,foreign_address,physical_end);
            ++result.buffers;result.largest_end=std::max(result.largest_end,address+bytes);
        }
    }
    return result;
}
} // namespace native_zero_l1_small

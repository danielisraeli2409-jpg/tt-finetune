// Actual TTNN tensor construction using deferred SDK storage on a mock device.
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/tensor/mesh_tensor.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include <nlohmann/json.hpp>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace tt::tt_metal;
namespace mock = tt::tt_metal::experimental;
namespace {
size_t checks = 0;
void check(bool v, const char* why) { ++checks; if (!v) throw std::runtime_error(why); }
template <class F> void rejects(F f, const char* why) {
    bool rejected = false;
    try { f(); } catch (const std::exception&) { rejected = true; }
    check(rejected, why);
}
}

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    // Explicit fixture capacity for the sharded L1_SMALL cases. The pinned
    // default reserves zero bytes; descriptions still work with a zero pool,
    // but materialization correctly declines there.
    auto device = distributed::MeshDevice::create_unit_mesh(0, 32768);
    check(mock::get_mock_allocator(*device) != nullptr, "SDK mock device required");
    auto live = [&](BufferType pool) { return mock::extract_mock_allocator_state(*device).total_allocated_size(pool); };
    const auto initial_dram = live(BufferType::DRAM), initial_l1 = live(BufferType::L1);
    Allocator allocator(device->allocator_impl().get());
    const auto capacity = allocator.get_statistics(BufferType::DRAM).total_allocatable_size_bytes;
    const TensorSpec large(Shape{1, 32768, 16384},
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    DeviceAddr described = 0;
    {
        std::vector<Tensor> tensors;
        for (int i = 0; i < 40; ++i) {
            auto tensor = describe_device_tensor(large, device.get());
            const auto& mesh = tensor.mesh_tensor().mesh_buffer();
            check(!tensor.is_allocated() && mesh.is_deferred(), "deferred Tensor claimed allocated storage");
            check(tensor.tensor_spec() == large, "description changed the actual TensorSpec");
            check(mesh.get_reference_buffer()->is_deferred(), "per-device mirror was allocated");
            check(mesh.get_reference_buffer()->root_buffer().get() == mesh.get_reference_buffer(),
                  "borrowed mirror gained an owning Buffer alias");
            described += mesh.get_backing_buffer()->aligned_size_per_bank();
            tensors.push_back(std::move(tensor));
        }
        check(described > capacity && live(BufferType::DRAM) == initial_dram, "large Tensor descriptions allocated DRAM");
        rejects([&] { tensors.front().mesh_tensor().address(); }, "unbound MeshTensor exposed address zero");
        rejects([&] { tensors.front().buffer()->address(); }, "unbound per-device mirror exposed address zero");
    }
    check(live(BufferType::DRAM) == initial_dram, "retiring descriptions changed physical allocations");
    const std::vector<TensorSpec> specs{
        TensorSpec(Shape{3,129,97}, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        TensorSpec(Shape{3,129,97}, TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        TensorSpec(Shape{7,1537,64}, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG)),
        TensorSpec(Shape{1,32,64}, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::L1_MEMORY_CONFIG)),
        TensorSpec(Shape{1,128,64}, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE),
            MemoryConfig(TensorMemoryLayout::HEIGHT_SHARDED,BufferType::L1_SMALL,
                ShardSpec(CoreRangeSet({CoreRange({0,0},{1,1})}),{32,64},ShardOrientation::ROW_MAJOR)))),
        TensorSpec(Shape{1,32,128}, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE),
            MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED,BufferType::L1,
                ShardSpec(CoreRangeSet({CoreRange({0,0},{3,0})}),{32,32},ShardOrientation::ROW_MAJOR)))),
        TensorSpec(Shape{1,64,64}, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE),
            MemoryConfig(TensorMemoryLayout::BLOCK_SHARDED,BufferType::L1,
                ShardSpec(CoreRangeSet({CoreRange({0,0},{1,1})}),{32,32},ShardOrientation::ROW_MAJOR))))};
    for (const auto& spec : specs) {
        const auto pool = spec.memory_config().buffer_type();
        const auto before = live(pool);
        auto tensor = describe_device_tensor(spec, device.get());
        auto& mesh_tensor = tensor.device_storage().get_mesh_tensor();
        const auto tensor_id = tensor.tensor_id;
        const auto* mirror = tensor.buffer();
        const auto mirror_id = mirror->unique_id();
        const auto* owner = mesh_tensor.mesh_buffer().get_backing_buffer();
        const auto expected = owner->aligned_size_per_bank();
        rejects([&] { tensor.buffer()->materialize(); }, "borrowed mirror allocated independent storage");
        mesh_tensor.materialize();
        check(tensor.is_allocated() && !mesh_tensor.mesh_buffer().is_deferred(), "Tensor did not materialize");
        check(tensor.tensor_id == tensor_id && tensor.buffer() == mirror && mirror->unique_id() == mirror_id,
              "materialization replaced a Tensor or Buffer identity");
        check(tensor.buffer()->address() == owner->address(), "borrowed mirror has wrong address");
        check(live(pool) == before + expected, "materialization allocated duplicate parent/mirror storage");
        check(tensor.tensor_spec() == spec, "materialization changed tensor geometry or precision");
        rejects([&] { mesh_tensor.materialize(); }, "MeshTensor rebound already materialized storage");
        auto held_mirror = tensor.buffer()->shared_from_this();
        tensor.deallocate(true);
        check(!tensor.is_allocated() && live(pool) == before,
              "force-deallocation retained the physical owner through its borrowed mirror");
        held_mirror.reset();
        {
            auto ordinary = create_device_tensor(spec, device.get());
            check(ordinary.is_allocated(), "ordinary TTNN Tensor allocation regressed");
            check(live(pool) == before + expected, "ordinary allocation has a different physical footprint");
            ordinary.deallocate(true);
        }
        check(live(pool) == before, "ordinary Tensor retirement regressed");
    }
    check(live(BufferType::DRAM) == initial_dram && live(BufferType::L1) == initial_l1, "allocation scope did not close");
    device->close();
    std::cout << nlohmann::json{{"status","PASS"},{"checks",checks},
        {"described_live_bytes_per_bank",described},{"mock_capacity_bytes_per_bank",capacity},
        {"physical_devices_opened",0},{"training_updates",0},
        {"configured_l1_small_bytes",32768},
        {"scope","DEFERRED_TTNN_TENSOR_CONSTRUCTION;NOT_COMPLETE_RECORDING"}}.dump() << '\n';
}

// HOST-only contract check against the real SDK Buffer and mock allocator.
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <nlohmann/json.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace tt::tt_metal;
namespace mock = tt::tt_metal::experimental;

namespace {
size_t checks = 0;
void check(bool value, const char* reason) {
    ++checks;
    if (!value) throw std::runtime_error(reason);
}
template <class F> void rejects(F action, const char* reason) {
    bool rejected = false;
    try { action(); } catch (const std::exception&) { rejected = true; }
    check(rejected, reason);
}
struct BlockAllocation final : IGraphHooks {
    bool hook_allocate(const Buffer*) override { return true; }
    bool hook_deallocate(Buffer*) override { return true; }
    bool hook_program(Program*) override { return true; }
    bool hook_write_to_device(const Buffer*) override { return true; }
    bool hook_write_to_device(const distributed::MeshBuffer*) override { return true; }
    bool hook_read_from_device(Buffer*) override { return true; }
    bool hook_read_from_device(const distributed::MeshBuffer*) override { return true; }
};
}

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device = distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device) != nullptr, "test must use the SDK mock device");
    const auto bytes = [&] {
        return mock::extract_mock_allocator_state(*device).total_allocated_size(BufferType::DRAM);
    };
    const auto initial = bytes();
    Allocator allocator(device->allocator_impl().get());
    const auto capacity = allocator.get_statistics(BufferType::DRAM).total_allocatable_size_bytes;
    DeviceAddr described = 0;
    std::vector<std::shared_ptr<Buffer>> oversized;
    for (int i = 0; i < 80; ++i) {
        auto buffer = Buffer::create_deferred(device.get(), 512ull << 20, 2048, BufferType::DRAM);
        check(buffer->is_deferred() && !buffer->is_allocated(), "description must not imply allocated storage");
        described += buffer->aligned_size_per_bank();
        oversized.push_back(std::move(buffer));
    }
    check(described > capacity, "described live resources must exceed the mock device capacity");
    check(bytes() == initial, "oversized descriptions consumed mock DRAM");
    rejects([&] { oversized.front()->address(); }, "unbound buffer exposed a placeholder address");
    oversized.clear();
    check(bytes() == initial, "destroying unmaterialized descriptions changed the allocator");
    rejects([&] { Buffer::create_deferred(device.get(), 3, 2048, BufferType::DRAM); },
            "description bypassed the original SDK page-size validation");

    auto owner = Buffer::create_deferred(device.get(), 2ull << 20, 2048, BufferType::DRAM);
    const auto owner_id = owner->unique_id();
    auto view = owner->view(BufferRegion(2048, 4096));
    const auto view_id = view->unique_id();
    auto nested = view->view(BufferRegion(2048, 2048));
    check(view->is_deferred() && nested->is_deferred(), "deferred alias allocated storage");
    check(view->root_buffer().get() == owner.get() && nested->root_buffer().get() == owner.get(),
          "deferred aliases lost their common owner");
    check(view->root_buffer_region().offset == 2048 && nested->root_buffer_region().offset == 4096,
          "nested deferred alias lost its logical region");
    rejects([&] { view->address(); }, "unbound alias exposed address zero");
    rejects([&] { nested->materialize(); }, "alias materialization implicitly allocated its root");
    check(bytes() == initial, "deferred alias construction allocated memory");
    check(GraphTracker::instance().add_hook(std::make_shared<BlockAllocation>()), "could not install allocation hook");
    try {
        rejects([&] { owner->materialize(); }, "materialization accepted a zero-address allocation hook");
    } catch (...) {
        GraphTracker::instance().clear_hook();
        throw;
    }
    GraphTracker::instance().clear_hook();
    check(owner->is_deferred() && bytes() == initial, "rejected materialization changed allocation state");

    owner->materialize();
    check(owner->unique_id() == owner_id && owner->is_allocated() && !owner->is_deferred(),
          "materialization replaced the Buffer identity");
    check(bytes() == initial + owner->aligned_size_per_bank(), "root did not use the existing SDK allocator");
    const auto placed = bytes();
    rejects([&] { view->address(); }, "root materialization implicitly bound an alias");
    view->materialize();
    nested->materialize();
    check(view->unique_id() == view_id, "alias materialization replaced its Buffer identity");
    check(view->root_buffer().get() == owner.get(), "view lost its owning root");
    check(view->root_buffer_region().offset == 2048, "view lost its logical offset");
    check(view->view(BufferRegion(0, 4096)).get() == view.get(), "full-span view changed the existing identity contract");
    check(view->is_allocated() && view->address() == owner->address(), "view binding differs from the SDK root contract");
    check(bytes() == placed, "view binding allocated duplicate physical storage");
    rejects([&] { owner->materialize(); }, "materialization rebound an existing allocation");
    rejects([&] { view->materialize(); }, "materialization rebound an existing view");
    std::weak_ptr<Buffer> root = owner;
    owner.reset();
    check(!root.expired() && bytes() == placed, "alias did not retain its real owning root");
    view.reset();
    nested.reset();
    check(root.expired() && bytes() == initial, "final alias retirement did not release the SDK owner");

    auto empty = Buffer::create_deferred(device.get(), 0, 0, BufferType::DRAM);
    check(empty->is_deferred() && !empty->is_allocated(), "empty description was materialized implicitly");
    empty->materialize();
    check(empty->is_allocated() && empty->address() == 0 && bytes() == initial, "empty buffer allocated storage");
    empty.reset();
    {
        auto ordinary = Buffer::create(device.get(), 2ull << 20, 2048, BufferType::DRAM);
        auto ordinary_view = ordinary->view(BufferRegion(2048, 2048));
        check(ordinary->is_allocated() && !ordinary->is_deferred(), "ordinary Buffer behavior changed");
        check(ordinary_view->address() == ordinary->address(), "ordinary view behavior changed");
    }
    check(bytes() == initial, "ordinary SDK allocation/retirement regressed");
    device->close();
    std::cout << nlohmann::json{{"status", "PASS"}, {"checks", checks},
        {"described_live_bytes_per_bank", described}, {"mock_capacity_bytes_per_bank", capacity},
        {"physical_devices_opened", 0}, {"training_updates", 0},
        {"scope", "DEFERRED_BUFFER_LIFECYCLE_ONLY;NOT_RECORDING_OR_FIT_QUALIFICATION"}}.dump() << '\n';
}

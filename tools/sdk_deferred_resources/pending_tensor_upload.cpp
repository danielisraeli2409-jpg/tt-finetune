// Immutable snapshots of actual packed HOST tensor uploads; SDK mock only.
// Does not qualify device data transfer or complete training resource coverage.
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/tensor/impl/tensor_impl.hpp>
#include <tt-metalium/experimental/tensor/tensor_apis.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/types.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <optional>
#include <set>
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
template<class F> void rejects(F&& action, const char* reason) {
    bool rejected = false;
    try { action(); } catch (const std::exception&) { rejected = true; }
    check(rejected, reason);
}
class Observer final : public IResourceConstructionProcessor {
public:
    size_t budget = 0;
    std::set<size_t> described, retired;
    std::vector<PendingHostTensorUpload> uploads;
    bool callback_error = false;
    void track_buffer_description(const Buffer* buffer, const Buffer*, bool) override {
        if (!described.insert(buffer->unique_id()).second) throw std::runtime_error("duplicate description");
    }
    void track_buffer_retirement(const Buffer* buffer) noexcept override {
        try {
            if (!described.contains(buffer->unique_id()) || !retired.insert(buffer->unique_id()).second)
                callback_error = true;
        } catch (...) { callback_error = true; }
    }
    void track_pending_tensor_upload(const HostTensor& host, const MeshTensor& target) override {
        uploads.push_back(PendingHostTensorUpload::capture(host, target, budget));
    }
};
class Scope {
public:
    explicit Scope(const std::shared_ptr<Observer>& observer) {
        GraphTracker::instance().push_processor(observer);
    }
    ~Scope() { GraphTracker::instance().pop_processor(); }
};
}

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device = distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device), "SDK mock is required");
    auto& cq = device->mesh_command_queue();
    const auto live = [&] { return mock::extract_mock_allocator_state(*device).total_allocated_size(); };
    const auto initial = live();
    const TensorSpec spec(Shape{1,3,37},
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    const auto topology = TensorTopology::create_fully_replicated_tensor_topology(device->shape());
    const auto old_topology = TensorTopology::create_sharded_tensor_topology(device->shape(), 2);
    check(old_topology != topology, "fixture does not exercise the original metadata transition");
    auto packed = tensor_impl::allocate_host_buffer(spec);
    auto bytes = packed.view_bytes();
    check(bytes.size() == spec.compute_packed_buffer_size_bytes() && bytes.size() > 1*3*37*2,
          "fixture does not contain physical tile padding");
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = std::byte((i*37+19)&255);
    const uint16_t positive_zero = 0x0000, negative_zero = 0x8000;
    std::memcpy(bytes.data(), &positive_zero, sizeof(positive_zero));
    std::memcpy(bytes.data()+2, &negative_zero, sizeof(negative_zero));
    std::memcpy(bytes.data()+bytes.size()-2, &negative_zero, sizeof(negative_zero));
    const std::vector<std::byte> original(bytes.begin(), bytes.end());
    auto distributed = DistributedHostBuffer::create(device->get_view());
    const distributed::MeshCoordinate coord{0,0};
    distributed.emplace_shard(coord, [&] { return packed; });
    auto host = HostTensor::from_buffer(std::move(distributed), spec, topology);
    auto observer = std::make_shared<Observer>();
    std::optional<MeshTensor> target;
    std::weak_ptr<Buffer> weak_owner;
    size_t owner_id = 0, mirror_id = 0;
    {
        Scope scope(observer);
        target.emplace(MeshTensor::allocate_on_device(*device, spec, old_topology));
        check(target->mesh_buffer().is_deferred() && live() == initial,
              "ordinary target construction allocated storage during collection");
        auto* owner = target->mesh_buffer().get_backing_buffer();
        auto* mirror = target->mesh_buffer().get_reference_buffer();
        owner_id = owner->unique_id(); mirror_id = mirror->unique_id(); weak_owner = owner->weak_from_this();
        const auto descriptions = observer->described.size();
        observer->budget = original.size()-1;
        rejects([&] { enqueue_write_tensor(cq, host, *target); }, "explicit HOST snapshot budget was ignored");
        check(observer->uploads.empty() && live() == initial, "rejected upload allocated destination storage");
        check(target->tensor_topology() == topology && target->tensor_spec() == spec,
              "original post-write metadata transition was lost before collection");
        observer->budget = original.size();
        enqueue_write_tensor(cq, host, *target);
        check(observer->uploads.size() == 1 && observer->uploads[0].snapshot_bytes() == original.size(),
              "uniform write was not captured exactly once");
        const auto& upload = observer->uploads[0];
        check(upload.destination_resource_id() == owner_id && upload.tensor_spec() == spec &&
              upload.tensor_topology() == topology, "pending upload lost the post-transition destination contract");
        check(target->mesh_buffer().get_backing_buffer() == owner &&
              target->mesh_buffer().get_reference_buffer() == mirror &&
              owner->unique_id() == owner_id && mirror->unique_id() == mirror_id &&
              observer->described.size() == descriptions && observer->retired.empty() && live() == initial,
              "metadata transition replaced, allocated or retired original storage");
        rejects([&] { upload.replay(cq, *target); }, "upload replay occurred during collection");
        rejects([&] { enqueue_write_tensor(cq, original.data(), *target, BufferRegion{0, original.size()}); },
                "raw/partial upload silently escaped collection");
        rejects([&] { non_uniform_data_movement::enqueue_write_tensor(cq, host, *target); },
                "nonuniform upload silently escaped collection");
        rejects([&] { non_uniform_data_movement::enqueue_write_tensor(cq, host, *device); },
                "nonuniform upload allocated an untracked result");
        check(observer->described.size() == descriptions && observer->uploads.size() == 1,
              "unsupported transfer produced a partial resource representation");
    }
    const auto& upload = observer->uploads[0];
    std::fill(bytes.begin(), bytes.end(), std::byte{0x7f});
    size_t visited = 0;
    upload.visit_snapshot_shards([&](const auto& shard_coord, std::span<const std::byte> snapshot) {
        ++visited;
        check(shard_coord == coord && snapshot.size() == original.size() &&
              std::equal(snapshot.begin(), snapshot.end(), original.begin()),
              "source mutation changed packed snapshot bytes, signed zeros or padding");
    });
    check(visited == 1, "uniform local shard snapshot coverage changed");
    rejects([&] { upload.replay(cq, *target); }, "upload replay admitted unplaced destination storage");
    {
        auto wrong = MeshTensor::allocate_on_device(*device, spec, topology);
        rejects([&] { upload.replay(cq, wrong); }, "same-spec replacement destination generation was accepted");
    }
    check(live() == initial, "negative replay leaked physical storage");
    target->materialize();
    const auto placed = live();
    check(placed > initial && target->mesh_buffer().get_backing_buffer()->unique_id() == owner_id &&
          target->mesh_buffer().get_reference_buffer()->unique_id() == mirror_id,
          "physical materialization replaced the original upload destination");
    const auto descriptions = observer->described.size(), retirements = observer->retired.size();
    upload.replay(cq, *target);
    check(live() == placed && observer->described.size() == descriptions &&
          observer->retired.size() == retirements && target->tensor_spec() == spec &&
          target->tensor_topology() == topology &&
          target->mesh_buffer().get_backing_buffer()->unique_id() == owner_id &&
          target->mesh_buffer().get_reference_buffer()->unique_id() == mirror_id,
          "ordinary replay changed ownership, metadata or physical allocation");
    target.reset();
    check(weak_owner.expired() && observer->retired.contains(owner_id) &&
          observer->retired.contains(mirror_id) && !observer->callback_error && live() == initial,
          "pending snapshot prolonged destination storage ownership or lost retirement");
    {
        auto replacement = MeshTensor::allocate_on_device(*device, spec, topology);
        rejects([&] { upload.replay(cq, replacement); }, "expired original destination generation was rebound");
    }
    check(live() == initial, "upload controls did not release all physical storage");
    device->close();
    std::cout << nlohmann::json{{"status","PASS"},{"checks",checks},{"snapshot_bytes",original.size()},
        {"physical_devices_opened",0},{"training_updates",0},
        {"scope","UNIFORM_PACKED_HOST_UPLOAD_SNAPSHOT;NOT_DEVICE_TRANSFER_OR_COMPLETE_RECORDING"}}.dump() << '\n';
}

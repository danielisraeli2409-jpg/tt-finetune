// Resource-construction propagation through the real SDK device-bound workers.
// No physical device, command execution, or numerical training is used.
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_device.hpp>
#include "impl/threading/thread_pool.hpp"
#include <nlohmann/json.hpp>
#include <atomic>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

using namespace tt::tt_metal;
namespace mock = tt::tt_metal::experimental;
namespace {
std::atomic<size_t> checks = 0;
void check(bool value, const char* why) {
    ++checks;
    if (!value) throw std::runtime_error(why);
}

class Observer final : public IResourceConstructionProcessor {
public:
    std::mutex mutex;
    std::set<size_t> described;
    std::set<size_t> retired;
    std::set<std::thread::id> threads;
    std::atomic<bool> callback_error = false;

    void track_buffer_description(const Buffer* buffer, const Buffer* owner, bool) override {
        std::lock_guard lock(mutex);
        if (!described.insert(buffer->unique_id()).second ||
            (owner && !described.contains(owner->unique_id()))) {
            throw std::runtime_error("worker description has duplicate identity or missing owner");
        }
        threads.insert(std::this_thread::get_id());
    }
    void track_buffer_retirement(const Buffer* buffer) noexcept override {
        try {
            std::lock_guard lock(mutex);
            if (!described.contains(buffer->unique_id()) || !retired.insert(buffer->unique_id()).second) {
                callback_error = true;
            }
        } catch (...) { callback_error = true; }
    }
    void validate(size_t expected) {
        std::lock_guard lock(mutex);
        check(!callback_error.load() && described.size() == expected && retired == described,
              "worker resource descriptions and retirements differ");
    }
};

class Scope {
public:
    explicit Scope(const std::shared_ptr<Observer>& observer) { GraphTracker::instance().push_processor(observer); }
    ~Scope() { GraphTracker::instance().pop_processor(); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

void construct_deferred_root(distributed::MeshDevice* device, const Observer* observer, bool alias = false) {
    check(GraphTracker::instance().resource_construction_processor() == observer,
          "SDK worker did not receive the submitting resource observer");
    check(!GraphTracker::instance().is_enabled(), "worker propagation enabled legacy graph capture");
    auto root = Buffer::create(device, 8192, 2048, BufferType::DRAM);
    check(root->is_deferred() && !root->is_allocated(), "ordinary SDK worker root allocated physical storage");
    if (alias) {
        auto view = root->view(BufferRegion{2048, 4096});
        check(view->is_deferred() && view->root_buffer().get() == root.get(),
              "worker alias lost deferred ownership");
    }
}

class ExpectedTaskFailure : public std::runtime_error {
public:
    ExpectedTaskFailure() : std::runtime_error("expected SDK worker task failure") {}
};
}  // namespace

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device = distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device) != nullptr, "SDK mock device required");
    const auto initial = mock::extract_mock_allocator_state(*device).total_allocated_size();
    const auto initial_processors = GraphTracker::instance().get_processors();
    const auto calling_thread = std::this_thread::get_id();
    // These are the actual SDK worker implementation, not a test executor.
    auto workers = create_device_bound_thread_pool(extract_context_id(device.get()), 1);
    auto nested_workers = create_device_bound_thread_pool(extract_context_id(device.get()), 1);
    auto outer = std::make_shared<Observer>();
    auto inner = std::make_shared<Observer>();
    {
        Scope scope(outer);
        workers->enqueue([&] {
            check(std::this_thread::get_id() != calling_thread, "device-bound task ran synchronously");
            construct_deferred_root(device.get(), outer.get(), true);
            nested_workers->enqueue([&] { construct_deferred_root(device.get(), outer.get()); });
        });
    }
    // The submitting scope has already ended; the task retains its observer.
    workers->wait();
    nested_workers->wait();
    outer->validate(3);
    check(outer->threads.size() == 2 && !outer->threads.contains(calling_thread),
          "nested SDK submission did not run on both real worker threads");
    check(mock::extract_mock_allocator_state(*device).total_allocated_size() == initial,
          "captured worker construction changed physical allocations");

    {
        Scope scope(outer);
        workers->enqueue([&] {
            construct_deferred_root(device.get(), outer.get());
            {
                Scope nested(inner);
                nested_workers->enqueue([&] { construct_deferred_root(device.get(), inner.get(), true); });
            }
            construct_deferred_root(device.get(), outer.get());
        });
    }
    workers->wait();
    nested_workers->wait();
    outer->validate(5);
    inner->validate(2);

    {
        Scope scope(outer);
        workers->enqueue([&] {
            Scope nested(inner);
            construct_deferred_root(device.get(), inner.get());
            throw ExpectedTaskFailure();
        });
    }
    bool rethrown = false;
    try { workers->wait(); } catch (const ExpectedTaskFailure&) { rethrown = true; }
    check(rethrown, "SDK executor did not preserve its original task exception");
    inner->validate(3);
    workers->enqueue([&] {
        check(!GraphTracker::instance().resource_construction_processor() &&
                  GraphTracker::instance().get_processors().empty(),
              "resource observer leaked onto an uncaptured worker task after an exception");
        auto ordinary = Buffer::create(device.get(), 4096, 2048, BufferType::DRAM);
        check(ordinary->is_allocated() && !ordinary->is_deferred(), "uncaptured worker allocation was changed");
    });
    workers->wait();
    nested_workers->enqueue([&] {
        check(GraphTracker::instance().get_processors().empty(), "nested task leaked its observer");
    });
    nested_workers->wait();
    outer->validate(5);
    inner->validate(3);
    check(GraphTracker::instance().get_processors() == initial_processors,
          "worker propagation changed caller's original processor stack");
    check(mock::extract_mock_allocator_state(*device).total_allocated_size() == initial,
          "SDK worker task lifecycle leaked physical allocation");
    workers.reset();
    nested_workers.reset();
    device->close();
    std::cout << nlohmann::json{{"status", "PASS"}, {"checks", checks.load()},
        {"training_updates", 0}, {"physical_devices_opened", 0},
        {"scope", "SDK_WORKER_RESOURCE_PROPAGATION;NOT_COMPLETE_RECORDING"}}.dump() << '\n';
}

// HOST-only collection within the canonical Resident controller. The normal
// hardware binary never links this control and retains its exact lease check.
#pragma once
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_device.hpp>
#include "impl/program/dispatch.hpp"
#include <fstream>
#include <filesystem>
#include <mutex>
#include <nlohmann/json.hpp>

namespace tt_finetune::preflight {
namespace metal=tt::tt_metal;
using Json=nlohmann::json;

inline void reject_physical_descriptors() {
    for (const auto& handle:std::filesystem::directory_iterator("/proc/self/fd")) {
        std::error_code error;
        const auto target=std::filesystem::read_symlink(handle.path(),error);
        if (!error && target.string().starts_with("/dev/tenstorrent/"))
            throw std::runtime_error("Mock preflight must never own a physical device");
    }
}

class Events final:public metal::IGraphProcessor {
    std::ofstream stream;
    std::mutex lock;
    size_t sequence=0;
    bool failed=false;
    void append(Json event) {
        append_encoded([&](size_t seq){event["seq"]=seq;return event.dump();});
    }
public:
    // Snapshot SDK fields before the journal mutex. Only sequencing and writing
    // may run under the lock shared with concurrent CB observations.
    template<class Encode, class... Fields> void append_encoded(Encode&& encode, Fields... fields) {
        std::lock_guard guard(lock);
        stream<<encode(sequence++,fields...)<<'\n';
        if (!stream.good()) failed=true;
    }
    explicit Events(const std::filesystem::path& dest) {
        if (std::filesystem::exists(dest)) throw std::runtime_error("Refuse to overwrite recording");
        stream.open(dest);
        if (!stream.good()) throw std::runtime_error("Cannot open resource event stream");
    }
    bool is_capture_processor()const override {return false;}
    void track_allocate(const metal::Buffer* b)override {
        append({{"op","allocate"},{"id",b->unique_id()},{"pool",static_cast<unsigned>(b->buffer_type())},
                {"device",reinterpret_cast<uintptr_t>(b->device())},{"layout",static_cast<unsigned>(b->buffer_layout())},
                {"bytes",b->size()},{"page",b->page_size()},{"per_bank",b->aligned_size_per_bank()},
                {"alignment",b->alignment()},{"bottom_up",b->bottom_up()},{"address",b->address()}});
    }
    void track_deallocate(metal::Buffer* b)override {
        append({{"op","retire"},{"id",b->unique_id()},{"address",b->address()}});
    }
    void track_allocate_cb(const CoreRangeSet& s,uint64_t address,uint64_t bytes,bool global,
                           const metal::IDevice* d)override {
        Json cores=Json::array();
        for (const auto& r:s.ranges()) cores.push_back({r.start_coord.x,r.start_coord.y,r.end_coord.x,r.end_coord.y});
        append({{"op","cb"},{"device",reinterpret_cast<uintptr_t>(d)},{"global",global},
                {"cores",std::move(cores)},{"address",address},{"bytes",bytes}});
    }
    void track_deallocate_cb(const metal::IDevice* d)override {
        append({{"op","end_cb"},{"device",reinterpret_cast<uintptr_t>(d)}});
    }
    void stage(std::string_view name){ append({{"op","stage"},{"name",name}}); }
    void check() {
        std::lock_guard guard(lock);
        stream.flush();
        if(failed || !stream.good()) throw std::runtime_error("Lost resource observations");
    }
};

class Session {
    metal::program_dispatch::DispatchResourcePreparationScope dispatch_metadata;
    std::shared_ptr<Events> events;
public:
    explicit Session(const char* file) {
        reject_physical_descriptors();
        if (!std::getenv("TT_METAL_TESTING_CAPTURE_MOCK_WRITES") ||
            std::string_view(std::getenv("TT_METAL_TESTING_CAPTURE_MOCK_WRITES"))!="1")
            throw std::runtime_error("Complete mock command writes required");
        metal::experimental::configure_mock_mode(tt::ARCH::BLACKHOLE,1);
        events=std::make_shared<Events>(std::string(file)+".resources.jsonl");
        metal::GraphTracker::instance().push_processor(events);
    }
    Session(const Session&)=delete;
    ~Session(){ metal::GraphTracker::instance().pop_processor(); }
    void opened(metal::distributed::MeshDevice& mesh) {
        reject_physical_descriptors();
        if (!metal::experimental::get_mock_allocator(mesh)) throw std::runtime_error("Expected SDK mock");
        events->stage("opened");
    }
    void stage(std::string_view name) { events->stage(name); }
    void ready() {
        events->stage("before_first_replay");
        events->check();
        reject_physical_descriptors();
    }
};
}

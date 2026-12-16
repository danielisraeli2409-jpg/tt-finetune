// Engine-side collection from actual SDK constructors, factories and owners.
// This observes resources; it is not an allocator or an execution simulator.
#pragma once

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/tensor/tensor_apis.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include "impl/program/program_device_map.hpp"
#include <nlohmann/json.hpp>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace tt_finetune::physical_resources {
using namespace tt::tt_metal;

class ResourceCollector final : public IResourceConstructionProcessor {
public:
    struct Limits {
        size_t objects;
        size_t events;
        size_t programs;
        size_t snapshot_bytes;
    };
    struct ProgramRecord {
        PendingProgramDescriptor descriptor;
        std::string operation;
        uint64_t hash;
        std::string canonical_key;
        size_t factory;
        bool cache_hit;
        size_t ordinal;
        nlohmann::json compiled_resources;
    };

    explicit ResourceCollector(Limits limits) : limits_(limits) {
        if (!limits.objects || !limits.events || !limits.programs) {
            throw std::invalid_argument("Explicit resource-collection limits are required");
        }
    }

    void track_buffer_description(const Buffer* buffer, const Buffer* owner, bool borrowed) override {
        std::lock_guard lock(mutex_);
        guard_locked();
        try {
            if (!buffer || objects_.contains(buffer->unique_id()) || objects_.size() >= limits_.objects) {
                throw std::runtime_error("Missing, duplicate or over-budget SDK resource description");
            }
            const auto id = buffer->unique_id();
            const auto parent = owner ? owner->unique_id() : id;
            if (owner && (!objects_.contains(parent) || objects_.at(parent).retired)) {
                throw std::runtime_error("SDK resource has no live recorded physical parent");
            }
            const auto root = owner ? objects_.at(parent).root : id;
            if (owner && objects_.at(root).retired) {
                throw std::runtime_error("SDK alias refers to a retired physical owner");
            }
            auto weak = const_cast<Buffer*>(buffer)->weak_from_this();
            if (weak.expired()) throw std::runtime_error("SDK published a resource without shared ownership");
            const auto contract = PendingProgramDescriptor::describe_resource(*const_cast<Buffer*>(buffer),root);
            const auto offset = buffer->root_buffer_region().offset;
            if (owner) {
                const auto bytes = objects_.at(root).description.at("bytes").get<uint64_t>();
                if (offset > bytes || buffer->size() > bytes-offset) {
                    throw std::runtime_error("SDK alias exceeds its recorded physical root");
                }
            }
            auto event = resource_document(contract);
            event["event"] = "describe";
            event["owner"] = owner ? nlohmann::json(parent) : nlohmann::json(nullptr);
            event["borrowed"] = borrowed;
            event["allocator_identity"] = reinterpret_cast<uintptr_t>(buffer->device()->allocator_impl().get());
            ensure_event_locked();
            objects_.emplace(id, Object{weak,root,false,event,contract});
            buffer_events_.push_back(event);
            append_locked({{"kind","buffer"}, {"buffer_event",buffer_events_.size()-1}});
        } catch (...) {
            error_ = std::current_exception();
            throw;
        }
    }

    void track_buffer_retirement(const Buffer* buffer) noexcept override {
        try {
            std::lock_guard lock(mutex_);
            guard_locked();
            if (!buffer || !objects_.contains(buffer->unique_id()) || objects_.at(buffer->unique_id()).retired) {
                throw std::runtime_error("SDK retirement lacks a unique preceding description");
            }
            ensure_event_locked();
            auto& object = objects_.at(buffer->unique_id());
            object.retired = true;
            buffer_events_.push_back({{"event","retire"}, {"id",buffer->unique_id()}});
            append_locked({{"kind","buffer"}, {"buffer_event",buffer_events_.size()-1}});
        } catch (...) {
            // Destructor callbacks cannot throw; every later consumer must see
            // this failure and refuse to use a partially observed lifetime graph.
            std::lock_guard lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
    }

    std::optional<size_t> resource_owner_id(const Buffer& buffer) const override {
        std::lock_guard lock(mutex_);
        guard_locked();
        const auto it = objects_.find(buffer.unique_id());
        if (it == objects_.end() || it->second.retired) return std::nullopt;
        return it->second.root;
    }
    std::weak_ptr<Buffer> resource_buffer(size_t id) const override {
        std::lock_guard lock(mutex_);
        guard_locked();
        const auto it = objects_.find(id);
        return it == objects_.end() || it->second.retired ? std::weak_ptr<Buffer>{} : it->second.weak;
    }

    void track_pending_program(const PendingProgramDescriptor& descriptor, std::string_view operation,
                               uint64_t hash, std::string_view key, size_t factory, bool hit) override {
        std::lock_guard lock(mutex_);
        guard_locked();
        try {
            append_program_locked(descriptor,operation,hash,key,factory,hit,nullptr);
        } catch (...) {
            error_ = std::current_exception();
            throw;
        }
    }

    void track_pending_compiled_program(
        const PendingProgramDescriptor& descriptor, const PendingCompiledProgram& compiled,
        std::string_view operation, uint64_t hash, std::string_view key, size_t factory, bool hit) override {
        std::lock_guard lock(mutex_);
        guard_locked();
        try {
            append_compiled_locked(descriptor,compiled,nullptr,operation,hash,key,factory,hit);
        } catch (...) {
            error_=std::current_exception();
            throw;
        }
    }

    // Kept source-compatible with the earlier component SDK; on the complete
    // SDK this exact signature overrides its binary-owner notification.
    void track_pending_compiled_program(
        const PendingProgramDescriptor& descriptor, const PendingCompiledProgram& compiled,
        const distributed::MeshBuffer* binary_storage, std::string_view operation, uint64_t hash,
        std::string_view key, size_t factory, bool hit) {
        std::lock_guard lock(mutex_);
        guard_locked();
        try {
            append_compiled_locked(descriptor,compiled,binary_storage,operation,hash,key,factory,hit);
        } catch (...) {
            error_=std::current_exception();
            throw;
        }
    }

    void track_pending_tensor_upload(const HostTensor& host, const MeshTensor& target) override {
        // Serialize budget reservation and the copy; concurrent SDK workers
        // cannot each consume the same remaining HOST-memory budget.
        std::lock_guard lock(mutex_);
        guard_locked();
        try {
        ensure_event_locked();
        auto snapshot = PendingHostTensorUpload::capture(host,target,limits_.snapshot_bytes-snapshot_bytes_);
        const auto id = snapshot.destination_resource_id();
        if (!objects_.contains(id) || objects_.at(id).retired) {
            throw std::runtime_error("Pending upload has no live recorded destination");
        }
        snapshot_bytes_ += snapshot.snapshot_bytes();
        uploads_.push_back(std::move(snapshot));
        append_locked({{"kind","upload"}, {"upload",uploads_.size()-1}, {"destination",id}});
        } catch (...) {
            error_ = std::current_exception();
            throw;
        }
    }

    // Caller supplies actual controller boundaries. This records surviving
    // ownership without synthesizing frees or restarting object generations.
    void boundary(std::string name) {
        std::lock_guard lock(mutex_);
        guard_locked();
        if (name.empty()) throw std::invalid_argument("Resource boundary must have an identity");
        ensure_event_locked();
        append_locked({{"kind","boundary"}, {"name",std::move(name)}, {"live_roots",live_roots_locked()}});
    }
    bool retired(size_t id) const {
        std::lock_guard lock(mutex_);
        guard_locked();
        return objects_.at(id).retired;
    }
    size_t program_count() const { std::lock_guard lock(mutex_); guard_locked(); return programs_.size(); }
    size_t upload_count() const { std::lock_guard lock(mutex_); guard_locked(); return uploads_.size(); }
    size_t snapshot_bytes() const { std::lock_guard lock(mutex_); guard_locked(); return snapshot_bytes_; }
    ProgramRecord program(size_t index) const {
        std::lock_guard lock(mutex_); guard_locked(); return programs_.at(index);
    }
    PendingHostTensorUpload upload(size_t index) const {
        std::lock_guard lock(mutex_); guard_locked(); return uploads_.at(index);
    }

    nlohmann::json snapshot() const {
        std::lock_guard lock(mutex_);
        guard_locked();
        nlohmann::json programs = nlohmann::json::array();
        for (const auto& program : programs_) {
            nlohmann::json resources = nlohmann::json::array(), slots = nlohmann::json::array();
            for (const auto& r : program.descriptor.resources()) {
                resources.push_back(resource_document(r));
            }
            for (const auto& s : program.descriptor.typed_slots()) {
                slots.push_back({{"kind",static_cast<int>(s.kind)}, {"kernel",s.kernel_index},
                    {"cb",s.cb_index}, {"core",{s.core.x,s.core.y}}, {"argument",s.arg_index},
                    {"resource",s.resource_id}, {"offset",s.address_offset}});
            }
            // TTNN's canonical key appends binary scalar/shape fields after
            // the operation name. Keep the live key byte-for-byte for lookup.
            std::string encoded;
            encoded.reserve(program.canonical_key.size() * 2);
            constexpr char digits[] = "0123456789abcdef";
            for (unsigned char byte : program.canonical_key) {
                encoded.push_back(digits[byte >> 4]);
                encoded.push_back(digits[byte & 15]);
            }
            programs.push_back({{"operation",program.operation}, {"cache_hash",program.hash},
                {"canonical_key",encoded}, {"canonical_key_encoding","hex"}, {"factory",program.factory},
                {"cache_hit",program.cache_hit}, {"ordinal",program.ordinal},
                {"resources",resources}, {"typed_slots",slots}, {"compiled_resources",program.compiled_resources}});
        }
        return {{"scope","ACTUAL_SDK_RESOURCE_EVENTS;NOT_COMPLETE_TRAINING_ADMISSION"},
            {"buffer_events",buffer_events_}, {"events",events_}, {"programs",programs},
            {"snapshot_bytes",snapshot_bytes_}, {"upload_count",uploads_.size()},
            {"live_roots",live_roots_locked()}, {"retirements_inferred",false},
            {"complete_training_program",false}};
    }

    void abandon_scope() noexcept {
        std::lock_guard lock(mutex_);
        abandoned_ = true;
    }

private:
    struct Object {
        std::weak_ptr<Buffer> weak;
        size_t root;
        bool retired;
        nlohmann::json description;
        PendingProgramDescriptor::Resource contract;
    };
    void append_program_locked(const PendingProgramDescriptor& descriptor, std::string_view operation,
                               uint64_t hash, std::string_view key, size_t factory, bool hit,
                               nlohmann::json compiled) {
        if (operation.empty() || key.empty() || programs_.size() >= limits_.programs) {
            throw std::runtime_error("Missing or over-budget actual SDK operation/cache identity");
        }
        for (const auto& resource : descriptor.resources()) {
            const auto it = objects_.find(resource.resource_id);
            if (it == objects_.end() || it->second.retired ||
                it->second.root != resource.physical_owner_id || objects_.at(it->second.root).retired) {
                throw std::runtime_error("Pending SDK program refers to an unknown or retired physical owner");
            }
            if (!PendingProgramDescriptor::same_physical_contract(it->second.contract,resource)) {
                throw std::runtime_error("SDK resource geometry mutated without a recorded lifetime contract");
            }
        }
        ensure_event_locked();
        programs_.push_back({descriptor,std::string(operation),hash,std::string(key),factory,hit,events_.size(),std::move(compiled)});
        append_locked({{"kind","program"}, {"program",programs_.size()-1}});
    }
    void append_compiled_locked(
        const PendingProgramDescriptor& descriptor,const PendingCompiledProgram& compiled,
        const distributed::MeshBuffer* binary_storage,std::string_view operation,uint64_t hash,
        std::string_view key,size_t factory,bool hit) {
            const auto resources=compiled.resources();
            const auto expected=descriptor.resources();
            if (resources.size()!=expected.size()) throw std::runtime_error("Compiled SDK resources lost their descriptor");
            for (size_t i=0;i<resources.size();++i) {
                if (resources[i].resource_id!=expected[i].resource_id ||
                    resources[i].physical_owner_id!=expected[i].physical_owner_id ||
                    !PendingProgramDescriptor::same_physical_contract(resources[i],expected[i])) {
                    throw std::runtime_error("Compiled SDK resources refer to stale generations or geometry");
                }
            }
            auto metadata=compiled_document(compiled);
            metadata["kernel_binary_owner"]=nullptr;
            if (binary_storage) {
                const auto* buffer=binary_storage->get_backing_buffer();
                if (!buffer || !objects_.contains(buffer->unique_id())) {
                    throw std::runtime_error("Compiled kernel storage has no actual recorded owner");
                }
                const auto& owner=objects_.at(buffer->unique_id());
                if (owner.retired || owner.root!=buffer->unique_id() ||
                    owner.description.at("bytes")!=metadata.at("binary_bytes") ||
                    !PendingProgramDescriptor::same_physical_contract(owner.contract,
                        PendingProgramDescriptor::describe_resource(*const_cast<Buffer*>(buffer),owner.root))) {
                    throw std::runtime_error("Compiled kernel storage changed its original physical contract");
                }
                metadata["kernel_binary_owner"]=buffer->unique_id();
            }
            append_program_locked(descriptor,operation,hash,key,factory,hit,std::move(metadata));
    }
    static nlohmann::json compiled_document(const PendingCompiledProgram& compiled) {
        const auto& metadata=compiled.dispatch_resource_metadata();
        nlohmann::json regions=nlohmann::json::array(), transfers=nlohmann::json::array();
        for (const auto& [core,intervals]:compiled.static_l1_regions()) {
            regions.push_back({{"core",{core.x,core.y}}, {"intervals",intervals}});
        }
        for (const auto& [cores,destinations,kernel]:metadata.kernel_bins) {
            auto target=std::visit([](const auto& value) -> nlohmann::json {
                if constexpr (std::is_same_v<std::decay_t<decltype(value)>,CoreCoord>) {
                    return {{"kind","core"},{"coordinate",{value.x,value.y}}};
                } else {
                    return {{"kind","range"},{"start",{value.start_coord.x,value.start_coord.y}},
                            {"end",{value.end_coord.x,value.end_coord.y}}};
                }
            },cores);
            transfers.push_back({{"cores",target}, {"destinations",destinations},
                {"core_type",static_cast<int>(kernel.core_type)},
                {"processor_class",static_cast<int>(kernel.processor_class)},
                {"dst_base_addrs",kernel.dst_base_addrs}, {"page_offsets",kernel.page_offsets},
                {"lengths",kernel.lengths}, {"processor_ids",kernel.processor_ids}});
        }
        return {{"scope","ORIGINAL_COMPILED_CLASSIC_PROGRAM_METADATA"},
            {"program_id",compiled.compiled_program_id()},
            {"binary_bytes",metadata.binary_data.size()*sizeof(uint32_t)},
            {"active_cores",metadata.num_active_cores}, {"kernel_transfers",transfers},
            {"static_l1_regions",regions}, {"complete_physical_resources",false},
            {"command_storage",nullptr}};
    }
    static nlohmann::json resource_document(const PendingProgramDescriptor::Resource& r) {
        nlohmann::json result{{"id",r.resource_id}, {"root",r.root_resource_id},
            {"owner",r.physical_owner_id}, {"context",r.context_id}, {"device",r.device_id},
            {"bytes",r.size}, {"root_bytes",r.root_size}, {"offset",r.root_offset},
            {"page_bytes",r.page_size}, {"aligned_page_bytes",r.aligned_page_size},
            {"alignment",r.alignment}, {"aligned_bytes",r.aligned_size},
            {"bytes_per_bank",r.aligned_size_per_bank}, {"pool",static_cast<int>(r.buffer_type)},
            {"layout",static_cast<int>(r.buffer_layout)}, {"bottom_up",r.bottom_up},
            {"sub_device_id",r.sub_device_id ? nlohmann::json(r.sub_device_id->get()) : nlohmann::json(nullptr)},
            {"shard",nullptr}, {"distribution",nullptr}};
        if (const auto& optional=r.sharding.shard_spec()) {
            const auto& shard=*optional;
            nlohmann::json ranges=nlohmann::json::array();
            for (const auto& range:shard.grid().ranges()) {
                ranges.push_back({range.start_coord.x,range.start_coord.y,range.end_coord.x,range.end_coord.y});
            }
            result["shard"]={{"core_ranges",ranges},{"shape",shard.shape()},
                {"orientation",static_cast<int>(shard.orientation())},
                {"page_shape",shard.page_shape},{"tensor_pages",shard.tensor2d_shape_in_pages}};
        }
        if (const auto& optional=r.sharding.buffer_distribution_spec()) {
            const auto& distribution=*optional;
            nlohmann::json cores=nlohmann::json::array();
            for (const auto& core:distribution.cores()) cores.push_back({core.x,core.y});
            const auto tensor=distribution.tensor_shape_in_pages().view();
            const auto shard=distribution.shard_shape_in_pages().view();
            result["distribution"]={{"tensor_pages",std::vector<uint32_t>(tensor.begin(),tensor.end())},
                {"shard_pages",std::vector<uint32_t>(shard.begin(),shard.end())}, {"cores",cores},
                {"strategy",static_cast<int>(distribution.shard_distribution_strategy())}};
        }
        return result;
    }
    void guard_locked() const {
        if (error_) std::rethrow_exception(error_);
        if (abandoned_) throw std::runtime_error("SDK resource construction exited with an unrecorded failure");
    }
    void ensure_event_locked() const {
        if (events_.size() >= limits_.events) throw std::runtime_error("Resource event budget exhausted");
    }
    void append_locked(nlohmann::json event) {
        event["ordinal"] = events_.size();
        events_.push_back(std::move(event));
    }
    std::vector<size_t> live_roots_locked() const {
        std::vector<size_t> roots;
        for (const auto& [id,object] : objects_) if (id == object.root && !object.retired) roots.push_back(id);
        return roots;
    }
    const Limits limits_;
    mutable std::mutex mutex_;
    std::exception_ptr error_;
    bool abandoned_ = false;
    std::map<size_t,Object> objects_;
    nlohmann::json buffer_events_ = nlohmann::json::array();
    nlohmann::json events_ = nlohmann::json::array();
    std::vector<ProgramRecord> programs_;
    std::vector<PendingHostTensorUpload> uploads_;
    size_t snapshot_bytes_ = 0;
};

class ResourceConstructionScope {
public:
    explicit ResourceConstructionScope(const std::shared_ptr<ResourceCollector>& collector) :
        collector_(collector), exceptions_(std::uncaught_exceptions()) {
        if (!collector || GraphTracker::instance().resource_construction_processor()) {
            throw std::logic_error("A resource collector requires its own explicit SDK scope");
        }
        GraphTracker::instance().push_processor(collector);
    }
    ~ResourceConstructionScope() {
        GraphTracker::instance().pop_processor();
        if (std::uncaught_exceptions() > exceptions_) collector_->abandon_scope();
    }
    ResourceConstructionScope(const ResourceConstructionScope&) = delete;
    ResourceConstructionScope& operator=(const ResourceConstructionScope&) = delete;
private:
    std::shared_ptr<ResourceCollector> collector_;
    int exceptions_;
};
}  // namespace tt_finetune::physical_resources

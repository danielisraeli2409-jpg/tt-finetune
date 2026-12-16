// Original kernel compiler and dispatch metadata before tensor placement.
// SDK mock only; no physical devices or training updates.
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include <ttnn/operations/eltwise/unary/device/unary_device_operation.hpp>
#include "impl/buffers/circular_buffer.hpp"
#include "impl/program/program_impl.hpp"
#include "impl/program/program_device_map.hpp"
#include "sdk_build_identity.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <concepts>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace tt::tt_metal;
namespace mock = tt::tt_metal::experimental;
namespace {
template<class T> concept HasProgramImpl = requires(T& value) { value.impl(); };
static_assert(!HasProgramImpl<PendingCompiledProgram>);
static_assert(!std::convertible_to<PendingCompiledProgram, Program>);
static_assert(!std::copy_constructible<PendingCompiledProgram>);
size_t checks = 0;
void check(bool value, const char* reason) { ++checks; if (!value) throw std::runtime_error(reason); }
template<class F> void rejects(F&& action, const char* reason) {
    bool rejected = false;
    try { action(); } catch (const std::exception&) { rejected = true; }
    check(rejected, reason);
}
using Pending = PendingProgramDescriptor;
using Unary = ttnn::operations::unary::UnaryDeviceOperation;
Pending::KnownBuffer known(const Tensor& tensor) {
    return {tensor.buffer()->weak_from_this(), tensor.mesh_tensor().mesh_buffer().get_backing_buffer()->weak_from_this()};
}
std::array<size_t,4> identities(const Tensor& input, const Tensor& output) {
    return {input.buffer()->unique_id(), input.mesh_tensor().mesh_buffer().get_backing_buffer()->unique_id(),
            output.buffer()->unique_id(), output.mesh_tensor().mesh_buffer().get_backing_buffer()->unique_id()};
}
std::vector<Pending::Binding> mapping(
    const Pending& pending, const std::array<size_t,4>& original, const Tensor& input, const Tensor& output) {
    auto in_owner = input.mesh_tensor().mesh_buffer().get_backing_buffer()->shared_from_this();
    auto out_owner = output.mesh_tensor().mesh_buffer().get_backing_buffer()->shared_from_this();
    const std::array<std::shared_ptr<Buffer>,4> actual{
        input.buffer()->shared_from_this(), in_owner, output.buffer()->shared_from_this(), out_owner};
    std::vector<Pending::Binding> result;
    for (const auto& resource : pending.resources()) {
        const auto found = std::find(original.begin(), original.end(), resource.resource_id);
        check(found != original.end(), "compiled factory snapshot contains an unknown resource");
        const size_t index = found-original.begin();
        auto owner = index < 2 ? in_owner : out_owner;
        result.push_back({resource.resource_id, actual[index], actual[index]->unique_id(), owner, owner->unique_id()});
    }
    return result;
}
void compare_metadata(const ProgramTransferInfo& a, const ProgramTransferInfo& b) {
    check(a.binary_data == b.binary_data && !a.binary_data.empty(), "original compiled kernel bytes changed");
    check(a.num_active_cores == b.num_active_cores && a.kernel_bins.size() == b.kernel_bins.size() &&
          !a.kernel_bins.empty(), "real dispatch core/transfer metadata changed");
    for (size_t i = 0; i < a.kernel_bins.size(); ++i) {
        const auto& [ac, an, ak] = a.kernel_bins[i];
        const auto& [bc, bn, bk] = b.kernel_bins[i];
        check(ac == bc && an == bn && ak.core_type == bk.core_type && ak.processor_class == bk.processor_class &&
              ak.dst_base_addrs == bk.dst_base_addrs && ak.page_offsets == bk.page_offsets &&
              ak.lengths == bk.lengths && ak.processor_ids == bk.processor_ids,
              "original kernel binary offsets, processor assignments or NoC routes changed");
    }
}
void compare_programs(Program& a, Program& b, const ProgramDescriptor& descriptor) {
    const auto compare_words = [](const RuntimeArgsData& x, const RuntimeArgsData& y) {
        check(x.size() == y.size(), "original runtime argument layout changed");
        for (size_t i = 0; i < x.size(); ++i) check(x[i] == y[i], "original runtime argument word changed");
    };
    for (uint32_t k = 0; k < descriptor.kernels.size(); ++k) {
        for (const auto& [core, unused] : descriptor.kernels[k].runtime_args) {
            (void)unused;
            compare_words(GetRuntimeArgs(a, k, core), GetRuntimeArgs(b, k, core));
        }
        compare_words(GetCommonRuntimeArgs(a, k), GetCommonRuntimeArgs(b, k));
    }
    const auto acbs = a.impl().circular_buffers(), bcbs = b.impl().circular_buffers();
    check(acbs.size() == bcbs.size(), "original CB count changed");
    for (size_t i = 0; i < acbs.size(); ++i) {
        const auto& x = acbs[i]->config(); const auto& y = bcbs[i]->config();
        check(x == y && x.dynamic_cb() == y.dynamic_cb() && x.max_size() == y.max_size() &&
              x.buffer_size() == y.buffer_size() && x.address_offset() == y.address_offset() &&
              acbs[i]->globally_allocated() == bcbs[i]->globally_allocated() &&
              acbs[i]->address() == bcbs[i]->address() && acbs[i]->core_ranges() == bcbs[i]->core_ranges(),
              "original CB ownership, address, extent or format contract changed");
    }
    check(a.impl().get_program_config_sizes() == b.impl().get_program_config_sizes(),
          "original dispatch config sizes changed");
    check(a.impl().get_cb_l1_regions_per_core(0,1) == b.impl().get_cb_l1_regions_per_core(0,1),
          "original static CB overlap/alignment packing changed");
}
class Observer final : public IResourceConstructionProcessor {
public:
    void track_buffer_description(const Buffer*, const Buffer*, bool) override {}
    void track_buffer_retirement(const Buffer*) noexcept override {}
};
class Scope {
public:
    explicit Scope(const std::shared_ptr<Observer>& observer) { GraphTracker::instance().push_processor(observer); }
    ~Scope() { GraphTracker::instance().pop_processor(); }
};
class Interception final : public IGraphHooks {
public:
    bool hook_allocate(const Buffer*) override { return true; }
    bool hook_deallocate(Buffer*) override { return true; }
    bool hook_program(Program*) override { return true; }
    bool hook_write_to_device(const Buffer*) override { return true; }
    bool hook_write_to_device(const distributed::MeshBuffer*) override { return true; }
    bool hook_read_from_device(Buffer*) override { return true; }
    bool hook_read_from_device(const distributed::MeshBuffer*) override { return true; }
};
class HookScope {
public:
    HookScope() {
        check(GraphTracker::instance().add_hook(std::make_shared<Interception>()), "could not install negative hook");
    }
    ~HookScope() { GraphTracker::instance().clear_hook(); }
};
}

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device = distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device), "SDK mock is required");
    save_sdk_build_identity(*device);
    const auto live = [&] {
        const auto state = mock::extract_mock_allocator_state(*device);
        return state.total_allocated_size(BufferType::DRAM) + state.total_allocated_size(BufferType::L1);
    };
    const auto initial = live();
    {
        auto source = Buffer::create_deferred(device.get(), 4096, 2048, BufferType::DRAM);
        ProgramDescriptor described;
        KernelDescriptor kernel;
        // Only typed ownership capture/binding is exercised here; this
        // descriptor is never compiled or presented as a numerical program.
        kernel.core_ranges = CoreRangeSet({CoreRange({0,0},{0,0})});
        kernel.emplace_runtime_args({0,0}, {source.get(), uint32_t{17}});
        described.kernels.push_back(std::move(kernel));
        const std::array<Pending::KnownBuffer,1> allowed{{{source,source}}};
        auto pending = Pending::capture(described, allowed);
        std::shared_ptr<Buffer> intercepted;
        {
            HookScope hook;
            intercepted = Buffer::create(device.get(), 4096, 2048, BufferType::DRAM);
            check(intercepted->was_allocation_intercepted() && intercepted->is_allocated() &&
                  intercepted->address() == 0, "fixture did not use actual SDK allocation interception");
        }
        check(!GraphTracker::instance().get_hook() && intercepted->was_allocation_intercepted(),
              "allocation provenance vanished when the interception hook was removed");
        ProgramDescriptor historical;
        KernelDescriptor historical_kernel;
        historical_kernel.core_ranges = described.kernels[0].core_ranges;
        historical_kernel.emplace_runtime_args({0,0}, {intercepted.get(), uint32_t{17}});
        historical.kernels.push_back(std::move(historical_kernel));
        const std::array<Pending::KnownBuffer,1> historical_allowed{{{intercepted,intercepted}}};
        rejects([&] { Pending::capture(historical, historical_allowed); },
                "removed interception hook made nonphysical storage eligible for pending capture");
        const std::array<Pending::Binding,1> binding{{{source->unique_id(), intercepted,
            intercepted->unique_id(), intercepted, intercepted->unique_id()}}};
        rejects([&] { pending.with_bound_descriptor(binding, [](const auto&) {}); },
                "removed interception hook made nonphysical storage eligible for physical binding");
        rejects([&] { Pending::describe_resource(*intercepted, intercepted->unique_id()); },
                "shared resource description admitted historically intercepted storage");
        const auto resource = Pending::describe_resource(*source, source->unique_id());
        check(Pending::same_physical_contract(resource, resource), "shared physical contract comparator is inconsistent");
        auto changed = resource; changed.bottom_up = !changed.bottom_up;
        check(!Pending::same_physical_contract(resource, changed), "shared comparison lost allocation direction");
        check(live() == initial, "interception negatives consumed real allocator storage");
    }
    const std::array<TensorSpec,2> specs{
        TensorSpec(Shape{3,129,97},
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        TensorSpec(Shape{1,128,64},
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE),
                MemoryConfig(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1,
                    ShardSpec(CoreRangeSet({CoreRange({0,0},{1,1})}), {32,64}, ShardOrientation::ROW_MAJOR))))};
    nlohmann::json results = nlohmann::json::array();
    for (size_t mode = 0; mode < specs.size(); ++mode) {
        const auto& spec = specs[mode];
        Unary::operation_attributes_t attrs{
            .op_chain = {ttnn::operations::unary::EltwiseUnaryWithParam(ttnn::operations::unary::UnaryOpType::SILU)},
            .output_dtype = DataType::BFLOAT16, .memory_config = spec.memory_config(),
            .worker_grid = CoreRangeSet({CoreRange({0,0},{1,1})})};
        std::optional<Pending> pending;
        std::array<size_t,4> original{};
        std::weak_ptr<Buffer> retired_input, retired_owner;
        {
            auto input = describe_device_tensor(spec, device.get());
            auto output = describe_device_tensor(spec, device.get());
            original = identities(input, output);
            retired_input = input.buffer()->weak_from_this();
            retired_owner = input.mesh_tensor().mesh_buffer().get_backing_buffer()->weak_from_this();
            auto descriptor = Unary::ProgramFactory::create_descriptor(attrs, Unary::tensor_args_t{.input=input}, output);
            const std::array<Pending::KnownBuffer,2> allowed{known(input), known(output)};
            pending = Pending::capture(descriptor, allowed);
            rejects([&] { Program unbound(descriptor); }, "normal Program constructor admitted deferred typed resources");
        }
        check(retired_input.expired() && retired_owner.expired(), "pending factory extended original Tensor ownership");
        {
            HookScope hook;
            rejects([&] { PendingCompiledProgram::prepare(*pending, device.get()); },
                    "interception hook was admitted during real resource compilation");
        }
        auto compiled = PendingCompiledProgram::prepare(*pending, device.get());
        check(live() == initial && retired_input.expired() && retired_owner.expired(),
              "kernel compilation needed physical storage or resurrected retired inputs");
        const ProgramTransferInfo metadata = compiled.dispatch_resource_metadata();
        check(metadata.binary_data.size()*sizeof(uint32_t) > 0 && !metadata.kernel_bins.empty(),
              "actual ELF/NoC metadata was not produced before placement");
        check(compiled.resources().size() == pending->resources().size() &&
              compiled.typed_slots().size() == pending->typed_slots().size(), "compiled typed resource contract changed");
        const auto dynamic_count = std::count_if(compiled.typed_slots().begin(), compiled.typed_slots().end(),
            [](const auto& slot) { return slot.kind == Pending::Slot::Kind::CIRCULAR_BUFFER; });
        check(mode ? dynamic_count == 2 : dynamic_count == 0, "dynamic CB owner was lost or a static CB gained ownership");
        uint64_t static_bytes = 0;
        for (const auto& [core, regions] : compiled.static_l1_regions()) {
            (void)core;
            for (const auto& [begin,end] : regions) { check(end >= begin, "invalid original static CB interval"); static_bytes += end-begin; }
        }
        check(mode ? static_bytes == 0 : static_bytes > 0, "dynamic backing was double-counted as new static L1 storage");
        {
            auto input = describe_device_tensor(spec, device.get());
            auto output = describe_device_tensor(spec, device.get());
            auto unplaced = mapping(*pending, original, input, output);
            rejects([&] { compiled.bind(device.get(), unplaced); }, "scope exit made the pending Program enqueueable");
        }
        {
            auto input = create_device_tensor(spec, device.get());
            auto output = create_device_tensor(spec, device.get());
            auto bindings = mapping(*pending, original, input, output);
            auto stale = bindings; stale.front().expected_generation++;
            rejects([&] { compiled.bind(device.get(), stale); }, "stale placement generation was accepted");
            {
                HookScope hook;
                rejects([&] { compiled.bind(device.get(), bindings); },
                        "interception hook was admitted during physical Program binding");
            }
            {
                auto observer = std::make_shared<Observer>(); Scope scope(observer);
                rejects([&] { compiled.bind(device.get(), bindings); }, "resource phase returned an executable Program");
            }
            auto bound = compiled.bind(device.get(), bindings);
            compare_metadata(metadata, bound.dispatch_resource_metadata());
            rejects([&] { compiled.bind(device.get(), bindings); }, "compiled Program was consumed twice");
            auto descriptor = Unary::ProgramFactory::create_descriptor(attrs, Unary::tensor_args_t{.input=input}, output);
            distributed::MeshWorkload ordinary;
            ordinary.add_program(distributed::MeshCoordinateRange(device->shape()), Program(descriptor));
            ordinary.prepare_dispatch_metadata(device.get());
            auto& reference = ordinary.get_programs().begin()->second;
            compare_metadata(metadata, reference.dispatch_resource_metadata());
            compare_programs(bound, reference, descriptor);
            results.push_back({{"mode",mode ? "SHARDED_DYNAMIC_CB" : "INTERLEAVED_STATIC_CB"},
                {"binary_bytes",metadata.binary_data.size()*sizeof(uint32_t)},
                {"kernel_transfers",metadata.kernel_bins.size()},{"static_l1_bytes_across_cores",static_bytes}});
        }
        check(live() == initial, "compiled Program or binding controls leaked physical storage");
    }
    {
        const auto& spec = specs[0];
        Unary::operation_attributes_t attrs{
            .op_chain = {ttnn::operations::unary::EltwiseUnaryWithParam(ttnn::operations::unary::UnaryOpType::SILU)},
            .output_dtype = DataType::BFLOAT16, .memory_config = spec.memory_config(),
            .worker_grid = CoreRangeSet({CoreRange({0,0},{1,1})})};
        auto input = describe_device_tensor(spec, device.get());
        auto output = describe_device_tensor(spec, device.get());
        auto base = Unary::ProgramFactory::create_descriptor(attrs, Unary::tensor_args_t{.input=input}, output);
        // An unused real semaphore exercises the original descriptor field
        // contract without changing or executing any numerical kernel.
        base.semaphores.push_back(SemaphoreDescriptor{
            .id=0, .core_ranges=base.kernels[0].core_ranges, .initial_value=7});
        const std::array<Pending::KnownBuffer,2> allowed{known(input),known(output)};
        auto pending = Pending::capture(base, allowed);
        using Mutation = std::pair<const char*,std::function<void(ProgramDescriptor&)>>;
        const std::vector<Mutation> negatives{
            {"compile args", [](auto& d) { d.kernels[0].compile_time_args.push_back(1); }},
            {"named compile args", [](auto& d) { d.kernels[0].named_compile_time_args.push_back({"REFRESH_GUARD",1}); }},
            {"defines", [](auto& d) { d.kernels[0].defines.push_back({"REFRESH_GUARD","1"}); }},
            {"include paths", [](auto& d) { d.kernels[0].compiler_include_paths.emplace_back("."); }},
            {"compute config", [](auto& d) {
                auto& c=std::get<ComputeConfigDescriptor>(d.kernels.back().config); c.math_approx_mode=!c.math_approx_mode;
            }},
            {"CB extent", [](auto& d) { d.cbs[0].total_size+=d.cbs[0].format_descriptors[0].page_size; }},
            {"CB offset", [](auto& d) { d.cbs[0].address_offset=64; }},
            {"CB format", [](auto& d) { d.cbs[0].format_descriptors[0].data_format=tt::DataFormat::Float32; }},
            {"RTA schema", [](auto& d) { d.kernels[0].runtime_args[0].second.push_back(0); }},
            {"CRTA schema", [](auto& d) { d.kernels[0].common_runtime_args.push_back(0); }},
            {"typed slot schema", [](auto& d) { d.kernels[0].buffer_bindings.pop_back(); }},
            {"semaphore ID", [](auto& d) { d.semaphores[0].id=1; }},
            {"semaphore value", [](auto& d) { d.semaphores[0].initial_value=8; }}
        };
        for (const auto& [name, mutate] : negatives) {
            auto compiled=PendingCompiledProgram::prepare(pending,device.get());
            auto changed=base; mutate(changed);
            auto incompatible=Pending::capture(changed,allowed);
            rejects([&] { compiled.refresh(incompatible); }, name);
            rejects([&] { compiled.compiled_program_id(); }, "rejected static variant remained usable");
        }
        {
            auto compiled=PendingCompiledProgram::prepare(pending,device.get());
            const auto program_id=compiled.compiled_program_id();
            const auto original_binary=compiled.dispatch_resource_metadata().binary_data;
            auto current_input=describe_device_tensor(spec,device.get());
            auto current_output=describe_device_tensor(spec,device.get());
            const auto current_ids=identities(current_input,current_output);
            auto current=Unary::ProgramFactory::create_descriptor(
                attrs,Unary::tensor_args_t{.input=current_input},current_output);
            current.semaphores=base.semaphores;
            // Runtime-only word mutation tests refresh and binding, never
            // numerical execution; actual RNG cache coverage is separate.
            const auto core=current.kernels[0].runtime_args[0].first;
            check(current.kernels[0].runtime_args[0].second.size()>1,"fixture has no scalar runtime word");
            current.kernels[0].runtime_args[0].second[1]+=1;
            const auto scalar=current.kernels[0].runtime_args[0].second[1];
            const std::array<Pending::KnownBuffer,2> current_allowed{known(current_input),known(current_output)};
            auto refreshed=Pending::capture(current,current_allowed);
            compiled.refresh(refreshed);
            check(compiled.compiled_program_id()==program_id &&
                  compiled.dispatch_resource_metadata().binary_data==original_binary,
                  "resource/runtime refresh rebuilt or changed the compiled numerical Program");
            check(compiled.resources()[0].resource_id!=pending.resources()[0].resource_id,
                  "refresh retained historical resource generations");
            current_input.device_storage().get_mesh_tensor().materialize();
            current_output.device_storage().get_mesh_tensor().materialize();
            auto bindings=mapping(refreshed,current_ids,current_input,current_output);
            auto bound=compiled.bind(device.get(),bindings);
            check(bound.impl().get_id()==program_id && GetRuntimeArgs(bound,0,core)[1]==scalar,
                  "binding used an old Program or stale first-miss runtime scalar");
        }
    }
    check(live()==initial,"refresh controls leaked physical storage");
    device->close();
    std::cout << nlohmann::json{{"status","PASS"},{"checks",checks},{"cases",results},
        {"physical_devices_opened",0},{"training_updates",0},
        {"scope","ORIGINAL_COMPILER_AND_CLASSIC_CB_METADATA_BEFORE_PLACEMENT;NOT_FULL_PROGRAM_PLANNING"}}.dump() << '\n';
}

// Deferred resources through the actual pinned SDK program-descriptor factory.
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/program_descriptor_patching.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include <ttnn/operations/eltwise/unary/device/unary_device_operation.hpp>
#include <nlohmann/json.hpp>
#include <iostream>
#include <array>
#include <limits>
#include <stdexcept>

using namespace tt::tt_metal;
namespace mock = tt::tt_metal::experimental;
namespace {
size_t checks = 0;
void check(bool value, const char* why) { ++checks; if (!value) throw std::runtime_error(why); }
template <class F> void rejects(F f, const char* why) {
    bool rejected = false;
    try { f(); } catch (const std::exception&) { rejected = true; }
    check(rejected, why);
}
void compare_descriptors(const ProgramDescriptor& a, const ProgramDescriptor& b) {
    check(std::hash<ProgramDescriptor>{}(a) == std::hash<ProgramDescriptor>{}(b), "structural program hash differs");
    check(a.kernels.size() == b.kernels.size() && a.cbs.size() == b.cbs.size(), "factory resource count differs");
    for (size_t i=0; i<a.kernels.size(); ++i) {
        const auto& x=a.kernels[i]; const auto& y=b.kernels[i];
        check(x.kernel_source == y.kernel_source && x.source_type == y.source_type, "selected numerical kernel differs");
        check(x.core_ranges == y.core_ranges && x.compile_time_args == y.compile_time_args &&
              x.named_compile_time_args == y.named_compile_time_args && x.defines == y.defines &&
              x.compiler_include_paths == y.compiler_include_paths && x.opt_level == y.opt_level,
              "kernel compile contracts differ");
        check(x.runtime_args == y.runtime_args && x.common_runtime_args == y.common_runtime_args,
              "bound runtime argument bytes differ");
        check(x.buffer_bindings.size() == y.buffer_bindings.size() &&
              x.common_buffer_bindings.size() == y.common_buffer_bindings.size(), "typed binding count differs");
    }
    for (size_t i=0; i<a.cbs.size(); ++i) {
        const auto& x=a.cbs[i]; const auto& y=b.cbs[i];
        check(x.total_size == y.total_size && x.core_ranges == y.core_ranges &&
              x.buffer == y.buffer && x.tensor == y.tensor && x.address_offset == y.address_offset &&
              x.format_descriptors.size() == y.format_descriptors.size(), "CB resource contracts differ");
        for (size_t j=0; j<x.format_descriptors.size(); ++j) {
            const auto& u=x.format_descriptors[j]; const auto& v=y.format_descriptors[j];
            check(u.buffer_index == v.buffer_index && u.page_size == v.page_size && u.data_format == v.data_format,
                  "CB physical format differs");
        }
    }
}
}

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device = distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device), "SDK mock required");
    const auto initial = mock::extract_mock_allocator_state(*device).total_allocated_size();
    using Unary = ttnn::operations::unary::UnaryDeviceOperation;
    for (const auto& shape : {Shape{3,129,97}, Shape{1,32,64}}) {
        TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
        auto input = describe_device_tensor(spec, device.get());
        auto output = describe_device_tensor(spec, device.get());
        Unary::operation_attributes_t attrs{
            .op_chain = {ttnn::operations::unary::EltwiseUnaryWithParam(ttnn::operations::unary::UnaryOpType::SILU)},
            .output_dtype = DataType::BFLOAT16,
            .memory_config = ttnn::DRAM_MEMORY_CONFIG,
            .worker_grid = CoreRangeSet({CoreRange({0,0},{1,1})})};
        Unary::tensor_args_t args{.input=input, .output_tensor=std::nullopt};
        auto desc = Unary::ProgramFactory::create_descriptor(attrs, args, output);
        check(desc.has_deferred_buffers(), "real unary factory lost deferred buffer identities");
        check(mock::extract_mock_allocator_state(*device).total_allocated_size() == initial,
              "real descriptor factory allocated device storage");
        rejects([&] { desc.validate_bound_buffers(); }, "unbound real descriptor passed validation");
        rejects([&] { Program p(desc); }, "unbound real descriptor constructed an executable Program");
        const auto unresolved = desc.kernels[0].runtime_args;
        input.device_storage().get_mesh_tensor().materialize();
        rejects([&] { desc.bind_buffers(); }, "partial storage binding was accepted");
        check(desc.kernels[0].runtime_args == unresolved, "failed binding partially rewrote arguments");
        output.device_storage().get_mesh_tensor().materialize();
        rejects([&] { Program p(desc); }, "materialized resources accepted stale unbound slots");
        desc.bind_buffers();
        check(!desc.has_deferred_buffers(), "bound descriptor still deferred");
        auto ordinary = Unary::ProgramFactory::create_descriptor(attrs, args, output);
        compare_descriptors(desc, ordinary);
        Program program(desc);
        std::array<Buffer*,2> buffers{input.buffer(),output.buffer()};
        auto bindings = resolve_bindings(program, desc, buffers, 1);
        check(!bindings.rt_args.empty(), "original cache binding resolver lost declared addresses");
        apply_resolved_bindings(program, bindings, buffers);
        apply_descriptor_runtime_args(program, desc);
        input.deallocate(true); output.deallocate(true);
    }
    {
        auto owner = Buffer::create_deferred(device.get(), 4096, 2048, BufferType::DRAM, std::nullopt);
        ProgramDescriptor desc;
        KernelDescriptor kernel;
        kernel.kernel_source="void kernel_main() {}";
        kernel.source_type=KernelDescriptor::SourceType::SOURCE_CODE;
        kernel.core_ranges=CoreRangeSet({CoreRange({0,0},{0,0})});
        kernel.config=ReaderConfigDescriptor{};
        kernel.emplace_runtime_args({0,0}, {uint32_t{0xffffffff}, owner.get(), uint32_t{0}, uint32_t{123}});
        kernel.emplace_common_runtime_args({owner.get(), uint32_t{0xffffffff}, uint32_t{77}});
        desc.kernels.push_back(std::move(kernel));
        owner->materialize();
        desc.bind_buffers();
        check(desc.kernels[0].runtime_args[0].second == std::vector<uint32_t>{0xffffffff, owner->address(), 0, 123},
              "binding altered scalar words that resemble the unbound token");
        check(desc.kernels[0].common_runtime_args == std::vector<uint32_t>{owner->address(),0xffffffff,77},
              "common binding altered scalars");
        auto invalid=desc;
        invalid.kernels[0].buffer_bindings[0].arg_idx=99;
        rejects([&] { invalid.bind_buffers(); }, "invalid typed argument index accepted");
        invalid=desc;
        invalid.kernels[0].runtime_args[0].second[1]^=32;
        rejects([&] { Program p(invalid); }, "stale typed physical address accepted");
        invalid.bind_buffers();
        Program valid(invalid);
    }
    {
        auto l1 = Buffer::create_deferred(device.get(), 4096, 2048, BufferType::L1, std::nullopt);
        ProgramDescriptor desc;
        desc.cbs.push_back(CBDescriptor{.total_size=2048,
            .core_ranges=CoreRangeSet({CoreRange({0,0},{0,0})}),
            .format_descriptors={{.buffer_index=0,.data_format=tt::DataFormat::Float16_b,.page_size=2048}},
            .buffer=l1.get()});
        rejects([&] { Program p(desc); }, "unbound dynamic CB reached Program construction");
        l1->materialize(); desc.bind_buffers();
        Program valid(desc);
        auto invalid=desc; invalid.cbs[0].address_offset=1;
        rejects([&] { Program p(invalid); }, "CB alignment guard was weakened");
        invalid=desc; invalid.cbs[0].address_offset=4096;
        rejects([&] { Program p(invalid); }, "CB capacity guard was weakened");
    }
    check(mock::extract_mock_allocator_state(*device).total_allocated_size() == initial, "resource scope leaked storage");
    // Also keep the oversized-description guarantee in this check's result.
    auto snapshot=mock::extract_mock_allocator_state(*device);
    Allocator allocator(device->allocator_impl().get());
    auto capacity=allocator.get_statistics(BufferType::DRAM).total_allocatable_size_bytes;
    DeviceAddr described=0;
    { std::vector<std::shared_ptr<Buffer>> owners;
      for(int i=0;i<40;++i) { auto b=Buffer::create_deferred(device.get(),1ull<<30,2048,BufferType::DRAM,std::nullopt);
        described+=b->aligned_size_per_bank(); owners.push_back(std::move(b)); }
      check(described>capacity && mock::extract_mock_allocator_state(*device).total_allocated_size()==initial,
            "oversized descriptor storage reserved device capacity"); }
    device->close();
    std::cout << nlohmann::json{{"status","PASS"},{"checks",checks},
        {"described_live_bytes_per_bank",described},{"mock_capacity_bytes_per_bank",capacity},
        {"physical_devices_opened",0},{"training_updates",0},
        {"scope","REAL_UNARY_FACTORY_AND_TYPED_BUFFER_BINDING;NOT_COMPLETE_RECORDING"}}.dump() << '\n';
}

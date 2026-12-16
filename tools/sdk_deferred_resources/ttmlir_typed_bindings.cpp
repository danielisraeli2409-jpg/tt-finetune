// Compare the original TTMLIR argument builder with its typed-binding variant.
// Both complete original translation units are included; no replacement parser.
#include TTMLIR_REFERENCE_GENERIC_SOURCE
#include TTMLIR_DEFERRED_GENERIC_SOURCE
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include "resource_collector.hpp"
#include <array>
#include <fstream>
#include <iostream>
#include <limits>

namespace baseline=tt::runtime::ttnn::operations::generic_op_reference;
namespace changed=tt::runtime::ttnn::operations::generic_op;
namespace fb=tt::target::ttnn;
using namespace tt::tt_metal;
using namespace tt::runtime::ttnn;
namespace mock=tt::tt_metal::experimental;
namespace {
size_t checks=0;
void check(bool value,const char* why) { ++checks; if(!value) throw std::runtime_error(why); }
template<class F> void rejects(F action,const char* why) {
    bool rejected=false; try { action(); } catch(const std::exception&) { rejected=true; }
    check(rejected,why);
}
void case_check(distributed::MeshDevice& device,const TensorSpec& spec,bool deferred) {
    using namespace tt_finetune::physical_resources;
    const auto initial=mock::extract_mock_allocator_state(device).total_allocated_size();
    {
        auto collector=std::make_shared<ResourceCollector>(ResourceCollector::Limits{100,1000,100,0});
        std::optional<ResourceConstructionScope> scope;
        if(deferred) scope.emplace(collector);
        auto input=create_device_tensor(spec,&device);
        auto runtime=tt::runtime::ttnn::utils::createRuntimeTensorFromTTNN(input,std::nullopt,false);
        flatbuffers::FlatBufferBuilder tensor_builder;
        auto layout=LayoutDesc::fromTensor(runtime);
        const auto memory=layout->toMemoryDesc(tensor_builder);
        const auto desc_layout=fb::CreateLayoutDesc(tensor_builder,tt::target::OOBVal::Undef,memory);
        std::vector<int32_t> shape;
        for(const auto dim:spec.logical_shape().view()) shape.push_back(static_cast<int32_t>(dim));
        const auto desc=fb::CreateTensorDesc(tensor_builder,tensor_builder.CreateVector(shape),
            tensor_builder.CreateVector(std::vector<int32_t>{1,1}),desc_layout,
            fb::ShardStatus::Presharded,tensor_builder.CreateVector(shape));
        const auto ref_offset=fb::CreateTensorRef(tensor_builder,7,desc);
        tensor_builder.Finish(ref_offset);
        const auto* ref=flatbuffers::GetRoot<fb::TensorRef>(tensor_builder.GetBufferPointer());
        ProgramTensorPool pool({7},{},{});
        pool.insertRuntimeTensorAndValidate(ref,runtime);
        ProgramGlobalSemaphorePool semaphores({});
        std::vector<ttnn::Tensor> inputs{input};
        std::vector<const void*> refs{ref};

        flatbuffers::FlatBufferBuilder args_builder;
        const auto address=fb::CreateKernelArgBufferAddressOfTensor(args_builder,uint32_t{0});
        const auto scalar=fb::CreateKernelArgNamedArgumentDirect(args_builder,"unchanged-max-scalar",UINT32_MAX);
        const auto accessor=fb::CreateKernelArgTensorAccessorArgs(args_builder,uint32_t{0});
        const std::vector<flatbuffers::Offset<fb::KernelArg>> args{
            fb::CreateKernelArg(args_builder,fb::KernelArgType::KernelArgBufferAddressOfTensor,address.Union()),
            fb::CreateKernelArg(args_builder,fb::KernelArgType::KernelArgNamedArgument,scalar.Union()),
            fb::CreateKernelArg(args_builder,fb::KernelArgType::KernelArgTensorAccessorArgs,accessor.Union()),
            fb::CreateKernelArg(args_builder,fb::KernelArgType::KernelArgBufferAddressOfTensor,address.Union())};
        args_builder.Finish(fb::CreateKernelCoreArgs(args_builder,args_builder.CreateVector(args)));
        const auto* core_args=flatbuffers::GetRoot<fb::KernelCoreArgs>(args_builder.GetBufferPointer());
        const auto typed=changed::createKernelArgs<KernelDescriptor::RTArgList>(
            *core_args,inputs,refs,pool,semaphores);
        KernelDescriptor kernel;
        kernel.emplace_runtime_args({0,0},typed);
        kernel.emplace_common_runtime_args(typed);
        // Exercise the actual TTMLIR cache-refresh helpers, including clearing
        // prior typed slots. Repacking uses the existing generated schema API.
        auto unpacked=std::unique_ptr<fb::KernelCoreArgsT>(core_args->UnPack());
        flatbuffers::FlatBufferBuilder runtime_builder;
        const auto packed_args=fb::CreateKernelCoreArgs(runtime_builder,unpacked.get());
        const fb::CoreCoord coord(0,0);
        const auto per_core=fb::CreateCoreRuntimeArgs(runtime_builder,&coord,packed_args);
        runtime_builder.Finish(runtime_builder.CreateVector(
            std::vector<flatbuffers::Offset<fb::CoreRuntimeArgs>>{per_core}));
        const auto* runtime_args=flatbuffers::GetRoot<flatbuffers::Vector<flatbuffers::Offset<fb::CoreRuntimeArgs>>>(
            runtime_builder.GetBufferPointer());
        for(size_t invocation=0;invocation<2;++invocation) {
            changed::setRuntimeArgs(runtime_args,inputs,refs,pool,semaphores,kernel);
            changed::setCommonRuntimeArgs(*core_args,inputs,refs,pool,semaphores,kernel);
        }
        check(kernel.buffer_bindings.size()==2 && kernel.common_buffer_bindings.size()==2,
              "TTMLIR discarded tensor address ownership");
        const auto accessor_words=TensorAccessorArgs(input.buffer()).get_compile_time_args();
        check(kernel.runtime_args[0].second.size()==3+accessor_words.size(),
              "Variadic tensor accessor expansion changed");
        check(kernel.buffer_bindings[0].arg_idx==0 &&
              kernel.buffer_bindings[1].arg_idx==2+accessor_words.size(),
              "Typed binding indices ignored the actual variadic accessor width");
        check(kernel.runtime_args[0].second[1]==UINT32_MAX && kernel.common_runtime_args[1]==UINT32_MAX,
              "A plain scalar was changed into an address");
        if(deferred) {
            rejects([&] { baseline::createKernelArgs(*core_args,inputs,refs,pool,semaphores); },
                    "Baseline unexpectedly read an unbound physical address");
            rejects([&] { changed::createKernelArgs<std::vector<uint32_t>>(
                *core_args,inputs,refs,pool,semaphores); },
                    "A genuine compile-time address silently became a symbolic physical address");
            check(mock::extract_mock_allocator_state(device).total_allocated_size()==initial,
                  "Typed TTMLIR description allocated physical tensor storage");
        } else {
            const auto original=baseline::createKernelArgs(*core_args,inputs,refs,pool,semaphores);
            check(kernel.runtime_args==baseline::createRuntimeArgs(runtime_args,inputs,refs,pool,semaphores),
                  "TTMLIR per-core argument refresh changed original words or coordinates");
            check(kernel.runtime_args[0].second==original && kernel.common_runtime_args==original,
                  "Bound TTMLIR runtime words changed from the original implementation");
            check(changed::createKernelArgs<std::vector<uint32_t>>(
                *core_args,inputs,refs,pool,semaphores)==original,
                "Existing compile-time argument words changed");
        }
    }
    check(mock::extract_mock_allocator_state(device).total_allocated_size()==initial,
          "TTMLIR argument control leaked tensor ownership");
}
}
int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device=distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device),"Actual SDK mock is required");
    {
        std::ifstream source("/proc/self/maps");
        nlohmann::json mappings=nlohmann::json::array();
        std::set<std::string> paths;
        for(std::string line;std::getline(source,line);) {
            const auto begin=line.find('/');
            if(begin!=std::string::npos) paths.insert(line.substr(begin));
        }
        for(const auto& path:paths) mappings.push_back(path);
        std::ofstream("LOADED_LIBRARY_MAPS.json") << mappings.dump(2) << '\n';
    }
    const std::array<TensorSpec,2> specs{
        TensorSpec(Shape{3,129,97},TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG)),
        TensorSpec(Shape{1,128,64},TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),
            MemoryConfig(TensorMemoryLayout::HEIGHT_SHARDED,BufferType::L1,
                ShardSpec(CoreRangeSet({CoreRange({0,0},{1,1})}),{32,64},ShardOrientation::ROW_MAJOR))))};
    for(const auto& spec:specs) for(bool deferred:{false,true}) case_check(*device,spec,deferred);
    device->close();
    std::cout << nlohmann::json{{"status","PASS"},{"checks",checks},
        {"physical_devices_opened",0},{"training_updates",0},
        {"scope","ORIGINAL_TTMLIR_GENERIC_ARGUMENT_BINDINGS;NOT_FULL_PROGRAM_EXECUTION"}}.dump() << '\n';
}

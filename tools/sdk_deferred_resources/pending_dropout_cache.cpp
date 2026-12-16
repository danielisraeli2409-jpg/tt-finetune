// Real production dropout factory/cache and seed refresh; SDK mock only.
// This checks construction/binding contracts, not numerical dropout execution.
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include <ttnn/operations/experimental/dropout/device/dropout_device_operation.hpp>
#include "impl/program/program_impl.hpp"
#include "resource_collector.hpp"
#include "sdk_build_identity.hpp"
#include <nlohmann/json.hpp>
#include <array>
#include <iostream>
#include <optional>
#include <stdexcept>

using namespace tt::tt_metal;
namespace mock = tt::tt_metal::experimental;
namespace {
size_t checks=0;
void check(bool value,const char* reason) { ++checks; if(!value) throw std::runtime_error(reason); }
using Dropout=ttnn::experimental::prim::DropoutDeviceOperation;
using Adapter=ttnn::device_operation::MeshDeviceOperationAdapter<Dropout>;
using Factory=Adapter::DescriptorMeshWorkloadAdapter<ttnn::experimental::prim::DropoutProgramFactory>;
using Resources=tt_finetune::physical_resources::ResourceCollector;
Dropout::operation_attributes_t attributes(uint32_t seed) {
    return {.output_dtype=DataType::BFLOAT16, .output_memory_config=ttnn::DRAM_MEMORY_CONFIG,
            .seed=seed, .use_per_device_seed=false, .prob=0.125f, .scale=1.0f};
}
}

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device=distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device),"SDK mock is required");
    save_sdk_build_identity(*device);
    const auto live=[&] {
        const auto state=mock::extract_mock_allocator_state(*device);
        return state.total_allocated_size(BufferType::DRAM)+state.total_allocated_size(BufferType::L1);
    };
    const auto initial=live();
    auto observer=std::make_shared<Resources>(Resources::Limits{256,2048,16,0});
    std::optional<Tensor> input;
    {
        tt_finetune::physical_resources::ResourceConstructionScope scope(observer);
        const TensorSpec spec(Shape{3,129,97},
            TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG));
        input.emplace(create_device_tensor(spec,device.get()));
        for(const auto seed:std::array<uint32_t,2>{17,29}) {
            const auto attrs=attributes(seed);
            auto output=ttnn::device_operation::launch<Dropout>(attrs,Dropout::tensor_args_t{*input,std::nullopt});
            check(!output.is_allocated() && live()==initial,"resource dropout allocated or executed numerical storage");
        }
    }
    check(observer->program_count()==2 && !observer->program(0).cache_hit && observer->program(1).cache_hit,
          "real seed-excluded dropout request did not use miss then hit");
    check(observer->program(0).hash==observer->program(1).hash &&
          observer->program(0).canonical_key==observer->program(1).canonical_key,
          "runtime-only seed changed the actual production cache key");
    const auto compiled_id=observer->program(0).compiled_resources.at("program_id").get<uint64_t>();
    check(compiled_id==observer->program(1).compiled_resources.at("program_id").get<uint64_t>(),
          "seed refresh constructed or compiled another Program");
    const tt::tt_metal::program_cache::detail::ProgramCacheKey key{
        observer->program(1).hash,observer->program(1).canonical_key};
    auto& cached=device->get_program_cache().get(key).cached_program.get<Factory::cached_mesh_workload_t>();
    auto& sv=cached.shared_variables.begin()->second;
    check(sv.pending_compiled && sv.pending_compiled->compiled_program_id()==compiled_id &&
          cached.workload.get_programs().empty(),"production cache lost its opaque prepared Program");
    input->device_storage().get_mesh_tensor().materialize();
    device->get_program_cache().set_cache_misses_allowed(false);
    for(const auto seed:std::array<uint32_t,2>{41,53}) {
        const auto attrs=attributes(seed);
        auto output=ttnn::device_operation::launch<Dropout>(attrs,Dropout::tensor_args_t{*input,std::nullopt});
        check(output.is_allocated() && cached.workload.get_programs().size()==1 &&
              !sv.pending_descriptor && !sv.pending_compiled,
              "ordinary dropout did not consume the real prepared cache entry");
        auto& program=cached.workload.get_programs().begin()->second;
        check(program.impl().get_id()==compiled_id,"normal cache hit reconstructed the compiled Program");
        const auto dynamic=Dropout::get_dynamic_runtime_args(attrs,Dropout::tensor_args_t{*input,std::nullopt},output);
        check(!dynamic.empty(),"production dropout lost its declared seed runtime contract");
        for(const auto& arg:dynamic) {
            const auto& words=arg.is_common ? GetCommonRuntimeArgs(program,arg.kernel_idx) :
                GetRuntimeArgs(program,arg.kernel_idx,arg.core);
            check(arg.arg_idx<words.size() && words[arg.arg_idx]==arg.value,
                  "seed remained frozen at resource capture or first bound dispatch");
        }
        check(device->get_program_cache().num_entries()==1,"normal dropout created a hidden cache key or variant");
    }
    device->get_program_cache().clear();
    input.reset();
    check(live()==initial,"dropout cache controls leaked physical storage");
    observer->boundary("dropout-terminal-eviction");
    check(observer->snapshot()["live_roots"].empty(),"dropout metadata retained original device storage");
    device->close();
    std::cout << nlohmann::json{{"status","PASS"},{"checks",checks},{"actual_cache_entries",1},
        {"resource_invocations",2},{"bound_invocations",2},{"source_updates",0},
        {"physical_devices_opened",0},{"training_updates",0},
        {"scope","ACTUAL_DROPOUT_FACTORY_CACHE_SEED_REFRESH;NOT_NUMERICAL_EXECUTION"}}.dump() << '\n';
}

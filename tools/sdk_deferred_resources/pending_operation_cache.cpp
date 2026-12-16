// Actual TTNN launch, factory selection and program cache; SDK mock only.
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/experimental/tensor/tensor_apis.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/operations/eltwise/unary/device/unary_device_operation.hpp>
#include <ttnn/operations/data_movement/reshape_view/device/reshape_device_operation.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include "sdk_build_identity.hpp"
#include "resource_collector.hpp"
#include "impl/program/program_impl.hpp"

using namespace tt::tt_metal;
namespace mock=tt::tt_metal::experimental;
namespace {
size_t checks=0;
void check(bool value,const char* why) { ++checks; if(!value) throw std::runtime_error(why); }
using Resources=tt_finetune::physical_resources::ResourceCollector;
}

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device=distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device),"SDK mock required");
    save_sdk_build_identity(*device);
    auto live=[&] { return mock::extract_mock_allocator_state(*device).total_allocated_size(); };
    const auto initial=live();
    Allocator allocator(device->allocator_impl().get());
    check(allocator.get_statistics(BufferType::DRAM).total_allocated_bytes==0,
          "Component planning domain is not initially empty");
    std::ofstream("RESOURCE_DOMAIN.json") << nlohmann::json{
        {"name","actual-operation-cache-dram"},{"buffer_type",static_cast<int>(BufferType::DRAM)},
        {"memory_layout",static_cast<int>(TensorMemoryLayout::INTERLEAVED)},
        {"base_per_bank",allocator.get_base_allocator_addr(HalMemType::DRAM)},
        {"capacity_per_bank",allocator.get_statistics(BufferType::DRAM).total_allocatable_size_bytes},
        {"bank_count",allocator.get_num_banks(BufferType::DRAM)},
        {"allocator_identity",reinterpret_cast<uintptr_t>(device->allocator_impl().get())},
        {"alignment",allocator.get_alignment(BufferType::DRAM)}}.dump(2) << '\n';
    using Unary=ttnn::operations::unary::UnaryDeviceOperation;
    using Adapter=ttnn::device_operation::MeshDeviceOperationAdapter<Unary>;
    using Factory=Adapter::DescriptorMeshWorkloadAdapter<Unary::ProgramFactory>;
    Unary::operation_attributes_t attrs{
        .op_chain={ttnn::operations::unary::EltwiseUnaryWithParam(ttnn::operations::unary::UnaryOpType::SILU)},
        .output_dtype=DataType::BFLOAT16,.memory_config=ttnn::DRAM_MEMORY_CONFIG,
        .worker_grid=CoreRangeSet({CoreRange({0,0},{1,1})})};
    auto observer=std::make_shared<Resources>(Resources::Limits{10000,100000,10000,1024*1024});
    std::optional<Tensor> input;
    size_t expired_output_root=0;
    std::optional<size_t> unary_binary_id;
    {
        GraphTracker::instance().push_processor(observer);
        try {
            const TensorSpec spec(Shape{3,129,97},
                TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG));
            input.emplace(create_device_tensor(spec,device.get()));
            for(int invocation=0;invocation<2;++invocation) {
                auto output=ttnn::device_operation::launch<Unary>(attrs,Unary::tensor_args_t{*input,std::nullopt});
                check(!output.is_allocated() && output.mesh_tensor().mesh_buffer().is_deferred(),
                      "actual launch allocated or executed the described output");
                check(live()==initial,"actual launch/factory consumed physical storage during construction");
                expired_output_root=output.mesh_tensor().mesh_buffer().get_backing_buffer()->unique_id();
                const auto entry=observer->program(observer->program_count()-1);
                const tt::tt_metal::program_cache::detail::ProgramCacheKey current_key{entry.hash,entry.canonical_key};
                auto& current=device->get_program_cache().get(current_key).cached_program.get<Factory::cached_mesh_workload_t>();
                const auto* binary=current.workload.kernel_binary_storage();
                check(binary && binary->is_deferred() && !binary->is_allocated(),
                      "actual pending cache did not retain the original unplaced binary owner");
                const auto id=binary->get_backing_buffer()->unique_id();
                check(!unary_binary_id || *unary_binary_id==id,"resource cache hit recreated binary storage");
                unary_binary_id=id;
            }
            check(observer->retired(expired_output_root),"pending cache extended the output storage lifetime");
        } catch(...) { GraphTracker::instance().pop_processor(); throw; }
        GraphTracker::instance().pop_processor();
    }
    check(observer->program_count()==2 && !observer->program(0).cache_hit && observer->program(1).cache_hit,
          "ordinary launch did not use the existing real cache miss/hit mechanism");
    check(observer->program(0).hash==observer->program(1).hash && observer->program(0).canonical_key==observer->program(1).canonical_key,
          "construction changed the actual operation key");
    const auto unary_program_id=observer->program(0).compiled_resources.at("program_id").get<uint64_t>();
    check(unary_program_id==observer->program(1).compiled_resources.at("program_id").get<uint64_t>(),
          "resource cache hit compiled another Unary Program");
    check(device->get_program_cache().num_entries()==1,"construction bypassed or duplicated the program cache");
    const tt::tt_metal::program_cache::detail::ProgramCacheKey key{observer->program(observer->program_count()-1).hash,observer->program(observer->program_count()-1).canonical_key};
    auto& cached=device->get_program_cache().get(key).cached_program.get<Factory::cached_mesh_workload_t>();
    check(cached.workload.get_programs().empty() && cached.shared_variables.size()==1,
          "pending cache contains an address-bearing Program");
    check(cached.shared_variables.begin()->second.pending_compiled &&
          cached.shared_variables.begin()->second.pending_compiled->compiled_program_id()==unary_program_id,
          "real cache entry lost the single originally compiled Unary Program");
    check(!observer->resource_buffer(expired_output_root).lock(),
          "value-only descriptor snapshot retained a dead output Buffer");
    const auto* unary_binary=cached.workload.kernel_binary_storage();
    auto unary_binary_ref=observer->resource_buffer(*unary_binary_id);
    check(unary_binary && unary_binary_ref.lock().get()==unary_binary->get_backing_buffer() &&
          unary_binary->device_local_size()==
              cached.shared_variables.begin()->second.pending_compiled->dispatch_resource_metadata().binary_data.size()*sizeof(uint32_t),
          "collector and original loader disagree about the exact live binary owner or size");
    bool pending_description_rejected=false;
    try {
        cached.workload.describe_binary_storage(
            device.get(),*cached.shared_variables.begin()->second.pending_compiled);
    } catch(const std::exception&) { pending_description_rejected=true; }
    check(pending_description_rejected && cached.workload.kernel_binary_storage()==unary_binary && live()==initial,
          "pending binary description escaped resource scope or changed its owner on rejection");
    bool rejected=false;
    try { auto output=ttnn::device_operation::launch<Unary>(attrs,Unary::tensor_args_t{*input,std::nullopt}); }
    catch(const std::exception&) { rejected=true; }
    check(rejected,"ordinary launch accepted unallocated inputs outside resource construction");

    input->device_storage().get_mesh_tensor().materialize();
    device->get_program_cache().set_cache_misses_allowed(false);
    {
        // Same ordinary operation request, no manual factory, plan or cache-key override.
        auto output=ttnn::device_operation::launch<Unary>(attrs,Unary::tensor_args_t{*input,std::nullopt});
        check(output.is_allocated(),"ordinary bound operation did not prepare output storage");
        check(cached.workload.get_programs().size()==1,"pending cache did not realize the original Program");
        const auto& sv=cached.shared_variables.begin()->second;
        check(!sv.pending_descriptor && !sv.pending_compiled && !sv.resolved_bindings.empty(),
              "original physical binding/cache machinery was not restored after placement");
        check(cached.workload.get_programs().begin()->second.impl().get_id()==unary_program_id,
              "bound Unary realization reconstructed rather than consumed the original compiled Program");
        const auto& program=cached.workload.get_programs().begin()->second;
        check(cached.workload.kernel_binary_storage()==unary_binary && unary_binary->is_allocated() &&
              program.kernel_binary_buffer(device.get()) &&
              program.kernel_binary_buffer(device.get())->address()==unary_binary->address(),
              "original loader did not materialize and use the same resource-phase binary root");
        check(device->get_program_cache().num_entries()==1,"bound launch used a different key from construction");
    }
    device->get_program_cache().clear();
    input.reset();
    check(live()==initial,"staged cache leaked storage or ownership at release");
    check(unary_binary_ref.expired() && observer->retired(*unary_binary_id),
          "pending metadata, upload views, or collector extended binary ownership past cache eviction");
    observer->boundary("unary-cache-eviction");

    // Real production WorkloadDescriptor factory, including its original
    // cached mapping Tensor and HOST initializer. It must be constructed once.
    using Reshape=ttnn::prim::ReshapeViewDeviceOperation;
    using ReshapeAdapter=ttnn::device_operation::MeshDeviceOperationAdapter<Reshape>;
    using ReshapeFactory=ReshapeAdapter::DescriptorMeshWorkloadAdapter<ttnn::prim::ReshapeViewTiledProgramFactory>;
    Reshape::operation_attributes_t reshape_attrs{
        Shape{1,64,32},Shape{1,64,32},ttnn::DRAM_MEMORY_CONFIG,false,std::nullopt};
    std::optional<Tensor> reshape_input;
    std::optional<size_t> reshape_binary_id;
    device->get_program_cache().set_cache_misses_allowed(true);
    {
        GraphTracker::instance().push_processor(observer);
        try {
            const TensorSpec spec(Shape{1,32,64},
                TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG));
            reshape_input.emplace(create_device_tensor(spec,device.get()));
            // An unrepresented raw upload must reject before the mock can
            // discard it. Only the typed initializer callback may defer it.
            bool raw_rejected=false;
            std::vector<uint8_t> payload(reshape_input->mesh_tensor().mesh_buffer().size(),0);
            try {
                device->mesh_command_queue().enqueue_write_shard_to_sub_grid(
                    reshape_input->mesh_tensor().mesh_buffer(),payload.data(),
                    distributed::MeshCoordinateRange(device->shape()),false);
            } catch(const std::exception&) { raw_rejected=true; }
            check(raw_rejected,"mock silently discarded an unrepresented initializer write");
            for(int invocation=0;invocation<2;++invocation) {
                auto result=ttnn::device_operation::launch<Reshape>(reshape_attrs,Reshape::tensor_args_t{*reshape_input});
                check(!result.is_allocated() && live()==initial,"reshape construction allocated physical storage");
                const auto entry=observer->program(observer->program_count()-1);
                const tt::tt_metal::program_cache::detail::ProgramCacheKey current_key{entry.hash,entry.canonical_key};
                auto& current=device->get_program_cache().get(current_key).cached_program.get<ReshapeFactory::cached_mesh_workload_t>();
                const auto* binary=current.workload.kernel_binary_storage();
                check(binary && binary->is_deferred() && !binary->is_allocated(),
                      "cached workload did not describe its actual binary root");
                const auto id=binary->get_backing_buffer()->unique_id();
                check(!reshape_binary_id || *reshape_binary_id==id,"cached workload recreated its binary root");
                reshape_binary_id=id;
            }
        } catch(...) { GraphTracker::instance().pop_processor(); throw; }
        GraphTracker::instance().pop_processor();
    }
    check(observer->upload_count()==1,"cache hit recreated the original mapping Tensor or its upload");
    check(observer->program_count()==4 && !observer->program(2).cache_hit && observer->program(3).cache_hit &&
          observer->program(2).factory==1 && observer->program(3).factory==1,
          "production workload factory/cache selection was changed");
    const auto reshape_program_id=observer->program(2).compiled_resources.at("program_id").get<uint64_t>();
    check(reshape_program_id==observer->program(3).compiled_resources.at("program_id").get<uint64_t>(),
          "resource cache hit compiled another cached-Reshape Program");
    const tt::tt_metal::program_cache::detail::ProgramCacheKey reshape_key{
        observer->program(observer->program_count()-1).hash,observer->program(observer->program_count()-1).canonical_key};
    auto& reshape_cached=device->get_program_cache().get(reshape_key).cached_program.get<ReshapeFactory::cached_mesh_workload_t>();
    auto& reshape_sv=reshape_cached.shared_variables.begin()->second;
    check(reshape_sv.workload_descriptor.buffers.size()==1 && reshape_sv.pending_descriptor.has_value(),
          "actual WorkloadDescriptor lost its original cache owner");
    check(reshape_sv.pending_compiled && reshape_sv.pending_compiled->compiled_program_id()==reshape_program_id,
          "real workload cache lost its originally compiled Reshape Program");
    const auto* reshape_binary=reshape_cached.workload.kernel_binary_storage();
    auto reshape_binary_ref=observer->resource_buffer(*reshape_binary_id);
    check(reshape_binary_ref.lock().get()==reshape_binary->get_backing_buffer() &&
          reshape_binary->device_local_size()==reshape_sv.pending_compiled->dispatch_resource_metadata().binary_data.size()*sizeof(uint32_t),
          "cached workload binary size or ownership differs from its real compiled metadata");
    std::weak_ptr<Tensor> mapping_owner=std::static_pointer_cast<Tensor>(reshape_sv.workload_descriptor.buffers[0].owner);
    const auto mapping_id=observer->upload(0).destination_resource_id();
    check(!mapping_owner.expired() && !observer->retired(mapping_id),"cache did not retain mapping storage");
    reshape_input->device_storage().get_mesh_tensor().materialize();
    {
        auto mapping=mapping_owner.lock();
        mapping->device_storage().get_mesh_tensor().materialize();
        observer->upload(0).replay(device->mesh_command_queue(),mapping->device_storage().get_mesh_tensor());
    }
    device->get_program_cache().set_cache_misses_allowed(false);
    {
        auto result=ttnn::device_operation::launch<Reshape>(reshape_attrs,Reshape::tensor_args_t{*reshape_input});
        check(result.is_allocated() && reshape_cached.workload.get_programs().size()==1 &&
              !reshape_sv.pending_descriptor && !reshape_sv.pending_compiled,
              "original cached workload did not bind and use the staged mapping owner");
        check(reshape_cached.workload.get_programs().begin()->second.impl().get_id()==reshape_program_id,
              "bound Reshape realization reconstructed rather than consumed the original compiled Program");
        const auto& program=reshape_cached.workload.get_programs().begin()->second;
        check(reshape_cached.workload.kernel_binary_storage()==reshape_binary && reshape_binary->is_allocated() &&
              program.kernel_binary_buffer(device.get()) &&
              program.kernel_binary_buffer(device.get())->address()==reshape_binary->address(),
              "original cached workload loader replaced or bypassed its planned binary root");
        check(observer->upload_count()==1 && device->get_program_cache().num_entries()==1,
              "ordinary phase repeated cached initialization or used another key");
    }
    check(!mapping_owner.expired(),"normal operation prematurely retired the original cached mapping");
    device->get_program_cache().clear();
    reshape_input.reset();
    check(mapping_owner.expired() && observer->retired(mapping_id) && live()==initial,
          "cache eviction failed to retire the actual mapping owner");
    check(reshape_binary_ref.expired() && observer->retired(*reshape_binary_id),
          "cached workload binary storage survived cache eviction");
    nlohmann::json programs=nlohmann::json::array();
    for(size_t index=0;index<observer->program_count();++index) {
        const auto pending=observer->program(index).descriptor;
        nlohmann::json resources=nlohmann::json::array();
        for(const auto& r:pending.resources()) resources.push_back({
            {"id",r.resource_id},{"owner",r.physical_owner_id},{"bytes",r.size},
            {"bytes_per_bank",r.aligned_size_per_bank},{"alignment",r.alignment}});
        programs.push_back({{"resources",resources},{"typed_slots",pending.typed_slots().size()}});
    }
    std::ofstream("PENDING_PROGRAM_RESOURCES.json") << programs.dump(2) << '\n';
    observer->boundary("terminal-cache-eviction");
    const auto resource_graph=observer->snapshot();
    check(resource_graph["live_roots"].empty(),"collector retained a physical root after cache eviction");
    check(resource_graph["programs"].size()==4 && resource_graph["upload_count"]==1,
          "collector lost actual program/cache/upload events");
    check(resource_graph["snapshot_bytes"]==observer->upload(0).snapshot_bytes(),
          "collector's cumulative snapshot accounting changed");
    std::ofstream("RESOURCE_GRAPH.json") << resource_graph.dump(2) << '\n';
    device->close();
    std::cout << nlohmann::json{{"status","PASS"},{"checks",checks},
        {"scope","ACTUAL_TTNN_OPERATION_FACTORY_CACHE_STAGING;NOT_COMPLETE_TRAINING_RECORDING"},
        {"physical_devices_opened",0},{"training_updates",0},{"source_updates",0},
        {"actual_cache_entries",1},{"resource_invocations",4},{"bound_invocations",2},
        {"cached_initializer_uploads",observer->upload_count()}}.dump() << '\n';
}

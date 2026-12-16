// Actual compiled kernel metadata and unchanged SDK trace encoding on a mock.
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include <ttnn/operations/eltwise/unary/device/unary_device_operation.hpp>
#include "impl/program/program_impl.hpp"
#include "distributed/mesh_trace.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <mutex>
#include <map>
#include "sdk_build_identity.hpp"

using namespace tt::tt_metal;
namespace mock=tt::tt_metal::experimental;
namespace {
size_t checks=0;
void check(bool value,const char* why) { ++checks; if(!value) throw std::runtime_error(why); }
class AllocationAudit final: public IGraphProcessor {
    std::mutex mutex;
    std::map<size_t,size_t> ordinals;
public:
    nlohmann::json events=nlohmann::json::array();
    bool is_capture_processor() const override { return false; }
    void track_allocate(const Buffer* buffer) override {
        std::lock_guard lock(mutex);
        const auto ordinal=ordinals.size();
        ordinals.emplace(buffer->unique_id(),ordinal);
        events.push_back({{"event","allocate"},{"owner",ordinal},{"bytes",buffer->size()},
            {"bytes_per_bank",buffer->aligned_size_per_bank()},{"page_size",buffer->page_size()},
            {"alignment",buffer->alignment()},{"pool",static_cast<int>(buffer->buffer_type())},
            {"address",buffer->address()}});
    }
    void track_deallocate(Buffer* buffer) override {
        std::lock_guard lock(mutex);
        events.push_back({{"event","retire"},{"owner",ordinals.at(buffer->unique_id())}});
    }
    void track_allocate_cb(const CoreRangeSet& ranges,uint64_t address,uint64_t bytes,bool global,const IDevice*) override {
        std::lock_guard lock(mutex);
        nlohmann::json cores=nlohmann::json::array();
        for(const auto& range:ranges.ranges()) cores.push_back({range.start_coord.x,range.start_coord.y,range.end_coord.x,range.end_coord.y});
        events.push_back({{"event","cb_allocate"},{"cores",cores},{"address",address},{"bytes",bytes},{"global",global}});
    }
    void track_deallocate_cb(const IDevice*) override {
        std::lock_guard lock(mutex); events.push_back({{"event","cb_retire"}});
    }
};
}

int main(int argc,char** argv) {
    const bool deferred=argc==1;
    if(argc>2 || (argc==2 && std::string(argv[1])!="--ordinary")) throw std::runtime_error("unknown control arguments");
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device=distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device),"SDK mock required");
    save_sdk_build_identity(*device);
    auto allocated=[&](BufferType pool) { return mock::extract_mock_allocator_state(*device).total_allocated_size(pool); };
    const auto initial=allocated(BufferType::DRAM);
    auto audit=std::make_shared<AllocationAudit>();
    GraphTracker::instance().push_processor(audit);
    size_t binary_bytes=0, kernel_transfers=0, command_bytes=0, serialized_command_bytes=0;
    {
        const TensorSpec spec(Shape{3,129,97},
            TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG));
        auto input=deferred?describe_device_tensor(spec,device.get()):create_device_tensor(spec,device.get());
        auto output=deferred?describe_device_tensor(spec,device.get()):create_device_tensor(spec,device.get());
        using Unary=ttnn::operations::unary::UnaryDeviceOperation;
        Unary::operation_attributes_t attrs{
            .op_chain={ttnn::operations::unary::EltwiseUnaryWithParam(ttnn::operations::unary::UnaryOpType::SILU)},
            .output_dtype=DataType::BFLOAT16,.memory_config=ttnn::DRAM_MEMORY_CONFIG,
            .worker_grid=CoreRangeSet({CoreRange({0,0},{1,1})})};
        Unary::tensor_args_t args{.input=input,.output_tensor=std::nullopt};
        auto desc=Unary::ProgramFactory::create_descriptor(attrs,args,output);
        if(deferred) {
            check(allocated(BufferType::DRAM)==initial,"descriptor construction consumed DRAM");
            input.device_storage().get_mesh_tensor().materialize();
            output.device_storage().get_mesh_tensor().materialize();
            desc.bind_buffers();
        }
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(device->shape()),Program(desc));
        const auto before_metadata=allocated(BufferType::DRAM);
        workload.prepare_dispatch_metadata(device.get());
        check(allocated(BufferType::DRAM)==before_metadata,"metadata construction uploaded or allocated binary storage");
        auto& program=workload.get_programs().begin()->second;
        const auto& metadata=program.dispatch_resource_metadata();
        binary_bytes=metadata.binary_data.size()*sizeof(uint32_t);
        kernel_transfers=metadata.kernel_bins.size();
        check(binary_bytes>0 && kernel_transfers>0,"real compiled ELF/NoC metadata is absent");
        check(!program.kernel_binary_buffer(device.get()),"metadata stage already bound binary storage");
        {
            std::ofstream file("COMPILED_BINARY_DATA.bin",std::ios::binary);
            file.write(reinterpret_cast<const char*>(metadata.binary_data.data()),binary_bytes);
        }
        workload.prepare_dispatch_metadata(device.get());
        check(metadata.binary_data.size()*sizeof(uint32_t)==binary_bytes && metadata.kernel_bins.size()==kernel_transfers,
              "repeated metadata construction duplicated kernel transfers");
        Buffer* described_binary_owner=nullptr;
        if(deferred) {
            const auto before_storage=allocated(BufferType::DRAM);
            auto storage=workload.describe_binary_storage(device.get());
            check(storage && storage->is_deferred() && allocated(BufferType::DRAM)==before_storage,
                  "binary resource construction allocated or uploaded storage");
            described_binary_owner=storage->get_backing_buffer();
            check(storage->device_local_size()==binary_bytes &&
                  workload.describe_binary_storage(device.get()).get()==storage.get(),
                  "binary storage requirements differ from compiled metadata or duplicate the owner");
            std::ofstream("BINARY_STORAGE_REQUIREMENTS.json") << nlohmann::json{
                {"binary_bytes",binary_bytes},{"page_size",storage->page_size()},
                {"bytes_per_bank",described_binary_owner->aligned_size_per_bank()},
                {"alignment",described_binary_owner->alignment()},
                {"buffer_type",static_cast<int>(described_binary_owner->buffer_type())},
                {"construction_performs_no_allocation_or_upload",true}}.dump(2) << '\n';
        }
        // Existing loader and encoder: no replacement command builder or fake dispatch data.
        distributed::EnqueueMeshWorkload(device->mesh_command_queue(),workload,false);
        check(program.kernel_binary_buffer(device.get()) != nullptr,"actual SDK loader did not create binary ownership");
        if(deferred) {
            check(described_binary_owner->is_allocated() &&
                  described_binary_owner->address()==program.kernel_binary_buffer(device.get())->address(),
                  "original loader did not materialize and use the described binary owner");
            bool rejected=false;
            try { workload.describe_binary_storage(device.get()); } catch(const std::exception&) { rejected=true; }
            check(rejected,"uploaded binary storage was allowed to return to unbound resource construction");
        }
        const auto trace=device->begin_mesh_trace(0);
        distributed::EnqueueMeshWorkload(device->mesh_command_queue(),workload,false);
        device->end_mesh_trace(0,trace);
        command_bytes=device->get_trace_buffers_size();
        check(command_bytes>0,"actual SDK encoder produced no trace storage");
        {
            const auto captured=device->get_mesh_trace(trace);
            const auto before_sizing=allocated(BufferType::DRAM);
            const auto required=distributed::MeshTrace::storage_requirements(*captured->desc,*device);
            check(allocated(BufferType::DRAM)==before_sizing,"trace storage sizing performed a physical allocation");
            check(required.command_bytes==captured->desc->total_trace_size && required.requested_bytes==command_bytes &&
                  required.page_size==captured->mesh_buffer->get_backing_buffer()->page_size() &&
                  required.aligned_bytes_per_bank==captured->mesh_buffer->get_backing_buffer()->aligned_size_per_bank(),
                  "shared trace contract disagrees with the actual SDK allocation");
            std::ofstream("TRACE_STORAGE_REQUIREMENTS.json") << nlohmann::json{
                {"command_bytes",required.command_bytes},{"requested_bytes",required.requested_bytes},
                {"page_size",required.page_size},{"alignment",required.alignment},
                {"aligned_bytes_per_bank",required.aligned_bytes_per_bank},
                {"bank_count",required.bank_count},{"buffer_type",static_cast<int>(required.buffer_type)},
                {"sizing_performs_no_allocation",true}}.dump(2) << '\n';
            size_t index=0;
            for(const auto& shard:captured->desc->ordered_trace_data) {
                serialized_command_bytes+=shard.data.size()*sizeof(uint32_t);
                std::ofstream file("TRACE_COMMANDS_"+std::to_string(index++)+".bin",std::ios::binary);
                file.write(reinterpret_cast<const char*>(shard.data.data()),shard.data.size()*sizeof(uint32_t));
            }
            check(index>0,"real encoder omitted command bytes");
            check(serialized_command_bytes>64 && !program.impl().get_trace_cached_program_command_sequences().empty(),
                  "mock trace discarded the actual program commands and retained only an end marker");
        }
        device->release_mesh_trace(trace);
        input.deallocate(true); output.deallocate(true);
    }
    check(allocated(BufferType::DRAM)==initial,"compiled workload retained DRAM after close of resource scope");
    check(!audit->events.empty(),"actual allocator audit did not observe resources");
    std::ofstream("ALLOCATION_EVENTS.json") << audit->events.dump(2) << '\n';
    GraphTracker::instance().pop_processor();
    device->close();
    std::cout << nlohmann::json{{"checks",checks},{"status","PASS"},{"training_updates",0},
        {"physical_devices_opened",0},{"deferred_construction",deferred},{"compiled_binary_bytes",binary_bytes},
        {"kernel_transfers",kernel_transfers},{"encoded_trace_bytes",command_bytes},
        {"serialized_command_bytes",serialized_command_bytes},
        {"scope","COMPILED_DISPATCH_METADATA_AND_REAL_MOCK_ENCODER;NOT_PHYSICAL_FIT_OR_TRAINING"}}.dump() << '\n';
}

// SDK-mock operation coverage for real executables at the TTMLIR submit boundary.
// This control deliberately declares only the executable's physical device
// arguments. Cross-submit dependencies must be collected by the native owner.
#include "tt/runtime/runtime.h"
#include "tt/runtime/detail/ttnn/ttnn.h"
#include "tt/runtime/detail/ttnn/utils.h"
#include "tt/runtime/detail/ttnn/operations/utils.h"
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include "resource_collector.hpp"
#include "sdk_build_identity.hpp"
#include <iostream>

namespace rt = tt::runtime;
namespace tu = tt::runtime::ttnn::utils;
namespace metal = tt::tt_metal;
namespace mock = tt::tt_metal::experimental;
using namespace tt_finetune::physical_resources;
using Json = nlohmann::json;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main(int argc, char** argv) {
    require(argc==3, "expected a validated executable and program number");
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    rt::setCurrentDeviceRuntime(rt::DeviceRuntime::TTNN);
    auto mesh = metal::distributed::MeshDevice::create_unit_mesh(0);
    require(mock::get_mock_allocator(*mesh), "physical device prohibited");
    save_sdk_build_identity(*mesh);
    mesh->enable_program_cache();
    const auto& allocator = *mesh->allocator();
    for (auto pool : {metal::BufferType::DRAM,metal::BufferType::L1}) {
        const bool local = pool==metal::BufferType::L1;
        auto stats=allocator.get_statistics(pool);
        require(!stats.total_allocated_bytes && stats.total_free_bytes==stats.total_allocatable_size_bytes &&
                stats.largest_free_block_bytes==stats.total_free_bytes,"need actual unoccupied bank extents");
        Json domain{{"name",local?"module-l1":"module-dram"},{"buffer_type",static_cast<int>(pool)},
           {"memory_layout",static_cast<int>(metal::TensorMemoryLayout::INTERLEAVED)},
           {"base_per_bank",allocator.get_base_allocator_addr(local?metal::HalMemType::L1:metal::HalMemType::DRAM)},
           {"capacity_per_bank",stats.total_allocatable_size_bytes},
           {"bank_count",allocator.get_num_banks(pool)},{"alignment",allocator.get_alignment(pool)},
           {"allocator_identity",reinterpret_cast<uintptr_t>(mesh->allocator_impl().get())}};
        if (local) {
            domain["largest_free_per_bank"]=stats.largest_free_block_bytes;
            domain["allocated_per_bank"]=stats.total_allocated_bytes;
        }
        std::ofstream file(local?"L1_DOMAIN.json":"RESOURCE_DOMAIN.json");
        file<<domain.dump()<<'\n';
        file.close();
        require(file.good(),"failed to persist measured domain");
    }
    auto allocated = [&] { return mock::extract_mock_allocator_state(*mesh).total_allocated_size(); };
    const auto base = allocated();
    std::string stage = "load";
    Json report{{"scope","TTMLIR_MODULE_DEVICE_PORTS"},{"training_updates",0},{"physical_devices_opened",0}};
    auto collector = std::make_shared<ResourceCollector>(ResourceCollector::Limits{100000,500000,20000,512ULL<<20});
    try {
        {
            auto binary=rt::Binary::loadFromPath(argv[1]);
            auto number=std::stoul(argv[2]);
            require(number < binary.getNumPrograms(), "absent program");
            auto* program = tu::getProgram(binary, number);
            rt::Device device(mesh, nullptr, rt::DeviceRuntime::TTNN);
            stage="declare";
            ResourceConstructionScope collect(collector);
            std::vector<rt::Tensor> inputs;
            for (const auto* ref : *program->inputs()) {
                require(tu::inDeviceMemory(ref), "non-device input needs its actual controller owner");
                auto shape=rt::ttnn::operations::utils::toTTNNShape(*ref->desc()->shape());
                auto memory=tu::createMemoryConfigIfNeeded(tu::getTensorRefMemoryConfig(ref));
                require(memory.has_value(), "missing device memory config");
                auto dtype=tu::toTTNNDataType(ref->desc()->layout()->memory_desc()->data_type());
                auto spec=tu::createTensorSpec(shape,dtype,tu::inferLayoutFromTileShape(ref),*memory);
                auto tensor=metal::create_device_tensor(spec,mesh.get());
                require(!tensor.is_allocated(), "executable input allocated during construction");
                auto input=tu::createRuntimeTensorFromTTNN(tensor,std::nullopt,true);
                require(rt::hasLayout(input,rt::getLayout(binary,number,inputs.size())), "input layout changed");
                inputs.push_back(std::move(input));
            }
            collector->boundary("submitted-inputs");
            stage="submit";
            auto outputs=rt::submit(device,binary,number,inputs);
            require(outputs.size()==program->outputs()->size(), "submit arity changed");
            collector->boundary("submitted-outputs");
            report["outputs"]=outputs.size();
        }
        stage="cache-eviction";
        mesh->disable_and_clear_program_cache();
        collector->boundary("cache-released");
        auto graph=collector->snapshot();
        require(graph.at("live_roots").empty() && allocated()==base, "leaked physical owner");
        std::ofstream file("RESOURCE_GRAPH.json");
        file<<graph.dump()<<'\n';
        file.close();
        require(file.good(), "resource snapshot write failed");
        report["programs"]=collector->program_count();
        report["uploads"]=collector->upload_count();
        report["status"]="PASS";
    } catch(const std::exception& ex) {
        std::cerr<<"Resource collection stopped during "<<stage<<" "<<ex.what()<<std::endl;
        report["failure"]=ex.what();
        report["status"]="OPEN";
        mesh->disable_and_clear_program_cache();
    }
    report["stage"]=stage;
    report["device_closed"]=mesh->close();
    std::ofstream("RESULT.json")<<report.dump(2)<<'\n';
    return report["device_closed"]==true && report["status"]=="PASS" ? 0 : 2;
}

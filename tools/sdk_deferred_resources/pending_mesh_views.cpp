// Whole-tensor aliases must retain their exact borrowed device generation.
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include <ttnn/core.hpp>
#include <iostream>
#include "resource_collector.hpp"

using namespace tt::tt_metal;
using namespace tt_finetune::physical_resources;

int main() {
    experimental::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device = distributed::MeshDevice::create_unit_mesh(0);
    unsigned checks = 0;
    auto check = [&](bool ok, const char* error) {
        ++checks;
        if (!ok) throw std::runtime_error(error);
    };
    check(experimental::get_mock_allocator(*device), "SDK mock required");
    auto allocated = [&] { return experimental::extract_mock_allocator_state(*device).total_allocated_size(); };
    auto initial = allocated();
    for (bool local : {false,true}) for (bool tiled : {false,true}) {
        auto collector = std::make_shared<ResourceCollector>(ResourceCollector::Limits{64,128,4,0});
        std::optional<Tensor> parent, first, second;
        size_t owner = 0;
        auto spec = TensorSpec(Shape{256,512},TensorLayout(DataType::BFLOAT16,
                    PageConfig(tiled ? Layout::TILE : Layout::ROW_MAJOR),
                    local ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG));
        {
            ResourceConstructionScope scope(collector);
            parent = create_device_tensor(spec,device.get());
            first = view(*parent,Shape{512,256});
            second = view(*first,Shape{1024,128});
            owner = parent->mesh_tensor().mesh_buffer().get_backing_buffer()->unique_id();
            for (const auto* t : {&*parent,&*first,&*second}) {
                check(!t->is_allocated() && t->mesh_tensor().mesh_buffer().is_deferred(),"unplanned materialization");
                check(collector->resource_owner_id(*t->buffer()) == owner,"view changed physical root");
                check(ttnn::get_memory_config(*t)==spec.memory_config(),"pending view lost its memory configuration");
            }
            if (!tiled) check(first->buffer()->page_size()==512 && second->buffer()->page_size()==256,
                              "row-major view has stale page geometry");
            check(allocated()==initial,"descriptor/view consumed storage");
        }
        check(!ttnn::get_memory_config(*first),"unbound memory escaped the construction scope");
        auto bind = [](Tensor& t) { t.device_storage().get_mesh_tensor().materialize(); };
        bool rejected = false;
        try { bind(*second); } catch(const std::exception&) { rejected=true; }
        check(rejected && allocated()==initial,"view acquired storage before the root");
        bind(*parent);
        const auto bound = allocated();
        const auto address = parent->buffer()->address();
        check(bound > initial,"root missing");
        bind(*second);
        bind(*first);
        check(ttnn::get_memory_config(*second)==spec.memory_config(),"bound view changed memory configuration");
        check(first->buffer()->address()==address && second->buffer()->address()==address &&
              first->mesh_buffer().address()==address && second->mesh_buffer().address()==address,
              "bound addresses diverged");
        parent.reset();
        first.reset();
        check(!collector->retired(owner) && allocated()==bound && second->is_allocated(),
              "view did not retain live storage");
        second.reset();
        check(collector->retired(owner) && allocated()==initial && collector->snapshot()["live_roots"].empty(),
              "storage leaked after last alias");
        {
            auto real = create_device_tensor(spec,device.get());
            auto alias = view(real,Shape{512,256});
            check(real.is_allocated() && alias.is_allocated() && alias.buffer()->address()==real.buffer()->address()
                  && allocated()==bound,"ordinary view changed physical placement");
        }
        check(allocated()==initial,"ordinary storage leaked");
    }
    auto observer = std::make_shared<ResourceCollector>(ResourceCollector::Limits{64,128,4,0});
    bool overflow_rejected = false;
    try {
        ResourceConstructionScope scope(observer);
        auto root = create_device_tensor(TensorSpec(Shape{1024,64},TensorLayout(
            DataType::BFLOAT16,PageConfig(Layout::ROW_MAJOR),ttnn::DRAM_MEMORY_CONFIG)),device.get());
        auto alias = view(root,Shape{4096,16});
    } catch (const std::exception& error) {
        overflow_rejected=std::string(error.what()).find("Reinterpreted storage")!=std::string::npos;
    }
    check(overflow_rejected && allocated()==initial,"unsafe page expansion admitted");
    check(device->close(),"mock close failed");
    std::cout << nlohmann::json{{"status","PASS"},{"checks",checks},{"training_updates",0},
        {"physical_devices_opened",0}} << std::endl;
}

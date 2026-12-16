// Exercise real matmul scheduling, deferred descriptors and cache-hit materialization.
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/operations/matmul/device/config/matmul_program_config.hpp>
#include <ttnn/operations/matmul/device/utilities/matmul_utilities.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include "resource_collector.hpp"
#include "sdk_build_identity.hpp"
#include <fstream>
#include <iostream>

using namespace tt::tt_metal;
namespace mm = ttnn::operations::matmul;
using namespace tt_finetune::physical_resources;
using Json = nlohmann::json;

int main() {
    experimental::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto d = distributed::MeshDevice::create_unit_mesh(0);
    unsigned checks = 0;
    auto check = [&](bool condition, const char* reason) {
        ++checks;
        if (!condition) throw std::runtime_error(reason);
    };
    check(experimental::get_mock_allocator(*d), "SDK mock required");
    save_sdk_build_identity(*d);
    auto bytes = [&] { return experimental::extract_mock_allocator_state(*d).total_allocated_size(); };
    const auto initial = bytes();
    auto& cache = d->get_program_cache();
    const auto dram = BufferType::DRAM;
    const auto& alloc = *d->allocator();
    check(alloc.get_statistics(dram).total_allocated_bytes == 0, "expected a free DRAM domain");
    std::ofstream("RESOURCE_DOMAIN.json") << Json{
        {"name","deferred-matmul"},{"buffer_type",static_cast<int>(dram)},
        {"memory_layout",static_cast<int>(TensorMemoryLayout::INTERLEAVED)},
        {"base_per_bank",alloc.get_base_allocator_addr(HalMemType::DRAM)},
        {"capacity_per_bank",alloc.get_statistics(dram).total_allocatable_size_bytes},
        {"bank_count",alloc.get_num_banks(dram)},
        {"allocator_identity",reinterpret_cast<uintptr_t>(d->allocator_impl().get())},
        {"alignment",alloc.get_alignment(dram)}}.dump(2) << '\n';
    const auto l1 = BufferType::L1;
    const auto stats = alloc.get_statistics(l1);
    check(stats.total_allocated_bytes == 0 && stats.total_free_bytes == stats.largest_free_block_bytes &&
          stats.total_free_bytes == stats.total_allocatable_size_bytes, "expected empty contiguous L1");
    const auto base = alloc.get_base_allocator_addr(HalMemType::L1);
    std::ofstream("L1_DOMAIN.json") << Json{
        {"name","interleaved-l1"},{"buffer_type",static_cast<int>(l1)},
        {"memory_layout",static_cast<int>(TensorMemoryLayout::INTERLEAVED)},
        {"base_per_bank",base},{"capacity_per_bank",stats.total_allocatable_size_bytes},
        {"largest_free_per_bank",stats.largest_free_block_bytes},{"allocated_per_bank",stats.total_allocated_bytes},
        {"bank_count",alloc.get_num_banks(l1)},{"alignment",alloc.get_alignment(l1)},
        {"allocator_identity",reinterpret_cast<uintptr_t>(d->allocator_impl().get())}}.dump(2) << '\n';
    const std::optional<const ttnn::DeviceComputeKernelConfig> compute =
        ttnn::DeviceComputeKernelConfig{.math_fidelity=MathFidelity::HiFi2,.math_approx_mode=false};
    try {
      // Optional second pass over an independently checked storage plan. The
      // SDK replaces all allocations when overriding, so require an empty mock
      // and restore its state before binding even a single physical owner.
      Json plan;
      if (const auto* path = std::getenv("TT_FINETUNE_MATMUL_CONTROL_PLAN")) {
          std::ifstream file(path);
          file >> plan;
          check(initial == 0 && plan.at("status") == "INTERLEAVED_STORAGE_VERIFIED_PENDING_SELECTION"
                && plan.at("l1_selection_inputs").size() == 4, "invalid feedback scope");
          const auto& window = plan.at("l1").at("domain");
          check(window.at("bank_count") == alloc.get_num_banks(l1) && window.at("alignment") == alloc.get_alignment(l1)
                && window.at("base_per_bank").get<uint64_t>() + window.at("capacity_per_bank").get<uint64_t>()
                    == base + stats.total_allocatable_size_bytes, "feedback allocator geometry changed");
      }
      Json feedback = Json::array();
      for (bool local : {false,true}) {
        auto observer = std::make_shared<ResourceCollector>(ResourceCollector::Limits{1000,10000,10,0});
        const auto& memory = local ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
        auto make = [&](uint32_t m, uint32_t n) {
            return create_device_tensor(TensorSpec(Shape{m,n}, TensorLayout(DataType::BFLOAT16,
                PageConfig(Layout::TILE), memory)),d.get());
        };
        Json bindings = Json::array();
        for (uint32_t m : {512,32}) {
            auto launch = [&](const Tensor& a, const Tensor& b, const Tensor& dst) {
                auto config = mm::get_reference_dram_program_config(a,b,false,false,0,compute,DataType::BFLOAT16);
                check(m == 512 ? std::holds_alternative<mm::MatmulMultiCoreReuseMultiCastProgramConfig>(config)
                               : std::holds_alternative<mm::MatmulMultiCoreReuseMultiCast1DProgramConfig>(config),
                      "unexpected matmul schedule");
                return ttnn::matmul(a,b,false,false,memory,DataType::BFLOAT16,
                                    config,std::nullopt,compute,std::nullopt,std::nullopt,dst);
            };
            std::optional<Tensor> a,b,out;
            const auto first = observer->program_count();
            {
                ResourceConstructionScope scope(observer);
                a = make(m,1024);
                b = make(1024,1024);
                for (int i=0; i<2; ++i) {
                    out = make(m,1024);
                    auto construct = [&] {
                        if (!local || plan.is_null()) return launch(*a,*b,*out);
                        const auto& input = plan.at("l1_selection_inputs").at(first+i);
                        check(input.at("program") == first+i && bytes() == 0, "unaccounted allocator state");
                        const auto state = experimental::extract_mock_allocator_state(*d);
                        std::vector<experimental::AllocationRecord> live;
                        uint64_t total = 0;
                        for (const auto& record : input.at("allocations")) {
                            auto address = record.at("address").get<uint64_t>();
                            auto size = record.at("bytes_per_bank").get<uint64_t>();
                            check(record.at("pool") == static_cast<int>(l1) && size &&
                                  address >= plan.at("static_l1_end_per_bank").get<uint64_t>() &&
                                  size <= stats.total_allocatable_size_bytes &&
                                  address <= base + stats.total_allocatable_size_bytes - size &&
                                  address % alloc.get_alignment(l1) == 0 && size % alloc.get_alignment(l1) == 0,
                                  "invalid planned L1 record");
                            live.push_back({l1,address,size});
                            total += size;
                        }
                        auto projected = state.with_allocations(live);
                        check(projected.total_allocated_size(l1)==total, "overlapping planned L1 owners");
                        experimental::override_mock_allocator_state(*d, projected);
                        try {
                            const auto space = mm::utilities::get_max_l1_space(*a);
                            check(input.at("available_l1")==space, "selector did not see planned L1 availability");
                            auto value=launch(*a,*b,*out);
                            check(bytes()==total && !value.is_allocated(), "factory allocated during feedback");
                            feedback.push_back({{"program",first+i},{"observed_l1",space}});
                            experimental::override_mock_allocator_state(*d, state);
                            return value;
                        } catch (...) {
                            experimental::override_mock_allocator_state(*d, state);
                            throw;
                        }
                    };
                    auto result=construct();
                    check(!result.is_allocated() && bytes()==initial,"construction consumed storage");
                    check(result.buffer()==out->buffer(),"preallocated output owner changed");
                    if (i==0) observer->boundary("startup-to-recurrent");
                }
            }
            check(observer->program_count()==first+2 && cache.num_entries()==1,"program/cache coverage");
            auto p=observer->program(first);
            auto q=observer->program(first+1);
            check(!p.cache_hit && q.cache_hit && p.canonical_key==q.canonical_key && p.hash==q.hash,
                  "construction did not reuse the real cache entry");
            check(p.compiled_resources.at("kernel_binary_owner").is_number() &&
                  p.compiled_resources.at("kernel_binary_owner")==q.compiled_resources.at("kernel_binary_owner"),
                  "cache hit did not preserve binary ownership");
            check(q.descriptor.typed_slots().size()>=3,"missing typed matmul slots");
            auto selector_space = mm::utilities::get_max_l1_space(*a);
            for (auto* t : {&*a,&*b,&*out}) t->device_storage().get_mesh_tensor().materialize();
            if (local) {
                Json owners = Json::array();
                for (auto* t : {&*a,&*b,&*out}) {
                    const auto& buffer = t->mesh_tensor().mesh_buffer().get_backing_buffer();
                    check(buffer->is_allocated() && buffer->buffer_type() == l1, "unexpected bound L1 owner");
                    owners.push_back({{"id",buffer->unique_id()},{"address",buffer->address()}});
                }
                auto available = mm::utilities::get_max_l1_space(*a);
                auto lowest = experimental::extract_mock_allocator_state(*d).lowest_occupied(l1);
                check(lowest && *lowest == base + available && available < selector_space,
                      "matmul selector did not observe L1 materialization");
                bindings.push_back({{"program",first+1},{"available_unplaced",selector_space},
                    {"available_bound",available},{"owners",owners},
                    {"observed_per_bank",alloc.get_statistics(l1).total_allocated_bytes}});
            }
            cache.set_cache_misses_allowed(false);
            {
                auto result=launch(*a,*b,*out);
                check(result.is_allocated() && result.buffer()==out->buffer(),"binding replaced requested output");
            }
            cache.set_cache_misses_allowed(true);
            cache.clear();
            a.reset();
            b.reset();
            out.reset();
            check(bytes()==initial,"cache or storage owner leaked");
            observer->boundary("terminal");
        }
        auto graph=observer->snapshot();
        check(graph.at("live_roots").empty(),"dangling owner");
        if (local && !plan.is_null()) {
            for (const auto& input : plan.at("l1_selection_inputs")) {
                const auto& p = graph.at("programs").at(input.at("program").get<size_t>());
                check(p.at("factory") == input.at("factory") && p.at("cache_hash") == input.at("cache_hash"),
                      "placement changed compiled selection; plan invalid");
            }
            std::ofstream("FEEDBACK.json") << feedback.dump(2) << '\n';
        }
        std::ofstream(local ? "MIXED_GRAPH.json" : "RESOURCE_GRAPH.json") << graph.dump(2) << '\n';
        if (local) std::ofstream("L1_BINDINGS.json") << bindings.dump(2) << '\n';
      }
    } catch(const std::exception& e) {
        std::cerr << "construction failed " << e.what() << std::endl;
        d->close();
        return 2;
    }
    check(d->close(),"mock did not close");
    std::cout << Json{{"checks",checks},{"status","PASS"},{"physical_devices_opened",0},{"training_updates",0}} << '\n';
}

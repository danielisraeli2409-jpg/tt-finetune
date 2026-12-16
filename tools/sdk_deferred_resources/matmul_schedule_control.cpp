// Compare exported selectors in separate SDK processes. No inference from op counts.
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/matmul/device/config/matmul_program_config.hpp>
#include <ttnn/operations/matmul/device/utilities/matmul_utilities.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include "sdk_build_identity.hpp"

using namespace tt::tt_metal;
namespace mm = ttnn::operations::matmul;
using Json = nlohmann::json;
using ControlDevice = distributed::MeshDevice;
using Compute = std::optional<const ttnn::DeviceComputeKernelConfig>;

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

static Json describe(const mm::MatmulProgramConfig& config) {
    Json j{{"variant", config.index()}};
    std::visit([&](const auto& c) {
        if constexpr (requires { c.compute_with_storage_grid_size; }) {
            j["grid"] = {c.compute_with_storage_grid_size.x, c.compute_with_storage_grid_size.y};
            j["subblock"] = {c.out_subblock_h, c.out_subblock_w};
        }
        if constexpr (requires { c.in0_block_w; }) {
            j["K_block"] = c.in0_block_w;
            j["per_core"] = {c.per_core_M, c.per_core_N};
        }
        if constexpr (requires { c.fused_activation; }) require(!c.fused_activation, "unexpected activation");
        if constexpr (requires { c.allowed_worker_cores; }) require(!c.allowed_worker_cores, "unexpected worker restriction");
        if constexpr (requires { c.out_block_h; }) {
            j["out_block"] = {c.out_block_h, c.out_block_w};
            j["fuse_batch"] = c.fuse_batch;
        }
        if constexpr (requires { c.transpose_mcast; }) j["transpose_mcast"] = c.transpose_mcast;
        if constexpr (requires { c.mcast_in0; }) {
            j["mcast_in0"] = c.mcast_in0;
            j["gather"] = c.gather_in0;
            j["untilize"] = c.untilize_out;
            j["stream_in1"] = c.stream_in1;
            j["receivers"] = c.num_global_cb_receivers;
            require(c.hop_cores.num_cores() == 0, "unexpected hop cores");
        }
    }, config);
    return j;
}

static TensorSpec spec(const Shape& shape, const MemoryConfig& memory, DataType dtype = DataType::BFLOAT16) {
    return TensorSpec(shape, TensorLayout(dtype, PageConfig(Layout::TILE), memory));
}
static const MemoryConfig& memory(bool l1) {
    return l1 ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
}
static Compute compute(unsigned option) {
    if (!option) return std::nullopt;
    return ttnn::DeviceComputeKernelConfig{
        .math_fidelity = option == 1 ? MathFidelity::HiFi2 : MathFidelity::HiFi4,
        .math_approx_mode = false, .fp32_dest_acc_en = option == 2, .packer_l1_acc = option != 1};
}
static Json allocations(ControlDevice& d) {
    Json result;
    for (const auto type : {BufferType::L1, BufferType::DRAM}) {
        const auto stats = d.allocator()->get_statistics(type);
        result[type == BufferType::L1 ? "l1" : "dram"] =
            {stats.total_allocated_bytes, stats.total_free_bytes, stats.largest_free_block_bytes};
    }
    return result;
}
static void selectors(ControlDevice& d, std::ostream& report) {
    require(experimental::get_mock_allocator(d), "mock allocator required");
    const auto base = allocations(d);
    const auto grid = d.compute_with_storage_grid_size();
    for (uint32_t hold_tiles : {0, 256, 480}) {
        std::optional<Tensor> held;
        if (hold_tiles) held.emplace(create_device_tensor(spec(
            Shape{32 * hold_tiles, 32 * d.allocator()->get_num_banks(BufferType::L1)}, memory(true)), &d));
        for (auto [m,k,n,batch] : std::vector<std::array<uint32_t,4>>{
                 {32,96,256,1},{256,4096,32,1},{512,1024,1024,1},{1024,512,512,1},
                 {128,192,128,3},{897,79,2560,3},{2784,2560,79,1},{79,2784,2560,1},
                 {64,2048,4096,1},{1024,1024,1024,1},{4096,128,4096,1}}) {
            for (unsigned t = 0; t < 4; ++t) {
                bool ta = t & 1, tb = t & 2;
                for (unsigned place = 0; place < 8; ++place) {
                    auto a = create_device_tensor(spec(Shape{batch,ta?k:m,ta?m:k}, memory(place & 1)), &d);
                    auto b = create_device_tensor(spec(Shape{1,tb?n:k,tb?k:n}, memory(place & 2)), &d);
                    const auto l1 = mm::utilities::get_max_l1_space(a);
                    for (unsigned setting = 0; setting < 4; ++setting) {
                        auto cfg = compute(setting);
                        auto out = setting == 2 ? DataType::FLOAT32 : DataType::BFLOAT16;
                        uint32_t bias = setting == 3 ? 2048 : 0;
                        auto reference = mm::get_reference_dram_program_config(a,b,ta,tb,bias,cfg,out);
                        auto ordinary = mm::create_simple_matmul_program_config(
                            a,b,ta,tb,bias,cfg,grid,memory(place & 4),out);
                        auto forced = mm::create_simple_matmul_program_config(
                            a,b,ta,tb,bias,cfg,grid,memory(place & 4),out,true);
                        require(describe(reference) == describe(forced), "reference helper differs from forced mode");
                        if (!place) require(describe(reference) == describe(ordinary), "DRAM control mismatch");
                        report << Json{{"shape",{batch,m,k,n}},{"transposes",t},{"l1_mask",place},
                                       {"held_tiles_per_bank",hold_tiles},{"available_l1",l1},
                                       {"compute",setting},{"bias",bias},{"output_dtype",static_cast<int>(out)},
                                       {"reference",describe(reference)},{"ordinary",describe(ordinary)}}.dump() << '\n';
                    }
                }
            }
        }
    }
    for (unsigned sharded : {1u,2u,3u}) {
        const MemoryConfig shard(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1,
            ShardSpec(CoreRangeSet({CoreRange({0,0},{1,0})}), {32,64}));
        auto a = create_device_tensor(spec(Shape{64,64}, (sharded & 1) ? shard : memory(false)), &d);
        auto b = create_device_tensor(spec(Shape{64,64}, (sharded & 2) ? shard : memory(false)), &d);
        bool rejected = false;
        try { (void)mm::get_reference_dram_program_config(a,b,false,false,0,compute(1),DataType::BFLOAT16); }
        catch (const std::exception& e) {
            const std::string message = e.what();
            rejected = message.find("interleaved") != std::string::npos || message.find("is_sharded") != std::string::npos;
            if (!rejected) throw;
        }
        require(rejected, "accepted sharded reference input");
        report << Json{{"rejected_sharded_mask",sharded}}.dump() << '\n';
    }
    require(allocations(d) == base, "selector controls leaked buffers");
}
static void hardware(ControlDevice& d, std::ostream& report) {
    require(!experimental::get_mock_allocator(d), "physical device required");
    d.enable_program_cache();
    const auto grid = d.compute_with_storage_grid_size();
    for (unsigned place : {0u,7u,1u}) {
        const uint32_t m = 512, k = 1024, n = 1024;
        std::mt19937 generator(123456);
        auto input = [&](uint32_t rows, uint32_t cols, bool in_l1) {
            std::vector<bfloat16> elements(rows * cols);
            for (auto& x : elements) x = (static_cast<int>(generator() % 1021) - 510) / 1024.0f;
            return Tensor::from_vector(elements, spec(Shape{rows,cols}, memory(in_l1)), &d);
        };
        auto a = input(m,k,place & 1);
        auto b = input(k,n,place & 2);
        auto output = create_device_tensor(spec(Shape{m,n},memory(place & 4)), &d);
        for (const auto* tensor : {&a,&b,&output}) {
            const bool use_l1 = (tensor == &a ? place & 1 : tensor == &b ? place & 2 : place & 4);
            require(tensor->is_allocated() && tensor->buffer()->buffer_type() == memory(use_l1).buffer_type(),
                    "unexpected physical placement");
        }
        const auto settings = compute(1);
        auto ref = mm::get_reference_dram_program_config(a,b,false,false,0,settings,DataType::BFLOAT16);
        auto ordinary = mm::create_simple_matmul_program_config(
            a,b,false,false,0,settings,grid,memory(place & 4),DataType::BFLOAT16);
        if (place) require(describe(ref) != describe(ordinary), "L1 test did not discriminate schedules");
        for (bool reference : {true,false}) {
            auto selected = reference ? ref : ordinary;
            auto run = [&] {
                auto actual = ttnn::matmul(a,b,false,false,memory(place & 4),DataType::BFLOAT16,
                    selected,std::nullopt,settings,std::nullopt,std::nullopt,output);
                require(actual.buffer() == output.buffer(), "matmul replaced supplied output");
            };
            auto drain = [&] { distributed::Finish(d.mesh_command_queue()); };
            run();
            drain();
            auto expected = output.to_vector<bfloat16>();
            require(expected.size() == m*n, "incomplete result");
            bool nonzero = false;
            for (auto x : expected) {
                require(std::isfinite(float(x)), "nonfinite result");
                nonzero |= float(x) != 0;
            }
            require(nonzero, "empty result");
            const auto live = allocations(d);
            std::vector<double> samples;
            constexpr int iterations = 128;
            for (int round=0;round<13;++round) {
                auto start = std::chrono::steady_clock::now();
                for (int i=0; i<iterations; ++i) run();
                drain();
                samples.push_back(std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now()-start).count()/iterations);
            }
            auto result = output.to_vector<bfloat16>();
            require(result.size() == expected.size() &&
                    std::memcmp(result.data(),expected.data(),result.size()*sizeof(bfloat16)) == 0,
                    "cached execution changed output");
            require(allocations(d)==live, "unstable matmul allocation footprint");
            auto file = std::to_string(place)+(reference?"-reference.bf16":"-ordinary.bf16");
            std::ofstream raw(file,std::ios::binary);
            raw.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(bfloat16));
            raw.close();
            require(raw.good(), "incomplete raw result");
            report << Json{{"file",file},{"l1_mask",place},{"reference",reference},
                {"selector",describe(selected)},{"available_l1",mm::utilities::get_max_l1_space(a)},
                {"allocation_bytes",live},{"iterations",iterations},{"us_per_call",samples}}.dump() << std::endl;
        }
    }
    distributed::Finish(d.mesh_command_queue());
    d.disable_and_clear_program_cache();
}
int main(int argc, char** argv) {
    require(argc==2,"expected --selectors or --physical");
    bool mock = std::string(argv[1]) == "--selectors";
    if (mock) experimental::configure_mock_mode(tt::ARCH::BLACKHOLE);
    else require(std::string(argv[1]) == "--physical" && std::getenv("TT_VISIBLE_DEVICES") &&
                 std::getenv("TT_FINETUNE_PHYSICAL_CARD_INDEX"), "leased physical mode required");
    std::ofstream report("cases.jsonl");
    auto device=ControlDevice::create_unit_mesh(0);
    try {
        save_sdk_build_identity(*device);
        if (mock) selectors(*device,report); else hardware(*device,report);
    } catch (const std::exception& e) {
        std::cerr << "control failed " << e.what() << std::endl;
        if (!device->close()) return 3;
        return 2;
    }
    report.close();
    require(report.good() && device->close(),"result or device close failed");
    std::cout << "MATMUL_CONTROL_CLOSED" << std::endl;
}

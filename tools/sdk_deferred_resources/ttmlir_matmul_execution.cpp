// Call the actual MatmulOp / LinearOp handlers with real L1-backed TensorPool entries.
// Only the candidate links the restored (unrenamed) SDK operation object.
#include "operations/matmul/matmul.h"
#include "tt/runtime/detail/ttnn/ttnn.h"
#include "tt/runtime/detail/ttnn/utils.h"
#include "tt/runtime/detail/ttnn/operations/utils.h"
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include "sdk_build_identity.hpp"
#include <cmath>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <random>

namespace fb = tt::target::ttnn;
namespace handlers = tt::runtime::ttnn::operations::matmul;
using namespace tt::tt_metal;
using namespace tt::runtime::ttnn;
using Json = nlohmann::json;
using DevicePtr = std::shared_ptr<distributed::MeshDevice>;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static auto ref(flatbuffers::FlatBufferBuilder& builder, const Tensor& t, unsigned id) {
    auto runtime = utils::createRuntimeTensorFromTTNN(t, std::nullopt, false);
    auto layout = LayoutDesc::fromTensor(runtime);
    auto memory = layout->toMemoryDesc(builder);
    auto description = fb::CreateLayoutDesc(builder, tt::target::OOBVal::Undef, memory);
    std::vector<int32_t> shape;
    for (auto size : t.logical_shape().view()) shape.push_back(size);
    auto desc = fb::CreateTensorDesc(builder, builder.CreateVector(shape),
        builder.CreateVector(std::vector<int32_t>{1,1}), description,
        fb::ShardStatus::Presharded, builder.CreateVector(shape));
    return fb::CreateTensorRef(builder, id, desc);
}

template <class Op>
static std::string invoke(const Op* op, const DevicePtr& device, const Tensor& a,
                          const Tensor& b, const Tensor& bias, const Tensor& out) {
    tt::runtime::Binary executable(std::shared_ptr<void>{});
    ProgramContext context({1,2,3,4}, {5}, {}, {}, tt::runtime::common::DylibManager(nullptr),
        tt::runtime::Device(device, nullptr, tt::runtime::DeviceRuntime::TTNN), executable);
    auto& pool = context.getTensorPool();
    pool.insertTTNNTensorAndValidate(op->a(), a);
    pool.insertTTNNTensorAndValidate(op->b(), b);
    if constexpr (std::is_same_v<Op, fb::LinearOp>) pool.insertTTNNTensorAndValidate(op->bias(), bias);
    pool.insertTTNNTensorAndValidate(op->optional_output_tensor(), out);
    using Handler = void (*)(const Op*, ProgramContext&);
#ifdef TTMLIR_REBUILT_COMPONENT
    Handler handler = handlers::run;
#else
    // Resolve the DSO implementation directly. A non-PIE executable can
    // otherwise report its own PLT entry as the handler to dladdr.
    const char* symbol = std::is_same_v<Op, fb::MatmulOp> ?
        TTMLIR_ORIGINAL_MATMUL_SYMBOL : TTMLIR_ORIGINAL_LINEAR_SYMBOL;
    auto handler = reinterpret_cast<Handler>(dlsym(RTLD_NEXT, symbol));
    check(handler, "original TTMLIR operation missing");
#endif
    Dl_info origin{};
    check(dladdr(reinterpret_cast<void*>(handler), &origin), "TTMLIR handler origin unavailable");
    handler(op, context);
    auto actual = pool.getTTNNTensorAndValidate(op->out());
    check(out.buffer() == actual.buffer(), "TTMLIR did not reuse the preallocated output");
    return origin.dli_fname;
}

static void execute(const DevicePtr& device, bool physical, std::ostream& report) {
    std::mt19937 gen(123456);
    auto tensor = [&](unsigned rows) {
        TensorSpec spec(Shape{rows, 1024}, TensorLayout(DataType::BFLOAT16,
            PageConfig(Layout::TILE), ttnn::L1_MEMORY_CONFIG));
        if (!physical) return create_device_tensor(spec, device.get());
        std::vector<bfloat16> data(rows * 1024);
        for (auto& x : data) x = (static_cast<int>(gen() % 1021) - 510) / 1024.0f;
        return Tensor::from_vector(data, spec, device.get());
    };
    auto a = tensor(512), b = tensor(1024), bias = tensor(1);
    for (bool linear : {false, true}) for (bool marker : {false, true}) {
        auto out = tensor(512);
        auto initial = physical ? out.to_vector<bfloat16>() : std::vector<bfloat16>{};
        for (const auto* t : {&a,&b,&bias,&out})
            check(t->is_allocated() && t->buffer()->buffer_type() == BufferType::L1, "expected actual L1 tensors");
        flatbuffers::FlatBufferBuilder builder;
        auto ar = ref(builder, a, 1), br = ref(builder, b, 2), opt = ref(builder, out, 4), result = ref(builder, out, 5);
        auto activation = marker ? builder.CreateString("__tt_reference_dram_schedule") : flatbuffers::Offset<flatbuffers::String>{};
        auto cc = fb::CreateDeviceComputeKernelConfig(builder, tt::target::MathFidelity::HiFi2, false, false, false, false);
        std::string origin;
        if (linear) {
            auto bir = ref(builder, bias, 3);
            builder.Finish(fb::CreateLinearOp(builder, ar, br, bir, result, opt, false, false,
                fb::MatmulProgramConfig::NONE, {}, activation, cc));
            origin = invoke(flatbuffers::GetRoot<fb::LinearOp>(builder.GetBufferPointer()), device, a, b, bias, out);
        } else {
            builder.Finish(fb::CreateMatmulOp(builder, ar, br, result, opt, false, false,
                fb::MatmulProgramConfig::NONE, {}, activation, cc));
            origin = invoke(flatbuffers::GetRoot<fb::MatmulOp>(builder.GetBufferPointer()), device, a, b, bias, out);
        }
        Json row{{"linear",linear},{"marker",marker},{"handler",origin},{"l1_output_reused",true}};
        if (physical) {
            distributed::Finish(device->mesh_command_queue());
            auto values = out.to_vector<bfloat16>();
            bool nonzero = false;
            for (auto word : values) {
                check(std::isfinite(float(word)), "nonfinite matmul");
                nonzero |= float(word) != 0;
            }
            check(nonzero && values.size() == 512*1024, "incomplete output");
            check(initial.size() == values.size() &&
                  std::memcmp(initial.data(), values.data(), values.size()*sizeof(bfloat16)) != 0,
                  "output did not change");
            std::string path = std::string(linear ? "linear" : "matmul") + (marker ? "-reference" : "-ordinary") + ".bf16";
            std::ofstream raw(path, std::ios::binary);
            raw.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(bfloat16));
            raw.close();
            check(raw.good(), "incomplete BF16 file");
            row["file"] = path;
        }
        for (auto type : {BufferType::L1, BufferType::DRAM}) {
            auto stats = device->allocator()->get_statistics(type);
            row[type == BufferType::L1 ? "l1" : "dram"] =
                {stats.total_allocated_bytes, stats.total_free_bytes, stats.largest_free_block_bytes};
        }
        report << row.dump() << std::endl;
    }
}

int main(int argc, char** argv) {
    check(argc == 2, "supply --selectors or --physical");
    bool physical = std::string(argv[1]) == "--physical";
    if (physical) check(std::getenv("TT_VISIBLE_DEVICES") && std::getenv("TT_FINETUNE_PHYSICAL_CARD_INDEX"),
                        "leased physical mode required");
    else {
        check(std::string(argv[1]) == "--selectors", "unknown mode");
        experimental::configure_mock_mode(tt::ARCH::BLACKHOLE);
    }
    auto device = distributed::MeshDevice::create_unit_mesh(0);
    std::ofstream report("cases.jsonl");
    try {
        check(bool(experimental::get_mock_allocator(*device)) != physical, "incorrect device mode");
        save_sdk_build_identity(*device);
        device->enable_program_cache();
        execute(device, physical, report);
        device->disable_and_clear_program_cache();
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return device->close() ? 2 : 3;
    }
    report.close();
    check(report.good() && device->close(), "output or device close failed");
    std::cout << "MATMUL_CONTROL_CLOSED" << std::endl;
}

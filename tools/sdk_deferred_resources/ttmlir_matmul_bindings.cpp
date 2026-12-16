// Differential argument-boundary control, not a numerical execution backend.
// Final matmul/linear calls are observed and stopped before kernel execution.
#include TTMLIR_RESTORED_MATMUL_SOURCE
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <nlohmann/json.hpp>
#include <bit>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fb=tt::target::ttnn;
namespace restored=tt::runtime::ttnn::operations::matmul_restored;
namespace mock=tt::tt_metal::experimental;
using namespace tt::tt_metal;
using namespace tt::runtime::ttnn;
using Json=nlohmann::json;
namespace {
size_t checks=0;
Json calls;
std::optional<Tensor> result_tensor;
void check(bool yes,const char* why) { ++checks; if(!yes) throw std::runtime_error(why); }
size_t owner(const Tensor& tensor) { return tensor.mesh_tensor().mesh_buffer().get_backing_buffer()->unique_id(); }
template<class T> Json cores(const T& ranges) {
    Json out=Json::array();
    for(const auto& r:ranges.ranges()) out.push_back({r.start_coord.x,r.start_coord.y,r.end_coord.x,r.end_coord.y});
    return out;
}
template<class U> Json unary(const U& value) {
    Json words=Json::array(); for(float p:value.params) words.push_back(std::bit_cast<uint32_t>(p));
    return { {"op",static_cast<int>(value.op_type)}, {"parameter_words",words} };
}
template<class V> Json program(const V& value) {
    Json out={{"variant",value.index()}};
    std::visit([&](const auto& x) {
        if constexpr(requires{x.compute_with_storage_grid_size;}) out["grid"]={x.compute_with_storage_grid_size.x,x.compute_with_storage_grid_size.y};
#define FIELD(name) if constexpr(requires{x.name;}) out[#name]=x.name
        FIELD(in0_block_w); FIELD(out_subblock_h); FIELD(out_subblock_w); FIELD(out_block_h); FIELD(out_block_w);
        FIELD(per_core_M); FIELD(per_core_N); FIELD(transpose_mcast); FIELD(fuse_batch); FIELD(mcast_in0);
        FIELD(gather_in0); FIELD(num_global_cb_receivers); FIELD(untilize_out); FIELD(stream_in1);
#undef FIELD
        if constexpr(requires{x.hop_cores;}) out["hop_cores"]=cores(x.hop_cores);
        if constexpr(requires{x.allowed_worker_cores;}) out["allowed_worker_cores"]=x.allowed_worker_cores?cores(*x.allowed_worker_cores):Json();
        if constexpr(requires{x.fused_activation;}) out["fused_activation"]=x.fused_activation?unary(*x.fused_activation):Json();
    },value);
    return out;
}
template<class V> Json compute(const V& value) {
    Json out=Json::object();
    const auto encode=[&](const auto& x) {
#define FIELD(name) if constexpr(requires{x.name;}) out[#name]=x.name
        if constexpr(requires{x.math_fidelity;}) out["math_fidelity"]=static_cast<int>(x.math_fidelity);
        FIELD(math_approx_mode); FIELD(fp32_dest_acc_en); FIELD(packer_l1_acc); FIELD(dst_full_sync_en);
        if constexpr(requires{x.throttle_level;}) out["throttle_level"]=static_cast<int>(x.throttle_level);
#undef FIELD
    };
    if constexpr(requires{value.index();}) {
        out["variant"]=value.index();std::visit(encode,value);
    } else encode(value);
    return out;
}
template<class F> F symbol(const char* name,void* handle) {
    dlerror();auto* value=dlsym(handle,name);const char* error=dlerror();
    if(error || !value) throw std::runtime_error(std::string("Required original method unavailable: ")+name);
    return reinterpret_cast<F>(value);
}
Tensor record(bool linear,const Tensor& a,const Tensor& b,const std::optional<const Tensor>& bias,
              bool ta,bool tb,const std::optional<const MemoryConfig>& memory,std::optional<const DataType> dtype,
              const std::optional<const ttnn::operations::matmul::MatmulProgramConfig>& pc,
              const std::optional<const ttnn::Activation>& activation,
              const std::optional<const ttnn::DeviceComputeKernelConfig>& cc,
              bool grid,bool tile,const std::optional<Tensor>& output,bool global,bool subdevice) {
    Json act;
    if(activation) act=std::visit([](const auto& x)->Json {
        if constexpr(std::is_same_v<std::decay_t<decltype(x)>,std::string>) return x;
        else return unary(x);
    },*activation);
    calls["numerical_call"]={{"method",linear?"linear":"matmul"},{"lhs",owner(a)},{"rhs",owner(b)},
        {"bias",bias?Json(owner(*bias)):Json()},{"transpose_a",ta},{"transpose_b",tb},
        {"memory",memory?Json{{"layout",static_cast<int>(memory->memory_layout())},{"pool",static_cast<int>(memory->buffer_type())}}:Json()},
        {"dtype",dtype?Json(static_cast<int>(*dtype)):Json()},{"program",pc?program(*pc):Json()},
        {"activation",act},{"compute",cc?compute(*cc):Json()}, {"core_grid",grid},{"output_tile",tile},
        {"optional_output",output?Json(owner(*output)):Json()},{"global_cb",global},{"subdevice",subdevice}};
    check(result_tensor.has_value(),"No controlled final-call output was prepared");
    return output?*output:*result_tensor;
}
}

namespace ttnn::operations::matmul {
MatmulProgramConfig get_reference_dram_program_config(
    const Tensor& a,const Tensor& b,bool ta,bool tb,uint32_t bias_tile,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& cc,DataType dtype) {
    using F=MatmulProgramConfig(*)(const Tensor&,const Tensor&,bool,bool,uint32_t,
        const std::optional<const ttnn::DeviceComputeKernelConfig>&,DataType);
    const auto actual=symbol<F>(TTMLIR_ORIGINAL_SELECTOR_SYMBOL,RTLD_NEXT);
    Dl_info origin{};check(dladdr(reinterpret_cast<void*>(actual),&origin) && origin.dli_fname,
                           "Original selector implementation origin is unavailable");
    auto chosen=actual(a,b,ta,tb,bias_tile,cc,dtype);
    calls["selector"]={{"method","get_reference_dram_program_config"},{"lhs",owner(a)},{"rhs",owner(b)},
        {"transpose_a",ta},{"transpose_b",tb},{"bias_single_tile_size",bias_tile},
        {"dtype",static_cast<int>(dtype)},{"compute",cc?compute(*cc):Json()},{"result",program(chosen)},
        {"implementation_origin",origin.dli_fname}};
    return chosen;
}
Tensor matmul(const Tensor& a,const Tensor& b,bool ta,bool tb,const std::optional<const MemoryConfig>& memory,
    std::optional<const DataType> dtype,const std::optional<const MatmulProgramConfig>& pc,
    const std::optional<const Activation>& activation,std::optional<const DeviceComputeKernelConfig> cc,
    std::optional<const CoreGrid> grid,const std::optional<const Tile>& tile,std::optional<Tensor> output,
    const std::optional<const GlobalCircularBuffer>& global,const std::optional<SubDeviceId>& subdevice) {
    return record(false,a,b,std::nullopt,ta,tb,memory,dtype,pc,activation,cc,bool(grid),bool(tile),output,bool(global),bool(subdevice));
}
Tensor linear(const Tensor& a,const Tensor& b,const std::optional<const Tensor>& bias,bool ta,bool tb,
    const std::optional<const MemoryConfig>& memory,std::optional<const DataType> dtype,
    const std::optional<const MatmulProgramConfig>& pc,const std::optional<const Activation>& activation,
    std::optional<const DeviceComputeKernelConfig> cc,std::optional<const CoreGrid> grid,
    const std::optional<const Tile>& tile,std::optional<Tensor> output,
    const std::optional<const GlobalCircularBuffer>& global,const std::optional<SubDeviceId>& subdevice) {
    return record(true,a,b,bias,ta,tb,memory,dtype,pc,activation,cc,bool(grid),bool(tile),output,bool(global),bool(subdevice));
}
}

namespace {
auto make_ref(flatbuffers::FlatBufferBuilder& builder,const Tensor& tensor,uint32_t id) {
    auto runtime=tt::runtime::ttnn::utils::createRuntimeTensorFromTTNN(tensor,std::nullopt,false);
    auto layout=LayoutDesc::fromTensor(runtime);
    const auto memory=layout->toMemoryDesc(builder);
    const auto desc_layout=fb::CreateLayoutDesc(builder,tt::target::OOBVal::Undef,memory);
    std::vector<int32_t> shape;for(auto n:tensor.logical_shape().view())shape.push_back(n);
    auto desc=fb::CreateTensorDesc(builder,builder.CreateVector(shape),builder.CreateVector(std::vector<int32_t>{1,1}),
        desc_layout,fb::ShardStatus::Presharded,builder.CreateVector(shape));
    return fb::CreateTensorRef(builder,id,desc);
}
template<class Op> Json invoke(const Op* op,bool original,std::shared_ptr<distributed::MeshDevice> device,
    const Tensor& a,const Tensor& b,const std::optional<Tensor>& bias,const Tensor& out,bool optional_present) {
    tt::runtime::Binary executable(std::shared_ptr<void>{});
    ProgramContext context({1,2,3,4},{5},{},{},tt::runtime::common::DylibManager(nullptr),
        tt::runtime::Device(device,nullptr,tt::runtime::DeviceRuntime::TTNN),executable);
    auto& pool=context.getTensorPool();
    pool.insertTTNNTensorAndValidate(op->a(),a);pool.insertTTNNTensorAndValidate(op->b(),b);
    if constexpr(std::is_same_v<Op,fb::LinearOp>) if(bias) pool.insertTTNNTensorAndValidate(op->bias(),*bias);
    if(optional_present) pool.insertTTNNTensorAndValidate(op->optional_output_tensor(),out);
    calls=Json::object();result_tensor=out;
    try {
        if(original) {
            using F=void(*)(const Op*,ProgramContext&);
            const char* name=std::is_same_v<Op,fb::MatmulOp>?TTMLIR_ORIGINAL_MATMUL_SYMBOL:TTMLIR_ORIGINAL_LINEAR_SYMBOL;
            symbol<F>(name,RTLD_NEXT)(op,context);
        } else restored::run(op,context);
        calls["output_owner"]=owner(pool.getTTNNTensorAndValidate(op->out()));
    } catch(const std::exception& error) {
        std::cerr<<"BOUNDARY_EXCEPTION "<<(original?"original":"restored")<<" "<<error.what()<<'\n';
        // Original logger prints the detailed diagnostic but its exception
        // carries only "Fatal error". The runner separately counts the exact
        // original collision diagnostic in the actual captured log.
        calls["error"]=std::string(error.what())=="Fatal error"?
            "original-runtime-fatal":"other-runtime-validation";
    }
    result_tensor.reset();return calls;
}
}

int main() {
    static_assert(fb::MatmulOp::VT_ACTIVATION==20 && fb::LinearOp::VT_ACTIVATION==22);
    static_assert(fb::MatmulOp::VT_OPTIONAL_OUTPUT_TENSOR==10 && fb::LinearOp::VT_OPTIONAL_OUTPUT_TENSOR==12);
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device=distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device),"SDK mock required");
    Json cases=Json::array();
    {
        auto tensor=[&](DataType dtype=DataType::BFLOAT16) {
            return create_device_tensor(TensorSpec(Shape{64,64},TensorLayout(dtype,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG)),device.get());
        };
        auto a=tensor(),b=tensor(),out=tensor();
        auto bias=create_device_tensor(TensorSpec(Shape{1,64},TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG)),device.get());
        auto bias32=create_device_tensor(TensorSpec(Shape{1,64},TensorLayout(DataType::FLOAT32,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG)),device.get());
        for(bool linear:{false,true}) for(int mode=0;mode<5;++mode) for(bool optional:{false,true}) {
            for(int transpose=0;transpose<(mode==1?4:1);++transpose) {
                flatbuffers::FlatBufferBuilder builder;
                auto ar=make_ref(builder,a,1),br=make_ref(builder,b,2),orr=make_ref(builder,out,5),opt=optional?make_ref(builder,out,4):decltype(ar){};
                std::optional<Tensor> bias_value=linear?std::optional<Tensor>(mode==4?bias32:bias):std::nullopt;
                auto bir=linear?make_ref(builder,*bias_value,3):decltype(ar){};
                const bool marker=mode==1 || mode==2 || mode==4;
                auto activation=mode==0?flatbuffers::Offset<flatbuffers::String>{}:
                    builder.CreateString(marker?"__tt_reference_dram_schedule":"relu");
                const fb::CoreCoord grid(2,2);
                auto config=mode==2?fb::CreateMatmulMultiCoreReuseProgramConfig(builder,&grid,1,1,1,1,1):flatbuffers::Offset<fb::MatmulMultiCoreReuseProgramConfig>{};
                auto type=mode==2?fb::MatmulProgramConfig::MatmulMultiCoreReuseProgramConfig:fb::MatmulProgramConfig::NONE;
                auto cc=fb::CreateDeviceComputeKernelConfig(builder,tt::target::MathFidelity::HiFi4,false,true,false,false);
                if(linear) {
                    builder.Finish(fb::CreateLinearOp(builder,ar,br,bir,orr,opt,transpose&1,transpose&2,type,config.Union(),activation,cc));
                    auto* op=flatbuffers::GetRoot<fb::LinearOp>(builder.GetBufferPointer());
                    auto reference=invoke(op,true,device,a,b,bias_value,out,optional);auto candidate=invoke(op,false,device,a,b,bias_value,out,optional);
                    check(reference==candidate,"Linear original/reconstructed argument contracts differ");cases.push_back({{"linear",true},{"mode",mode},{"optional",optional},{"transpose",transpose},{"calls",candidate}});
                } else {
                    builder.Finish(fb::CreateMatmulOp(builder,ar,br,orr,opt,transpose&1,transpose&2,type,config.Union(),activation,cc));
                    auto* op=flatbuffers::GetRoot<fb::MatmulOp>(builder.GetBufferPointer());
                    auto reference=invoke(op,true,device,a,b,std::nullopt,out,optional);auto candidate=invoke(op,false,device,a,b,std::nullopt,out,optional);
                    check(reference==candidate,"Matmul original/reconstructed argument contracts differ");cases.push_back({{"linear",false},{"mode",mode},{"optional",optional},{"transpose",transpose},{"calls",candidate}});
                }
                const auto& value=cases.back()["calls"];
                std::ofstream("DIFFERENTIALS.json")<<cases.dump(2)<<'\n';
                check(mode==2?value.value("error","")=="original-runtime-fatal":value.contains("numerical_call"),"Case did not reach its expected original boundary");
                check(mode==2?!value.contains("selector"):value.contains("selector")==marker,"Original selector invocation was missing or spuriously selected");
                if(mode!=2) check(value["numerical_call"]["optional_output"]==(optional?Json(owner(out)):Json()),"Optional output was not forwarded exactly");
            }
        }
    }
    std::ofstream("DIFFERENTIALS.json")<<cases.dump(2)<<'\n';
    device->get_program_cache().clear();device->close();
    std::cout<<Json{{"status","PASS"},{"checks",checks},{"cases",cases.size()},
        {"scope","ORIGINAL_BINARY_VS_RECONSTRUCTED_TTMLIR_MATMUL_ARGUMENT_BOUNDARY;FINAL_COMPUTE_CAPTURED"},
        {"physical_devices_opened",0},{"training_updates",0}}.dump()<<'\n';
}

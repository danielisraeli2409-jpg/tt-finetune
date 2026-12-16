// Same row-major factory, command replay and physical tensor contents on both SDKs.
// Only the rebuilt variant constructs descriptors before allocating the tensors.
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/operations/data_movement/slice/device/slice_device_operation.hpp>
#include <ttnn/operations/eltwise/binary_ng/device/binary_ng_device_operation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#ifdef CONSTRUCT_FIRST
#include "resource_collector.hpp"
using namespace tt_finetune::physical_resources;
#endif
#include "sdk_build_identity.hpp"
#include <fstream>
#include <iostream>
#include <bit>

using namespace tt::tt_metal;
using Json = nlohmann::json;

static void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

static void exercise(distributed::MeshDevice& device, bool physical, std::ostream& report) {
    auto& cache=device.get_program_cache();
    auto mock_bytes=[&] { return physical ? 0 : experimental::extract_mock_allocator_state(device).total_allocated_size(); };
    const auto initial=mock_bytes();
    for (bool local : {false,true}) for (unsigned start : {1u,33u,65u}) {
        auto mem=local ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
        auto spec=[&](unsigned width) {
            return TensorSpec(Shape{64,width},TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR),mem));
        };
        auto slice=[&](const Tensor& in,const Tensor& out) {
            return ttnn::prim::slice(in,Shape{0,start},Shape{64,start+64},Shape{1,1},mem,false,
                std::nullopt,std::nullopt,std::nullopt,std::nullopt,std::nullopt,out);
        };
        Json row{{"l1",local},{"start",start},{"physical",physical}};
        {
            std::vector<Tensor> ins,outs;
            auto make=[&] {
                ins.push_back(create_device_tensor(spec(256),&device));
                outs.push_back(create_device_tensor(spec(64),&device));
            };
#ifdef CONSTRUCT_FIRST
            auto observer=std::make_shared<ResourceCollector>(ResourceCollector::Limits{128,256,8,0});
            {
                ResourceConstructionScope collecting(observer);
                for (int generation=0;generation<2;++generation) {
                    make();
                    auto value=slice(ins.back(),outs.back());
                    check(value.buffer()==outs.back().buffer() && !value.is_allocated() && mock_bytes()==initial,
                          "slice construction allocated or changed output");
                }
            }
            check(observer->program_count()==2 && !observer->program(0).cache_hit &&
                  observer->program(1).cache_hit && cache.num_entries()==1,"pending cache miss/hit");
            const auto aligned=ins.front().buffer()->alignment();
            const auto offset=start*2/ aligned*aligned;
            for (unsigned gen=0;gen<2;++gen) {
                const auto pending=observer->program(gen);
                size_t src=0,dst=0;
                for (const auto& slot:pending.descriptor.typed_slots()) {
                    if (slot.resource_id==ins[gen].buffer()->unique_id()) {
                        check(slot.address_offset==offset,"reader displacement");
                        ++src;
                    } else if (slot.resource_id==outs[gen].buffer()->unique_id()) {
                        check(slot.address_offset==0,"writer displacement");
                        ++dst;
                    } else throw std::runtime_error("slot did not reference this generation");
                }
                check(src && src==dst,"untyped slice address");
            }
            row["offset"]=offset;
            for (auto& in:ins) in.device_storage().get_mesh_tensor().materialize();
            for (auto& out:outs) out.device_storage().get_mesh_tensor().materialize();
            cache.set_cache_misses_allowed(false);
#else
            make();
            make();
#endif
            check(ins[0].buffer()->address()!=ins[1].buffer()->address() &&
                  outs[0].buffer()->address()!=outs[1].buffer()->address(),"expected distinct generations");
            for (int gen=0;gen<2;++gen) {
                std::vector<bfloat16> words(64*256);
                if (physical) {
                    for (unsigned i=0;i<words.size();++i) words[i]=float(int((i*71+gen*43)%509)-254);
                    auto host=Tensor::from_vector(words,spec(256));
                    copy_to_device(host,ins[gen]);
                }
                auto actual=slice(ins[gen],outs[gen]);
                check(actual.buffer()==outs[gen].buffer() && actual.is_allocated(),"physical owner changed");
                if (physical) {
                    auto result=actual.to_vector<bfloat16>();
                    check(result.size()==64*64,"slice output length");
                    std::vector<uint16_t> bits;
                    for (unsigned i=0;i<result.size();++i) {
                        bits.push_back(std::bit_cast<uint16_t>(result[i]));
                        check(bits.back()==std::bit_cast<uint16_t>(words[i/64*256+start+i%64]),"slice bytes changed");
                    }
                    std::ofstream out("output-"+std::to_string(local)+"-"+std::to_string(start)+"-"+
                        std::to_string(gen)+".bf16",std::ios::binary);
                    out.write(reinterpret_cast<const char*>(bits.data()),bits.size()*sizeof(uint16_t));
                    out.close();
                    check(out.good(),"output write failed");
                }
            }
            check(cache.num_entries()==1,"changed slice cache contract");
            cache.set_cache_misses_allowed(true);
            cache.clear();
        }
        check(mock_bytes()==initial,"leaked SDK mock allocation");
        report<<row.dump()<<std::endl;
    }
}

// Same compiled grid, changing active cores in both directions. The first
// physical invocation must also be able to differ from the last pending one.
static void check_worker_transitions(distributed::MeshDevice& device, bool physical) {
    auto& cache=device.get_program_cache();
    const auto mem=ttnn::DRAM_MEMORY_CONFIG;
    const auto spec=[&](unsigned tiles) {
        return TensorSpec(Shape{32,32*tiles},TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),mem));
    };
    std::vector<Tensor> a,b,out;
    auto make=[&](unsigned tiles) {
        for (auto* tensors:{&a,&b,&out}) tensors->push_back(create_device_tensor(spec(tiles),&device));
    };
    auto add=[&](size_t i) {
        auto actual=ttnn::prim::binary_ng(a[i],b[i],ttnn::operations::binary_ng::BinaryOpType::ADD,
                                         DataType::BFLOAT16,mem,out[i]);
        check(actual.buffer()==out[i].buffer(),"binary output changed");
    };
    constexpr unsigned sizes[]={96,4,110};
#ifdef CONSTRUCT_FIRST
    auto observer=std::make_shared<ResourceCollector>(ResourceCollector::Limits{128,256,8,0});
    {
        ResourceConstructionScope collecting(observer);
        for (unsigned tiles:sizes) {
            make(tiles);
            add(a.size()-1);
            check(!out.back().is_allocated(),"unexpected tensor materialization");
        }
    }
    check(observer->program_count()==3 && cache.num_entries()==1,"binary cache split");
    for (unsigned i=0;i<3;++i) {
        auto current=observer->program(i);
        check(current.cache_hit==(i!=0) && current.canonical_key==observer->program(0).canonical_key &&
              current.compiled_resources.at("kernel_binary_owner")==observer->program(0).compiled_resources.at("kernel_binary_owner"),
              "binary cache identity lost");
        check(current.descriptor.typed_slots().size()==3*sizes[i],"wrong active worker bindings");
        for (auto* t:{&a[i],&b[i],&out[i]}) t->device_storage().get_mesh_tensor().materialize();
    }
    cache.set_cache_misses_allowed(false);
#else
    for (unsigned tiles:sizes) make(tiles);
#endif
    unsigned pass=0;
    for (unsigned i:{0u,1u,2u,1u,0u}) {
        const auto count=1024*sizes[i];
        std::vector<bfloat16> lhs(count),rhs(count);
        if (physical) {
            for (unsigned j=0;j<count;++j) {
                lhs[j]=float(int((j+pass*5)%97)-48);
                rhs[j]=float(int((j*7+pass)%101)-50);
            }
            auto x=Tensor::from_vector(lhs,spec(sizes[i]));
            auto y=Tensor::from_vector(rhs,spec(sizes[i]));
            copy_to_device(x,a[i]);
            copy_to_device(y,b[i]);
        }
        add(i);
        if (physical) {
            auto words=out[i].to_vector<bfloat16>();
            check(words.size()==count,"incomplete binary result");
            for (unsigned j=0;j<count;++j) {
                bfloat16 expected(float(lhs[j])+float(rhs[j]));
                check(std::bit_cast<uint16_t>(words[j])==std::bit_cast<uint16_t>(expected),"wrong rebound binary result");
            }
            std::ofstream file("grid-"+std::to_string(pass)+".bf16",std::ios::binary);
            file.write(reinterpret_cast<const char*>(words.data()),count*sizeof(bfloat16));
            file.close();
            check(file.good(),"grid output failed");
        }
        ++pass;
    }
    check(cache.num_entries()==1,"binary activation created additional programs");
    cache.set_cache_misses_allowed(true);
    cache.clear();
}

int main(int argc,char** argv) {
    check(argc==2,"expected a control mode");
    const bool physical=std::string(argv[1])=="--physical";
    if (physical) check(std::getenv("TT_VISIBLE_DEVICES") && std::getenv("TT_FINETUNE_PHYSICAL_CARD_INDEX"),
                        "physical lease missing");
    else {
        check(std::string(argv[1])=="--selectors","unknown mode");
        experimental::configure_mock_mode(tt::ARCH::BLACKHOLE);
    }
    auto device=distributed::MeshDevice::create_unit_mesh(0);
    std::ofstream file("cases.jsonl");
    try {
        check(bool(experimental::get_mock_allocator(*device))!=physical,"unexpected allocator");
        save_sdk_build_identity(*device);
        device->enable_program_cache();
        exercise(*device,physical,file);
        check_worker_transitions(*device,physical);
        device->disable_and_clear_program_cache();
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<std::endl;
        return device->close()?2:3;
    }
    file.close();
    check(file.good() && device->close(),"output or device close failed");
    std::cout<<"SLICE_CONTROL_CLOSED"<<std::endl;
}

// Run actual SDK factories and bind their original pending cache entry to
// engine-planned interleaved addresses. No allocations are hooked or faked.
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/operations/eltwise/binary_ng/device/binary_ng_device_operation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include "impl/allocator/allocator.hpp"
#include "distributed/mesh_trace.hpp"
#include "impl/program/dispatch.hpp"
#include "resource_collector.hpp"
#include "sdk_build_identity.hpp"
#include <bit>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <thread>
#include <chrono>

using namespace tt::tt_metal;
using namespace tt_finetune::physical_resources;
using Json = nlohmann::json;
using PlacementDevice = distributed::MeshDevice;
using Interval = AllocatorImpl::ApprovedInterval;
namespace fs=std::filesystem;

static void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

static Json domain(PlacementDevice& device, BufferType pool) {
    const auto& alloc=*device.allocator();
    const bool local=pool==BufferType::L1;
    auto stats=alloc.get_statistics(pool);
    check(!stats.total_allocated_bytes && stats.total_free_bytes==stats.largest_free_block_bytes &&
        stats.total_free_bytes==stats.total_allocatable_size_bytes,"requires empty interleaved domains");
    Json result{{"name",local?"l1":"dram"},{"buffer_type",static_cast<int>(pool)},
        {"memory_layout",static_cast<int>(TensorMemoryLayout::INTERLEAVED)},
        {"base_per_bank",alloc.get_base_allocator_addr(local?HalMemType::L1:HalMemType::DRAM)},
        {"capacity_per_bank",stats.total_allocatable_size_bytes},
        {"bank_count",alloc.get_num_banks(pool)},{"alignment",alloc.get_alignment(pool)},
        {"allocator_identity",reinterpret_cast<uintptr_t>(device.allocator_impl().get())}};
    if (local) {
        result["largest_free_per_bank"]=stats.largest_free_block_bytes;
        result["allocated_per_bank"]=stats.total_allocated_bytes;
    }
    return result;
}

static Json plan(const Json& request) {
    check(!fs::exists("BIND.json") && !fs::exists("COLLECT.json"),"stale plan files");
    std::ofstream temp("COLLECT.tmp");
    temp<<request.dump()<<'\n';
    temp.close();
    check(temp.good(),"cannot publish resource snapshot");
    fs::rename("COLLECT.tmp","COLLECT.json");
    auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(60);
    while (!fs::exists("BIND.json")) {
        check(!fs::exists("DECLINE") && std::chrono::steady_clock::now()<deadline,"placement declined or timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::ifstream in("BIND.json");
    auto result=Json::parse(in);
    check(result.at("scope")=="CONTROLLER_FENCED_INTERLEAVED_OWNERS" &&
          result.at("complete_training_program")==false, "unexpected plan scope");
    return result;
}

using Triple=std::array<Tensor,3>;
static TensorSpec spec(unsigned tiles,bool local) {
    return TensorSpec(Shape{32,32*tiles},TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),
        local?ttnn::L1_MEMORY_CONFIG:ttnn::DRAM_MEMORY_CONFIG));
}
static Triple make(PlacementDevice& device,unsigned tiles) {
    return {create_device_tensor(spec(tiles,false),&device),create_device_tensor(spec(tiles,false),&device),
        create_device_tensor(spec(tiles,true),&device)};
}
static std::shared_ptr<Buffer> root(const Tensor& t) { return t.mesh_tensor().mesh_buffer().get_backing_buffer()->shared_from_this(); }
static void submit(Triple& batch) {
    auto out=ttnn::prim::binary_ng(batch[0],batch[1],ttnn::operations::binary_ng::BinaryOpType::ADD,
                                  DataType::BFLOAT16,ttnn::L1_MEMORY_CONFIG,batch[2]);
    check(out.buffer()==batch[2].buffer(),"unexpected output owner");
}

constexpr unsigned tiles[]={96,4,110,4,96};
static Json encoded(PlacementDevice& device, const distributed::MeshTraceId& id) {
    const auto captured=device.get_mesh_trace(id);
    const auto req=distributed::MeshTrace::storage_requirements(*captured->desc,device);
    uint64_t serialized=0;
    for (const auto& row:captured->desc->ordered_trace_data) serialized+=row.data.size()*sizeof(uint32_t);
    check(req.buffer_type==BufferType::DRAM && req.bottom_up==false && serialized>64 &&
          req.requested_bytes==device.get_trace_buffers_size() && req.command_bytes>=serialized,
          "missing command bytes or unexpected storage mode");
    return {{"serialized",serialized},{"command_bytes",req.command_bytes},{"bytes",req.requested_bytes},
            {"page",req.page_size},{"per_bank",req.aligned_bytes_per_bank},{"alignment",req.alignment}};
}

static Json measure_mock(PlacementDevice& device) {
    check(experimental::get_mock_allocator(device),"cannot measure unplaced recording on hardware");
    program_dispatch::DispatchResourcePreparationScope require_actual_binary_metadata;
    Json commands=Json::array();
    for (auto n:tiles) {
        auto batch=make(device,n);
        submit(batch);
        distributed::Finish(device.mesh_command_queue());
        auto trace=device.begin_mesh_trace(0);
        submit(batch);
        device.end_mesh_trace(0,trace);
        commands.push_back(encoded(device,trace));
        device.release_mesh_trace(trace);
    }
    device.get_program_cache().clear();
    check(!device.get_trace_buffers_size(),"mock leaked trace");
    std::ofstream file("COMMANDS.json");
    file<<commands.dump(2)<<std::endl;
    check(file.good(),"mock command storage measurement write failed");
    return commands;
}

static void exercise(PlacementDevice& device,bool physical,std::ostream& report,bool recording) {
    auto& cache=device.get_program_cache();
    const auto& mesh=device.allocator_impl();
    const auto& child=device.get_device(0,0)->allocator_impl();
    check(mesh.get()!=child.get(),"expected distinct lockstep allocators");
    auto dram=domain(device,BufferType::DRAM);
    auto local=domain(device,BufferType::L1);
    auto observer=std::make_shared<ResourceCollector>(ResourceCollector::Limits{512,1024,32,0});
    std::vector<std::array<size_t,3>> owners;
    Json commands, encoded_commands=Json::array();
    if (recording) {
        if (physical) {
            std::ifstream file("../rebuilt-mock/COMMANDS.json");
            commands=Json::parse(file);
        } else commands=measure_mock(device);
        check(commands.is_array() && commands.size()==std::size(tiles),"missing command sizing");
    }
    std::vector<size_t> trace_ids;
    auto describe_command=[&](size_t i) {
        const auto& cmd=commands.at(i);
        return distributed::MeshBuffer::create_deferred(
            distributed::ReplicatedBufferConfig{.size=cmd.at("bytes").get<DeviceAddr>()},
            distributed::DeviceLocalBufferConfig{.page_size=cmd.at("page").get<DeviceAddr>(),
                .buffer_type=BufferType::DRAM,.bottom_up=false},&device);
    };
    {
        ResourceConstructionScope collecting(observer);
        for (auto count:tiles) {
            auto batch=make(device,count);
            owners.push_back({root(batch[0])->unique_id(),root(batch[1])->unique_id(),root(batch[2])->unique_id()});
            submit(batch);
            std::shared_ptr<distributed::MeshBuffer> description;
            if (recording) {
                description=describe_command(owners.size()-1);
                trace_ids.push_back(description->get_backing_buffer()->unique_id());
            }
            observer->boundary("completion/"+std::to_string(owners.size()-1));
        }
    }
    check(cache.num_entries()==1 && observer->program_count()==owners.size(),"unexpected cache entry count");
    check(domain(device,BufferType::DRAM)==dram && domain(device,BufferType::L1)==local,"preflight consumed storage");
    auto contract=plan({{"dram",dram},{"l1",local},{"graph",observer->snapshot()}});
    check(contract.at("epochs")==owners.size() && contract.at("cached_generations").size()==1,"missing cache contract");
    // Recreate fresh, still unallocated input handles. Map live physical owner
    // generations from the dry pass, checking every page and pool at binding.
    auto handles=std::make_shared<ResourceCollector>(ResourceCollector::Limits{512,1024,32,0});
    std::vector<std::optional<Triple>> batches;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> traces;
    std::map<size_t,std::weak_ptr<Buffer>> generations;
    {
        ResourceConstructionScope collecting(handles);
        for (size_t i=0;i<owners.size();++i) {
            batches.emplace_back(make(device,tiles[i]));
            for (unsigned j=0;j<3;++j)
                check(generations.emplace(owners[i][j],root(batches.back()->at(j))).second,"duplicate root");
            if (recording) {
                traces.push_back(describe_command(i));
                check(generations.emplace(trace_ids.at(i),
                    traces.back()->get_backing_buffer()->shared_from_this()).second,"duplicate command owner");
            }
        }
    }
    for (const auto& v:contract.at("cached_generations")) {
        auto id=v.get<size_t>();
        check(generations.emplace(id,observer->resource_buffer(id)).second,"duplicate kernel owner");
    }
    std::map<size_t,uint64_t> addresses;
    std::vector<Interval> rows;
    for (const auto& entry:contract.at("bindings")) {
        auto key=entry.at("generation").get<size_t>();
        auto actual=generations.at(key).lock();
        check(actual && actual->is_deferred(),"preallocated or missing generation");
        rows.push_back({actual->unique_id(),static_cast<BufferType>(entry.at("pool").get<int>()),
            entry.at("address"),entry.at("bytes"),entry.at("page_bytes"),entry.at("bytes_per_bank"),
            entry.at("alignment"),entry.at("bottom_up"),entry.at("birth"),entry.at("death")});
        const auto& row=rows.back();
        check(actual->size()==row.bytes && actual->page_size()==row.page_bytes && actual->alignment()==row.alignment &&
              actual->aligned_size_per_bank()==row.bytes_per_bank && actual->buffer_type()==row.pool &&
              actual->bottom_up()==row.bottom_up && addresses.emplace(key,row.address).second,"rebind contract");
    }
    check(addresses.size()==generations.size(),"incomplete generation mapping");
    const DeviceAddr floor=contract.at("static_l1_end");
    if (!physical) {
        auto corrupted=rows;
        corrupted.push_back(rows.front());
        corrupted.back().generation=SIZE_MAX;
        bool rejected=false;
        try { mesh->begin_placement(corrupted,floor); } catch (const std::exception&) { rejected=true; }
        check(rejected,"overlapping physical owner admitted");
        mesh->begin_placement({},floor);
        rejected=false;
        try { auto unexpected=create_device_tensor(spec(1,false),&device); } catch(const std::exception&) { rejected=true; }
        check(rejected,"unplanned allocation admitted");
        rejected=false;
        try { (void)mesh->finish_placement(); } catch(const std::exception&) { rejected=true; }
        check(rejected,"unplanned allocation did not invalidate admission");
    }
    mesh->begin_placement(rows,floor);
    std::optional<distributed::MeshTraceId> id;
    size_t compared=0;
    try {
        child->begin_placement({},child->get_base_allocator_addr(HalMemType::L1));
        cache.set_cache_misses_allowed(false);
        for (size_t i=0;i<owners.size();++i) {
            auto& batch=*batches[i];
            for (auto& t:batch) t.device_storage().get_mesh_tensor().materialize();
            std::vector<bfloat16> a(1024*tiles[i]),b(a.size());
            if (physical) {
                for (size_t j=0;j<a.size();++j) {
                    a[j]=static_cast<float>(int((j*3+i*5)%73)-36);
                    b[j]=static_cast<float>(int((j*11+i)%29)-14);
                }
                auto first=Tensor::from_vector(a,spec(tiles[i],false));
                auto second=Tensor::from_vector(b,spec(tiles[i],false));
                copy_to_device(first,batch[0]);
                copy_to_device(second,batch[1]);
            }
            submit(batch);
            if (recording) {
                distributed::Finish(device.mesh_command_queue());
                id=device.begin_mesh_trace(0);
                device.get_mesh_trace(*id)->mesh_buffer=std::move(traces.at(i));
                submit(batch);
                device.end_mesh_trace(0,*id);
                const auto actual=encoded(device,*id);
                encoded_commands.push_back(actual);
                std::ofstream("ENCODED.jsonl",std::ios::app)<<actual.dump()<<std::endl;
                for (const char* field:{"bytes","page","per_bank","alignment"})
                    check(actual.at(field)==commands.at(i).at(field),"encoded command storage changed");
                if (physical) {
                    // Change input values after recording. A stale preparation
                    // output cannot satisfy the bitwise replay comparison.
                    for (auto& value:a) value=-float(value)+1.f;
                    auto updated=Tensor::from_vector(a,spec(tiles[i],false));
                    copy_to_device(updated,batch[0]);
                    device.replay_mesh_trace(0,*id,true);
                }
            }
            for (const auto& entry:contract.at("bindings")) {
                if (entry.at("birth")<=i && i<entry.at("death")) {
                    auto id=entry.at("generation").get<size_t>();
                    const auto live=generations.at(id).lock();
                    check(live && live->is_allocated() && live->address()==addresses.at(id),"planned address mismatch");
                }
            }
            if (physical) {
                auto words=batch[2].to_vector<bfloat16>();
                check(words.size()==a.size(),"readback size mismatch");
                for (size_t j=0;j<words.size();++j) {
                    bfloat16 expected(float(a[j])+float(b[j]));
                    check(std::bit_cast<uint16_t>(words[j])==std::bit_cast<uint16_t>(expected),"bound tensor content mismatch");
                    ++compared;
                }
            }
            distributed::Finish(device.mesh_command_queue());
            mesh->advance_placement_after_completion(i+1);
            if (id) {
                device.release_mesh_trace(*id);
                id.reset();
                check(!device.get_trace_buffers_size(),"trace did not retire");
            }
            batches[i].reset();
        }
    } catch (...) {
        // Keep every live buffer until outstanding work is drained. Reject the
        // entire plan even if cleanup can successfully restore both domains.
        distributed::Finish(device.mesh_command_queue());
        if (id) device.release_mesh_trace(*id);
        batches.clear();
        traces.clear();
        cache.set_cache_misses_allowed(true);
        cache.clear();
        for (auto* alloc:{child.get(),mesh.get()}) {
            try { (void)alloc->finish_placement(); }
            catch (const std::exception& e) { std::cerr<<e.what()<<std::endl; }
        }
        throw;
    }
    cache.set_cache_misses_allowed(true);
    cache.clear();
    auto sub=child->finish_placement();
    auto actual=mesh->finish_placement();
    check(!sub.allocated && !sub.unexpected && !actual.unexpected && actual.allocated==rows.size() &&
          actual.retired==actual.allocated && actual.peak_per_bank[0]==contract.at("per_bank").at("dram").at("peak") &&
          actual.peak_per_bank[1]==contract.at("per_bank").at("l1").at("peak"),"measured allocator totals differ");
    check(domain(device,BufferType::DRAM)==dram && domain(device,BufferType::L1)==local,"allocator not restored");
    report<<Json{{"allocated",actual.allocated},{"retired",actual.retired},{"unexpected",actual.unexpected},
        {"words_compared",compared},{"peak_per_bank",actual.peak_per_bank},{"epochs",owners.size()},
        {"physical",physical},{"training_updates",0},{"commands",encoded_commands}}.dump()<<std::endl;
}

int main(int argc,char** argv) {
    check(argc==2,"expected a control mode");
    const bool physical=std::string(argv[1])=="--physical";
    if (physical) check(std::getenv("TT_VISIBLE_DEVICES") && std::getenv("TT_FINETUNE_PHYSICAL_CARD_INDEX"),
                        "physical lease missing");
    else {
        check(std::string(argv[1])=="--selectors","unknown mode");
        setenv("TT_METAL_TESTING_CAPTURE_MOCK_WRITES","1",1);
        experimental::configure_mock_mode(tt::ARCH::BLACKHOLE);
    }
    auto device=distributed::MeshDevice::create_unit_mesh(0,DEFAULT_L1_SMALL_SIZE,0);
    std::ofstream file("cases.jsonl");
    try {
        check(bool(experimental::get_mock_allocator(*device))!=physical,"unexpected allocator");
        save_sdk_build_identity(*device);
        device->enable_program_cache();
        exercise(*device,physical,file,true);
        device->disable_and_clear_program_cache();
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<std::endl;
        return device->close()?2:3;
    }
    file.close();
    check(file.good() && device->close(),"output or device close failed");
    std::cout<<"PLACEMENT_CONTROL_CLOSED"<<std::endl;
}

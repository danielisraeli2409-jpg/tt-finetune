// The replay controller still owns synchronization, cache state and command
// construction. This control binds SDK storage and verifies workspace receipts.
#pragma once
#include <tt-metalium/mesh_device.hpp>
#include "impl/allocator/allocator.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>

extern "C" const char* tt_owned_phase_workspace_L1_summary();

namespace tt_finetune::controller_placement {
namespace m=tt::tt_metal;
using Json=nlohmann::json;
using Allocator=m::AllocatorImpl;
using Mesh=m::distributed::MeshDevice;

inline void require(bool ok,const char* error) {
    if (!ok) throw std::runtime_error(error);
}
inline Json domains(Mesh& mesh) {
    Json result;
    const auto& allocator=*mesh.allocator();
    for (auto pool:{m::BufferType::DRAM,m::BufferType::L1}) {
        auto stats=allocator.get_statistics(pool);
        require(!stats.total_allocated_bytes && stats.total_free_bytes==stats.largest_free_block_bytes &&
                stats.total_free_bytes==stats.total_allocatable_size_bytes,"Occupied initial lockstep domain");
        bool l1=pool==m::BufferType::L1;
        result[l1?"l1":"dram"]={{"base",allocator.get_base_allocator_addr(l1?m::HalMemType::L1:m::HalMemType::DRAM)},
            {"capacity",stats.total_allocatable_size_bytes},{"banks",allocator.get_num_banks(pool)},
            {"alignment",allocator.get_alignment(pool)}};
    }
    const auto grid=mesh.compute_with_storage_grid_size();
    result["grid"]={grid.x,grid.y};
    return result;
}

class Guard {
    Allocator* owner=nullptr;
    Allocator* child=nullptr;
    std::string file;
    Json plan;
    bool proposal=false;
    size_t metadata_index=0;
    Json result;
    static Json report(const Allocator::PlacementReport& row) {
        return {{"allocated",row.allocated},{"retired",row.retired},{"unexpected",row.unexpected},
                {"remaining_at_close",row.live_until_close},{"peak_per_bank",row.peak_per_bank}};
    }
public:
    Guard(const Guard&)=delete;
    Guard()=default;
    void begin(Mesh& mesh,const char* word_path,bool collect) {
        file=std::string(word_path)+".placement.json";
        require(!std::filesystem::exists(file),"Refuse to overwrite physical placement report");
        result["domains"]=domains(mesh);
        if(collect) {
            std::ifstream proposed(std::string(word_path)+".proposal.json");
            if(proposed){
                proposed>>plan;
                require(plan.at("contract")=="MOCK_WORKSPACE_REBIND_V1" &&
                        plan.at("domains")==result.at("domains") && !plan.at("physical_admission").get<bool>(),
                        "Wrong unapproved address domain");
                proposal=true;
            }
            return;
        }
        std::ifstream stream(std::string(word_path)+".approved.json");
        require(bool(stream),"Missing approved resource plan");
        stream>>plan;
        require(plan.at("contract")=="INTERLEAVED_RECORDING_PLACEMENT_V1" &&
                plan.at("domains")==result.at("domains"),"Recording domain mismatch");
        std::vector<Allocator::ApprovedInterval> rows;
        for (const auto& e:plan.at("roots")) {
            rows.push_back({rows.size()+1,static_cast<m::BufferType>(e.at("pool").get<int>()),
                e.at("address"),e.at("bytes"),e.at("page"),e.at("per_bank"),
                e.at("alignment"),e.at("bottom_up"),rows.size(),e.at("death")});
        }
        require(!rows.empty(),"Cannot bind an empty storage plan");
        auto* a=mesh.allocator_impl().get();
        auto* c=mesh.get_device(0,0)->allocator_impl().get();
        require(a!=c,"Overlapping allocator identities");
        a->begin_placement(rows,plan.at("l1_floor"),true);
        owner=a;
        c->begin_placement({},c->get_base_allocator_addr(m::HalMemType::L1),true);
        child=c;
    }
    void install_workspace(bool existing,void(*set_offsets)(const char*)) {
        if(!owner && !proposal) return;
        require(metadata_index==plan.at("metadata").size(),"Missing metadata generation");
        if(existing) {
            require(!proposal,"Two authorities for workspace offsets");
            return;
        }
        set_offsets(plan.at("workspace").dump().c_str());
    }
    bool install_metadata(bool existing,void(*set_offsets)(const char*)) {
        if(!owner && !proposal) return false;
        const auto& phase=plan.at("metadata").at(metadata_index);
        if(existing) {
            require(!proposal,"Two authorities for metadata offsets");
            return false;
        }
        set_offsets(phase.at("workspace").dump().c_str());
        return true;
    }
    void check_metadata(const Json& actual){
        if(!owner && !proposal) return;
        const auto& phase=plan.at("metadata").at(metadata_index++);
        require(actual.at("fixed_offset_matched_requests")==phase.at("workspace").at("requests").size()
             && actual.at("SDK_allocations_routed")==actual.at("SDK_logical_retirements"),
              "Metadata workspace retained a generation or missed its plan");
        if(owner) require(actual.at("allocation_receipts")==phase.at("receipts")
                       && actual.at("physical_segments_base_and_per_bank_bytes")==phase.at("segments"),
                          "Metadata lifetime or physical root changed");
    }
    void seal(const Json& summary,const Json& commands) {
        if(!owner) return;
        const auto& expected=plan.at("workspace");
        require(summary.at("fixed_offset_matched_requests")==expected.at("requests").size() &&
                summary.at("allocation_receipts")==plan.at("receipts") &&
                summary.at("physical_segments_base_and_per_bank_bytes")==plan.at("segments") &&
                commands==plan.at("commands"), "Recording workspace ownership, lifetimes or command size changed");
        const auto l1=Json::parse(tt_owned_phase_workspace_L1_summary());
        if (l1.at("enabled").get<bool>()) {
            require(plan.at("private_l1").at("journal")==l1, "Private L1 lifetime or root changed");
        } else {
            require(!plan.contains("private_l1") || plan.at("private_l1").is_null(),
                    "Missing approved private L1 workspace");
        }
        auto root=owner->seal_recorded_placement();
        auto sub=child->seal_recorded_placement();
        require(!sub.allocated && !sub.unexpected && !root.unexpected &&
                root.peak_per_bank==plan.at("peak_per_bank").get<std::array<uint64_t,2>>(),
                "Unexpected child allocation or SDK peak");
        result["sealed"]=report(root);
        result["workspace_requests"]=expected.at("requests").size();
        result["commands"]=commands;
    }
    void finish() {
        if(owner) {
            result["child"]=report(child->finish_drained_placement());
            child=nullptr;
            result["before_close"]=report(owner->finish_drained_placement());
            owner=nullptr;
        }
        std::ofstream out(file);
        out<<result.dump(2)<<std::endl;
        require(out.good(),"Placement report write failed");
    }
    ~Guard() {
        if(child) child->abandon_failed_placement();
        if(owner) owner->abandon_failed_placement();
    }
};
}

// Actual factory descriptors staged without retaining original Tensor storage.
// SDK mock only; no training execution or physical device is opened.
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>
#include <ttnn/operations/eltwise/unary/device/unary_device_operation.hpp>
#include <nlohmann/json.hpp>
#include <array>
#include <algorithm>
#include <iostream>
#include <optional>
#include <stdexcept>

using namespace tt::tt_metal;
namespace mock = tt::tt_metal::experimental;
namespace {
size_t checks = 0;
void check(bool value, const char* reason) { ++checks; if (!value) throw std::runtime_error(reason); }
template<class F> void rejects(F&& f, const char* reason) {
    bool failed = false;
    try { f(); } catch (const std::exception&) { failed = true; }
    check(failed,reason);
}
using Pending = PendingProgramDescriptor;
using Unary = ttnn::operations::unary::UnaryDeviceOperation;

Pending::KnownBuffer known(const Tensor& tensor) {
    return {tensor.buffer()->weak_from_this(), tensor.mesh_tensor().mesh_buffer().get_backing_buffer()->weak_from_this()};
}
std::array<size_t,4> ids(const Tensor& input, const Tensor& output) {
    return {input.buffer()->unique_id(),input.mesh_tensor().mesh_buffer().get_backing_buffer()->unique_id(),
            output.buffer()->unique_id(),output.mesh_tensor().mesh_buffer().get_backing_buffer()->unique_id()};
}
std::vector<Pending::Binding> mapping(
    const Pending& pending,const std::array<size_t,4>& original,const Tensor& input,const Tensor& output) {
    auto in_owner=input.mesh_tensor().mesh_buffer().get_backing_buffer()->shared_from_this();
    auto out_owner=output.mesh_tensor().mesh_buffer().get_backing_buffer()->shared_from_this();
    const std::array<std::shared_ptr<Buffer>,4> buffers{input.buffer()->shared_from_this(),in_owner,
                                                   output.buffer()->shared_from_this(),out_owner};
    std::vector<Pending::Binding> result;
    for(const auto& resource:pending.resources()) {
        const auto found=std::find(original.begin(),original.end(),resource.resource_id);
        check(found!=original.end(),"factory snapshot introduced an unknown resource");
        const size_t index=found-original.begin();
        auto owner=index<2?in_owner:out_owner;
        result.push_back({resource.resource_id,buffers[index],buffers[index]->unique_id(),owner,owner->unique_id()});
    }
    return result;
}

void compare(const ProgramDescriptor& a,const ProgramDescriptor& b) {
    check(a.kernels.size()==b.kernels.size() && a.cbs.size()==b.cbs.size() &&
          a.semaphores.size()==b.semaphores.size() && a.custom_program_hash==b.custom_program_hash,
          "descriptor composition changed");
    for(size_t k=0;k<a.kernels.size();++k) {
        const auto& x=a.kernels[k]; const auto& y=b.kernels[k];
        check(x.kernel_source==y.kernel_source && x.source_type==y.source_type && x.core_ranges==y.core_ranges &&
              x.compile_time_args==y.compile_time_args && x.named_compile_time_args==y.named_compile_time_args &&
              x.defines==y.defines && x.opt_level==y.opt_level && x.compiler_include_paths==y.compiler_include_paths,
              "numerical compiler inputs changed");
        check(x.runtime_args==y.runtime_args && x.common_runtime_args==y.common_runtime_args,
              "typed binding changed scalar words or runtime argument order");
        check(x.config.index()==y.config.index(),"kernel configuration kind changed");
        if(auto* c=std::get_if<ComputeConfigDescriptor>(&x.config)) {
            const auto& d=std::get<ComputeConfigDescriptor>(y.config);
            check(c->math_fidelity==d.math_fidelity && c->fp32_dest_acc_en==d.fp32_dest_acc_en &&
                  c->dst_full_sync_en==d.dst_full_sync_en && c->unpack_to_dest_mode==d.unpack_to_dest_mode &&
                  c->bfp8_pack_precise==d.bfp8_pack_precise && c->math_approx_mode==d.math_approx_mode,
                  "compute arithmetic contract changed");
        } else if(auto* c=std::get_if<DataMovementConfigDescriptor>(&x.config)) {
            const auto& d=std::get<DataMovementConfigDescriptor>(y.config);
            check(c->processor==d.processor && c->noc==d.noc && c->noc_mode==d.noc_mode,"NoC contract changed");
        }
    }
    for(size_t i=0;i<a.cbs.size();++i) {
        const auto& x=a.cbs[i];const auto& y=b.cbs[i];
        check(x.total_size==y.total_size && x.core_ranges==y.core_ranges && x.address_offset==y.address_offset &&
              x.buffer==y.buffer && x.tensor==y.tensor && x.global_circular_buffer==y.global_circular_buffer,
              "CB ownership or extent changed");
        auto formats=[&](const auto& p,const auto& q) {
            check(p.size()==q.size(),"CB format count changed");
            for(size_t j=0;j<p.size();++j) check(p[j].buffer_index==q[j].buffer_index &&
                p[j].data_format==q[j].data_format && p[j].page_size==q[j].page_size &&
                p[j].tile==q[j].tile && p[j].face_geometry==q[j].face_geometry,"CB layout changed");
        };
        formats(x.format_descriptors,y.format_descriptors);formats(x.remote_format_descriptors,y.remote_format_descriptors);
    }
    for(size_t i=0;i<a.semaphores.size();++i) {
        const auto& x=a.semaphores[i];const auto& y=b.semaphores[i];
        check(x.id==y.id && x.core_type==y.core_type && x.core_ranges==y.core_ranges &&
              x.initial_value==y.initial_value,"semaphore contract changed");
    }
}
} // namespace

int main() {
    mock::configure_mock_mode(tt::ARCH::BLACKHOLE);
    auto device=distributed::MeshDevice::create_unit_mesh(0);
    check(mock::get_mock_allocator(*device),"SDK mock is required");
    const auto initial=mock::extract_mock_allocator_state(*device).total_allocated_size();
    const TensorSpec spec(Shape{3,129,97},
        TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG));
    Unary::operation_attributes_t attrs{
        .op_chain={ttnn::operations::unary::EltwiseUnaryWithParam(ttnn::operations::unary::UnaryOpType::SILU)},
        .output_dtype=DataType::BFLOAT16,.memory_config=ttnn::DRAM_MEMORY_CONFIG,
        .worker_grid=CoreRangeSet({CoreRange({0,0},{1,1})})};
    std::optional<Pending> pending;
    std::array<size_t,4> original{};
    std::weak_ptr<Buffer> retired_input,retired_owner;
    std::string numerical_source;
    {
        auto input=describe_device_tensor(spec,device.get());auto output=describe_device_tensor(spec,device.get());
        original=ids(input,output);retired_input=input.buffer()->weak_from_this();
        retired_owner=input.mesh_tensor().mesh_buffer().get_backing_buffer()->weak_from_this();
        auto descriptor=Unary::ProgramFactory::create_descriptor(attrs,Unary::tensor_args_t{.input=input},output);
        numerical_source=descriptor.kernels.front().kernel_source;
        const std::array<Pending::KnownBuffer,2> allowed{known(input),known(output)};
        rejects([&]{Pending::capture(descriptor,{});},"snapshot admitted unknown resources");
        pending=Pending::capture(descriptor,allowed);
        check(pending->resources().size()==4 && !pending->typed_slots().empty(),"factory resource/slot closure incomplete");
    }
    check(retired_input.expired() && retired_owner.expired(),"pending snapshot retained original Tensor storage");
    check(mock::extract_mock_allocator_state(*device).total_allocated_size()==initial,"snapshot allocated storage");
    {
        auto input=describe_device_tensor(spec,device.get());auto output=describe_device_tensor(spec,device.get());
        auto bindings=mapping(*pending,original,input,output);
        rejects([&]{pending->with_bound_descriptor(bindings,[](const auto&){});},"unplaced storage became a Program");
        const std::array<Pending::KnownBuffer,2> allowed{known(input),known(output)};
        pending->with_rebound_descriptor(bindings,[&](ProgramDescriptor& descriptor) {
            check(descriptor.has_deferred_buffers(),"resource-phase rebind fabricated physical addresses");
            auto next=Pending::capture(descriptor,allowed);
            check(next.resources().size()==pending->resources().size(),"resource-phase recapture changed resource closure");
            rejects([&]{Program invalid(descriptor);},"normal Program guard accepted deferred storage");
        });
    }
    {
        auto input=create_device_tensor(spec,device.get());auto output=create_device_tensor(spec,device.get());
        auto bindings=mapping(*pending,original,input,output);
        auto ordinary=Unary::ProgramFactory::create_descriptor(attrs,Unary::tensor_args_t{.input=input},output);
        pending->with_bound_descriptor(bindings,[&](const ProgramDescriptor& descriptor) {
            compare(descriptor,ordinary);
            Program restored(descriptor),reference(ordinary);
            for(uint32_t k=0;k<ordinary.kernels.size();++k) for(const auto& [core,values]:ordinary.kernels[k].runtime_args) {
                auto& a=GetRuntimeArgs(restored,k,core);auto& b=GetRuntimeArgs(reference,k,core);
                check(a.size()==b.size(),"original Program runtime layout changed");
                for(size_t i=0;i<values.size();++i) check(a[i]==b[i],"original Program runtime bytes differ");
            }
        });
        auto bad=bindings;bad.front().expected_generation++;
        rejects([&]{pending->with_bound_descriptor(bad,[](const auto&){});},"stale generation was accepted");
        bad=bindings;bad.front().buffer.reset();
        rejects([&]{pending->with_bound_descriptor(bad,[](const auto&){});},"expired binding was dereferenced");
        bad=bindings;bad.back().resource_id=bad.front().resource_id;
        rejects([&]{pending->with_bound_descriptor(bad,[](const auto&){});},"duplicate mapping was accepted");
        auto wrong=create_device_tensor(TensorSpec(Shape{3,161,97},
            TensorLayout(DataType::BFLOAT16,PageConfig(Layout::TILE),ttnn::DRAM_MEMORY_CONFIG)),device.get());
        auto changed=mapping(*pending,original,wrong,output);
        rejects([&]{pending->with_bound_descriptor(changed,[](const auto&){});},"incompatible physical geometry was accepted");
        auto collapsed=mapping(*pending,original,input,input);
        rejects([&]{pending->with_bound_descriptor(collapsed,[](const auto&){});},"independent generations collapsed silently");
    }
    {
        std::optional<Pending> alias;
        std::weak_ptr<Buffer> old_root,old_view;
        size_t source_root=0,source_view=0;
        {
            auto root=Buffer::create_deferred(device.get(),8192,2048,BufferType::DRAM);
            auto view=root->view(BufferRegion{2048,4096});
            old_root=root;old_view=view;source_root=root->unique_id();source_view=view->unique_id();
            ProgramDescriptor descriptor;
            KernelDescriptor kernel;
            kernel.kernel_source=numerical_source;
            kernel.core_ranges=CoreRangeSet({CoreRange({0,0},{0,0})});
            kernel.emplace_runtime_args({0,0},{root.get(),view.get(),uint32_t{0xffffffff},uint32_t{7}});
            kernel.emplace_common_runtime_args({view.get(),uint32_t{13}});
            descriptor.kernels.push_back(std::move(kernel));
            descriptor.semaphores.push_back(SemaphoreDescriptor{.id=0,.core_ranges=descriptor.kernels[0].core_ranges,.initial_value=42});
            const std::array<Pending::KnownBuffer,2> allowed{{{root,root},{view,root}}};
            alias=Pending::capture(descriptor,allowed);
        }
        check(old_root.expired() && old_view.expired(),"alias snapshot retained the original storage root");
        auto root=Buffer::create(device.get(),8192,2048,BufferType::DRAM);
        auto view=root->view(BufferRegion{2048,4096});
        std::vector<Pending::Binding> bindings;
        for(const auto& resource:alias->resources()) {
            auto current=resource.resource_id==source_root?root:view;
            check(resource.resource_id==source_root || resource.resource_id==source_view,"unknown alias resource");
            bindings.push_back({resource.resource_id,current,current->unique_id(),root,root->unique_id()});
        }
        alias->with_bound_descriptor(bindings,[&](const ProgramDescriptor& descriptor) {
            const auto& values=descriptor.kernels[0].runtime_args[0].second;
            check(values[0]==root->address() && values[1]==view->address() && values[2]==0xffffffff && values[3]==7 &&
                  descriptor.kernels[0].common_runtime_args[1]==13,"alias rebind changed scalar words");
            check(descriptor.semaphores[0].initial_value==42,"alias rebind changed semaphore initialization");
        });
        auto wrong=view->root_buffer()->view(BufferRegion{4096,4096});
        for(auto& binding:bindings) if(binding.resource_id==source_view) {
            binding.buffer=wrong;binding.expected_generation=wrong->unique_id();
        }
        rejects([&]{alias->with_bound_descriptor(bindings,[](const auto&){});},"changed alias root extent was accepted");
    }
    check(retired_input.expired() && retired_owner.expired(),"binding revived retired original owners");
    check(mock::extract_mock_allocator_state(*device).total_allocated_size()==initial,"pending binding leaked storage");
    device->close();
    std::cout<<nlohmann::json{{"status","PASS"},{"checks",checks},{"physical_devices_opened",0},
        {"training_updates",0},{"scope","PENDING_FACTORY_DESCRIPTOR_RETIREMENT_AND_BINDING;NOT_COMPLETE_RECORDING"}}.dump()<<'\n';
}

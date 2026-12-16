// Experimental prelaunch region dispatcher. No HOST execution after ready launch.
#include "pointwise_output_bridge_v2_5305.cpp"
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <map>
#include <set>
extern "C" bool tt_owned_phase_distinct_symbolic_owners(tt::tt_metal::Buffer*,tt::tt_metal::Buffer*);
extern "C" uint64_t tt_owned_phase_source_allocation_generation(tt::tt_metal::Buffer*);
extern "C" uint64_t tt_owned_phase_source_allocation_cursor();

extern "C" const char* tt_native_release_sdk_ownership() {
  static thread_local std::string error;
  try {
    tt::tt_metal::detail::ReleaseOwnership();
    return nullptr;
  } catch (const std::exception& failure) {
    error = failure.what();
  } catch (...) {
    error = "Unknown SDK ownership release failure";
  }
  return error.c_str();
}

namespace literal_region {
struct Recipe {
  Json plan, operations=Json::array(), owner_tokens=Json::array();
  std::set<uint64_t> binaries, observed_binaries;
  uint64_t calls=0;
};
std::map<uint64_t,Recipe> recipes;
std::map<uint64_t,uint64_t> owner_by_binary;

Json observed_recipe(uint64_t primary, const Recipe& entry) {
  return Json{{"status","EXPERIMENTAL_LITERAL_REGION_DISPATCH_OBSERVED"},{"configured",true},
    {"target_binary",primary},{"target_binaries",entry.binaries},{"observed_binaries",entry.observed_binaries},
    {"calls",entry.calls},{"operations",entry.operations},{"owner_tokens",entry.owner_tokens},
    {"no_HOST_reads_or_Finish_in_dispatcher",true},
    {"construction_only_execution_guard_is_inherited",true}};
}
using RuntimeTensor=tt::runtime::Tensor;
using Buffer=tt::tt_metal::Buffer;
::ttnn::Tensor& native(RuntimeTensor t){return tt::runtime::ttnn::utils::getTTNNTensorFromRuntimeTensor(t);}
Buffer* device_buffer(RuntimeTensor t){
  auto& n=native(t);
  return n.storage_type()==::ttnn::StorageType::DEVICE?n.buffer():nullptr;
}
void protect(Buffer* target,RuntimeTensor other){
  auto*b=device_buffer(other);if(!b)return;
  need(b!=target,"explicit output aliases another live buffer object");
  if(b->buffer_type()!=tt::tt_metal::BufferType::DRAM)return;
  need(b->device()==target->device(),"mixed device in literal region");
  const uint64_t lo=target->address(),n=target->aligned_size_per_bank();
  const uint64_t other_lo=b->address(),other_n=b->aligned_size_per_bank();
  if(lo<other_lo+other_n && other_lo<lo+n)
    need(tt_owned_phase_distinct_symbolic_owners(target,b),"explicit output overlaps another live bank allocation");
}
}

extern "C" int tt_literal_regions_configure(const char* path,uint64_t binary_id){
  try{
    using namespace literal_region;
    need(host_abi_passed,"literal region configuration must follow HOST ABI gate");
    need(device_fds().empty(),"configure literal region before opening hardware");
    std::ifstream f(path);need(bool(f),"literal region recipe missing");
    Recipe entry;f>>entry.plan;
    const auto& recipe=entry.plan;
    need(recipe.at("schema")=="experimental_pointwise_output_with_owned_view_tokens_v4","literal region schema");
    need(recipe.at("all_original_operation_indices_exactly_once").get<bool>() &&
         recipe.at("original_arithmetic_operand_order_and_reduction_nodes_UNCHANGED").get<bool>(),"unproved operation recipe");
    entry.binaries.insert(binary_id);
    if(recipe.contains("runtime_target_binary_ids")){
      const auto& ids=recipe.at("runtime_target_binary_ids");
      need(ids.is_array()&&!ids.empty(),"literal region target list");
      entry.binaries.clear();
      for(const auto& id:ids){
        need(id.is_number_unsigned(),"literal region target identity");
        need(entry.binaries.insert(id.get<uint64_t>()).second,"duplicate literal region target");
      }
      need(entry.binaries.count(binary_id)==1,"literal region primary target missing");
    }
    for(uint64_t id:entry.binaries)
      need(!owner_by_binary.count(id),"literal region target already owns a recipe");
    for(uint64_t id:entry.binaries)owner_by_binary.emplace(id,binary_id);
    recipes.emplace(binary_id,std::move(entry));return 0;
  }catch(const std::exception&e){report=Json{{"status","LITERAL_CONFIG_FAILED"},{"error",e.what()}}.dump();return 1;}
}
extern "C" const char* tt_literal_regions_report(){
  using namespace literal_region;
  if(recipes.size()==1){
    const auto& [id,entry]=*recipes.begin();
    report=observed_recipe(id,entry).dump();
  }else{
    Json results=Json::array();
    for(const auto& [id,entry]:recipes)results.push_back(observed_recipe(id,entry));
    report=Json{{"configured",!recipes.empty()},{"recipe_results",std::move(results)}}.dump();
  }
  return report.c_str();
}

std::vector<tt::runtime::Tensor> tt_literal_region_submit(
    tt::runtime::Device device,tt::runtime::Binary& binary,uint32_t program,
    std::vector<tt::runtime::Tensor>& inputs,uint64_t binary_id,bool owned_capture){
  using namespace literal_region;using namespace tt::runtime;
  auto assigned=owner_by_binary.find(binary_id);
  if(assigned==owner_by_binary.end())return submit(device,binary,program,inputs);
  auto& entry=recipes.at(assigned->second);
  const auto& recipe=entry.plan;
  need(program==0,"literal region dispatch configuration/index mismatch");
  need(inputs.size()==recipe.at("inputs").size(),"literal region root input count");
  entry.observed_binaries.insert(binary_id);
  const uint64_t call=++entry.calls,allocation_start=owned_capture?tt_owned_phase_source_allocation_cursor():0;
  // Owning tokens precede views: exception cleanup destroys views first.
  std::map<uint32_t,RuntimeTensor> held_owners;
  std::map<uint32_t,Json> owner_specs;
  for(const auto& spec:recipe.at("owner_tokens"))owner_specs.emplace(spec.at("owner_root").get<uint32_t>(),spec);
  std::map<uint32_t,RuntimeTensor> values;
  auto preserve_owner=[&](uint32_t id,const RuntimeTensor& value){
   if(!owner_specs.count(id)||held_owners.count(id))return;
   auto& n=native(value);auto* backing=n.mesh_buffer().get_backing_buffer();
   need(backing,"planned owner token does not own its physical allocation");
   need(!owned_capture||tt_owned_phase_source_allocation_generation(backing)>allocation_start,"owner token not fresh within this module");
   held_owners.emplace(id,value);
   entry.owner_tokens.push_back(Json{{"call",call},{"event","created"},{"root",id},{"owned_capture",owned_capture},
    {"address_per_bank",n.buffer()->address()},{"bytes_per_bank",n.buffer()->aligned_size_per_bank()},
    {"release_after_original_operation",owner_specs.at(id).at("last_alias_operation")}});
  };
  for(size_t i=0;i<inputs.size();++i){
    const uint32_t id=recipe.at("inputs")[i];
    need(getTensorShape(inputs[i])==recipe.at("descriptors").at(std::to_string(id)).at("desc").at("shape").get<std::vector<uint32_t>>(),"literal region public input shape differs");
    setTensorRetain(inputs[i],true);values.emplace(id,inputs[i]);
  }
  for(const auto& a:recipe.at("actions")){
    if(a.at("kind")=="literal"){
      std::vector<RuntimeTensor> args;
      for(uint32_t id:a.at("inputs"))args.push_back(values.at(id));
      auto result=submit(device,binary,a.at("program").get<uint32_t>(),args);
      need(args.size()==a.at("inputs").size()&&result.size()==a.at("outputs").size(),"literal fragment port count differs");
      for(size_t i=0;i<args.size();++i)values.insert_or_assign(a.at("inputs")[i].get<uint32_t>(),args[i]);
      for(size_t i=0;i<result.size();++i){setTensorRetain(result[i],true);const uint32_t id=a.at("outputs")[i];values.insert_or_assign(id,result[i]);preserve_owner(id,result[i]);}
      // The original nonforced free is in this exact literal slice. Dropping
      // this external handle cannot free a buffer still owned by the new value.
      for(uint32_t id:a.at("release_after"))need(values.erase(id)==1,"literal retirement of absent value");
      // Destroy transient borrowed handles before releasing their owning token.
      args.clear();result.clear();
      if(a.contains("release_owner_roots"))for(uint32_t id:a.at("release_owner_roots")){
       need(a.at("end").get<uint64_t>()-1==owner_specs.at(id).at("last_alias_operation"),"owner token released at wrong source boundary");
       need(held_owners.erase(id)==1,"planned owner token absent at release");
       entry.owner_tokens.push_back(Json{{"call",call},{"event","released"},{"root",id},{"owned_capture",owned_capture},
        {"after_original_operation",a.at("end").get<uint64_t>()-1}});
      }
      continue;
    }
    need(a.at("kind")=="pointwise","unknown literal region action");
    const auto fn=a.at("operation_type").get<std::string>();const auto& ip=a.at("input_ports");
    const uint32_t old=a.at("old_value_global_id"),out=a.at("out");
    need((fn=="Where"&&(old==ip.at("second")||old==ip.at("third")))||
         ((fn=="Multiply"||fn=="Subtract")&&(old==ip.at("lhs")||old==ip.at("rhs"))),"unsupported output alias");
    auto& destination=native(values.at(old));
    need(a.at("output_dtype")=="BFloat16","DPS dtype scope");
    for(auto it=ip.begin();it!=ip.end();++it){
     auto& operand=native(values.at(it.value().get<uint32_t>()));
     need(operand.dtype()==::ttnn::DataType::BFLOAT16,"DPS native dtype differs");
     need(operand.layout()==::ttnn::Layout::TILE,"DPS requires actual tiled operands");
    }
    need(getTensorShape(values.at(old))==a.at("expected_shape").get<std::vector<uint32_t>>(),"DPS destination cannot be a broadcast-sized input");
    auto* buffer=destination.buffer();
    need(buffer&&buffer->buffer_type()==tt::tt_metal::BufferType::DRAM&&
         buffer->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED,"DPS buffer scope");
    auto* backing=destination.mesh_buffer().get_backing_buffer();
    const bool borrowed_destination=backing==nullptr;
    const uint32_t owner_root=a.at("owner_root");
    auto planned_owner=held_owners.find(owner_root);
    if(planned_owner!=held_owners.end()){
     auto& owner=native(planned_owner->second);auto* owner_buffer=owner.buffer();
     need(owner_buffer->device()==buffer->device()&&owner_buffer->address()==buffer->address()&&
       owner_buffer->aligned_size_per_bank()==buffer->aligned_size_per_bank(),"borrowed view differs from planned owning allocation");
     backing=owner.mesh_buffer().get_backing_buffer();
     need(backing,"planned source token lost owning backing");
    }
    need(backing&&!borrowed_destination||planned_owner!=held_owners.end(),"borrowed destination has no explicit owning token");
    need(backing,"actual owning allocation missing");
    const uint64_t generation=owned_capture?tt_owned_phase_source_allocation_generation(backing):0;
    need(!owned_capture||generation>allocation_start,"DPS target was not freshly allocated within this source module");
    for(const auto&[id,owner]:held_owners)if(id!=owner_root)protect(buffer,owner);
    for(const auto&[id,t]:values)if(id!=old)protect(buffer,t);
    for(const auto&t:inputs)protect(buffer,t);
    // No operand swap, no algebraic elision, no new precision option.
    auto result=[&]()->Native{
     auto input=[&](const char* name)->Native&{return native(values.at(ip.at(name).get<uint32_t>()));};
     const std::optional<Native> output(destination);
     if(fn=="Where")return actual_where(input("first"),input("second"),input("third"),output);
     if(fn=="Subtract")return actual_subtract(input("lhs"),input("rhs"),output);
     need(fn=="Multiply","unknown pointwise arithmetic");return actual_multiply(input("lhs"),input("rhs"),output);
    }();
    need(result.buffer()==buffer,"SDK did not preserve the selected output buffer");
    auto wrapped=wrap_fresh(result);need(wrapped.handle.get()!=values.at(old).handle.get()&&
      wrapped.getGlobalId()!=values.at(old).getGlobalId(),"DPS requires fresh runtime value identity");
    setTensorRetain(wrapped,true);need(values.emplace(out,std::move(wrapped)).second,"DPS output global ID already live");
    entry.operations.push_back(Json{{"call",call},{"owned_capture",owned_capture},{"operation",a.at("operation")},{"operation_type",fn},
      {"target_value",old},{"output_value",out},{"source_allocation_generation",generation},{"borrowed_destination",borrowed_destination},{"planned_owner_root",owner_root},{"explicit_owner_token_used",planned_owner!=held_owners.end()},
      {"module_entry_allocation_cursor",allocation_start},{"same_physical_buffer",true},
      {"address_per_bank",buffer->address()},{"aligned_bytes_per_bank",buffer->aligned_size_per_bank()},
      {"root_inputs_and_other_live_values_disjoint",true},{"fresh_runtime_wrapper",true},
      {"original_operand_order_and_sdk_operation_preserved",true}});
  }
  std::vector<RuntimeTensor> outputs;
  for(uint32_t id:recipe.at("outputs"))outputs.push_back(values.at(id));
  need(held_owners.empty(),"internal owning token escaped to public output scope");
  return outputs;
}

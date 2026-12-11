// Preparation-only public API observer. Never changes kernel arguments/configs.
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/program.hpp>
#include <tt-metalium/circular_buffer.hpp>
#include <nlohmann/json.hpp>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <variant>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <type_traits>
namespace resource11563 {
using J=nlohmann::json;
std::mutex mutex;J tag=J::object();uint64_t sequence=0;
struct P {uint64_t generation=0;bool enqueued=false,details=false;std::map<uint64_t,J> kernels;};
std::unordered_map<uintptr_t,P> programs;
bool enabled(){return std::getenv("TT_FINETUNE_KERNEL_RESOURCE_LOG")!=nullptr;}
void emit(J row){static std::ofstream out(std::getenv("TT_FINETUNE_KERNEL_RESOURCE_LOG"),std::ios::out|std::ios::app);if(!out)throw std::runtime_error("resource observer log unavailable");row["sequence"]=++sequence;row["tag"]=tag;out<<row.dump()<<'\n';out.flush();}
J ranges(const tt::tt_metal::CoreRangeSet& set){J out=J::array();for(const auto&r:set.ranges())out.push_back({r.start_coord.x,r.start_coord.y,r.end_coord.x,r.end_coord.y});return out;}
using Core=std::variant<tt::tt_metal::CoreCoord,tt::tt_metal::CoreRange,tt::tt_metal::CoreRangeSet>;
J ranges(const Core& core){return std::visit([](const auto&v)->J {using T=std::decay_t<decltype(v)>;if constexpr(std::is_same_v<T,tt::tt_metal::CoreRangeSet>)return ranges(v);else if constexpr(std::is_same_v<T,tt::tt_metal::CoreRange>)return J::array({J::array({v.start_coord.x,v.start_coord.y,v.end_coord.x,v.end_coord.y})});else return J::array({J::array({v.x,v.y,v.x,v.y})});},core);}
using Config=std::variant<tt::tt_metal::DataMovementConfig,tt::tt_metal::ComputeConfig>;
void kernel(tt::tt_metal::Program&p,uint64_t handle,const std::string&source,const Core&core,const Config&config,bool literal){
 if(!enabled())return;std::lock_guard lock(mutex);const auto key=reinterpret_cast<uintptr_t>(&p.impl());auto&record=programs[key];if(record.enqueued){record=P{};record.generation=sequence+1;}
 J row={{"kind","kernel_creation"},{"program_impl_key",key},{"generation",record.generation},{"handle",handle},{"core_ranges",ranges(core)},{"source_kind",literal?"LITERAL_SOURCE_FINGERPRINT_NOT_AUTHORITY":"SDK_SOURCE_PATH"}};
 if(literal){row["source_length"]=source.size();row["source_std_hash_DIAGNOSTIC_ONLY"]=std::hash<std::string>{}(source);}else row["source"]=source;
 std::visit([&](const auto&c){using T=std::decay_t<decltype(c)>;row["compile_args"]=c.compile_args;row["named_compile_args"]=c.named_compile_args;row["defines"]=c.defines;
 if constexpr(std::is_same_v<T,tt::tt_metal::ComputeConfig>){row["processor"]="COMPUTE";row["fp32_dest_acc_en"]=c.fp32_dest_acc_en;row["math_approx_mode"]=c.math_approx_mode;row["math_fidelity"]=uint32_t(c.math_fidelity);}else {row["processor"]="DATA_MOVEMENT";row["data_processor"]=uint32_t(c.processor);row["noc"]=uint32_t(c.noc);}},config);
 record.kernels.insert_or_assign(handle,row);emit(std::move(row));
}
}
extern "C" void tt_native_resource_tag11563(const char*block,uint64_t step,uint64_t event,uint64_t binary){if(!resource11563::enabled())return;std::lock_guard lock(resource11563::mutex);resource11563::tag={{"block",block},{"step",step},{"event",event},{"binary",binary}};}
extern "C" std::span<const std::shared_ptr<tt::tt_metal::CircularBufferImpl>> native_guard_actual_program_CBs(const void*)asm("_ZNK2tt8tt_metal6detail11ProgramImpl16circular_buffersEv");
extern "C" uint32_t native_guard_actual_CB_address(const void*)asm("_ZNK2tt8tt_metal18CircularBufferImpl7addressEv");
extern "C" void tt_native_resource_workload11563(tt::tt_metal::distributed::MeshWorkload&work){
 using namespace resource11563;if(!enabled())return;std::lock_guard lock(mutex);
 for(const auto&[range,p]:work.get_programs()){
  const auto key=reinterpret_cast<uintptr_t>(&p.impl());auto&record=programs[key];
  emit({{"kind","program_enqueue_preparation"},{"program_impl_key",key},{"generation",record.generation},{"runtime_id",p.get_runtime_id()},{"recorded_unique_kernel_handles",record.kernels.size()}});
  if(!record.details){J cbs=J::array();for(const auto&ptr:native_guard_actual_program_CBs(&p.impl())){
   const tt::tt_metal::CircularBuffer cb(ptr.get());J row={{"core_ranges",ranges(cb.core_ranges())},{"bytes",cb.size()},{"globally_allocated",cb.globally_allocated()}};
   try{row["address"]=native_guard_actual_CB_address(ptr.get());}catch(const std::exception&e){row["address_unavailable"]=e.what();}
   J formats=J::array();for(auto id:cb.buffer_indices())formats.push_back({{"index",id},{"page_size",cb.page_size(id)},{"num_pages",cb.num_pages(id)},{"data_format",uint32_t(cb.data_format(id))}});row["formats"]=formats;cbs.push_back(std::move(row));
  }
  J names=J::array();for(const auto&m:tt::tt_metal::detail::collect_kernel_meta(p,nullptr))names.push_back({{"name",std::string(m.name)},{"source",std::string(m.source)},{"processor_class",uint32_t(m.processor_class)}});
  emit({{"kind","actual_program_resources"},{"program_impl_key",key},{"generation",record.generation},{"circular_buffers",cbs},{"SDK_collected_kernels",names},{"placement_NOT_measured_utilization",true},{"physical_peak_or_NoC_bandwidth_NOT_inferred",true}});record.details=true;
  }record.enqueued=true;
 }
}
namespace tt::tt_metal {
using F11563=KernelHandle(*)(Program&,const std::string&,const resource11563::Core&,const resource11563::Config&);
template<class P>F11563 original11563(P self){Dl_info info{};if(!dladdr(reinterpret_cast<void*>(self),&info)||!info.dli_sname)throw std::runtime_error("kernel public ABI symbol absent");auto*f=dlsym(RTLD_NEXT,info.dli_sname);if(!f||f==reinterpret_cast<void*>(self))throw std::runtime_error("original kernel public ABI absent");return reinterpret_cast<F11563>(f);}
KernelHandle CreateKernel(Program&p,const std::string&s,const resource11563::Core&c,const resource11563::Config&v){static auto real=original11563(static_cast<F11563>(&CreateKernel));auto h=real(p,s,c,v);resource11563::kernel(p,h,s,c,v,false);return h;}
KernelHandle CreateKernelFromString(Program&p,const std::string&s,const resource11563::Core&c,const resource11563::Config&v){static auto real=original11563(static_cast<F11563>(&CreateKernelFromString));auto h=real(p,s,c,v);resource11563::kernel(p,h,s,c,v,true);return h;}
}
extern "C" int tt_native_resource_observer_ABI11563(){
 using namespace tt::tt_metal;Dl_info self{},file{},text{};
 if(!dladdr(reinterpret_cast<void*>(&tt_native_resource_observer_ABI11563),&self))return 0;
 if(!dladdr(reinterpret_cast<void*>(static_cast<F11563>(&CreateKernel)),&file))return 0;
 if(!dladdr(reinterpret_cast<void*>(static_cast<F11563>(&CreateKernelFromString)),&text))return 0;
 return self.dli_fbase==file.dli_fbase&&self.dli_fbase==text.dli_fbase;
}

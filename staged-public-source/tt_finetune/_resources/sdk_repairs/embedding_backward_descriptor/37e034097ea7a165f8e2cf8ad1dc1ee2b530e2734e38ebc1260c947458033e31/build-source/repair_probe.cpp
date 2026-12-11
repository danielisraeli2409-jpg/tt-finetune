// Descriptor preparation observation only. No numerical kernels are rewritten.
#include "repair_probe.hpp"
#include "capture_owner.hpp"
#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include "tt_metal/impl/context/context_types.hpp"
// Exact exported SDK methods; receivers are opaque and no object fields are guessed.
namespace tt::tt_metal {class MetalContext;}
extern "C" bool repair_context_exists(tt::tt_metal::ContextId) asm("_ZN2tt8tt_metal12MetalContext15instance_existsEN4ttsl10StrongTypeIiNS0_12ContextIdTagEEE");
extern "C" tt::tt_metal::MetalContext& repair_context(tt::tt_metal::ContextId) asm("_ZN2tt8tt_metal12MetalContext8instanceEN4ttsl10StrongTypeIiNS0_12ContextIdTagEEE");
extern "C" tt::tt_metal::MetalEnv& repair_environment(tt::tt_metal::MetalContext&) asm("_ZN2tt8tt_metal12MetalContext7get_envEv");
#include <dlfcn.h>
#include <array>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
namespace {
constexpr const char* symbol="_ZN4ttnn4prim32EmbeddingBackwardDeviceOperation17create_descriptorERKNS0_23EmbeddingBackwardParamsERKNS0_23EmbeddingBackwardInputsERN2tt8tt_metal6TensorE";
constexpr uint64_t magic=0x4542575245504149ULL;
struct Row{uint64_t logical=0,padded=0,tiles=0,calls=0;};
std::mutex lock;std::array<Row,64>rows{};size_t size=0;uint64_t calls=0;
CompletedSourceCapture<tt::tt_metal::Tensor,tt::tt_metal::distributed::MeshDevice>capture;
uint64_t last_context=0,last_mesh=0,last_physical=0,last_address=0,last_bytes=0;
}
extern "C" const char*tt_finetune_embedding_bw_repair_contract(){
 return "EXPERIMENTAL_EMBEDDING_BACKWARD_PHYSICAL_INITIALIZER_DESCRIPTOR_V1";
}
extern "C" void tt_finetune_embedding_bw_repair_observe(uint32_t logical,uint32_t padded,uint32_t tiles,const tt::tt_metal::Tensor*output){
 if(!logical||padded<logical||padded%32||tiles!=padded/32||!output)throw std::runtime_error("embedding_bw repair physical geometry differs");
 std::lock_guard guard(lock);size_t index=0;
 while(index<size&&(rows[index].logical!=logical||rows[index].padded!=padded||rows[index].tiles!=tiles))++index;
 if(index==size){if(size==rows.size())throw std::runtime_error("embedding_bw repair observation capacity exhausted");rows[size++]={logical,padded,tiles,0};}
 ++rows[index].calls;++calls;
 if(capture.armed){
  if(capture.tensor||capture.mesh)throw std::runtime_error("embedding_bw coverage output already retained");
  auto*mesh=output->device();
  if(!mesh||!mesh->is_initialized())throw std::runtime_error("embedding_bw observed source mesh is not initialized");
  const auto context=tt::tt_metal::extract_context_id(mesh);
  if(!repair_context_exists(context))throw std::runtime_error("embedding_bw observed source context is not live");
  // OriginalTT compiles against short-lived mock MetalEnv/MeshDevice owners.
  // Such descriptors count as real compiler invocations, never as physical
  // outputs. Do not retain their Tensor, Device or context, or consume the arm.
  if(repair_environment(repair_context(context)).get_descriptor().is_mock_device()){
   capture.observe_mock();return;
  }
  auto owner=mesh->get_mesh_device();
  if(!owner||owner.get()!=mesh||mesh->num_devices()!=1)throw std::runtime_error("embedding_bw physical observation needs its actual sole-card mesh owner");
  auto devices=mesh->get_devices();
  auto*raw=output->buffer();
  if(devices.size()!=1||!raw||raw->device()!=devices[0])throw std::runtime_error("embedding_bw output is not backed by its actual source physical device");
  last_context=uint64_t(context.get());last_mesh=uint64_t(mesh->id());last_physical=uint64_t(devices[0]->id());
  last_address=raw->address();last_bytes=raw->size();
  capture.retain(*output,std::move(owner));
 }
}
extern "C" uint64_t tt_finetune_embedding_bw_repair_snapshot(uint64_t*out,uint64_t capacity){
 std::lock_guard guard(lock);const uint64_t needed=4+size*4;if(!out||capacity<needed)return needed;
 out[0]=magic;out[1]=1;out[2]=calls;out[3]=size;
 for(size_t i=0;i<size;++i){out[4+i*4]=rows[i].logical;out[5+i*4]=rows[i].padded;out[6+i*4]=rows[i].tiles;out[7+i*4]=rows[i].calls;}
 return needed;
}
extern "C" int tt_finetune_embedding_bw_repair_binding(){
 Dl_info actual{},self{};auto*target=dlsym(RTLD_DEFAULT,symbol);
 if(!target||!dladdr(target,&actual)||!dladdr(reinterpret_cast<void*>(&tt_finetune_embedding_bw_repair_snapshot),&self))return 0;
 return actual.dli_fbase==self.dli_fbase;
}
extern "C" int tt_finetune_embedding_bw_repair_capture_next(){
 std::lock_guard guard(lock);return capture.arm()?0:-1;
}
extern "C" int64_t tt_finetune_embedding_bw_repair_read_completed(uint8_t*out,uint64_t capacity){
 // Explicit small COMPONENT-only observation. Caller must complete its actual
 // Source gradient before invoking this; ReadFromBuffer is also blocking.
 std::lock_guard guard(lock);if(!capture.tensor||capture.armed)return -1;
 if(!capture.mesh||!capture.mesh->is_initialized()||capture.tensor->device()!=capture.mesh.get())return -3;
 auto&mesh_buffer=capture.tensor->mesh_buffer();
 if(!mesh_buffer.is_allocated()||mesh_buffer.device()!=capture.mesh.get())return -3;
 auto devices=capture.mesh->get_devices();auto*raw=mesh_buffer.get_reference_buffer();
 if(devices.size()!=1||!raw||raw->device()!=devices[0])return -3;
 if(!raw||raw->buffer_type()!=tt::tt_metal::BufferType::DRAM||
  raw->buffer_layout()!=tt::tt_metal::TensorMemoryLayout::INTERLEAVED||raw->page_size()!=2048||raw->size()>8*1024*1024)return -2;
 const auto bytes=raw->size();if(!out||capacity<bytes)return int64_t(bytes);
 tt::tt_metal::detail::ReadFromBuffer(*raw,out);capture.release_after_completed_read();return int64_t(bytes);
}

extern "C" uint64_t tt_finetune_embedding_bw_repair_capture_proof(uint64_t*out,uint64_t capacity){
 std::lock_guard guard(lock);constexpr uint64_t needed=12;
 if(!out||capacity<needed)return needed;
 const uint64_t words[needed]={0x4542434150563200ULL,2,uint64_t(capture.armed),uint64_t(capture.tensor.has_value()),
  capture.skipped_mock,capture.real_captures,last_context,last_mesh,last_physical,last_address,last_bytes,uint64_t(bool(capture.mesh))};
 std::copy(std::begin(words),std::end(words),out);return needed;
}

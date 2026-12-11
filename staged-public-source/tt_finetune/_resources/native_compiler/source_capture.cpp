// Isolated public-runtime lineage plus HOST-boundary-only payload capture.
// No extra device work, waits, data reads, or persistent Tensor handles.
#include "tt/runtime/runtime.h"
#include <nlohmann/json.hpp>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/magic.h>
#include <map>
#include <memory>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <cstring>
#include <algorithm>
#include <thread>
#include <unistd.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>
#include <vector>

namespace lineage {
using namespace tt::runtime;
using Json=nlohmann::json;
std::atomic<bool> enabled{false},failed{false};
std::atomic<uint64_t> next_call{0},inflight{0};
std::mutex mutex;thread_local unsigned depth=0;
struct Depth{Depth(){++depth;}~Depth(){--depth;}};
uint64_t now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();}
struct Event {
 const char *kind;bool observed=false,exception=false;
 uint64_t call=0,start=0,end=0,concurrent=0,thread=0,binary=0,program=0,port=0,layout=0;
 int retain=-1;bool untilize=false,blocking=false,null_data=false;
 uint64_t itemsize=0,data_type=0,host_pointer_provenance=0;
 std::vector<uint64_t> inputs,outputs;
 nlohmann::json host_payloads=nlohmann::json::array();
 std::vector<uint32_t> shape,mesh;std::vector<int64_t> stride;
 std::map<std::string,std::string> strategy;
};
struct Timing {
 Event &e;
 explicit Timing(Event &event):e(event){
  e.observed=enabled.load(std::memory_order_relaxed)&&depth==1;
  if(e.observed){e.call=next_call++;e.start=now();e.concurrent=++inflight;
   e.thread=std::hash<std::thread::id>{}(std::this_thread::get_id());}
 }
 ~Timing(){if(e.observed)--inflight;}
};
std::vector<Event> events;std::vector<Json> markers;std::string report;
constexpr size_t max_lineage_events = 2'000'000;
int export_directory=-1,word_fd=-1;uint64_t export_bytes=0,word_bytes=0;
bool word_file_supports_sparse_extents=false;
bool record_host_payloads=true;
// Hashes select candidates only. Every reuse requires complete byte comparison.
std::map<std::pair<uint64_t,size_t>,std::vector<uint64_t>> payload_offsets;
uint64_t payload_logical_bytes=0,payload_reused_bytes=0,payload_reuses=0;
struct Image {uint64_t id,bytes;std::string filename;std::weak_ptr<void> owner;};
std::map<uint64_t,Image> images;
template<class F>void metadata(Event &e,F f)noexcept{
 if(!e.observed)return;try{f();}catch(...){failed=true;}
}
void write_payload_span(int fd,const char *data,size_t bytes,uint64_t offset){
 size_t done=0;
 while(done<bytes){
  const auto n=pwrite(fd,data+done,bytes-done,off_t(offset+done));
  if(n<0&&errno==EINTR)continue;
  if(n<=0)throw std::runtime_error("HOST payload write failed");
  done+=n;
 }
}
void append_payload(int fd,const char *data,size_t bytes,uint64_t offset,bool sparse){
 const auto max_offset=uint64_t(std::numeric_limits<off_t>::max());
 if(offset>max_offset||bytes>max_offset-offset)
  throw std::runtime_error("HOST payload file offset overflow");
 if(!sparse){
  write_payload_span(fd,data,bytes,offset);
  return;
 }
 // Keep the original byte offsets. A hole is valid only for a wholly zero,
 // aligned extent, so signed-zero and every nonzero byte are stored verbatim.
 static constexpr size_t extent=64<<10;
 static constexpr char zero[extent]={};
 const size_t aligned=(extent-offset%extent)%extent;
 size_t start=0;
 for(size_t at=aligned;at<=bytes&&bytes-at>=extent;at+=extent){
  if(std::memcmp(data+at,zero,extent)!=0)continue;
  write_payload_span(fd,data+start,at-start,offset+start);
  start=at+extent;
 }
 if(start<bytes)write_payload_span(fd,data+start,bytes-start,offset+start);
 else if(ftruncate(fd,off_t(offset+bytes))!=0)
  throw std::runtime_error("HOST payload file length update failed");
}
void host_payload(Event &e,const void *data,uint64_t bytes,const Json &spec){
 if(!e.observed)return;
 std::lock_guard<std::mutex> lock(mutex);
 if(!record_host_payloads)return;
 if(word_fd<0||!data||bytes==0||bytes>(16ULL<<30)||bytes>std::numeric_limits<uint64_t>::max()-word_bytes)
  throw std::runtime_error("HOST boundary payload bound or file unavailable");
 const auto key=std::make_pair(bytes,std::hash<std::string_view>{}(std::string_view(static_cast<const char*>(data),bytes)));
 auto &candidates=payload_offsets[key];
 std::vector<char> scratch(std::min<uint64_t>(bytes,1ULL<<20));
 for(auto offset:candidates){
  uint64_t at=0;bool same=true;
  while(at<bytes){
   const size_t count=std::min<uint64_t>(scratch.size(),bytes-at);size_t done=0;
   while(done<count){auto n=pread(word_fd,scratch.data()+done,count-done,off_t(offset+at+done));
    if(n<0&&errno==EINTR)continue;if(n<=0)throw std::runtime_error("HOST payload verification read failed");done+=n;}
   if(std::memcmp(scratch.data(),static_cast<const char*>(data)+at,count)){same=false;break;}at+=count;
  }
  if(same){auto record=spec;record["offset"]=offset;record["bytes"]=bytes;e.host_payloads.push_back(record);
   payload_logical_bytes+=bytes;payload_reused_bytes+=bytes;++payload_reuses;return;}
 }
 struct statvfs storage{};
 if(fstatvfs(word_fd,&storage)!=0)
  throw std::runtime_error("Cannot inspect HOST capture filesystem capacity");
 const unsigned __int128 available=static_cast<unsigned __int128>(storage.f_bavail)*storage.f_frsize;
 if(available<static_cast<unsigned __int128>(bytes)+(16ULL<<30))
  throw std::runtime_error("HOST capture filesystem needs payload bytes plus 16 GiB free storage reserve");
 const uint64_t offset=word_bytes;
 append_payload(word_fd,static_cast<const char*>(data),bytes,offset,word_file_supports_sparse_extents);
 candidates.push_back(offset);word_bytes+=bytes;payload_logical_bytes+=bytes;
 auto record=spec;record["offset"]=offset;record["bytes"]=bytes;e.host_payloads.push_back(record);
}
void creator_payload(Event &e,const void *data){
 if(!e.observed)return;
 if(!data)throw std::runtime_error("null HOST creation needs explicit initialization semantics");
 uint64_t volume=1;for(auto d:e.shape){if(d==0||volume>(16ULL<<30)/d/e.itemsize)
  throw std::runtime_error("HOST payload volume bound");volume*=d;}
 if(e.stride.size()!=e.shape.size())throw std::runtime_error("HOST creator shape/stride mismatch");
 uint64_t stride=1;for(size_t i=e.shape.size();i>0;--i){
  if(e.stride[i-1]!=int64_t(stride))throw std::runtime_error("strided HOST source capture unsupported");stride*=e.shape[i-1];}
 host_payload(e,data,volume*e.itemsize,Json{{"role","HOST_CREATOR_ARGUMENTS"},
  {"shape",e.shape},{"stride",e.stride},{"itemsize",e.itemsize},{"data_type_enum",e.data_type}});
}
void append(Event e)noexcept{
 if(!e.observed)return;
 try{e.end=now();std::lock_guard<std::mutex> lock(mutex);
  if(events.size()>=max_lineage_events){failed=true;return;}events.push_back(std::move(e));}
 catch(...){failed=true;}
}
template<class F>F real(const char *symbol){
 static void *handle=dlopen(REAL_RUNTIME_PATH,RTLD_NOW|RTLD_LOCAL|RTLD_NOLOAD);
 if(!handle)throw std::runtime_error("qualified runtime not already loaded");
 auto address=dlsym(handle,symbol);if(!address)throw std::runtime_error("qualified public API missing");
 return reinterpret_cast<F>(address);
}
void image(const Binary &binary,Event &event)noexcept{
 if(!event.observed)return;
 try{
  std::lock_guard<std::mutex> lock(mutex);
  if(export_directory<0)throw std::runtime_error("export directory not configured");
  auto id=binary.id();auto previous=images.find(id);
  if(previous!=images.end()){
   std::weak_ptr<void> owner=binary.handle;
   if(owner.owner_before(previous->second.owner)||previous->second.owner.owner_before(owner))
    throw std::runtime_error("Binary ID ownership reused");
   return;
  }
  std::vector<uint8_t> bytes;binary.storeToMemory<uint8_t>(bytes);
  if(bytes.empty()||bytes.size()>(1ULL<<29)||images.size()>=4096||export_bytes+bytes.size()>(4ULL<<30))
   throw std::runtime_error("metadata image export bound");
  auto filename="binary-"+std::to_string(id)+"-"+std::to_string(images.size())+".ttnn";
  int fd=openat(export_directory,filename.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
  if(fd<0)throw std::runtime_error("exclusive image export failed");
  size_t done=0;while(done<bytes.size()){
   auto n=write(fd,bytes.data()+done,bytes.size()-done);if(n<0&&errno==EINTR)continue;
   if(n<=0){close(fd);throw std::runtime_error("image export write failed");}done+=n;
  }
  if(fsync(fd)!=0){close(fd);throw std::runtime_error("image export fsync failed");}close(fd);
  images.emplace(id,Image{id,bytes.size(),filename,binary.handle});export_bytes+=bytes.size();
 }catch(...){failed=true;}
}
}

namespace tt::runtime {
Layout getLayout(Binary binary,uint32_t program,uint32_t port){
 lineage::Depth depth;lineage::Event e{"getLayout"};lineage::Timing timing(e);
 using F=Layout(*)(Binary,uint32_t,uint32_t);
 static auto fn=lineage::real<F>("_ZN2tt7runtime9getLayoutENS0_6BinaryEjj");
 lineage::metadata(e,[&]{e.binary=binary.id();e.program=program;e.port=port;});lineage::image(binary,e);
 try{auto result=fn(std::move(binary),program,port);
  lineage::metadata(e,[&]{e.layout=result.getGlobalId();});lineage::append(std::move(e));return result;
 }catch(...){e.exception=true;lineage::append(std::move(e));throw;}
}
Tensor toLayout(Tensor source,Device device,Layout layout,std::optional<bool> retain){
 lineage::Depth depth;lineage::Event e{"toLayout"};lineage::Timing timing(e);
 using F=Tensor(*)(Tensor,Device,Layout,std::optional<bool>);
 static auto fn=lineage::real<F>("_ZN2tt7runtime8toLayoutENS0_6TensorENS0_6DeviceENS0_6LayoutESt8optionalIbE");
 lineage::metadata(e,[&]{e.inputs={source.getGlobalId()};e.layout=layout.getGlobalId();e.retain=retain?(*retain?1:0):-1;});
 Tensor result=[&]()->Tensor{try{return fn(std::move(source),std::move(device),std::move(layout),retain);}
  catch(...){e.exception=true;lineage::append(std::move(e));throw;}}();
 lineage::metadata(e,[&]{e.outputs={result.getGlobalId()};});lineage::append(std::move(e));return result;
}
std::vector<Tensor> submit(Device device,Binary binary,uint32_t program,std::vector<Tensor> &inputs){
 lineage::Depth depth;lineage::Event e{"submit"};lineage::Timing timing(e);
 using F=std::vector<Tensor>(*)(Device,Binary,uint32_t,std::vector<Tensor>&);
 static auto fn=lineage::real<F>("_ZN2tt7runtime6submitENS0_6DeviceENS0_6BinaryEjRSt6vectorINS0_6TensorESaIS4_EE");
 lineage::metadata(e,[&]{e.binary=binary.id();e.program=program;for(auto &v:inputs)e.inputs.push_back(v.getGlobalId());});
 lineage::image(binary,e);
 std::vector<Tensor> result;
 try{result=fn(std::move(device),std::move(binary),program,inputs);}
 catch(...){e.exception=true;lineage::append(std::move(e));throw;}
 lineage::metadata(e,[&]{for(auto &v:result)e.outputs.push_back(v.getGlobalId());});lineage::append(std::move(e));return result;
}
Tensor createOwnedHostTensor(const void *data,const std::vector<uint32_t> &shape,
    const std::vector<int64_t> &stride,uint32_t itemsize,tt::target::DataType dtype){
 lineage::Depth depth;lineage::Event e{"create_owned_host"};lineage::Timing timing(e);
 using F=Tensor(*)(const void*,const std::vector<uint32_t>&,const std::vector<int64_t>&,uint32_t,tt::target::DataType);
 static auto fn=lineage::real<F>("_ZN2tt7runtime21createOwnedHostTensorEPKvRKSt6vectorIjSaIjEERKS3_IlSaIlEEjNS_6target8DataTypeE");
 lineage::metadata(e,[&]{e.shape=shape;e.stride=stride;e.itemsize=itemsize;e.data_type=uint64_t(dtype);
  e.null_data=data==nullptr;e.host_pointer_provenance=reinterpret_cast<uintptr_t>(data);
  creator_payload(e,data);});
 Tensor result=[&]()->Tensor{try{return fn(data,shape,stride,itemsize,dtype);}
  catch(...){e.exception=true;lineage::append(std::move(e));throw;}}();
 lineage::metadata(e,[&]{e.outputs={result.getGlobalId()};});lineage::append(std::move(e));return result;
}
Tensor createBorrowedHostTensor(void *data,const std::vector<uint32_t> &shape,
    const std::vector<int64_t> &stride,uint32_t itemsize,tt::target::DataType dtype){
 lineage::Depth depth;lineage::Event e{"create_borrowed_host"};lineage::Timing timing(e);
 using F=Tensor(*)(void*,const std::vector<uint32_t>&,const std::vector<int64_t>&,uint32_t,tt::target::DataType);
 static auto fn=lineage::real<F>("_ZN2tt7runtime24createBorrowedHostTensorEPvRKSt6vectorIjSaIjEERKS2_IlSaIlEEjNS_6target8DataTypeE");
 lineage::metadata(e,[&]{e.shape=shape;e.stride=stride;e.itemsize=itemsize;e.data_type=uint64_t(dtype);
  e.null_data=data==nullptr;e.host_pointer_provenance=reinterpret_cast<uintptr_t>(data);
  creator_payload(e,data);});
 Tensor result=[&]()->Tensor{try{return fn(data,shape,stride,itemsize,dtype);}
  catch(...){e.exception=true;lineage::append(std::move(e));throw;}}();
 lineage::metadata(e,[&]{e.outputs={result.getGlobalId()};});lineage::append(std::move(e));return result;
}
Tensor createUnsafeBorrowedHostTensor(Tensor owner){
 lineage::Depth depth;lineage::Event e{"borrow_host_alias"};lineage::Timing timing(e);
 using F=Tensor(*)(Tensor);
 static auto fn=lineage::real<F>("_ZN2tt7runtime30createUnsafeBorrowedHostTensorENS0_6TensorE");
 lineage::metadata(e,[&]{e.inputs={owner.getGlobalId()};});
 Tensor result=[&]()->Tensor{try{return fn(std::move(owner));}
  catch(...){e.exception=true;lineage::append(std::move(e));throw;}}();
 lineage::metadata(e,[&]{e.outputs={result.getGlobalId()};});lineage::append(std::move(e));return result;
}
Tensor createMultiDeviceHostTensor(const std::vector<Tensor> &shards,
    const std::unordered_map<std::string,std::string> &strategy,const std::vector<uint32_t> &mesh){
 lineage::Depth depth;lineage::Event e{"aggregate_host_shards"};lineage::Timing timing(e);
 using F=Tensor(*)(const std::vector<Tensor>&,const std::unordered_map<std::string,std::string>&,const std::vector<uint32_t>&);
 static auto fn=lineage::real<F>("_ZN2tt7runtime27createMultiDeviceHostTensorERKSt6vectorINS0_6TensorESaIS2_EERKSt13unordered_mapINSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEESD_St4hashISD_ESt8equal_toISD_ESaISt4pairIKSD_SD_EEERKS1_IjSaIjEE");
 lineage::metadata(e,[&]{for(auto &v:shards)e.inputs.push_back(v.getGlobalId());e.mesh=mesh;e.strategy.insert(strategy.begin(),strategy.end());});
 Tensor result=[&]()->Tensor{try{return fn(shards,strategy,mesh);}
  catch(...){e.exception=true;lineage::append(std::move(e));throw;}}();
 lineage::metadata(e,[&]{e.outputs={result.getGlobalId()};});lineage::append(std::move(e));return result;
}
std::vector<Tensor> toHost(Tensor source,bool untilize,bool blocking){
 lineage::Depth depth;lineage::Event e{"to_host"};lineage::Timing timing(e);
 using F=std::vector<Tensor>(*)(Tensor,bool,bool);
 static auto fn=lineage::real<F>("_ZN2tt7runtime6toHostENS0_6TensorEbb");
 lineage::metadata(e,[&]{e.inputs={source.getGlobalId()};e.untilize=untilize;e.blocking=blocking;});
 std::vector<Tensor> result;try{result=fn(std::move(source),untilize,blocking);}
 catch(...){e.exception=true;lineage::append(std::move(e));throw;}
 lineage::metadata(e,[&]{for(size_t i=0;i<result.size();++i){
   auto &v=result[i];e.outputs.push_back(v.getGlobalId());
   if(!blocking)throw std::runtime_error("nonblocking HOST readback payload cannot be captured safely");
   auto raw=getTensorDataBuffer(v);
   lineage::host_payload(e,raw.data(),raw.size(),lineage::Json{{"role","ORIGINAL_BLOCKING_TO_HOST_OUTPUT"},
    {"port",i},{"wrapper",v.getGlobalId()},{"shape",getTensorShape(v)},
    {"stride",getTensorStride(v)},{"itemsize",getTensorElementSize(v)},
    {"data_type_enum",uint64_t(getTensorDataType(v))}});
  }});lineage::append(std::move(e));return result;
}
void memcpy(Tensor destination,Tensor source){
 lineage::Depth depth;lineage::Event e{"memcpy_tensor"};lineage::Timing timing(e);
 using F=void(*)(Tensor,Tensor);static auto fn=lineage::real<F>("_ZN2tt7runtime6memcpyENS0_6TensorES1_");
 lineage::metadata(e,[&]{e.inputs={source.getGlobalId(),destination.getGlobalId()};e.outputs={destination.getGlobalId()};});
 try{fn(std::move(destination),std::move(source));}
 catch(...){e.exception=true;lineage::append(std::move(e));throw;}
 lineage::append(std::move(e));
}
}

extern "C" int tt_modular_lineage_require_numerical_reference_only()noexcept{
 try{std::lock_guard<std::mutex> lock(lineage::mutex);
  if(lineage::enabled||lineage::export_directory>=0)return -1;
  lineage::record_host_payloads=false;
  return 0;
 }catch(...){lineage::failed=true;return -2;}
}

extern "C" int tt_modular_lineage_set_export_directory(const char *path)noexcept{
 try{std::lock_guard<std::mutex> lock(lineage::mutex);
  if(lineage::enabled||lineage::export_directory>=0||!path)return -1;
  int fd=open(path,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);if(fd<0)return -2;
  int words=openat(fd,"HOST_BOUNDARY_WORDS.bin",O_RDWR|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
  if(words<0){close(fd);return -4;}
  struct statfs backing{};
  lineage::word_file_supports_sparse_extents=fstatfs(words,&backing)==0&&
   (backing.f_type==TMPFS_MAGIC||backing.f_type==BTRFS_SUPER_MAGIC);
  lineage::export_directory=fd;lineage::word_fd=words;return 0;
 }catch(...){lineage::failed=true;return -3;}
}
extern "C" void tt_modular_lineage_enable(int active)noexcept{
 try{std::lock_guard<std::mutex> lock(lineage::mutex);
  if(lineage::inflight){lineage::failed=true;return;}
  if(active){lineage::events.clear();lineage::markers.clear();lineage::failed=false;lineage::next_call=0;}
  lineage::enabled=active!=0;
 }catch(...){lineage::failed=true;}
}
extern "C" void tt_modular_lineage_mark(const char *label)noexcept{
 if(!lineage::enabled)return;
 try{std::lock_guard<std::mutex> lock(lineage::mutex);
  std::string name=label?label:"";if(name.size()>96)throw std::runtime_error("marker label too long");
  lineage::markers.push_back(lineage::Json{{"label",name},{"next_call",lineage::next_call.load()},
      {"completed_events",lineage::events.size()},{"inflight",lineage::inflight.load()},{"HOST_steady_ns",lineage::now()}});
 }catch(...){lineage::failed=true;}
}
extern "C" const char *tt_modular_lineage_report(){
 std::lock_guard<std::mutex> lock(lineage::mutex);
 if(lineage::word_fd>=0&&fsync(lineage::word_fd)!=0)lineage::failed=true;
 lineage::Json events=lineage::Json::array(),images=lineage::Json::array();
 for(const auto &e:lineage::events)events.push_back(lineage::Json{
  {"kind",e.kind},{"call_id",e.call},{"start_HOST_steady_ns",e.start},{"end_HOST_steady_ns",e.end},
  {"concurrent_calls_on_entry",e.concurrent},{"thread",e.thread},{"real_exception",e.exception},
  {"binary_id",e.binary},{"program",e.program},{"input_port",e.port},{"layout_wrapper_global_id",e.layout},
  {"inputs",e.inputs},{"outputs",e.outputs},{"retain_option",e.retain},{"host_payloads",e.host_payloads},
  {"shape",e.shape},{"stride",e.stride},{"itemsize",e.itemsize},{"data_type_enum",e.data_type},
  {"host_source_pointer_PROVENANCE_ONLY",e.host_pointer_provenance},{"null_host_data",e.null_data},
  {"mesh_shape",e.mesh},{"strategy",e.strategy},{"untilize",e.untilize},{"blocking",e.blocking}});
 for(const auto &[id,e]:lineage::images)images.push_back(lineage::Json{{"binary_id",id},{"bytes",e.bytes},{"filename",e.filename}});
 auto metadata=lineage::Json{{"schema","experimental_public_HOST_boundary_payload_lineage_v1"},
  {"recording_failed",lineage::failed.load()},{"host_boundary_payload_bytes",lineage::word_bytes},
  {"host_payload_logical_bytes",lineage::payload_logical_bytes},
  {"host_payload_reused_bytes",lineage::payload_reused_bytes},
  {"host_payload_exact_reuses",lineage::payload_reuses},
  {"payload_reuse_requires_complete_byte_comparison",true},
  {"captures_device_intermediate_payloads",false},{"adds_HOST_payload_copy_IO_overhead",lineage::record_host_payloads},{"events",events},{"markers",lineage::markers},
  {"immutable_binaries",images},{"retains_runtime_tensor_handles",false},
  {"adds_waits_readbacks_or_numerical_operations",false},{"trace_replay",false},
  {"global_ids_NOT_physical_aliases_or_value_generations",true}};
 if(!lineage::record_host_payloads)metadata["numerical_reference_only"]=true;
 lineage::report=metadata.dump();
 return lineage::report.c_str();
}

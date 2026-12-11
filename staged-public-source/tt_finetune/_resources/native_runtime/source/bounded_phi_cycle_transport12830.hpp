// Exact parallel-state permutations with bounded L1 scratch and no DRAM snapshot.
#pragma once
#include "native_epoch_counter_owner8544.hpp"
#include "bounded_phi_cycle_plan12828.hpp"
namespace bounded_phi_cycle {
using namespace tt::tt_metal;using namespace tt::tt_metal::distributed;
using Physical=recurrent_device_phase::Physical;using Transfer=recurrent_device_phase::Transfer;
const std::string transport_source=R"KERNEL(
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 if(!get_arg_val<uint32_t>(5))return;
 const uint32_t table_base=get_arg_val<uint32_t>(0),counter_base=get_arg_val<uint32_t>(1),worker=get_arg_val<uint32_t>(2),workers=get_arg_val<uint32_t>(3),epochs=get_arg_val<uint32_t>(4);
 const InterleavedAddrGen<true> table={.bank_base_address=table_base,.page_size=4096};
 const InterleavedAddrGen<true> counter={.bank_base_address=counter_base,.page_size=4096};
 constexpr uint32_t read_mask=NOC_DRAM_READ_ALIGNMENT_BYTES-1,write_mask=NOC_DRAM_WRITE_ALIGNMENT_BYTES-1;
 cb_reserve_back(0,1);cb_reserve_back(1,1);
 const uint32_t pivot=(get_write_ptr(0)+read_mask)&~read_mask,temp=pivot+8192,meta=(get_write_ptr(1)+read_mask)&~read_mask;
 const auto header_noc=get_noc_addr(0,table);const uint32_t header_l1=meta+(uint32_t(header_noc)&read_mask);
 noc_async_read(header_noc,header_l1,32);noc_async_read_barrier();const uint32_t count=*reinterpret_cast<volatile uint32_t*>(header_l1);ASSERT(count<=112);
 const auto counter_noc=get_noc_addr(0,counter);const uint32_t counter_l1=meta+64+(uint32_t(counter_noc)&read_mask);
 noc_async_read(counter_noc,counter_l1,4);noc_async_read_barrier();const uint32_t epoch=*reinterpret_cast<volatile uint32_t*>(counter_l1);ASSERT(epoch<epochs);
 for(uint32_t cycle=0;cycle<count;++cycle){
  const uint32_t offset=4096+cycle*256;const auto descriptor_noc=get_noc_addr(offset/4096,table)+(offset%4096);
  const uint32_t descriptor_l1=meta+128+(uint32_t(descriptor_noc)&read_mask);
  noc_async_read(descriptor_noc,descriptor_l1,256);noc_async_read_barrier();volatile const uint32_t*d=reinterpret_cast<volatile const uint32_t*>(descriptor_l1);
  const uint32_t n=d[0],minimum_epoch=d[1],page=d[2],pages=d[3];ASSERT(n>=2&&n<=60&&page&&page%32==0);
  if(epoch<minimum_epoch)continue;
  for(uint32_t p=worker;p<pages;p+=workers)for(uint32_t at=0;at<page;at+=4096){
   const uint32_t bytes=(page-at)<4096?page-at:4096;
   const InterleavedAddrGen<true> first={.bank_base_address=d[4],.page_size=page};
   const auto first_noc=get_noc_addr(p,first)+at;const uint32_t saved=pivot+(uint32_t(first_noc)&read_mask);
   noc_async_read(first_noc,saved,bytes);noc_async_read_barrier();
   for(uint32_t node=0;node+1<n;++node){
    const InterleavedAddrGen<true> source={.bank_base_address=d[4+node+1],.page_size=page};
    const InterleavedAddrGen<true> destination={.bank_base_address=d[4+node],.page_size=page};
    const auto source_noc=get_noc_addr(p,source)+at,destination_noc=get_noc_addr(p,destination)+at;
    const uint32_t working=temp+(uint32_t(source_noc)&read_mask);ASSERT(((working^uint32_t(destination_noc))&write_mask)==0);
    noc_async_read(source_noc,working,bytes);noc_async_read_barrier();
    noc_async_write(working,destination_noc,bytes);noc_async_write_barrier();
   }
   const InterleavedAddrGen<true> last={.bank_base_address=d[4+n-1],.page_size=page};const auto last_noc=get_noc_addr(p,last)+at;
   ASSERT(((saved^uint32_t(last_noc))&write_mask)==0);noc_async_write(saved,last_noc,bytes);noc_async_write_barrier();
  }
 }
 cb_push_back(0,1);cb_wait_front(0,1);cb_pop_front(0,1);cb_push_back(1,1);cb_wait_front(1,1);cb_pop_front(1,1);
}
)KERNEL";
class Transport {
 MeshDevice* mesh;const Buffer* counter;uint32_t epochs;std::shared_ptr<MeshBuffer> table;
 std::unique_ptr<MeshWorkload> workload;KernelHandle kernel;bool sealed=false;
 std::vector<Cycle<Physical>> descriptors;
 void upload(const std::vector<uint32_t>& words){require(words.size()*4==table->size(),"bounded cycle table extent");
  tt::tt_metal::detail::WriteToBuffer(*table->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(words.data()),words.size()*4));}
 void bind(bool enabled){auto& program=workload->get_programs().begin()->second;const auto grid=mesh->compute_with_storage_grid_size();
  for(uint32_t y=0;y<grid.y;++y)for(uint32_t x=0;x<grid.x;++x)SetRuntimeArgs(program,kernel,CoreCoord{x,y},{uint32_t(table->address()),uint32_t(counter->address()),y*uint32_t(grid.x)+x,uint32_t(grid.x*grid.y),epochs,uint32_t(enabled)});}
public:
 Transport(MeshDevice*m,const Buffer*c,uint32_t n):mesh(m),counter(c),epochs(n){
  require(mesh&&mesh->num_devices()==1&&counter&&n>0,"bounded cycle requires one owned device and epoch input");
  require(mesh->num_dram_channels()==8&&counter->page_size()==4096,"bounded cycle actual bank/counter page ABI");
  DeviceLocalBufferConfig cfg;cfg.page_size=4096;cfg.buffer_type=BufferType::DRAM;
  table=MeshBuffer::create(ReplicatedBufferConfig{.size=32768},cfg,mesh);upload(std::vector<uint32_t>(8192,0));
  const auto grid=mesh->compute_with_storage_grid_size();CoreRange cores({0,0},{grid.x-1,grid.y-1});auto program=CreateProgram();
  CreateCircularBuffer(program,cores,CircularBufferConfig(16384,{{0,tt::DataFormat::Float32}}).set_page_size(0,16384));
  CreateCircularBuffer(program,cores,CircularBufferConfig(4096,{{1,tt::DataFormat::Float32}}).set_page_size(1,4096));
  kernel=CreateKernelFromString(program,transport_source,cores,DataMovementConfig{.processor=DataMovementProcessor::RISCV_0,.noc=NOC::NOC_0});
  workload=std::make_unique<MeshWorkload>();workload->add_program(MeshCoordinateRange(MeshCoordinate(0,0),MeshCoordinate(0,0)),std::move(program));
  bind(false);EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*workload,false);Finish(mesh->mesh_command_queue(uint8_t(0)));
 }
 void seal(const std::vector<Cycle<Physical>>& cycles){require(!sealed&&cycles.size()<=112,"bounded cycle table already sealed or descriptor capacity");std::vector<uint32_t> words(8192,0);words[0]=cycles.size();
  const auto own=recurrent_device_phase::physical(table->get_reference_buffer()),control=recurrent_device_phase::physical(const_cast<Buffer*>(counter));std::vector<Physical> all;
  for(size_t i=0;i<cycles.size();++i){const auto&cycle=cycles[i];require(cycle.nodes.size()>=2&&cycle.nodes.size()<=60&&cycle.minimum_epoch<epochs,"bounded cycle descriptor geometry/epoch");const auto&first=cycle.nodes[0];const size_t at=1024+i*64;words[at]=cycle.nodes.size();words[at+1]=cycle.minimum_epoch;words[at+2]=first.page;words[at+3]=first.pages;
   for(size_t j=0;j<cycle.nodes.size();++j){const auto&node=cycle.nodes[j];require(node.owner&&same(node,recurrent_device_phase::physical(node.owner)),"bounded cycle lost actual source owner");
    require(node.page==first.page&&node.pages==first.pages&&node.bytes==first.bytes&&node.per_bank==first.per_bank,"bounded cycle mixed physical geometry");
    require(!overlap(node,own)&&!overlap(node,control),"bounded cycle aliases its control owners");
    for(const auto&other:all)require(!overlap(node,other),"bounded cycle physical nodes overlap");
    all.push_back(node);words[at+4+j]=node.address;
   }
  }upload(words);Finish(mesh->mesh_command_queue(uint8_t(0)));descriptors=cycles;sealed=true;
 }
 // Capture may precede seal: the descriptor is uploaded only after actual
 // physical bindings are known, before ready. The constructor warmup is disabled.
 void enqueue(){bind(true);EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*workload,false);}
 uint64_t control_owner_bytes()const{return table->get_backing_buffer()->aligned_size_per_bank()*mesh->num_dram_channels();}
 static constexpr uint32_t declared_CB_bytes_per_core=20480;
};
}

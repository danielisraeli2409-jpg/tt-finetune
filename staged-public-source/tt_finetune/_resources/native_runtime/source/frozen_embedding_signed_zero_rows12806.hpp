// Experimental reusable byte-exact frozen lookup module. No model dispatch.
#pragma once
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt_stl/span.hpp>
#include <nlohmann/json.hpp>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>
#include "native_input_window.hpp"
namespace tt::tt_metal::detail {void WriteToBuffer(Buffer&,ttsl::Span<const uint8_t>);void ReadFromBuffer(Buffer&,uint8_t*);}
namespace tt::tt_metal::distributed {void Finish(MeshCommandQueue&,ttsl::Span<const SubDeviceId>);}
namespace frozen_device_lookup {
using namespace tt::tt_metal;using namespace tt::tt_metal::distributed;using J=nlohmann::json;
inline void require(bool b,const char*s){if(!b)throw std::runtime_error(s);}
inline std::vector<uint8_t> compact_finite_lookup_rows(
    const uint8_t* original, uint32_t vocab, uint32_t row_bytes, uint32_t banks,
    uint64_t active_ids, std::vector<uint32_t>& ids, uint32_t& device_vocab) {
    require(original && vocab && row_bytes && banks && active_ids && active_ids <= ids.size(),
            "finite frozen lookup extent");
    std::vector<uint32_t> row_index(vocab, UINT32_MAX);
    uint32_t unique_rows = 0;
    for (uint64_t index = 0; index < active_ids; ++index) {
        const uint32_t token = ids[index];
        require(token < vocab, "finite frozen lookup token outside original vocabulary");
        if (row_index[token] == UINT32_MAX) {
            row_index[token] = 0;
            ++unique_rows;
        }
    }
    const uint64_t full_pages_per_bank = (uint64_t(vocab) + banks - 1) / banks;
    const uint64_t compact_pages_per_bank = (uint64_t(unique_rows) + banks - 1) / banks;
    if (compact_pages_per_bank >= full_pages_per_bank) return {};

    std::vector<uint8_t> rows(uint64_t(unique_rows) * row_bytes);
    uint32_t destination = 0;
    for (uint32_t source = 0; source < vocab; ++source) {
        if (row_index[source] == UINT32_MAX) continue;
        row_index[source] = destination;
        std::memcpy(rows.data() + uint64_t(destination) * row_bytes,
                    original + uint64_t(source) * row_bytes, row_bytes);
        ++destination;
    }
    require(destination == unique_rows, "finite frozen lookup row census changed");
    for (uint64_t index = 0; index < active_ids; ++index) ids[index] = row_index[ids[index]];
    device_vocab = unique_rows;
    return rows;
}
struct Mapping {
 int fd=-1;void*data=MAP_FAILED;uint64_t bytes=0;
 explicit Mapping(const std::string&p){fd=::open(p.c_str(),O_RDONLY|O_CLOEXEC);require(fd>=0,"lookup source file absent");struct stat s{};require(!::fstat(fd,&s)&&s.st_size>0,"lookup source stat");bytes=s.st_size;
  data=::mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);require(data!=MAP_FAILED,"lookup source readonly mmap");}
 ~Mapping(){if(data!=MAP_FAILED)::munmap(data,bytes);if(fd>=0)::close(fd);}
 Mapping(const Mapping&)=delete;Mapping&operator=(const Mapping&)=delete;
};
const std::string gather_code=R"KERNEL(
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 if(!get_arg_val<uint32_t>(10))return;
 const uint32_t weights_base=get_arg_val<uint32_t>(0),ids_base=get_arg_val<uint32_t>(1),counter_base=get_arg_val<uint32_t>(2),out_base=get_arg_val<uint32_t>(3);
 const uint32_t rows=get_arg_val<uint32_t>(4),width=get_arg_val<uint32_t>(5),vocab=get_arg_val<uint32_t>(6),epochs=get_arg_val<uint32_t>(7);
 const uint32_t worker=get_arg_val<uint32_t>(8),workers=get_arg_val<uint32_t>(9),tape_output=get_arg_val<uint32_t>(11);
 constexpr uint32_t read_mask=NOC_DRAM_READ_ALIGNMENT_BYTES-1,write_mask=NOC_DRAM_WRITE_ALIGNMENT_BYTES-1;
 const InterleavedAddrGen<true> weights={.bank_base_address=weights_base,.page_size=width*2};
 const InterleavedAddrGen<true> ids={.bank_base_address=ids_base,.page_size=4096};
 const InterleavedAddrGen<true> counter={.bank_base_address=counter_base,.page_size=4096};
 const InterleavedAddrGen<true> output={.bank_base_address=out_base,.page_size=2048};
 cb_reserve_back(0,1);cb_reserve_back(1,1);
 const uint32_t tile=(get_write_ptr(0)+read_mask)&~read_mask,row_scratch=tile+2048,meta=(get_write_ptr(1)+read_mask)&~read_mask;
 const uint64_t counter_noc=get_noc_addr(0,counter);const uint32_t counter_l1=meta+(uint32_t(counter_noc)&read_mask);
 noc_async_read(counter_noc,counter_l1,4);noc_async_read_barrier();const uint32_t epoch=*reinterpret_cast<volatile uint32_t*>(counter_l1);ASSERT(epoch<epochs);
 const uint32_t row_major_output=get_arg_val<uint32_t>(12);
 const uint32_t tiled_weights=get_arg_val<uint32_t>(13);
 const uint32_t exact_index_base=get_arg_val<uint32_t>(14),exact_rows_base=get_arg_val<uint32_t>(15);
 const InterleavedAddrGen<true> exact_index={.bank_base_address=exact_index_base,.page_size=4096};
 const InterleavedAddrGen<true> exact_rows={.bank_base_address=exact_rows_base,.page_size=width*2};
 if(tiled_weights){
  const uint32_t tile_columns=width/32;
  const InterleavedAddrGen<true> tiled_source={.bank_base_address=weights_base,.page_size=2048};
  const InterleavedAddrGen<true> row_output={.bank_base_address=out_base,.page_size=width*2};
  const uint32_t jobs=row_major_output?rows:(rows/32)*tile_columns;
  for(uint32_t job=worker;job<jobs;job+=workers){
   const uint32_t first_row=row_major_output?job:(job/tile_columns)*32;
   const uint32_t column_begin=row_major_output?0:job%tile_columns;
   const uint32_t column_end=row_major_output?tile_columns:column_begin+1;
   for(uint32_t column=column_begin;column<column_end;++column){
    const uint32_t output_rows=row_major_output?1:32;
    for(uint32_t y=0;y<output_rows;++y){
     const uint32_t id_index=epoch*rows+first_row+y;
     const uint64_t id_noc=get_noc_addr(id_index/1024,ids)+(id_index%1024)*4;
     const uint32_t id_l1=meta+128+(uint32_t(id_noc)&read_mask);
     noc_async_read(id_noc,id_l1,4);noc_async_read_barrier();
     const uint32_t token=*reinterpret_cast<volatile uint32_t*>(id_l1);ASSERT(token<vocab);
     uint32_t original_row=0;
     if(exact_index_base){
      const uint64_t index_noc=get_noc_addr(token/1024,exact_index)+(token%1024)*4;
      const uint32_t index_l1=meta+256+(uint32_t(index_noc)&read_mask);
      noc_async_read(index_noc,index_l1,4);noc_async_read_barrier();
      original_row=*reinterpret_cast<volatile uint32_t*>(index_l1);
     }
     uint32_t left_l1,right_l1;
     if(original_row){
      const uint64_t original_noc=get_noc_addr(original_row-1,exact_rows)+column*64;
      left_l1=row_scratch+(uint32_t(original_noc)&read_mask);right_l1=left_l1+32;
      noc_async_read(original_noc,left_l1,64);noc_async_read_barrier();
     }else{
      const uint32_t source_page=(token/32)*tile_columns+column;
      const uint64_t source_tile=get_noc_addr(source_page,tiled_source);
      const uint32_t face_row=(token%32)/16*1024+(token%16)*32;
      const uint64_t left_noc=source_tile+face_row,right_noc=left_noc+512;
      left_l1=row_scratch+(uint32_t(left_noc)&read_mask);
      right_l1=row_scratch+128+(uint32_t(right_noc)&read_mask);
      noc_async_read(left_noc,left_l1,32);noc_async_read(right_noc,right_l1,32);noc_async_read_barrier();
     }
     const uint32_t row_offset=row_major_output?0:(y/16)*1024+(y%16)*32;
     volatile uint32_t*left=reinterpret_cast<volatile uint32_t*>(tile+row_offset);
     volatile uint32_t*right=reinterpret_cast<volatile uint32_t*>(tile+row_offset+(row_major_output?32:512));
     volatile const uint32_t*left_source=reinterpret_cast<volatile const uint32_t*>(left_l1);
     volatile const uint32_t*right_source=reinterpret_cast<volatile const uint32_t*>(right_l1);
     for(uint32_t i=0;i<8;++i){left[i]=left_source[i];right[i]=right_source[i];}
     if(row_major_output){
      const uint64_t destination=get_noc_addr(first_row+(tape_output?epoch*rows:0),row_output)+column*64;
      ASSERT(((tile^uint32_t(destination))&write_mask)==0);
      noc_async_write(tile,destination,64);noc_async_write_barrier();
     }
    }
    if(!row_major_output){
     const uint32_t pages=(rows/32)*tile_columns;
     const uint64_t destination=get_noc_addr(job+(tape_output?epoch*pages:0),output);
     ASSERT(((tile^uint32_t(destination))&write_mask)==0);
     noc_async_write(tile,destination,2048);noc_async_write_barrier();
    }
   }
  }
 }else if(row_major_output){
  const InterleavedAddrGen<true> row_output={.bank_base_address=out_base,.page_size=width*2};
  for(uint32_t row=worker;row<rows;row+=workers){
   const uint32_t id_index=epoch*rows+row;
   const uint64_t id_noc=get_noc_addr(id_index/1024,ids)+(id_index%1024)*4;
   const uint32_t id_l1=meta+128+(uint32_t(id_noc)&read_mask);
   noc_async_read(id_noc,id_l1,4);noc_async_read_barrier();const uint32_t token=*reinterpret_cast<volatile uint32_t*>(id_l1);ASSERT(token<vocab);
   const uint64_t source_noc=get_noc_addr(token,weights),destination_noc=get_noc_addr(row+(tape_output?epoch*rows:0),row_output);
   for(uint32_t at=0;at<width*2;at+=4096){
    const uint32_t n=(width*2-at)<4096?(width*2-at):4096;
    const uint32_t data_l1=tile+(uint32_t(source_noc+at)&read_mask);
    ASSERT(((data_l1^uint32_t(destination_noc+at))&write_mask)==0);
    noc_async_read(source_noc+at,data_l1,n);noc_async_read_barrier();noc_async_write(data_l1,destination_noc+at,n);noc_async_write_barrier();
   }
  }
 }else{
 const uint32_t tile_columns=width/32,tiles=(rows/32)*tile_columns;
 for(uint32_t t=worker;t<tiles;t+=workers){
  const uint32_t first_row=(t/tile_columns)*32,first_col=(t%tile_columns)*32;
  for(uint32_t y=0;y<32;++y){
   const uint32_t id_index=epoch*rows+first_row+y;
   const uint64_t id_noc=get_noc_addr(id_index/1024,ids)+(id_index%1024)*4;
   const uint32_t id_l1=meta+128+(uint32_t(id_noc)&read_mask);
   noc_async_read(id_noc,id_l1,4);noc_async_read_barrier();const uint32_t token=*reinterpret_cast<volatile uint32_t*>(id_l1);ASSERT(token<vocab);
   const uint64_t source_noc=get_noc_addr(token,weights)+first_col*2;
   const uint32_t row_l1=row_scratch+(uint32_t(source_noc)&read_mask);
   noc_async_read(source_noc,row_l1,64);noc_async_read_barrier();
   const uint32_t top=(y/16)*1024+(y%16)*32;
   volatile uint32_t* left=reinterpret_cast<volatile uint32_t*>(tile+top);
   volatile uint32_t* right=reinterpret_cast<volatile uint32_t*>(tile+top+512);
   volatile const uint32_t* source=reinterpret_cast<volatile const uint32_t*>(row_l1);
   for(uint32_t i=0;i<8;++i){left[i]=source[i];right[i]=source[i+8];}
  }
  const uint32_t page=t+(tape_output?epoch*tiles:0);const uint64_t destination_noc=get_noc_addr(page,output);
  ASSERT(((tile^uint32_t(destination_noc))&write_mask)==0);
  noc_async_write(tile,destination_noc,2048);noc_async_write_barrier();
 }
 }
 cb_push_back(0,1);cb_wait_front(0,1);cb_pop_front(0,1);cb_push_back(1,1);cb_wait_front(1,1);cb_pop_front(1,1);
}
)KERNEL";
struct Module {
 std::unique_ptr<MeshWorkload> workload;KernelHandle kernel;uint32_t rows,width,vocab,epochs,id_stride_rows,id_offset_rows=0;bool window_tokens=false;MeshDevice*mesh;
 uint32_t weights,ids,counter=0,destination=0,exact_index=0,exact_rows=0;bool tape=false,tiled_weights=false;
 uint32_t input_window_control=0,input_window_epochs=0;
 void bind(uint32_t control,uint32_t out,bool tape_output,bool enabled,bool row_major_output=false){
  require(!input_window_epochs||(!tape_output&&input_window_control),"bounded input gather cannot retain horizon output tape");counter=control;destination=out;tape=tape_output;
  auto&program=workload->get_programs().begin()->second;const auto grid=mesh->compute_with_storage_grid_size();
  for(uint32_t y=0;y<grid.y;++y)for(uint32_t x=0;x<grid.x;++x){
   std::vector<uint32_t>args={weights,ids,counter,destination,rows,width,vocab,epochs,y*uint32_t(grid.x)+x,uint32_t(grid.x*grid.y),uint32_t(enabled),uint32_t(tape),uint32_t(row_major_output),uint32_t(tiled_weights),exact_index,exact_rows,id_stride_rows};
   if(window_tokens||input_window_epochs)args.push_back(id_offset_rows);
   if(input_window_epochs){args.push_back(input_window_control);args.push_back(input_window_epochs);}
   SetRuntimeArgs(program,kernel,CoreCoord{x,y},args);
  }
 }
 void enqueue(){EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*workload,false);}
};
class Lookup {
 MeshDevice*mesh;J manifest;std::shared_ptr<MeshBuffer> matrix,tokens,input_control_owner;
 std::vector<uint16_t> public_first_frame_words;
 Buffer* external_matrix=nullptr;std::shared_ptr<void> external_matrix_owner;
 std::shared_ptr<MeshBuffer> exact_row_index,exact_row_matrix;
 uint64_t exact_rows_count=0,original_negative_zero_words=0;
 uint32_t device_vocab=0;
 std::shared_ptr<MeshBuffer> reserve(uint64_t bytes,uint32_t page){DeviceLocalBufferConfig local;local.page_size=page;local.buffer_type=BufferType::DRAM;
  return MeshBuffer::create(ReplicatedBufferConfig{.size=bytes},local,mesh);}
public:
 uint32_t rows=0,width=0,vocab=0,epochs=0,token_stride_rows=0,input_window_epochs=0;uint64_t matrix_bytes=0,token_bytes=0;
 Lookup(MeshDevice*m,const std::string&path,const std::vector<uint32_t>*actual_ids=nullptr,uint64_t actual_epochs=0,uint64_t actual_token_stride_rows=0,uint32_t bounded_input_epochs=0,bool finite_public_rows=false):mesh(m){
  input_window_epochs=bounded_input_epochs;
  std::ifstream f(path);require(bool(f),"frozen lookup binding absent");f>>manifest;
  require((manifest.at("input_producer_contract")=="original_frozen_lookup_four_port_v1"||manifest.at("input_producer_contract")=="original-tt-lifted-ordinal-fp32-inputs-v1")&&manifest.at("expected_output_layout").at("dtype")=="BF16","CAPABILITY_GAP:unqualified input producer or lookup dtype");
  const bool public_inputs=actual_ids!=nullptr;
  require(public_inputs==(actual_epochs>0)&&actual_epochs<=16777216,"actual token tape update count");
  const auto&s=manifest.at("BF16_weight_slice");vocab=s.at("rows");width=s.at("columns");epochs=public_inputs?actual_epochs:manifest.at("steps").get<uint32_t>();
  const uint64_t physical_rows=manifest.at("geometry").at("B").get<uint64_t>()*manifest.at("geometry").at("S").get<uint64_t>();
  require(epochs>0&&(public_inputs||(epochs==4||epochs==24)),"lookup closed tape update count");
  require(!input_window_epochs||(public_inputs&&input_window_epochs<=epochs),"bounded tokens require actual public frames");
  require(!finite_public_rows||(public_inputs&&!input_window_epochs&&!actual_token_stride_rows),
   "compact frozen lookup requires a finite fixed-geometry actual token tape");
  const uint64_t storage_epochs=input_window_epochs?input_window_epochs:epochs;
  const uint64_t epoch_bound=public_inputs?storage_epochs:24;
  const uint64_t token_stride=actual_token_stride_rows?actual_token_stride_rows:physical_rows;
  require(token_stride>=physical_rows&&token_stride<=UINT32_MAX/epoch_bound&&
   (!actual_token_stride_rows||public_inputs),"lookup token index/stride overflow");
  rows=physical_rows;token_stride_rows=token_stride;
  require(vocab>0&&width>=32&&width%32==0&&rows>0&&rows%32==0,"lookup physical geometry");
  matrix_bytes=s.at("bytes");require(matrix_bytes==uint64_t(vocab)*width*2&&s.at("logical_row_bytes")==width*2,"frozen matrix physical row extent");
  const bool converted=manifest.contains("matrix_storage");
  if(converted)require(manifest.at("matrix_conversion")=="EXACT_EXISTING_lookup_tensor_TO_BFLOAT16_AT_PREPARATION"&&manifest.at("original_checkpoint_unchanged")==true,"unqualified lookup conversion");
  Mapping data(manifest.at(converted?"matrix_storage":"checkpoint").at("path"));const uint64_t offset=s.at("byte_offset");require(offset<=data.bytes&&matrix_bytes<=data.bytes-offset,"frozen matrix slice outside checkpoint");
  const uint64_t logical_token_bytes=uint64_t(storage_epochs)*token_stride_rows*4;token_bytes=((logical_token_bytes+4095)/4096)*4096;
  std::unique_ptr<Mapping> ids_file;std::vector<uint32_t> prepared_ids;
  const uint32_t*words=nullptr;
  if(public_inputs){
   require(actual_ids->size()==uint64_t(storage_epochs)*token_stride_rows,"actual provider token tape extent");
   prepared_ids=*actual_ids;prepared_ids.resize(token_bytes/4,0);words=prepared_ids.data();
  }else{
   ids_file=std::make_unique<Mapping>(manifest.at("integer_token_tape").at("path"));
   require(ids_file->bytes==token_bytes&&token_bytes%4096==0,"integer token tape physical extent");
   for(uint64_t i=logical_token_bytes;i<token_bytes;++i)require(static_cast<const uint8_t*>(ids_file->data)[i]==0,"nonzero unused token tape page tail");
   words=static_cast<const uint32_t*>(ids_file->data);
  }
  for(uint64_t i=0;i<uint64_t(storage_epochs)*token_stride_rows;++i)require(words[i]<vocab,"token outside original vocabulary");
  if(public_inputs){
   public_first_frame_words.resize(uint64_t(rows)*width);
   for(uint64_t row=0;row<rows;++row)std::memcpy(public_first_frame_words.data()+row*width,
    static_cast<const uint8_t*>(data.data)+offset+uint64_t(words[row])*width*2,uint64_t(width)*2);
   manifest["actual_provider_token_tape_bound"]=true;
   manifest["historical_token_tape_used_for_training"]=false;
   manifest["actual_public_update_count"]=epochs;
  }
  require(uint64_t(rows)*width/1024<=UINT32_MAX/epoch_bound&&width<=UINT32_MAX/2,"lookup tile/page extent overflow");
  device_vocab=vocab;
  const auto* matrix_source=static_cast<const uint8_t*>(data.data)+offset;
  std::vector<uint8_t> finite_rows;
  if(finite_public_rows&&s.value("row_major",false)){
   finite_rows=compact_finite_lookup_rows(matrix_source,vocab,width*2,mesh->num_dram_channels(),
    logical_token_bytes/4,prepared_ids,device_vocab);
   if(!finite_rows.empty()){
    matrix_source=finite_rows.data();matrix_bytes=finite_rows.size();
   }
  }
  matrix=reserve(matrix_bytes,width*2);tokens=reserve(token_bytes,4096);
  if(input_window_epochs){input_control_owner=reserve(32768,4096);std::vector<uint32_t> header(8192,0);header[0]=0x49313157u;header[1]=input_window_epochs;header[3]=input_window_epochs;header[4]=1;header[5]=1;tt::tt_metal::detail::WriteToBuffer(*input_control_owner->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(header.data()),32768));finish_uploads();}
  require(matrix->address()<=UINT32_MAX&&tokens->address()<=UINT32_MAX,"lookup device address overflow");
  tt::tt_metal::detail::WriteToBuffer(*matrix->get_reference_buffer(),ttsl::Span<const uint8_t>(matrix_source,matrix_bytes));
  tt::tt_metal::detail::WriteToBuffer(*tokens->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(words),token_bytes));
  // The caller drains uploads before these readonly mappings leave scope.
  finish_uploads();
  if(!finite_rows.empty()){
   manifest["finite_public_lookup_storage"]=J{{"original_vocab_rows",vocab},{"device_vocab_rows",device_vocab},
    {"logical_matrix_bytes",matrix_bytes},{"physical_matrix_bytes",
     matrix->get_reference_buffer()->aligned_size_per_bank()*mesh->num_dram_channels()},
    {"original_model_ids_and_checkpoint_unchanged",true}};
  }
 }
 void finish_uploads(){tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)),{});}
 // Called only by the bounded transport owner at completed input I/O. Raw
 // uint32 IDs are source-validated, not synthetic/padded numerical work.
 void upload_input_window_tokens(const std::vector<uint32_t>& words){
  require(input_window_epochs&&words.size()==uint64_t(input_window_epochs)*token_stride_rows,"bounded token owner extent");
  for(auto token:words)require(token<vocab,"bounded token outside original vocabulary");
  auto padded=words;padded.resize(token_bytes/4,0);
  tt::tt_metal::detail::WriteToBuffer(*tokens->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(padded.data()),token_bytes));
  finish_uploads();
 }
 std::unique_ptr<Module> module(uint32_t active_rows=0,uint32_t token_offset_rows=0,uint32_t input_control=0,bool bounded_input=true){
  const uint32_t selected_input_window_epochs=bounded_input?input_window_epochs:0;
  if(selected_input_window_epochs&&!input_control)input_control=input_control_owner->address();
  require(!selected_input_window_epochs||input_control,"bounded lookup needs actual epoch I/O window guard");
  if(!active_rows)active_rows=rows;
  require(active_rows>0&&active_rows<=rows&&active_rows%32==0,"lookup active geometry exceeds its token storage stride");
  const bool window_tokens=token_stride_rows!=rows||token_offset_rows!=0;
  require(uint64_t(token_offset_rows)+active_rows<=token_stride_rows,
   "lookup microbatch offset exceeds its pre-staged token window");
  auto p=CreateProgram();const auto grid=mesh->compute_with_storage_grid_size();CoreRange cores({0,0},{grid.x-1,grid.y-1});
  CreateCircularBuffer(p,cores,CircularBufferConfig(8192,{{0,tt::DataFormat::Float32}}).set_page_size(0,8192));
  CreateCircularBuffer(p,cores,CircularBufferConfig(4096,{{1,tt::DataFormat::Float32}}).set_page_size(1,4096));
  std::string code=gather_code;
  // Keep the accepted fixed-geometry kernel byte-for-byte. A shorter body
  // still indexes the shared token tape by its envelope stride, never by its
  // own active row count. Output work/extent remains the actual geometry.
  if(active_rows!=rows||window_tokens){
   const std::string marker="const uint32_t row_major_output=get_arg_val<uint32_t>(12);";
   const auto at=code.find(marker);require(at!=std::string::npos,"lookup kernel stride insertion marker changed");
   code.insert(at,"const uint32_t id_stride_rows=get_arg_val<uint32_t>(16);\n "+std::string(window_tokens?"const uint32_t id_offset_rows=get_arg_val<uint32_t>(17);\n ":""));
   for(const std::string original:{"id_index=epoch*rows+first_row+y","id_index=epoch*rows+row"}){
    std::string changed=original;changed.replace(changed.find("epoch*rows"),10,std::string("epoch*id_stride_rows")+(window_tokens?"+id_offset_rows":""));
    size_t found=0,count=0;
    while((found=code.find(original,found))!=std::string::npos){code.replace(found,original.size(),changed);found+=changed.size();++count;}
    require(count==(original.find("first_row")!=std::string::npos?2:1),"lookup source index proof changed");
   }
  }
  if(selected_input_window_epochs){
   // Normalize the three storage-only indexes even for fixed geometry. Epoch
   // remains untouched for all output, RNG and optimizer semantics.
   if(active_rows==rows&&!window_tokens){
    for(const auto& original:std::vector<std::pair<std::string,uint32_t>>{{"id_index=epoch*rows+first_row+y",2},{"id_index=epoch*rows+row",1}}){
     auto changed=original.first;changed.replace(changed.find("epoch*rows"),10,"input_slot*rows");size_t at=0,count=0;
     while((at=code.find(original.first,at))!=std::string::npos){code.replace(at,original.first.size(),changed);at+=changed.size();++count;}
     require(count==original.second,"bounded lookup original index proof changed");
    }
   }else{
    size_t at=0,count=0;const std::string old="id_index=epoch*id_stride_rows";
    while((at=code.find(old,at))!=std::string::npos){const std::string changed="id_index=input_slot*id_stride_rows";code.replace(at,old.size(),changed);at+=changed.size();++count;}
    require(count==3,"bounded lookup variable index proof changed");
   }
   native_input_window::replace_once(code,"ASSERT(epoch<epochs);","ASSERT(epoch<epochs);"+native_input_window::device_guard(18,19,"meta"));
  }
  auto k=CreateKernelFromString(p,code,cores,DataMovementConfig{.processor=DataMovementProcessor::RISCV_0,.noc=NOC::NOC_0});
  auto value=std::make_unique<Module>();value->mesh=mesh;value->kernel=k;value->rows=active_rows;value->id_stride_rows=token_stride_rows;value->id_offset_rows=token_offset_rows;value->window_tokens=window_tokens;value->input_window_control=input_control;value->input_window_epochs=selected_input_window_epochs;value->width=width;value->vocab=device_vocab;value->epochs=epochs;value->weights=matrix_address();value->tiled_weights=external_matrix!=nullptr;value->ids=tokens->address();value->exact_index=exact_row_index?exact_row_index->address():0;value->exact_rows=exact_row_matrix?exact_row_matrix->address():0;
  value->workload=std::make_unique<MeshWorkload>();value->workload->add_program(MeshCoordinateRange(MeshCoordinate(0,0),MeshCoordinate(0,0)),std::move(p));return value;
 }
 void share_source_exact_tiled_matrix(Buffer* source,std::shared_ptr<void> owner,Module& target,bool packed_storage=false){
  require(source&&owner&&!external_matrix&&matrix&&device_vocab==vocab,
   "one independently owned uncompressed external source matrix required");
  require(mesh->num_devices()==1,"shared lookup source requires one actual selected physical member");
  const bool mesh_root=source->device()==mesh;
  const bool physical_member=source->device()==mesh->get_device(size_t(0),size_t(0));
  require((mesh_root||physical_member)&&source->buffer_type()==BufferType::DRAM&&source->buffer_layout()==TensorMemoryLayout::INTERLEAVED,
   "shared lookup source must be this mesh root or its sole selected physical member, in interleaved DRAM");
  require(vocab%32==0&&width%32==0&&source->page_size()==2048&&source->size()==matrix_bytes&&
   source->aligned_size_per_bank()*mesh->num_dram_channels()==matrix_bytes&&source->root_buffer_region().offset==0,
   "shared lookup requires the full original tiled source extent without a subview or padding assumption");
  require(source->address()<=UINT32_MAX&&target.mesh==mesh&&target.width==width&&target.vocab==vocab,
   "external matrix/module geometry mismatch");
  // The old row-major source may still have outstanding warmup reads. A real
  // completion is mandatory before replacing its owner, outside training.
  Mapping original_data(manifest.at("matrix_storage").at("path"));
  const uint64_t original_offset=manifest.at("BF16_weight_slice").at("byte_offset");
  require((!packed_storage&&original_offset==0&&original_data.bytes==matrix_bytes)||
   (packed_storage&&original_offset<=original_data.bytes&&matrix_bytes<=original_data.bytes-original_offset),
   "exact frozen rows require the full original BF16 extent");
  const auto* original_words=static_cast<const uint8_t*>(original_data.data)+original_offset;
  std::vector<uint32_t> index(vocab,0);std::vector<uint8_t> literal_rows;
  for(uint64_t row=0;row<vocab;++row){bool needs_original=false;
   for(uint64_t column=0;column<width;++column){uint16_t bits;std::memcpy(&bits,original_words+(row*width+column)*2,2);
    if(bits==0x8000u){needs_original=true;++original_negative_zero_words;}}
   if(needs_original){require(exact_rows_count<UINT32_MAX,"exact frozen row index overflow");index[row]=uint32_t(++exact_rows_count);
    const auto* begin=original_words+row*width*2;literal_rows.insert(literal_rows.end(),begin,begin+width*2);}
  }
  if(exact_rows_count){
   const uint64_t index_bytes=(uint64_t(vocab)*4+32767)/32768*32768;
   const uint64_t literal_bytes=(exact_rows_count+7)/8*8*uint64_t(width)*2;
   require(index_bytes+literal_bytes<matrix_bytes,"FROZEN_EXACT_ROW_TRANSPORT_HAS_NO_MEMORY_SAVING;KEEP_UNSHARED_SOURCE");
   index.resize(index_bytes/4,0);literal_rows.resize(literal_bytes,0);
   exact_row_index=reserve(index_bytes,4096);exact_row_matrix=reserve(literal_bytes,width*2);
   tt::tt_metal::detail::WriteToBuffer(*exact_row_index->get_reference_buffer(),ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(index.data()),index_bytes));
   tt::tt_metal::detail::WriteToBuffer(*exact_row_matrix->get_reference_buffer(),ttsl::Span<const uint8_t>(literal_rows.data(),literal_bytes));
   target.exact_index=exact_row_index->address();target.exact_rows=exact_row_matrix->address();
  }
  finish_uploads();external_matrix_owner=std::move(owner);external_matrix=source;
  target.weights=source->address();target.tiled_weights=true;matrix.reset();
 }
 uint32_t matrix_address()const{return external_matrix?external_matrix->address():matrix->address();}uint32_t token_address()const{return tokens->address();}
 uint64_t input_token_physical_bytes()const{return tokens->get_backing_buffer()->aligned_size_per_bank()*mesh->num_dram_channels();}
 std::shared_ptr<MeshBuffer> shared_input_control()const{return input_control_owner;}
 uint64_t frame_bytes(uint32_t active_rows=0)const{require(!active_rows||(active_rows<=rows&&active_rows%32==0),"lookup frame geometry");return uint64_t(active_rows?active_rows:rows)*width*2;}
 void refresh_module_sources(Module& target){
  require(target.mesh==mesh&&target.width==width&&target.vocab==vocab&&target.epochs==epochs&&target.rows>0&&target.rows<=rows&&target.id_stride_rows==token_stride_rows&&uint64_t(target.id_offset_rows)+target.rows<=token_stride_rows,"lookup variant source ownership mismatch");
  target.weights=matrix_address();target.ids=tokens->address();target.tiled_weights=external_matrix!=nullptr;
  target.exact_index=exact_row_index?exact_row_index->address():0;target.exact_rows=exact_row_matrix?exact_row_matrix->address():0;
 }
 std::vector<uint16_t> take_public_first_frame_words(uint32_t active_rows=0){
  if(!active_rows)active_rows=rows;
  require(active_rows>0&&active_rows<=rows&&public_first_frame_words.size()==uint64_t(rows)*width,"actual provider first-frame words missing");
  public_first_frame_words.resize(uint64_t(active_rows)*width);return std::move(public_first_frame_words);
 }
 const J& specification()const{return manifest;}
 uint64_t exact_row_physical_bytes()const{uint64_t total=0;for(const auto&b:{exact_row_index,exact_row_matrix})if(b)total+=b->get_backing_buffer()->aligned_size_per_bank()*mesh->num_dram_channels();return total;}
 J exact_row_summary()const{return J{{"contract","ORIGINAL_BF16_SIGNED_ZERO_ROWS_INTEGER_TRANSPORT_V1"},{"original_negative_zero_words",original_negative_zero_words},{"original_rows_retained",exact_rows_count},{"additional_physical_bytes",exact_row_physical_bytes()},{"original_shared_head_table_not_modified",true},{"no_floating_point_operations",true}};}
 bool sources_overlap(uint32_t base,uint64_t perbank)const{for(const auto*s:{external_matrix?external_matrix:matrix->get_backing_buffer(),tokens->get_backing_buffer(),exact_row_index?exact_row_index->get_backing_buffer():nullptr,exact_row_matrix?exact_row_matrix->get_backing_buffer():nullptr})if(s){const auto extent=s->aligned_size_per_bank();if(uint64_t(base)<uint64_t(s->address())+extent&&s->address()<uint64_t(base)+perbank)return true;}return false;}
};
}

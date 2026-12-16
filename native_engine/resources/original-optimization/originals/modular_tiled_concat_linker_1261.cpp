// Replace ONE geometry-qualified transport op. All original bytes are retained.
#include "qualified_schema_ordered_002.h"
#include "modular_flatbuffer_raw_copy_003.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstring>
namespace nn=tt::target::ttnn;
using Bytes=std::vector<uint8_t>;using namespace flatbuffers;
static void need(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
static Bytes read(const char* path){std::ifstream f(path,std::ios::binary);need(bool(f),"missing input");return Bytes(std::istreambuf_iterator<char>(f),{});}
static const nn::TTNNBinary* verified(const Bytes& b){Verifier v(b.data(),b.size());need(nn::VerifySizePrefixedTTNNBinaryBuffer(v),"invalid schema");auto* r=nn::GetSizePrefixedTTNNBinary(b.data());need(r->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","schema identity mismatch");return r;}
static uint8_t* field(uint8_t* t,voffset_t key){auto* v=t-ReadScalar<soffset_t>(t);need(key<ReadScalar<voffset_t>(v),"missing relocation field");auto n=ReadScalar<voffset_t>(v+key);need(n!=0,"absent relocation field");return t+n;}
static void known(const void* p,voffset_t last){auto* t=static_cast<const uint8_t*>(p);auto* v=t-ReadScalar<soffset_t>(t);need(ReadScalar<voffset_t>(v)<=last+2,"unknown header field");}
static std::vector<int32_t> shape(const nn::TensorRef* t){auto* d=t->desc();return {d->shape()->begin(),d->shape()->end()};}
static void tiled(const nn::TensorRef* t){
 auto* d=t->desc();auto* m=d->layout()->memory_desc();auto* c=m->memory_config();
 need(m->data_type()==tt::target::DataType::BFloat16&&m->storage_type()==nn::StorageType::Device,"BF16 device input required");
 need(m->tile_shape()->x()==32&&m->tile_shape()->y()==32,"Tile32 required");
 need(c->buffer_type()==tt::target::BufferType::DRAM&&c->tensor_memory_layout()==nn::TensorMemoryLayout::Interleaved,"interleaved DRAM required");
 need(d->mesh_shape()->size()==2&&d->mesh_shape()->Get(0)==1&&d->mesh_shape()->Get(1)==1,"single mesh required");
}
struct TableRel{uoffset_t owner;voffset_t key;size_t old;};
struct VectorRel{uoffset_t owner;size_t index,old;};
int main(int argc,char** argv){try{
 need(argc==6,"usage: linker schema original output operation_index transport_image");
 initialize_raw_schema(argv[1]);Bytes original=read(argv[2]),transport=read(argv[5]);
 auto* root=verified(original);auto* tr=verified(transport);need(root->programs()->size()==1&&tr->programs()->size()==1,"single public program required");
 auto* p=root->programs()->Get(0);known(root,nn::TTNNBinary::VT_PROGRAMS);known(p,nn::Program::VT_SEMAPHORE_INPUTS);
 need(!p->private_()&&p->mesh_shape()->x()==1&&p->mesh_shape()->y()==1,"single public mesh required");
 size_t selected=std::stoul(argv[4]);need(selected<p->operations()->size(),"operation index out of bounds");
 auto* concat=p->operations()->Get(selected)->type_as_ConcatOp();need(concat&&concat->dim()==1,"2D column concat required");
 auto* out=concat->out();tiled(out);auto dims=shape(out);need(dims.size()==2&&dims[0]>0&&dims[0]%32==0,"tiled rows required");
 need(concat->inputs()->size()>=2&&concat->inputs()->size()<=16,"input count bound");
 uint64_t columns=0;bool unaligned=false;
 for(auto* t:*concat->inputs()){
  tiled(t);auto s=shape(t);need(s.size()==2&&s[0]==dims[0]&&s[1]>0,"input shape mismatch");
  need(t->global_id()!=out->global_id(),"in-place concat forbidden");columns+=s[1];unaligned|=s[1]%32!=0;
 }
 need(columns==uint64_t(dims[1])&&unaligned,"only awkward-seam concat selected");
 const tt::target::DeviceRef* device=nullptr;
 for(size_t i=0;i<selected;++i)if(auto* d=p->operations()->Get(i)->type_as_GetDeviceOp()){device=d->out();break;}
 need(device,"missing preceding logical device");
 const nn::GenericOp* g=nullptr;
 for(auto* o:*tr->programs()->Get(0)->operations())if(auto* q=o->type_as_GenericOp()){need(!g,"multiple transport ops");g=q;}
 need(g&&g->program_as_ProgramDescriptor()&&g->io_tensors()->size()==concat->inputs()->size()+1,"transport descriptor/arity");
 need(g->additional_args()->size()==0&&g->additional_args_type()->size()==0,"extra transport arguments forbidden");
 for(size_t i=0;i<concat->inputs()->size();++i)need(shape(g->io_tensors()->Get(i))==shape(concat->inputs()->Get(i)),"transport input shape mismatch");
 need(shape(g->io_tensors()->Get(concat->inputs()->size()))==dims,"transport output shape mismatch");
 auto oldpos=[&](const void* q){auto at=static_cast<const uint8_t*>(q)-original.data();need(at>=0&&size_t(at)<original.size(),"old reference outside image");return size_t(at);};
 FlatBufferBuilder b;b.ForceDefaults(true);std::vector<TableRel> tables;std::vector<VectorRel> vectors;
 auto fake=Offset<nn::TensorRef>(1);auto newop=[&](nn::OpType type,Offset<void> payload){return nn::CreateOperation(b,type,payload,b.CreateString("experimental tiled word concat"),b.CreateString("generic-row-column-geometry-v1"));};
 std::vector<int64_t> dimensions(dims.begin(),dims.end());auto output_shape=b.CreateVector(dimensions);
 auto empty=nn::CreateEmptyOp(b,Offset<tt::target::DeviceRef>(1),output_shape,tt::target::DataType::BFloat16,tt::target::TensorLayout::Tile,Offset<nn::MemoryConfig>(1),fake);
 tables.push_back({empty.o,nn::EmptyOp::VT_DEVICE,oldpos(device)});
 tables.push_back({empty.o,nn::EmptyOp::VT_MEMCFG,oldpos(out->desc()->layout()->memory_desc()->memory_config())});
 tables.push_back({empty.o,nn::EmptyOp::VT_OUT,oldpos(out)});
 auto empty_op=newop(nn::OpType::EmptyOp,empty.Union());
 auto ios=b.CreateVector(std::vector<Offset<nn::TensorRef>>(concat->inputs()->size()+1,fake));
 for(size_t i=0;i<concat->inputs()->size();++i)vectors.push_back({ios.o,i,oldpos(concat->inputs()->Get(i))});
 vectors.push_back({ios.o,concat->inputs()->size(),oldpos(out)});
 auto descriptor=raw_copy<nn::ProgramDescriptor>(b,"tt.target.ttnn.ProgramDescriptor",g->program_as_ProgramDescriptor());
 auto generic=nn::CreateGenericOp(b,ios,b.CreateVector(std::vector<nn::ArgRef>{}),b.CreateVector(std::vector<Offset<void>>{}),nn::ProgramType::ProgramDescriptor,descriptor.Union());
 auto generic_op=newop(nn::OpType::GenericOp,generic.Union());
 auto inputs=b.CreateVector(std::vector<Offset<nn::TensorRef>>(p->inputs()->size(),fake));
 auto outputs=b.CreateVector(std::vector<Offset<nn::TensorRef>>(p->outputs()->size(),fake));
 for(size_t i=0;i<p->inputs()->size();++i)vectors.push_back({inputs.o,i,oldpos(p->inputs()->Get(i))});
 for(size_t i=0;i<p->outputs()->size();++i)vectors.push_back({outputs.o,i,oldpos(p->outputs()->Get(i))});
 std::vector<Offset<nn::Operation>> ops;std::vector<std::pair<size_t,size_t>> retained;
 for(size_t i=0;i<p->operations()->size();++i){if(i==selected){ops.push_back(empty_op);ops.push_back(generic_op);}else{retained.emplace_back(i,ops.size());ops.push_back(Offset<nn::Operation>(1));}}
 auto operations=b.CreateVector(ops);for(auto [oldi,newi]:retained)vectors.push_back({operations.o,newi,oldpos(p->operations()->Get(oldi))});
 auto program=nn::CreateProgram(b,b.CreateString(p->name()),inputs,outputs,operations,p->dylibs()?Offset<Vector<Offset<tt::target::DynamicLib>>>(1):0,p->debug_info()?Offset<tt::target::DebugInfo>(1):0,p->private_(),p->mesh_shape(),p->semaphore_inputs()?Offset<Vector<Offset<nn::GlobalSemaphoreRef>>>(1):0);
 if(p->dylibs())tables.push_back({program.o,nn::Program::VT_DYLIBS,oldpos(p->dylibs())});
 if(p->debug_info())tables.push_back({program.o,nn::Program::VT_DEBUG_INFO,oldpos(p->debug_info())});
 if(p->semaphore_inputs())tables.push_back({program.o,nn::Program::VT_SEMAPHORE_INPUTS,oldpos(p->semaphore_inputs())});
 auto programs=b.CreateVector(std::vector<Offset<nn::Program>>{program});
 auto result=nn::CreateTTNNBinary(b,root->version(),b.CreateString(root->schema_hash()),b.CreateString(root->ttmlir_git_hash()),Offset<tt::target::SystemDesc>(1),root->mlir()?Offset<tt::target::MLIR>(1):0,programs);
 tables.push_back({result.o,nn::TTNNBinary::VT_SYSTEM_DESC,oldpos(root->system_desc())});if(root->mlir())tables.push_back({result.o,nn::TTNNBinary::VT_MLIR,oldpos(root->mlir())});
 nn::FinishSizePrefixedTTNNBinaryBuffer(b,result);size_t prefix=b.GetSize(),shift=(prefix+63)/64*64;
 Bytes composed(b.GetBufferPointer(),b.GetBufferPointer()+prefix);composed.resize(shift,0);composed.insert(composed.end(),original.begin(),original.end());
 auto patch=[&](uint8_t* slot,size_t old){size_t from=slot-composed.data(),to=shift+old;need(to>from&&to-from<=UINT32_MAX,"forward offset bound");WriteScalar(slot,uint32_t(to-from));};
 for(auto& v:tables)patch(field(composed.data()+prefix-v.owner,v.key),v.old);
 for(auto& v:vectors)patch(composed.data()+prefix-v.owner+4+v.index*4,v.old);
 need(composed.size()-4<=UINT32_MAX,"size bound");WriteScalar(composed.data(),uint32_t(composed.size()-4));
 need(std::memcmp(composed.data()+shift,original.data(),original.size())==0,"original bytes changed");verified(composed);
 need(!std::filesystem::exists(argv[3]),"immutable output exists");std::ofstream f(argv[3],std::ios::binary);f.write(reinterpret_cast<const char*>(composed.data()),composed.size());need(bool(f),"output failure");
 std::cout<<"{\"status\":\"LOSSLESS_TILED_CONCAT_LINK_HOST_PASS_DEVICE_PENDING\",\"original_payload_offset\":"<<shift<<",\"original_bytes\":"<<original.size()<<",\"new_operations\":"<<ops.size()<<",\"replaced_operation\":"<<selected<<",\"all_original_bytes_preserved\":true,\"no_original_math_table_reencoding\":true}\n";return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}

// Lossless serialized IR composition, NOT runtime/ELF patching.
// Every original byte is appended unchanged; new prefix references old objects.
#include "qualified_schema_ordered_002.h"
#include "raw_copy.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <cstring>
namespace nn=tt::target::ttnn;
using Bytes=std::vector<uint8_t>;using namespace flatbuffers;
static void need(bool x,const char *s){if(!x)throw std::runtime_error(s);}
static Bytes read(const char *p){std::ifstream f(p,std::ios::binary);need(bool(f),"missing input");return Bytes(std::istreambuf_iterator<char>(f),{});}
static const nn::TTNNBinary *verified(const Bytes &b){Verifier v(b.data(),b.size());need(nn::VerifySizePrefixedTTNNBinaryBuffer(v),"schema verifier failed");auto *x=nn::GetSizePrefixedTTNNBinary(b.data());need(x->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","schema hash mismatch");return x;}
static uint8_t *field(uint8_t *table,voffset_t key){auto *vt=table-ReadScalar<soffset_t>(table);need(key<ReadScalar<voffset_t>(vt),"missing relocation field");auto n=ReadScalar<voffset_t>(vt+key);need(n!=0,"absent relocation field");return table+n;}
static void header_known(const void *p,voffset_t max){auto *t=static_cast<const uint8_t*>(p);auto *vt=t-ReadScalar<soffset_t>(t);need(ReadScalar<voffset_t>(vt)<=max+2,"unknown root/program header field;fail closed");}
static std::vector<int32_t> shape(const nn::TensorDesc *d){return {d->shape()->begin(),d->shape()->end()};}
struct TableRel{uoffset_t owner;voffset_t key;size_t old;};
struct VectorRel{uoffset_t vector;size_t index,old;};
struct Selected{size_t port,conversion,retirement;const nn::ToLayoutOp *old;Offset<nn::TensorRef> input;};
int main(int argc,char **argv){
 try{
  need(argc>=7 && (argc-5)%2==0,"usage: tool schema original output fresh_device_id port normalization_image [port normalization_image...]");
  initialize_raw_schema(argv[1]);Bytes original=read(argv[2]);auto *root=verified(original);
  need(root->programs()->size()>0,"primary program is missing");auto *p=root->programs()->Get(0);
  header_known(root,nn::TTNNBinary::VT_PROGRAMS);header_known(p,nn::Program::VT_SEMAPHORE_INPUTS);
  need(!p->private_() && p->mesh_shape() && p->mesh_shape()->x()==1 && p->mesh_shape()->y()==1,"single public mesh required");
  const uint32_t device_id=std::stoul(argv[4]);
  auto oldpos=[&](const void *q){auto x=static_cast<const uint8_t*>(q)-original.data();need(x>=0 && size_t(x)<original.size(),"old reference outside image");return size_t(x);};
  FlatBufferBuilder b;b.ForceDefaults(true);
  std::vector<TableRel> tr;std::vector<VectorRel> vr;
  const auto fakeRef=Offset<nn::TensorRef>(1);const auto fakeDesc=Offset<nn::TensorDesc>(1);
  std::map<size_t,Selected> selected;std::map<size_t,std::vector<Offset<nn::Operation>>> replacements;
  auto newOperation=[&](nn::OpType type,Offset<void> payload,const char *description){return nn::CreateOperation(b,type,payload,b.CreateString(description),b.CreateString("experimental-normalized-port-v1"));};
  auto device=tt::target::CreateDeviceRef(b,device_id);const tt::target::Dim2d mesh(1,1),offset(0,0);
  auto chips=b.CreateVector(std::vector<uint32_t>{0});
  auto getDevice=nn::CreateGetDeviceOp(b,&mesh,&offset,chips,device);
  const auto deviceOp=newOperation(nn::OpType::GetDeviceOp,getDevice.Union(),"filtered logical mesh;not a physical device selector");
  for(int arg=5;arg<argc;arg+=2){
   size_t port=std::stoul(argv[arg]);need(port<p->inputs()->size() && !selected.count(port),"input range/duplicate");
   auto *input=p->inputs()->Get(port);need(input->global_id()!=device_id,"fresh device ID collides with input");
   size_t ci=SIZE_MAX,di=SIZE_MAX;const nn::ToLayoutOp *conversion=nullptr;
   for(size_t i=0;i<p->operations()->size();++i){auto *op=p->operations()->Get(i);
    if(auto *c=op->type_as_ToLayoutOp();c && c->in()->global_id()==input->global_id()){
     need(!conversion,"multiple root conversions");conversion=c;ci=i;
    }
    if(auto *d=op->type_as_DeallocateOp();d && d->in()->global_id()==input->global_id()){
     need(di==SIZE_MAX && !d->force(),"ambiguous/forced root retirement");di=i;
    }
   }
   need(conversion && ci<di,"missing ordered root conversion/retirement");
   need(conversion->layout()==tt::target::TensorLayout::Tile && !conversion->dtype().has_value(),"not a same-dtype Tile root");
   auto *target=conversion->out();auto *desc=target->desc();auto *memory=desc->layout()->memory_desc();
   need(memory->data_type()==tt::target::DataType::BFloat16 && memory->storage_type()==nn::StorageType::Device,"Device BF16 required");
   need(memory->tile_shape()->x()==32 && memory->tile_shape()->y()==32,"tile32 required");
   auto dims=shape(desc);need(dims==shape(input->desc()) && dims.size()>=2 && dims[dims.size()-1]%32==0 && dims[dims.size()-2]%32==0,"aligned same-shape port required");
   auto typed=nn::CreateTensorRef(b,input->global_id(),fakeDesc);tr.push_back({typed.o,nn::TensorRef::VT_DESC,oldpos(desc)});
   std::vector<int64_t> dimensions(dims.begin(),dims.end());auto emptyShape=b.CreateVector(dimensions);
   auto empty=nn::CreateEmptyOp(b,device,emptyShape,tt::target::DataType::BFloat16,tt::target::TensorLayout::Tile,Offset<nn::MemoryConfig>(1),fakeRef);
   tr.push_back({empty.o,nn::EmptyOp::VT_MEMCFG,oldpos(memory->memory_config())});tr.push_back({empty.o,nn::EmptyOp::VT_OUT,oldpos(target)});
   auto emptyOp=newOperation(nn::OpType::EmptyOp,empty.Union(),"fresh private original Tile output allocation");
   Bytes normalBytes=read(argv[arg+1]);auto *normal=verified(normalBytes);need(normal->programs()->size()==1,"normalizer program count");
   auto *np=normal->programs()->Get(0);const nn::GenericOp *ng=nullptr;
   for(auto *op:*np->operations())if(auto *g=op->type_as_GenericOp()){need(!ng,"multiple normalizer GenericOps");ng=g;}
   need(ng && ng->program_as_ProgramDescriptor() && ng->io_tensors()->size()==2,"normalizer descriptor/ports");
   need(shape(ng->io_tensors()->Get(0)->desc())==dims && shape(ng->io_tensors()->Get(1)->desc())==dims,"normalizer physical geometry mismatch");
   need(ng->additional_args()->size()==0 && ng->additional_args_type()->size()==0,"normalizer extra args forbidden");
   auto descriptor=raw_copy<nn::ProgramDescriptor>(b,"tt.target.ttnn.ProgramDescriptor",ng->program_as_ProgramDescriptor());
   auto ios=b.CreateVector(std::vector<Offset<nn::TensorRef>>{typed,fakeRef});vr.push_back({ios.o,1,oldpos(target)});
   auto kinds=b.CreateVector(std::vector<nn::ArgRef>{});auto args=b.CreateVector(std::vector<Offset<void>>{});
   auto generic=nn::CreateGenericOp(b,ios,kinds,args,nn::ProgramType::ProgramDescriptor,descriptor.Union());
   auto genericOp=newOperation(nn::OpType::GenericOp,generic.Union(),"qualified SDK BF16 copy/pack normalization;independent private storage");
   auto retire=nn::CreateDeallocateOp(b,typed,false);auto retireOp=newOperation(nn::OpType::DeallocateOp,retire.Union(),"preserve force=false typed-input retirement");
   replacements.emplace(ci,std::vector<Offset<nn::Operation>>{emptyOp,genericOp});replacements.emplace(di,std::vector<Offset<nn::Operation>>{retireOp});
   selected.emplace(port,Selected{port,ci,di,conversion,typed});
  }
  need(!selected.empty(),"no selected ports");
  std::vector<Offset<nn::TensorRef>> ins(p->inputs()->size(),fakeRef),outs(p->outputs()->size(),fakeRef);
  for(auto &[port,s]:selected)ins[port]=s.input;
  auto inputs=b.CreateVector(ins),outputs=b.CreateVector(outs);
  for(size_t i=0;i<ins.size();++i)if(!selected.count(i))vr.push_back({inputs.o,i,oldpos(p->inputs()->Get(i))});
  for(size_t i=0;i<outs.size();++i)vr.push_back({outputs.o,i,oldpos(p->outputs()->Get(i))});
  std::vector<Offset<nn::Operation>> ops;std::vector<std::pair<size_t,size_t>> retained;
  ops.push_back(deviceOp);
  for(size_t i=0;i<p->operations()->size();++i){auto found=replacements.find(i);
   if(found!=replacements.end())ops.insert(ops.end(),found->second.begin(),found->second.end());
   else{retained.emplace_back(i,ops.size());ops.push_back(Offset<nn::Operation>(1));}
  }
  auto operations=b.CreateVector(ops);for(auto [oldIndex,newIndex]:retained)vr.push_back({operations.o,newIndex,oldpos(p->operations()->Get(oldIndex))});
  auto program=nn::CreateProgram(b,b.CreateString(p->name()),inputs,outputs,operations,
   p->dylibs()?Offset<Vector<Offset<tt::target::DynamicLib>>>(1):0,
   p->debug_info()?Offset<tt::target::DebugInfo>(1):0,p->private_(),p->mesh_shape(),
   p->semaphore_inputs()?Offset<Vector<Offset<nn::GlobalSemaphoreRef>>>(1):0);
  if(p->dylibs())tr.push_back({program.o,nn::Program::VT_DYLIBS,oldpos(p->dylibs())});
  if(p->debug_info())tr.push_back({program.o,nn::Program::VT_DEBUG_INFO,oldpos(p->debug_info())});
  if(p->semaphore_inputs())tr.push_back({program.o,nn::Program::VT_SEMAPHORE_INPUTS,oldpos(p->semaphore_inputs())});
  std::vector<Offset<nn::Program>> programRoots(root->programs()->size(), Offset<nn::Program>(1));
  programRoots[0]=program;
  auto programs=b.CreateVector(programRoots);
  for(size_t i=1;i<programRoots.size();++i)vr.push_back({programs.o,i,oldpos(root->programs()->Get(i))});
  auto result=nn::CreateTTNNBinary(b,root->version(),b.CreateString(root->schema_hash()),b.CreateString(root->ttmlir_git_hash()),
   Offset<tt::target::SystemDesc>(1),root->mlir()?Offset<tt::target::MLIR>(1):0,programs);
  tr.push_back({result.o,nn::TTNNBinary::VT_SYSTEM_DESC,oldpos(root->system_desc())});
  if(root->mlir())tr.push_back({result.o,nn::TTNNBinary::VT_MLIR,oldpos(root->mlir())});
  nn::FinishSizePrefixedTTNNBinaryBuffer(b,result);const size_t prefixBytes=b.GetSize(),shift=(prefixBytes+63)/64*64;
  Bytes composed(b.GetBufferPointer(),b.GetBufferPointer()+prefixBytes);composed.resize(shift,0);composed.insert(composed.end(),original.begin(),original.end());
  auto patch=[&](uint8_t *slot,size_t old){size_t at=slot-composed.data(),to=shift+old;need(to>at && to-at<=UINT32_MAX,"relocation must be a forward32-bit offset");WriteScalar(slot,uint32_t(to-at));};
  for(auto &r:tr)patch(field(composed.data()+prefixBytes-r.owner,r.key),r.old);
  for(auto &r:vr){auto *vector=composed.data()+prefixBytes-r.vector;patch(vector+4+r.index*4,r.old);}
  need(composed.size()-4<=UINT32_MAX,"size prefix overflow");WriteScalar(composed.data(),uint32_t(composed.size()-4));
  need(std::memcmp(composed.data()+shift,original.data(),original.size())==0,"original payload changed");
  auto *checked=verified(composed);need(checked->programs()->Get(0)->operations()->size()==ops.size(),"operation count changed");
  need(checked->programs()->size()==root->programs()->size(),"program root count changed");
  for(size_t i=1;i<programRoots.size();++i)
   need(checked->programs()->Get(i)==reinterpret_cast<const nn::Program *>(composed.data()+shift+oldpos(root->programs()->Get(i))),
        "retained program root was not preserved verbatim");
  need(!std::filesystem::exists(argv[3]),"immutable output already exists");std::ofstream output(argv[3],std::ios::binary);output.write(reinterpret_cast<const char*>(composed.data()),composed.size());need(bool(output),"write failed");
  std::cout<<"{\"status\":\"LOSSLESS_NORMALIZED_PREFIX_LINK_HOST_PASS_NOT_DEVICE_ACCEPTANCE\",\"original_bytes\":"<<original.size()
   <<",\"prefix_bytes\":"<<prefixBytes<<",\"original_payload_offset\":"<<shift<<",\"total_bytes\":"<<composed.size()
   <<",\"all_original_bytes_preserved\":true,\"old_operations\":"<<p->operations()->size()<<",\"new_operations\":"<<ops.size()
   <<",\"selected_ports\":"<<selected.size()<<",\"retained_original_operation_addresses\":[";
  for(size_t i=0;i<retained.size();++i){if(i)std::cout<<",";auto [oldIndex,newIndex]=retained[i];std::cout<<"{\"old_index\":"<<oldIndex<<",\"new_index\":"<<newIndex<<",\"original_offset\":"<<oldpos(p->operations()->Get(oldIndex))<<"}";}
  std::cout<<"],\"no_original_math_table_reencoding\":true,\"new_private_copy_normalization_ops\":true}\n";return 0;
 }catch(const std::exception &e){std::cerr<<e.what()<<"\n";return 1;}
}

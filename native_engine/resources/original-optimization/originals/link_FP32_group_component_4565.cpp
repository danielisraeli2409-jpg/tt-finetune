// Insert one checked resident region; retain original scalar/operation bytes.
// Original root I/O, all checkpoint products, and non-target math stay intact.
#include "qualified_schema_ordered_002.h"
#include "modular_flatbuffer_raw_copy_003.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstring>
#include <set>
#include <map>
namespace nn=tt::target::ttnn;using J=nlohmann::json;using Bytes=std::vector<uint8_t>;using namespace flatbuffers;
static void need(bool x,const char*s){if(!x)throw std::runtime_error(s);}
static Bytes read(const char*p){std::ifstream f(p,std::ios::binary);need(bool(f),"missing input");return Bytes(std::istreambuf_iterator<char>(f),{});}
static const nn::TTNNBinary* verified(const Bytes&v){Verifier z(v.data(),v.size());need(nn::VerifySizePrefixedTTNNBinaryBuffer(z),"schema verification");auto*r=nn::GetSizePrefixedTTNNBinary(v.data());need(r->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","qualified schema identity");return r;}
static uint8_t* field(uint8_t*t,voffset_t key){auto*v=t-ReadScalar<soffset_t>(t);need(key<ReadScalar<voffset_t>(v),"unknown relocation field");auto n=ReadScalar<voffset_t>(v+key);need(n,"absent relocation field");return t+n;}
static void known(const void*p,voffset_t last){auto*t=static_cast<const uint8_t*>(p);auto*v=t-ReadScalar<soffset_t>(t);need(ReadScalar<voffset_t>(v)<=last+2,"unknown header field");}
static std::vector<int32_t> shape(const nn::TensorRef*t){auto*v=t->desc()->shape();return{v->begin(),v->end()};}
static void tiled(const nn::TensorRef*t){auto*d=t->desc();auto*m=d->layout()->memory_desc();auto*c=m->memory_config();need(m->data_type()==tt::target::DataType::Float32&&m->storage_type()==nn::StorageType::Device,"FP32 device port");need(m->tile_shape()->x()==32&&m->tile_shape()->y()==32&&c&&c->buffer_type()==tt::target::BufferType::DRAM&&c->tensor_memory_layout()==nn::TensorMemoryLayout::Interleaved,"interleaved tiled DRAM");need(d->mesh_shape()->size()==2&&d->mesh_shape()->Get(0)==1&&d->mesh_shape()->Get(1)==1,"single mesh port");}
struct TableRel{uoffset_t owner;voffset_t key;size_t old;};struct VectorRel{uoffset_t owner;size_t index,old;};
int main(int argc,char**argv){try{
 need(argc==6,"schema original native_reshape proofJSON output");need(!std::filesystem::exists(argv[5]),"immutable output exists");
 initialize_raw_schema(argv[1]);Bytes original=read(argv[2]),native=read(argv[3]);auto*root=verified(original);auto*nr=verified(native);
 need(root->programs()->size()==1&&nr->programs()->size()==1,"single root required");auto*p=root->programs()->Get(0);auto*np=nr->programs()->Get(0);
 known(root,nn::TTNNBinary::VT_PROGRAMS);known(p,nn::Program::VT_SEMAPHORE_INPUTS);need(!p->private_()&&p->mesh_shape()->x()==1&&p->mesh_shape()->y()==1,"public single mesh");
 std::ifstream sf(argv[4]);J spec;sf>>spec;need(spec.at("contract")=="EXACT_DIRECT_FP32_GROUP_H_REDUCE_V1","typed proof contract");
 const uint32_t insertion=spec.at("operation");need(insertion<p->operations()->size(),"operation bounds");
 auto*reshape=p->operations()->Get(insertion)->type_as_ReductionOp();need(reshape,"only ReductionOp may be replaced");
 need(reshape->type()==nn::ReductionOpType::Sum&&!reshape->keep_dim()&&reshape->dim_arg()->size()==1&&reshape->dim_arg()->Get(0)==2,"only original member-axis SUM");
 auto source_shape=shape(reshape->in()),target_shape=shape(reshape->out());need(source_shape.size()==5&&target_shape.size()==4&&source_shape[2]>1,"B_KV_G_S_D group semantics");need(target_shape==std::vector<int32_t>({source_shape[0],source_shape[1],source_shape[3],source_shape[4]}),"output B_KV_S_D");
 std::set<uint32_t>removed{insertion};std::vector<const nn::TensorRef*>ins{reshape->in()},outs{reshape->out()},io{reshape->in(),reshape->out()};
 need(ins[0]->global_id()==spec.at("input_id")&&outs[0]->global_id()==spec.at("output_id")&&ins[0]->global_id()!=outs[0]->global_id(),"original input/output identity");
 auto flat=[&](const nn::TensorRef*r){tiled(r);auto s=shape(r);need(s.size()>=2&&s[s.size()-2]>0&&s.back()>0&&s[s.size()-2]%32==0&&s.back()%32==0,"no padded matrix axes");uint64_t rows=1;for(size_t i=0;i+1<s.size();++i){need(s[i]>0,"positive shape");rows*=s[i];}need(rows<=INT32_MAX&&rows*uint64_t(s.back())<=uint64_t(UINT32_MAX)+1,"bounded page/index geometry");return std::vector<int32_t>{int32_t(rows),s.back()};};
 const auto a=flat(ins[0]),bshape=flat(outs[0]);need(a[1]==bshape[1]&&uint64_t(a[0])==uint64_t(bshape[0])*uint64_t(source_shape[2]),"actual independent group reduction volume");
 need(a==spec.at("collapsed_input").get<std::vector<int32_t>>()&&bshape==spec.at("collapsed_output").get<std::vector<int32_t>>(),"component geometry identity");
 for(auto*r:*p->inputs())need(r->global_id()!=outs[0]->global_id(),"do not reallocate a caller-owned destination");
 for(size_t i=0;i<insertion;++i)if(auto*e=p->operations()->Get(i)->type_as_EmptyOp())need(e->out()->global_id()!=outs[0]->global_id(),"destination already allocated");
 const nn::GenericOp*g=nullptr;for(auto*o:*np->operations())if(auto*q=o->type_as_GenericOp()){if(q->io_tensors()->size()!=2||q->io_tensors()->Get(0)->desc()->layout()->memory_desc()->data_type()!=tt::target::DataType::Float32||q->io_tensors()->Get(1)->desc()->layout()->memory_desc()->data_type()!=tt::target::DataType::Float32)continue;need(!g,"one native FP32 transport region");g=q;}else need(o->type_as_GetDeviceOp()||o->type_as_DeallocateOp(),"no native internal tensors");
 need(g&&g->program_as_ProgramDescriptor()&&g->io_tensors()->size()==2,"native two-port descriptor");
 need(g->additional_args()->size()==0&&g->additional_args_type()->size()==0,"no extra args");
 tiled(g->io_tensors()->Get(0));tiled(g->io_tensors()->Get(1));need(shape(g->io_tensors()->Get(0))==a&&shape(g->io_tensors()->Get(1))==bshape,"actual checked component ports");
 auto*descriptor=g->program_as_ProgramDescriptor();need(descriptor->kernels()->size()==3&&descriptor->cbs()->size()==5&&(!descriptor->semaphores()||descriptor->semaphores()->size()==0),"bounded raw transport program");
 const tt::target::DeviceRef*device=nullptr;for(size_t i=0;i<insertion;++i)if(auto*d=p->operations()->Get(i)->type_as_GetDeviceOp())device=d->out();if(!device){const auto&v=spec.at("selected_single_mesh_device");need(v.at("mesh")==J({1,1})&&v.at("offset")==J({0,0})&&v.at("chip_ids")==J({0})&&v.at("global_id")==0,"qualified selected single-mesh device reference");}
 auto oldpos=[&](const void*q){auto n=static_cast<const uint8_t*>(q)-original.data();need(n>=0&&size_t(n)<original.size(),"old pointer outside immutable payload");return size_t(n);};
 FlatBufferBuilder b;b.ForceDefaults(true);std::vector<TableRel>tables;std::vector<VectorRel>vectors;auto fake=Offset<nn::TensorRef>(1);
 auto operation=[&](nn::OpType t,Offset<void>body){return nn::CreateOperation(b,t,body,b.CreateString("experimental exact FP32 group handoff"),b.CreateString("exact-direct-FP32-group-H-reduce-v1"));};
 std::vector<Offset<nn::Operation>>inserted,prefix_ops;
 Offset<tt::target::DeviceRef> selected_device(1);
 if(!device){selected_device=tt::target::CreateDeviceRef(b,uint32_t(0));tt::target::Dim2d mesh(1,1),offset(0,0);auto get=nn::CreateGetDeviceOp(b,&mesh,&offset,b.CreateVector(std::vector<uint32_t>{0}),selected_device);prefix_ops.push_back(operation(nn::OpType::GetDeviceOp,get.Union()));}
 for(auto*r:outs){auto dims=shape(r);std::vector<int64_t>longdims(dims.begin(),dims.end());auto empty=nn::CreateEmptyOp(b,selected_device,b.CreateVector(longdims),tt::target::DataType::Float32,tt::target::TensorLayout::Tile,Offset<nn::MemoryConfig>(1),fake);
  if(device)tables.push_back({empty.o,nn::EmptyOp::VT_DEVICE,oldpos(device)});tables.push_back({empty.o,nn::EmptyOp::VT_MEMCFG,oldpos(r->desc()->layout()->memory_desc()->memory_config())});tables.push_back({empty.o,nn::EmptyOp::VT_OUT,oldpos(r)});inserted.push_back(operation(nn::OpType::EmptyOp,empty.Union()));}
 auto ios=b.CreateVector(std::vector<Offset<nn::TensorRef>>(io.size(),fake));for(size_t i=0;i<io.size();++i)vectors.push_back({ios.o,i,oldpos(io[i])});
 auto pd=raw_copy<nn::ProgramDescriptor>(b,"tt.target.ttnn.ProgramDescriptor",descriptor);auto generic=nn::CreateGenericOp(b,ios,b.CreateVector(std::vector<nn::ArgRef>{}),b.CreateVector(std::vector<Offset<void>>{}),nn::ProgramType::ProgramDescriptor,pd.Union());inserted.push_back(operation(nn::OpType::GenericOp,generic.Union()));
 auto inputs=b.CreateVector(std::vector<Offset<nn::TensorRef>>(p->inputs()->size(),fake));auto outputs=b.CreateVector(std::vector<Offset<nn::TensorRef>>(p->outputs()->size(),fake));for(size_t i=0;i<p->inputs()->size();++i)vectors.push_back({inputs.o,i,oldpos(p->inputs()->Get(i))});for(size_t i=0;i<p->outputs()->size();++i)vectors.push_back({outputs.o,i,oldpos(p->outputs()->Get(i))});
 std::vector<Offset<nn::Operation>>ops=prefix_ops;std::vector<std::pair<size_t,size_t>>retained;
 for(size_t i=0;i<p->operations()->size();++i){if(i==insertion)ops.insert(ops.end(),inserted.begin(),inserted.end());if(!removed.count(i)){retained.emplace_back(i,ops.size());ops.emplace_back(1);}}
 auto operations=b.CreateVector(ops);for(auto[oldi,newi]:retained)vectors.push_back({operations.o,newi,oldpos(p->operations()->Get(oldi))});
 auto program=nn::CreateProgram(b,b.CreateString(p->name()),inputs,outputs,operations,p->dylibs()?Offset<Vector<Offset<tt::target::DynamicLib>>>(1):0,p->debug_info()?Offset<tt::target::DebugInfo>(1):0,p->private_(),p->mesh_shape(),p->semaphore_inputs()?Offset<Vector<Offset<nn::GlobalSemaphoreRef>>>(1):0);
 if(p->dylibs())tables.push_back({program.o,nn::Program::VT_DYLIBS,oldpos(p->dylibs())});if(p->debug_info())tables.push_back({program.o,nn::Program::VT_DEBUG_INFO,oldpos(p->debug_info())});if(p->semaphore_inputs())tables.push_back({program.o,nn::Program::VT_SEMAPHORE_INPUTS,oldpos(p->semaphore_inputs())});
 auto programs=b.CreateVector(std::vector<Offset<nn::Program>>{program});auto result=nn::CreateTTNNBinary(b,root->version(),b.CreateString(root->schema_hash()),b.CreateString(root->ttmlir_git_hash()),Offset<tt::target::SystemDesc>(1),root->mlir()?Offset<tt::target::MLIR>(1):0,programs);tables.push_back({result.o,nn::TTNNBinary::VT_SYSTEM_DESC,oldpos(root->system_desc())});if(root->mlir())tables.push_back({result.o,nn::TTNNBinary::VT_MLIR,oldpos(root->mlir())});
 nn::FinishSizePrefixedTTNNBinaryBuffer(b,result);size_t prefix=b.GetSize(),shift=(prefix+63)/64*64;Bytes composed(b.GetBufferPointer(),b.GetBufferPointer()+prefix);composed.resize(shift,0);composed.insert(composed.end(),original.begin(),original.end());
 auto patch=[&](uint8_t*slot,size_t old){size_t from=slot-composed.data(),to=shift+old;need(to>from&&to-from<=UINT32_MAX,"forward relocation bound");WriteScalar(slot,uint32_t(to-from));};for(auto&r:tables)patch(field(composed.data()+prefix-r.owner,r.key),r.old);for(auto&r:vectors)patch(composed.data()+prefix-r.owner+4+r.index*4,r.old);
 need(composed.size()-4<=UINT32_MAX,"size bound");WriteScalar(composed.data(),uint32_t(composed.size()-4));need(std::memcmp(composed.data()+shift,original.data(),original.size())==0,"original payload changed");verified(composed);
 std::ofstream out(argv[5],std::ios::binary);out.write(reinterpret_cast<const char*>(composed.data()),composed.size());need(bool(out),"write failed");std::cout<<"{\"status\":\"FP32_GROUP_REDUCE_LINK_HOST_PASS_DEVICE_PENDING\",\"original_payload_offset\":"<<shift<<",\"original_bytes\":"<<original.size()<<",\"removed_operations\":"<<removed.size()<<",\"new_operations\":"<<ops.size()<<",\"checkpoint_outputs\":"<<outs.size()-1<<",\"all_original_bytes_preserved\":true}\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

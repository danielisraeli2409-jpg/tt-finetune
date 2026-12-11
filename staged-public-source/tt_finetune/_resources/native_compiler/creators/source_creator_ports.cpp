#include <cmath>
// Move only declared source Arange outputs to explicit ports. Source tables
// and all kernel payloads remain literal; private creation programs are kept
// for direct verification against the unchanged SDK operation.
#include "qualified_schema_ordered_002.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <map>
#include <vector>
#include <cstring>
using namespace flatbuffers;
namespace nn=tt::target::ttnn;
using Bytes=std::vector<uint8_t>;using J=nlohmann::json;
static void need(bool v,const char*m){if(!v)throw std::runtime_error(m);}
struct Rel{uoffset_t owner;voffset_t key;size_t old;};
struct VR{uoffset_t owner;size_t index,old;};
static uint8_t*field(uint8_t*t,voffset_t k){auto*v=t-ReadScalar<soffset_t>(t);need(k<ReadScalar<voffset_t>(v),"missing field");auto o=ReadScalar<voffset_t>(v+k);need(o,"absent field");return t+o;}
static const nn::TTNNBinary*verify(const Bytes&v){Verifier c(v.data(),v.size());need(nn::VerifySizePrefixedTTNNBinaryBuffer(c),"schema verification");auto*r=nn::GetSizePrefixedTTNNBinary(v.data());need(r->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","schema identity");return r;}
static const nn::TensorRef* literal_output(const nn::Operation*o){
 if(auto*a=o->type_as_ArangeOp()){need(a->out(),"missing Arange output");return a->out();}
 if(auto*f=o->type_as_ConstantOp()){need(f->out(),"missing Constant output");return f->out();}
 if(auto*f=o->type_as_FullOp()){need(f->out(),"missing Full output");return f->out();}
 if(auto*f=o->type_as_NamedFullOp()){need(f->out(),"missing NamedFull output");return f->out();}
 throw std::runtime_error("not a source Full creation");
}
static uint32_t literal_device_id(const nn::Operation*o){
 if(auto*a=o->type_as_ArangeOp()){need(a->device(),"missing Arange device");return a->device()->global_id();}
 if(auto*f=o->type_as_ConstantOp()){need(f->device(),"missing Constant device");return f->device()->global_id();}
 if(auto*f=o->type_as_FullOp()){need(f->device(),"missing Full device");return f->device()->global_id();}
 if(auto*f=o->type_as_NamedFullOp()){need(f->device(),"missing NamedFull device");return f->device()->global_id();}
 throw std::runtime_error("not a source Full device");
}
static J source_literal_bits(const nn::Operation*o){
 if(auto*a=o->type_as_ArangeOp()){
  const std::vector<float> values{a->start(),a->end(),a->step()};std::vector<uint32_t> bits;
  for(float value:values){need(std::isfinite(value)&&value>=-16777216.0f&&value<=16777216.0f&&std::trunc(value)==value,"source Arange requires its qualified exact integral FP32 bounds");uint32_t word;std::memcpy(&word,&value,4);bits.push_back(word);}
  return J{{"start_i64",int64_t(values[0])},{"end_i64",int64_t(values[1])},{"step_i64",int64_t(values[2])},{"source_FP32_bits",bits}};
 }
 if(auto*f=o->type_as_ConstantOp()){need(f->input()&&f->dtype()==f->input_dtype(),"constant requires separately qualified dtype conversion");return std::vector<uint8_t>(f->input()->begin(),f->input()->end());}
 float value=0;
 if(auto*f=o->type_as_FullOp()){need(f->fill_value_as_FP(),"not an FP literal");value=float(f->fill_value_as_FP()->value());}
 else if(auto*f=o->type_as_NamedFullOp()){auto kind=f->type();need(kind==decltype(kind)::Ones||kind==decltype(kind)::Zeros,"unknown named literal");value=kind==decltype(kind)::Ones?1.0f:0.0f;}
 else throw std::runtime_error("not a literal Full");
 need(std::isfinite(value),"nonfinite FP32 literal");uint32_t bits;std::memcpy(&bits,&value,4);return bits;
}
static size_t declared_device(const nn::Program*p,size_t index){
 const auto gid=literal_device_id(p->operations()->Get(index));size_t found=p->operations()->size();
 for(size_t i=0;i<index;++i)if(const auto*d=p->operations()->Get(i)->type_as_GetDeviceOp()){
  if(d->out()&&d->out()->global_id()==gid){need(found==p->operations()->size(),"ambiguous source device declaration");found=i;}
 }
 need(found<index,"source device declaration not found before Arange");return found;
}
int main(int argc,char**argv){try{
 need(argc==4,"input output recipe");std::ifstream in(argv[1],std::ios::binary);need(bool(in),"input missing");
 Bytes old(std::istreambuf_iterator<char>(in),{});auto*r=verify(old);auto*p=r->programs()->Get(0);
 std::ifstream rf(argv[3]);J recipe;rf>>recipe;need(recipe.at("schema")=="source_literal_creations_v1","recipe schema");
 auto indices=recipe.at("operations").get<std::vector<size_t>>();need(!indices.empty(),"no source creations");
 std::set<size_t>selected(indices.begin(),indices.end());need(selected.size()==indices.size(),"duplicate creation");
 need(p->operations()->size()>0,"empty source operations");
 std::vector<const nn::TensorRef*>inputs,outputs;std::set<uint32_t>ids;
 for(auto*t:*p->inputs()){inputs.push_back(t);need(ids.insert(t->global_id()).second,"duplicate input");}
 for(auto*t:*p->outputs())outputs.push_back(t);
 for(auto i:indices){need(i>0&&i<p->operations()->size(),"creation index");auto*t=literal_output(p->operations()->Get(i));need(ids.insert(t->global_id()).second,"creation input alias");inputs.push_back(t);}
 auto oldpos=[&](const void*q){const auto d=static_cast<const uint8_t*>(q)-old.data();need(d>=0&&size_t(d)<old.size(),"source pointer");return size_t(d);};
 FlatBufferBuilder b;b.ForceDefaults(true);b.CreateString("source-literal-input-anchor-v1");std::vector<Rel>rel;std::vector<VR>vr;
 auto ports=[&](const std::vector<const nn::TensorRef*>&refs){std::vector<Offset<nn::TensorRef>>v(refs.size(),Offset<nn::TensorRef>(1));auto out=b.CreateVector(v);for(size_t i=0;i<refs.size();++i)vr.push_back({out.o,i,oldpos(refs[i])});return out;};
 auto make=[&](std::string name,const std::vector<const nn::TensorRef*>&ins,const std::vector<const nn::TensorRef*>&outs,const std::vector<size_t>&ops){
  std::vector<Offset<nn::Operation>>v(ops.size(),Offset<nn::Operation>(1));auto ov=b.CreateVector(v);
  for(size_t i=0;i<ops.size();++i)vr.push_back({ov.o,i,oldpos(p->operations()->Get(ops[i]))});
  auto iv=ports(ins),outv=ports(outs);
  auto program=nn::CreateProgram(b,b.CreateString(name),iv,outv,ov,
    p->dylibs()?Offset<Vector<Offset<tt::target::DynamicLib>>>(1):0,
    p->debug_info()?Offset<tt::target::DebugInfo>(1):0,false,p->mesh_shape(),
    p->semaphore_inputs()?Offset<Vector<Offset<nn::GlobalSemaphoreRef>>>(1):0);
  if(p->dylibs())rel.push_back({program.o,nn::Program::VT_DYLIBS,oldpos(p->dylibs())});
  if(p->debug_info())rel.push_back({program.o,nn::Program::VT_DEBUG_INFO,oldpos(p->debug_info())});
  if(p->semaphore_inputs())rel.push_back({program.o,nn::Program::VT_SEMAPHORE_INPUTS,oldpos(p->semaphore_inputs())});
  return program;
 };
 std::vector<size_t>kept;for(size_t i=0;i<p->operations()->size();++i)if(!selected.count(i))kept.push_back(i);
 std::vector<Offset<nn::Program>>programs(r->programs()->size(),Offset<nn::Program>(1));
 programs[0]=make(p->name()->str()+"_source_literal_inputs",inputs,outputs,kept);
 const size_t original_root_index=programs.size();programs.push_back(Offset<nn::Program>(1));J creations=J::array();
 for(size_t i=0;i<indices.size();++i){auto op=indices[i];auto*t=literal_output(p->operations()->Get(op));const size_t device_index=declared_device(p,op);
  creations.push_back(J{{"operation",op},{"new_input_port",p->inputs()->size()+i},{"source_creation_program",programs.size()},{"source_device_operation_index",device_index},{"source_device_global_id",literal_device_id(p->operations()->Get(op))},{"global_id",t->global_id()},{"source_attributes",source_literal_bits(p->operations()->Get(op))}});
  programs.push_back(make(p->name()->str()+"_source_creation_"+std::to_string(op),{}, {t},{device_index,op}));
 }
 auto pv=b.CreateVector(programs);for(size_t i=1;i<r->programs()->size();++i)vr.push_back({pv.o,i,oldpos(r->programs()->Get(i))});
 vr.push_back({pv.o,original_root_index,oldpos(p)});
 auto root=nn::CreateTTNNBinary(b,r->version(),b.CreateString(r->schema_hash()),b.CreateString(r->ttmlir_git_hash()),Offset<tt::target::SystemDesc>(1),r->mlir()?Offset<tt::target::MLIR>(1):0,pv);
 rel.push_back({root.o,nn::TTNNBinary::VT_SYSTEM_DESC,oldpos(r->system_desc())});if(r->mlir())rel.push_back({root.o,nn::TTNNBinary::VT_MLIR,oldpos(r->mlir())});
 nn::FinishSizePrefixedTTNNBinaryBuffer(b,root);const size_t prefix=b.GetSize(),shift=(prefix+63)/64*64;
 Bytes result(b.GetBufferPointer(),b.GetBufferPointer()+prefix);result.resize(shift,0);result.insert(result.end(),old.begin(),old.end());
 auto fix=[&](uint8_t*at,size_t off){const size_t from=at-result.data(),to=shift+off;need(to>from&&to-from<=UINT32_MAX,"relocation range");WriteScalar(at,uint32_t(to-from));};
 for(auto&x:rel)fix(field(result.data()+prefix-x.owner,x.key),x.old);
 for(auto&x:vr)fix(result.data()+prefix-x.owner+4+x.index*4,x.old);
 need(result.size()-4<=UINT32_MAX,"image size");WriteScalar(result.data(),uint32_t(result.size()-4));auto*checked=verify(result);
 need(std::memcmp(result.data()+shift,old.data(),old.size())==0,"source payload mutated");
 auto*c=checked->programs()->Get(0);need(c->inputs()->size()==inputs.size()&&c->operations()->size()==kept.size(),"new interface count");
 for(size_t i=0;i<kept.size();++i)need(reinterpret_cast<const uint8_t*>(c->operations()->Get(i))==result.data()+shift+oldpos(p->operations()->Get(kept[i])),"retained operation changed");
 for(size_t i=0;i<inputs.size();++i)need(reinterpret_cast<const uint8_t*>(c->inputs()->Get(i))==result.data()+shift+oldpos(inputs[i]),"port descriptor changed");
 for(size_t i=1;i<r->programs()->size();++i)need(reinterpret_cast<const uint8_t*>(checked->programs()->Get(i))==result.data()+shift+oldpos(r->programs()->Get(i)),"private function changed");
 need(reinterpret_cast<const uint8_t*>(checked->programs()->Get(original_root_index))==result.data()+shift+oldpos(p),"original root not preserved");
 need(!std::filesystem::exists(argv[2]),"immutable output exists");std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<const char*>(result.data()),result.size());need(bool(out),"output failed");
 std::cout<<J{{"status","SOURCE_CREATIONS_MOVED_TO_PORTS;RETAINED_OPERATIONS_AND_ORIGINAL_PAYLOAD_LITERAL"},{"source_payload_offset",shift},{"original_root_program",original_root_index},{"creations",creations},{"kept_operation_indices",kept},{"all_original_payload_bytes_preserved",true}}.dump()<<"\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

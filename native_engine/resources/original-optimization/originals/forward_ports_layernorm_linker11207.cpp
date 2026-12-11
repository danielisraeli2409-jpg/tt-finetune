#include <bit>
// Literal port/operation graph overlay. Every kept numerical table stays original.
#include "qualified_schema_ordered_002.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <set>
#include <map>
#include <cstring>
using namespace flatbuffers;namespace nn=tt::target::ttnn;using Bytes=std::vector<uint8_t>;using J=nlohmann::json;
static void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
static Bytes read(const char*p){std::ifstream f(p,std::ios::binary);need(bool(f),"input missing");return Bytes(std::istreambuf_iterator<char>(f),{});}
static const nn::TTNNBinary *verify(const Bytes&b){Verifier v(b.data(),b.size());need(nn::VerifySizePrefixedTTNNBinaryBuffer(v),"schema verification");auto*r=nn::GetSizePrefixedTTNNBinary(b.data());need(r->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","schema identity");return r;}
static uint8_t*field(uint8_t*t,voffset_t k){auto*v=t-ReadScalar<soffset_t>(t);need(k<ReadScalar<voffset_t>(v),"missing field");auto o=ReadScalar<voffset_t>(v+k);need(o,"absent field");return t+o;}
struct Rel{uoffset_t owner;voffset_t key;size_t old;};struct VR{uoffset_t owner;size_t index,old;};
int main(int argc,char**argv){try{
 need(argc==4,"tool input output patch.json");Bytes old=read(argv[1]);auto*r=verify(old);need(r->programs()->size()>0,"no programs");auto*p=r->programs()->Get(0);
 std::ifstream jf(argv[3]);J patch;jf>>patch;auto extra_in=patch.at("extra_inputs").get<std::vector<uint32_t>>(),extra_out=patch.at("extra_outputs").get<std::vector<uint32_t>>();auto drop=patch.at("drop_ops").get<std::set<size_t>>();
 std::map<uint32_t,const nn::TensorRef*> refs;auto add=[&](const nn::TensorRef*t){need(t,"null tensor ref");auto it=refs.find(t->global_id());if(it==refs.end())refs.emplace(t->global_id(),t);};
 for(auto*t:*p->inputs())add(t);for(auto*t:*p->outputs())add(t);
 auto pure=[&](const nn::Operation*o){
  if(auto*x=o->type_as_ConcatOp()){add(x->out());return true;}
  if(auto*x=o->type_as_RMSNormOp()){add(x->out());return true;}
  if(auto*x=o->type_as_LayerNormOp()){
    add(x->out());size_t index=0;
    while(index<p->operations()->size()&&p->operations()->Get(index)!=o)++index;
    if(!drop.count(index))return false;
    const auto key=std::to_string(index);
    need(patch.contains("certified_layernorm_value_ops")&&patch.at("certified_layernorm_value_ops").contains(key),"LayerNorm elision requires an exact-source certificate");
    const auto& c=patch.at("certified_layernorm_value_ops").at(key);
    need(c.at("epsilon_float32_bits").get<uint32_t>()==std::bit_cast<uint32_t>(x->epsilon()),"LayerNorm epsilon bits differ");
    std::vector<uint32_t> ids{x->input()->global_id()};
    if(x->weight())ids.push_back(x->weight()->global_id());if(x->bias())ids.push_back(x->bias()->global_id());
    need(c.at("input_ids").get<std::vector<uint32_t>>()==ids&&c.at("output").get<uint32_t>()==x->out()->global_id(),"LayerNorm operand certificate differs");
    for(auto id:ids)need(id!=x->out()->global_id(),"Inplace LayerNorm value reuse is unqualified");
    auto*shape=x->out()->desc()->shape();need(shape&&shape->size()>=2,"LayerNorm output rank");
    need(shape->Get(shape->size()-2)%32==0&&shape->Get(shape->size()-1)%32==0,"LayerNorm partial physical tiles unqualified");
    return true;
  }
  if(auto*x=o->type_as_PadOp()){add(x->out());return true;}
  if(auto*x=o->type_as_ConcatenateHeadsOp()){add(x->out());return true;}
  if(auto*x=o->type_as_EmptyOp()){add(x->out());return true;}
  if(auto*x=o->type_as_FullOp()){add(x->out());return true;}
  if(auto*x=o->type_as_TypecastOp()){add(x->out());return true;}
  if(auto*x=o->type_as_PermuteOp()){add(x->out());return true;}
  if(auto*x=o->type_as_GenericOp()){for(auto*t:*x->io_tensors())add(t);return false;}

  if(auto*x=o->type_as_ToLayoutOp()){add(x->out());return true;}if(auto*x=o->type_as_SliceOp()){add(x->out());return true;}
  if(auto*x=o->type_as_ReshapeOp()){add(x->out());return true;}if(auto*x=o->type_as_MatmulOp()){add(x->out());return true;}
  if(auto*x=o->type_as_ReductionOp()){add(x->out());return true;}if(auto*x=o->type_as_EltwiseBinaryOp()){add(x->out());return true;}
  if(auto*x=o->type_as_EltwiseUnaryOp()){add(x->out());return true;}if(auto*x=o->type_as_EltwiseTernaryWhereOp()){add(x->out());return true;}
  if(auto*x=o->type_as_RepeatOp()){add(x->out());return true;}if(auto*x=o->type_as_LoadCachedOp()){need(x->inputs()->size()==0,"dynamic cache elision forbidden");for(auto*t:*x->outputs())add(t);return true;}return false;
 };
 for(size_t i=0;i<p->operations()->size();++i){auto*o=p->operations()->Get(i);bool is_pure=pure(o);if(drop.count(i)){
   auto*d=o->type_as_DeallocateOp();
   const auto cut=patch.at("certified_literal_prefix_end").get<size_t>();
   const auto checked=patch.at("certified_generic_prefix_ops").get<std::set<size_t>>();
   const bool generic=o->type_as_GenericOp()&&checked.count(i)&&i<cut;
   const bool deterministic=i<cut&&(o->type_as_EmptyOp()||o->type_as_LinearOp()||o->type_as_PermuteOp()||o->type_as_RotaryEmbeddingOp()||o->type_as_ScaledDotProductAttentionOp()||o->type_as_ConcatOp()||o->type_as_ConcatenateHeadsOp());
   need(is_pure||(d&&!d->force())||generic||deterministic,"elision outside literal deterministic prefix or scoped DMA certificate");
  }}
 auto oldpos=[&](const void*q){auto n=static_cast<const uint8_t*>(q)-old.data();need(n>=0&&size_t(n)<old.size(),"old pointer range");return size_t(n);};
 FlatBufferBuilder b;b.ForceDefaults(true);b.CreateString("literal-shared-port-placeholder");std::vector<Rel> rel;std::vector<VR> vr;
 auto ports=[&](const auto*prior,const std::vector<uint32_t>&extra){std::vector<const nn::TensorRef*> values(prior->begin(),prior->end());std::set<uint32_t> ids;for(auto*t:values)ids.insert(t->global_id());for(auto id:extra){need(ids.insert(id).second&&refs.count(id),"invalid extra tensor port");values.push_back(refs.at(id));}auto out=b.CreateVector(std::vector<Offset<nn::TensorRef>>(values.size(),Offset<nn::TensorRef>(1)));for(size_t i=0;i<values.size();++i)vr.push_back({out.o,i,oldpos(values[i])});return out;};
 auto inputs=ports(p->inputs(),extra_in);
 need(patch.at("contract")=="ADJACENT_EXACT_BACKWARD_VALUE_REUSE_V1","explicit checked value-reuse contract required");
 std::vector<const nn::TensorRef*> selected_outputs;
 auto selected=patch.at("preserve_output_ports").get<std::vector<size_t>>();
 size_t previous=0;bool first_port=true;
 for(auto index:selected){need(index<p->outputs()->size()&&(first_port||index>previous),"invalid output selection");selected_outputs.push_back(p->outputs()->Get(index));first_port=false;previous=index;}
 auto outputs=ports(&selected_outputs,extra_out);
 std::vector<size_t> keep;for(size_t i=0;i<p->operations()->size();++i)if(!drop.count(i))keep.push_back(i);need(keep.size()+drop.size()==p->operations()->size(),"invalid drop index");
 auto ops=b.CreateVector(std::vector<Offset<nn::Operation>>(keep.size(),Offset<nn::Operation>(1)));for(size_t i=0;i<keep.size();++i)vr.push_back({ops.o,i,oldpos(p->operations()->Get(keep[i]))});
 auto program=nn::CreateProgram(b,b.CreateString(p->name()),inputs,outputs,ops,p->dylibs()?Offset<Vector<Offset<tt::target::DynamicLib>>>(1):0,p->debug_info()?Offset<tt::target::DebugInfo>(1):0,p->private_(),p->mesh_shape(),p->semaphore_inputs()?Offset<Vector<Offset<nn::GlobalSemaphoreRef>>>(1):0);
 if(p->dylibs())rel.push_back({program.o,nn::Program::VT_DYLIBS,oldpos(p->dylibs())});if(p->debug_info())rel.push_back({program.o,nn::Program::VT_DEBUG_INFO,oldpos(p->debug_info())});if(p->semaphore_inputs())rel.push_back({program.o,nn::Program::VT_SEMAPHORE_INPUTS,oldpos(p->semaphore_inputs())});
 std::vector<Offset<nn::Program>> programs(r->programs()->size(),Offset<nn::Program>(1));programs[0]=program;auto pv=b.CreateVector(programs);for(size_t i=1;i<programs.size();++i)vr.push_back({pv.o,i,oldpos(r->programs()->Get(i))});
 auto result=nn::CreateTTNNBinary(b,r->version(),b.CreateString(r->schema_hash()),b.CreateString(r->ttmlir_git_hash()),Offset<tt::target::SystemDesc>(1),r->mlir()?Offset<tt::target::MLIR>(1):0,pv);rel.push_back({result.o,nn::TTNNBinary::VT_SYSTEM_DESC,oldpos(r->system_desc())});if(r->mlir())rel.push_back({result.o,nn::TTNNBinary::VT_MLIR,oldpos(r->mlir())});
 nn::FinishSizePrefixedTTNNBinaryBuffer(b,result);size_t prefix=b.GetSize(),shift=(prefix+63)/64*64;Bytes composed(b.GetBufferPointer(),b.GetBufferPointer()+prefix);composed.resize(shift,0);composed.insert(composed.end(),old.begin(),old.end());
 auto fix=[&](uint8_t*at,size_t offset){size_t from=at-composed.data(),to=shift+offset;need(to>from&&to-from<=UINT32_MAX,"forward relocation");WriteScalar(at,uint32_t(to-from));};for(auto&x:rel)fix(field(composed.data()+prefix-x.owner,x.key),x.old);for(auto&x:vr)fix(composed.data()+prefix-x.owner+4+x.index*4,x.old);
 need(composed.size()-4<=UINT32_MAX,"image size");WriteScalar(composed.data(),uint32_t(composed.size()-4));auto*checked=verify(composed);need(std::memcmp(composed.data()+shift,old.data(),old.size())==0,"original payload changed");
 for(size_t i=0;i<keep.size();++i)need(reinterpret_cast<const uint8_t*>(checked->programs()->Get(0)->operations()->Get(i))==composed.data()+shift+oldpos(p->operations()->Get(keep[i])),"kept operation is not literal original");
 for(size_t i=1;i<programs.size();++i)need(reinterpret_cast<const uint8_t*>(checked->programs()->Get(i))==composed.data()+shift+oldpos(r->programs()->Get(i)),"private program changed");
 need(!std::filesystem::exists(argv[2]),"immutable output exists");std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<const char*>(composed.data()),composed.size());need(bool(out),"output failed");
 std::cout<<J{{"status","ADJACENT_BACKWARD_LITERAL_PORT_OVERLAY_HOST_ONLY"},{"original_payload_offset",shift},{"all_original_bytes_preserved",true},{"all_kept_operations_and_private_programs_literal",true},{"extra_inputs",extra_in},{"extra_outputs",extra_out},{"dropped_ops",drop}}.dump()<<"\n";return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

// Append literal program slices. All original operations/private programs stay byte-identical.
#include "qualified_schema_ordered_002.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <vector>
#include <cstring>
using namespace flatbuffers;namespace nn=tt::target::ttnn;
using Bytes=std::vector<uint8_t>;using J=nlohmann::json;
static void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct Rel{uoffset_t owner;voffset_t key;size_t old;};
struct VR{uoffset_t owner;size_t index,old;};
static uint8_t*field(uint8_t*t,voffset_t k){auto*v=t-ReadScalar<soffset_t>(t);need(k<ReadScalar<voffset_t>(v),"missing field");auto o=ReadScalar<voffset_t>(v+k);need(o,"absent field");return t+o;}
static const nn::TTNNBinary* verify(const Bytes&v){Verifier checker(v.data(),v.size());need(nn::VerifySizePrefixedTTNNBinaryBuffer(checker),"schema verification");auto*r=nn::GetSizePrefixedTTNNBinary(v.data());need(r->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","schema identity");return r;}
int main(int argc,char**argv){try{
 need(argc==4,"input output recipe");std::ifstream f(argv[1],std::ios::binary);need(bool(f),"input missing");
 Bytes old(std::istreambuf_iterator<char>(f),{});auto*r=verify(old);auto*p=r->programs()->Get(0);
 std::ifstream pf(argv[3]);J recipe;pf>>recipe;need(recipe.at("schema")=="experimental_literal_regions_and_explicit_output_v1","recipe schema");
 std::map<uint32_t,const nn::TensorRef*> refs;
 auto add=[&](const nn::TensorRef*t){if(t&&!refs.count(t->global_id()))refs.emplace(t->global_id(),t);};
 for(auto*t:*p->inputs())add(t);for(auto*t:*p->outputs())add(t);
 for(auto*o:*p->operations()){
  if(auto*x=o->type_as_LoadCachedOp())for(auto*t:*x->outputs())add(t);
  else if(auto*x=o->type_as_ToLayoutOp())add(x->out());
  else if(auto*x=o->type_as_SliceOp())add(x->out());
  else if(auto*x=o->type_as_ReshapeOp())add(x->out());
  else if(auto*x=o->type_as_RMSNormOp())add(x->out());
  else if(auto*x=o->type_as_MatmulOp())add(x->out());
  else if(auto*x=o->type_as_ReductionOp())add(x->out());
  else if(auto*x=o->type_as_EltwiseBinaryOp())add(x->out());
  else if(auto*x=o->type_as_EltwiseUnaryOp())add(x->out());
  else if(auto*x=o->type_as_EltwiseTernaryWhereOp())add(x->out());
  else if(auto*x=o->type_as_RepeatOp())add(x->out());
  else if(auto*x=o->type_as_PadOp())add(x->out());
  else if(auto*x=o->type_as_TypecastOp())add(x->out());
  else if(auto*x=o->type_as_EltwiseBinaryCompositeScalarOp())add(x->out());
  else if(auto*x=o->type_as_EltwiseBinaryCompositeOp())add(x->out());
  else if(auto*x=o->type_as_GenericOp())for(auto*t:*x->io_tensors())add(t);
  else if(auto*x=o->type_as_EmptyOp())add(x->out());
  else if(auto*x=o->type_as_FullOp())add(x->out());
  else if(auto*x=o->type_as_ConcatOp())add(x->out());
  else if(auto*x=o->type_as_RepeatInterleaveOp())add(x->out());
  else if(auto*x=o->type_as_PermuteOp())add(x->out());
  else if(o->type_as_GetDeviceOp()){}
  else need(o->type_as_DeallocateOp()&&!o->type_as_DeallocateOp()->force(),"unproved source operation");
 }
 auto oldpos=[&](const void*q){const auto n=static_cast<const uint8_t*>(q)-old.data();need(n>=0&&size_t(n)<old.size(),"source pointer range");return size_t(n);};
 FlatBufferBuilder b;b.ForceDefaults(true);b.CreateString("literal-region-source-anchor");
 std::vector<Rel> rel;std::vector<VR> vr;
 auto ports=[&](const J&ids){std::vector<Offset<nn::TensorRef>> list(ids.size(),Offset<nn::TensorRef>(1));auto out=b.CreateVector(list);for(size_t i=0;i<ids.size();++i){uint32_t gid=ids[i];need(refs.count(gid),"unknown port");vr.push_back({out.o,i,oldpos(refs.at(gid))});}return out;};
 std::vector<Offset<nn::Program>> programs(r->programs()->size(),Offset<nn::Program>(1));J added=J::array();
 std::vector<size_t> expanded;
 for(auto&action:recipe.at("actions")){
  if(action.at("kind")=="multiply"){
   const size_t i=action.at("operation");need(i<p->operations()->size(),"multiply index");
   auto*x=p->operations()->Get(i)->type_as_EltwiseBinaryOp();need(x&&x->type()==nn::EltwiseBinaryOpType::Multiply,"selected non-multiply");
   need(x->lhs()->global_id()==action.at("lhs")&&x->rhs()->global_id()==action.at("rhs")&&x->out()->global_id()==action.at("out"),"selected operand order differs");
   expanded.push_back(i);continue;
  }
  need(action.at("kind")=="literal","unknown action");
  const auto indices=action.at("operation_indices").get<std::vector<size_t>>();
  std::vector<size_t> local_indices=indices;
  if(!indices.empty()&&indices.front()!=0){need(p->operations()->Get(0)->type_as_GetDeviceOp(),"source device binding absent");local_indices.insert(local_indices.begin(),0);}

  std::vector<Offset<nn::Operation>> placeholders(local_indices.size(),Offset<nn::Operation>(1));
  auto ops=b.CreateVector(placeholders);
  for(size_t i=0;i<local_indices.size();++i){need(local_indices[i]<p->operations()->size(),"slice operation outside source");vr.push_back({ops.o,i,oldpos(p->operations()->Get(local_indices[i]))});}
  expanded.insert(expanded.end(),indices.begin(),indices.end());
  auto in=ports(action.at("inputs")),out=ports(action.at("outputs"));
  const auto name=p->name()->str()+"_literal_region_"+std::to_string(action.at("fragment").get<size_t>());
  auto program=nn::CreateProgram(b,b.CreateString(name),in,out,ops,
    p->dylibs()?Offset<Vector<Offset<tt::target::DynamicLib>>>(1):0,
    p->debug_info()?Offset<tt::target::DebugInfo>(1):0,false,p->mesh_shape(),
    p->semaphore_inputs()?Offset<Vector<Offset<nn::GlobalSemaphoreRef>>>(1):0);
  if(p->dylibs())rel.push_back({program.o,nn::Program::VT_DYLIBS,oldpos(p->dylibs())});
  if(p->debug_info())rel.push_back({program.o,nn::Program::VT_DEBUG_INFO,oldpos(p->debug_info())});
  if(p->semaphore_inputs())rel.push_back({program.o,nn::Program::VT_SEMAPHORE_INPUTS,oldpos(p->semaphore_inputs())});
  added.push_back(J{{"fragment",action.at("fragment")},{"program",programs.size()},{"operation_indices",indices},{"local_operation_indices",local_indices}});programs.push_back(program);
 }
 need(expanded.size()==p->operations()->size(),"operation count differs");for(size_t i=0;i<expanded.size();++i)need(expanded[i]==i,"original operation order differs");
 auto pv=b.CreateVector(programs);for(size_t i=0;i<r->programs()->size();++i)vr.push_back({pv.o,i,oldpos(r->programs()->Get(i))});
 auto root=nn::CreateTTNNBinary(b,r->version(),b.CreateString(r->schema_hash()),b.CreateString(r->ttmlir_git_hash()),Offset<tt::target::SystemDesc>(1),r->mlir()?Offset<tt::target::MLIR>(1):0,pv);
 rel.push_back({root.o,nn::TTNNBinary::VT_SYSTEM_DESC,oldpos(r->system_desc())});if(r->mlir())rel.push_back({root.o,nn::TTNNBinary::VT_MLIR,oldpos(r->mlir())});
 nn::FinishSizePrefixedTTNNBinaryBuffer(b,root);const size_t prefix=b.GetSize(),shift=(prefix+63)/64*64;
 Bytes composed(b.GetBufferPointer(),b.GetBufferPointer()+prefix);composed.resize(shift,0);composed.insert(composed.end(),old.begin(),old.end());
 auto fix=[&](uint8_t*at,size_t offset){const size_t from=at-composed.data(),to=shift+offset;need(to>from&&to-from<=UINT32_MAX,"forward relocation range");WriteScalar(at,uint32_t(to-from));};
 for(auto&x:rel)fix(field(composed.data()+prefix-x.owner,x.key),x.old);
 for(auto&x:vr)fix(composed.data()+prefix-x.owner+4+x.index*4,x.old);
 need(composed.size()-4<=UINT32_MAX,"image size");WriteScalar(composed.data(),uint32_t(composed.size()-4));auto*checked=verify(composed);
 need(std::memcmp(composed.data()+shift,old.data(),old.size())==0,"source payload mutated");
 for(size_t i=0;i<r->programs()->size();++i)need(reinterpret_cast<const uint8_t*>(checked->programs()->Get(i))==composed.data()+shift+oldpos(r->programs()->Get(i)),"original program not literal");
 need(!std::filesystem::exists(argv[2]),"immutable output already exists");std::ofstream output(argv[2],std::ios::binary);output.write(reinterpret_cast<const char*>(composed.data()),composed.size());need(bool(output),"output failed");
 std::cout<<J{{"status","LITERAL_REGIONS_APPENDED;ALL_ORIGINAL_PROGRAMS_AND_TABLES_PRESERVED"},{"source_payload_offset",shift},{"added",added},{"original_programs",r->programs()->size()},{"all_original_payload_bytes_preserved",true}}.dump()<<"\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

// Compact a proven uniform mask axis, retaining every other operation table.
// This is an isolated image candidate; no qualified runtime binary is changed.
#include "qualified_schema_ordered_002.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <cstring>
using namespace flatbuffers;
namespace nn = tt::target::ttnn;
using Bytes = std::vector<uint8_t>;
using J = nlohmann::json;
static void need(bool ok, const char* text) { if (!ok) throw std::runtime_error(text); }
static Bytes read(const char* p) {
  std::ifstream f(p, std::ios::binary); need(bool(f), "missing input");
  return Bytes(std::istreambuf_iterator<char>(f), {});
}
static const nn::TTNNBinary* verify(const Bytes& b) {
  Verifier v(b.data(), b.size()); need(nn::VerifySizePrefixedTTNNBinaryBuffer(v), "schema verification");
  const auto* r = nn::GetSizePrefixedTTNNBinary(b.data());
  need(r->schema_hash()->str() == "ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d", "schema identity");
  return r;
}
static uint8_t* field(uint8_t* t, voffset_t k) {
  auto* v=t-ReadScalar<soffset_t>(t); need(k<ReadScalar<voffset_t>(v), "missing field");
  auto o=ReadScalar<voffset_t>(v+k); need(o, "absent field"); return t+o;
}
struct Rel { uoffset_t owner; voffset_t key; size_t old; };
struct VR { uoffset_t owner; size_t index, old; };
int main(int argc, char** argv) { try {
  need(argc==4, "tool input output patch.json");
  Bytes old=read(argv[1]); auto* r=verify(old); auto* p=r->programs()->Get(0);
  std::ifstream jf(argv[3]); J patch; jf>>patch;
  const size_t li=patch.at("load_index"), pi=patch.at("private_index");
  const uint32_t gid=patch.at("mask_global_id"); const std::string hash=patch.at("new_cache_hash");
  need(hash.size()==64 && pi>0 && pi<r->programs()->size(), "invalid identity/private index");
  const auto* load=p->operations()->Get(li)->type_as_LoadCachedOp();
  need(load && load->inputs()->size()==0 && load->outputs()->size()==1 && load->program_idx()==pi, "not a zero-input constant load");
  need(load->outputs()->Get(0)->global_id()==gid && load->program_hash()->str()!=hash, "constant/cache identity");
  auto* priv=r->programs()->Get(pi); need(priv->inputs()->size()==0 && priv->outputs()->size()==1, "private constant ABI");
  const auto* d=load->outputs()->Get(0)->desc();
  need(d->shape()->size()>=2 && d->shape()->size()==d->local_shape()->size(), "mask rank");
  const auto axis=d->shape()->size()-1; const int32_t width=d->shape()->Get(axis);
  need(width>1 && d->local_shape()->Get(axis)==width, "not a uniform-width candidate");
  auto compact=[&](nn::TensorRefT* t) {
    need(t && t->desc && t->desc->shape.size()==axis+1 && t->desc->shape[axis]==width && t->desc->local_shape[axis]==width, "unexpected constant descriptor");
    t->desc->shape[axis]=1; t->desc->local_shape[axis]=1;
  };
  std::unique_ptr<nn::ProgramT> private_copy(priv->UnPack());
  compact(private_copy->outputs.at(0).get());
  size_t fulls=0, pads=0;
  for(auto& op:private_copy->operations) {
    if(auto* x=op->type.AsFullOp()) {
      need(x->shape.size()==axis+1 && x->shape[axis]==width, "full width");
      x->shape[axis]=1; compact(x->out.get()); ++fulls;
    } else if(auto* x=op->type.AsPadOp()) {
      need(x->padding.size()==2*(axis+1) && x->padding[2*axis]==0 && x->padding[2*axis+1]==0, "padding changes compacted axis");
      compact(x->in.get()); compact(x->out.get()); ++pads;
    } else if(auto* x=op->type.AsDeallocateOp()) {
      need(!x->force, "forced constant free"); compact(x->in.get());
    } else need(op->type.AsGetDeviceOp()!=nullptr, "unproved constant construction");
  }
  need(fulls==1 && pads==1, "expected one literal Full and one literal Pad");
  FlatBufferBuilder b; b.ForceDefaults(true); b.CreateString("uniform-axis-compaction-placeholder");
  std::vector<Rel> rel; std::vector<VR> vr;
  auto oldpos=[&](const void* q) { const auto n=static_cast<const uint8_t*>(q)-old.data(); need(n>=0 && size_t(n)<old.size(), "old pointer range"); return size_t(n); };
  std::vector<Offset<nn::Operation>> operations(p->operations()->size(), Offset<nn::Operation>(1));
  std::set<size_t> changed; size_t where_count=0;
  for(size_t i=0;i<p->operations()->size();++i) {
    auto* op=p->operations()->Get(i);
    if(i==li) {
      std::unique_ptr<nn::OperationT> copy(op->UnPack()); auto* x=copy->type.AsLoadCachedOp();
      compact(x->outputs.at(0).get()); x->program_hash=hash;
      auto empty_inputs=b.CreateVector(std::vector<Offset<nn::TensorRef>>{});
      auto mask_ref=nn::TensorRef::Pack(b,x->outputs.at(0).get());
      auto result_ports=b.CreateVector(std::vector<Offset<nn::TensorRef>>{mask_ref});
      auto load_body=nn::CreateLoadCachedOp(b,empty_inputs,b.CreateString(x->callee_name),x->program_idx,result_ports,b.CreateString(x->program_hash));
      operations[i]=nn::CreateOperation(b,nn::OpType::LoadCachedOp,load_body.Union(),op->debug_info()?b.CreateString(op->debug_info()):0,op->loc_info()?b.CreateString(op->loc_info()):0);
      changed.insert(i);
    } else if(auto* x=op->type_as_EltwiseTernaryWhereOp(); x && x->first()->global_id()==gid) {
      std::unique_ptr<nn::OperationT> copy(op->UnPack()); compact(copy->type.AsEltwiseTernaryWhereOp()->first.get());
      operations[i]=nn::Operation::Pack(b,copy.get()); changed.insert(i); ++where_count;
    } else if(auto* x=op->type_as_DeallocateOp(); x && x->in()->global_id()==gid) {
      need(!x->force(), "forced main mask free");
      std::unique_ptr<nn::OperationT> copy(op->UnPack()); compact(copy->type.AsDeallocateOp()->in.get());
      operations[i]=nn::Operation::Pack(b,copy.get()); changed.insert(i);
    }
  }
  need(where_count>0, "no mask consumer");
  auto ops=b.CreateVector(operations);
  for(size_t i=0;i<operations.size();++i) if(!changed.count(i)) vr.push_back({ops.o,i,oldpos(p->operations()->Get(i))});
  auto ports=[&](const auto* prior) {
    auto v=b.CreateVector(std::vector<Offset<nn::TensorRef>>(prior->size(),Offset<nn::TensorRef>(1)));
    for(size_t i=0;i<prior->size();++i) vr.push_back({v.o,i,oldpos(prior->Get(i))}); return v;
  };
  const auto inputs=ports(p->inputs()), outputs=ports(p->outputs());
  auto main=nn::CreateProgram(b,b.CreateString(p->name()),inputs,outputs,ops,p->dylibs()?Offset<Vector<Offset<tt::target::DynamicLib>>>(1):0,p->debug_info()?Offset<tt::target::DebugInfo>(1):0,p->private_(),p->mesh_shape(),p->semaphore_inputs()?Offset<Vector<Offset<nn::GlobalSemaphoreRef>>>(1):0);
  if(p->dylibs())rel.push_back({main.o,nn::Program::VT_DYLIBS,oldpos(p->dylibs())});
  if(p->debug_info())rel.push_back({main.o,nn::Program::VT_DEBUG_INFO,oldpos(p->debug_info())});
  if(p->semaphore_inputs())rel.push_back({main.o,nn::Program::VT_SEMAPHORE_INPUTS,oldpos(p->semaphore_inputs())});
  std::vector<Offset<nn::Program>> programs(r->programs()->size(),Offset<nn::Program>(1));
  std::vector<Offset<nn::Operation>> private_ops;
  for(const auto& op:private_copy->operations) private_ops.push_back(nn::Operation::Pack(b,op.get()));
  auto private_input_ports=b.CreateVector(std::vector<Offset<nn::TensorRef>>{});
  std::vector<Offset<nn::TensorRef>> private_outputs;
  for(const auto& ref:private_copy->outputs)private_outputs.push_back(nn::TensorRef::Pack(b,ref.get()));
  auto private_output_ports=b.CreateVector(private_outputs);
  auto private_operation_list=b.CreateVector(private_ops);
  auto private_program=nn::CreateProgram(b,b.CreateString(priv->name()),private_input_ports,private_output_ports,private_operation_list,priv->dylibs()?Offset<Vector<Offset<tt::target::DynamicLib>>>(1):0,priv->debug_info()?Offset<tt::target::DebugInfo>(1):0,priv->private_(),priv->mesh_shape(),priv->semaphore_inputs()?Offset<Vector<Offset<nn::GlobalSemaphoreRef>>>(1):0);
  if(priv->dylibs())rel.push_back({private_program.o,nn::Program::VT_DYLIBS,oldpos(priv->dylibs())});
  if(priv->debug_info())rel.push_back({private_program.o,nn::Program::VT_DEBUG_INFO,oldpos(priv->debug_info())});
  if(priv->semaphore_inputs())rel.push_back({private_program.o,nn::Program::VT_SEMAPHORE_INPUTS,oldpos(priv->semaphore_inputs())});
  programs[0]=main; programs[pi]=private_program; auto pv=b.CreateVector(programs);
  for(size_t i=1;i<programs.size();++i)if(i!=pi)vr.push_back({pv.o,i,oldpos(r->programs()->Get(i))});
  auto result=nn::CreateTTNNBinary(b,r->version(),b.CreateString(r->schema_hash()),b.CreateString(r->ttmlir_git_hash()),Offset<tt::target::SystemDesc>(1),r->mlir()?Offset<tt::target::MLIR>(1):0,pv);
  rel.push_back({result.o,nn::TTNNBinary::VT_SYSTEM_DESC,oldpos(r->system_desc())});
  if(r->mlir())rel.push_back({result.o,nn::TTNNBinary::VT_MLIR,oldpos(r->mlir())});
  nn::FinishSizePrefixedTTNNBinaryBuffer(b,result);size_t prefix=b.GetSize(),shift=(prefix+63)/64*64;
  Bytes image(b.GetBufferPointer(),b.GetBufferPointer()+prefix);image.resize(shift,0);image.insert(image.end(),old.begin(),old.end());
  auto fix=[&](uint8_t* at,size_t offset){size_t from=at-image.data(),to=shift+offset;need(to>from&&to-from<=UINT32_MAX,"forward relocation");WriteScalar(at,uint32_t(to-from));};
  for(auto& x:rel)fix(field(image.data()+prefix-x.owner,x.key),x.old);
  for(auto& x:vr)fix(image.data()+prefix-x.owner+4+x.index*4,x.old);
  WriteScalar(image.data(),uint32_t(image.size()-4));auto* checked=verify(image);
  need(std::memcmp(image.data()+shift,old.data(),old.size())==0,"original payload changed");
  for(size_t i=0;i<operations.size();++i)if(!changed.count(i))need(reinterpret_cast<const uint8_t*>(checked->programs()->Get(0)->operations()->Get(i))==image.data()+shift+oldpos(p->operations()->Get(i)),"unaffected operation changed");
  for(size_t i=1;i<programs.size();++i)if(i!=pi)need(reinterpret_cast<const uint8_t*>(checked->programs()->Get(i))==image.data()+shift+oldpos(r->programs()->Get(i)),"unaffected private program changed");
  need(!std::filesystem::exists(argv[2]),"immutable output exists");std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<const char*>(image.data()),image.size());need(bool(out),"write failed");
  std::cout<<J{{"status","UNIFORM_MASK_BROADCAST_IMAGE_CANDIDATE;DEVICE_UNQUALIFIED"},{"original_payload_offset",shift},{"original_payload_bytes_preserved",true},{"unaffected_operation_and_private_program_tables_literal",true},{"changed_main_operations",changed},{"changed_private_program",pi},{"new_cache_hash",hash},{"uniform_axis",axis},{"old_width",width},{"new_width",1}}.dump()<<"\n";
  return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; } }

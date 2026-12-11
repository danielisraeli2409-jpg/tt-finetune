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
#include <cmath>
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
  const size_t fi=patch.at("full_index"), pi=patch.at("pad_index");
  const size_t ff=patch.at("full_free_index"), wi=patch.at("where_index"), wf=patch.at("mask_free_index");
  const uint32_t full_id=patch.at("full_global_id"), gid=patch.at("mask_global_id");
  need(!p->private_() && full_id!=gid && 0<fi && fi<pi && pi<ff && ff<wi && wi<wf &&
       wf<p->operations()->size(), "inline mask roles, order or root");
  const auto* lookup=p->operations()->Get(0)->type_as_GetDeviceOp();
  const auto* full=p->operations()->Get(fi)->type_as_FullOp();
  const auto* pad=p->operations()->Get(pi)->type_as_PadOp();
  const auto* release_full=p->operations()->Get(ff)->type_as_DeallocateOp();
  const auto* where=p->operations()->Get(wi)->type_as_EltwiseTernaryWhereOp();
  const auto* release_mask=p->operations()->Get(wf)->type_as_DeallocateOp();
  need(lookup && lookup->out() && full && full->device() && full->out() && full->fill_value_as_FP() &&
       full->fill_value_as_FP()->value()==1.0 && full->device()->global_id()==lookup->out()->global_id() &&
       full->out()->global_id()==full_id && pad && pad->in() && pad->out() && pad->value()==0.0 &&
       !std::signbit(pad->value()) && pad->in()->global_id()==full_id && pad->out()->global_id()==gid,
       "inline mask producer differs from literal Full(1) and Pad(0)");
  need(release_full && release_full->in() && release_full->in()->global_id()==full_id && !release_full->force() &&
       where && where->first() && where->first()->global_id()==gid &&
       release_mask && release_mask->in() && release_mask->in()->global_id()==gid && !release_mask->force(),
       "inline mask predicate or normal frees changed");
  const auto* d=pad->out()->desc();
  need(d->shape()->size()>=2 && d->shape()->size()==d->local_shape()->size(), "mask rank");
  const auto axis=d->shape()->size()-1; const int32_t width=d->shape()->Get(axis);
  need(width>1 && d->local_shape()->Get(axis)==width, "not a uniform-width candidate");
  auto compact=[&](nn::TensorRefT* t) {
    need(t && t->desc && t->desc->shape.size()==axis+1 && t->desc->local_shape.size()==axis+1 && t->desc->shape[axis]==width && t->desc->local_shape[axis]==width, "unexpected constant descriptor");
    t->desc->shape[axis]=1; t->desc->local_shape[axis]=1;
  };
  FlatBufferBuilder b; b.ForceDefaults(true); b.CreateString("uniform-axis-compaction-placeholder");
  std::vector<Rel> rel; std::vector<VR> vr;
  auto oldpos=[&](const void* q) { const auto n=static_cast<const uint8_t*>(q)-old.data(); need(n>=0 && size_t(n)<old.size(), "old pointer range"); return size_t(n); };
  std::vector<Offset<nn::Operation>> operations(p->operations()->size(), Offset<nn::Operation>(1));
  const std::set<size_t> changed{fi,pi,ff,wi,wf};
  for(size_t i:changed) {
    std::unique_ptr<nn::OperationT> copy(p->operations()->Get(i)->UnPack());
    if(i==fi) {
      auto* x=copy->type.AsFullOp();
      need(x->shape.size()==axis+1 && x->shape[axis]==width, "full width");
      x->shape[axis]=1; compact(x->out.get());
    } else if(i==pi) {
      auto* x=copy->type.AsPadOp();
      need(x->padding.size()==2*(axis+1) && x->padding[2*axis]==0 && x->padding[2*axis+1]==0,
           "padding changes compacted axis");
      compact(x->in.get()); compact(x->out.get());
    } else if(i==wi) {
      compact(copy->type.AsEltwiseTernaryWhereOp()->first.get());
    } else {
      compact(copy->type.AsDeallocateOp()->in.get());
    }
    operations[i]=nn::Operation::Pack(b,copy.get());
  }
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
  programs[0]=main; auto pv=b.CreateVector(programs);
  for(size_t i=1;i<programs.size();++i)vr.push_back({pv.o,i,oldpos(r->programs()->Get(i))});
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
  for(size_t i=1;i<programs.size();++i)need(reinterpret_cast<const uint8_t*>(checked->programs()->Get(i))==image.data()+shift+oldpos(r->programs()->Get(i)),"unaffected private program changed");
  need(!std::filesystem::exists(argv[2]),"immutable output exists");std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<const char*>(image.data()),image.size());need(bool(out),"write failed");
  std::cout<<J{{"status","UNIFORM_MASK_BROADCAST_IMAGE_CANDIDATE;DEVICE_UNQUALIFIED"},{"original_payload_offset",shift},{"original_payload_bytes_preserved",true},{"unaffected_operation_and_private_program_tables_literal",true},{"changed_main_operations",changed},{"private_programs_unchanged",true},{"uniform_axis",axis},{"old_width",width},{"new_width",1}}.dump()<<"\n";
  return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; } }

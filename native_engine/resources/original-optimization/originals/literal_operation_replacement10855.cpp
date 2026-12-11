// Literal composition: a checked allocation/copy prefix followed by every
// original operation and private program, retaining both complete payloads.
#include "qualified_schema_ordered_002.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <cstring>
using namespace flatbuffers;
namespace nn=tt::target::ttnn;
using Bytes=std::vector<uint8_t>;
static void need(bool x,const char*s){if(!x)throw std::runtime_error(s);}
static Bytes read(const char*p){std::ifstream f(p,std::ios::binary);need(bool(f),"input missing");return Bytes(std::istreambuf_iterator<char>(f),{});}
static const nn::TTNNBinary* verify(const Bytes&x){Verifier v(x.data(),x.size());need(nn::VerifySizePrefixedTTNNBinaryBuffer(v),"schema verification");auto*r=nn::GetSizePrefixedTTNNBinary(x.data());need(r->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","schema identity");return r;}
static uint8_t* field(uint8_t*t,voffset_t k){auto*v=t-ReadScalar<soffset_t>(t);need(k<ReadScalar<voffset_t>(v),"missing field");auto o=ReadScalar<voffset_t>(v+k);need(o,"absent field");return t+o;}
struct Rel{uoffset_t owner;voffset_t key;size_t offset;int segment;};
struct VR{uoffset_t owner;size_t index,offset;int segment;};
int main(int argc,char**argv){try{
 need(argc==5,"old replacement operation_index output");size_t replaced=std::stoull(argv[3]);Bytes old=read(argv[1]),prefix=read(argv[2]);auto*r=verify(old);auto*s=verify(prefix);auto*p=r->programs()->Get(0);auto*q=s->programs()->Get(0);
 need(s->programs()->size()==1&&q->outputs()->size()==0,"prefix must be a single closed input-binding program");need(p->inputs()->size()==q->inputs()->size(),"input count changed");
 auto pos=[&](const void*x,int segment){auto&data=segment?prefix:old;auto n=static_cast<const uint8_t*>(x)-data.data();need(n>=0&&size_t(n)<data.size(),"payload pointer");return size_t(n);};
 FlatBufferBuilder b;b.ForceDefaults(true);b.CreateString("literal-single-operation-replacement");std::vector<Rel> rel;std::vector<VR> vr;
 auto inputs=b.CreateVector(std::vector<Offset<nn::TensorRef>>(q->inputs()->size(),Offset<nn::TensorRef>(1)));
 for(size_t i=0;i<q->inputs()->size();++i)vr.push_back({inputs.o,i,pos(p->inputs()->Get(i),0),0});
 auto outputs=b.CreateVector(std::vector<Offset<nn::TensorRef>>(p->outputs()->size(),Offset<nn::TensorRef>(1)));
 for(size_t i=0;i<p->outputs()->size();++i)vr.push_back({outputs.o,i,pos(p->outputs()->Get(i),0),0});
 need(replaced<p->operations()->size(),"replacement outside program");
 size_t n=q->operations()->size();need(n>0,"replacement empty");
 auto ops=b.CreateVector(std::vector<Offset<nn::Operation>>(p->operations()->size()-1+n,Offset<nn::Operation>(1)));
 size_t at=0;for(size_t i=0;i<p->operations()->size();++i){
  if(i==replaced){for(size_t j=0;j<n;++j)vr.push_back({ops.o,at++,pos(q->operations()->Get(j),1),1});}
  else vr.push_back({ops.o,at++,pos(p->operations()->Get(i),0),0});
 }
 auto program=nn::CreateProgram(b,b.CreateString(p->name()),inputs,outputs,ops,p->dylibs()?Offset<Vector<Offset<tt::target::DynamicLib>>>(1):0,p->debug_info()?Offset<tt::target::DebugInfo>(1):0,p->private_(),p->mesh_shape(),p->semaphore_inputs()?Offset<Vector<Offset<nn::GlobalSemaphoreRef>>>(1):0);
 if(p->dylibs())rel.push_back({program.o,nn::Program::VT_DYLIBS,pos(p->dylibs(),0),0});if(p->debug_info())rel.push_back({program.o,nn::Program::VT_DEBUG_INFO,pos(p->debug_info(),0),0});if(p->semaphore_inputs())rel.push_back({program.o,nn::Program::VT_SEMAPHORE_INPUTS,pos(p->semaphore_inputs(),0),0});
 std::vector<Offset<nn::Program>> pv(r->programs()->size(),Offset<nn::Program>(1));pv[0]=program;auto programs=b.CreateVector(pv);for(size_t i=1;i<pv.size();++i)vr.push_back({programs.o,i,pos(r->programs()->Get(i),0),0});
 auto result=nn::CreateTTNNBinary(b,r->version(),b.CreateString(r->schema_hash()),b.CreateString(r->ttmlir_git_hash()),Offset<tt::target::SystemDesc>(1),r->mlir()?Offset<tt::target::MLIR>(1):0,programs);
 rel.push_back({result.o,nn::TTNNBinary::VT_SYSTEM_DESC,pos(r->system_desc(),0),0});if(r->mlir())rel.push_back({result.o,nn::TTNNBinary::VT_MLIR,pos(r->mlir(),0),0});
 nn::FinishSizePrefixedTTNNBinaryBuffer(b,result);size_t head=b.GetSize(),oldbase=(head+63)/64*64,prefixbase=(oldbase+old.size()+63)/64*64;
 Bytes composed(b.GetBufferPointer(),b.GetBufferPointer()+head);composed.resize(oldbase,0);composed.insert(composed.end(),old.begin(),old.end());composed.resize(prefixbase,0);composed.insert(composed.end(),prefix.begin(),prefix.end());
 auto fix=[&](uint8_t*at,size_t off,int segment){size_t from=at-composed.data(),to=(segment?prefixbase:oldbase)+off;need(to>from&&to-from<=UINT32_MAX,"forward relocation");WriteScalar(at,uint32_t(to-from));};
 for(auto&x:rel)fix(field(composed.data()+head-x.owner,x.key),x.offset,x.segment);for(auto&x:vr)fix(composed.data()+head-x.owner+4+x.index*4,x.offset,x.segment);
 need(composed.size()-4<=UINT32_MAX,"image size");WriteScalar(composed.data(),uint32_t(composed.size()-4));auto*t=verify(composed);
 need(std::memcmp(composed.data()+oldbase,old.data(),old.size())==0&&std::memcmp(composed.data()+prefixbase,prefix.data(),prefix.size())==0,"payload changed");
 for(size_t i=0;i<p->operations()->size();++i)if(i!=replaced){
  size_t out_index=i<replaced?i:i+n-1;
  need(reinterpret_cast<const uint8_t*>(t->programs()->Get(0)->operations()->Get(out_index))==composed.data()+oldbase+pos(p->operations()->Get(i),0),"kept operation lost literal identity");
 }
 for(size_t i=1;i<pv.size();++i)need(reinterpret_cast<const uint8_t*>(t->programs()->Get(i))==composed.data()+oldbase+pos(r->programs()->Get(i),0),"private program changed");
 need(!std::filesystem::exists(argv[4]),"immutable output exists");std::ofstream out(argv[4],std::ios::binary);out.write(reinterpret_cast<const char*>(composed.data()),composed.size());need(bool(out),"write failed");
 std::cout<<nlohmann::json{{"old_payload_offset",oldbase},{"prefix_payload_offset",prefixbase},{"all_kept_operations_and_private_programs_literal",true},{"replaced_operation",replaced},{"both_payloads_preserved",true},{"prefix_operations",n}}.dump()<<"\n";return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

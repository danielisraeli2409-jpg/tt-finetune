// Replace only certified Generic program resources/sources; keep all other tables literal.
#include "qualified_schema_ordered_002.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <cstring>
using namespace flatbuffers;namespace nn=tt::target::ttnn;using J=nlohmann::json;using Bytes=std::vector<uint8_t>;
static void need(bool x,const char*s){if(!x)throw std::runtime_error(s);}
static Bytes read(const char*p){std::ifstream f(p,std::ios::binary);need(bool(f),"file absent");return Bytes(std::istreambuf_iterator<char>(f),{});}
static std::string text(const std::string&p){auto v=read(p.c_str());return std::string(v.begin(),v.end());}
static const nn::TTNNBinary*verify(const Bytes&b){Verifier v(b.data(),b.size());need(nn::VerifySizePrefixedTTNNBinaryBuffer(v),"schema verification");auto*r=nn::GetSizePrefixedTTNNBinary(b.data());need(r->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","qualified schema identity");return r;}
static uint8_t*field(uint8_t*t,voffset_t k){auto*v=t-ReadScalar<soffset_t>(t);need(k<ReadScalar<voffset_t>(v),"missing vfield");auto o=ReadScalar<voffset_t>(v+k);need(o,"absent vfield");return t+o;}
struct Rel{uoffset_t owner;voffset_t key;size_t old;};struct VR{uoffset_t owner;size_t index,old;};
int main(int argc,char**argv){try{
 need(argc==4,"tool input output patch.json");need(!std::filesystem::exists(argv[2]),"immutable output already exists");
 auto old=read(argv[1]);auto*r=verify(old);std::ifstream jf(argv[3]);J patch;jf>>patch;
 need(patch.at("contract")=="EXACT_TILED_SFPU_DROPOUT_MASK_PROGRAM_V1","explicit contract required");
 std::map<std::pair<uint32_t,uint32_t>,J> changes;for(const auto&x:patch.at("changes"))need(changes.emplace(std::make_pair(x.at("program").get<uint32_t>(),x.at("operation").get<uint32_t>()),x).second,"duplicate change");
 FlatBufferBuilder b;b.ForceDefaults(true);b.CreateString("literal-attention-mask-overlay");std::vector<Rel>rel;std::vector<VR>vr;
 auto pos=[&](const void*p){auto n=static_cast<const uint8_t*>(p)-old.data();need(n>=0&&size_t(n)<old.size(),"old pointer range");return size_t(n);};
 std::vector<Offset<nn::Program>> programs;std::vector<std::tuple<uint32_t,uint32_t,size_t>>kept;
 uint32_t applied=0;
 for(uint32_t pi=0;pi<r->programs()->size();++pi){
  auto*p=r->programs()->Get(pi);bool modified=false;
  for(const auto&x:changes)if(x.first.first==pi)modified=true;
  if(!modified){programs.push_back(Offset<nn::Program>(1));continue;}
  std::vector<Offset<nn::Operation>>ops;
  for(uint32_t oi=0;oi<p->operations()->size();++oi){
   auto*o=p->operations()->Get(oi);auto found=changes.find({pi,oi});
   if(found==changes.end()){ops.push_back(Offset<nn::Operation>(1));kept.emplace_back(pi,oi,pos(o));continue;}
   auto*g=o->type_as_GenericOp();need(g&&g->program_as_ProgramDescriptor(),"only literal Generic ProgramDescriptor");
   auto*d=g->program_as_ProgramDescriptor();need(d->kernels()->size()==3&&(d->cbs()->size()==26||d->cbs()->size()==32),"original three-kernel three-CB shape");
   need(g->io_tensors()->size()>=4&&(!g->additional_args()||g->additional_args()->size()==0),"original RNG IO arity");
   need(!d->semaphores()||d->semaphores()->size()==0,"unexpected semaphore");
   std::vector<Offset<nn::KernelDescriptor>>ks;
   for(uint32_t ki=0;ki<3;++ki){
    auto*k=d->kernels()->Get(ki);auto src=b.CreateString(text(found->second.at(ki==0?"reader":ki==1?"compute":"writer")));
    Offset<void>config(1);auto type=k->config_type();
    if(ki==1){auto*c=k->config_as_ComputeKernelConfig();need(c,"compute configuration absent");std::unique_ptr<nn::ComputeKernelConfigT> cfg(c->UnPack());
     need(cfg->fp32_dest_acc_en&&cfg->math_approx_mode,"preserve qualified attention precision");need(cfg->unpack_to_dest_modes.size()<=37,"mode span");cfg->unpack_to_dest_modes.resize(37,tt::target::UnpackToDestMode::Default);
     config=nn::ComputeKernelConfig::Pack(b,cfg.get()).Union();
    }
    auto z=nn::CreateKernelDescriptor(b,src,k->source_type(),type,config,Offset<nn::CoreRangeSet>(1),
      k->ct_args()?Offset<nn::KernelCoreArgs>(1):0,k->rt_args()?Offset<Vector<Offset<nn::CoreRuntimeArgs>>>(1):0,
      k->common_rt_args()?Offset<nn::KernelCoreArgs>(1):0);
    if(ki!=1)rel.push_back({z.o,nn::KernelDescriptor::VT_CONFIG,pos(k->config())});
    rel.push_back({z.o,nn::KernelDescriptor::VT_CORE_RANGES,pos(k->core_ranges())});
    if(k->ct_args())rel.push_back({z.o,nn::KernelDescriptor::VT_CT_ARGS,pos(k->ct_args())});
    if(k->rt_args())rel.push_back({z.o,nn::KernelDescriptor::VT_RT_ARGS,pos(k->rt_args())});
    if(k->common_rt_args())rel.push_back({z.o,nn::KernelDescriptor::VT_COMMON_RT_ARGS,pos(k->common_rt_args())});
    ks.push_back(z);
   }
   std::vector<Offset<nn::KernelCBDescriptor>>cbs(d->cbs()->size(),Offset<nn::KernelCBDescriptor>(1));
   for(uint32_t cb=32;cb<37;++cb){
    auto format=nn::CreateKernelCBFormat(b,cb,tt::target::DataType::UInt32,4096);
    auto formats=b.CreateVector(std::vector<Offset<nn::KernelCBFormat>>{format});
    auto z=nn::CreateKernelCBDescriptor(b,4096,Offset<nn::CoreRangeSet>(1),formats,0);
    rel.push_back({z.o,nn::KernelCBDescriptor::VT_CORE_RANGE,pos(d->cbs()->Get(0)->core_range())});cbs.push_back(z);
   }
   auto cv=b.CreateVector(cbs);for(uint32_t cb=0;cb<d->cbs()->size();++cb)vr.push_back({cv.o,cb,pos(d->cbs()->Get(cb))});
   auto descriptor=nn::CreateProgramDescriptor(b,b.CreateVector(ks),d->semaphores()?Offset<Vector<Offset<nn::SemaphoreDescriptor>>>(1):0,cv);
   if(d->semaphores())rel.push_back({descriptor.o,nn::ProgramDescriptor::VT_SEMAPHORES,pos(d->semaphores())});
   auto gen=nn::CreateGenericOp(b,Offset<Vector<Offset<nn::TensorRef>>>(1),g->additional_args_type()?Offset<Vector<nn::ArgRef>>(1):0,
      g->additional_args()?Offset<Vector<Offset<void>>>(1):0,nn::ProgramType::ProgramDescriptor,descriptor.Union());
   rel.push_back({gen.o,nn::GenericOp::VT_IO_TENSORS,pos(g->io_tensors())});
   if(g->additional_args_type())rel.push_back({gen.o,nn::GenericOp::VT_ADDITIONAL_ARGS_TYPE,pos(g->additional_args_type())});
   if(g->additional_args())rel.push_back({gen.o,nn::GenericOp::VT_ADDITIONAL_ARGS,pos(g->additional_args())});
   auto op=nn::CreateOperation(b,nn::OpType::GenericOp,gen.Union(),o->debug_info()?Offset<String>(1):0,o->loc_info()?Offset<String>(1):0);
   if(o->debug_info())rel.push_back({op.o,nn::Operation::VT_DEBUG_INFO,pos(o->debug_info())});
   if(o->loc_info())rel.push_back({op.o,nn::Operation::VT_LOC_INFO,pos(o->loc_info())});
   ops.push_back(op);++applied;
  }
  auto ov=b.CreateVector(ops);for(uint32_t oi=0;oi<ops.size();++oi)if(!changes.count({pi,oi}))vr.push_back({ov.o,oi,pos(p->operations()->Get(oi))});
  auto pp=nn::CreateProgram(b,b.CreateString(p->name()),Offset<Vector<Offset<nn::TensorRef>>>(1),Offset<Vector<Offset<nn::TensorRef>>>(1),ov,
     p->dylibs()?Offset<Vector<Offset<tt::target::DynamicLib>>>(1):0,p->debug_info()?Offset<tt::target::DebugInfo>(1):0,p->private_(),p->mesh_shape(),
     p->semaphore_inputs()?Offset<Vector<Offset<nn::GlobalSemaphoreRef>>>(1):0);
  rel.push_back({pp.o,nn::Program::VT_INPUTS,pos(p->inputs())});rel.push_back({pp.o,nn::Program::VT_OUTPUTS,pos(p->outputs())});
  if(p->dylibs())rel.push_back({pp.o,nn::Program::VT_DYLIBS,pos(p->dylibs())});if(p->debug_info())rel.push_back({pp.o,nn::Program::VT_DEBUG_INFO,pos(p->debug_info())});
  if(p->semaphore_inputs())rel.push_back({pp.o,nn::Program::VT_SEMAPHORE_INPUTS,pos(p->semaphore_inputs())});programs.push_back(pp);
 }
 need(applied==changes.size()&&applied>0,"not every declared change applied");
 auto pv=b.CreateVector(programs);for(uint32_t pi=0;pi<programs.size();++pi)if(programs[pi].o==1)vr.push_back({pv.o,pi,pos(r->programs()->Get(pi))});
 auto result=nn::CreateTTNNBinary(b,r->version(),b.CreateString(r->schema_hash()),b.CreateString(r->ttmlir_git_hash()),Offset<tt::target::SystemDesc>(1),
    r->mlir()?Offset<tt::target::MLIR>(1):0,pv);rel.push_back({result.o,nn::TTNNBinary::VT_SYSTEM_DESC,pos(r->system_desc())});
 if(r->mlir())rel.push_back({result.o,nn::TTNNBinary::VT_MLIR,pos(r->mlir())});nn::FinishSizePrefixedTTNNBinaryBuffer(b,result);
 size_t prefix=b.GetSize(),shift=(prefix+63)/64*64;Bytes out(b.GetBufferPointer(),b.GetBufferPointer()+prefix);out.resize(shift,0);out.insert(out.end(),old.begin(),old.end());
 auto fix=[&](uint8_t*at,size_t oldpos){size_t from=at-out.data(),to=shift+oldpos;need(to>from&&to-from<=UINT32_MAX,"forward relocation");WriteScalar(at,uint32_t(to-from));};
 for(auto&x:rel)fix(field(out.data()+prefix-x.owner,x.key),x.old);for(auto&x:vr)fix(out.data()+prefix-x.owner+4+x.index*4,x.old);
 WriteScalar(out.data(),uint32_t(out.size()-4));auto*checked=verify(out);need(std::memcmp(out.data()+shift,old.data(),old.size())==0,"original bytes changed");
 for(auto [pi,oi,offset]:kept)need(reinterpret_cast<const uint8_t*>(checked->programs()->Get(pi)->operations()->Get(oi))==out.data()+shift+offset,"kept operation not literal");
 std::ofstream f(argv[2],std::ios::binary);f.write(reinterpret_cast<const char*>(out.data()),out.size());need(bool(f),"write failed");
 std::cout<<J{{"changed_Generic_programs",applied},{"original_payload_offset",shift},{"all_original_bytes_preserved",true},{"all_kept_operations_literal",true},{"all_original_IO_CT_RT_and_empty_vectors_preserved",true}}.dump()<<'\n';return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

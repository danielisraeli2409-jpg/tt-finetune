// Exact reflective clone plus checked source TensorRef overrides only.
// Reuse qualified003 raw copier: retain empty vectors, scalar bits and presence.
#include "qualified_schema_ordered_002.h"
#include "modular_flatbuffer_raw_override_721.h"
#include <filesystem>
#include <iostream>
#include <iterator>
#include <memory>
namespace n=tt::target::ttnn;
static void need(bool v,const char*s){if(!v)throw std::runtime_error(s);}
int main(int argc,char**argv){try{
 need(argc==5,"usage: input output public_input_port qualified_BFBS");
 need(!std::filesystem::exists(argv[2]),"immutable output exists");
 initialize_raw_schema(argv[4]);std::ifstream f(argv[1],std::ios::binary);need(bool(f),"input missing");
 std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(f),{}};
 flatbuffers::Verifier v(bytes.data(),bytes.size());need(n::VerifySizePrefixedTTNNBinaryBuffer(v),"original verification failed");
 const auto*b=n::GetSizePrefixedTTNNBinary(bytes.data());need(b->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","runtime schema identity");
 need(b->programs()->size()>=1,"main program required");for(size_t j=1;j<b->programs()->size();++j)need(b->programs()->Get(j)->inputs()->size()==0,"only zero-input constant subprograms allowed");const auto*p=b->programs()->Get(0);const auto port=std::stoull(argv[3]);
 need(port<p->inputs()->size(),"input bounds");const auto*source=p->inputs()->Get(port);const auto id=source->global_id();
 const n::TensorDesc*tiled=nullptr;std::vector<const n::TensorRef*> refs{source};
 for(const auto*op:*p->operations()){
  if(const auto*o=op->type_as_ToLayoutOp();o&&o->in()->global_id()==id){
   need(o->layout()==tt::target::TensorLayout::Tile&&!o->dtype().has_value(),"layout-only operation");
   need(!tiled,"single layout consumer");tiled=o->out()->desc();refs.push_back(o->in());
  }
  if(const auto*o=op->type_as_DeallocateOp();o&&o->in()->global_id()==id){need(!o->force(),"force deallocate forbidden");refs.push_back(o->in());}
 }
 need(tiled,"missing tiled output description");for(const auto*out:*p->outputs())need(out->global_id()!=id,"source is an output");
 flatbuffers::FlatBufferBuilder builder;builder.ForceDefaults(true);
 for(const auto*ref:refs){
  std::unique_ptr<n::TensorRefT> r(ref->UnPack());r->desc=std::make_unique<n::TensorDescT>(*std::unique_ptr<n::TensorDescT>(tiled->UnPack()));
  const auto replacement=n::TensorRef::Pack(builder,r.get());
  modular_raw::table_overrides.emplace(reinterpret_cast<const flatbuffers::Table*>(ref),flatbuffers::Offset<const flatbuffers::Table*>(replacement.o));
 }
 const auto root=raw_copy(builder,"tt.target.ttnn.TTNNBinary",b);n::FinishSizePrefixedTTNNBinaryBuffer(builder,root);
 flatbuffers::Verifier after(builder.GetBufferPointer(),builder.GetSize());need(n::VerifySizePrefixedTTNNBinaryBuffer(after),"candidate verification failed");
 std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),builder.GetSize());need(bool(out),"write failed");
 std::cout<<"EXACT_RAW_CLONE_STATIC_TILE_ABI;NOT_QUALIFIED\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

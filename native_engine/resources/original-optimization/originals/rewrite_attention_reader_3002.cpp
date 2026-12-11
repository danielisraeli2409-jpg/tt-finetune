// Reuse the accepted raw reflection clone. Change one exact reader string only.
// No core/CB rectangle, tensor, scalar, layout, semaphore or other field changes.
#include "qualified_schema_ordered_002.h"
#include "modular_flatbuffer_raw_string_override_736.h"
#include <filesystem>
#include <iostream>
#include <iterator>
namespace n = tt::target::ttnn;
static void need(bool x,const char*s){if(!x)throw std::runtime_error(s);}
static std::string text(const std::filesystem::path&p){
 std::ifstream f(p,std::ios::binary);need(bool(f),"missing immutable input");
 return {std::istreambuf_iterator<char>(f),{}};
}
int main(int argc,char**argv){try{
 need(argc==6,"input output BFBS old_reader new_reader");
 need(!std::filesystem::exists(argv[2]),"immutable output already exists");
 initialize_raw_schema(argv[3]);auto bytes=text(argv[1]);
 flatbuffers::Verifier verify(reinterpret_cast<const uint8_t*>(bytes.data()),bytes.size());
 need(n::VerifySizePrefixedTTNNBinaryBuffer(verify),"original verification");
 const auto*b=n::GetSizePrefixedTTNNBinary(bytes.data());
 need(b->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","qualified schema required");
 const auto before=text(argv[4]),after=text(argv[5]);
 need(!before.empty()&&before!=after,"reader must change");unsigned found=0;
 for(const auto*p:*b->programs())for(const auto*op:*p->operations())
  if(const auto*g=op->type_as_GenericOp();g&&g->program_as_ProgramDescriptor()){
   const auto*program=g->program_as_ProgramDescriptor();
   for(unsigned i=0;i<program->kernels()->size();++i){
    const auto*k=program->kernels()->Get(i);
    if(k->source()&&k->source()->str()==before){
     need(i==0&&program->kernels()->size()==3,"literal three-kernel reader required");
     need(program->semaphores()->size()==0,"unrepresented cross-core communication");
     modular_raw::string_overrides.emplace(k->source(),after);++found;
    }
   }
  }
 need(found==1,"exact reader must occur once");
 flatbuffers::FlatBufferBuilder builder;
 const auto root=raw_copy(builder,"tt.target.ttnn.TTNNBinary",b);
 n::FinishSizePrefixedTTNNBinaryBuffer(builder,root);
 flatbuffers::Verifier result(builder.GetBufferPointer(),builder.GetSize());
 need(n::VerifySizePrefixedTTNNBinaryBuffer(result),"candidate verification");
 std::ofstream out(argv[2],std::ios::binary);
 out.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),builder.GetSize());
 need(bool(out),"immutable write failed");std::cout<<"ONE_EXACT_READER_CHANGED;ALL_OTHER_FIELDS_RAW_PRESERVED\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

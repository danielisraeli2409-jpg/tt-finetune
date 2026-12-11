// Reuse the qualified raw FlatBuffer clone; change one exact source string.
// No CB, grid, dtype, scalar, schedule, layout or tensor-port field changes.
#include "qualified_schema_ordered_002.h"
#include "modular_flatbuffer_raw_vector_override12853.h"
#include <filesystem>
#include <iostream>
namespace n=tt::target::ttnn;
void need(bool b,const char* m){if(!b)throw std::runtime_error(m);}
std::string text(const std::filesystem::path& p){std::ifstream f(p,std::ios::binary);need(bool(f),"missing input");return {std::istreambuf_iterator<char>(f),{}};}
int main(int argc,char**argv){try{
 need(argc==6,"input output BFBS before.cpp after.cpp");
 need(!std::filesystem::exists(argv[2]),"immutable output exists");
 initialize_raw_schema(argv[3]);auto bytes=text(argv[1]);
 flatbuffers::Verifier check(reinterpret_cast<const uint8_t*>(bytes.data()),bytes.size());
 need(n::VerifySizePrefixedTTNNBinaryBuffer(check),"original binary verification");
 const auto* binary=n::GetSizePrefixedTTNNBinary(bytes.data());
 const auto before=text(argv[4]),after=text(argv[5]);
 need(!before.empty()&&!after.empty()&&before!=after,"one real source change required");
 unsigned matched=0;
 for(const auto* p:*binary->programs())for(const auto* op:*p->operations())
  if(const auto* g=op->type_as_GenericOp();g&&g->program_as_ProgramDescriptor())
   for(const auto* k:*g->program_as_ProgramDescriptor()->kernels())
    if(k->source()&&k->source()->str()==before){++matched;modular_raw::string_overrides.emplace(k->source(),after);}
 need(matched==1,"source must match exactly one kernel");
 flatbuffers::FlatBufferBuilder builder;auto root=raw_copy(builder,"tt.target.ttnn.TTNNBinary",binary);
 n::FinishSizePrefixedTTNNBinaryBuffer(builder,root);
 flatbuffers::Verifier result(builder.GetBufferPointer(),builder.GetSize());
 need(n::VerifySizePrefixedTTNNBinaryBuffer(result),"candidate binary verification");
 std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),builder.GetSize());
 need(bool(out),"candidate write failed");std::cout<<"EXACT_READER_ONLY_IMAGE_READY;NOT_ACCEPTED\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

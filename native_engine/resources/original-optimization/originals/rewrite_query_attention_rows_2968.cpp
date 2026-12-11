// Experimental schedule-only rewrite using the accepted raw reflection clone.
// Preserve raw scalar bits, field presence, tensor ports and every non-schedule
// field. Change only three exactly matched sources and their represented grid.
#include "qualified_schema_ordered_002.h"
#include "modular_flatbuffer_raw_string_override_736.h"
#include <filesystem>
#include <iostream>
#include <iterator>
#include <array>
#include <cstring>
namespace n=tt::target::ttnn;
static void need(bool x,const char*s){if(!x)throw std::runtime_error(s);}
static std::string text(const std::filesystem::path&p){std::ifstream f(p,std::ios::binary);need(bool(f),"missing input");return {std::istreambuf_iterator<char>(f),{}};}
int main(int argc,char**argv){try{
 need(argc==9,"input output BFBS source_dir new_x new_y old_x old_y");
 need(!std::filesystem::exists(argv[2]),"immutable output exists");
 const int nx=std::stoi(argv[5]),ny=std::stoi(argv[6]),ox=std::stoi(argv[7]),oy=std::stoi(argv[8]);
 need(nx>0&&nx<=11&&ny>0&&ny<=10&&ox>0&&oy>0,"unrepresented qualified core grid");
 initialize_raw_schema(argv[3]);auto bytes=text(argv[1]);
 flatbuffers::Verifier verify(reinterpret_cast<const uint8_t*>(bytes.data()),bytes.size());
 need(n::VerifySizePrefixedTTNNBinaryBuffer(verify),"original verification");
 const auto*b=n::GetSizePrefixedTTNNBinary(bytes.data());
 need(b->schema_hash()->str()=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","qualified schema required");
 std::array<std::string,3>before,after;std::array<unsigned,3>found{};
 for(size_t i=0;i<3;++i){auto stem=std::filesystem::path(argv[4])/std::to_string(i);
  before[i]=text(stem.string()+"-before.cpp");after[i]=text(stem.string()+"-after.cpp");
  need(!before[i].empty()&&before[i]!=after[i],"schedule source unchanged or empty");}
 for(const auto*p:*b->programs())for(const auto*op:*p->operations())
  if(const auto*g=op->type_as_GenericOp();g&&g->program_as_ProgramDescriptor()){
   unsigned selected=0;
   for(const auto*k:*g->program_as_ProgramDescriptor()->kernels())for(size_t i=0;i<3;++i)
    if(k->source()&&k->source()->str()==before[i]){
     need(k->core_ranges()&&k->core_ranges()->core_ranges()->size()==1,"single origin rectangle required");
     const auto*range=k->core_ranges()->core_ranges()->Get(0);
     need(range->start_coord().x()==0&&range->start_coord().y()==0,"nonorigin rectangle");
     // Descriptors may share the same immutable rectangle table. An already
     // changed rectangle is accepted only when it equals this exact target.
     const auto&end=range->end_coord();
     need((end.x()==unsigned(ox-1)&&end.y()==unsigned(oy-1))||
          (end.x()==unsigned(nx-1)&&end.y()==unsigned(ny-1)),"unexpected original grid");
     const n::CoreCoord replacement(nx-1,ny-1);
     std::memcpy(const_cast<n::CoreCoord*>(&end),&replacement,sizeof replacement);
     modular_raw::string_overrides.emplace(k->source(),after[i]);++found[i];++selected;
    }
   if(selected){
    need(selected==3,"entire matched numerical program required");
    const auto*program=g->program_as_ProgramDescriptor();
    need(program->semaphores()->size()==0,"unrepresented cross-core semaphore");
    for(const auto*cb:*program->cbs()){
     const auto*ranges=cb->core_range()->core_ranges();
     need(ranges->size()==1,"single origin CB rectangle required");
     const auto*range=ranges->Get(0);const auto&end=range->end_coord();
     need(range->start_coord().x()==0&&range->start_coord().y()==0,"nonorigin CB rectangle");
     need((end.x()==unsigned(ox-1)&&end.y()==unsigned(oy-1))||
          (end.x()==unsigned(nx-1)&&end.y()==unsigned(ny-1)),"unexpected original CB grid");
     const n::CoreCoord replacement(nx-1,ny-1);
     std::memcpy(const_cast<n::CoreCoord*>(&end),&replacement,sizeof replacement);
    }
   }
  }
 need(found[0]==1&&found[1]==1&&found[2]==1,"each exact source must match once");
 flatbuffers::FlatBufferBuilder builder;
 const auto root=raw_copy(builder,"tt.target.ttnn.TTNNBinary",b);
 n::FinishSizePrefixedTTNNBinaryBuffer(builder,root);
 flatbuffers::Verifier final_verify(builder.GetBufferPointer(),builder.GetSize());
 need(n::VerifySizePrefixedTTNNBinaryBuffer(final_verify),"candidate verification");
 std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),builder.GetSize());
 need(bool(out),"write failed");std::cout<<"THREE_SCHEDULE_SOURCES_AND_GRID_CHANGED;NOT_QUALIFIED\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

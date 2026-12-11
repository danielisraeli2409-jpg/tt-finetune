// Experimental scheduling-only patch. Every other binary byte stays literal.
#include "qualified_schema_ordered_002.h"
#include <flatbuffers/table.h>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <vector>
namespace n=tt::target::ttnn;
using J=nlohmann::json;
using C=n::MatmulMultiCoreReuseMultiCastProgramConfig;
static void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
int main(int argc,char**argv){try{
 need(argc==4,"input output scheduleJSON");need(!std::filesystem::exists(argv[2]),"immutable output exists");
 std::ifstream in(argv[1],std::ios::binary);need(bool(in),"input missing");
 std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),{}),original=bytes;
 flatbuffers::Verifier before(bytes.data(),bytes.size());need(n::VerifySizePrefixedTTNNBinaryBuffer(before),"input verification");
 auto*root=n::GetSizePrefixedTTNNBinary(bytes.data());std::ifstream sf(argv[3]);J spec;sf>>spec;
 need(spec.at("contract")=="K1_FP32_DEST_OUTPUT_BLOCK_SCHEDULE_ONLY_V1","wrong schedule contract");
 std::map<const C*,J> patches;std::set<std::pair<uint32_t,uint32_t>> selected;
 for(const auto&row:spec.at("operations")){
  uint32_t pi=row.at("program"),oi=row.at("operation");need(pi<root->programs()->size(),"program index");
  auto*p=root->programs()->Get(pi);need(oi<p->operations()->size(),"operation index");
  auto*m=p->operations()->Get(oi)->type_as_MatmulOp();need(m,"only MatmulOp allowed");
  auto*c=m->matmul_program_config_as_MatmulMultiCoreReuseMultiCastProgramConfig();need(c,"2D multicast config required");
  need(c->in0_block_w()==1&&c->out_subblock_h()==1,"qualified K1 and row subblock required");
  const auto&a=row.at("original");const auto&b=row.at("candidate");
  need(c->out_block_h()==a.at("out_block_h")&&c->out_block_w()==a.at("out_block_w")&&
       c->per_core_m()==a.at("per_core_m")&&c->per_core_n()==a.at("per_core_n"),"old scheduling mismatch");
  need(b.at("in0_block_w")==a.at("in0_block_w")&&b.at("out_subblock_h")==a.at("out_subblock_h")&&
       b.at("out_subblock_w")==a.at("out_subblock_w"),"numerical block contract changed");
  auto[it,inserted]=patches.emplace(c,row);if(!inserted)need(it->second.at("candidate")==b,"shared config conflict");
  need(selected.emplace(pi,oi).second,"duplicate selected operation");
 }
 need(!patches.empty(),"empty scheduling patch");
 // Flatbuffer tables may be shared: never change an unselected consumer.
 for(uint32_t pi=0;pi<root->programs()->size();++pi){auto*p=root->programs()->Get(pi);
  for(uint32_t oi=0;oi<p->operations()->size();++oi){auto*o=p->operations()->Get(oi);const C*c=nullptr;
   if(auto*m=o->type_as_MatmulOp())c=m->matmul_program_config_as_MatmulMultiCoreReuseMultiCastProgramConfig();
   else if(auto*l=o->type_as_LinearOp())c=l->matmul_program_config_as_MatmulMultiCoreReuseMultiCastProgramConfig();
   if(c&&patches.count(c))need(selected.count({pi,oi}),"shared schedule has unselected consumer");
  }
 }
 std::set<size_t> allowed;
 for(const auto&[c,row]:patches){auto*t=reinterpret_cast<flatbuffers::Table*>(const_cast<C*>(c));
  for(const auto&[field,key]:std::vector<std::pair<flatbuffers::voffset_t,const char*>>{
      {C::VT_OUT_BLOCK_H,"out_block_h"},{C::VT_OUT_BLOCK_W,"out_block_w"},
      {C::VT_PER_CORE_M,"per_core_m"},{C::VT_PER_CORE_N,"per_core_n"}}){
   need(t->CheckField(field),"cannot insert absent field in literal patch");
   auto*address=t->GetAddressOf(field);size_t start=address-bytes.data();
   for(size_t j=0;j<8;++j)allowed.insert(start+j);
   need(t->SetField<uint64_t>(field,row.at("candidate").at(key).get<uint64_t>()),"scalar mutation failed");
  }
 }
 for(size_t i=0;i<bytes.size();++i)if(bytes[i]!=original[i])need(allowed.count(i),"non-scheduling byte changed");
 flatbuffers::Verifier after(bytes.data(),bytes.size());need(n::VerifySizePrefixedTTNNBinaryBuffer(after),"output verification");
 std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());need(bool(out),"output write failed");
 std::cout<<"LITERAL_K1_OUTPUT_SCHEDULE_ONLY_PATCH "<<selected.size()<<'\n';
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

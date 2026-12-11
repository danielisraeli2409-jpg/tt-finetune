// Keep literal SDK dQ Multiply; KV values already produced by a qualified region.
// Explicit output aliases,not a readonly/alias lifetime inference.
#include "qualified_schema_ordered_002.h"
#include "modular_raw_vector_override_3102.h"
#include <nlohmann/json.hpp>
#include <bit>
#include <filesystem>
#include <iostream>
namespace n=tt::target::ttnn;using J=nlohmann::json;
static void need(bool x,const char*s){if(!x)throw std::runtime_error(s);}
int main(int argc,char**argv){try{
 need(argc==5,"input output BFBS proofJSON");need(!std::filesystem::exists(argv[2]),"immutable output exists");
 initialize_raw_schema(argv[3]);std::ifstream file(argv[1],std::ios::binary);std::vector<uint8_t>bytes((std::istreambuf_iterator<char>(file)),{});
 flatbuffers::Verifier before(bytes.data(),bytes.size());need(n::VerifySizePrefixedTTNNBinaryBuffer(before),"input verification");
 auto*root=n::GetSizePrefixedTTNNBinary(bytes.data());std::ifstream specfile(argv[4]);J spec;specfile>>spec;
 need(spec.at("contract")=="SDK_DQ_SCALE_WITH_EXPLICIT_COMPLETED_KV_PASSTHROUGH_V1","proof contract");
 auto*p=root->programs()->Get(0);need(p->inputs()->size()==5&&p->outputs()->size()==3,"original update arity");
 const uint32_t dq=spec.at("DQ_input"),dk=spec.at("DK_partial_input"),dv=spec.at("DV_partial_input");
 need(dq<5&&dk<5&&dv<5&&dq!=dk&&dq!=dv&&dk!=dv,"distinct input ports");
 uint32_t constants=0;
 for(uint32_t i=1;i<root->programs()->size();++i)for(auto*op:*root->programs()->Get(i)->operations())
  if(auto*full=op->type_as_FullOp()){
   need(full->fill_value_as_FP()&&full->dtype().value()==tt::target::DataType::Float32,"literal FP32 scalar required");
   need(std::bit_cast<uint32_t>(full->fill_value_as_FP()->value())==spec.at("expected_scalar_bits").get<uint32_t>(),"unmodified scalar bits differ");
   need(full->shape()->size()==4&&std::all_of(full->shape()->begin(),full->shape()->end(),[](auto d){return d==1;}),"scalar broadcast shape");++constants;
  }
 need(constants==1,"exactly one original scalar FullOp required");
 flatbuffers::FlatBufferBuilder b;std::vector<flatbuffers::Offset<const flatbuffers::Table*>>inputs,outputs,ops;
 for(auto port:{dq,dk,dv})inputs.emplace_back(raw_copy(b,"tt.target.ttnn.TensorRef",p->inputs()->Get(port)).o);
 outputs.emplace_back(raw_copy(b,"tt.target.ttnn.TensorRef",p->outputs()->Get(0)).o);
 outputs.emplace_back(raw_copy(b,"tt.target.ttnn.TensorRef",p->inputs()->Get(dk)).o);
 outputs.emplace_back(raw_copy(b,"tt.target.ttnn.TensorRef",p->inputs()->Get(dv)).o);
 for(uint32_t index:spec.at("kept_operations").get<std::vector<uint32_t>>()){
  need(index<p->operations()->size(),"operation proof index");auto*op=p->operations()->Get(index);
  need(op->type_as_LoadCachedOp()||op->type_as_EltwiseBinaryOp()||op->type_as_DeallocateOp(),"unqualified update operation");
  ops.emplace_back(raw_copy(b,"tt.target.ttnn.Operation",op).o);
 }
 auto*table=reinterpret_cast<const flatbuffers::Table*>(p);
 modular_raw::vector_overrides.emplace(std::make_pair(table,n::Program::VT_INPUTS),b.CreateVector(inputs).o);
 modular_raw::vector_overrides.emplace(std::make_pair(table,n::Program::VT_OUTPUTS),b.CreateVector(outputs).o);
 modular_raw::vector_overrides.emplace(std::make_pair(table,n::Program::VT_OPERATIONS),b.CreateVector(ops).o);
 auto output=raw_copy(b,"tt.target.ttnn.TTNNBinary",root);n::FinishSizePrefixedTTNNBinaryBuffer(b,output);
 flatbuffers::Verifier after(b.GetBufferPointer(),b.GetSize());need(n::VerifySizePrefixedTTNNBinaryBuffer(after),"output verification");
 std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<const char*>(b.GetBufferPointer()),b.GetSize());need(bool(out),"output write");
 std::cout<<"LITERAL_DQ_SCALE_AND_TYPED_KV_OUTPUT_ALIASES_EMITTED\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

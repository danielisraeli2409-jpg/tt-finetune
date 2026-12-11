// Reuse a literal typed SDK subgraph. Raw scalars and retained operations stay
// byte-preserving; only root inputs/outputs/operation vectors are selected.
#include "qualified_schema_ordered_002.h"
#include "modular_raw_vector_override_3102.h"
#include <nlohmann/json.hpp>
#include <bit>
#include <filesystem>
#include <iostream>
namespace n=tt::target::ttnn;using J=nlohmann::json;
static void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
int main(int argc,char**argv){try{
 need(argc==5,"input output BFBS proofJSON");need(!std::filesystem::exists(argv[2]),"immutable output exists");
 initialize_raw_schema(argv[3]);std::ifstream in(argv[1],std::ios::binary);std::vector<uint8_t>bytes((std::istreambuf_iterator<char>(in)),{});
 flatbuffers::Verifier before(bytes.data(),bytes.size());need(n::VerifySizePrefixedTTNNBinaryBuffer(before),"input verification");
 auto*root=n::GetSizePrefixedTTNNBinary(bytes.data());std::ifstream specfile(argv[4]);J spec;specfile>>spec;
 need(spec.at("contract")=="LITERAL_TYPED_SDK_ROOT_SUBGRAPH_V1","proof contract");auto*p=root->programs()->Get(0);
 std::vector<const n::TensorRef*>ins,outs;const auto mode=spec.at("mode").get<std::string>();
 if(mode=="RESHAPE_PORT_SELECTION"){
  need(p->inputs()->size()==p->outputs()->size(),"view arity");
  for(auto*op:*p->operations())need(op->type_as_ReshapeOp(),"literal reshape-only root required");
  for(uint32_t at:spec.at("selected_ports").get<std::vector<uint32_t>>()){
   need(at<p->inputs()->size(),"view port");ins.push_back(p->inputs()->Get(at));outs.push_back(p->outputs()->Get(at));
  }
 }else if(mode=="FULL_SPAN_SCALAR_MULTIPLY"){
  need(p->inputs()->size()==5&&p->outputs()->size()==3,"original recurrence root required");
  auto at=spec.at("multiply_operation").get<uint32_t>();need(at<p->operations()->size(),"multiply index");
  auto*mul=p->operations()->Get(at)->type_as_EltwiseBinaryOp();need(mul&&mul->type()==n::EltwiseBinaryOpType::Multiply,"literal Multiply required");
  auto input=spec.at("source_input").get<uint32_t>();need(input<p->inputs()->size()&&p->inputs()->Get(input)->global_id()==mul->lhs()->global_id(),"multiply input identity");
  ins.push_back(p->inputs()->Get(input));outs.push_back(mul->out());uint32_t constants=0;
  for(uint32_t i=1;i<root->programs()->size();++i)for(auto*op:*root->programs()->Get(i)->operations())if(auto*f=op->type_as_FullOp()){
   need(f->fill_value_as_FP()&&f->dtype().value()==tt::target::DataType::Float32,"FP32 scalar required");
   need(std::bit_cast<uint32_t>(f->fill_value_as_FP()->value())==spec.at("expected_scalar_bits").get<uint32_t>(),"scalar raw bits differ");
   need(f->shape()->size()==4&&std::all_of(f->shape()->begin(),f->shape()->end(),[](auto d){return d==1;}),"scalar shape");++constants;
  }need(constants==1,"one original scalar constant required");
 }else if(mode=="POST_CONCAT_ADJOINT_TAIL"){
  auto at=spec.at("concat_operation").get<uint32_t>();need(at<p->operations()->size(),"concat index");
  auto*cat=p->operations()->Get(at)->type_as_ConcatOp();need(cat&&cat->dim()==2,"sequence concat required");ins.push_back(cat->out());
  for(uint32_t port:spec.at("retained_input_ports").get<std::vector<uint32_t>>()){
   need(port<p->inputs()->size(),"tail root input");ins.push_back(p->inputs()->Get(port));
  }
  for(auto*r:*p->outputs())outs.push_back(r);
 }else throw std::runtime_error("unknown literal subgraph mode");
 need(!ins.empty()&&!outs.empty(),"empty subgraph");
 flatbuffers::FlatBufferBuilder b;std::vector<flatbuffers::Offset<const flatbuffers::Table*>>ii,oo,operations;
 for(auto*r:ins)ii.emplace_back(raw_copy(b,"tt.target.ttnn.TensorRef",r).o);
 for(auto*r:outs)oo.emplace_back(raw_copy(b,"tt.target.ttnn.TensorRef",r).o);
 for(uint32_t at:spec.at("kept_operations").get<std::vector<uint32_t>>()){
  need(at<p->operations()->size(),"retained operation index");operations.emplace_back(raw_copy(b,"tt.target.ttnn.Operation",p->operations()->Get(at)).o);
 }
 auto*table=reinterpret_cast<const flatbuffers::Table*>(p);
 modular_raw::vector_overrides.emplace(std::make_pair(table,n::Program::VT_INPUTS),b.CreateVector(ii).o);
 modular_raw::vector_overrides.emplace(std::make_pair(table,n::Program::VT_OUTPUTS),b.CreateVector(oo).o);
 modular_raw::vector_overrides.emplace(std::make_pair(table,n::Program::VT_OPERATIONS),b.CreateVector(operations).o);
 auto out=raw_copy(b,"tt.target.ttnn.TTNNBinary",root);n::FinishSizePrefixedTTNNBinaryBuffer(b,out);
 flatbuffers::Verifier after(b.GetBufferPointer(),b.GetSize());need(n::VerifySizePrefixedTTNNBinaryBuffer(after),"output verification");
 std::ofstream file(argv[2],std::ios::binary);file.write(reinterpret_cast<const char*>(b.GetBufferPointer()),b.GetSize());need(bool(file),"output write");
 std::cout<<"LITERAL_TYPED_ROOT_SUBGRAPH "<<mode<<'\n';
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

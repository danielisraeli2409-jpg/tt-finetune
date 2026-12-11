// Explicit proven BF16 input tilization hoist; no numerical operation edits.
#include "qualified_schema_ordered_002.h"
#include "modular_raw_vector_override_3102.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <iostream>
#include <set>
namespace n=tt::target::ttnn;using J=nlohmann::json;
static void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
int main(int argc,char**argv){try{
 need(argc==5,"input output BFBS proofJSON");need(!std::filesystem::exists(argv[2]),"immutable image exists");
 initialize_raw_schema(argv[3]);std::ifstream in(argv[1],std::ios::binary);
 std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),{});
 flatbuffers::Verifier before(bytes.data(),bytes.size());need(n::VerifySizePrefixedTTNNBinaryBuffer(before),"input verification");
 auto *root=n::GetSizePrefixedTTNNBinary(bytes.data());std::ifstream specfile(argv[4]);J spec;specfile>>spec;
 need(spec.at("contract")=="DIRECT_BF16_INPUT_TILIZE_ONLY_READ_CONSUMERS_V1","proof contract");
 const uint32_t program_index=spec.at("program");auto *program=root->programs()->Get(program_index);
 std::map<uint32_t,const n::TensorRef*> substitutions;std::set<uint32_t> removals;
 for(const auto &row:spec.at("ports")){
  const uint32_t port=row.at("port"),oi=row.at("to_layout_operation");auto *input=program->inputs()->Get(port);
  auto *op=program->operations()->Get(oi);auto *layout=op->type_as_ToLayoutOp();need(layout,"selected op not ToLayout");
  need(input->global_id()==row.at("original_id")&&layout->in()->global_id()==input->global_id(),"input/layout identity");
  auto *out=layout->out();need(out->global_id()==row.at("tiled_id"),"tiled identity");
  need(input->desc()->layout()->memory_desc()->data_type()==tt::target::DataType::BFloat16&&
       out->desc()->layout()->memory_desc()->data_type()==tt::target::DataType::BFloat16,"only actual BF16");
  need(input->desc()->layout()->memory_desc()->tile_shape()->x()==1&&
       input->desc()->layout()->memory_desc()->tile_shape()->y()==1&&
       out->desc()->layout()->memory_desc()->tile_shape()->x()==32&&
       out->desc()->layout()->memory_desc()->tile_shape()->y()==32,"literal row->tile");
  need(substitutions.emplace(port,out).second&&removals.insert(oi).second,"duplicate substitution");
  for(uint32_t di:row.at("deallocation_operations").get<std::vector<uint32_t>>()){
   auto *dealloc=program->operations()->Get(di)->type_as_DeallocateOp();need(dealloc,"deallocation proof op type");
   auto id=dealloc->in()->global_id();need(id==input->global_id()||id==out->global_id(),"unrelated deallocation");
   need(removals.insert(di).second,"duplicate removal");
  }
 }
 need(!substitutions.empty(),"no eligible input");flatbuffers::FlatBufferBuilder b;
 std::vector<flatbuffers::Offset<const flatbuffers::Table*>> inputs,ops;
 for(uint32_t i=0;i<program->inputs()->size();++i){
  auto *value=substitutions.count(i)?substitutions.at(i):program->inputs()->Get(i);
  inputs.emplace_back(raw_copy(b,"tt.target.ttnn.TensorRef",value).o);
 }
 for(uint32_t i=0;i<program->operations()->size();++i)
  if(!removals.count(i))ops.emplace_back(raw_copy(b,"tt.target.ttnn.Operation",program->operations()->Get(i)).o);
 const auto *table=reinterpret_cast<const flatbuffers::Table*>(program);
 modular_raw::vector_overrides.emplace(std::make_pair(table,n::Program::VT_INPUTS),b.CreateVector(inputs).o);
 modular_raw::vector_overrides.emplace(std::make_pair(table,n::Program::VT_OPERATIONS),b.CreateVector(ops).o);
 auto out=raw_copy(b,"tt.target.ttnn.TTNNBinary",root);n::FinishSizePrefixedTTNNBinaryBuffer(b,out);
 flatbuffers::Verifier after(b.GetBufferPointer(),b.GetSize());need(n::VerifySizePrefixedTTNNBinaryBuffer(after),"output verification");
 std::ofstream file(argv[2],std::ios::binary);file.write(reinterpret_cast<const char*>(b.GetBufferPointer()),b.GetSize());need(bool(file),"output write");
 std::cout<<"RAW_BF16_INPUT_LAYOUT_PORTS_HOISTED "<<substitutions.size()<<" REMOVED_OPS "<<removals.size()<<'\n';
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

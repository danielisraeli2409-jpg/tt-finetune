// Isolated native initializer primitive. No accepted numerical image is rewritten.
#include "qualified_schema_ordered_002.h"
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
namespace n=tt::target::ttnn;
static void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
int main(int argc,char**argv){try{
 need(argc==6,"seed output rows cols dtype");
 std::ifstream f(argv[1],std::ios::binary);need(bool(f),"seed missing");
 std::vector<char>b((std::istreambuf_iterator<char>(f)),{});
 flatbuffers::Verifier verifier(reinterpret_cast<const uint8_t*>(b.data()),b.size());
 need(n::VerifySizePrefixedTTNNBinaryBuffer(verifier),"seed schema verification");
 auto root=std::unique_ptr<n::TTNNBinaryT>(n::GetSizePrefixedTTNNBinary(b.data())->UnPack());
 const int rows=std::stoi(argv[3]),cols=std::stoi(argv[4]),type=std::stoi(argv[5]);
 need(rows>=32&&cols>=32&&rows%32==0&&cols%32==0,"bounded aligned rank-two initializer only");
 need(type==0||type==2,"F32/BF16 only");
 need(!root->programs.empty()&&!root->programs[0]->inputs.empty(),"seed input missing");
 const auto &seed=*root->programs[0]->inputs[0];
 auto port=[&](uint32_t id,int r,int c){
  auto x=std::make_unique<n::TensorRefT>(seed);x->global_id=id;
  x->desc->shape={r,c};x->desc->local_shape={r,c};x->desc->mesh_shape={1,1};
  auto &m=*x->desc->layout->memory_desc;
  need(m.storage_type==n::StorageType::Device&&m.memory_config,"device seed layout required");
  need(m.tile_shape&&m.tile_shape->y()==32&&m.tile_shape->x()==32,"32x32 seed tile required");
  m.data_type=static_cast<tt::target::DataType>(type);return x;
 };
 auto program=std::make_unique<n::ProgramT>();program->name="exact_prefix_zero_tail_device_initializer";
 program->mesh_shape=std::make_unique<tt::target::Dim2d>(1,1);
 program->inputs.push_back(port(1,32,32));program->outputs.push_back(port(2,rows,cols));
 n::PadOpT pad;pad.in=port(1,32,32);pad.out=port(2,rows,cols);
 pad.padding={0,uint32_t(rows-32),0,uint32_t(cols-32)};pad.value=0.0f;pad.use_multicore=true;
 pad.memcfg=std::make_unique<n::MemoryConfigT>(*pad.out->desc->layout->memory_desc->memory_config);
 auto op=std::make_unique<n::OperationT>();op->type.Set(std::move(pad));
 op->loc_info="loc(exact_prefix_zero_tail_device_initializer)";
 op->debug_info="native PadOp;prefix copy and positive-zero fill";
 program->operations.push_back(std::move(op));root->programs.clear();root->programs.push_back(std::move(program));
 root->mlir.reset();flatbuffers::FlatBufferBuilder builder;
 n::FinishSizePrefixedTTNNBinaryBuffer(builder,n::TTNNBinary::Pack(builder,root.get()));
 flatbuffers::Verifier out_verify(builder.GetBufferPointer(),builder.GetSize());
 need(n::VerifySizePrefixedTTNNBinaryBuffer(out_verify),"new primitive verification");
 const auto *check=n::GetSizePrefixedTTNNBinary(builder.GetBufferPointer());
 const auto *checked_op=check->programs()->Get(0)->operations()->Get(0);
 need(checked_op->loc_info()&&checked_op->debug_info(),"runtime-required op strings absent");
 std::ofstream out(argv[2],std::ios::binary|std::ios::out);need(bool(out),"output unavailable");
 out.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),builder.GetSize());
 need(bool(out),"primitive write failed");std::cout<<"NATIVE_PAD_PRIMITIVE_EMITTED;NOT_HW_QUALIFIED\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

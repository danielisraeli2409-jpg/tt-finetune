// Existing 662 packed-window mechanism for direct multi-slice parameter readers.
// Only movement operations change; all public and child output ABIs remain.
#include "qualified_schema_ordered_002.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
namespace n = tt::target::ttnn;
static void need(bool x,const char *why){if(!x)throw std::runtime_error(why);}
template<class T>static std::unique_ptr<T> clone(const T&x){return std::make_unique<T>(x);}
static void shape(n::TensorRefT&r,int64_t rows,int64_t columns){
 need(rows>0&&columns>0&&rows<=INT32_MAX&&columns<=INT32_MAX,"window shape bounds");
 r.desc->shape={int32_t(rows),int32_t(columns)};r.desc->local_shape=r.desc->shape;
}
int main(int argc,char**argv){try{
 need(argc==6,"usage: input output begin_row end_row new_tensor_id");
 std::ifstream f(argv[1],std::ios::binary);need(bool(f),"input missing");
 std::vector<uint8_t>bytes{std::istreambuf_iterator<char>(f),{}};flatbuffers::Verifier verify(bytes.data(),bytes.size());
 need(n::VerifySizePrefixedTTNNBinaryBuffer(verify),"invalid original binary");
 std::unique_ptr<n::TTNNBinaryT>b(n::GetSizePrefixedTTNNBinary(bytes.data())->UnPack());
 need(b->schema_hash=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","unqualified schema");
 need(b->programs.size()==1,"one movement-only program required");auto&p=*b->programs[0];auto&ops=p.operations;
 need(p.inputs.size()==1&&ops.size()>=3,"one original packed input required");
 auto*layout=ops[0]->type.AsToLayoutOp();auto*d1=ops[1]->type.AsDeallocateOp();
 need(layout&&d1&&layout->layout==tt::target::TensorLayout::Tile&&!layout->dtype.has_value(),"layout-only reader required");
 need(layout->in->global_id==p.inputs[0]->global_id&&d1->in->global_id==layout->in->global_id&&!d1->force,"reader ownership changed");
 need(layout->in->desc->shape.size()==2,"rank-two reader required");
 const int64_t start=std::stoll(argv[3]),end=std::stoll(argv[4]),columns=layout->in->desc->shape[1];
 need(start>=0&&end>start&&end<=layout->in->desc->shape[0]&&start%32==0&&end%32==0&&columns%32==0,"aligned contained window required");
 auto original=clone(*layout->in);auto row=clone(*original);row->global_id=std::stoull(argv[5]);shape(*row,end-start,columns);
 auto tiled=clone(*layout->out);shape(*tiled,end-start,columns);auto source_id=layout->out->global_id;
 std::unique_ptr<std::remove_reference_t<decltype(*ops[0])>> selection;
 int uses=0;
 for(size_t i=2;i<ops.size();++i){
  if(auto*s=ops[i]->type.AsSliceOp();s&&s->in->global_id==source_id){
   auto*params=s->params.AsSliceStaticOpParams();need(params&&s->step==std::vector<int64_t>({1,1}),"dynamic or strided child");
   need(params->begins.size()==2&&params->ends.size()==2&&params->begins[0]>=start&&params->ends[0]<=end,"child outside selected window");
   if(!selection){
    selection=clone(*ops[i]);n::SliceOpT select(*s);select.in=clone(*original);select.out=clone(*row);
    auto*window=select.params.AsSliceStaticOpParams();window->begins={start,0};window->ends={end,columns};
    selection->type.Set(std::move(select));selection->debug_info="experimental bank-aware original TTNN packed reader window";
   }
   params->begins[0]-=start;params->ends[0]-=start;s->in=clone(*tiled);++uses;
  }else if(auto*d=ops[i]->type.AsDeallocateOp();d&&d->in->global_id==source_id){need(!d->force,"forced intermediate retirement");d->in=clone(*tiled);}
 }
 need(selection&&uses>0,"no direct packed consumers");
 auto release=clone(*ops[1]);release->type.AsDeallocateOp()->in=clone(*original);
 layout->in=clone(*row);layout->out=clone(*tiled);d1->in=clone(*row);
 ops.insert(ops.begin(),std::move(release));ops.insert(ops.begin(),std::move(selection));
 flatbuffers::FlatBufferBuilder builder;builder.ForceDefaults(true);n::FinishSizePrefixedTTNNBinaryBuffer(builder,n::TTNNBinary::Pack(builder,b.get()));
 flatbuffers::Verifier after(builder.GetBufferPointer(),builder.GetSize());need(n::VerifySizePrefixedTTNNBinaryBuffer(after),"candidate verifier failed");
 std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);need(bool(out),"output unavailable");
 out.write(reinterpret_cast<char*>(builder.GetBufferPointer()),builder.GetSize());need(bool(out),"output write failed");
 std::cout<<"window_rows="<<(end-start)<<" consumers="<<uses<<"\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

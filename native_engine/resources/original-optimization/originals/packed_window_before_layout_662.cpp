// Experimental generic packed-window transport lowering. No device/runtime imports.
// Reuses existing TTNN Slice and ToLayout implementations, not numerical kernels.
// The resident engine's packed-page principle applies before layout conversion:
// select only the needed bank-aware word window, preserve every consumer port.
#include "qualified_schema_ordered_002.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
namespace n = tt::target::ttnn;
static void need(bool x,const char *why){if(!x)throw std::runtime_error(why);}
template<class T> static std::unique_ptr<T> clone(const T &x){return std::make_unique<T>(x);}
static void shape(n::TensorRefT &r,int64_t rows,int64_t columns){
 need(rows>0&&columns>0&&rows<=INT32_MAX&&columns<=INT32_MAX,"window shape bounds");
 r.desc->shape={int32_t(rows),int32_t(columns)};r.desc->local_shape=r.desc->shape;
}
int main(int argc,char**argv){try{
 need(argc==5,"usage: input output begin_row end_row");
 std::ifstream f(argv[1],std::ios::binary);need(bool(f),"input missing");
 std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(f),{}};
 flatbuffers::Verifier verify(bytes.data(),bytes.size());
 need(n::VerifySizePrefixedTTNNBinaryBuffer(verify),"invalid original binary");
 std::unique_ptr<n::TTNNBinaryT> b(n::GetSizePrefixedTTNNBinary(bytes.data())->UnPack());
 need(b->schema_hash=="ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d","unqualified schema");
 need(b->programs.size()==1,"expected one program");auto &p=*b->programs[0];
 need(p.inputs.size()==1&&p.operations.size()>=6,"prefix shape");
 auto &ops=p.operations;auto *layout=ops[0]->type.AsToLayoutOp();
 auto *slice=ops[2]->type.AsSliceOp();auto *d1=ops[1]->type.AsDeallocateOp();auto *d2=ops[3]->type.AsDeallocateOp();
 need(layout&&slice&&d1&&d2,"unrecognized prefix");
 auto *prefix=slice->params.AsSliceStaticOpParams();
 need(prefix&&layout->layout==tt::target::TensorLayout::Tile&&!layout->dtype.has_value(),"conversion must be layout only");
 need(layout->in->global_id==p.inputs[0]->global_id&&layout->out->global_id==slice->in->global_id,"prefix edges");
 need(d1->in->global_id==layout->in->global_id&&d2->in->global_id==layout->out->global_id&&!d1->force&&!d2->force,"prefix retirement");
 need(layout->in->desc->shape.size()==2&&prefix->begins==std::vector<int64_t>({0,0})&&slice->step==std::vector<int64_t>({1,1}),"prefix slice geometry");
 int64_t start=std::stoll(argv[3]),end=std::stoll(argv[4]),columns=layout->in->desc->shape[1];
 need(start>=0&&end>start&&end<=prefix->ends[0]&&start%32==0&&end%32==0&&columns%32==0&&prefix->ends[1]==columns,"aligned contained window");
 auto row=clone(*layout->in);row->global_id=layout->out->global_id;shape(*row,end-start,columns);
 auto tiled=clone(*slice->out);shape(*tiled,end-start,columns);
 n::SliceOpT small(*slice);small.in=clone(*layout->in);small.out=clone(*row);
 auto *sp=small.params.AsSliceStaticOpParams();sp->begins={start,0};sp->ends={end,columns};
 n::ToLayoutOpT conversion(*layout);conversion.in=clone(*row);conversion.out=clone(*tiled);
 auto source_id=slice->out->global_id;int uses=0;
 for(size_t i=4;i<ops.size();++i){
  if(auto*s=ops[i]->type.AsSliceOp();s&&s->in->global_id==source_id){
   auto *v=s->params.AsSliceStaticOpParams();need(v&&s->step==std::vector<int64_t>({1,1}),"dynamic/strided child");
   need(v->begins.size()==2&&v->ends.size()==2&&v->begins[0]>=start&&v->ends[0]<=end,"child outside window");
   v->begins[0]-=start;v->ends[0]-=start;s->in=clone(*tiled);++uses;
   ops[i]->debug_info="experimental packed-window relative slice; unchanged output ABI";
  }else if(auto*d=ops[i]->type.AsDeallocateOp();d&&d->in->global_id==source_id){d->in=clone(*tiled);}
 }
 need(uses>0,"no packed consumers");
 ops[0]->type.Set(std::move(small));ops[2]->type.Set(std::move(conversion));d2->in=clone(*row);
 ops[0]->debug_info="experimental bank-aware packed-word window before layout";
 ops[2]->debug_info="experimental existing TTNN tilize of bounded packed window";
 flatbuffers::FlatBufferBuilder builder;builder.ForceDefaults(true);n::FinishSizePrefixedTTNNBinaryBuffer(builder,n::TTNNBinary::Pack(builder,b.get()));
 flatbuffers::Verifier after(builder.GetBufferPointer(),builder.GetSize());need(n::VerifySizePrefixedTTNNBinaryBuffer(after),"candidate verifier failed");
 std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);need(bool(out),"output unavailable");
 out.write(reinterpret_cast<char*>(builder.GetBufferPointer()),builder.GetSize());need(bool(out),"output write failed");
 std::cout<<"window_rows="<<(end-start)<<" original_rows="<<p.inputs[0]->desc->shape[0]<<" consumers="<<uses<<"\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

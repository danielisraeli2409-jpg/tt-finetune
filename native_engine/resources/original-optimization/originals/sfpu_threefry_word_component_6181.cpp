// Isolated uint32 ThreeFry feasibility control. No model or training acceptance.
#include "bounded_lookup_poison_runtime_6140.cpp"

static const std::string sfpu_threefry_reader6169=R"K(
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 const InterleavedAddrGen<true> src={.bank_base_address=get_arg_val<uint32_t>(0),.page_size=4096};
 for(uint32_t cb=0;cb<4;++cb){
  cb_reserve_back(cb,1);noc_async_read(get_noc_addr(cb,src),get_write_ptr(cb),4096);
  noc_async_read_barrier();cb_push_back(cb,1);
 }
}
)K";
static const std::string sfpu_threefry_compute6169=R"K(
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template<int Iterations>
inline void calculate_threefry_words6169(){
 for(int i=0;i<Iterations;++i){
  const sfpi::vInt raw_a=sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
  sfpi::vUInt a=sfpi::as<sfpi::vUInt>(raw_a);
  const sfpi::vInt raw_b=sfpi::dst_reg[32].mode<sfpi::DataLayout::I32>();
  sfpi::vUInt b=sfpi::as<sfpi::vUInt>(raw_b);
  const sfpi::vInt raw_k0=sfpi::dst_reg[64].mode<sfpi::DataLayout::I32>();
  const sfpi::vUInt k0=sfpi::as<sfpi::vUInt>(raw_k0);
  const sfpi::vInt raw_k1=sfpi::dst_reg[96].mode<sfpi::DataLayout::I32>();
  const sfpi::vUInt k1=sfpi::as<sfpi::vUInt>(raw_k1);
  const sfpi::vUInt k2=k0^k1^0x1bd11bdau;
  a=a+k0;b=b+k1;
  // Each constant rotation/injection is literal. Full uint32 wrap, no FP math.
  #define ROUND6169(R) a=a+b;b=(b<<R)|(b>>(32-R));b=b^a;
  ROUND6169(13) ROUND6169(15) ROUND6169(26) ROUND6169(6)
  a=a+k1;b=b+k2+1u;
  ROUND6169(17) ROUND6169(29) ROUND6169(16) ROUND6169(24)
  a=a+k2;b=b+k0+2u;
  ROUND6169(13) ROUND6169(15) ROUND6169(26) ROUND6169(6)
  a=a+k0;b=b+k1+3u;
  ROUND6169(17) ROUND6169(29) ROUND6169(16) ROUND6169(24)
  a=a+k1;b=b+k2+4u;
  ROUND6169(13) ROUND6169(15) ROUND6169(26) ROUND6169(6)
  a=a+k2;b=b+k0+5u;
  #undef ROUND6169
  sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>()=sfpi::as<sfpi::vInt>(a);
  sfpi::dst_reg[32].mode<sfpi::DataLayout::I32>()=sfpi::as<sfpi::vInt>(b);
  sfpi::dst_reg++;
 }
}
}
#endif
ALWI void threefry_words6169(uint32_t idst){
 MATH(SFPU_UNARY_CALL(DST_SYNC_MODE,DST_ACCUM_MODE,calculate_threefry_words6169,(8),idst,VectorMode::RC));
}
void kernel_main(){
 compute_kernel_hw_startup(0,0,4);
 for(uint32_t cb=0;cb<4;++cb)cb_wait_front(cb,1);
 cb_reserve_back(4,1);cb_reserve_back(5,1);
 tile_regs_acquire();
 copy_tile_to_dst_init_short_with_dt(0,0);
 for(uint32_t cb=0;cb<4;++cb)copy_tile(cb,0,cb);
 threefry_words6169(0);
 tile_regs_commit();tile_regs_wait();
 pack_reconfig_data_format(4);pack_tile<true>(0,4,0);pack_tile<true>(1,5,0);
 tile_regs_release();
 for(uint32_t cb=0;cb<4;++cb)cb_pop_front(cb,1);
 cb_push_back(4,1);cb_push_back(5,1);
}
)K";
static const std::string sfpu_threefry_writer6169=R"K(
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 const InterleavedAddrGen<true> dst={.bank_base_address=get_arg_val<uint32_t>(0),.page_size=4096};
 for(uint32_t cb=4;cb<6;++cb){
  cb_wait_front(cb,1);noc_async_write(get_read_ptr(cb),get_noc_addr(cb-4,dst),4096);
  noc_async_write_barrier();cb_pop_front(cb,1);
 }
}
)K";

static std::array<uint32_t,2> reference_threefry6169(uint32_t k0,uint32_t k1,uint32_t a,uint32_t b){
 constexpr uint32_t rotations[8]={13,15,26,6,17,29,16,24};
 const uint32_t k[3]={k0,k1,k0^k1^0x1bd11bdau};a+=k[0];b+=k[1];
 for(uint32_t r=0;r<20;++r){a+=b;const auto n=rotations[r%8];b=(b<<n)|(b>>(32-n));b^=a;
  if((r+1)%4==0){const auto s=(r+1)/4;a+=k[s%3];b+=k[(s+1)%3]+s;}}
 return {a,b};
}

extern "C" int tt_sfpu_threefry_word_control(const char*,const char*physical){
 using namespace tt::runtime;using namespace tt::tt_metal;using namespace tt::tt_metal::distributed;
 using J=nlohmann::json;
 std::unique_ptr<compact::Run,compact::Drain> owner(new compact::Run);
 try{
  configure();phase="sfpu_threefry_word_component_open";need(getNumAvailableDevices()==1,"one leased card");
  MeshDeviceOptions options;options.deviceIds={0};options.meshShape=std::vector<uint32_t>{1,1};options.numHWCQs=1;options.enableProgramCache=true;options.traceRegionSize=0;
  owner->device=openMeshDevice(options);auto device=*owner->device;auto*mesh=&device.as<MeshDevice>(DeviceRuntime::TTNN);const auto fds=fd_json(physical);
  need(mesh->num_dram_channels()==8&&getTraceRegionSize(device)==0,"qualified banks and disabled production trace");
  auto write=[](Buffer&b,const std::vector<uint32_t>&v){need(v.size()*4==b.size(),"exact write size");tt::tt_metal::detail::WriteToBuffer(b,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(v.data()),v.size()*4));};
  auto foreign=Buffer::create(mesh,32768,4096,BufferType::DRAM);
  auto foreignL1=Buffer::create(mesh,110*4096,4096,BufferType::L1);
  std::vector<uint32_t> sentinel(8192,0x81234567u),sentinelL1(110*1024,0x80000000u);write(*foreign,sentinel);write(*foreignL1,sentinelL1);
  auto input=Buffer::create(mesh,4*4096,4096,BufferType::DRAM),output=Buffer::create(mesh,2*4096,4096,BufferType::DRAM);
  auto p=CreateProgram();CoreCoord core{0,0};
  for(uint32_t cb=0;cb<6;++cb)CreateCircularBuffer(p,core,CircularBufferConfig(4096,{{cb,tt::DataFormat::UInt32}}).set_page_size(cb,4096));
  auto reader=CreateKernelFromString(p,sfpu_threefry_reader6169,core,DataMovementConfig{.processor=DataMovementProcessor::RISCV_0,.noc=NOC::NOC_0});
  auto compute=CreateKernelFromString(p,sfpu_threefry_compute6169,core,ComputeConfig{.math_fidelity=MathFidelity::HiFi4,.fp32_dest_acc_en=true,.math_approx_mode=false});
  auto writer=CreateKernelFromString(p,sfpu_threefry_writer6169,core,DataMovementConfig{.processor=DataMovementProcessor::RISCV_1,.noc=NOC::NOC_1});
  SetRuntimeArgs(p,reader,core,{uint32_t(input->address())});SetRuntimeArgs(p,writer,core,{uint32_t(output->address())});
  auto workload=std::make_unique<MeshWorkload>();workload->add_program(MeshCoordinateRange(MeshCoordinate(0,0),MeshCoordinate(0,0)),std::move(p));
  J cases=J::array();bool all=true;
  for(uint32_t generation=0;generation<4;++generation){
   std::vector<uint32_t> in(4096),expected(2048),actual(2048),poison(2048,0x7fc01234u);
   for(uint32_t i=0;i<1024;++i){
    const uint32_t c0=generation==0?i:generation==1?0xffffff80u+i:i*2654435761u;
    const uint32_t c1=generation<2?generation:~(i*0x91e10da5u);
    const uint32_t k0=(generation+1)*0x9e3779b9u^(i*0x13579bdu),k1=~k0^(i*0xabcdefu);
    in[i]=c0;in[1024+i]=c1;in[2048+i]=k0;in[3072+i]=k1;
    auto v=reference_threefry6169(k0,k1,c0,c1);expected[i]=v[0];expected[1024+i]=v[1];
   }
   write(*input,in);write(*output,poison);Finish(mesh->mesh_command_queue(uint8_t(0)));
   phase="sfpu_threefry_word_component_execute";EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)),*workload,false);Finish(mesh->mesh_command_queue(uint8_t(0)));
   tt::tt_metal::detail::ReadFromBuffer(*output,reinterpret_cast<uint8_t*>(actual.data()));
   uint64_t bad=0;J first=J::array();
   for(size_t i=0;i<actual.size();++i)if(actual[i]!=expected[i]){++bad;if(first.size()<8)first.push_back(J{{"word",i},{"actual",actual[i]},{"expected",expected[i]}});}
   all&=bad==0;cases.push_back(J{{"generation",generation},{"words",actual.size()},{"different_words",bad},{"first",first}});
   std::cerr<<"SFPU_THREEFRY_WORDS generation="<<generation<<" mismatches="<<bad<<"\n";
  }
  std::vector<uint32_t> a(sentinel.size()),b(sentinelL1.size());tt::tt_metal::detail::ReadFromBuffer(*foreign,reinterpret_cast<uint8_t*>(a.data()));tt::tt_metal::detail::ReadFromBuffer(*foreignL1,reinterpret_cast<uint8_t*>(b.data()));
  need(a==sentinel&&b==sentinelL1,"foreign holder changed");workload.reset();input.reset();output.reset();foreign.reset();foreignL1.reset();owner.reset();need(!scope_owners_quarantined,"component close failed");
  report=J{{"status",all?"SFPU_UINT32_THREEFRY_WORD_FEASIBILITY_PASS":"SFPU_UINT32_THREEFRY_WORD_MISMATCH;NOT_ACCEPTED"},{"cases",cases},{"all_raw_words_exact",all},
   {"device_closed",true},{"DRAM_and_L1_foreign_holders_preserved",true},{"physical_device_fds",J::parse(fds)},
   {"scope","PURE_WORD_FEASIBILITY;NO_UNIFORM_CONVERSION_OR_MODEL_OR_SPEEDUP_ACCEPTANCE"},{"production_TraceReplay",false}}.dump();return all?0:1;
  }catch(const std::exception&e){
  owner.reset();report=nlohmann::json{{"status","SFPU_THREEFRY_COMPONENT_FAILED"},{"error",e.what()},
    {"device_closed",!scope_owners_quarantined},{"no_model_or_performance_acceptance",true}}.dump();return 1;
 }
}

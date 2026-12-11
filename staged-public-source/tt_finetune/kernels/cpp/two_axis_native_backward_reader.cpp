#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    constexpr uint32_t st=@ST@,dt=@DT@,capacity=@CAP@,bh=@BH@;
    constexpr bool causal=@CAUSAL@;
    constexpr uint32_t window=@WINDOW@;
    Noc noc(0);
    const auto query=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,@CTA_OFFSET@>(),0>(),get_common_arg_val<uint32_t>(0),4096);
    const auto key=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,@CTA_OFFSET@>(),1>(),get_common_arg_val<uint32_t>(1),4096);
    const auto value=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<2,@CTA_OFFSET@>(),2>(),get_common_arg_val<uint32_t>(2),2048);
    const auto gradient=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<3,@CTA_OFFSET@>(),3>(),get_common_arg_val<uint32_t>(3),2048);
    const auto maxima=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<4,@CTA_OFFSET@>(),4>(),get_common_arg_val<uint32_t>(4),4096);
    const auto inverses=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<5,@CTA_OFFSET@>(),5>(),get_common_arg_val<uint32_t>(5),4096);
#if @PHASE@ != 0
    const auto corrections=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<6,@CTA_OFFSET@>(),6>(),get_common_arg_val<uint32_t>(6),4096);
#endif
    CircularBuffer q(0),k(1),dy(2),v(14),maximum((st%2)?6:7),inverse(11),correction(25);
    CircularBuffer mask(5),retained_mask(23),retained_key(22);
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<18,ckernel::PoolType::SUM,ckernel::ReduceDim::REDUCE_ROW>();
    for (uint32_t group=0;group<bh;++group) {
        for (uint32_t outer=0;outer<st;++outer) {
            for (uint32_t inner=0;inner<st;++inner) {
                const uint32_t qi=(@PHASE@==2)?inner:outer;
                const uint32_t ki=(@PHASE@==2)?outer:inner;
                const uint32_t qrow=group*st+qi,krow=group*st+ki;
                q.reserve_back(capacity);k.reserve_back(capacity);
                dy.reserve_back(capacity);v.reserve_back(capacity);
                noc.async_write_zeros(q,capacity*4096);noc.async_write_zeros(k,capacity*4096);
                noc.async_write_zeros(dy,capacity*2048);noc.async_write_zeros(v,capacity*2048);
                noc.write_zeros_l1_barrier();
                for (uint32_t d=0;d<dt;++d) {
                    noc.async_read(query,CoreLocalMem<uint32_t>(q.get_write_ptr()+d*4096),4096,{.page_id=qrow*dt+d},{});
                    noc.async_read(key,CoreLocalMem<uint32_t>(k.get_write_ptr()+d*4096),4096,{.page_id=krow*dt+d},{});
                    noc.async_read(gradient,CoreLocalMem<uint32_t>(dy.get_write_ptr()+d*2048),2048,{.page_id=qrow*dt+d},{});
                    noc.async_read(value,CoreLocalMem<uint32_t>(v.get_write_ptr()+d*2048),2048,{.page_id=krow*dt+d},{});
                }
                noc.async_read_barrier();q.push_back(capacity);k.push_back(capacity);
                dy.push_back(capacity);v.push_back(capacity);
                maximum.reserve_back(1);inverse.reserve_back(1);
                noc.async_read(maxima,CoreLocalMem<uint32_t>(maximum.get_write_ptr()),4096,{.page_id=qrow},{});
                noc.async_read(inverses,CoreLocalMem<uint32_t>(inverse.get_write_ptr()),4096,{.page_id=qrow},{});
                noc.async_read_barrier();maximum.push_back(1);inverse.push_back(1);
#if @PHASE@ != 0
                correction.reserve_back(1);
                noc.async_read(corrections,CoreLocalMem<uint32_t>(correction.get_write_ptr()),4096,{.page_id=qrow},{});
                noc.async_read_barrier();correction.push_back(1);
#endif
#if @PHASE@ == 1
                retained_key.reserve_back(capacity);noc.async_write_zeros(retained_key,capacity*4096);
                noc.write_zeros_l1_barrier();
                for (uint32_t d=0;d<dt;++d)
                    noc.async_read(key,CoreLocalMem<uint32_t>(retained_key.get_write_ptr()+d*4096),4096,{.page_id=krow*dt+d},{});
                noc.async_read_barrier();retained_key.push_back(capacity);
#endif
                mask.reserve_back(1);
#if @PHASE@ != 0
                retained_mask.reserve_back(1);
#endif
                volatile tt_l1_ptr uint32_t* first=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask.get_write_ptr());
#if @PHASE@ != 0
                volatile tt_l1_ptr uint32_t* second=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(retained_mask.get_write_ptr());
#endif
                for (uint32_t i=0;i<1024;++i) {
                    const uint32_t face=i/256;
                    const uint32_t row=qi*32+(face/2)*16+(i%256)/16;
                    const uint32_t col=ki*32+(face%2)*16+i%16;
                    const uint32_t bits=((!causal || col<=row) && (!window || col+window>row))?0x3f800000u:0u;
                    first[i]=bits;
#if @PHASE@ != 0
                    second[i]=bits;
#endif
                }
                mask.push_back(1);
#if @PHASE@ != 0
                retained_mask.push_back(1);
#endif
            }
        }
    }
}

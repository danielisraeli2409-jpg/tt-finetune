// Experimental single-core native row loop. No sequence-wide matrix buffers.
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
    const auto max_output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<4,@CTA_OFFSET@>(),3>(),get_common_arg_val<uint32_t>(3),4096);
    const auto inv_output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<5,@CTA_OFFSET@>(),4>(),get_common_arg_val<uint32_t>(4),4096);
    CircularBuffer q(0),k(1),mask(5),v(14),ready(20);
    constexpr uint32_t max_cb=(st%2)?6:7;
    CircularBuffer maximum(max_cb),inverse(11);
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<2,ckernel::PoolType::MAX,ckernel::ReduceDim::REDUCE_ROW>();
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<18,ckernel::PoolType::SUM,ckernel::ReduceDim::REDUCE_ROW>();
    for (uint32_t job=0;job<bh*st;++job) {
        const uint32_t group=job/st,qi=job%st;
        q.reserve_back(capacity);
        noc.async_write_zeros(q,capacity*4096);noc.write_zeros_l1_barrier();
        for (uint32_t d=0;d<dt;++d) {
            auto target=CoreLocalMem<uint32_t>(q.get_write_ptr()+d*4096);
            noc.async_read(query,target,4096,{.page_id=job*dt+d},{});
        }
        noc.async_read_barrier();q.push_back(capacity);
        for (uint32_t pass=0;pass<3;++pass) {
            if (pass==2) {
                // Explicit compute->reader epoch. At this point compact MAX
                // and inverse are complete and remain live through pass3.
                // Reader is their sole metadata publisher; writer never pops
                // these compute-owned FIFOs. Each is exactly one page, so
                // their physical base is stable across accumulator epochs.
                ready.wait_front(1);
                noc.async_write(CoreLocalMem<uint32_t>(maximum.get_read_ptr()),max_output,4096,{},{.page_id=job});
                noc.async_write(CoreLocalMem<uint32_t>(inverse.get_read_ptr()),inv_output,4096,{},{.page_id=job});
                noc.async_write_barrier();ready.pop_front(1);
            }
            for (uint32_t ki=0;ki<st;++ki) {
                k.reserve_back(capacity);
                noc.async_write_zeros(k,capacity*4096);noc.write_zeros_l1_barrier();
                for (uint32_t d=0;d<dt;++d) {
                    auto target=CoreLocalMem<uint32_t>(k.get_write_ptr()+d*4096);
                    noc.async_read(key,target,4096,{.page_id=(group*st+ki)*dt+d},{});
                }
                noc.async_read_barrier();k.push_back(capacity);
                mask.reserve_back(1);
                volatile tt_l1_ptr uint32_t* bits=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask.get_write_ptr());
                for (uint32_t i=0;i<1024;++i) {
                    const uint32_t face=i/256;
                    const uint32_t row=qi*32+(face/2)*16+(i%256)/16;
                    const uint32_t col=ki*32+(face%2)*16+i%16;
                    const bool permitted=(!causal || col<=row) && (!window || col+window>row);
                    bits[i]=permitted?0x3f800000u:0u;
                }
                mask.push_back(1);
                if (pass==2) {
                    v.reserve_back(capacity);
                    noc.async_write_zeros(v,capacity*2048);noc.write_zeros_l1_barrier();
                    for (uint32_t d=0;d<dt;++d) {
                        auto target=CoreLocalMem<uint32_t>(v.get_write_ptr()+d*2048);
                        noc.async_read(value,target,2048,{.page_id=(group*st+ki)*dt+d},{});
                    }
                    noc.async_read_barrier();v.push_back(capacity);
                }
            }
        }
    }
}

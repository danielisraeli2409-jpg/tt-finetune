"""Geometry-driven, exact-bit ThreeFry uniform source candidate.

Reuse the word-tested SFPU integer body. The uniform conversion constructs a
representable float in[1,2), then subtracts1 exactly. Public RNG/state ports and
the full-width key, counter, logical pair and physical-face mapping stay fixed.
This isolated candidate is not a production/default or accuracy acceptance.
"""
import math
import re
from pathlib import Path

R=Path(__file__).resolve().parent


def sources(rows,columns,low7=False,grid=(11,10)):
    gx,gy=grid;workers=gx*gy
    assert gx>0 and gy>0 and rows>0 and columns>0 and rows%32==columns%32==0
    assert rows*columns<=2**20
    jobs=rows*columns//1024;per_core=math.ceil(jobs/workers)
    # Literal integer body from the actual8192-word qualified component.
    parent=(R/'sfpu_threefry_word_component_6181.cpp').read_text()
    compute=re.search(r'sfpu_threefry_compute6169=R"K\((.*?)\)K";',parent,re.S)[1]
    compute=compute[:compute.index('void kernel_main(){')]
    convert='((a&0xfeu)<<15)'if low7 else'(a>>9)'
    compute+='''
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template<int Iterations>
inline void select_and_uniform6189(){
 for(int i=0;i<Iterations;++i){
  const sfpi::vInt raw_a=sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
  const sfpi::vInt raw_b=sfpi::dst_reg[32].mode<sfpi::DataLayout::I32>();
  const sfpi::vInt odd=sfpi::dst_reg[64].mode<sfpi::DataLayout::I32>();
  sfpi::vUInt a=sfpi::as<sfpi::vUInt>(raw_a);
  v_if(odd!=0){a=sfpi::as<sfpi::vUInt>(raw_b);}v_endif;
  const sfpi::vUInt one_plus=@CONVERT@|0x3f800000u;
  sfpi::dst_reg[0]=sfpi::as<sfpi::vFloat>(one_plus)-1.0f;
  sfpi::dst_reg++;
 }
}
}
#endif
ALWI void uniform_tile6189(uint32_t idst){
 MATH(SFPU_UNARY_CALL(DST_SYNC_MODE,DST_ACCUM_MODE,select_and_uniform6189,(8),idst,VectorMode::RC));
}
void kernel_main(){
 constexpr uint32_t jobs=@JOBS@,per_core=@PER_CORE@,workers=@WORKERS@;
 const uint32_t node=get_absolute_logical_y()*@GX@+get_absolute_logical_x();
 if(node>=jobs)return;
 compute_kernel_hw_startup(3,3,1);
 for(uint32_t local=0;local<per_core;++local){
  if(node+local*workers>=jobs)continue;
  for(uint32_t cb=3;cb<8;++cb)cb_wait_front(cb,1);
  cb_reserve_back(1,1);tile_regs_acquire();
  copy_tile_to_dst_init_short_with_dt(3,3);
  for(uint32_t cb=3;cb<7;++cb)copy_tile(cb,0,cb-3);
  threefry_words6169(0);
  copy_tile_to_dst_init_short_with_dt(7,7);copy_tile(7,0,2);
  uniform_tile6189(0);
  tile_regs_commit();tile_regs_wait();
  pack_reconfig_data_format(1);pack_tile<true>(0,1,0);
  tile_regs_release();
  for(uint32_t cb=3;cb<8;++cb)cb_pop_front(cb,1);
  cb_push_back(1,1);
 }
}
'''
    reader='''
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr uint32_t rows=@ROWS@,columns=@COLUMNS@,jobs=@JOBS@,per_core=@PER_CORE@,workers=@WORKERS@;
 const uint32_t node=get_absolute_logical_y()*@GX@+get_absolute_logical_x();
 if(node>=jobs)return;
 const InterleavedAddrGen<true> state={.bank_base_address=get_common_arg_val<uint32_t>(0),.page_size=4096};
 cb_reserve_back(0,1);noc_async_read(get_noc_addr(0,state),get_write_ptr(0),4096);noc_async_read_barrier();cb_push_back(0,1);cb_wait_front(0,1);
 const volatile tt_l1_ptr uint32_t*input=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(0));
 const uint32_t k0=input[0],k1=input[1],c0=input[2],c1=input[3];cb_pop_front(0,1);
 if(node==0){
  cb_reserve_back(2,1);volatile tt_l1_ptr uint32_t*out=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
  for(uint32_t i=0;i<1024;++i)out[i]=0;
  const uint32_t low=c0+(rows/2)*columns;
  out[0]=k0;out[1]=k1;out[2]=low;out[3]=c1+uint32_t(low<c0);cb_push_back(2,1);
 }
 for(uint32_t local=0;local<per_core;++local){
  const uint32_t job=node+local*workers;if(job>=jobs)continue;
  for(uint32_t cb=3;cb<8;++cb)cb_reserve_back(cb,1);
  volatile tt_l1_ptr uint32_t*a=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3));
  volatile tt_l1_ptr uint32_t*b=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4));
  volatile tt_l1_ptr uint32_t*ka=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
  volatile tt_l1_ptr uint32_t*kb=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
  volatile tt_l1_ptr uint32_t*odd=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(7));
  const uint32_t tr=job/(columns/32),tc=job%(columns/32);
  for(uint32_t r=0;r<32;++r)for(uint32_t c=0;c<32;++c){
   const uint32_t row=tr*32+r,col=tc*32+c,low=c0+(row/2)*columns+col;
   const uint32_t p=(r/16)*512+(c/16)*256+(r%16)*16+c%16;
   a[p]=low;b[p]=c1+uint32_t(low<c0);ka[p]=k0;kb[p]=k1;odd[p]=row&1u;
  }
  for(uint32_t cb=3;cb<8;++cb)cb_push_back(cb,1);
 }
}
'''
    writer='''
#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr uint32_t jobs=@JOBS@,per_core=@PER_CORE@,workers=@WORKERS@;
 const uint32_t node=get_absolute_logical_y()*@GX@+get_absolute_logical_x();if(node>=jobs)return;
 const InterleavedAddrGen<true> target={.bank_base_address=get_common_arg_val<uint32_t>(1),.page_size=4096};
 const InterleavedAddrGen<true> state={.bank_base_address=get_common_arg_val<uint32_t>(0),.page_size=4096};
 for(uint32_t local=0;local<per_core;++local){
  const uint32_t job=node+local*workers;if(job>=jobs)continue;
  cb_wait_front(1,1);noc_async_write(get_read_ptr(1),get_noc_addr(job,target),4096);noc_async_write_barrier();cb_pop_front(1,1);
 }
 if(node==0){cb_wait_front(2,1);noc_async_write(get_read_ptr(2),get_noc_addr(0,state),4096);noc_async_write_barrier();cb_pop_front(2,1);}
}
'''
    values=dict(ROWS=rows,COLUMNS=columns,JOBS=jobs,PER_CORE=per_core,WORKERS=workers,GX=gx,CONVERT=convert)
    def expand(s):
        for k,v in values.items():s=s.replace('@'+k+'@',str(v))
        assert not re.search(r'@[A-Z_]+@',s)
        return s
    return dict(reader=expand(reader),compute=expand(compute),writer=expand(writer),
        rows=rows,columns=columns,jobs=jobs,grid=list(grid),low7=bool(low7),CB_bytes_per_core=8*4096)

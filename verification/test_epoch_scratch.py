"""Exercise the actual embedded data-movement kernel with byte arrays for NoC copies.

This checks the scratch invariant and interleaved page contents on the host. Physical
scheduling, command correctness and throughput are separate on-device checks.
"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OWNER = (ROOT / "staged-public-source/tt_finetune/_resources/native_runtime/source"
         / "native_epoch_counter_owner8544.hpp")


def test_reset_tag_and_scratch_boundaries(tmp_path):
    text = OWNER.read_text()
    kernel = text.split('const std::string transfer_source=R"KERNEL(', 1)[1].split(')KERNEL"', 1)[0]
    kernel = kernel.replace('#include "api/dataflow/dataflow_api.h"', '')
    src = tmp_path / "check.cc"
    src.write_text(HEADER + kernel + TEST)
    binary = tmp_path / "check"
    subprocess.run(["c++", "-std=c++20", "-O2", "-fno-pie", "-no-pie", str(src), "-o", str(binary)], check=True)
    subprocess.run([binary], check=True)


HEADER = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <algorithm>
#define ASSERT assert
constexpr auto NOC_DRAM_READ_ALIGNMENT_BYTES=32, NOC_DRAM_WRITE_ALIGNMENT_BYTES=32;
alignas(64) uint8_t mem[1<<22], cb[8192+4096];
uint32_t args[7];
template<class T> T get_arg_val(unsigned i){return args[i];}
template<bool> struct InterleavedAddrGen{uint32_t bank_base_address, page_size;};
uint64_t get_noc_addr(uint32_t p,InterleavedAddrGen<true> a){
    return a.bank_base_address+p*a.page_size;
}
uint32_t get_write_ptr(int id){return uintptr_t(cb)+id*8192;}
void cb_reserve_back(int,int){} void cb_push_back(int,int){}
void cb_wait_front(int,int){} void cb_pop_front(int,int){}
constexpr uint32_t NUM_DRAM_BANKS=8;
struct Write { uint32_t p; uint64_t dst; uint32_t n; uint8_t words[4096]; };
Write delayed[NUM_DRAM_BANKS];
unsigned outstanding=0,max_issued=0;
void noc_async_read_barrier(){}
void noc_async_write_barrier(){
    for(unsigned i=0;i<outstanding;++i){
        auto& w=delayed[i];
        // Retain CB reads until the last possible point. Early scratch
        // mutation or a missing final drain invalidates the test.
        assert(!memcmp((void*)uintptr_t(w.p),w.words,w.n));
        memcpy(mem+w.dst,(void*)uintptr_t(w.p),w.n);
    }
    outstanding=0;
}
void noc_async_read(uint64_t a,uint32_t p,uint32_t n){
    assert(a+n<=sizeof(mem) && p>=uintptr_t(cb) && p+n<=uintptr_t(cb)+sizeof(cb));
    memcpy((void*)uintptr_t(p),mem+a,n);
}
void noc_async_write(uint32_t p,uint64_t a,uint32_t n){
    assert(p>=uintptr_t(cb) && p+n<=uintptr_t(cb)+8192 && a+n<=sizeof(mem));
    assert(outstanding<NUM_DRAM_BANKS && n<=4096);
    auto &w=delayed[outstanding++];
    max_issued=std::max(outstanding,max_issued);
    w.p=p;w.dst=a;w.n=n;memcpy(w.words,(void*)uintptr_t(p),n);
}
"""

TEST = r"""
int main(){
    assert(uintptr_t(cb)+sizeof(cb)<=UINT32_MAX);
    constexpr unsigned table=0, counter=8192, tag=12288, src=16384;
    alignas(64) static uint8_t expected[sizeof(mem)];
    std::fill_n(mem,sizeof(mem),0x6b);
    for(unsigned i=tag;i<262144;i++)mem[i]=1+i%255;
    const unsigned types[][4]={
      // page bytes, page count, scattered logical width, word count (zero denotes ordinary).
      {4096,5,1,12}, {64,2,0,12}, {2048,7,3,11}, {2048,1,12,12},
      {4096,4,0,0}, {2048,2,2,12}, {4128,9,0,12}, {2048,5,0,0},
      {4096,3,7,11}, {64,1,0,12}, {4096,9,1,12}, {2048,3,0,12},
      {8192,7,0,12}, {4096,7,0,0}, {4096,8,16,12}, {4096,13,0,12}, {2048,245,1,12}, {2048,17,0,0}
    };
    for(unsigned workers: {1u,3u,12u})for(unsigned epoch: {0u,1u,23u}){
        uint32_t head[2]={0,sizeof(types)/sizeof(types[0])};
        memcpy(mem+table,head,sizeof(head));
        memcpy(mem+counter,&epoch,4);
        std::fill_n(mem+262144,sizeof(mem)-262144,0x6b);
        memcpy(expected,mem,sizeof(mem));
        uint32_t dst=262144;
        for(unsigned i=0;i<head[1];i++){
            const auto &[page,pages,cols,words]=types[i];
            uint32_t d[32]={};
            d[epoch]=words?(epoch*64):src;
            d[24]=dst; d[25]=page; d[26]=pages; d[27]=i==3?1:0;
            if(words){d[28]=64|(words<<16);d[29]=tag;d[30]=4096;d[31]=cols;}
            memcpy(mem+4096+i*128,d,sizeof(d));
            if(epoch>=d[27]){
                if(!words)memcpy(expected+dst,mem+src,page*pages);
                else{
                    memset(expected+dst,0,page*pages);
                    if(!cols)memcpy(expected+dst,mem+tag+d[epoch],64);
                    else for(unsigned j=0;j<words;j++){
                        const unsigned bytes=page/1024, out=(j/cols*16+j%cols)*bytes;
                        memcpy(expected+dst+out, mem+tag+d[epoch]+bytes*j, bytes);
                    }
                }
            }
            dst+=page*pages+128;
        }
        args[0]=table;args[1]=counter;args[2]=0;args[4]=workers;args[5]=1;args[6]=24;
        for(unsigned w=0;w<workers;w++){
            memset(cb,0xe3,sizeof(cb));
            args[3]=w;
            kernel_main();
            assert(outstanding==0);
        }
        assert(max_issued==NUM_DRAM_BANKS);
        max_issued=0;
        assert(!memcmp(mem+262144,expected+262144,sizeof(mem)-262144));
    }
}
"""

"""Unrouted random-access ThreeFry TILE prototype. NOT numerical acceptance.

One fixed32x32 output, full logical first-even-axis counter/lane semantics.
Origins are runtime integer metadata, never one compiled program per tile.
No full uniform/mask/permutation, RNG mutation, CPU random values or model
dispatch. Retain the independently qualified high23/low7 integer functions.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import torch

CONTRACT='experimental_threefry_logical_random_access_32x32_v1'


@dataclass(frozen=True)
class ThreeFryTilePlan:
    shape:tuple
    bits:int

    def __post_init__(self):
        if (not isinstance(self.shape,tuple) or len(self.shape)<2
                or any(type(n) is not int or n<=0 for n in self.shape)
                or math.prod(self.shape)>=2**63 or self.columns%32 or self.rows%32
                or type(self.bits) is not int or self.bits not in (7,23)):
            raise ValueError('random access needs actual logical geometry and explicit qualified bit contract')
        if self.axis==len(self.shape)-1:
            raise ValueError('last-axis pairing is not represented by the qualified logical transport')

    @property
    def columns(self):return self.shape[-1]
    @property
    def rows(self):return math.prod(self.shape[:-1])
    @property
    def axis(self):return next(i for i,n in enumerate(self.shape) if n%2==0)
    @property
    def suffix(self):return math.prod(self.shape[self.axis+1:])
    @property
    def axis_extent(self):return self.shape[self.axis]
    @property
    def output_shape(self):return (32,32)

    def validate_origin(self,row_start,column_start):
        if (any(type(n) is not int or n<0 or n%32 for n in (row_start,column_start))
                or row_start+32>self.rows or column_start+32>self.columns):
            raise ValueError('random tile origin must fit the actual complete physical consumer')

    def counter_lane(self,row,column):
        """Scalar HOST metadata diagnostic, NOT runtime random generation."""
        if (any(type(n) is not int or n<0 for n in (row,column))
                or row>=self.rows or column>=self.columns):
            raise ValueError('logical counter coordinate exceeds the actual consumer')
        flat=row*self.columns+column
        prefix,within=divmod(flat,self.axis_extent*self.suffix)
        axis,tail=divmod(within,self.suffix)
        return prefix*(self.axis_extent//2*self.suffix)+(axis//2)*self.suffix+tail,axis%2

    def pack_metadata(self,*,key,counter=0,row_start,column_start):
        self.validate_origin(row_start,column_start)
        if any(type(n) is not int or not 0<=n<2**64 for n in (key,counter)):
            raise ValueError('random access needs full-width explicit runtime key/counter')
        values=[]
        for n in (key,counter,row_start,column_start):values.extend((n&0xffffffff,n>>32))
        result=torch.zeros(32,32,dtype=torch.int32)
        result[0,:8]=torch.tensor([n if n<2**31 else n-2**32 for n in values],dtype=torch.int32)
        return result

    def program(self):
        from tt_finetune.kernels import tt_lang_threefry_uniform as old
        path=Path(old.__file__).with_name('cpp')/'threefry_uniform_reader.cpp'
        source=path.read_text();a=source.index('static inline uint32_t rotate_left(')
        b=source.index('\nvoid kernel_main()')
        helpers=source[a:b]
        if self.bits==7:
            assert helpers.count('const uint32_t mantissa = word >> 9;')==1
            assert helpers.count('((top + 104u) << 23)')==1
            helpers=helpers.replace('const uint32_t mantissa = word >> 9;',
                'const uint32_t mantissa = (word & 0xffu) >> 1;').replace('((top + 104u) << 23)','((top + 120u) << 23)')
        header='''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
'''
        reader=header+helpers+'''
void kernel_main() {
    if(get_absolute_logical_y()*11+get_absolute_logical_x()!=0)return;
    Noc noc(0);
    const auto state=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,2>(),0>(),get_common_arg_val<uint32_t>(0),4096);
    CircularBuffer incoming(0),words(1);
    incoming.reserve_back(1);
    noc.async_read(state,CoreLocalMem<uint32_t>(incoming.get_write_ptr()),4096,{.page_id=0},{});
    noc.async_read_barrier();incoming.push_back(1);incoming.wait_front(1);
    const volatile tt_l1_ptr uint32_t* input=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(incoming.get_read_ptr());
    const uint32_t k0=input[0],k1=input[1];
    const uint64_t base=uint64_t(input[2])|(uint64_t(input[3])<<32);
    const uint64_t row_start=uint64_t(input[4])|(uint64_t(input[5])<<32);
    const uint64_t column_start=uint64_t(input[6])|(uint64_t(input[7])<<32);
    incoming.pop_front(1);
    words.reserve_back(1);
    volatile tt_l1_ptr uint32_t* output=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words.get_write_ptr());
    for(uint32_t r=0;r<32;++r)for(uint32_t c=0;c<32;++c){
        const uint64_t flat=(row_start+r)*@COLUMNS@ull+column_start+c;
        const uint64_t prefix=flat/(@AXIS@ull*@SUFFIX@ull);
        const uint64_t coordinate=(flat/@SUFFIX@ull)%@AXIS@ull;
        const uint64_t counter=base+prefix*(@AXIS@ull/2*@SUFFIX@ull)+(coordinate/2)*@SUFFIX@ull+flat%@SUFFIX@ull;
        uint32_t a,b;threefry(k0,k1,uint32_t(counter),uint32_t(counter>>32),a,b);
        const uint32_t face=(r/16)*512+(c/16)*256+(r%16)*16+c%16;
        output[face]=uniform_f32_bits((coordinate&1u)?b:a);
    }
    words.push_back(1);
}
'''
        for name,value in (('@COLUMNS@',self.columns),('@AXIS@',self.axis_extent),('@SUFFIX@',self.suffix)):
            reader=reader.replace(name,str(value))
        writer=header+'''
void kernel_main() {
    if(get_absolute_logical_y()*11+get_absolute_logical_x()!=0)return;
    Noc noc(1);
    const auto target=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,2>(),0>(),get_common_arg_val<uint32_t>(0),4096);
    CircularBuffer words(1);words.wait_front(1);
    noc.async_write(CoreLocalMem<uint32_t>(words.get_read_ptr()),target,4096,{}, {.page_id=0});
    noc.async_write_barrier();words.pop_front(1);
}
'''
        return dict(format_version=1,num_tensors=2,num_pipe_sync_semaphores=0,
            core_range=dict(start=[0,0],end=[10,9]),
            cb_configs=[dict(buffer_index=i,data_format=('Int32' if i==0 else 'Float32'),page_size=4096,
                total_size=4096,num_tiles=1,block_count=1) for i in (0,1)],
            kernels=[dict(thread_type='noc',cpp_source=reader,tensor_indices=[0],kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute',cpp_source='#include "api/compute/compute_kernel_api.h"\nvoid kernel_main() { return; }',tensor_indices=[],
                    kernel_config=dict(type='ComputeKernelConfig',math_fidelity='HiFi4',fp32_dest_acc_en=True,
                        math_approx_mode=True,packer_l1_acc=False,dst_full_sync_en=False,unpack_to_dest_modes=['Default']*32)),
                dict(thread_type='noc',cpp_source=writer,tensor_indices=[1],kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract=CONTRACT,shape=self.shape,bits=self.bits,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),program=self.program()),sort_keys=True).encode()).hexdigest()


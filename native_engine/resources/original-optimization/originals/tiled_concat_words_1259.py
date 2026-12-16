"""Experimental tiled BF16 column transport, derived from resident word owners.

No production selection. Aligned interior tiles use the existing one-page
NoC read/write protocol. Only seam tiles need a bounded L1 word permutation.
There is no floating-point conversion, shared mutable cache, or input mutation.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class TiledConcatWords:
    rows: int
    widths: tuple

    def __post_init__(self):
        if (type(self.rows) is not int or self.rows <= 0 or self.rows % 32
                or not isinstance(self.widths, tuple) or not 2 <= len(self.widths) <= 16
                or any(type(n) is not int or n <= 0 for n in self.widths)):
            raise ValueError('word concat needs tiled rows and positive column widths')
        if self.jobs >= 2**32 or any(self.rows // 32 * ((w + 31) // 32) >= 2**32
                                    for w in self.widths):
            raise ValueError('word concat exceeds uint32 tile addressing')

    @property
    def columns(self):
        return sum(self.widths)

    @property
    def jobs(self):
        return self.rows // 32 * ((self.columns + 31) // 32)

    def source_coordinate(self, column):
        """HOST-only addressing diagnostic, never a numerical training oracle."""
        if type(column) is not int or not 0 <= column < self.columns:
            raise ValueError('logical column out of bounds')
        start = 0
        for index, width in enumerate(self.widths):
            if column < start + width:
                return index, column - start
            start += width
        raise AssertionError('unreachable concat coordinate')

    def program(self):
        count = len(self.widths)
        per = (self.jobs + 109) // 110
        header = '''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
'''

        def accessor(name, index, common):
            # TWO CB slots precede accessor metadata on both dataflow RISCs.
            return (f'const auto {name}=TensorAccessor(TensorAccessorArgs<'
                    f'tensor_accessor::detail::get_tensor_accessor_args_cta_offset<{index},2>(),'
                    f'{common}>(),get_common_arg_val<uint32_t>({common}),2048);\n')

        loop = (f'const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();\n'
                f'for(uint32_t local=0;local<{per}u;++local){{\n'
                f'const uint32_t job=node*{per}u+local;if(job>={self.jobs}u)continue;\n')
        declarations = ''.join(accessor(f'input{i}', i, i) for i in range(count))
        reader = header + 'void kernel_main(){Noc noc(0);\n' + declarations
        reader += 'CircularBuffer data(0),scratch(1);\n' + loop
        reader += (f'const uint32_t tile_columns={(self.columns+31)//32}u;\n'
                   'const uint32_t row=job/tile_columns,col=(job%tile_columns)*32u;\n'
                   'data.reserve_back(1);const uint32_t destination=data.get_write_ptr();\n')
        start = 0
        for index, width in enumerate(self.widths):
            end = start + width
            tiles = (width + 31) // 32
            reader += (f'if(col>={start}u&&col+32u<={end}u&&(col-{start}u)%32u==0u){{\n'
                       f'const uint32_t page=row*{tiles}u+(col-{start}u)/32u;\n'
                       f'noc.async_read(input{index},CoreLocalMem<uint32_t>(destination),2048,{{.page_id=page}},{{}});\n'
                       'noc.async_read_barrier();data.push_back(1);continue;}\n')
            start = end
        reader += '''volatile tt_l1_ptr uint32_t* zero=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(destination);
for(uint32_t word=0;word<512u;++word)zero[word]=0u;
volatile tt_l1_ptr uint16_t* output=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(destination);
'''
        start = 0
        for index, width in enumerate(self.widths):
            end = start + width
            tiles = (width + 31) // 32
            reader += (f'{{const uint32_t lo=col>{start}u?col:{start}u,hi=col+32u<{end}u?col+32u:{end}u;\n'
                       f'if(lo<hi){{const uint32_t first=(lo-{start}u)/32u,last=(hi-1u-{start}u)/32u;\n'
                       'for(uint32_t tile=first;tile<=last;++tile){\n'
                       'scratch.reserve_back(1);const uint32_t address=scratch.get_write_ptr();\n'
                       f'const uint32_t page=row*{tiles}u+tile;\n'
                       f'noc.async_read(input{index},CoreLocalMem<uint32_t>(address),2048,{{.page_id=page}},{{}});\n'
                       'noc.async_read_barrier();scratch.push_back(1);scratch.wait_front(1);\n'
                       'const volatile tt_l1_ptr uint16_t* input=reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scratch.get_read_ptr());\n'
                       'for(uint32_t r=0;r<32u;++r){for(uint32_t c=lo;c<hi;++c){\n'
                       f'const uint32_t source=c-{start}u;if(source/32u!=tile)continue;\n'
                       'const uint32_t sc=source%32u,dc=c-col;\n'
                       'const uint32_t si=((r/16u)*2u+sc/16u)*256u+(r%16u)*16u+sc%16u;\n'
                       'const uint32_t di=((r/16u)*2u+dc/16u)*256u+(r%16u)*16u+dc%16u;\n'
                       'output[di]=input[si];}}\n'
                       'scratch.pop_front(1);}}}\n')
            start = end
        reader += 'data.push_back(1);}}\n'
        writer = header + 'void kernel_main(){Noc noc(1);\n' + accessor('output', count, 0)
        writer += 'CircularBuffer data(0);\n' + loop
        writer += ('data.wait_front(1);noc.async_write(CoreLocalMem<uint32_t>(data.get_read_ptr()),'
                   'output,2048,{}, {.page_id=job});noc.async_write_barrier();data.pop_front(1);}}\n')
        return dict(format_version=1, num_tensors=count+1, num_pipe_sync_semaphores=0,
                    core_range=dict(start=[0, 0], end=[10, 9]),
                    cb_configs=[dict(buffer_index=0, data_format='BFloat16', page_size=2048,
                                     total_size=4096, num_tiles=1, block_count=2),
                                dict(buffer_index=1, data_format='BFloat16', page_size=2048,
                                     total_size=2048, num_tiles=1, block_count=1)],
                    kernels=[dict(thread_type='noc', cpp_source=reader, tensor_indices=list(range(count)),
                                  kernel_config=dict(type='ReaderKernelConfig')),
                             dict(thread_type='compute', tensor_indices=[],
                                  cpp_source='#include "api/compute/common.h"\nvoid kernel_main(){return;}\n',
                                  kernel_config=dict(type='ComputeKernelConfig', math_fidelity='HiFi4',
                                                     fp32_dest_acc_en=True, math_approx_mode=False,
                                                     packer_l1_acc=False)),
                             dict(thread_type='noc', cpp_source=writer, tensor_indices=[count],
                                  kernel_config=dict(type='WriterKernelConfig'))])

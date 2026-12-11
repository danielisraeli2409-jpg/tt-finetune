"""Unrouted exact canonical SplitMix BF16 coefficients, fixed32x32 scratch.

One metadata tile, one coefficient tile, no mask/state proportional to S.
Reader integer arithmetic preserves the established canonical input contract.
This primitive is NOT forward/backward attention or model acceptance.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path

import torch

from ..runtime.dense_splitmix_dropout_tiles import SplitMixTileGeometry

ttl = None
tt_lang_operation = None


@dataclass(frozen=True)
class SplitMixProbabilityTilePlan:
    geometry: SplitMixTileGeometry

    def __post_init__(self):
        if type(self.geometry) is not SplitMixTileGeometry:
            raise ValueError('SplitMix coefficient tile requires its distinct typed geometry')

    def program(self):
        rows, columns = self.geometry.full_shape
        header = '''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
'''
        helper = Path(__file__).with_name('cpp').joinpath('splitmix64_probability_tile.h').read_text()
        reader = header+helper+f'''
void kernel_main() {{
    Noc noc(0);
    const auto metadata=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,2>(),0>(),get_common_arg_val<uint32_t>(0),4096);
    CircularBuffer state(0),coefficients(1);
    state.reserve_back(1);
    noc.async_read(metadata,CoreLocalMem<uint32_t>(state.get_write_ptr()),4096,{{.page_id=0}},{{}});
    noc.async_read_barrier();
    state.push_back(1);state.wait_front(1);
    const volatile tt_l1_ptr uint32_t* words=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(state.get_read_ptr());
    const uint64_t base=uint64_t(words[0])|(uint64_t(words[1])<<32);
    const uint64_t threshold=uint64_t(words[2])|(uint64_t(words[3])<<32);
    const uint32_t row_start=words[4],column_start=words[5],gain=words[6],training=words[7];
    state.pop_front(1);
    const bool valid=row_start<{rows}ull && column_start<{columns}ull &&
        (row_start%32u)==0u && (column_start%32u)==0u && training<=1u &&
        gain>0u && gain<0x7f80u && ((gain>>7)&255u)!=0u;
    coefficients.reserve_back(1);
    volatile tt_l1_ptr uint32_t* output=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coefficients.get_write_ptr());
    for(uint32_t r=0;r<32u;++r)for(uint32_t c=0;c<32u;c+=2u){{
        uint32_t pair=0u;
        for(uint32_t lane=0;lane<2u;++lane){{
            const uint64_t row=uint64_t(row_start)+r,column=uint64_t(column_start)+c+lane;
            uint32_t coefficient=0u;
            if(!valid)coefficient=0x7fc0u;
            else if(row<{rows}ull && column<{columns}ull){{
                const uint64_t flat=row*{columns}ull+column;
                coefficient=!training?0x3f80u:(canonical_splitmix64(base,flat)>=threshold?gain:0u);
            }}
            pair|=coefficient<<(16u*lane);
        }}
        const uint32_t face=(r/16u)*512u+(c/16u)*256u+(r%16u)*16u+c%16u;
        output[face/2u]=pair;
    }}
    coefficients.push_back(1);
}}
'''
        writer = header+'''
void kernel_main() {
    Noc noc(1);
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,2>(),0>(),get_common_arg_val<uint32_t>(0),2048);
    CircularBuffer coefficients(1);coefficients.wait_front(1);
    noc.async_write(CoreLocalMem<uint32_t>(coefficients.get_read_ptr()),output,2048,{},{.page_id=0});
    noc.async_write_barrier();coefficients.pop_front(1);
}
'''
        return dict(format_version=1, num_tensors=2, num_pipe_sync_semaphores=0,
            core_range=dict(start=[0, 0], end=[0, 0]),
            cb_configs=[dict(buffer_index=0, data_format='Int32', page_size=4096, total_size=4096, num_tiles=1, block_count=1),
                dict(buffer_index=1, data_format='BFloat16', page_size=2048, total_size=2048, num_tiles=1, block_count=1)],
            kernels=[dict(thread_type='noc', cpp_source=reader, tensor_indices=[0], kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute', cpp_source='void kernel_main() { return; }', tensor_indices=[],
                    kernel_config=dict(type='ComputeKernelConfig', math_fidelity='HiFi4', fp32_dest_acc_en=True)),
                dict(thread_type='noc', cpp_source=writer, tensor_indices=[1], kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract='canonical_splitmix64_BF16_coefficient_tile_v1',
            geometry=vars(self.geometry), program=self.program(),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_splitmix_probability_tile(plan):
    if type(plan) is not SplitMixProbabilityTilePlan:
        raise ValueError('SplitMix coefficient tile needs the explicit plan')
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(1, 1))
    def probe(metadata, output):
        incoming = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
        outgoing = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as item:
                tx = ttl.copy(output[0:1, 0:1], item)
                tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as item:
                with outgoing.reserve() as target: target.store(item)
        @ttl.datamovement()
        def write():
            with outgoing.wait() as item:
                tx = ttl.copy(item, output[0:1, 0:1])
                tx.wait()

    identity, program = plan.identity(), plan.program()
    @tt_lang_operation(operation_id='tt_finetune.experimental.splitmix_probability_tile.'+identity,
        arg_roles=('in', 'out'), version_tag=identity)
    def operation(metadata, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(metadata, output)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = 2
        compiled.program_sequence, compiled.internal_tensors = [program], []
        return result
    operation.programs = [program]
    operation.source_geometry_identity = identity
    operation.physical_programs = operation.public_custom_calls = 1
    operation.artifact_format, operation.safe_default = 4, False

    @wraps(operation)
    def checked(metadata, output):
        if (metadata.device.type != 'xla' or output.device != metadata.device
                or metadata.dtype != torch.int32 or output.dtype != torch.bfloat16
                or any(tuple(t.shape) != (32, 32) or t.requires_grad for t in (metadata, output))):
            raise ValueError('SplitMix coefficient tile changed its fixed metadata/BF16 ABI')
        return operation(metadata, output)
    return checked

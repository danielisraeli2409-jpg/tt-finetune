"""Unrouted native32x32 replay of original ordinal-FP32 stochastic INPUTS.

MT continuation pages are sequence-linear, coefficients are fixed tiles.
Origins are runtime metadata, not a compiled program per attention pair.
No alternative seed/RNG, floating host training, full mask or public admission.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path

import torch

from ..runtime.dense_ordinal_probability_tiles import OrdinalProbabilityGeometry

ttl = None
tt_lang_operation = None


@dataclass(frozen=True)
class OrdinalProbabilityTilePlan:
    geometry: OrdinalProbabilityGeometry
    training: bool = True

    def __post_init__(self):
        if type(self.geometry) is not OrdinalProbabilityGeometry or type(self.training) is not bool:
            raise ValueError('ordinal coefficient tile needs its distinct original-input geometry')

    def pack_origin(self, head, query_tile, key_tile):
        self.geometry.validate_origin(head, query_tile, key_tile)
        result = torch.zeros(32, 32, dtype=torch.int32)
        result[0, :3] = torch.tensor((head, query_tile, key_tile), dtype=torch.int32)
        return result

    def program(self):
        g = self.geometry
        header = '''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
'''
        helper = Path(__file__).with_name('cpp').joinpath('ordinal_probability_tile.h').read_text()
        reader = header+helper+f'''
void kernel_main() {{
    Noc noc(0);
    const auto pages=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),get_common_arg_val<uint32_t>(0),4096);
    const auto origin=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),1>(),get_common_arg_val<uint32_t>(1),4096);
    CircularBuffer state(0),words(1),control(2);
    noc.async_read(origin,CoreLocalMem<uint32_t>(control.get_write_ptr()),4096,{{.page_id=0}},{{}});
    noc.async_read_barrier();
    const volatile tt_l1_ptr uint32_t* input=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(control.get_write_ptr());
    const uint32_t head=input[0],qi=input[1],ki=input[2];
    // Runtime origin comes only from the typed owned host metadata method.
    // Reject invalid direct device calls before any state-page addressing.
    if(head>={g.heads}u || qi>={g.tokens//32}u || ki>={g.tokens//32}u) {{
        // Fail closed without an invalid page access OR a stranded writer.
        words.reserve_back(1);
        volatile tt_l1_ptr uint32_t* failed=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words.get_write_ptr());
        for(uint32_t i=0;i<1024u;++i)failed[i]=0x7fc00000u;
        words.push_back(1);return;
    }}
    prepare_ordinal_probability(words,state,noc,pages,head*{g.tokens//32}u+qi,ki,
        {g.tokens}u,{g.keep_threshold}u,{g.gain_bits}u,{str(self.training).lower()});
}}
'''
        writer = header+'''
void kernel_main() {
    Noc noc(1);
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,3>(),0>(),get_common_arg_val<uint32_t>(0),4096);
    CircularBuffer words(1);words.wait_front(1);
    noc.async_write(CoreLocalMem<uint32_t>(words.get_read_ptr()),output,4096,{},{.page_id=0});
    noc.async_write_barrier();words.pop_front(1);
}
'''
        return dict(format_version=1, num_tensors=3, num_pipe_sync_semaphores=0,
            core_range=dict(start=[0, 0], end=[0, 0]),
            cb_configs=[dict(buffer_index=i, data_format='Float32' if i == 1 else 'Int32',
                page_size=4096, total_size=4096, num_tiles=1, block_count=1) for i in range(3)],
            kernels=[dict(thread_type='noc', cpp_source=reader, tensor_indices=[0, 1], kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute', cpp_source='void kernel_main() { return; }', tensor_indices=[],
                    kernel_config=dict(type='ComputeKernelConfig', math_fidelity='HiFi4', fp32_dest_acc_en=True)),
                dict(thread_type='noc', cpp_source=writer, tensor_indices=[2], kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract='original_ordinal_FP32_MT19937_fixed_tile_v1',
            geometry=vars(self.geometry), training=self.training, program=self.program(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_ordinal_probability_tile(plan):
    if type(plan) is not OrdinalProbabilityTilePlan:
        raise ValueError('native ordinal coefficient replay needs its explicit typed plan')
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(1, 1))
    def probe(pages, origin, output):
        incoming = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
        outgoing = ttl.make_dataflow_buffer_like(output, shape=(1, 1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as item:
                transaction = ttl.copy(output[0:1, 0:1], item)
                transaction.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as item:
                with outgoing.reserve() as target:
                    target.store(item)
        @ttl.datamovement()
        def write():
            with outgoing.wait() as item:
                transaction = ttl.copy(item, output[0:1, 0:1])
                transaction.wait()

    identity, program = plan.identity(), plan.program()
    @tt_lang_operation(operation_id='tt_finetune.experimental.ordinal_probability_tile.'+identity,
        arg_roles=('in', 'in', 'out'), version_tag=identity)
    def operation(pages, origin, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(pages, origin, output)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = 3
        compiled.program_sequence, compiled.internal_tensors = [program], []
        return result
    operation.programs = [program]
    operation.source_geometry_identity = identity
    operation.physical_programs = operation.public_custom_calls = 1
    operation.artifact_format, operation.safe_default = 4, False

    @wraps(operation)
    def checked(pages, origin, output):
        if (pages.device.type != 'xla' or any(t.device != pages.device or t.requires_grad for t in (pages, origin, output))
                or pages.dtype != torch.int32 or tuple(pages.shape) != plan.geometry.metadata_shape
                or origin.dtype != torch.int32 or tuple(origin.shape) != (32, 32)
                or output.dtype != torch.float32 or tuple(output.shape) != (32, 32)):
            raise ValueError('ordinal coefficient replay changed its original-input/fixed-tile ABI')
        return operation(pages, origin, output)
    return checked

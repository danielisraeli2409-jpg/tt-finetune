"""Unrouted NLL target-mask word producer, not a replacement loss contract.

Produce literal BF16 positive zero/one words from compact INT32 labels. This
can replace a vocabulary-wide equality/where/repeated-validity mask, but it
does not implement softmax, a loss reduction, a gradient seed, or head math.
Those accepted numerical boundaries and planner reservations are unchanged.
Native component equivalence and physical-memory qualification are required
before this primitive can be selected by a production loss owner.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path
import torch

ttl = None
tt_lang_operation = None


@dataclass(frozen=True)
class NLLTargetMaskWordsPlan:
    rows: int
    vocabulary_size: int

    def __post_init__(self):
        if (any(type(n) is not int or not 0 < n < 2**31 for n in (self.rows, self.vocabulary_size))
                or self.jobs >= 2**32 or 110*((self.jobs + 109)//110) > 2**32):
            raise ValueError('NLL mask words require actual positive logical rows/vocabulary and bounded tile addresses')

    @property
    def padded_rows(self):
        return (self.rows + 31)//32*32

    @property
    def column_tiles(self):
        return (self.vocabulary_size + 31)//32

    @property
    def metadata_shape(self):
        # Column0 contains the target. Other metadata columns are not read.
        return self.padded_rows, 32

    @property
    def output_shape(self):
        return self.rows, self.vocabulary_size

    @property
    def jobs(self):
        return (self.padded_rows//32)*self.column_tiles

    @property
    def cb_bytes(self):
        return 4096 + 2*2048

    def tile_words(self, targets, row_tile, column_tile):
        """HOST descriptor/test model of raw tiled words, not a training oracle."""
        if (len(targets) != self.rows or any(type(n) is not int or not -(2**31) <= n < 2**31 for n in targets)
                or type(row_tile) is not int or not 0 <= row_tile < self.padded_rows//32
                or type(column_tile) is not int or not 0 <= column_tile < self.column_tiles):
            raise ValueError('NLL mask tile needs exact logical INT32 labels and physical tile coordinates')
        result = []
        for i in range(1024):
            face, within = divmod(i, 256)
            row = row_tile*32 + (face//2)*16 + within//16
            column = column_tile*32 + (face%2)*16 + within%16
            result.append(0x3f80 if row < self.rows and column < self.vocabulary_size
                and targets[row] == column else 0)
        return tuple(result)

    def program(self):
        per_node = (self.jobs + 109)//110
        reader = '''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
namespace {
FORCE_INLINE uint32_t face_offset(uint32_t row, uint32_t column) {
    return (((row >> 4u) << 1u) | (column >> 4u))*256u + (row & 15u)*16u + (column & 15u);
}
}
void kernel_main() {
    Noc noc(0);
    const uint32_t node=get_absolute_logical_y()*11u+get_absolute_logical_x();
    const auto metadata=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<0,2>(),0>(),get_common_arg_val<uint32_t>(0),4096);
    CircularBuffer labels(0),outgoing(1);
    uint32_t retained_row=0xffffffffu;
    const volatile tt_l1_ptr uint32_t* target_words=nullptr;
    for(uint32_t local=0;local<@PER_NODE@u;++local){
        const uint32_t job=node*@PER_NODE@u+local;
        if(job>=@JOBS@u)continue;
        const uint32_t row_tile=job/@COL_TILES@u;
        const uint32_t column_tile=job%@COL_TILES@u;
        if(row_tile!=retained_row){
            if(retained_row!=0xffffffffu)labels.pop_front(1);
            labels.reserve_back(1);
            noc.async_read(metadata,CoreLocalMem<uint32_t>(labels.get_write_ptr()),4096,{.page_id=row_tile},{});
            noc.async_read_barrier();
            labels.push_back(1);
            labels.wait_front(1);
            target_words=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(labels.get_read_ptr());
            retained_row=row_tile;
        }
        outgoing.reserve_back(1);
        auto* words=reinterpret_cast<volatile tt_l1_ptr uint16_t*>(outgoing.get_write_ptr());
        for(uint32_t i=0;i<1024u;++i){
            const uint32_t face=i/256u,within=i%256u;
            const uint32_t local_row=(face/2u)*16u+within/16u;
            const uint32_t row=row_tile*32u+local_row;
            const uint32_t column=column_tile*32u+(face%2u)*16u+within%16u;
            const int32_t target=static_cast<int32_t>(target_words[face_offset(local_row,0)]);
            words[i]=(row<@ROWS@u && column<@VOCAB@u && target==static_cast<int32_t>(column))?0x3f80u:0u;
        }
        outgoing.push_back(1);
    }
    if(retained_row!=0xffffffffu)labels.pop_front(1);
}
'''
        writer = '''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
void kernel_main() {
    Noc noc(1);
    const uint32_t node=get_absolute_logical_y()*11u+get_absolute_logical_x();
    const auto output=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,2>(),0>(),get_common_arg_val<uint32_t>(0),2048);
    CircularBuffer outgoing(1);
    for(uint32_t local=0;local<@PER_NODE@u;++local){
        const uint32_t job=node*@PER_NODE@u+local;
        if(job>=@JOBS@u)continue;
        outgoing.wait_front(1);
        noc.async_write(CoreLocalMem<uint32_t>(outgoing.get_read_ptr()),output,2048,{},{.page_id=job});
        noc.async_write_barrier();
        outgoing.pop_front(1);
    }
}
'''
        replacements = {'@PER_NODE@': per_node, '@JOBS@': self.jobs,
            '@COL_TILES@': self.column_tiles, '@ROWS@': self.rows, '@VOCAB@': self.vocabulary_size}
        for old, new in replacements.items():
            reader, writer = reader.replace(old, str(new)), writer.replace(old, str(new))
        return dict(format_version=1, num_tensors=2, num_pipe_sync_semaphores=0,
            core_range=dict(start=[0, 0], end=[10, 9]), cb_configs=[
                dict(buffer_index=0, data_format='UInt32', page_size=4096, total_size=4096, num_tiles=1, block_count=1),
                dict(buffer_index=1, data_format='BFloat16', page_size=2048, total_size=4096, num_tiles=1, block_count=2)],
            kernels=[dict(thread_type='noc', cpp_source=reader, tensor_indices=[0], kernel_config=dict(type='ReaderKernelConfig')),
                dict(thread_type='compute', cpp_source='#include "api/compute/compute_kernel_api.h"\nvoid kernel_main() { return; }',
                    tensor_indices=[], kernel_config=dict(type='ComputeKernelConfig', math_fidelity='HiFi4',
                        fp32_dest_acc_en=True, math_approx_mode=True, packer_l1_acc=False,
                        dst_full_sync_en=False, unpack_to_dest_modes=['Default']*32)),
                dict(thread_type='noc', cpp_source=writer, tensor_indices=[1], kernel_config=dict(type='WriterKernelConfig'))])

    def identity(self):
        value = dict(contract='raw_INT32_targets_to_positive_BF16_mask_words_candidate_v1',
            geometry=vars(self), program=self.program(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_nll_target_mask_words(plan):
    if type(plan) is not NLLTargetMaskWordsPlan:
        raise ValueError('NLL mask words need their explicit typed plan')
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program

    @ttl.operation(grid=(11, 10))
    def probe(metadata, output):
        incoming = ttl.make_dataflow_buffer_like(metadata, shape=(1, 1))
        outgoing = ttl.make_dataflow_buffer_like(output, shape=(1, 1))

        @ttl.datamovement()
        def read():
            with incoming.reserve() as item:
                transaction = ttl.copy(metadata[0:1, 0:1], item)
                transaction.wait()
            # Serialization stencil only: use an already-BF16 destination
            # tile for the floating buffer. TTL typecast does not accept an
            # INT32 tile. The replacement NOC program writes literal words.
            with outgoing.reserve() as item:
                transaction = ttl.copy(output[0:1, 0:1], item)
                transaction.wait()

        @ttl.compute()
        def compute():
            with incoming.wait() as _:
                pass

        @ttl.datamovement()
        def write():
            with outgoing.wait() as item:
                transaction = ttl.copy(item, output[0:1, 0:1])
                transaction.wait()

    identity, program = plan.identity(), plan.program()

    @tt_lang_operation(operation_id='tt_finetune.experimental.nll_target_mask_words.'+identity,
        arg_roles=('in', 'out'), version_tag=identity)
    def operation(metadata, output):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(metadata, output)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = 2
        compiled.program_sequence = [program]
        compiled.internal_tensors = []
        return result

    operation.programs = [program]
    operation.source_geometry_identity = identity
    operation.physical_programs = operation.public_custom_calls = 1
    operation.artifact_format = 4
    operation.safe_default = False

    @wraps(operation)
    def checked(metadata, output):
        if (metadata.device.type != 'xla' or output.device != metadata.device
                or metadata.dtype != torch.int32 or output.dtype != torch.bfloat16
                or tuple(metadata.shape) != plan.metadata_shape or tuple(output.shape) != plan.output_shape):
            raise ValueError('NLL mask words changed the INT32 metadata/BF16 logical output device ABI')
        return operation(metadata, output)

    return checked

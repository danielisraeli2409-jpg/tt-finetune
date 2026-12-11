"""Source-regenerated, deterministic full-tile values; no allocator credit."""
import hashlib
import math
import re
from pathlib import Path
from caller_value_generations_5927 import widen_contract
from decoder_prefix_write_contracts_4063 import contract as existing_contract, core_nodes

NOOP = '''#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "tools/profiler/kernel_profiler.hpp"
inline uint32_t float_to_bits(const float f) { uint32_t r; __builtin_memcpy(&r, &f, sizeof(r)); return r; }
#ifndef INFINITY
#define INFINITY __builtin_inff()
#endif
void kernel_main() {
 return;
}
'''


def contract(op):
    if op['type_type'] != 'GenericOp':
        return None
    widened = widen_contract(op)
    if widened:
        return dict(widened, output_port=1, owner='LITERAL_FULL_WORD_WIDEN')
    try:
        old = existing_contract(op)
        if old['owner'] in ('QUALIFIED_PROJECTION_EPILOGUE_GENERATED_PROGRAM',
                            'QUALIFIED_RAW_TILED_RESHAPE_BIJECTIVE_FACE_ROW_WRITER'):
            return dict(old, output_port=old['writes'][0], source_bound_deterministic_full_physical_write=True)
    except (AssertionError, KeyError, ValueError, TypeError, AttributeError, IndexError):
        pass
    p = op['type']
    kernels, io = p['program']['kernels'], p['io_tensors']
    if len(kernels) != 3 or len(io) != 2 or p.get('additional_args') or p['program'].get('semaphores'):
        return None
    reader, compute, writer = [k['source'] for k in kernels]
    if compute != NOOP or any(core_nodes(k) != set(range(110)) for k in kernels):
        return None
    shapes = []
    for ref in io:
        d = ref['desc']; memory = d['layout']['memory_desc']
        if (len(d['shape']) != 2 or d['shape'] != d['local_shape']
                or any(n <= 0 or n % 32 for n in d['shape'])
                or memory['data_type'] != 'BFloat16' or memory['storage_type'] != 'Device'
                or memory['tile_shape'] != {'x': 32, 'y': 32}
                or memory['memory_config'] != {'buffer_type': 'DRAM', 'tensor_memory_layout': 'Interleaved'}):
            return None
        shapes.append(d['shape'])
    source_shape, output_shape = shapes
    jobs = math.prod(output_shape)//1024
    replacements = {'@JOBS@': str(jobs), '@JOBS_PER_NODE@': str((jobs+109)//110), '@PUBLISH_BITS@': '0'}
    from tt_finetune.kernels import tt_lang_dense_column_transport as transport
    cpp = Path(transport.__file__).with_name('cpp')
    expected_writer = (cpp/'dense_column_permutation_writer.cpp').read_text()
    for key, value in replacements.items():
        expected_writer = expected_writer.replace(key, value)
    if writer != expected_writer:
        return None
    if reader.startswith('// Gather/zero BF16 words between distinct tiled projection widths.'):
        pattern = re.search(r'constexpr int32_t order\[(\d+)\] = \{([^}]+)\};', reader)
        stride = re.search(r'constexpr int32_t stride = (-?\d+);', reader)
        if not pattern or not stride:
            return None
        order = tuple(map(int, pattern[2].split(',')))
        if len(order) != int(pattern[1]) or output_shape[1] % len(order):
            return None
        full = tuple(-1 if order[i % len(order)] < 0 else order[i % len(order)]+i//len(order)*int(stride[1])
                     for i in range(output_shape[1]))
        start = re.search(r'\.page_id=\(row\+(\d+)\)\*source_width', reader)
        plan = transport.plan_dense_column_transport(rows=output_shape[0], source_columns=source_shape[1],
            order=full, source_rows=source_shape[0], row_start=0 if start is None else int(start[1])*32)
        if reader != transport._reader_source(plan):
            return None
        owner = 'LITERAL_BF16_DENSE_COLUMN_TRANSPORT'
    elif reader.startswith('// Bitwise BF16 channel gather, in the physical four-face 32x32 tile layout.'):
        pattern = re.search(r'constexpr uint32_t order\[(\d+)\] = \{([^}]+)\};', reader)
        if not pattern or source_shape != output_shape:
            return None
        order = tuple(map(int, pattern[2].split(',')))
        columns = output_shape[1]
        if len(order) != int(pattern[1]) or len(order) != columns or set(order) != set(range(columns)) or columns//32 > 32:
            return None
        expected = (cpp/'dense_column_permutation_reader.cpp').read_text()
        replacements.update({'@COLUMNS@': str(columns), '@COLUMN_TILES@': str(columns//32), '@ORDER@': ','.join(map(str, order))})
        for key, value in replacements.items():
            expected = expected.replace(key, value)
        if reader != expected:
            return None
        owner = 'LITERAL_BF16_COLUMN_PERMUTATION'
    else:
        return None
    # Node*ceil(jobs/110)+local partitions every output tile exactly once.
    return dict(owner=owner, reads=[0], writes=[1], unused_ports=[], output_port=1,
        output_tiles=jobs, source_bound_deterministic_full_physical_write=True,
        source_hashes=[hashlib.sha256(x.encode()).hexdigest() for x in (reader, compute, writer)])

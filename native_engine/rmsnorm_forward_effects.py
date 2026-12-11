"""Literal DMA roles for the existing standalone fused RMSNorm forward kernel."""

from pathlib import Path
import re


def _interleaved_dram(dtype):
    return dict(data_type=dtype, storage_type='Device', tile_shape=dict(x=32, y=32),
                memory_config=dict(buffer_type='DRAM', tensor_memory_layout='Interleaved'))


def _operands(rows, arg_type, field):
    if any(row != {'arg_type': arg_type, 'arg': {field: row['arg'][field]}} for row in rows):
        return None
    return [row['arg'][field] for row in rows]


def _literal_roles(values, metal_root):
    if values['program_type'] != 'ProgramDescriptor' or values['additional_args'] or values['additional_args_type']:
        return None
    program = values['program']
    if set(program) != {'kernels', 'cbs', 'semaphores'} or program['semaphores']:
        return None
    kernels, io = program['kernels'], values['io_tensors']
    if len(kernels) != 3 or len(io) != 5:
        return None
    reader, compute, writer = [kernel['source'] for kernel in kernels]
    if not reader.startswith('// Exact TTNN-compatible RMSNorm forward reader:'):
        return None

    from tt_finetune.kernels import tt_lang_rmsnorm_forward as original

    descriptors = [tensor['desc'] for tensor in io]
    rows, width = descriptors[0]['shape']
    if (type(rows) is not int or type(width) is not int
            or not 32 <= rows <= 3520 or width <= 0 or rows % 32 or width % 32):
        return None
    shapes = [[rows, width], [1, width], [32, 32], [32, 32], [rows, width]]
    for port, (descriptor, shape) in enumerate(zip(descriptors, shapes, strict=True)):
        dtype = 'Float32' if port == 3 else 'BFloat16'
        if (descriptor['shape'] != shape or descriptor['local_shape'] != shape
                or descriptor['mesh_shape'] != [1, 1] or descriptor['shard_status'] != 'Unsharded'
                or descriptor['layout']['memory_desc'] != _interleaved_dram(dtype)):
            return None

    grid = {'core_ranges': [dict(start_coord=dict(x=0, y=0), end_coord=dict(x=10, y=9))]}
    compute_config = dict(math_fidelity='HiFi4', fp32_dest_acc_en=True, dst_full_sync_en=False,
                          unpack_to_dest_modes=['Default'] * 64, bfp8_pack_precise=False,
                          math_approx_mode=False)
    arg = lambda kind, key, index: dict(arg_type=kind, arg={key: index})
    cb_args = [arg('KernelArgCBBufferIndex', 'buffer_index', index) for index in range(23)]
    accessors = [arg('KernelArgTensorAccessorArgs', 'operand_index', index) for index in range(5)]
    kernel_types = ('ReaderKernelConfig', 'ComputeKernelConfig', 'WriterKernelConfig')
    bound = [_operands(kernel['common_rt_args']['args'], 'KernelArgBufferAddressOfTensor', 'operand_index')
             for kernel in kernels]
    if bound[0] is None or sorted(bound[0]) != [0, 1, 2] or bound[1:] != [[], [4]]:
        return None
    for index, (kernel, source, kind) in enumerate(zip(kernels, (reader, compute, writer), kernel_types, strict=True)):
        config = compute_config if index == 1 else {}
        expected_ct = cb_args if index == 1 else cb_args + accessors
        if kernel != dict(source=source, source_type='SOURCE_CODE', config_type=kind,
                          config=config, core_ranges=grid, ct_args={'args': expected_ct},
                          rt_args=[], common_rt_args={'args': [
                              arg('KernelArgBufferAddressOfTensor', 'operand_index', port) for port in bound[index]]}):
            return None

    token_tiles, hidden_tiles = rows // 32, width // 32
    padded_tiles = (hidden_tiles + 3) // 4 * 4
    capacities = {0: padded_tiles, 2: 2, 3: 2, 4: 2, 5: padded_tiles, 7: 8, 8: 1,
                  16: 8, 17: 2, 18: 2, 19: 2, 20: padded_tiles, 21: 8, 22: 8}
    float32_indices = {4, 7, 8, 17, 18, 19, 20, 21, 22}
    cbs = []
    for index in range(23):
        block_tiles, block_count = original._ttl_cb_geometry(capacities.get(index, 1))
        dtype, page = ('Float32', 4096) if index in float32_indices else ('BFloat16', 2048)
        cbs.append(dict(total_size=block_tiles * block_count * page, core_range=grid,
                        formats=[dict(buffer_index=index, dtype=dtype, page_size=page)]))
    if program['cbs'] != cbs:
        return None

    epsilon = re.search(r'generate_bcast_col_scalar\(eps, uint32_t\{([0-9]{1,10})\}\)', reader)
    if epsilon is None or not 0 <= int(epsilon[1]) < 0x7f800000:
        return None
    replacements = dict(HIDDEN_TILES=hidden_tiles, PADDED_TILES=padded_tiles, TOKEN_TILES=token_tiles,
                        HIDDEN_SIZE=width, EPSILON_BITS=int(epsilon[1]), OUTPUT_STAGE=11,
                        OUTPUT_TILE_BYTES=2048, X_POSITION=bound[0].index(0),
                        WEIGHT_POSITION=bound[0].index(1), OUTPUT_POSITION=0, OUTPUT_TENSOR_INDEX=4,
                        WRITER_TILES=hidden_tiles, WRITER_BLOCK_TILES=4, WRITER_CB_ID=16, REPLICATE_SCALAR='false')
    cpp = Path(original.__file__).with_name('cpp')

    def generated(name):
        template = (cpp / f'rmsnorm_forward_{name}.cpp').read_text(encoding='utf-8')
        return re.sub(r'@([A-Z0-9_]+)@', lambda match: str(replacements[match[1]]), template)

    if reader != generated('reader') or writer != generated('writer'):
        return None
    if compute != original._ttnn_fused_rmsnorm_compute_source(
            sequence_length=rows, hidden_size=width, metal_home=metal_root):
        return None
    # The reader fetches X and gamma, the writer owns the only global stores,
    # and the compute kernel uses the exact local CBs above. The two scaffolds
    # supply compile-time allocation shapes and have no runtime effects.
    return dict(reads=[0, 1], writes=[4], unused_ports=[2, 3])


def fused_rmsnorm_forward_effects(values, metal_root):
    """Recognize the exact generated stage11 implementation and its effect ABI."""
    if metal_root is None:
        return None
    try:
        return _literal_roles(values, metal_root)
    except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None

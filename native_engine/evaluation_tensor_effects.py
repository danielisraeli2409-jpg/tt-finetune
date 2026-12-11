"""Resolve the compiled held-out writers against the original forward owners."""

import re
from struct import pack, unpack

from .compiled_tensor_effects import generic_key, instantiate, summarize
from .structural import module_documents


def _tiled_operands(tensors):
    for tensor in tensors:
        descriptor = tensor["desc"]
        memory = descriptor["layout"]["memory_desc"]
        shape = descriptor["shape"]
        if (len(shape) != 2 or any(type(side) is not int or side <= 0 or side % 32 for side in shape)
                or descriptor["local_shape"] != shape
                or descriptor["mesh_shape"] != [1, 1] or descriptor["shard_status"] != "Unsharded"
                or memory["storage_type"] != "Device" or memory["tile_shape"] != {"x": 32, "y": 32}
                or memory["memory_config"] != {"buffer_type": "DRAM", "tensor_memory_layout": "Interleaved"}):
            return False
    return len({tensor["global_id"] for tensor in tensors}) == len(tensors)


def _literal_program(data, *, sources, roles, grid, buffers):
    program = data["program"]
    kernels = program["kernels"]
    core_range = {"core_ranges": [{"start_coord": {"x": 0, "y": 0},
                                   "end_coord": {"x": grid[0] - 1, "y": grid[1] - 1}}]}
    expected_buffers = [
        {"core_range": core_range, "total_size": row["total_size"],
         "formats": [{"buffer_index": row["buffer_index"], "dtype": row["data_format"],
                      "page_size": row["page_size"]}]}
        for row in buffers
    ]
    if (data["additional_args"] or data["additional_args_type"] or program["semaphores"]
            or [kernel["source"] for kernel in kernels] != sources
            or [kernel["config_type"] for kernel in kernels] !=
               ["ReaderKernelConfig", "ComputeKernelConfig", "WriterKernelConfig"]
            or program["cbs"] != expected_buffers):
        return False
    cb_args = [{"arg_type": "KernelArgCBBufferIndex", "arg": {"buffer_index": index}}
               for index in range(len(buffers))]
    accessor_args = [{"arg_type": "KernelArgTensorAccessorArgs", "arg": {"operand_index": index}}
                     for index in range(len(data["io_tensors"]))]
    for kernel, indices in zip(kernels, roles, strict=True):
        addresses = [{"arg_type": "KernelArgBufferAddressOfTensor", "arg": {"operand_index": index}}
                     for index in indices]
        compute = kernel["config_type"] == "ComputeKernelConfig"
        if (kernel["source_type"] != "SOURCE_CODE" or kernel["core_ranges"] != core_range
                or kernel["rt_args"] or kernel["common_rt_args"]["args"] != addresses
                or kernel["ct_args"]["args"] != (cb_args if compute else cb_args + accessor_args)):
            return False
    return True


def original_forward_write_ports(operation, *, geometry):
    """Match actual literal DMA programs and retain MAY_WRITE for other owners."""
    data = operation["type"]
    tensors = data["io_tensors"]
    if len(tensors) not in (2, 7) or not _tiled_operands(tensors):
        return None
    descriptors = [tensor["desc"] for tensor in tensors]
    shapes = [descriptor["shape"] for descriptor in descriptors]
    dtypes = [descriptor["layout"]["memory_desc"]["data_type"] for descriptor in descriptors]
    rows, columns = shapes[0]
    if len(tensors) == 2:
        from tt_finetune.kernels.tt_lang_bf16_widen import bf16_widen_sources
        from tt_finetune.kernels.tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID

        if shapes[0] != shapes[1] or dtypes != ["BFloat16", "Float32"]:
            return None
        sources = bf16_widen_sources(rows=rows, columns=columns)
        buffers = [dict(buffer_index=index, data_format=dtype, page_size=size, total_size=size)
                   for index, (dtype, size) in enumerate((("BFloat16", 2048), ("Float32", 4096)))]
        if _literal_program(data, sources=[sources["reader"], "void kernel_main() {}\n", sources["writer"]],
                            roles=[[0], [], [1]], grid=BLACKHOLE_P150A_GRID, buffers=buffers):
            return (1,)
        return None

    if (dtypes != ["Float32", "Float32", "BFloat16", "Float32", "BFloat16", "Float32", "Float32"]
            or shapes != [[rows, columns]] * 3 + [[rows, 32], [rows, columns], [rows, 32], [rows, 32]]
            or rows % (geometry["B"] * geometry["S"])):
        return None
    kernels = data["program"]["kernels"]
    if len(kernels) != 3:
        return None
    scalar = re.search(r"volatile int32_t scalar=(\d+)u;mul_unary_tile", kernels[1]["source"])
    if scalar is None or int(scalar[1]) >= 2**32:
        return None
    from .numerical_owners.attention.native_frozen_score_output_rows_2565 import OutputRowsFrozenScoreForward
    from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan
    import torch

    alpha = unpack("<f", pack("<I", int(scalar[1])))[0]
    batch, sequence = geometry["B"], geometry["S"]
    try:
        expected_geometry = TwoAxisEagerPlan(batch, rows // (batch * sequence), sequence, columns,
                                            mask_fill=torch.finfo(torch.bfloat16).min)
        plan = OutputRowsFrozenScoreForward(expected_geometry, alpha)
        expected = plan.program()["kernels"]
    except ValueError:
        return None
    if _literal_program(data, sources=[kernel["cpp_source"] for kernel in expected],
                        roles=[kernel["tensor_indices"] for kernel in expected],
                        grid=plan.core_grid, buffers=plan.cbs()):
        return (4, 5, 6)
    return None


def writable_inputs(fragment, *, geometry):
    """Propagate possible writes through views and compiled return aliases."""
    modules = module_documents(fragment)
    values = {port["cell"]: {("arg", name)} for name, port in fragment["external_cells"].items()}
    summaries = {}
    mutated = set()
    for ordinal, instruction in enumerate(fragment["blocks"]["first"]):
        inputs = [values[cell] for cell in instruction["inputs"]]
        if instruction["kind"] == "toLayout":
            parent, = inputs
            outputs = [parent]
        elif instruction["kind"] == "submit":
            key = instruction["binary_id"], instruction["program"]
            if key not in summaries:
                program = modules[key[0]]["programs"][key[1]]
                known = {}
                for operation in program["operations"]:
                    if operation["type_type"] == "GenericOp":
                        writes = original_forward_write_ports(operation, geometry=geometry)
                        if writes is not None:
                            known[generic_key(operation)] = {"writes": writes}
                summaries[key] = summarize(program, known)
            summary = summaries[key]
            mutated.update(token[1] for token in instantiate(summary["writes"], inputs, ordinal)
                           if token[0] == "arg")
            outputs = [instantiate(result, inputs, ordinal) for result in summary["results"]]
        else:
            raise ValueError("Unsupported instruction in compiled held-out ownership proof")
        values.update(zip(instruction["outputs"], outputs, strict=True))
    return mutated

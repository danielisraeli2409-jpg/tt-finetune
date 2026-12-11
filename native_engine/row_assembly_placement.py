"""Distribute independent FP32 loss-plane publication pages across the existing grid."""

import hashlib
import re


# Hash the complete original reader with only its seven geometry integers removed.
# The two forms differ in whether a previous destination is an input.
_GEOMETRY = re.compile(r"\b(kPages|kPerCore|kColumns|kRows|kVocabulary|kBegin|kChunk)=([0-9]+)u")
_ORIGINAL_TEMPLATES = {
    2: "9b7618899c0d746ce7a290d511aba30d398a70841a4bb8fb6e132eda25241492",
    3: "e8cfd61b0f27def3687c2ae3ae6a8c7767420da246e141ba8a6eed297bc725dc",
}
_GRID = {"core_ranges": [{"start_coord": {"x": 0, "y": 0}, "end_coord": {"x": 10, "y": 9}}]}
_ORIGINAL_LOOP = """ for(uint32_t local=0;local<kPerCore;++local){
  const uint32_t page=node*kPerCore+local;
  if(page>=kPages)continue;
"""


def _supported_descriptor(operation, kernel, shapes):
    program = operation["program"]
    if (operation["program_type"] != "ProgramDescriptor" or len(program["kernels"]) != 1
            or program["semaphores"] or operation["additional_args_type"] or operation["additional_args"]):
        return False
    buffer = {"total_size": 8192, "core_range": _GRID,
              "formats": [{"buffer_index": 0, "dtype": "Float32", "page_size": 4096}]}
    if program["cbs"] != [buffer]:
        return False
    ct_args = [{"arg_type": "KernelArgCBBufferIndex", "arg": {"buffer_index": 0}}]
    common_args = []
    for i in range(len(shapes)):
        ct_args.append({"arg_type": "KernelArgTensorAccessorArgs", "arg": {"operand_index": i}})
        common_args.append({"arg_type": "KernelArgBufferAddressOfTensor", "arg": {"operand_index": i}})
    if (kernel["core_ranges"] != _GRID or kernel["source_type"] != "SOURCE_CODE"
            or kernel["config_type"] != "ReaderKernelConfig" or kernel["config"] != {} or kernel["rt_args"]
            or kernel["ct_args"] != {"args": ct_args} or kernel["common_rt_args"] != {"args": common_args}):
        return False
    memory = {"storage_type": "Device", "tile_shape": {"y": 32, "x": 32}, "data_type": "Float32",
              "memory_config": {"tensor_memory_layout": "Interleaved", "buffer_type": "DRAM"}}
    for tensor, shape in zip(operation["io_tensors"], shapes):
        desc = tensor["desc"]
        if (desc["shape"] != shape or desc["local_shape"] != shape or desc["mesh_shape"] != [1, 1]
                or desc["shard_status"] != "Unsharded" or desc["layout"]["memory_desc"] != memory):
            return False
    return True


def transform(reader, operation, kernel):
    if "constexpr uint32_t kPages=" not in reader or "kVocabulary=" not in reader:
        return None
    ports = len(operation["io_tensors"])
    template = _GEOMETRY.sub(r"\1=@u", reader)
    if hashlib.sha256(template.encode()).hexdigest() != _ORIGINAL_TEMPLATES.get(ports):
        return None
    params = {name: int(value) for name, value in _GEOMETRY.findall(reader)}
    rows, vocab, begin, chunk = (params[k] for k in ("kRows", "kVocabulary", "kBegin", "kChunk"))
    tile_rows = (rows + 31) // 32
    columns = (vocab + 31) // 32
    pages = tile_rows * columns
    if (min(rows, vocab, chunk) <= 0 or begin % 32 or begin + chunk > rows
            or (chunk % 32 and begin + chunk != rows) or (begin == 0) != (ports == 2)
            or max(rows + 31, vocab + 31, pages + 109) >= 1 << 32
            or (params["kPages"], params["kPerCore"], params["kColumns"]) !=
            (pages, (pages + 109) // 110, columns)):
        return None
    if not _supported_descriptor(operation, kernel, [[chunk, vocab]] + [[rows, vocab]] * (ports - 1)):
        return None

    first_row = begin // 32
    incoming_rows = (chunk + 31) // 32
    incoming_pages = incoming_rows * columns
    # The bottom row is owned here only if it was not already included in the chunk.
    extra_bottom = int(bool(rows % 32) and first_row + incoming_rows < tile_rows)
    edge_rows = tile_rows - incoming_rows - extra_bottom if vocab % 32 else 0
    compact_pages = incoming_pages + extra_bottom * columns + edge_rows
    output_index = ports - 1
    new_loop = f""" const bool shared_chunk=get_common_arg_val<uint32_t>(0)==get_common_arg_val<uint32_t>({output_index});
"""
    if ports == 3:
        # At runtime dispatch the smaller page set only for an actual in-place update.
        # If incoming data shares output storage, retain the original page ownership.
        new_loop += f""" const bool compact=!shared_chunk && get_common_arg_val<uint32_t>(1)==get_common_arg_val<uint32_t>(2);
 const uint32_t work_pages=compact?{compact_pages}u:kPages;
"""
    else:
        new_loop += """ constexpr uint32_t work_pages=kPages;
"""
    new_loop += """ for(uint32_t local=0;local<(work_pages+109u)/110u;++local){
  const uint32_t job=shared_chunk?node*kPerCore+local:local*110u+node;
  if(job>=work_pages)continue;
  uint32_t page=job;
"""
    if ports == 3:
        new_loop += f"""  if(compact){{
   if(job<{incoming_pages}u)page={first_row * columns}u+job;
"""
        if extra_bottom:
            new_loop += f"""   else if(job<{incoming_pages + columns}u)page={(tile_rows - 1) * columns}u+(job-{incoming_pages}u);
"""
        if edge_rows:
            new_loop += f"""   else{{
    const uint32_t edge=job-{incoming_pages + extra_bottom * columns}u;
    const uint32_t edge_row=edge<{first_row}u?edge:edge+{incoming_rows}u;
    page=(edge_row+1u)*kColumns-1u;
   }}
"""
        new_loop += "  }\n"
    if reader.count(_ORIGINAL_LOOP) != 1:
        raise ValueError("Original FP32 publication loop changed")
    proof = dict(rows=rows, vocabulary=vocab, begin=begin, chunk=chunk, grid=[11, 10],
                 input_ports=ports, physical_pages=pages, incoming_pages=incoming_pages,
                 distinct_bottom_pages=extra_bottom * columns, distinct_edge_columns=edge_rows,
                 aliased_previous_publication_pages=compact_pages if ports == 3 else None,
                 first_or_distinct_destination_pages=pages, retained_shared_chunk_placement=True,
                 original_word_updates_and_barriers_unchanged=True, device_acceptance=False)
    return reader.replace(_ORIGINAL_LOOP, new_loop), proof


def rewrite_program(program, directory, *, tool_authority, metadata_helper):
    from .literal_reader_rewrite import rewrite_readers

    return rewrite_readers(program, directory, tool_authority=tool_authority,
                           metadata_helper=metadata_helper, transform=transform,
                           report_name="ROW_ASSEMBLY_REWRITE.json",
                           contract="ORIGINAL_FP32_ROW_ASSEMBLY_BALANCED_PAGES_V1",
                           proof_key="page_placement")

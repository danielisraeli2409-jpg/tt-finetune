"""Expand compact FP32 KV heads with the original raw page-copy owner."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID
from .tt_lang_owner_aligned_copy import build_tt_lang_owner_aligned_copy
from .tt_lang_program_composition import (
    compiled_ttl_program,
    make_serialized_gqa_head_expand_copy_bitwise,
)


@lru_cache(maxsize=16)
def build_ordered_gqa_page_expand(*, tokens, query_heads, kv_heads, width):
    import torch
    from tt_torch.tt_lang import _serialize_compiled_operation, tt_lang_operation

    if (min(tokens, query_heads, kv_heads, width) <= 0 or tokens % 32 or width % 32
            or query_heads <= kv_heads or query_heads % kv_heads):
        raise ValueError("Raw grouped expansion requires complete tiled GQA head groups")
    source_shape = (kv_heads * tokens, width)
    output_shape = (query_heads * tokens, width)
    # Use the original copy probe for its typed TensorAccessor and CB binding.
    # Both runtime tensors are FP32. No BF16 unpack or repack occurs here.
    probe = build_tt_lang_owner_aligned_copy(rows=tokens, columns=width)._ttl_program
    code = Path(__file__).read_bytes()
    dependency = Path(__file__).with_name("tt_lang_program_composition.py").read_bytes()
    tag = sha256(code + dependency).hexdigest()[:16]
    identity = f"ordered_gqa_fp32_page_expand.{tokens}.{query_heads}.{kv_heads}.{width}.{tag}"

    @tt_lang_operation(operation_id="tt_finetune." + identity, arg_roles=("in", "out"),
                       version_tag=identity)
    def operation(source, output):
        if (tuple(source.shape) != source_shape or tuple(output.shape) != output_shape
                or source.dtype != torch.float32 or output.dtype != torch.float32):
            raise ValueError("Raw grouped expansion changed the typed compact/expanded shapes")
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(source, output)
        compiled = compiled_ttl_program(probe)
        template = json.loads(_serialize_compiled_operation(compiled))
        program = make_serialized_gqa_head_expand_copy_bitwise(template,
            sequence_tiles=tokens // 32, query_heads=query_heads, kv_heads=kv_heads,
            head_dimension_tiles=width // 32, tile_bytes=4096, workers=110)
        if (program["core_range"]["end"] != [BLACKHOLE_P150A_GRID[0] - 1,
                                              BLACKHOLE_P150A_GRID[1] - 1]
                or program["cb_configs"][0]["page_size"] != 4096):
            raise RuntimeError("Raw grouped expansion changed its FP32 tile ownership")
        compiled.num_tensors = 2
        compiled.program_sequence = [program]
        compiled.internal_tensors = []
        return result

    return operation

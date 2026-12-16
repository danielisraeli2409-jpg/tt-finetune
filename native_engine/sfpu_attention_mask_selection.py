"""Recognize the original SFPU attention overlay's FP32 coefficient form."""

from copy import deepcopy
import re
import struct

from native_engine.attention_rng_row_indices import whole_head_tile_coordinates
from native_engine.original_optimizer_loader import original_module


_COEFFICIENT = re.compile(r"words\[face\]=uniform<(\d+)u\?(0x[0-9a-f]+)u:0u;")
_BINARY_ONE = "0x3f800000"
_SFPU_BINARY = "v_if(bits<{}u){{mask=0x3f800000u;}}v_endif;"


def _original():
    return original_module("sfpu_attention_mask_6269")


def recognize(operation, *, original=None, promoted_only=False, promoted_cb_budget=None):
    """Reuse the original counter, compute consumer and CB proofs."""
    if operation["type_type"] != "GenericOp":
        return None
    kernels = operation["type"]["program"]["kernels"]
    if len(kernels) != 3 or "void prepare_dropout(CircularBuffer& keep," not in kernels[0]["source"]:
        return None
    if original is None:
        original = _original()
    source = kernels[0]["source"]
    matches = list(_COEFFICIENT.finditer(source))
    if len(matches) != 1:
        return None
    match = matches[0]
    threshold_word = int(match[1])
    coefficient = match[2]
    if coefficient == _BINARY_ONE:
        return None if promoted_only else original.recognize(operation)
    if not 0x00800000 <= threshold_word < 0x3f800000:
        return None
    threshold, = struct.unpack("<f", struct.pack("<I", threshold_word))
    original_coefficient, = struct.unpack("<I", struct.pack("<f", 1.0 / threshold))
    if int(coefficient, 16) != original_coefficient:
        return None
    from tt_finetune.kernels.tt_lang_threefry_uniform import threefry_uniform_sources

    qualified = threefry_uniform_sources(rows=32, columns=32)["reader"]
    integer_body = qualified[qualified.index("static inline uint32_t rotate_left("):
                             qualified.index("\nvoid kernel_main()")]
    if integer_body not in source:
        return None
    descriptors = operation["type"]["program"]["cbs"]
    # The pinned overlay appends UInt32 CBs over the first descriptor's range.
    # All three actors must share that range and the same page alignment.
    if len(descriptors) not in (26, 32):
        return None
    if (any(kernel["core_ranges"] != descriptors[0]["core_range"] for kernel in kernels)
            or any(cb["total_size"] % 4096 for cb in descriptors)):
        return None
    normalized = deepcopy(operation)
    start, end = match.span(2)
    normalized["type"]["program"]["kernels"][0]["source"] = source[:start] + _BINARY_ONE + source[end:]
    try:
        spec = original.recognize(normalized)
    except AssertionError:
        # The original literal matcher declines an incompatible grammar or CB contract.
        return None
    if spec is None:
        return None
    added_bytes = len(spec["added_CB_indices"]) * 4096
    if (promoted_cb_budget is not None
            and sum(cb["total_size"] for cb in descriptors) + added_bytes > promoted_cb_budget):
        return None
    # Transfer the original endpoint, not an independently evaluated multiply.
    # The existing consumer still performs its single Float32 product.
    marker = _SFPU_BINARY.format(threshold_word)
    if spec["compute"].count(marker) != 1:
        raise ValueError("Original SFPU FP32 coefficient publication changed")
    compute = spec["compute"].replace(marker, marker.replace(_BINARY_ONE, coefficient))
    reader = whole_head_tile_coordinates(
        spec["reader"], operation["type"].get("io_tensors", ()), spec["mask_tiles_per_pair"]
    )
    if reader is not None:
        spec["reader"] = reader
    return dict(spec, compute=compute, coefficient_bits=original_coefficient)


if __name__ == "__main__":
    import argparse
    from functools import partial
    import sys

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--promoted-cb-budget", type=int)
    options, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    original = original_module("prepare_attention_mask_candidate_6282")
    select = partial(recognize, promoted_only=options.promoted_cb_budget is not None,
                     promoted_cb_budget=options.promoted_cb_budget)
    original.scope.update(recognize=select, __file__=__file__)
    original.scope["main"]()

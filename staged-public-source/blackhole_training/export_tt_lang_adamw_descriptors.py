"""Export the existing exact AdamW programs for a canonical packed geometry.

Restores the compile-only exporter used by descriptor_cache. This serializes
native program descriptions, not a reusable PJRT executable. No optimizer
program is enqueued; descriptor construction is separate from qualification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def validate_geometry(rows, prefix, granularity):
    if rows <= 0 or rows % 32:
        raise ValueError("rows must be a positive multiple of 32")
    if granularity <= 0 or (rows // 32) % granularity:
        raise ValueError("gradient pages must divide into positive granularity")
    if prefix < 0:
        raise ValueError("gradient prefix pages must be non-negative")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",type=int,required=True)
    parser.add_argument("--gradient-prefix-pages",type=int,required=True)
    parser.add_argument("--granularity",type=int,default=1)
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    try:
        validate_geometry(args.rows,args.gradient_prefix_pages,args.granularity)
    except ValueError as error:
        parser.error(str(error))
    os.environ["TTLANG_COMPILE_ONLY"] = "1"
    import tt_finetune  # noqa: F401 - package-relative runtime discovery
    import torch
    import ttnn
    from tt_finetune.kernels.tt_lang_adamw_exact import build_tt_lang_adamw_exact
    from tt_finetune.kernels.tt_lang_program_composition import compile_serialized_child
    from tt_finetune.runtime.descriptor_provenance import adamw_owned_source_fingerprint

    source_fingerprint = adamw_owned_source_fingerprint()

    pages = args.rows // 32
    device = ttnn.open_device(device_id=0)
    def tensor(shape,dtype):
        return ttnn.from_torch(torch.zeros(shape,dtype=dtype),
            dtype=ttnn.float32 if dtype == torch.float32 else ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,device=device)
    try:
        owner = build_tt_lang_adamw_exact(granularity=args.granularity,
            gradient_page_offset=args.gradient_prefix_pages,gradient_pages=pages,
            parameter_backend="native")
        state = tensor((3*args.rows,32),torch.bfloat16)
        gradient = tensor(((args.gradient_prefix_pages+pages)*32,32),torch.bfloat16)
        moments = tensor((4*args.rows,32),torch.bfloat16)
        denominator_scale = tensor((32,32),torch.float32)
        denominator_raw = tensor((args.rows,32),torch.float32)
        epsilon = tensor((32,32),torch.float32)
        denominator = tensor((args.rows,32),torch.float32)
        decay = tensor((32,32),torch.bfloat16)
        output = tensor((3*args.rows,32),torch.bfloat16)
        operands = {
            "moments":(state,gradient,moments),
            "denominator":(moments,denominator_scale,denominator_raw),
            "epsilon":(denominator_raw,epsilon,denominator),
            "parameter":(moments,denominator,decay,output)}
        descriptors = {name:compile_serialized_child(op,operands[name])
            for name,op in zip(operands,owner.debug_phases[:4],strict=True)}
    finally:
        ttnn.close_device(device)
    if adamw_owned_source_fingerprint() != source_fingerprint:
        raise RuntimeError("AdamW owned source changed during descriptor compilation")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for name,value in descriptors.items():
        canonical = json.dumps(value,sort_keys=True,separators=(",",":"))
        hashes[name] = hashlib.sha256(canonical.encode()).hexdigest()
        (args.output_dir/(name+".json")).write_text(json.dumps(value,indent=2)+"\n")
    manifest = {"format_version":1,"backend":"blackhole_exact_adamw_descriptor_bundle_v1",
        "architecture":"blackhole","logical_grid":[8,8],"rows":args.rows,
        "gradient_prefix_pages":args.gradient_prefix_pages,"gradient_pages":pages,
        "granularity":args.granularity,"phase_order":list(descriptors),"phase_sha256":hashes,
        "state_layout":["parameter","exp_avg","exp_avg_sq"],
        "moments_private_layout":["parameter","exp_avg","exp_avg_sq","sqrt_exp_avg_sq"],
        "safe_default":False,"execution_performed":False,
        "owned_source_sha256":source_fingerprint}
    (args.output_dir/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    main()

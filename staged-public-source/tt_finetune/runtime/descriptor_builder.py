"""Build exact AdamW descriptions using the existing device-less TTL bridge.

No device is opened, no model executable is deserialized and no optimizer
state is allocated. The same native owners produce these descriptions when
invoked from PJRT lowering. Execution qualification remains separate.
"""
import hashlib
import json
from pathlib import Path

from .descriptor_provenance import PHASES, adamw_owned_source_fingerprint


def build_adamw_descriptor_bundle(path, *, rows, prefix_pages, granularity=1):
    if rows <= 0 or rows % 32 or prefix_pages < 0:
        raise ValueError("descriptor rows must be positive tile multiples and prefix non-negative")
    pages = rows // 32
    if granularity <= 0 or pages % granularity:
        raise ValueError("gradient pages must divide into positive granularity")
    from tt_torch.tt_lang import (
        _StubTtnnDevice, _StubMemoryConfig, _StubTtnnTensor,
        _drive_ttl_compile, _serialize_compiled_operation,
    )
    import torch
    from tt_finetune.kernels.tt_lang_adamw_exact import build_tt_lang_adamw_exact

    source_hash = adamw_owned_source_fingerprint()
    device = _StubTtnnDevice(grid_cols=8,grid_rows=8,arch="blackhole")
    def tensor(shape,dtype):
        return _StubTtnnTensor(shape=shape,dtype=dtype,layout="TILE_LAYOUT",
                               memory_config=_StubMemoryConfig("DRAM"),device=device)
    state = tensor((3*rows,32),torch.bfloat16)
    gradient = tensor(((prefix_pages+pages)*32,32),torch.bfloat16)
    moments = tensor((4*rows,32),torch.bfloat16)
    denominator_scale = tensor((32,32),torch.float32)
    denominator_raw = tensor((rows,32),torch.float32)
    epsilon = tensor((32,32),torch.float32)
    denominator = tensor((rows,32),torch.float32)
    decay = tensor((32,32),torch.bfloat16)
    output = tensor((3*rows,32),torch.bfloat16)
    operands = ((state,gradient,moments),(moments,denominator_scale,denominator_raw),
                (denominator_raw,epsilon,denominator),(moments,denominator,decay,output))
    owner = build_tt_lang_adamw_exact(granularity=granularity,
        gradient_page_offset=prefix_pages,gradient_pages=pages,parameter_backend="native")
    descriptions = {}
    for phase,operation,arguments in zip(PHASES,owner.debug_phases[:4],operands,strict=True):
        compiled = _drive_ttl_compile(operation._tt_lang_operation_entry,arguments)
        descriptions[phase] = json.loads(_serialize_compiled_operation(compiled))
    if adamw_owned_source_fingerprint() != source_hash:
        raise RuntimeError("AdamW owned source changed during descriptor compilation")

    path = Path(path)
    path.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for phase,description in descriptions.items():
        canonical = json.dumps(description,sort_keys=True,separators=(",",":"))
        hashes[phase] = hashlib.sha256(canonical.encode()).hexdigest()
        (path/f"{phase}.json").write_text(json.dumps(description,indent=2)+"\n")
    manifest = dict(format_version=1,backend="blackhole_exact_adamw_descriptor_bundle_v1",
        architecture="blackhole",logical_grid=[8,8],rows=rows,gradient_prefix_pages=prefix_pages,
        gradient_pages=pages,granularity=granularity,phase_order=list(PHASES),phase_sha256=hashes,
        state_layout=["parameter","exp_avg","exp_avg_sq"],
        moments_private_layout=["parameter","exp_avg","exp_avg_sq","sqrt_exp_avg_sq"],
        safe_default=False,execution_performed=False,device_opened=False,
        compilation_mode="existing_ttl_deviceless_bridge",owned_source_sha256=source_hash)
    (path/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return path

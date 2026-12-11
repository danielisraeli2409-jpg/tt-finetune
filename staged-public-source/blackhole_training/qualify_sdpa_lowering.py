"""Inspect actual TTNN lowering of the existing streamed attention entry."""
import argparse
import io
import json
from pathlib import Path
from blackhole_training.sdpa_lowering_audit import audit_sdpa_lowering

import tt_finetune  # noqa: F401
import torch
import torch_xla
import torch_xla.runtime as xr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence",type=int,default=320)
    parser.add_argument("--disable-decomposition",action="store_true")
    parser.add_argument("--disable-workarounds",action="store_true")
    parser.add_argument("--optimization-level",type=int,choices=(0,1,2),default=0)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.disable_decomposition or args.disable_workarounds:
        parser.error("raw TT-MLIR pipeline flags are not supported by PJRT compile options; "
                     "use --optimization-level and inspect the emitted IR")
    if args.cache.exists():
        raise ValueError("use a fresh diagnostic cache directory")
    xr.initialize_cache(str(args.cache.resolve()))
    options = {"optimization_level":args.optimization_level}
    if options:
        torch_xla.set_custom_compile_options(options)
    torch.manual_seed(3407)
    device = torch_xla.device()
    q = torch.randn(1,16,args.sequence,128,dtype=torch.bfloat16).to(device)
    k = torch.randn(1,8,args.sequence,128,dtype=torch.bfloat16).to(device)
    v = torch.randn(1,8,args.sequence,128,dtype=torch.bfloat16).to(device)
    from tt_finetune.kernels.streamed_causal_attention import streamed_causal_attention
    result = streamed_causal_attention(q,k,v)
    torch_xla.sync(wait=True)
    finite = bool(result.cpu().isfinite().all())
    from ttxla_tools.serialization import parse_executable
    entries = []
    for entry in args.cache.iterdir():
        if not entry.is_file():
            continue
        payload = entry.read_bytes()
        offset = payload.find(b"TTSERv00")
        if offset < 0:
            continue
        ttir,ttnn,_ = parse_executable(io.BytesIO(payload[offset:]))
        if "scaled_dot_product_attention" not in ttir:
            continue
        ir_path = args.output.with_suffix(".ttnn.mlir")
        ir_path.write_text(ttnn)
        entries.append(dict(entry=entry.name,
            **audit_sdpa_lowering(ttnn,args.sequence),
            lowered_ir=str(ir_path)))
    report = dict(scope="lowering_and_execution_not_training",sequence=args.sequence,
                  decomposition_disabled=args.disable_decomposition,finite=finite,entries=entries)
    report["compile_options"] = options
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    if not finite or not entries or not all(row["flash_ops"]==1 and not row["full_scores"] for row in entries):
        raise AssertionError("existing streamed entry did not lower to one FlashAttention op")


if __name__ == "__main__":
    main()

"""Replay the first divergent rank matmul from a captured layer forward."""
import argparse
import json
import math
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F

from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path


def comparison(actual,expected):
    return dict(exact=torch.equal(actual,expected),mismatches=int((actual!=expected).sum()),
                max_abs=float((actual.float()-expected.float()).abs().max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--role",choices=("q","k","v","o","gate","up","down"),default="q")
    parser.add_argument("--explicit-rank-program",action="store_true",
                        help="diagnostic override: actually execute each requested K phase at wider ranks")
    args = parser.parse_args()
    data = torch.load(args.capture,map_location="cpu",weights_only=False)
    import torch_xla
    torch_xla.set_custom_compile_options(dict(optimization_level=1,math_fidelity="hifi4",fp32_dest_acc_en=True))
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    install_native_semantic_identity()
    device = torch_xla.device()
    input_name = {"q":"input_norm","k":"input_norm","v":"input_norm", "o":"head",
                  "gate":"post_norm","up":"post_norm","down":"product"}[args.role]
    x = data["expected"][input_name].to(device)
    tokens,hidden = x.shape
    shape = data["shape"]
    a = data["trainables"][args.role+"_a"].to(device)
    b = data["trainables"][args.role+"_b"].to(device)
    expected = data["expected"][args.role+"_h"]
    generic = F.linear(x,a[:shape.logical_rank])
    torch_xla.sync(wait=True)
    report = dict(role=args.role,generic_replay=comparison(generic.cpu(),expected),variants={})
    out_features = b.shape[0]
    weight = torch.zeros(out_features,hidden,dtype=torch.bfloat16).to(device)
    for phase in (1,2,4):
        op = build_tt_lang_native_lora_o_path(
            tokens=tokens,hidden_features=hidden,output_features=out_features,
            logical_rank=shape.logical_rank,scale=shape.lora_scale,
            memory_mode="all_dram",debug_stage="base",rank_k_tiles_per_phase=phase)
        if args.explicit_rank_program:
            op.program_sequence[0]["program_config"] = dict(
                family="2d",grid=[11,10],in0_block_w=phase,out_subblock_h=1,out_subblock_w=1,
                out_block_h=1,out_block_w=1,per_core_m=math.ceil(tokens/32/10),
                per_core_n=math.ceil(shape.physical_rank/32/11),fuse_batch=False,transpose_mcast=False)
        output = torch.full((tokens,out_features),phase/128,dtype=torch.bfloat16).to(device)
        rank = torch.full((tokens,shape.physical_rank),(phase+8)/128,dtype=torch.bfloat16).to(device)
        result,h = op(x,weight,a,b,output,rank)
        torch_xla.sync(wait=True)
        report["variants"][str(phase)] = comparison(h.cpu()[:,:shape.logical_rank],expected)
        report["variants"][str(phase)]["executed_program_config"] = op.program_sequence[0].get("program_config")
        print(json.dumps(report),flush=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()

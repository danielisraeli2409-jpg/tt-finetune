"""Validate native projection gradients from actual saved layer activations."""
import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla

from blackhole_training.compare_tensor_bits import compare
from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--roles",nargs="+",default=["q","gate","down"])
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--accumulate",action="store_true")
    parser.add_argument("--captured-gradient",action="store_true",
                        help="replay captured full-training dY instead of seeded random dY")
    args = parser.parse_args()
    data = torch.load(args.capture,map_location="cpu",weights_only=False)
    s = data["shape"]
    torch.manual_seed(3407)
    torch.set_num_threads(2)
    torch_xla.set_custom_compile_options({"optimization_level":1,"math_fidelity":"hifi4","fp32_dest_acc_en":True})
    install_native_semantic_identity()
    device = torch_xla.device()
    report = dict(scope="projection_backward_from_saved_forward_state_not_training",cases=[])
    input_names = dict(q="input_norm",k="input_norm",v="input_norm",o="head",
                       gate="post_norm",up="post_norm",down="product")
    for role in args.roles:
        x = data["expected"][input_names[role]].to(device)
        h = data["expected"][role+"_h"].to(device)
        a = data["trainables"][role+"_a"][:s.logical_rank].contiguous().to(device)
        b = data["trainables"][role+"_b"][:,:s.logical_rank].contiguous().to(device)
        # Frozen base values do not affect the LoRA derivatives. Nonzero
        # seeded W still exercises and verifies the required frozen-base dX.
        w = (torch.randn(b.shape[0],x.shape[1],dtype=torch.bfloat16)/32).to(device)
        op = build_tt_lang_native_frozen_lora_backward(
            scale=s.lora_scale,tokens=x.shape[0],input_features=x.shape[1],
            output_features=b.shape[0],physical_rank=s.physical_rank,
            logical_rank=s.logical_rank,private_memory="clone",use_saved_rank=True,
            accumulate_input_gradient=args.accumulate)
        outputs = [torch.full(t.shape,(i+1)/128,dtype=torch.bfloat16).to(device)
                   for i,t in enumerate((x,a,b))]
        torch_xla.sync(wait=True)
        for iteration in range(args.repeats):
            dy = (data["output_gradients"][role] if args.captured_gradient else
                  torch.randn(x.shape[0],b.shape[0],dtype=torch.bfloat16)/32).to(device)
            scaled = dy*s.lora_scale
            dh = scaled@b
            base = dy@w
            previous = (torch.randn_like(x.cpu())/64).to(device) if args.accumulate else None
            dx = base if previous is None else previous+base
            expected = dict(dx=dx+dh@a,da=(x.T@dh).T,db=(h.T@scaled).T)
            torch_xla.sync(wait=True)
            expected = {k:v.cpu() for k,v in expected.items()}
            inputs = (x,dy,w,a,b,h) + (() if previous is None else (previous,))
            result = op(*inputs,*outputs)
            import torch_xla.core.xla_model as xm
            ir = xm.get_stablehlo(list(result))
            ir_path = args.output.with_name(args.output.stem+f"_{role}_{iteration}.stablehlo.mlir")
            ir_path.write_text(ir)
            torch_xla.sync(wait=True)
            actual = dict(zip(("dx","da","db"),(v.cpu() for v in result)))
            row = dict(role=role,iteration=iteration,shapes=dict(x=list(x.shape),w=list(w.shape),h=list(h.shape)),
                       gradients={k:compare(actual[k],v) for k,v in expected.items()},
                       stablehlo=str(ir_path),physical_programs=op.physical_programs,
                       ordered_input_accumulation=args.accumulate)
            if args.captured_gradient and role == "down":
                row["training_capture"] = {
                    "native_replay_vs_training_native":compare(actual["db"],data["native_db"]),
                    "native_replay_vs_training_reference":compare(actual["db"],data["reference_db"]),
                    "reference_replay_vs_training_reference":compare(expected["db"],data["reference_db"]),
                }
            report["cases"].append(row)
            args.output.write_text(json.dumps(report,indent=2)+"\n")
            print(json.dumps(row),flush=True)
            if not all(v["exact"] and v["finite"] for v in row["gradients"].values()):
                raise AssertionError(f"saved-rank backward mismatch: {role}")


if __name__ == "__main__":
    main()

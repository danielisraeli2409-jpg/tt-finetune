"""Compare biased-linear rounding paths on captured identical layer inputs.

Diagnostic only; does not select a production schedule or accept training.
"""
import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from blackhole_training.compare_tensor_bits import compare


class Projection(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x, weight, bias, a, b):
        return F.linear(x,weight,bias) + F.linear(F.linear(x,a),b)*self.scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--capture",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    capture = torch.load(args.capture,map_location="cpu",weights_only=False)
    if not compare(capture["expected"]["input_norm"],capture["candidate"]["input_norm"])["exact"]:
        raise ValueError("projection input already differs; isolate that boundary first")
    model = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True)
    attention = model.model.layers[0].self_attn
    import torch_xla
    torch.set_num_threads(2)
    torch_xla.set_custom_compile_options(dict(optimization_level=1,math_fidelity="hifi4",fp32_dest_acc_en=True))
    device = torch_xla.device()
    x = capture["expected"]["input_norm"].to(device).requires_grad_(True)
    compiled = torch.compile(Projection(capture["shape"].lora_scale),backend="tt",options={
        "tt_legacy_compile":True,"tt_use_aot_autograd":False,"tt_enable_torch_fx_fusion_pass":True})
    report = dict(scope="isolated_bias_rounding_diagnostic",model=args.model,roles={})
    for role in ("q","k","v"):
        projection = getattr(attention,role+"_proj")
        w = projection.weight.detach().to(device)
        bias = projection.bias.detach().to(device)
        a = capture["trainables"][role+"_a"][:capture["shape"].logical_rank].to(device).requires_grad_(True)
        b = capture["trainables"][role+"_b"][:,:capture["shape"].logical_rank].to(device).requires_grad_(True)
        if b.detach().cpu().count_nonzero():
            raise ValueError("this base-bias diagnostic requires initial zero B")
        expected = capture["expected"][role]
        native = capture["candidate"][role]
        eager = F.linear(x,w,bias)
        torch_xla.sync(wait=True)
        eager = eager.detach().cpu()
        base = F.linear(x,w)
        torch_xla.sync(wait=True)
        # Explicit device-data boundary makes the BF16 base rounding real.
        rounded = base.detach().cpu().to(device) + bias
        torch_xla.sync(wait=True)
        rounded = rounded.detach().cpu()
        result = compiled(x,w,bias,a,b)
        torch_xla.sync(wait=True)
        result = result.detach().cpu()
        values = dict(eager_linear=eager,rounded_base_then_bias=rounded,compiled_projection=result)
        row = {name:dict(vs_reference=compare(value,expected),vs_native=compare(value,native))
               for name,value in values.items()}
        report["roles"][role] = row
        args.output.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(dict(role=role,comparisons=row)),flush=True)


if __name__ == "__main__":
    main()

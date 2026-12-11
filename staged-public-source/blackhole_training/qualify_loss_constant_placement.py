"""Isolate loss/top-gradient constant placement; not training acceptance."""
import argparse
import hashlib
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
from transformers import AutoModelForCausalLM

from blackhole_training.compare_tensor_bits import compare
from tt_finetune.runtime.causal_lm import CausalLMHostEdges


def digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',default='Qwen/Qwen3-0.6B')
    parser.add_argument('--sequence',type=int,required=True)
    parser.add_argument('--cpu-const-eval',type=int,choices=(0,1),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--compare',type=Path,help='completed same-input baseline capture')
    args = parser.parse_args()
    if args.sequence < 2:
        parser.error('sequence must contain next-token targets')
    import torch_xla
    options = dict(optimization_level=1,math_fidelity='hifi4',fp32_dest_acc_en=True,
                   enable_const_eval_on_cpu=bool(args.cpu_const_eval))
    torch_xla.set_custom_compile_options(options)
    torch.set_num_threads(2)
    torch.manual_seed(3407)
    model = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True)
    host = CausalLMHostEdges.from_model(model)
    width,vocabulary = host.lm_head_weight.shape[1],host.lm_head_weight.shape[0]
    hidden = torch.randn(1,args.sequence,width,dtype=torch.bfloat16)/20
    labels = torch.arange(args.sequence).reshape(1,-1)%vocabulary
    labels[:,::7] = -100
    inputs = dict(hidden=digest(hidden),labels=digest(labels),head=digest(host.lm_head_weight),
                  norm=digest(host.final_norm_weight),epsilon=host.final_norm_epsilon)
    report = dict(scope='isolated_loss_constant_placement',completed=False,model=args.model,
        sequence=args.sequence,options=options,inputs=inputs,
        shifted_float32_bytes=(args.sequence-1)*vocabulary*4)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    device = torch_xla.device()
    edges = host.to(device)
    loss,top = edges.loss_and_top_gradient(hidden.to(device),labels.to(device),loss_contract='public_logits')
    torch_xla.sync(wait=True)
    values = dict(loss=loss.cpu(),top=top.cpu())
    report['finite'] = all(bool(v.isfinite().all()) for v in values.values())
    report['loss'] = float(values['loss'])
    if args.compare:
        baseline = torch.load(args.compare,map_location='cpu',weights_only=False)
        if baseline['report']['completed'] is not True or baseline['report']['inputs'] != inputs:
            raise ValueError('baseline is incomplete or uses different inputs')
        report['comparisons'] = {k:compare(v,baseline[k]) for k,v in values.items()}
    report['completed'] = report['finite'] and all(v['exact'] for v in report.get('comparisons',{}).values())
    torch.save(dict(report=report,**values),args.output.with_suffix('.pt'))
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not report['completed']:
        raise AssertionError('loss boundary failed finite/exact validation')


if __name__ == '__main__':
    main()

"""Isolate BF16 AdamW second-moment underflow without executing a model."""
import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
import torch_xla

from blackhole_training.qualify_saved_rank_backward import compare
from tt_finetune.kernels.tt_lang_adamw_exact import build_tt_lang_adamw_exact
from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--capture',type=Path)
    parser.add_argument('--descriptor-bundle',type=Path)
    parser.add_argument('--stage',action='store_true',help='apply the existing device-layout copy before moments')
    parser.add_argument('--parameter-copy',action='store_true',help='test unchanged moments through the parameter phase')
    parser.add_argument('--tiles',type=int,default=128,help='at least two blocks per core by default to exercise CB reuse')
    args = parser.parse_args()
    if args.tiles < 1:
        parser.error('tiles must be positive')
    install_native_semantic_identity()
    torch.set_num_threads(2)
    torch_xla.set_custom_compile_options(dict(optimization_level=1,math_fidelity='hifi4',fp32_dest_acc_en=True))
    # Sweep the full BF16 mantissa across exponents near gradient-square and
    # scaled-square underflow. Shapes are tile-aligned, not model-specific.
    bits = torch.arange(60*128,92*128,dtype=torch.int16)
    gradient = bits.view(torch.bfloat16).reshape(-1,32)
    if args.capture:
        failures = torch.load(args.capture,map_location='cpu',weights_only=False)['failures']
        values = [v['gradient'][v['actual']!=v['expected']] for v in failures.values()]
        flat = torch.cat(values)
        gradient = F.pad(flat,(0,(-flat.numel())%1024)).reshape(-1,32)
    device = torch_xla.device()
    count = args.tiles*1024
    if args.descriptor_bundle:
        manifest = json.loads((args.descriptor_bundle/'manifest.json').read_text())
        count = manifest['rows']*32
    gradient = gradient.flatten().repeat((count+gradient.numel()-1)//gradient.numel())[:count].reshape(-1,32)
    g = gradient.to(device)
    rows = gradient.shape[0]
    state = torch.zeros(3*rows,32,dtype=torch.bfloat16).to(device)
    destination = torch.full((4*rows,32),.375,dtype=torch.bfloat16).to(device)
    torch_xla.sync(wait=True)
    prefix = 0
    if args.descriptor_bundle:
        from tt_finetune.kernels.tt_lang_adamw_descriptor_phase import build_tt_lang_adamw_descriptor_phase
        moments = build_tt_lang_adamw_descriptor_phase(descriptor_bundle=str(args.descriptor_bundle),phase='moments')
        prefix = moments.gradient_page_offset*32
        grad_input = torch.cat((torch.zeros(prefix,32,dtype=torch.bfloat16).to(device),g))
    else:
        moments = build_tt_lang_adamw_exact().debug_phases[0]
        grad_input = g
    if args.stage:
        from tt_finetune.kernels.tt_lang_arena_page_copy import build_tt_lang_arena_page_copy
        from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
        def stage(value,nonce):
            out = torch.zeros_like(value.cpu())
            out.flatten()[0] = nonce/128
            op = build_tt_lang_arena_page_copy(rows=value.shape[0],columns=32,source_page_offset=0)
            return _device_data_leaves((op(value,out.to(device)),),allow_materialized_aliases=True)[0]
        state,grad_input,destination = (stage(v,i+1) for i,v in enumerate((state,grad_input,destination)))
    if args.descriptor_bundle:
        result = moments(state,grad_input,torch.ones(32,32,dtype=torch.bfloat16).to(device),destination)
    else:
        result = moments(state,grad_input,destination)
    torch_xla.sync(wait=True)
    actual = result.cpu()[2*rows:3*rows]
    moment_output = actual.clone()
    if args.parameter_copy:
        denominator = torch.ones(rows,32,dtype=torch.float32).to(device)
        decay = torch.ones(32,32,dtype=torch.bfloat16).to(device)
        out = torch.full((3*rows,32),.625,dtype=torch.bfloat16).to(device)
        if args.descriptor_bundle:
            parameter = build_tt_lang_adamw_descriptor_phase(descriptor_bundle=str(args.descriptor_bundle),phase='parameter')
        else:
            parameter = build_tt_lang_adamw_exact().debug_phases[3]
        result = parameter(result,denominator,decay,out)
        torch_xla.sync(wait=True)
        actual = result.cpu()[2*rows:3*rows]
    square = g*g
    scaled = square*float(torch.tensor(.001,dtype=torch.bfloat16))
    expected = torch.zeros_like(g)*float(torch.tensor(.999,dtype=torch.bfloat16))+scaled
    torch_xla.sync(wait=True)
    expected,square,scaled = expected.cpu(),square.cpu(),scaled.cpu()
    mask = actual!=expected
    def sample(t):
        return t[mask].flatten()[:32].float().tolist()
    report = dict(comparison=compare(actual,expected),tiles=count//1024,parameter_copy=args.parameter_copy,
        moment_copy_comparison=compare(actual,moment_output),gradient=sample(gradient),square=sample(square),
        scaled=sample(scaled),actual=sample(actual),expected=sample(expected))
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    # Keep a bounded sample, not aliased views retaining multi-hundred-MB
    # backing storages from the full descriptor geometry.
    torch.save({k:v.flatten()[:4096].clone() for k,v in dict(gradient=gradient,actual=actual,
        expected=expected,square=square,scaled=scaled,moment_output=moment_output).items()},args.output.with_suffix('.pt'))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()

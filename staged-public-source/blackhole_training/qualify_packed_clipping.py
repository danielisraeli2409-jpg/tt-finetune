"""Locate the first packed-clipping divergence on captured real gradients."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import tt_finetune  # noqa: F401
import torch
import torch_xla

from blackhole_training.qualify_saved_rank_backward import compare
from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
from tt_finetune.runtime.packed_state import PackedTransformerStack
from tt_finetune.kernels.tt_lang_packed_gradient_clip_owner import build_tt_lang_packed_gradient_clip_owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--norm-contract',choices=('multiply_sqrt','power','scalar_power','bf16_sqrt'),default='multiply_sqrt')
    parser.add_argument('--cache',type=Path,help='fresh lowered-IR diagnostic cache, not reusable executables')
    parser.add_argument('--boundary-probe',action='store_true',help='compare pre-root sums and replay the reference root on native sums')
    parser.add_argument('--unobserved-reference',action='store_true',help='reconstruct actual clip_grad_norm_ without retaining intermediate norms')
    parser.add_argument('--reference-contract',choices=('observed_vector_norm','multiply_sqrt'),
                        default='observed_vector_norm',help='explicit lowered arithmetic for boundary isolation only')
    args = parser.parse_args()
    if args.cache:
        if args.cache.exists():
            parser.error('use a fresh diagnostic cache directory')
        import torch_xla.runtime as xr
        xr.initialize_cache(str(args.cache.resolve()))
    capture = torch.load(args.capture,map_location='cpu',weights_only=False)
    shape = capture['packed_shape']
    plan = capture['gradient_plan']
    regions = capture['regions']
    raw = capture['raw_gradients']
    install_native_semantic_identity()
    torch.set_num_threads(2)
    torch_xla.set_custom_compile_options(dict(optimization_level=1,math_fidelity='hifi4',fp32_dest_acc_en=True))
    device = torch_xla.device()
    arena = PackedTransformerStack.pack_logical_gradients(SimpleNamespace(regions=regions,gradient_plan=plan),raw).to(device)
    count = len(plan.slices)
    def seed(shape,nonce):
        value = torch.zeros(shape,dtype=torch.bfloat16)
        value.flatten()[0] = nonce/128
        return value.to(device)
    scaler = torch.cat((torch.ones(32,32),torch.full((32,32),.5))).to(torch.bfloat16).to(device)
    constants = torch.cat((torch.full((32,32),1e-6),torch.ones(64,32))).to(torch.bfloat16).to(device)
    template,template_out = seed((count*32,32),41),seed((count*32,32),42)
    coefficient_template = seed((32,32),43)
    kwargs = dict(layer_count=shape.layers,sequence_length=shape.sequence_length,
        hidden_features=shape.hidden_features,intermediate_features=shape.intermediate_features,
        kv_features=shape.kv_features,physical_rank=shape.physical_rank,
        grouped_norms=True,multiply_sqrt_contract=args.norm_contract in ('multiply_sqrt','bf16_sqrt'),
        bf16_rounding_contract=args.norm_contract=='bf16_sqrt',
        scalar_power_contract=args.norm_contract=='scalar_power')
    outputs = {}
    phases = [('norms',(count*32,32)),('coefficient',(32,32))]
    if args.unobserved_reference:
        phases.append(('full',tuple(arena.shape)))
    for phase,output_shape in phases:
        op = build_tt_lang_packed_gradient_clip_owner(diagnostic_stage=phase,**kwargs)
        result = op(arena,scaler,template,template_out,constants,coefficient_template,seed(output_shape,44+len(outputs)))
        torch_xla.sync(wait=True)
        outputs[phase] = result.cpu()
    names = [r.parameter_name for r in regions if r.parameter_name is not None]
    gradients = {n:raw[n].to(device) for n in names}
    explicit = args.reference_contract == 'multiply_sqrt'
    norms = [(g*g).sum().sqrt() if explicit else torch.linalg.vector_norm(g,2)
             for g in gradients.values()]
    stacked = torch.stack(norms)
    total = (stacked*stacked).sum().sqrt() if explicit else torch.linalg.vector_norm(stacked,2)
    coefficient = torch.clamp(1.0/(total+1e-6),max=1.0)
    clipped = {n:g*coefficient for n,g in gradients.items()}
    torch_xla.sync(wait=True)
    actual_norms = outputs['norms'].reshape(count,32,32)[:,0,0]
    boundaries = None
    if args.boundary_probe:
        from tt_finetune.kernels.tt_lang_grouped_gradient_l2_norm import build_tt_lang_grouped_gradient_l2_norm
        sum_op = build_tt_lang_grouped_gradient_l2_norm(
            **{k:v for k,v in kwargs.items() if k != 'grouped_norms'},apply_sqrt=False)
        native_sums = sum_op(arena,scaler,seed((count*32,32),51))
        reference_sums = [(g*g).sum() if explicit else g.abs().pow(2).sum() for g in gradients.values()]
        torch_xla.sync(wait=True)
        host_sums = native_sums.cpu().reshape(count,32,32)[:,0,0]
        # A host capture is deliberate here: independent diagnostic roots must
        # consume exactly these BF16 values, not trigger another native owner.
        replay_roots = host_sums.to(device).sqrt() if explicit else host_sums.to(device).pow(.5)
        torch_xla.sync(wait=True)
        replay_roots = replay_roots.cpu()
        boundaries = dict(
            sums={n:compare(host_sums[i],reference_sums[i].cpu()) for i,n in enumerate(names)},
            root_on_native_sum={n:compare(actual_norms[i],replay_roots[i]) for i,n in enumerate(names)},
            values={n:dict(native_sum=float(host_sums[i]),reference_sum=float(reference_sums[i].cpu()),
                           native_norm=float(actual_norms[i]),replayed_norm=float(replay_roots[i]),
                           reference_norm=float(norms[i].cpu())) for i,n in enumerate(names)})
    report = dict(step=capture['step'],scope='isolated_clipping_not_training',norm_contract=args.norm_contract,
        per_parameter_norms={n:compare(actual_norms[i],norms[i].cpu()) for i,n in enumerate(names)},
        reference_total_norm=float(total.cpu()),reference_coefficient=float(coefficient.cpu()),
        native_coefficient=float(outputs['coefficient'][0,0]),
        coefficient=compare(outputs['coefficient'][0,0],coefficient.cpu()),
        reconstructed_reference={n:compare(v.cpu(),capture['reference_clipped'][n]) for n,v in clipped.items()})
    report['boundaries'] = boundaries
    report['reference_contract'] = args.reference_contract
    if explicit:
        from tt_finetune.kernels.tt_lang_gradient_l2_norm import build_tt_lang_gradient_l2_norm
        flags = {k:kwargs[k] for k in ('multiply_sqrt_contract','scalar_power_contract','bf16_rounding_contract')}
        total_op = build_tt_lang_gradient_l2_norm(page_offset=0,height_tiles=count,width_tiles=1,
            norm_arena_pages=1,**flags)
        native_total = total_op(outputs['norms'].to(device),scaler,seed((32,32),60),seed((32,32),61))
        n = actual_norms.to(device)
        replay_total = (n*n).sum().sqrt()
        torch_xla.sync(wait=True)
        report['native_total_norm'] = float(native_total.cpu()[0,0])
        report['reference_total_on_native_norms'] = float(replay_total.cpu())
        # Isolate reduction geometry from the upstream producer. This host
        # compaction is diagnostic only, never part of a training path.
        compact_width = (count + 31) // 32
        compact = torch.zeros((compact_width * 32,32),dtype=torch.bfloat16)
        for i in range(count):
            compact[(i // 32) * 32,i % 32] = actual_norms[i]
        compact_op = build_tt_lang_gradient_l2_norm(page_offset=0,
            height_tiles=1,width_tiles=compact_width,norm_arena_pages=1,**flags)
        compact_total = compact_op(compact.to(device),scaler,seed((32,32),62),seed((32,32),63))
        torch_xla.sync(wait=True)
        report['host_compacted_native_total_norm'] = float(compact_total.cpu()[0,0])
        report['host_compacted_native_total_exact'] = compare(compact_total.cpu()[0,0],replay_total.cpu())
        row_op = build_tt_lang_gradient_l2_norm(page_offset=0,
            height_tiles=1,width_tiles=compact_width,norm_arena_pages=1,row_reduction=True,**flags)
        row_total = row_op(compact.to(device),scaler,seed((32,32),64),seed((32,32),65))
        row_sum_op = build_tt_lang_gradient_l2_norm(page_offset=0,
            height_tiles=1,width_tiles=compact_width,norm_arena_pages=1,
            row_reduction=True,apply_sqrt=False,**flags)
        row_sum = row_sum_op(compact.to(device),scaler,seed((32,32),66),seed((32,32),67))
        reference_sum = (n*n).sum()
        torch_xla.sync(wait=True)
        report['host_compacted_row_total_norm'] = float(row_total.cpu()[0,0])
        report['host_compacted_row_total_exact'] = compare(row_total.cpu()[0,0],replay_total.cpu())
        report['host_compacted_row_sum'] = float(row_sum.cpu()[0,0])
        report['reference_global_sum'] = float(reference_sum.cpu())
        resident_op = build_tt_lang_gradient_l2_norm(page_offset=0,
            height_tiles=1,width_tiles=compact_width,norm_arena_pages=1,
            row_reduction=True,compact_scalar_count=count,**flags)
        resident_total = resident_op(outputs['norms'].to(device),scaler,
                                    seed((32,32),68),seed((32,32),69))
        torch_xla.sync(wait=True)
        report['device_compacted_total_norm'] = float(resident_total.cpu()[0,0])
        report['device_compacted_total_exact'] = compare(resident_total.cpu()[0,0],replay_total.cpu())
    if args.unobserved_reference:
        def clip_only():
            parameters = [torch.nn.Parameter(torch.zeros_like(raw[n]).to(device)) for n in names]
            for name,parameter in zip(names,parameters,strict=True):
                parameter.grad = raw[name].to(device)
            torch.nn.utils.clip_grad_norm_(parameters,1.0,foreach=False)
            return [p.grad for p in parameters]
        actual_clipped = clip_only()
        import torch_xla.core.xla_model as xm
        args.output.with_suffix('.clip.stablehlo.mlir').write_text(xm.get_stablehlo(actual_clipped))
        torch_xla.sync(wait=True)
        actual_clipped = [v.cpu() for v in actual_clipped]
        report['unobserved_reference'] = {n:compare(v,capture['reference_clipped'][n])
            for n,v in zip(names,actual_clipped,strict=True)}
        native_clipped = PackedTransformerStack.logical_gradients(
            SimpleNamespace(regions=regions,gradient_plan=plan),outputs['full'])
        report['native_vs_training_capture'] = {n:compare(native_clipped[n],capture['reference_clipped'][n]) for n in names}
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(coefficient=report['coefficient'],
        exact_norms=sum(v['exact'] for v in report['per_parameter_norms'].values()),norm_count=count,
        exact_reconstructed=sum(v['exact'] for v in report['reconstructed_reference'].values()))),flush=True)


if __name__ == '__main__':
    main()

"""Locate clipping divergence using reference-exact captured raw gradients."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch

from blackhole_training.diagnose_updated_projection import comparison


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().flatten().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("capture", "reference", "checkpoint", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--compiled-norms", action="store_true")
    parser.add_argument("--native-compiled-norms", action="store_true")
    args = parser.parse_args()
    capture = torch.load(args.capture, map_location="cpu", weights_only=False)
    reference = json.loads(args.reference.read_text())["safe_evolving_audit"][capture["step"] - 1]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    names = [name.removeprefix("_orig_mod.") for name in checkpoint["model_state_dict"]]
    raw = capture["raw_gradients"]
    expected_raw = {k.removeprefix("_orig_mod."): v for k,v in reference["raw_gradients"].items()}
    if {name: digest(value) for name,value in raw.items()} != expected_raw:
        raise ValueError("captured raw gradients differ from the safe oracle")
    if set(names) != set(raw):
        raise ValueError("checkpoint parameter order does not cover the gradient set")
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_packed_gradient_clip_owner import build_tt_lang_packed_gradient_clip_owner
    install_native_semantic_identity()
    device = torch_xla.device()
    gradients = {name: value.to(device) for name,value in raw.items()}
    norm_fn = ((lambda value: (value * value).sum().sqrt()) if args.compiled_norms
               else (lambda value: torch.linalg.vector_norm(value, 2)))
    norms = {name: norm_fn(value) for name,value in gradients.items()}
    sums = {name: (value * value).sum() for name,value in gradients.items()}
    total = norm_fn(torch.stack([norms[name] for name in names]))
    coefficient = (1.0 / (total + 1e-6)).clamp(max=1.0)
    clipped = {name: value * coefficient for name,value in gradients.items()}
    torch_xla.sync(wait=True)
    safe_host = {name: value.cpu() for name,value in clipped.items()}
    norm_host = {name: value.cpu() for name,value in norms.items()}
    sum_host = {name: value.cpu() for name,value in sums.items()}
    safe_total, safe_coefficient = total.cpu(), coefficient.cpu()
    shape = capture["shape"]
    kwargs = dict(layer_count=shape["layers"], sequence_length=shape["sequence_length"],
                  hidden_features=shape["hidden_features"], intermediate_features=shape["intermediate_features"],
                  kv_features=shape["kv_features"], physical_rank=shape["physical_rank"], grouped_norms=True,
                  multiply_sqrt_contract=args.native_compiled_norms)
    arena = capture["raw_arena"].to(device)
    scaler = torch.cat((torch.ones(32,32), torch.full((32,32),.5))).to(torch.bfloat16).to(device)
    constants = torch.cat((torch.full((32,32),1e-6),torch.ones(64,32))).to(torch.bfloat16).to(device)
    def seed(rows, nonce):
        return torch.full((rows,32), float(nonce),dtype=torch.bfloat16).to(device)
    norm_rows = len(raw) * 32
    native_results = {}
    native_programs = {}
    scratch_rows = None
    for stage in ("norms", "coefficient", "full"):
        operation = build_tt_lang_packed_gradient_clip_owner(**kwargs, diagnostic_stage=stage)
        scratch_rows = operation.gradient_page_offset * 32
        output_rows = norm_rows if stage == "norms" else (32 if stage == "coefficient" else arena.shape[0])
        result = operation(arena, scaler, seed(norm_rows,1), seed(norm_rows,2), constants,
                           seed(32,3), seed(output_rows,4))
        torch_xla.sync(wait=True)
        native_results[stage] = result.cpu()
        native_programs[stage] = operation._debug_program_sequence
    native_norms = native_results["norms"].reshape(len(raw),32,32)[:,0,0]
    from tt_finetune.kernels.tt_lang_grouped_gradient_l2_norm import build_tt_lang_grouped_gradient_l2_norm
    sum_operation = build_tt_lang_grouped_gradient_l2_norm(
        **{k:v for k,v in kwargs.items() if k != "grouped_norms"}, apply_sqrt=False)
    native_sums = sum_operation(arena,scaler,seed(norm_rows,5))
    torch_xla.sync(wait=True)
    native_results["sums"] = native_sums.cpu()
    expected_clipped = {k.removeprefix("_orig_mod."):v for k,v in reference["clipped_gradients"].items()}
    from tt_finetune.kernels.optimizer_gradient_arena_planner import plan_multi_layer_optimizer_gradient_arena
    plan = plan_multi_layer_optimizer_gradient_arena(
        layer_count=shape["layers"], tokens=shape["sequence_length"], hidden_features=shape["hidden_features"],
        intermediate_features=shape["intermediate_features"], kv_features=shape["kv_features"],
        physical_rank=shape["physical_rank"])
    native_hashes = {}
    pages = native_results["full"].reshape(-1,32,32)
    for region,(name,value) in zip(plan.slices,raw.items(),strict=True):
        h,w = region.logical_shape
        ht,wt = (h+31)//32,(w+31)//32
        decoded = pages[region.page_offset:region.page_stop].reshape(ht,wt,32,32).permute(0,2,1,3).reshape(ht*32,wt*32)
        native_hashes[name] = digest(decoded[:value.shape[0],:value.shape[1]])
    # Packed-state regions and norm jobs share their documented slot order.
    norm_comparison = comparison(native_norms, torch.stack([norm_host[name] for name in raw]))
    report = {"diagnostic_only": True, "compiled_norms":args.compiled_norms,
              "step": capture["step"], "raw_reference_exact": True,
              "safe_clipped_exact_count": sum(digest(value)==expected_clipped[name] for name,value in safe_host.items()),
              "native_clipped_exact_count":sum(native_hashes[name]==expected_clipped[name] for name in raw),
              "gradient_count": len(raw), "native_norms": norm_comparison,
              "native_sums":comparison(native_results["sums"].reshape(len(raw),32,32)[:,0,0],
                                       torch.stack([sum_host[name] for name in raw])),
              "safe_total": float(safe_total), "safe_coefficient": float(safe_coefficient),
              "native_coefficient": float(native_results["coefficient"][0,0]),
              "native_replay": comparison(native_results["full"][scratch_rows:],capture["clipped_arena"][scratch_rows:])}
    torch.save({"report":report, "native":native_results, "native_programs":native_programs, "safe_norms":norm_host,
                "safe_sums":sum_host,
                "safe_clipped":safe_host, "parameter_order":names, "packed_order":list(raw)},args.output)
    args.output.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

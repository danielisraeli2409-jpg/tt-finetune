"""Compare captured activation gradients with the actual training frontend.

Diagnostic only: no kernel changes, and no model-training acceptance claim.
"""
import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F


class Activation(torch.nn.Module):
    def forward(self, gate, up):
        return F.silu(gate) * up


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture = torch.load(args.capture, map_location="cpu", weights_only=False)
    import torch_xla
    import torch_xla.core.xla_model as xm
    from tt_torch.backend.decompositions import populate_decompositions

    torch.set_num_threads(2)
    device = torch_xla.device()
    torch_xla.set_custom_compile_options({"optimization_level": 1,
        "math_fidelity": "hifi4", "fp32_dest_acc_en": True})
    model = torch.compile(Activation(), backend="tt", options={
        "tt_legacy_compile": True, "tt_use_aot_autograd": False,
        "tt_enable_torch_fx_fusion_pass": True})
    silu = populate_decompositions()[torch.ops.aten.silu.default]
    gradient = capture["backward_reference"]["product"].to(device)
    results = {}
    for name, operation in (("compiled", model),
                            ("decomposed", lambda g, u: silu(g)*u),
                            ("eager", Activation())):
        gate = capture["expected"]["gate"].to(device).requires_grad_(True)
        up = capture["expected"]["up"].to(device).requires_grad_(True)
        output = operation(gate, up)
        torch_xla.sync(wait=True)
        grads = torch.autograd.grad(output, (gate, up), gradient)
        args.output.with_name(args.output.stem+"_"+name+".stablehlo.mlir").write_text(
            xm.get_stablehlo(list(grads)))
        torch_xla.sync(wait=True)
        results[name] = {"product": output.cpu(), "gate": grads[0].cpu(), "up": grads[1].cpu()}
    results["native"] = {
        "product": capture["candidate"]["product"],
        "gate": capture["backward_candidate"]["gate"],
        "up": capture["backward_candidate"]["up"]}
    report = {"scope": "captured_activation_actual_compiler_reference", "comparisons": {}}
    for name, values in results.items():
        report["comparisons"][name] = {k: {
            "exact": torch.equal(v, results["compiled"][k]),
            "mismatches": int((v != results["compiled"][k]).sum()),
            "max_abs": float((v.float()-results["compiled"][k].float()).abs().max()),
            "finite": bool(v.isfinite().all()),
        } for k, v in values.items()}
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)
    if not all(report["comparisons"]["decomposed"][k]["exact"] for k in ("gate", "up")):
        raise AssertionError("decomposition-only reference is not the production derivative")
    if not all(v["exact"] for v in report["comparisons"]["native"].values()):
        raise AssertionError("native activation differs from the actual compiler")


if __name__ == "__main__":
    main()

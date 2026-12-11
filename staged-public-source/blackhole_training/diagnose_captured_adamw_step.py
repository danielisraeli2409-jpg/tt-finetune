"""Replay an actual safe optimizer pack against the native staged update."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch

from blackhole_training.diagnose_updated_projection import comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--runtime-step", action="store_true")
    args = parser.parse_args()
    capture = torch.load(args.capture, map_location="cpu", weights_only=False)
    after = torch.load(args.after, map_location="cpu", weights_only=False)
    expected = torch.zeros_like(capture["parameter"])
    named = list(after["model_state_dict"].items())
    for segment in capture["segments"]:
        value = named[segment["parameter_index"]][1].flatten()
        source, target, length = (segment[k] for k in ("parameter_offset", "pack_offset", "length"))
        expected.flatten()[target:target+length] = value[source:source+length]
    import torch_xla
    if args.cache is not None:
        import torch_xla.runtime as xr
        xr.initialize_cache(str(args.cache))
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.runtime.resident_training_ops import _adamw_scalars
    from tt_finetune.kernels.tt_lang_adamw_exact import build_tt_lang_adamw_exact
    install_native_semantic_identity()
    device = torch_xla.device()
    group = capture["group"]
    p = torch.nn.Parameter(capture["parameter"].to(device))
    p.grad = capture["gradient"].to(device)
    state = capture["state"]
    if group.get("decoupled_weight_decay") is not True:
        raise ValueError("capture is not an AdamW update")
    optimizer = torch.optim.AdamW([p], **{k:v for k,v in group.items()
        if not k.startswith("_") and k != "decoupled_weight_decay"})
    optimizer.state[p] = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k,v in state.items()}
    if args.runtime_step:
        # A host vector is a genuine data operand, unlike XLA's scalar 0/1
        # constants. Keep the reference's on-device step increment explicit.
        step_operand = torch.full((32,), float(state["step"]), dtype=torch.float32).to(device)
        optimizer.state[p]["step"] = step_operand[0]
    packed_host = torch.cat((capture["parameter"], state["exp_avg"], state["exp_avg_sq"]))
    native_input = packed_host.to(device)
    scalar_step = (step_operand[0] + 1.0 if args.runtime_step
                   else torch.tensor(float(capture["step"])).to(device))
    scalars = _adamw_scalars(step=scalar_step,
        learning_rate=group["lr"], beta1=group["betas"][0], beta2=group["betas"][1],
        epsilon=group["eps"], weight_decay=group["weight_decay"], device=device)
    optimizer.step()
    import torch_xla.core.xla_model as xm
    args.output.with_suffix(".stablehlo.mlir").write_text(
        xm.get_stablehlo([p, optimizer.state[p]["exp_avg"],
                          optimizer.state[p]["exp_avg_sq"], optimizer.state[p]["step"]])
    )
    torch_xla.sync(wait=True)
    actual = p.detach().cpu()
    moments = {k: optimizer.state[p][k].cpu() for k in ("exp_avg", "exp_avg_sq")}
    operation = build_tt_lang_adamw_exact(beta1=group["betas"][0], beta2=group["betas"][1])
    native = operation(native_input, p.grad, scalars.decay_factor, scalars.denominator_scale,
                       scalars.scaled_epsilon, scalars.decay_factor, torch.zeros_like(native_input))
    torch_xla.sync(wait=True)
    native_host = native.cpu()
    rows = expected.shape[0]
    report = {"diagnostic_only": True, "rows": rows,
              "torch_vs_reference": comparison(actual, expected),
              "native_vs_reference": comparison(native_host[:rows], expected),
              "native_m": comparison(native_host[rows:2*rows], moments["exp_avg"]),
              "native_v": comparison(native_host[2*rows:], moments["exp_avg_sq"])}
    torch.save({"report": report, "torch_parameter": actual, "native_state": native_host,
                "torch_moments": moments, "reference_parameter": expected}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

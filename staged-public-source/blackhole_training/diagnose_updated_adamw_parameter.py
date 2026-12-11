"""Isolate the final AdamW update using exact evolving checkpoint moments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch

from blackhole_training.diagnose_updated_projection import comparison, digest
from blackhole_training.compare_resident_forward_layers import decode_matrix
from tt_finetune.kernels.optimizer_gradient_arena_planner import plan_multi_layer_optimizer_gradient_arena


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--parameter", required=True)
    parser.add_argument("--pad-rows", type=int, default=0)
    for name in ("layers", "hidden", "intermediate", "kv", "rank", "sequence"):
        parser.add_argument(f"--{name}", type=int, required=True)
    args = parser.parse_args()
    before, after = (torch.load(p, map_location="cpu", weights_only=False) for p in (args.before, args.after))
    reference = json.loads(args.reference.read_text())["safe_evolving_audit"]
    step = int(after["step"])
    name = args.parameter
    model_name = lambda state: {k.removeprefix("_orig_mod."): v for k,v in state.items()}
    old, updated = model_name(before["model_state_dict"]), model_name(after["model_state_dict"])
    if digest(old[name]) != model_name(reference[step-2]["parameters"])[name]:
        raise ValueError("initial parameter does not match prior reference update")
    layer = int(name.split(".layers.")[1].split(".")[0])
    member = name.split("_proj.lora_")[0].split(".")[-1]
    part = name.split("_proj.lora_")[1][0].lower()
    plan = plan_multi_layer_optimizer_gradient_arena(layer_count=args.layers, tokens=args.sequence,
        hidden_features=args.hidden, intermediate_features=args.intermediate,
        kv_features=args.kv, physical_rank=args.rank)
    region = plan.slice(layer, member + "_" + part)
    state = after["optimizer_state_dict"]["optimizer_state"]
    region_rows = state.shape[0] // 3
    def decode(moment):
        pages = state[moment*region_rows:(moment+1)*region_rows].reshape(-1, 32, 32)
        return decode_matrix(pages, offset=region.page_offset-plan.scratch_pages,
                             rows=old[name].shape[0], columns=old[name].shape[1])
    hosts = {"p": old[name], "m": decode(1), "v": decode(2)}
    for key, authority in (("m", "first_moment"), ("v", "second_moment")):
        if digest(hosts[key]) != model_name(reference[step-1][authority])[name]:
            raise ValueError("updated moment is not reference-exact")
    # Flatten to the native optimizer's one-tile-column physical representation.
    shape = hosts["p"].shape
    hosts = {k: v.reshape(-1, 32) for k,v in hosts.items()}
    logical_rows = hosts["p"].shape[0]
    if args.pad_rows:
        if args.pad_rows < logical_rows or args.pad_rows % 32:
            raise ValueError("padded optimizer rows must be aligned and contain the parameter")
        hosts = {k: torch.nn.functional.pad(v, (0, 0, 0, args.pad_rows-logical_rows)) for k,v in hosts.items()}
    logical = lambda value: value[:logical_rows].reshape(shape)
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.runtime.resident_training_ops import _adamw_scalars
    from tt_finetune.kernels.tt_lang_adamw_exact import build_tt_lang_adamw_exact
    install_native_semantic_identity()
    device = torch_xla.device()
    values = dict(zip(hosts, torch_xla._XLAC._xla_tensors_from_aten(list(hosts.values()), [str(device)]*len(hosts))))
    step_tensor = torch.tensor(float(step)).to(device)
    scalars = _adamw_scalars(step=step_tensor, learning_rate=2e-4,
        beta1=.9, beta2=.999, epsilon=1e-8, weight_decay=.01, device=device)
    p, m, v = (values[k] for k in ("p", "m", "v"))
    sqrt_v = v.sqrt()
    moments = torch.cat((p, m, v, sqrt_v))
    raw = sqrt_v.float() / scalars.denominator_scale[0, 0]
    denominator = raw + scalars.scaled_epsilon[0, 0]
    decayed = (p * scalars.decay_factor[0, 0]).float()
    update = m.float() / denominator
    expected = (decayed + update).bfloat16()
    # Match capturable AdamW without the runtime's scalar-tile publication.
    negative_step_size = -(2e-4 / (1 - .9 ** step_tensor))
    direct_scale = (1 - .999 ** step_tensor).sqrt() * negative_step_size
    direct_epsilon = 1e-8 / negative_step_size
    direct_denominator = sqrt_v.float() / direct_scale + direct_epsilon
    direct_expected = (decayed + m.float() / direct_denominator).bfloat16()
    addcdiv_expected = (p * scalars.decay_factor[0,0]).clone()
    addcdiv_expected.addcdiv_(m, direct_denominator)
    lr_tile = torch.full((32, 32), 2e-4, dtype=torch.float32).to(device)
    lr_field = (lr_tile * 1.0).repeat(p.shape[0] // 32, 1)
    scheduled_expected = p.clone()
    scheduled_expected.mul_(1 - lr_field * .01)
    normalized = (m / (1 - .9 ** step_tensor)) / ((v / (1 - .999 ** step_tensor)).sqrt() + 1e-8)
    scheduled_expected.add_(lr_field * normalized, alpha=-1.0)
    literal_denom = sqrt_v / direct_scale
    literal_denom.add_(direct_epsilon)
    literal_expected = p.clone()
    literal_expected.mul_(1 - 2e-4 * .01)
    literal_expected.addcdiv_(m, literal_denom)
    torch_xla.sync(wait=True)
    scalar_report = {
        "denominator_scale": comparison(scalars.denominator_scale.cpu()[0,0], direct_scale.cpu()),
        "scaled_epsilon": comparison(scalars.scaled_epsilon.cpu()[0,0], direct_epsilon.cpu()),
        "direct_reference_exact": digest(logical(direct_expected.cpu())) == model_name(reference[step-1]["parameters"])[name],
        "direct_vs_tiled": comparison(direct_expected.cpu(), expected.cpu()),
        "addcdiv_reference_exact": digest(logical(addcdiv_expected.cpu())) == model_name(reference[step-1]["parameters"])[name],
        "addcdiv_vs_explicit": comparison(addcdiv_expected.cpu(), direct_expected.cpu()),
        "scheduled_reference_exact": digest(logical(scheduled_expected.cpu())) == model_name(reference[step-1]["parameters"])[name],
        "scheduled_vs_capturable": comparison(scheduled_expected.cpu(), expected.cpu()),
        "literal_reference_exact": digest(logical(literal_expected.cpu())) == model_name(reference[step-1]["parameters"])[name],
        "literal_vs_explicit": comparison(literal_expected.cpu(), expected.cpu()),
        "literal_denominator_dtype": str(literal_denom.dtype),
    }
    phases = build_tt_lang_adamw_exact().debug_phases
    native_raw = phases[1](moments, scalars.denominator_scale, torch.zeros_like(raw))
    native_denominator = phases[2](native_raw, scalars.scaled_epsilon, torch.zeros_like(raw))
    native = phases[3](moments, native_denominator, scalars.decay_factor, torch.zeros_like(torch.cat((p,m,v))))
    torch_xla.sync(wait=True)
    expected_host, native_host = logical(expected.cpu()), logical(native.cpu())
    report = {"diagnostic_only": True, "parameter": name, "step": step,
        "scalar_publication": scalar_report,
        "generic_vs_checkpoint": comparison(expected_host, updated[name]),
        "native_vs_checkpoint": comparison(native_host, updated[name]),
        "native_vs_generic": comparison(native_host, expected_host),
        "denominator_raw": comparison(native_raw.cpu(), raw.cpu()),
        "denominator": comparison(native_denominator.cpu(), denominator.cpu()),
        "generic_reference_exact": digest(expected_host) == model_name(reference[step-1]["parameters"])[name],
        "native_reference_exact": digest(native_host) == model_name(reference[step-1]["parameters"])[name]}
    torch.save({"report": report, "inputs": hosts, "generic": expected_host,
                "native": native_host, "denominator": denominator.cpu(), "decayed": decayed.cpu(),
                "update": update.cpu()}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

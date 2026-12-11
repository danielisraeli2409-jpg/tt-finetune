"""Reproduce nonzero-adapter MLP gradients from a fenced native capture.

The uninstrumented evolving reference hashes remain the correctness authority.
This diagnostic never accepts a full training configuration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
from safetensors import safe_open

from blackhole_training.compare_resident_forward_layers import tiled_pages, decode_matrix
from blackhole_training.diagnose_updated_projection import comparison, digest


def parameter_anchor(step, audits, initial_capture=None):
    """Require a real state anchor even for first-step local diagnostics."""
    if step < 1 or step > len(audits):
        raise ValueError("capture step is outside the reference audit")
    if step == 1:
        if initial_capture is None or initial_capture.get("step") != 1:
            raise ValueError("first-step probe requires a safe initial forward capture")
        values = initial_capture.get("trainable_parameters", {})
        if not values:
            raise ValueError("initial capture has no trainable parameters")
        return {k.removeprefix("_orig_mod."): digest(v) for k, v in values.items()}
    return {k.removeprefix("_orig_mod."): v for k, v in audits[step-2]["parameters"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "reference", "weights", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--initial-forward-capture", type=Path)
    args = parser.parse_args()
    capture = torch.load(args.capture, weights_only=False, map_location="cpu")
    step = capture["backward_invocation"]
    audits = json.loads(args.reference.read_text())["safe_evolving_audit"]
    initial = (torch.load(args.initial_forward_capture, weights_only=False, map_location="cpu")
               if args.initial_forward_capture is not None else None)
    previous = parameter_anchor(step, audits, initial)
    reference = {k.removeprefix("_orig_mod."): v for k,v in audits[step-1]["raw_gradients"].items()}
    segment = capture["forward"]
    state = segment["parameters"]
    if any(digest(v) != previous[k] for k,v in state.items()):
        raise ValueError("captured segment parameters differ from reference updated state")
    global_layer = max(int(k.split(".layers.")[1].split(".")[0]) for k in state)
    prefix = next(k.split(".mlp.")[0] + ".mlp." for k in state if f".layers.{global_layer}.mlp." in k)
    local = segment["layers"] - 1
    rows, width = capture["incoming_gradient"].shape[-2:]
    intermediate = state[prefix + "up_proj.lora_B.default.weight"].shape[0]
    rank = state[prefix + "up_proj.lora_A.default.weight"].shape[0]
    pages = tiled_pages(segment["arenas"][local % 2])
    offset = local // 2 * segment["layer_allocated_pages"]
    def decode(name, columns):
        region = segment["layout"].get(name, segment["layout"]["attention"].get(name))
        return decode_matrix(pages, offset=offset + region["page_offset"], rows=rows, columns=columns)
    hosts = {"dy": capture["incoming_gradient"].reshape(rows, width),
             "gate": decode("mlp_gate", intermediate), "up": decode("mlp_up", intermediate),
             "x": decode("post_attention_normalized", width)}
    for member in ("down", "gate", "up"):
        for part in ("A", "B"):
            hosts[member + part] = state[prefix + f"{member}_proj.lora_{part}.default.weight"]
    with safe_open(args.weights, framework="pt", device="cpu") as weights:
        for member in ("down", "gate", "up"):
            hosts[member + "W"] = weights.get_tensor(f"model.layers.{global_layer}.mlp.{member}_proj.weight").to(torch.bfloat16)
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    install_native_semantic_identity()
    device = torch_xla.device()
    values = dict(zip(hosts, torch_xla._XLAC._xla_tensors_from_aten(list(hosts.values()), [str(device)] * len(hosts))))
    dy, gate, up, x = (values[k] for k in ("dy", "gate", "up", "x"))
    sigmoid = torch.sigmoid(gate.float())
    silu = (gate.float() * sigmoid).to(torch.bfloat16)
    product = silu * up
    down_dh = (dy * args.scale) @ values["downB"]
    product_gradient = (down_dh @ values["downA"]) + (dy @ values["downW"])
    dup = product_gradient * silu
    pre = (product_gradient * up).float()
    dgate = ((pre * sigmoid) + (((pre * gate.float()) * (1 - sigmoid)) * sigmoid)).to(torch.bfloat16)
    expressions = {"product_gradient": product_gradient, "dgate": dgate, "dup": dup,
                   "down_dh": down_dh, "product": product}
    for member, inputs, grad in (("down", product, dy), ("gate", x, dgate), ("up", x, dup)):
        scaled = grad * args.scale
        h = inputs @ values[member + "A"].T
        dh = scaled @ values[member + "B"]
        expressions[member + "_h"] = h
        expressions[member + "_dh"] = dh
        expressions[member + "_a"] = (inputs.T @ dh).T
        expressions[member + "_b"] = (h.T @ scaled).T
    torch_xla.sync(wait=True)
    outputs = {k:v.cpu() for k,v in expressions.items()}
    arena_pages = tiled_pages(capture["arena"])
    report = {"diagnostic_only": True, "step": step, "layer": global_layer,
              "captured_parameters_exact": len(state), "gradients": {}}
    for member in ("down", "gate", "up"):
        for part in ("a", "b"):
            key = f"{member}_{part}"
            field = next(s for s in capture["gradient_plan"].slices if s.name == f"layer{local}.{key}")
            native = decode_matrix(arena_pages, offset=field.page_offset, rows=field.logical_shape[0], columns=field.logical_shape[1])
            # The packed ABI uses tile-padded rank, whereas the authority
            # hashes logical PEFT tensors. Never compare the padding as state.
            native = native[:rank, :] if part == "a" else native[:, :rank]
            oracle = reference[prefix + f"{member}_proj.lora_{part.upper()}.default.weight"]
            report["gradients"][key] = {"local_reference_exact": digest(outputs[key]) == oracle,
                "native_reference_exact": digest(native) == oracle, **comparison(native, outputs[key])}
    torch.save({"report": report, "inputs": hosts, "computed": outputs}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

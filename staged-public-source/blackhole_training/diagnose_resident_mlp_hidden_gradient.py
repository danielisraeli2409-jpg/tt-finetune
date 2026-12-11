"""Replay a captured first-step MLP edge without instrumenting its reference graph.

This is a local diagnostic, not whole-model exactness evidence. It deliberately
requires zero B weights: subsequent evolving steps need the complete LoRA dX
branches, which cannot be omitted from their qualification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch

from blackhole_training.compare_resident_forward_layers import decode_matrix, tiled_pages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--backward", type=Path, required=True)
    parser.add_argument("--weights-capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    forward = torch.load(args.forward, weights_only=False, map_location="cpu")
    backward = torch.load(args.backward, weights_only=False, map_location="cpu")
    weights = torch.load(args.weights_capture, weights_only=False, map_location="cpu")
    segment = forward["segments"][backward["segment"]]
    local_layer = segment["layers"] - 1
    global_layer = sum(s["layers"] for s in forward["segments"][:backward["segment"]]) + local_layer
    if weights["layer"] != global_layer:
        raise ValueError("weight capture does not belong to the captured MLP layer")
    weights = weights["tensors"]
    for projection in ("gate_proj", "up_proj", "down_proj"):
        if torch.count_nonzero(weights[f"{projection}.parameter.lora_B.default.weight"]):
            raise ValueError("this first-step diagnostic requires zero LoRA B weights")
    rows, width = backward["returned_gradient"].shape
    intermediate = weights["up_proj.parameter.base_layer.weight"].shape[0]
    pages = tiled_pages(segment["arenas"][local_layer % 2])
    base = (local_layer // 2) * segment["layer_allocated_pages"]
    activations = [decode_matrix(pages, offset=base + segment["layout"][name]["page_offset"],
                                rows=rows, columns=intermediate) for name in ("mlp_gate", "mlp_up")]
    import torch_xla
    device = torch_xla.device()
    cpu = [backward["incoming_gradient"].reshape(rows, width), *activations]
    cpu += [weights[f"{name}.parameter.base_layer.weight"].to(torch.bfloat16)
            for name in ("down_proj", "gate_proj", "up_proj")]
    dy, gate, up, down_w, gate_w, up_w = torch_xla._XLAC._xla_tensors_from_aten(cpu, [str(device)] * len(cpu))
    product_gradient = dy @ down_w
    full_gate = gate.float()
    sigmoid = torch.sigmoid(full_gate)
    silu = (full_gate * sigmoid).to(torch.bfloat16)
    dup = product_gradient * silu
    pre = (product_gradient * up).float()
    dgate = ((pre * sigmoid) + (((pre * full_gate) * (1 - sigmoid)) * sigmoid)).to(torch.bfloat16)
    gate_dx = dgate @ gate_w
    up_dx = dup @ up_w
    reference = up_dx + gate_dx
    torch_xla.sync(wait=True)
    tensors = {name: tensor.cpu() for name, tensor in
               (("product_gradient", product_gradient), ("dgate", dgate), ("dup", dup),
                ("gate_dx", gate_dx), ("up_dx", up_dx), ("reference", reference))}
    actual = backward["returned_gradient"]
    expected = tensors["reference"]
    report = {"diagnostic_only": True, "layer": global_layer,
              "exact": torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)),
              "different": int((actual != expected).sum()),
              "elements": actual.numel(),
              "max_difference": float((actual.float() - expected.float()).abs().max()),
              "finite": bool(actual.isfinite().all() and expected.isfinite().all())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"report": report, "actual": actual, **tensors}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

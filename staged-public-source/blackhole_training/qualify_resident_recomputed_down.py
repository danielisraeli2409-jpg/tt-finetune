"""Check resident down-projection recomputation on captured real MLP inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--nonzero-lora", action="store_true")
    parser.add_argument("--register-recompute", action="store_true")
    args = parser.parse_args()
    capture = torch.load(args.edges, weights_only=False, map_location="cpu")["tensors"]
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_resident_swiglu_down import build_tt_lang_resident_swiglu_down_forward

    install_native_semantic_identity()
    device = torch_xla.device()
    gate = capture["gate_proj.output"].flatten(0, -2).to(device)
    up = capture["up_proj.output"].flatten(0, -2).to(device)
    w = capture["down_proj.parameter.base_layer.weight"].to(device)
    a = capture["down_proj.parameter.lora_A.default.weight"].to(device)
    b = capture["down_proj.parameter.lora_B.default.weight"].to(device)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.nonzero_lora:
        generator = torch.Generator().manual_seed(3407)
        b = (torch.randn(b.shape, generator=generator) / 32).to(dtype=b.dtype, device=device)
    sigmoid = torch.sigmoid(gate.float())
    silu = (gate.float() * sigmoid).to(gate.dtype)
    # Fence these reference intermediates explicitly: this is the numerical
    # contract probe, not a matched timing or whole-training qualification.
    torch_xla.sync(wait=True)
    product = silu.cpu().to(device) * up
    torch_xla.sync(wait=True)
    product = product.cpu().to(device)
    h = product @ a.T
    expected = product @ w.T + ((h @ b.T) * args.scale)
    torch_xla.sync(wait=True)
    expected_host, h_host = expected.cpu(), h.cpu()
    rows, columns = gate.shape
    owner = build_tt_lang_resident_swiglu_down_forward(
        scale=args.scale, tokens=rows, hidden_features=w.shape[0],
        intermediate_features=columns, physical_rank=a.shape[0],
        compiled_backward_activation=True,
        register_recompute=args.register_recompute,
    )
    output = torch.zeros(owner.output_shape, dtype=gate.dtype, device=device)
    def compare(x, y):
        return {"bit_exact": torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)),
                "elements": x.numel(), "different": int((x != y).sum()),
                "max_difference": float((x.float() - y.float()).abs().max())}

    repetitions = []
    for _ in range(args.repeats):
        actual = owner(gate, up, w.T, a, b, output)
        torch_xla.sync(wait=True)
        actual_host = actual.cpu()
        repetitions.append({"output": compare(actual_host[:, :w.shape[0]], expected_host),
                            "rank_hidden": compare(actual_host[:, w.shape[0]:], h_host)})
    report = {"diagnostic_only": True, "shape": [rows, columns, w.shape[0], a.shape[0]],
              "nonzero_lora": args.nonzero_lora, "repetitions": repetitions}
    report["register_recompute"] = args.register_recompute
    torch.save({"report": report, "actual": actual_host, "expected": expected_host,
                "expected_h": h_host}, args.output)
    print(json.dumps(report, indent=2))
    return 0 if all(r["output"]["bit_exact"] and r["rank_hidden"]["bit_exact"]
                    for r in repetitions) else 1


if __name__ == "__main__":
    raise SystemExit(main())

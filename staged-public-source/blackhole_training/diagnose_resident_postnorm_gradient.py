"""Compare a resident post-MLP normalization boundary with explicit device math."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
from safetensors import safe_open

from blackhole_training.compare_resident_forward_layers import decode_matrix, tiled_pages
from tt_finetune.runtime.diagnostic_recomputation import compiled_rmsnorm_backward


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--mlp-gradient", type=Path, required=True)
    parser.add_argument("--norm-gradient", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--weight-key", required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--rstd-stage", choices=("rstd_expanded_fp32", "backward_rstd_expanded_fp32"),
                        default="rstd_expanded_fp32")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    forward = torch.load(args.forward, weights_only=False, map_location="cpu")
    mlp = torch.load(args.mlp_gradient, weights_only=False, map_location="cpu")
    norm = torch.load(args.norm_gradient, weights_only=False, map_location="cpu")
    if mlp["segment"] != norm["segment"] or not torch.equal(
            mlp["incoming_gradient"], norm["incoming_gradient"]):
        raise ValueError("captures have different segment inputs")
    segment = forward["segments"][mlp["segment"]]
    layer = segment["layers"] - 1
    rows, width = mlp["returned_gradient"].shape
    offset = (layer // 2) * segment["layer_allocated_pages"] + segment["layout"][
        "attention"]["post_attention_residual"]["page_offset"]
    residual = decode_matrix(tiled_pages(segment["arenas"][layer % 2]),
                             offset=offset, rows=rows, columns=width).unsqueeze(0)
    with safe_open(args.weights, framework="pt", device="cpu") as weights:
        gamma = weights.get_tensor(args.weight_key).to(torch.bfloat16)
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_rmsnorm_forward import build_tt_lang_rmsnorm_forward
    from tt_finetune.kernels.tt_lang_rmsnorm_backward import build_tt_lang_rmsnorm_backward
    install_native_semantic_identity()
    device = torch_xla.device()
    inputs = [mlp["returned_gradient"], residual, gamma]
    dy, x, weight = torch_xla._XLAC._xla_tensors_from_aten(inputs, [str(device)] * 3)
    comparisons, tensors = {}, {}
    actual = norm["returned_gradient"]
    for tensor_power in (False, True):
        result = compiled_rmsnorm_backward(dy, x, weight, args.epsilon,
                                          tensor_power=tensor_power)
        torch_xla.sync(wait=True)
        expected = result.cpu().reshape_as(actual)
        name = "tensor_power" if tensor_power else "scalar_power"
        comparisons[name] = {
            "exact": torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)),
            "different": int((actual != expected).sum()), "elements": actual.numel(),
            "max_difference": float((actual.float() - expected.float()).abs().max()),
            "finite": bool(actual.isfinite().all() and expected.isfinite().all()),
        }
        tensors[name] = expected
    matrix = x.reshape(rows, width)
    expanded_weight = weight.reshape(1, width).expand(rows, width).contiguous()
    rstd_owner = build_tt_lang_rmsnorm_forward(
        sequence_length=rows, hidden_size=width, epsilon=args.epsilon,
        stage=args.rstd_stage)
    rstd = rstd_owner(matrix, expanded_weight, torch.zeros_like(matrix, dtype=torch.float32),
                     torch.ones_like(matrix, dtype=torch.float32),
                     torch.full_like(matrix, 2, dtype=torch.float32))
    torch_xla.sync(wait=True)
    owner = build_tt_lang_rmsnorm_backward(sequence_length=rows, hidden_size=width, compact_l1=True)
    isolated = owner(matrix, dy, expanded_weight, rstd, torch.zeros_like(matrix), torch.ones_like(matrix))
    torch_xla.sync(wait=True)
    tensors["isolated_native"] = isolated.cpu()
    for name, expected in (("isolated_vs_integrated", actual),
                           ("isolated_vs_reference", tensors["tensor_power"])):
        value = tensors["isolated_native"]
        comparisons[name] = {
            "exact": torch.equal(value.view(torch.uint8), expected.view(torch.uint8)),
            "different": int((value != expected).sum()),
            "max_difference": float((value.float() - expected.float()).abs().max()),
        }
    report = {"diagnostic_only": True, "rstd_stage": args.rstd_stage, "comparisons": comparisons}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"report": report, "actual": actual, "residual": residual, **tensors}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if comparisons["tensor_power"]["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Locate a head derivative discrepancy using uninstrumented gradient hashes.

This is an isolated diagnostic, not a numerical acceptance or training path.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
from safetensors import safe_open

from blackhole_training.compare_resident_forward_layers import decode_matrix, tiled_pages
from blackhole_training.diagnose_updated_projection import comparison, digest
from blackhole_training.diagnose_updated_mlp_backward import parameter_anchor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("safe", "forward", "backward", "reference", "weights", "mlp-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--norm-key", required=True)
    parser.add_argument("--head-key", required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--scale", type=float, required=True)
    args = parser.parse_args()
    safe, forward, backward = (torch.load(path, map_location="cpu", weights_only=False)
                               for path in (args.safe, args.forward, args.backward))
    step = backward["backward_invocation"]
    if forward["step"] != step or safe["step"] != step:
        raise ValueError("captures must describe the same training step")
    audit = json.loads(args.reference.read_text())["safe_evolving_audit"]
    state = backward["forward"]["parameters"]
    prior = parameter_anchor(step, audit, safe if step == 1 else None)
    if any(digest(value) != prior.get(key) for key, value in state.items()):
        raise ValueError("backward did not consume exact reference updated parameters")
    reference = {k.removeprefix("_orig_mod."): v for k, v in audit[step - 1]["raw_gradients"].items()}
    global_layer = max(int(key.split(".layers.")[1].split(".")[0]) for key in state)
    prefix = next(key.split(".mlp.")[0] + ".mlp." for key in state
                  if f".layers.{global_layer}.mlp." in key)
    segment = backward["forward"]
    local = segment["layers"] - 1
    pages = tiled_pages(segment["arenas"][local % 2])
    offset = local // 2 * segment["layer_allocated_pages"]
    original = forward["checkpoint_hidden"]
    rows, width = original.shape[-2:]
    intermediate = state[prefix + "up_proj.lora_B.default.weight"].shape[0]

    def decode(name, columns):
        return decode_matrix(pages, offset=offset + segment["layout"][name]["page_offset"],
                             rows=rows, columns=columns)

    replay = decode("layer_output", width).reshape_as(original)
    mlp = torch.load(args.mlp_replay, map_location="cpu", weights_only=False)
    if (mlp["report"]["step"] != step or mlp["report"]["layer"] != global_layer
            or not torch.equal(mlp["inputs"]["dy"], backward["incoming_gradient"].reshape(rows, width))):
        raise ValueError("MLP replay must use this exact captured boundary")
    with safe_open(args.weights, framework="pt", device="cpu") as weights:
        norm = weights.get_tensor(args.norm_key).to(torch.bfloat16)
        head = weights.get_tensor(args.head_key).to(torch.bfloat16)
    import torch_xla
    from tt_finetune.runtime.causal_lm import CausalLMHostEdges

    device = torch_xla.device()
    edges = CausalLMHostEdges(embedding_weight=head, final_norm_weight=norm,
                             lm_head_weight=head, lm_head_weight_t=head.T.contiguous(),
                             final_norm_epsilon=args.epsilon).to(device)
    hosts = [original, replay, forward["labels"], mlp["computed"]["product"],
             mlp["computed"]["down_h"], state[prefix + "down_proj.lora_B.default.weight"]]
    x, xr, labels, product, rank_hidden, b = torch_xla._XLAC._xla_tensors_from_aten(hosts, [str(device)] * len(hosts))
    logits = torch.nn.functional.linear(edges.final_norm(x), edges.lm_head_weight)
    torch_xla.sync(wait=True)
    original_logits = logits.cpu()
    report = {"diagnostic_only": True, "step": step, "layer": global_layer,
              "captured_parameters_exact": len(state),
              "original_logits": comparison(original_logits, safe["logits"]), "variants": {}}
    if not report["original_logits"]["exact"]:
        raise ValueError("first divergence is original head logits; do not blame its derivative")
    # Use the already-validated MLP replay's product/rank-space values. A new
    # forward-only spelling can fuse SiLU and change its numerical contract;
    # that must not be mistaken for a head derivative difference.
    outputs = {}
    previous = os.environ.get("TT_FINETUNE_DIAGNOSTIC_COMPILED_NORM")
    try:
        for mode in ("default", "scalar", "tensor"):
            if mode == "default":
                os.environ.pop("TT_FINETUNE_DIAGNOSTIC_COMPILED_NORM", None)
            else:
                os.environ["TT_FINETUNE_DIAGNOSTIC_COMPILED_NORM"] = mode
            loss, gradient = edges.loss_and_top_gradient(x, labels, loss_contract="public_logits", backward_hidden=xr)
            torch_xla.sync(wait=True)
            top = gradient.cpu()
            top_leaf = torch_xla._XLAC._xla_tensors_from_aten([top], [str(device)])[0]
            scaled = top_leaf.reshape(rows, width) * args.scale
            da = (product.T @ (scaled @ b)).T
            db = (rank_hidden.T @ scaled).T
            torch_xla.sync(wait=True)
            da_host, db_host = da.cpu(), db.cpu()
            report["variants"][mode] = {
                "loss": float(loss.cpu()), "top_vs_native": comparison(top, backward["incoming_gradient"]),
                "down_a_reference_exact": digest(da_host) == reference[prefix + "down_proj.lora_A.default.weight"],
                "down_b_reference_exact": digest(db_host) == reference[prefix + "down_proj.lora_B.default.weight"],
            }
            outputs[mode] = {"top_gradient": top, "down_a": da_host, "down_b": db_host}
            print(json.dumps({mode: report["variants"][mode]}), flush=True)
    finally:
        if previous is None:
            os.environ.pop("TT_FINETUNE_DIAGNOSTIC_COMPILED_NORM", None)
        else:
            os.environ["TT_FINETUNE_DIAGNOSTIC_COMPILED_NORM"] = previous
    torch.save({"report": report, "variants": outputs, "original_hidden": original,
                "recomputed_hidden": replay}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

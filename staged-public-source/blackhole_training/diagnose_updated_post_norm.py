"""Locate the updated-state MLP/RMSNorm/O-projection derivative boundary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
from safetensors import safe_open

from blackhole_training.compare_resident_forward_layers import tiled_pages, decode_matrix
from blackhole_training.diagnose_updated_projection import comparison, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "mlp", "weights", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--tensor-exponent", action="store_true")
    args = parser.parse_args()
    capture = torch.load(args.capture, weights_only=False, map_location="cpu")
    mlp = torch.load(args.mlp, weights_only=False, map_location="cpu")
    if capture["backward_invocation"] != mlp["backward_invocation"] or capture["segment"] != mlp["segment"]:
        raise ValueError("capture invocation/partition mismatch")
    if not torch.equal(capture["incoming_gradient"], mlp["incoming_gradient"]):
        raise ValueError("incoming gradients differ")
    segment = capture["forward"]
    state = segment["parameters"]
    layer = max(int(k.split(".layers.")[1].split(".")[0]) for k in state)
    audits = json.loads(args.reference.read_text())["safe_evolving_audit"]
    step = capture["backward_invocation"]
    previous = {k.removeprefix("_orig_mod."): v for k, v in audits[step-2]["parameters"].items()}
    expected = {k.removeprefix("_orig_mod."): v for k, v in audits[step-1]["raw_gradients"].items()}
    if any(digest(v) != previous[k] for k,v in state.items()):
        raise ValueError("updated parameters do not match the reference")
    prefix = next(k.split(".self_attn.")[0] + ".self_attn." for k in state if f".layers.{layer}.self_attn." in k)
    rows, width = capture["incoming_gradient"].shape[-2:]
    rank = state[prefix + "o_proj.lora_A.default.weight"].shape[0]
    local = segment["layers"] - 1
    pages = tiled_pages(segment["arenas"][local % 2])
    offset = local // 2 * segment["layer_allocated_pages"]
    def decode(name, columns):
        region = segment["layout"].get(name, segment["layout"]["attention"].get(name))
        return decode_matrix(pages, offset=offset + region["page_offset"], rows=rows, columns=columns)
    with safe_open(args.weights, framework="pt", device="cpu") as weights:
        gamma = weights.get_tensor(f"model.layers.{layer}.post_attention_layernorm.weight").to(torch.bfloat16)
    hosts = {"x": decode("post_attention_residual", width),
             "dy": mlp["returned_gradient"].reshape(rows, width),
             "gamma": gamma.reshape(1, width),
             "top": capture["incoming_gradient"].reshape(rows, width),
             "h": decode("o_rank_hidden", rank),
             "b": state[prefix + "o_proj.lora_B.default.weight"],
             "a": state[prefix + "o_proj.lora_A.default.weight"]}
    if args.tensor_exponent:
        hosts["exponent"] = torch.ones((1, 1, 1), dtype=torch.float32)
    head_region = segment["layout"]["attention"]["head_output"]
    head = decode_matrix(pages, offset=offset + head_region["page_offset"],
                         rows=rows * width // args.head_dim, columns=args.head_dim)
    hosts["head"] = head.reshape(width // args.head_dim, rows, args.head_dim).transpose(0, 1).reshape(rows, width)
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    install_native_semantic_identity()
    device = torch_xla.device()
    values = dict(zip(hosts, torch_xla._XLAC._xla_tensors_from_aten(list(hosts.values()), [str(device)] * len(hosts))))
    x = values["x"].reshape(1, rows, width).float()
    weighted = (values["dy"] * values["gamma"]).reshape(1, rows, width).float()
    rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + args.epsilon)
    direct = weighted * rstd
    correlation = (weighted * x).sum(-1, keepdim=True)
    coefficient = ((correlation * -0.5) * rstd.pow(3)) / width
    correction = coefficient * (x.pow(values["exponent"] if args.tensor_exponent else 1.0) * 2.0)
    norm_dx = (direct + correction).to(torch.bfloat16).reshape(rows, width)
    attention_dy = values["top"] + norm_dx
    scaled = attention_dy * args.scale
    db = (values["h"].T @ scaled).T
    recomputed_h = values["head"] @ values["a"].T
    recomputed_db = (recomputed_h.T @ scaled).T
    torch_xla.sync(wait=True)
    norm_host, do_host, db_host = norm_dx.cpu(), attention_dy.cpu(), db.cpu()
    report = {"diagnostic_only": True, "layer": layer, "tensor_exponent": args.tensor_exponent,
              "post_norm_dx": comparison(capture["returned_gradient"].reshape_as(norm_host), norm_host),
              "o_b_reference_exact": digest(db_host) == expected[prefix + "o_proj.lora_B.default.weight"],
              "saved_o_h": comparison(hosts["h"], recomputed_h.cpu()),
              "recomputed_o_b_reference_exact": digest(recomputed_db.cpu()) == expected[prefix + "o_proj.lora_B.default.weight"]}
    torch.save({"report": report, "norm_dx": norm_host, "attention_dy": do_host,
                "rstd": rstd.cpu(), "inputs": hosts, "o_b": db_host}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

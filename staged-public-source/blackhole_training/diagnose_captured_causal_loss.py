"""Replay both loss contracts on an identical captured decoder output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
from safetensors import safe_open


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--safe", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--norm-key", required=True)
    parser.add_argument("--head-key", required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    safe = torch.load(args.safe, weights_only=False, map_location="cpu")
    native = torch.load(args.native, weights_only=False, map_location="cpu")
    with safe_open(args.weights, framework="pt", device="cpu") as weights:
        norm = weights.get_tensor(args.norm_key)
        head = weights.get_tensor(args.head_key)
    import torch_xla
    import torch_xla.core.xla_model as xm
    from tt_finetune.runtime.causal_lm import CausalLMHostEdges

    device = xm.xla_device()
    edges = CausalLMHostEdges(
        embedding_weight=head, final_norm_weight=norm,
        lm_head_weight=head, lm_head_weight_t=head.T.contiguous(),
        final_norm_epsilon=args.epsilon,
    ).to(device)
    hidden = native["checkpoint_hidden"].reshape(1, *native["checkpoint_hidden"].shape[-2:]).to(device)
    leaf = hidden.detach().requires_grad_(True)
    logits = F.linear(edges.final_norm(leaf), edges.lm_head_weight)
    loss = F.cross_entropy(
        logits[:, :-1, :].contiguous().reshape(-1, head.shape[0]),
        safe["labels"].reshape(-1).to(device), ignore_index=-100,
    )
    gradient, = torch.autograd.grad(loss, leaf)
    torch_xla.sync(wait=True)
    logits_host, loss_host, gradient_host = logits.cpu(), loss.cpu(), gradient.cpu()
    hf_loss, hf_gradient = edges.loss_and_top_gradient(hidden, native["labels"].to(device))
    torch_xla.sync(wait=True)
    hf_loss_host, hf_gradient_host = hf_loss.cpu(), hf_gradient.cpu()
    # Isolate the normalizer's backward graph from its forward consumers.
    # The unmodified public compiled model rematerializes these statistics
    # in a separate backward graph; retaining a forward consumer may enable
    # different compiler fusion. This is a diagnostic, not a new contract.
    normalized_leaf = edges.final_norm(hidden).detach().requires_grad_(True)
    separated_logits = F.linear(normalized_leaf, edges.lm_head_weight)
    separated_loss = F.cross_entropy(
        separated_logits[:, :-1, :].contiguous().reshape(-1, head.shape[0]),
        safe["labels"].reshape(-1).to(device), ignore_index=-100,
    )
    normalized_gradient, = torch.autograd.grad(separated_loss, normalized_leaf)
    torch_xla.sync(wait=True)
    normalized_gradient_host = normalized_gradient.cpu()
    separate_leaf = hidden.detach().requires_grad_(True)
    separate_normalized = edges.final_norm(separate_leaf)
    separate_gradient, = torch.autograd.grad(
        separate_normalized, separate_leaf,
        grad_outputs=normalized_gradient_host.to(device),
    )
    torch_xla.sync(wait=True)
    separate_gradient_host = separate_gradient.cpu()
    report = {
        "diagnostic_only": True,
        "logits_exact": torch.equal(logits_host, safe["logits"]),
        "logits_max_difference": float((logits_host - safe["logits"]).abs().max()),
        "public_loss": float(loss_host), "public_loss_dtype": str(loss_host.dtype),
        "hf_loss": float(hf_loss_host), "hf_loss_dtype": str(hf_loss_host.dtype),
        "top_gradient_exact_between_contracts": torch.equal(gradient_host, hf_gradient_host),
        "top_gradient_max_difference": float((gradient_host - hf_gradient_host).abs().max()),
        "separate_norm_top_gradient_exact": torch.equal(gradient_host, separate_gradient_host),
        "separate_norm_top_gradient_difference": float((gradient_host - separate_gradient_host).abs().max()),
    }
    torch.save({"report": report, "public_top_gradient": gradient_host,
                "hf_top_gradient": hf_gradient_host,
                "separate_norm_top_gradient": separate_gradient_host}, args.output)
    print(json.dumps(report, indent=2))
    return 0 if report["logits_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

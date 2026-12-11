"""Separate native LoRA hidden recomputation from dB using captured tensors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--gradients", type=Path, required=True)
    parser.add_argument("--role", default="down_proj")
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gradient-override", type=Path)
    parser.add_argument("--fp32-silu-recompute", action="store_true")
    parser.add_argument("--native-fp32-product", action="store_true")
    parser.add_argument("--native-math-approx", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--native-full-fp32-unpack", action="store_true")
    parser.add_argument("--native-exact-bf16-multiply", action="store_true")
    args = parser.parse_args()
    capture = torch.load(args.edges, weights_only=False, map_location="cpu")
    tensors, role = capture["tensors"], args.role
    x = tensors[f"{role}.input"]
    dy = tensors[f"{role}.output_gradient"]
    if args.gradient_override:
        dy = torch.load(args.gradient_override, weights_only=False, map_location="cpu")[
            "separate_norm_top_gradient"
        ].reshape_as(dy)
    a = tensors[f"{role}.parameter.lora_A.default.weight"]
    b = tensors[f"{role}.parameter.lora_B.default.weight"]
    gradients = torch.load(args.gradients, weights_only=False, map_location="cpu")
    suffix = f".layers.{capture['layer']}.mlp.{role}.lora_B.default.weight"
    expected, = [v for k, v in gradients.items() if k.endswith(suffix)]

    import torch_xla
    import torch_xla.core.xla_model as xm
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_lora_backward_arena import build_tt_lang_lora_backward_arena
    from tt_finetune.kernels.tt_lang_frozen_linear_lora import build_tt_lang_frozen_linear_lora_forward_prototype

    install_native_semantic_identity()
    device = xm.xla_device()
    xd, dyd, ad = x.to(device), dy.to(device), a.to(device)
    product_comparison = None
    native_product_comparison = None
    if args.fp32_silu_recompute:
        if role != "down_proj":
            raise ValueError("SiLU product capture applies to the down projection")
        gate = tensors["gate_proj.output"].to(device).float()
        up = tensors["up_proj.output"].to(device)
        sigmoid = torch.sigmoid(gate)
        silu = (gate * sigmoid).to(x.dtype)
        product = silu * up
        torch_xla.sync(wait=True)
        # Retain and inspect sigmoid as well, so this experiment explicitly
        # executes the FP32 intermediate instead of allowing a fused SiLU.
        sigmoid_host, product_host = sigmoid.cpu(), product.cpu()
        product_comparison = {
            "exact": torch.equal(product_host, x),
            "max_difference": float((product_host - x).abs().max()),
            "sigmoid_dtype": str(sigmoid_host.dtype),
        }
        xd = product_host.to(device)
        if args.native_fp32_product:
            from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_backward

            rows, columns = x.shape[-2:]
            # dUp = dProduct * silu(gate). Set dProduct to the captured up
            # activation: the existing exact FP32 activation program then
            # produces the desired product without introducing new math.
            operation = build_tt_lang_swiglu_backward(
                tokens=rows, intermediate_features=columns,
                math_approx_mode=args.native_math_approx,
                preserve_fp32_unpack=args.native_full_fp32_unpack,
                exact_bf16_multiply=args.native_exact_bf16_multiply,
            )
            result = operation(
                tensors["up_proj.output"].reshape(rows, columns).to(device),
                tensors["gate_proj.output"].reshape(rows, columns).to(device),
                torch.zeros((rows, columns), dtype=x.dtype, device=device),
                torch.zeros((2 * rows, columns), dtype=x.dtype, device=device),
            )
            torch_xla.sync(wait=True)
            native_product = result.cpu()[rows:].reshape_as(product_host)
            native_product_comparison = {
                "exact": torch.equal(native_product, product_host),
                "different_elements": int((native_product != product_host).sum()),
                "max_difference": float((native_product.float() - product_host.float()).abs().max()),
            }
            silu_result = operation(
                torch.ones((rows, columns), dtype=x.dtype, device=device),
                tensors["gate_proj.output"].reshape(rows, columns).to(device),
                torch.zeros((rows, columns), dtype=x.dtype, device=device),
                torch.zeros((2 * rows, columns), dtype=x.dtype, device=device),
            )
            torch_xla.sync(wait=True)
            native_silu = silu_result.cpu()[rows:].reshape_as(product_host)
            expected_silu = silu.cpu()
            ordinary_product = native_silu.to(device) * tensors["up_proj.output"].to(device)
            torch_xla.sync(wait=True)
            ordinary_product_host = ordinary_product.cpu()
            native_product_comparison.update({
                "silu_exact": torch.equal(native_silu, expected_silu),
                "silu_difference": float((native_silu.float() - expected_silu.float()).abs().max()),
                "framework_multiply_of_native_silu_exact": torch.equal(ordinary_product_host, product_host),
                "framework_multiply_of_native_silu_difference": float((ordinary_product_host.float() - product_host.float()).abs().max()),
            })
    bd = b.to(device).detach().requires_grad_(True)
    h = F.linear(xd, ad)
    y = F.linear(h, bd) * args.scale
    db, = torch.autograd.grad(y, bd, grad_outputs=dyd)
    torch_xla.sync(wait=True)
    h_host, db_host = h.cpu(), db.cpu()
    m, k, n, rank = x.shape[-2], x.shape[-1], dy.shape[-1], a.shape[0]
    native_db = build_tt_lang_lora_backward_arena(
        scale=args.scale, tokens=m, output_features=n, physical_rank=rank
    )
    arena = native_db(dyd.reshape(m, n), bd, h.reshape(m, rank),
                      torch.zeros((m + n, rank), dtype=x.dtype, device=device))
    torch_xla.sync(wait=True)
    db_native = arena.cpu()[m:]

    forward = build_tt_lang_frozen_linear_lora_forward_prototype(
        scale=args.scale, tokens=m, input_features=k, output_features=32,
        physical_rank=rank, n_tiles_per_block=1, exact_reduction=True,
    )
    result = forward(xd.reshape(m, k), torch.zeros((k, 32), dtype=x.dtype, device=device),
                     ad, torch.zeros((32, rank), dtype=x.dtype, device=device),
                     torch.zeros((m, 32 + rank), dtype=x.dtype, device=device))
    torch_xla.sync(wait=True)
    h_native = result.cpu()[:, 32:]

    def comparison(actual, reference):
        reference = reference.reshape_as(actual)
        return {"exact": torch.equal(actual, reference),
                "different_elements": int((actual != reference).sum()),
                "max_difference": float((actual.float() - reference.float()).abs().max())}

    report = {
        "diagnostic_only": True,
        "fp32_product_vs_forward_capture": product_comparison,
        "native_product_vs_fp32_reference": native_product_comparison,
        "native_math_approx": args.native_math_approx,
        "native_full_fp32_unpack": args.native_full_fp32_unpack,
        "native_exact_bf16_multiply": args.native_exact_bf16_multiply,
        "local_autograd_db_vs_safe": comparison(db_host, expected),
        "native_db_using_reference_h_vs_safe": comparison(db_native, expected),
        "native_forward_h_vs_reference_h": comparison(h_native, h_host),
    }
    torch.save({"report": report, "reference_h": h_host, "native_h": h_native,
                "reference_db": db_host, "native_db": db_native}, args.output)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

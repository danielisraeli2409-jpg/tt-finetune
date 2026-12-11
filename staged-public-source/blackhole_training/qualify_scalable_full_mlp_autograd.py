#!/usr/bin/env python3
"""Qualify the integrated scalable MLP autograd owner against PyTorch/XLA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm
from torch._subclasses.fake_tensor import FakeTensor

from tt_finetune.kernels.native_full_mlp_autograd import (
    native_resident_full_mlp,
)
from tt_finetune.kernels.tt_lang_scalable_full_mlp_forward import (
    build_tt_lang_scalable_full_mlp_forward,
)


def _comparison(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    reference = reference.detach().cpu()
    candidate = candidate.detach().cpu().reshape(reference.shape)
    difference = (reference.float() - candidate.float()).abs()
    return {
        "exact": torch.equal(reference.view(torch.int16), candidate.view(torch.int16)),
        "mismatches": int(torch.count_nonzero(reference != candidate).item()),
        "elements": reference.numel(),
        "max_abs": float(difference.max().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--intermediate", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--compile-wrapper", action="store_true")
    parser.add_argument(
        "--native-pad-rank",
        action="store_true",
        help="pad logical PEFT parameters before the native autograd owner",
    )
    parser.add_argument("--input-dump", type=Path)
    parser.add_argument("--reference-3d", action="store_true")
    parser.add_argument("--compile-reference", action="store_true")
    parser.add_argument("--gradient-dump", type=Path)
    parser.add_argument("--stablehlo-output", type=Path)
    parser.add_argument("--forward-stablehlo-output", type=Path)
    parser.add_argument("--down-b-graph-output", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    physical_rank = ((args.rank + 31) // 32) * 32
    generator = torch.Generator().manual_seed(20260833)

    def rand(*shape: int, factor: float = 0.02) -> torch.Tensor:
        return torch.randn(
            shape, generator=generator, dtype=torch.bfloat16
        ) * factor

    if args.input_dump is None:
        host = {
            "x": rand(args.tokens, args.hidden),
            "gate_w": rand(args.intermediate, args.hidden),
            "gate_a": rand(args.rank, args.hidden),
            "gate_b": torch.zeros(
                args.intermediate, args.rank, dtype=torch.bfloat16
            ),
            "up_w": rand(args.intermediate, args.hidden),
            "up_a": rand(args.rank, args.hidden),
            "up_b": torch.zeros(
                args.intermediate, args.rank, dtype=torch.bfloat16
            ),
            "down_w": rand(args.hidden, args.intermediate),
            "down_a": rand(args.rank, args.intermediate),
            "down_b": torch.zeros(
                args.hidden, args.rank, dtype=torch.bfloat16
            ),
            "dy": rand(args.tokens, args.hidden, factor=0.01),
        }
    else:
        dumped = torch.load(args.input_dump, weights_only=True)
        state = dumped["state"]
        host = {
            "x": dumped["input"].reshape(args.tokens, args.hidden),
            "gate_w": state["gate_proj.base_layer.weight"],
            "gate_a": state["gate_proj.lora_A.default.weight"],
            "gate_b": state["gate_proj.lora_B.default.weight"],
            "up_w": state["up_proj.base_layer.weight"],
            "up_a": state["up_proj.lora_A.default.weight"],
            "up_b": state["up_proj.lora_B.default.weight"],
            "down_w": state["down_proj.base_layer.weight"],
            "down_a": state["down_proj.lora_A.default.weight"],
            "down_b": state["down_proj.lora_B.default.weight"],
            "dy": dumped["output_gradient"].reshape(
                args.tokens, args.hidden
            ),
        }
    if args.reference_3d:
        host["x"] = host["x"].reshape(1, args.tokens, args.hidden)
        host["dy"] = host["dy"].reshape(1, args.tokens, args.hidden)
    device = torch_xla.device()
    frozen = {
        name: value.to(device)
        for name, value in host.items()
        if name in {"gate_w", "up_w", "down_w", "dy"}
    }

    def trainable(name: str) -> torch.Tensor:
        return host[name].to(device).detach().requires_grad_(True)

    reference_values = {
        name: trainable(name)
        for name in (
            "x", "gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b"
        )
    }
    def reference_call(x, gate_a, gate_b, up_a, up_b, down_a, down_b):
        gate = F.linear(x, frozen["gate_w"]) + F.linear(
            F.linear(x, gate_a), gate_b,
        ) * float(args.scale)
        up = F.linear(x, frozen["up_w"]) + F.linear(
            F.linear(x, up_a), up_b,
        ) * float(args.scale)
        product = F.silu(gate) * up
        down_hidden = F.linear(product, down_a)
        output = F.linear(product, frozen["down_w"]) + F.linear(
            down_hidden, down_b,
        ) * float(args.scale)
        return output, down_hidden

    def reference_hidden_call(
        x, gate_a, gate_b, up_a, up_b, down_a, down_b,
    ):
        gate = F.linear(x, frozen["gate_w"]) + F.linear(
            F.linear(x, gate_a), gate_b,
        ) * float(args.scale)
        up = F.linear(x, frozen["up_w"]) + F.linear(
            F.linear(x, up_a), up_b,
        ) * float(args.scale)
        return F.linear(F.silu(gate) * up, down_a)

    if args.compile_reference:
        reference_call = torch.compile(
            reference_call,
            backend="tt",
            options={
                "tt_enable_torch_fx_fusion_pass": False,
                "tt_legacy_compile": True,
                "tt_use_aot_autograd": False,
                "enable_const_eval": True,
            },
        )
        reference_hidden_call = torch.compile(
            reference_hidden_call,
            backend="tt",
            options={
                "tt_enable_torch_fx_fusion_pass": False,
                "tt_legacy_compile": True,
                "tt_use_aot_autograd": False,
                "enable_const_eval": True,
            },
        )
    saved_reference_tensors: list[torch.Tensor] = []

    def save_reference_tensor(tensor):
        if not isinstance(tensor, FakeTensor):
            saved_reference_tensors.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(
        save_reference_tensor, lambda tensor: tensor,
    ):
        reference_output, reference_hidden = reference_call(
            *(reference_values[name] for name in (
                "x", "gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b"
            ))
        )
    standalone_reference_hidden = reference_hidden_call(
        *(reference_values[name] for name in (
            "x", "gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b"
        ))
    )
    if args.forward_stablehlo_output is not None:
        args.forward_stablehlo_output.parent.mkdir(parents=True, exist_ok=True)
        args.forward_stablehlo_output.write_text(
            xm.get_stablehlo([
                reference_hidden,
                standalone_reference_hidden,
                *saved_reference_tensors,
            ]),
            encoding="utf-8",
        )
    order = ("x", "gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b")
    torch_xla.sync(wait=True)
    reference_output_cpu = reference_output.detach().cpu().clone()
    reference_hidden_cpu = reference_hidden.detach().cpu().clone()
    standalone_reference_hidden_cpu = (
        standalone_reference_hidden.detach().cpu().clone()
    )
    saved_rank_checkpoints_cpu = [
        tensor.detach().cpu().clone()
        for tensor in saved_reference_tensors
        if tensor.numel() == args.tokens * args.rank
    ]
    saved_intermediate_checkpoints_cpu = [
        tensor.detach().cpu().clone()
        for tensor in saved_reference_tensors
        if tensor.numel() == args.tokens * args.intermediate
        and tensor.dtype == torch.bfloat16
    ]
    saved_f32_intermediate_checkpoints_cpu = [
        tensor.detach().cpu().clone()
        for tensor in saved_reference_tensors
        if tensor.numel() == args.tokens * args.intermediate
        and tensor.dtype == torch.float32
    ]
    def reference_db_call(hidden, dy):
        hidden_2d = hidden.reshape(args.tokens, args.rank)
        dy_2d = dy.reshape(args.tokens, args.hidden)
        return torch.matmul(
            hidden_2d.transpose(0, 1), dy_2d * float(args.scale)
        ).transpose(0, 1)

    def reference_db_after_call(hidden, dy):
        hidden_2d = hidden.reshape(args.tokens, args.rank)
        dy_2d = dy.reshape(args.tokens, args.hidden)
        return (
            torch.matmul(hidden_2d.transpose(0, 1), dy_2d)
            .transpose(0, 1)
            * float(args.scale)
        )

    def reference_db_dy_first_call(hidden, dy):
        hidden_2d = hidden.reshape(args.tokens, args.rank)
        dy_2d = dy.reshape(args.tokens, args.hidden)
        return torch.matmul(
            (dy_2d * float(args.scale)).transpose(0, 1), hidden_2d
        )

    if args.compile_reference:
        reference_db_call = torch.compile(
            reference_db_call,
            backend="tt",
            options={
                "tt_enable_torch_fx_fusion_pass": False,
                "tt_legacy_compile": True,
                "tt_use_aot_autograd": False,
                "enable_const_eval": True,
            },
        )
        reference_db_after_call = torch.compile(
            reference_db_after_call,
            backend="tt",
            options={
                "tt_enable_torch_fx_fusion_pass": False,
                "tt_legacy_compile": True,
                "tt_use_aot_autograd": False,
                "enable_const_eval": True,
            },
        )
        reference_db_dy_first_call = torch.compile(
            reference_db_dy_first_call,
            backend="tt",
            options={
                "tt_enable_torch_fx_fusion_pass": False,
                "tt_legacy_compile": True,
                "tt_use_aot_autograd": False,
                "enable_const_eval": True,
            },
        )
    reference_db = reference_db_call(reference_hidden, frozen["dy"])
    reference_db_after = reference_db_after_call(
        reference_hidden, frozen["dy"]
    )
    reference_db_dy_first = reference_db_dy_first_call(
        reference_hidden, frozen["dy"]
    )
    torch_xla.sync(wait=True)
    reference_db_cpu = reference_db.detach().cpu().clone()
    reference_db_after_cpu = reference_db_after.detach().cpu().clone()
    reference_db_dy_first_cpu = (
        reference_db_dy_first.detach().cpu().clone()
    )
    reference_down_b_only = torch.autograd.grad(
        reference_output,
        reference_values["down_b"],
        grad_outputs=frozen["dy"],
        retain_graph=True,
    )[0]
    if args.down_b_graph_output is not None:
        import ttnn

        args.down_b_graph_output.parent.mkdir(parents=True, exist_ok=True)
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    torch_xla.sync(wait=True)
    if args.down_b_graph_output is not None:
        ttnn.graph.end_graph_capture_to_file(
            str(args.down_b_graph_output)
        )
    reference_down_b_only_cpu = (
        reference_down_b_only.detach().cpu().clone()
    )
    reference_gradients = torch.autograd.grad(
        reference_output,
        tuple(reference_values[name] for name in order),
        grad_outputs=frozen["dy"],
    )
    if args.stablehlo_output is not None:
        args.stablehlo_output.parent.mkdir(parents=True, exist_ok=True)
        args.stablehlo_output.write_text(
            xm.get_stablehlo(list(reference_gradients)), encoding="utf-8"
        )
    torch_xla.sync(wait=True)
    reference_gradient_cpu = tuple(
        value.detach().cpu().clone() for value in reference_gradients
    )

    candidate_values = {
        name: (
            host[name].reshape(args.tokens, args.hidden)
            .to(device).detach().requires_grad_(True)
            if name == "x"
            else trainable(name)
        )
        for name in order
    }

    def seed(shape: tuple[int, int], code: int) -> torch.Tensor:
        return torch.full(
            shape, float(code), dtype=torch.bfloat16, device=device,
        )

    m, h, i = args.tokens, args.hidden, args.intermediate
    direct_owner = build_tt_lang_scalable_full_mlp_forward(
        tokens=m,
        hidden_features=h,
        intermediate_features=i,
        logical_rank=args.rank,
        physical_rank=physical_rank,
        gate_up_scale=args.scale,
        down_scale=args.scale,
    )
    direct_outputs = direct_owner(
        candidate_values["x"],
        frozen["gate_w"].transpose(0, 1).contiguous(),
        candidate_values["gate_a"], candidate_values["gate_b"],
        frozen["up_w"].transpose(0, 1).contiguous(),
        candidate_values["up_a"], candidate_values["up_b"],
        frozen["down_w"].transpose(0, 1).contiguous(),
        candidate_values["down_a"], candidate_values["down_b"],
        seed((m, i + physical_rank), 21),
        seed((m, i + physical_rank), 22),
        seed((m, i), 23), seed((m, i), 24), seed((m, i), 25),
        seed((m, h), 27), seed((m, args.rank), 26),
        seed((m, i), 28), seed((m, i), 29),
        seed((m, args.rank), 40), seed((m, args.rank), 41),
    )
    direct_output = direct_outputs[0]
    direct_hidden = direct_outputs[1]
    direct_gate = direct_outputs[2]
    direct_up = direct_outputs[3]
    product_owner = build_tt_lang_scalable_full_mlp_forward(
        tokens=m,
        hidden_features=h,
        intermediate_features=i,
        logical_rank=args.rank,
        physical_rank=physical_rank,
        gate_up_scale=args.scale,
        down_scale=args.scale,
        debug_stage="product",
    )
    direct_product = product_owner(
        candidate_values["x"],
        frozen["gate_w"].transpose(0, 1).contiguous(),
        candidate_values["gate_a"], candidate_values["gate_b"],
        frozen["up_w"].transpose(0, 1).contiguous(),
        candidate_values["up_a"], candidate_values["up_b"],
        frozen["down_w"].transpose(0, 1).contiguous(),
        candidate_values["down_a"], candidate_values["down_b"],
        seed((m, i + physical_rank), 31),
        seed((m, i + physical_rank), 32),
        seed((m, i), 33), seed((m, i), 34), seed((m, i), 35),
        seed((m, i), 36), seed((m, args.rank), 37),
        seed((m, i), 38), seed((m, i), 39),
        seed((m, args.rank), 42), seed((m, args.rank), 43),
    )[0]
    torch_xla.sync(wait=True)
    direct_output_cpu = direct_output.detach().cpu().clone()
    direct_hidden_cpu = direct_hidden.detach().cpu().clone()
    direct_gate_cpu = direct_gate.detach().cpu().clone()
    direct_up_cpu = direct_up.detach().cpu().clone()
    direct_product_cpu = direct_product.detach().cpu().clone()
    def candidate_call(*operands):
        return native_resident_full_mlp(*operands)

    if args.compile_wrapper:
        candidate_call = torch.compile(
            candidate_call,
            backend="tt",
            options={
                "tt_enable_torch_fx_fusion_pass": False,
                "tt_legacy_compile": True,
                "tt_use_aot_autograd": False,
                "enable_const_eval": True,
            },
        )

    def native_a(name: str) -> torch.Tensor:
        value = candidate_values[name]
        return F.pad(value, (0, 0, 0, physical_rank - args.rank)) \
            if args.native_pad_rank else value

    def native_b(name: str) -> torch.Tensor:
        value = candidate_values[name]
        return F.pad(value, (0, physical_rank - args.rank)) \
            if args.native_pad_rank else value

    native_rank = physical_rank if args.native_pad_rank else args.rank
    candidate_output = candidate_call(
        candidate_values["x"],
        frozen["gate_w"], native_a("gate_a"), native_b("gate_b"),
        frozen["up_w"], native_a("up_a"), native_b("up_b"),
        args.scale, 1, False,
        frozen["down_w"], frozen["down_w"].transpose(0, 1).contiguous(),
        native_a("down_a"), native_b("down_b"), args.scale,
        seed((m, i + physical_rank), 1),
        seed((m, i + physical_rank), 2),
        seed((m, i), 3), seed((m, i), 4), seed((m, i), 5),
        seed((m, native_rank), 6),
        seed((m, h), 7), seed((m, i), 8), seed((m, i), 9),
        seed((m, i), 10), seed((2 * m, i), 11),
        seed((m, h), 12),
        seed((native_rank, h), 13), seed((i, native_rank), 14),
        seed((native_rank, h), 15), seed((i, native_rank), 16),
        seed((native_rank, i), 17), seed((h, native_rank), 18),
        seed((m, native_rank), 19), seed((m, native_rank), 20),
    )
    candidate_gradients = torch.autograd.grad(
        candidate_output,
        tuple(candidate_values[name] for name in order),
        grad_outputs=frozen["dy"].reshape(m, h),
    )
    torch_xla.sync(wait=True)
    if args.gradient_dump is not None:
        args.gradient_dump.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "reference": {
                    name: value
                    for name, value in zip(
                        order, reference_gradient_cpu, strict=True
                    )
                },
                "candidate": {
                    name: value.detach().cpu().clone()
                    for name, value in zip(
                        order, candidate_gradients, strict=True
                    )
                },
            },
            args.gradient_dump,
        )
    comparisons = {
        "output": _comparison(reference_output_cpu, candidate_output),
        "direct_output": _comparison(reference_output_cpu, direct_output_cpu),
        "wrapper_vs_direct_output": _comparison(
            direct_output_cpu, candidate_output
        ),
        "down_hidden_checkpoint": _comparison(
            reference_hidden_cpu, direct_hidden_cpu
        ),
        "standalone_reference_hidden": _comparison(
            reference_hidden_cpu, standalone_reference_hidden_cpu
        ),
        **{
            f"saved_rank_checkpoint_{index}": _comparison(
                reference_hidden_cpu, checkpoint
            )
            for index, checkpoint in enumerate(saved_rank_checkpoints_cpu)
        },
        **{
            f"saved_vs_standalone_rank_checkpoint_{index}": _comparison(
                standalone_reference_hidden_cpu, checkpoint
            )
            for index, checkpoint in enumerate(saved_rank_checkpoints_cpu)
        },
        **{
            f"candidate_product_vs_saved_intermediate_{index}": _comparison(
                checkpoint, direct_product_cpu
            )
            for index, checkpoint in enumerate(
                saved_intermediate_checkpoints_cpu
            )
        },
        **{
            f"candidate_gate_vs_saved_intermediate_{index}": _comparison(
                checkpoint, direct_gate_cpu
            )
            for index, checkpoint in enumerate(
                saved_intermediate_checkpoints_cpu
            )
        },
        **{
            f"candidate_up_vs_saved_intermediate_{index}": _comparison(
                checkpoint, direct_up_cpu
            )
            for index, checkpoint in enumerate(
                saved_intermediate_checkpoints_cpu
            )
        },
        **{
            f"candidate_gate_f32_vs_saved_f32_{index}": _comparison(
                checkpoint, direct_gate_cpu.float()
            )
            for index, checkpoint in enumerate(
                saved_f32_intermediate_checkpoints_cpu
            )
        },
        "manual_down_b": _comparison(
            reference_gradient_cpu[-1], reference_db_cpu
        ),
        "manual_down_b_scale_after": _comparison(
            reference_gradient_cpu[-1], reference_db_after_cpu
        ),
        "manual_down_b_dy_first": _comparison(
            reference_gradient_cpu[-1], reference_db_dy_first_cpu
        ),
        "down_b_only_autograd": _comparison(
            reference_gradient_cpu[-1], reference_down_b_only_cpu
        ),
        **{
            name: _comparison(reference, candidate)
            for name, reference, candidate in zip(
                order, reference_gradient_cpu, candidate_gradients, strict=True
            )
        },
    }
    diagnostic_prefixes = (
        "standalone_reference_hidden",
        "saved_rank_checkpoint_",
        "saved_vs_standalone_rank_checkpoint_",
        "candidate_product_vs_saved_intermediate_",
        "candidate_gate_vs_saved_intermediate_",
        "candidate_up_vs_saved_intermediate_",
        "candidate_gate_f32_vs_saved_f32_",
        "manual_down_b",
        "down_b_only_autograd",
    )
    diagnostics = {
        name: comparisons.pop(name)
        for name in tuple(comparisons)
        if name.startswith(diagnostic_prefixes)
    }
    exact = all(item["exact"] for item in comparisons.values())
    result = {
        "schema": "tt-finetune-scalable-full-mlp-autograd-v1",
        "status": "accepted" if exact else "mismatch",
        "geometry": {
            "tokens": m,
            "hidden": h,
            "intermediate": i,
            "logical_rank": args.rank,
            "physical_rank": physical_rank,
            "scale": args.scale,
            "compiled_wrapper": args.compile_wrapper,
            "input_dump": (
                str(args.input_dump) if args.input_dump is not None else None
            ),
            "reference_3d": args.reference_3d,
            "compiled_reference": args.compile_reference,
            "native_pad_rank": args.native_pad_rank,
        },
        "comparisons": comparisons,
        "diagnostics": diagnostics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if exact else 2


if __name__ == "__main__":
    raise SystemExit(main())

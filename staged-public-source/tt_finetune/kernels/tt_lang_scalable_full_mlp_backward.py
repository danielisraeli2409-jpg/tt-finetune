"""Geometry-parametric one-call SwiGLU LoRA MLP backward owner.

This owner is the scalable counterpart of the hand-composed resident MLP
program.  It preserves the accepted TTNN numerical schedule for every matrix
product while keeping all activation and projection handoffs inside one
artifact-v4 custom call.  Large private tensors use compiler-owned clone
storage; they are never PJRT values and can later be promoted to bounded L1
streams without changing the public or numerical ABI.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
ttl = None
tt_lang_operation = None


def _compute_config() -> dict[str, object]:
    return {
        "math_fidelity": "HiFi4",
        "fp32_dest_acc_en": True,
    }


@lru_cache(maxsize=32)
def build_tt_lang_scalable_full_mlp_backward(
    *,
    tokens: int,
    hidden_features: int,
    intermediate_features: int,
    logical_rank: int,
    physical_rank: int,
    down_scale: float,
    gate_up_scale: float,
) -> Callable:
    """Build the exact geometry-driven complete MLP backward call."""

    dimensions = (
        tokens, hidden_features, intermediate_features, physical_rank,
    )
    if any(value <= 0 or value % 32 for value in dimensions):
        raise ValueError("scalable full MLP dimensions must be positive /32")
    if not 1 <= logical_rank <= physical_rank:
        raise ValueError("logical rank must fit physical rank")

    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        try:
            import ttl as ttl_module
            from tt_torch.tt_lang import tt_lang_operation as decorator
        except ImportError as exc:  # pragma: no cover - runtime-only
            raise RuntimeError("scalable full MLP owner requires TT-XLA") from exc
        ttl, tt_lang_operation = ttl_module, decorator

    @ttl.operation(grid="full")
    def _probe(
        t00, t01, t02, t03, t04, t05, t06, t07, t08, t09,
        t10, t11, t12, t13, t14, t15, t16,
        t17, t18, t19, t20, t21, t22, t23,
    ):
        source = ttl.make_dataflow_buffer_like(t00, shape=(1, 1), block_count=1)
        target = ttl.make_dataflow_buffer_like(t17, shape=(1, 1), block_count=1)

        @ttl.datamovement()
        def read():
            with source.reserve() as tile:
                transaction = ttl.copy(t00[0:1, 0:1], tile)
                transaction.wait()

        @ttl.compute()
        def compute():
            with source.wait() as tile:
                with target.reserve() as output:
                    output.store(tile)

        @ttl.datamovement()
        def write():
            with target.wait() as tile:
                transaction = ttl.copy(tile, t17[0:1, 0:1])
                transaction.wait()

    down_scale_value = float(
        torch.tensor(down_scale, dtype=torch.bfloat16).float().item()
    )
    gate_up_scale_value = float(
        torch.tensor(gate_up_scale, dtype=torch.bfloat16).float().item()
    )
    variant = (
        f"m{tokens}.h{hidden_features}.i{intermediate_features}."
        f"r{physical_rank}.logical{logical_rank}."
        f"ds{down_scale_value:.9g}.gs{gate_up_scale_value:.9g}."
        "v20-forward-rank-checkpoints"
    )

    @tt_lang_operation(
        operation_id=f"tt_finetune.scalable_full_mlp_backward.{variant}",
        arg_roles=("in",) * 17 + ("out",) * 7,
        version_tag=f"scalable-full-mlp-backward-{variant}",
    )
    def operation(
        t00, t01, t02, t03, t04, t05, t06, t07, t08, t09,
        t10, t11, t12, t13, t14, t15, t16,
        t17, t18, t19, t20, t21, t22, t23,
    ):
        tensors = (
            t00, t01, t02, t03, t04, t05, t06, t07, t08, t09,
            t10, t11, t12, t13, t14, t15, t16,
            t17, t18, t19, t20, t21, t22, t23,
        )
        internal_specs: list[dict[str, object]] = []

        def allocate(
            shape: list[int], *, memory: str = "clone",
            data_format: str = "BFloat16",
        ) -> int:
            tensor_id = 24 + len(internal_specs)
            internal_specs.append({
                "source_operand": 0,
                "memory": memory,
                "shape": shape,
                "data_format": data_format,
                "layout": "tile",
            })
            return tensor_id

        def matmul(
            operands: list[int], *, transpose_a: bool = False,
            transpose_b: bool = False,
        ) -> dict[str, object]:
            child = {
                "operation": "ttnn.matmul",
                "operand_indices": operands,
                "transpose_a": transpose_a,
                "transpose_b": transpose_b,
                "reference_dram_schedule": True,
            }
            child["compute_config"] = _compute_config()
            return child

        def full(output: int, value: float) -> dict[str, object]:
            return {
                "operation": "ttnn.full",
                "operand_indices": [output],
                "fill_value": value,
            }

        def multiply(left: int, right: int, output: int) -> dict[str, object]:
            return {
                "operation": "ttnn.multiply",
                "operand_indices": [left, right, output],
            }

        def add(left: int, right: int, output: int) -> dict[str, object]:
            return {
                "operation": "ttnn.add",
                "operand_indices": [left, right, output],
            }

        def subtract(left: int, right: int, output: int) -> dict[str, object]:
            return {
                "operation": "ttnn.subtract",
                "operand_indices": [left, right, output],
            }

        def typecast(source: int, output: int) -> dict[str, object]:
            return {
                "operation": "ttnn.typecast",
                "operand_indices": [source, output],
            }

        def unary(operation: str, source: int, output: int) -> dict[str, object]:
            return {
                "operation": operation,
                "operand_indices": [source, output],
            }

        def permute(
            source: int, output: int, permutation: list[int] | None = None,
        ) -> dict[str, object]:
            return {
                "operation": "ttnn.permute",
                "operand_indices": [source, output],
                "permutation": permutation or [1, 0],
            }

        product_value = allocate([tokens, intermediate_features])
        down_scale_tensor = allocate([1, 1])
        down_scaled_dy = allocate([tokens, hidden_features])
        down_dh = allocate([tokens, logical_rank])
        down_raw_db = allocate([logical_rank, hidden_features])
        down_raw_da = allocate([intermediate_features, logical_rank])
        down_base_dx = allocate([tokens, intermediate_features])
        down_lora_dx = allocate([tokens, intermediate_features])
        product_gradient = allocate([tokens, intermediate_features])
        gate_gradient = allocate([tokens, intermediate_features])
        up_gradient = allocate([tokens, intermediate_features])

        # Reproduce the compiled whole-graph SwiGLU backward as ordinary TTNN
        # children inside this single public owner.  These values are private
        # compiler-owned tensors, so the exact framework arithmetic schedule
        # is retained without exposing a PJRT/DRAM boundary.
        silu_bf16 = allocate([tokens, intermediate_features])
        pregradient_bf16 = allocate([tokens, intermediate_features])
        gate_f32 = allocate(
            [tokens, intermediate_features], data_format="Float32"
        )
        sigmoid_f32 = allocate(
            [tokens, intermediate_features], data_format="Float32"
        )
        silu_f32 = allocate(
            [tokens, intermediate_features], data_format="Float32"
        )
        pregradient_f32 = allocate(
            [tokens, intermediate_features], data_format="Float32"
        )
        term1_f32 = allocate(
            [tokens, intermediate_features], data_format="Float32"
        )
        term2a_f32 = allocate(
            [tokens, intermediate_features], data_format="Float32"
        )
        one_f32 = allocate([1, 1], data_format="Float32")
        one_minus_f32 = allocate(
            [tokens, intermediate_features], data_format="Float32"
        )
        term2b_f32 = allocate(
            [tokens, intermediate_features], data_format="Float32"
        )
        term2c_f32 = allocate(
            [tokens, intermediate_features], data_format="Float32"
        )
        sum_f32 = allocate(
            [tokens, intermediate_features], data_format="Float32"
        )

        children: list[dict[str, object]] = [
            # AOTAutograd saves the ordinary TTNN product checkpoint produced
            # by convert -> sigmoid -> multiply -> BF16 pack -> multiply.  A
            # fused TT-Lang SwiGLU is exact at the public MLP output but can
            # differ by one BF16 ULP at this private checkpoint.  Reproduce
            # the actual saved-value schedule before the down LoRA reduction.
            typecast(1, gate_f32),
            unary("ttnn.sigmoid", gate_f32, sigmoid_f32),
            multiply(gate_f32, sigmoid_f32, silu_f32),
            typecast(silu_f32, silu_bf16),
            multiply(silu_bf16, 2, product_value),
            full(down_scale_tensor, down_scale_value),
            multiply(3, down_scale_tensor, down_scaled_dy),
            # The safe compiled backward consumes an autograd-saved rank
            # activation whose device value follows the backward graph's
            # ordinary TTNN matmul schedule.  The separately published
            # forward value is bitwise equal at the public boundary but is not
            # the same saved autograd value for this long-K reduction.  Rebuild
            # that private value under the exact safe schedule, then preserve
            # StableHLO's H^T @ dY reduction and final transpose.
            matmul(
                [14, down_scaled_dy, down_raw_db],
                transpose_a=True,
            ),
            permute(down_raw_db, 23),
            matmul([down_scaled_dy, 6, down_dh]),
            matmul([product_value, down_dh, down_raw_da], transpose_a=True),
            matmul([3, 4, down_base_dx]),
            matmul([down_dh, 5, down_lora_dx]),
            add(down_base_dx, down_lora_dx, product_gradient),
            permute(down_raw_da, 22),
            multiply(product_gradient, 2, pregradient_bf16),
            typecast(1, gate_f32),
            unary("ttnn.sigmoid", gate_f32, sigmoid_f32),
            multiply(gate_f32, sigmoid_f32, silu_f32),
            typecast(silu_f32, silu_bf16),
            multiply(product_gradient, silu_bf16, up_gradient),
            typecast(pregradient_bf16, pregradient_f32),
            multiply(pregradient_f32, sigmoid_f32, term1_f32),
            multiply(pregradient_f32, gate_f32, term2a_f32),
            full(one_f32, 1.0),
            subtract(one_f32, sigmoid_f32, one_minus_f32),
            multiply(term2a_f32, one_minus_f32, term2b_f32),
            multiply(term2b_f32, sigmoid_f32, term2c_f32),
            add(term1_f32, term2c_f32, sum_f32),
            typecast(sum_f32, gate_gradient),
        ]

        def append_projection(
            *, gradient: int, hidden_checkpoint: int, weight: int,
            lora_a: int, lora_b: int,
            a_output: int, b_output: int,
        ) -> tuple[int, int]:
            hidden_t = allocate([logical_rank, tokens])
            scale_tensor = allocate([1, 1])
            scaled_dy = allocate([tokens, intermediate_features])
            dh = allocate([tokens, logical_rank])
            raw_db = allocate([logical_rank, intermediate_features])
            raw_da = allocate([hidden_features, logical_rank])
            base_dx = allocate([tokens, hidden_features])
            lora_dx = allocate([tokens, hidden_features])
            children.extend((
                full(scale_tensor, gate_up_scale_value),
                multiply(gradient, scale_tensor, scaled_dy),
                permute(hidden_checkpoint, hidden_t),
                matmul([hidden_t, scaled_dy, raw_db]),
                permute(raw_db, b_output),
                matmul([scaled_dy, lora_b, dh]),
                matmul([0, dh, raw_da], transpose_a=True),
                matmul([gradient, weight, base_dx]),
                matmul([dh, lora_a, lora_dx]),
                permute(raw_da, a_output),
            ))
            return base_dx, lora_dx

        gate_base, gate_lora = append_projection(
            gradient=gate_gradient, hidden_checkpoint=15,
            weight=7, lora_a=8, lora_b=9,
            a_output=18, b_output=19,
        )
        up_base, up_lora = append_projection(
            gradient=up_gradient, hidden_checkpoint=16,
            weight=10, lora_a=11, lora_b=12,
            a_output=20, b_output=21,
        )
        up_total = allocate([tokens, hidden_features])
        with_gate_base = allocate([tokens, hidden_features])
        children.extend((
            add(up_base, up_lora, up_total),
            add(up_total, gate_base, with_gate_base),
            add(with_gate_base, gate_lora, 17),
        ))

        _clear_ttl_compile_wrapper_cache(_probe)
        result = _probe(*tensors)
        closure = _probe.__closure__ or ()
        for name, cell in zip(_probe.__code__.co_freevars, closure):
            if name != "cache" or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                compiled.program_sequence = children
                compiled.internal_tensors = internal_specs
            break
        return result

    operation.artifact_format = 4
    operation.public_custom_calls = 1
    operation.physical_programs = 53
    operation.compiler_owned_tensors = 42
    operation.intermediate_pjrt_outputs = 0
    operation.safe_default = False
    operation.experimental_backend = "scalable_full_mlp_backward_v1"
    # These DPS buffers are the actual autograd results.  When this owner is
    # captured as part of the complete model AOTAutograd graph, returning the
    # seed aliases lets functionalization treat an earlier seed value as the
    # result (or reuse the storage across another layer invocation).  Publish
    # functional results, just as the matching forward owner does, so every
    # layer receives the values written by its custom call.
    operation.return_functional_outputs = True
    operation._ttl_program = _probe
    return operation


__all__ = ["build_tt_lang_scalable_full_mlp_backward"]

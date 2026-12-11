"""Geometry-parametric one-call SwiGLU LoRA MLP forward owner."""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_program_composition import (
    bind_serialized_child,
    compile_serialized_child,
    make_serialized_strided_page_copy_bitwise,
    serialized_child_tensor_ids,
)
from .model_workloads import EXACT_BASE_K_PHASES
from .tt_lang_frozen_linear_lora import (
    build_tt_lang_frozen_linear_lora_forward_prototype,
)
from .tt_lang_owner_aligned_copy import build_tt_lang_owner_aligned_copy
from .tt_lang_swiglu import build_tt_lang_swiglu_forward


ttl = None
tt_lang_operation = None


def _remap_all(program: dict, mapping: dict[int, int]) -> dict:
    used = serialized_child_tensor_ids(program)
    return bind_serialized_child(
        program, {tensor: mapping[tensor] for tensor in used}
    )


def _compute_config() -> dict[str, object]:
    return {
        "math_fidelity": "HiFi4",
        "math_approx_mode": False,
        "fp32_dest_acc_en": True,
    }


def scalable_full_mlp_support_error(
    *,
    tokens: int,
    hidden_features: int,
    intermediate_features: int,
    logical_rank: int,
) -> str | None:
    physical_rank = ((logical_rank + 31) // 32) * 32
    dimensions = (
        tokens, hidden_features, intermediate_features, physical_rank,
    )
    if logical_rank <= 0:
        return "logical rank must be positive"
    if any(value <= 0 or value % 32 for value in dimensions):
        return "scalable full MLP dimensions must be positive /32"
    if physical_rank > 96:
        return "scalable full MLP supports at most three physical rank tiles"
    missing = [
        geometry
        for geometry in (
            (hidden_features, intermediate_features),
            (intermediate_features, hidden_features),
        )
        if geometry not in EXACT_BASE_K_PHASES
    ]
    if missing:
        return f"scalable full MLP lacks exact schedules for {missing}"
    return None


@lru_cache(maxsize=32)
def build_tt_lang_scalable_full_mlp_forward(
    *,
    tokens: int,
    hidden_features: int,
    intermediate_features: int,
    logical_rank: int,
    physical_rank: int,
    gate_up_scale: float,
    down_scale: float,
    debug_stage: str = "down",
) -> Callable:
    dimensions = (
        tokens, hidden_features, intermediate_features, physical_rank,
    )
    if any(value <= 0 or value % 32 for value in dimensions):
        raise ValueError("scalable full MLP dimensions must be positive /32")
    if not 1 <= logical_rank <= physical_rank:
        raise ValueError("logical rank must fit physical rank")
    if debug_stage not in {"gate_arena", "gate", "up", "product", "down"}:
        raise ValueError("invalid scalable full MLP forward debug stage")

    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        try:
            import ttl as ttl_module
            from tt_torch.tt_lang import tt_lang_operation as decorator
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("scalable full MLP forward requires TT-XLA") from exc
        ttl, tt_lang_operation = ttl_module, decorator

    gate_up_phase = EXACT_BASE_K_PHASES.get(
        (hidden_features, intermediate_features)
    )
    down_phase = EXACT_BASE_K_PHASES.get(
        (intermediate_features, hidden_features)
    )
    if gate_up_phase is None or down_phase is None:
        raise ValueError("scalable full MLP forward lacks an exact projection schedule")
    gate_up_projection = build_tt_lang_frozen_linear_lora_forward_prototype(
        scale=gate_up_scale,
        tokens=tokens,
        input_features=hidden_features,
        output_features=intermediate_features,
        physical_rank=physical_rank,
        n_tiles_per_block=1,
        base_k_tiles_per_phase=gate_up_phase,
        base_partial_fp32=True,
        math_approx_mode=False,
        exact_reduction=True,
    )
    product = build_tt_lang_swiglu_forward(
        tokens=tokens,
        intermediate_features=intermediate_features,
        diagnostic_stage="full_builtin",
    )
    gate_up_copy = build_tt_lang_owner_aligned_copy(
        rows=tokens, columns=intermediate_features,
    )

    @ttl.operation(grid="full")
    def _probe(
        t00, t01, t02, t03, t04, t05, t06,
        t07, t08, t09, t10, t11, t12, t13, t14, t15,
        t16, t17, t18, t19, t20,
    ):
        source = ttl.make_dataflow_buffer_like(t00, shape=(1, 1), block_count=1)
        target = ttl.make_dataflow_buffer_like(t16, shape=(1, 1), block_count=1)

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
                transaction = ttl.copy(tile, t16[0:1, 0:1])
                transaction.wait()

    gate_scale = float(
        torch.tensor(gate_up_scale, dtype=torch.bfloat16).float().item()
    )
    down_scale_value = float(
        torch.tensor(down_scale, dtype=torch.bfloat16).float().item()
    )
    variant = (
        f"m{tokens}.h{hidden_features}.i{intermediate_features}."
        f"r{physical_rank}.logical{logical_rank}."
        f"gs{gate_scale:.9g}.ds{down_scale_value:.9g}."
        f"stage{debug_stage}.v14-published-rank-checkpoints"
    )

    @tt_lang_operation(
        operation_id=f"tt_finetune.scalable_full_mlp_forward.{variant}",
        # t16 is the exact down-projection rank checkpoint. Publishing it lets
        # backward consume the very TTNN H produced during forward instead of
        # recomputing a long-K matmul with a different BF16 schedule.
        arg_roles=("in",) * 15 + ("out",) * 6,
        version_tag=f"scalable-full-mlp-forward-{variant}",
    )
    def operation(
        t00, t01, t02, t03, t04, t05, t06,
        t07, t08, t09, t10, t11, t12, t13, t14, t15,
        t16, t17, t18, t19, t20,
    ):
        tensors = (
            t00, t01, t02, t03, t04, t05, t06,
            t07, t08, t09, t10, t11, t12, t13, t14, t15,
            t16, t17, t18, t19, t20,
        )
        internal_specs: list[dict[str, object]] = []

        def allocate(shape: list[int], *, memory: str = "clone") -> int:
            tensor_id = 21 + len(internal_specs)
            internal_specs.append({
                "source_operand": 0,
                "memory": memory,
                "shape": shape,
                "data_format": "BFloat16",
                "layout": "tile",
            })
            return tensor_id

        def matmul(
            operands: list[int], *, transpose_a: bool = False,
            transpose_b: bool = False,
        ) -> dict[str, object]:
            return {
                "operation": "ttnn.matmul",
                "operand_indices": operands,
                "transpose_a": transpose_a,
                "transpose_b": transpose_b,
                "compute_config": _compute_config(),
                "reference_dram_schedule": True,
            }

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

        gate_arena = allocate([tokens, intermediate_features + physical_rank])
        up_arena = allocate([tokens, intermediate_features + physical_rank])
        gate = allocate([tokens, intermediate_features])
        up = allocate([tokens, intermediate_features])
        product_value = allocate([tokens, intermediate_features])
        down_base = allocate([tokens, hidden_features])
        down_delta = allocate([tokens, hidden_features])
        down_scale_tensor = allocate([1, 1])
        down_scaled_delta = allocate([tokens, hidden_features])

        gate_serialized = gate_up_projection._serialized_operation
        gate_child = compile_serialized_child(
            gate_serialized, (t00, t01, t12, t02, t03, t10)
        )
        up_child = compile_serialized_child(
            gate_serialized, (t00, t04, t13, t05, t06, t11)
        )
        gate_copy_child = make_serialized_strided_page_copy_bitwise(
            compile_serialized_child(gate_up_copy, (t10, t12)),
            rows_tiles=tokens // 32,
            section_column_tiles=intermediate_features // 32,
            source_row_tiles=(intermediate_features + physical_rank) // 32,
            source_section_offset=0,
        )
        up_copy_child = make_serialized_strided_page_copy_bitwise(
            compile_serialized_child(gate_up_copy, (t11, t13)),
            rows_tiles=tokens // 32,
            section_column_tiles=intermediate_features // 32,
            source_row_tiles=(intermediate_features + physical_rank) // 32,
            source_section_offset=0,
        )
        product_child = compile_serialized_child(product, (t12, t13, t14))
        mapped_gate = _remap_all(gate_child, {
                0: 0, 1: 1, 2: 12, 3: 2, 4: 3, 5: gate_arena,
            })
        mapped_up = _remap_all(up_child, {
                0: 0, 1: 4, 2: 13, 3: 5, 4: 6, 5: up_arena,
            })
        if debug_stage == "gate_arena":
            children = [
                _remap_all(gate_child, {
                    0: 0, 1: 1, 2: 12, 3: 2, 4: 3, 5: 15,
                }),
            ]
        elif debug_stage == "gate":
            children = [
                mapped_gate,
                _remap_all(gate_copy_child, {0: gate_arena, 1: 15}),
            ]
        elif debug_stage == "up":
            children = [
                mapped_up,
                _remap_all(up_copy_child, {0: up_arena, 1: 15}),
            ]
        else:
            prefix = [
                mapped_gate,
                _remap_all(gate_copy_child, {0: gate_arena, 1: gate}),
                mapped_up,
                _remap_all(up_copy_child, {0: up_arena, 1: up}),
            ]
            if debug_stage == "product":
                children = [
                    *prefix,
                    _remap_all(product_child, {0: gate, 1: up, 2: 15}),
                ]
            else:
                checkpoint_prefix = [
                    mapped_gate,
                    _remap_all(
                        gate_copy_child, {0: gate_arena, 1: gate}
                    ),
                    _remap_all(
                        gate_copy_child, {0: gate_arena, 1: 17}
                    ),
                    mapped_up,
                    _remap_all(up_copy_child, {0: up_arena, 1: up}),
                    _remap_all(up_copy_child, {0: up_arena, 1: 18}),
                    # Publish the exact forward rank checkpoints consumed by
                    # PEFT autograd.  Recomputing X@A in backward can select a
                    # different whole-graph reduction schedule even when the
                    # public projection output is bit-identical.
                    matmul([0, 2, 19], transpose_b=True),
                    matmul([0, 5, 20], transpose_b=True),
                ]
                children = [
                    *checkpoint_prefix,
                    _remap_all(
                        product_child, {0: gate, 1: up, 2: product_value}
                    ),
                    matmul([product_value, 7, down_base]),
                    matmul([product_value, 8, 16], transpose_b=True),
                    matmul([16, 9, down_delta], transpose_b=True),
                    full(down_scale_tensor, down_scale_value),
                    multiply(down_delta, down_scale_tensor, down_scaled_delta),
                    add(down_base, down_scaled_delta, 15),
                ]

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
    operation.physical_programs = {
        "gate_arena": 1, "gate": 2, "up": 2, "product": 5, "down": 15,
    }[debug_stage]
    operation.compiler_owned_tensors = 9
    operation.intermediate_pjrt_outputs = 0
    operation.safe_default = False
    operation.experimental_backend = "scalable_full_mlp_forward_v1"
    # Autograd saves the down-rank result across the forward/backward graph.
    # Functional custom-call results have compiler-owned lifetime; DPS seed
    # aliases can otherwise be returned unchanged when Dynamo captures the
    # surrounding custom Function.
    operation.return_functional_outputs = True
    operation._ttl_program = _probe
    return operation


__all__ = [
    "build_tt_lang_scalable_full_mlp_forward",
    "scalable_full_mlp_support_error",
]

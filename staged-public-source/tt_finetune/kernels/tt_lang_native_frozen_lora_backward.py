"""Shape-parametric TTNN LoRA projection backward behind one public call.

This is the scalable native geometry counterpart to the hand-written rank-32 exact
projection kernels.  It deliberately expresses the same frozen Linear + LoRA
backward graph as native TTNN children while the enclosing artifact owns all
intermediate tensors.  The implementation is rank-tile and token-count
parametric; qualification points are selected by callers, not by this file.

For ``Y = linear(X, W) + scale * linear(linear(X, A), B)`` it returns only
``dX``, ``dA`` and ``dB``.  ``H``, scaled ``dY``, ``dH`` and both dX branches
remain compiler-private L1 tensors.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_program_composition import compiled_ttl_program


TILE_SIZE = 32
ttl = None
tt_lang_operation = None


def _compute_config() -> dict[str, object]:
    return {
        "math_fidelity": "HiFi4",
        "fp32_dest_acc_en": True,
    }


def _mcast_2d_config(
    *,
    out_subblock_h: int,
    out_block_h: int,
    per_core_m: int,
    out_subblock_w: int = 1,
    out_block_w: int = 1,
    per_core_n: int = 1,
) -> dict[str, object]:
    """Canonical all-DRAM TTNN schedule, retained for an L1 destination."""

    return {
        "family": "2d",
        "grid": [11, 10],
        "in0_block_w": 1,
        "out_subblock_h": out_subblock_h,
        "out_subblock_w": out_subblock_w,
        "out_block_h": out_block_h,
        "out_block_w": out_block_w,
        "per_core_m": per_core_m,
        "per_core_n": per_core_n,
        "transpose_mcast": False,
        "fuse_batch": False,
    }


def _db_mcast_1d_config(*, rank_tiles: int) -> dict[str, object]:
    """Canonical dB raw-gradient schedule for R rank tiles."""

    return {
        "family": "1d",
        "grid": [11, 10],
        "in0_block_w": 2,
        "out_subblock_h": rank_tiles,
        "out_subblock_w": 1,
        "out_block_h": rank_tiles,
        "out_block_w": 1,
        "per_core_m": rank_tiles,
        "per_core_n": 1,
        "mcast_in0": True,
        "gather_in0": False,
        "untilize_out": False,
        "fuse_batch": False,
    }


def _da_program_config(*, rank_tiles: int) -> dict[str, object]:
    """Canonical dA schedule selected from the physical rank tile count."""

    if rank_tiles <= 2:
        return {
            "family": "1d",
            "grid": [11, 10],
            "in0_block_w": 2,
            "out_subblock_h": 1,
            "out_subblock_w": rank_tiles,
            "out_block_h": 1,
            "out_block_w": rank_tiles,
            "per_core_m": 1,
            "per_core_n": rank_tiles,
            "mcast_in0": False,
            "gather_in0": False,
            "untilize_out": False,
            "fuse_batch": False,
        }
    return _mcast_2d_config(
        out_subblock_h=2, out_block_h=2, per_core_m=2
    )


def _rank_projection_config(*, rank_tiles: int) -> dict[str, object]:
    if rank_tiles == 1:
        return {
            "family": "1d",
            "grid": [11, 10],
            "in0_block_w": 2,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 1,
            "per_core_m": 1,
            "per_core_n": 1,
            "mcast_in0": False,
            "gather_in0": False,
            "untilize_out": False,
            "fuse_batch": False,
        }
    return _mcast_2d_config(
        out_subblock_h=1, out_block_h=1, per_core_m=1
    )


@lru_cache(maxsize=64, typed=True)
def build_tt_lang_native_frozen_lora_backward(
    *,
    scale: float,
    tokens: int,
    input_features: int,
    output_features: int,
    physical_rank: int,
    logical_rank: int | None = None,
    private_memory: str = "l1",
    include_base_gradient: bool = True,
    use_saved_rank: bool = False,
    accumulate_input_gradient: bool = False,
    adapter_gradient_first: bool = False,
    input_gradient_reference_columns: int | None = None,
    rank_gradient_reference_columns: int | None = None,
    canonical_unit_scale: bool = False,
) -> Callable:
    """Build one three-output native frozen-Linear + LoRA backward owner."""

    dimensions = (tokens, input_features, output_features, physical_rank)
    if any(value <= 0 or value % TILE_SIZE for value in dimensions):
        raise ValueError(
            "native frozen-LoRA backward dimensions must be positive /32"
        )
    logical = physical_rank if logical_rank is None else int(logical_rank)
    if not 1 <= logical <= physical_rank:
        raise ValueError("logical rank must fit the physical rank")
    if private_memory not in {"l1", "clone"}:
        raise ValueError("private memory must be 'l1' or 'clone'")
    if use_saved_rank and not include_base_gradient:
        raise ValueError("the LoRA-only owner already consumes saved rank state")
    if accumulate_input_gradient and not (use_saved_rank and include_base_gradient):
        raise ValueError("input gradient accumulation requires the saved full projection owner")
    if type(adapter_gradient_first) is not bool or (adapter_gradient_first and not (
            use_saved_rank and include_base_gradient)):
        raise ValueError("adapter-first arrival requires an explicit Boolean and the saved full projection owner")
    base_gradient_plan = None
    if input_gradient_reference_columns is not None:
        if (type(input_gradient_reference_columns) is not int
                or input_gradient_reference_columns < input_features
                or input_gradient_reference_columns % TILE_SIZE
                or not include_base_gradient):
            raise ValueError("input-gradient reference columns require a tiled full-owner width")
        # A caller may own one member of a compiled shared-output-gradient
        # group. Only the frozen dX reduction uses that original group width;
        # dA/dB, logical rank, BF16 arrivals and physical output shape do not.
        from .tt_lang_dense_rectangular_matmul import DenseRectangularMatmulPlan
        base_gradient_plan = DenseRectangularMatmulPlan(tokens, output_features,
            input_features, tokens, input_gradient_reference_columns)
    rank_gradient_plan = None
    if rank_gradient_reference_columns is not None:
        if (type(rank_gradient_reference_columns) is not int
                or rank_gradient_reference_columns < physical_rank
                or rank_gradient_reference_columns % TILE_SIZE
                or rank_gradient_reference_columns > 262144
                or not (include_base_gradient and use_saved_rank)
                or float(torch.tensor(scale, dtype=torch.bfloat16)) != 1.0):
            raise ValueError("rank-gradient reference columns require a saved unity-scale full-owner group")
        from .tt_lang_dense_rectangular_matmul import DenseRectangularMatmulPlan
        # Plan physical output tiles without exposing them as logical rank.
        # The internal dH tensor below remains [tokens, logical], including
        # when logical R73 occupies three physical tiles. Only the explicit
        # shared-output-gradient caller selects this reduction context.
        rank_gradient_plan = DenseRectangularMatmulPlan(tokens, output_features,
            physical_rank, tokens, rank_gradient_reference_columns)

    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        try:
            import ttl as ttl_module
            from tt_torch.tt_lang import tt_lang_operation as decorator
        except ImportError as exc:  # pragma: no cover - runtime-only path
            raise RuntimeError(
                "native frozen-LoRA backward requires TT-XLA"
            ) from exc
        ttl, tt_lang_operation = ttl_module, decorator

    @ttl.operation(grid="full")
    def _probe(
        inputs,
        output_gradient,
        weight,
        lora_a,
        lora_b,
        input_gradient_output,
        lora_a_gradient_output,
        lora_b_gradient_output,
    ):
        source = ttl.make_dataflow_buffer_like(
            inputs, shape=(1, 1), block_count=1
        )
        target = ttl.make_dataflow_buffer_like(
            input_gradient_output, shape=(1, 1), block_count=1
        )

        @ttl.datamovement()
        def read():
            with source.reserve() as tile:
                tx = ttl.copy(inputs[0:1, 0:1], tile)
                tx.wait()

        @ttl.compute()
        def compute():
            with source.wait() as tile:
                with target.reserve() as result:
                    result.store(tile)

        @ttl.datamovement()
        def write():
            with target.wait() as tile:
                tx = ttl.copy(tile, input_gradient_output[0:1, 0:1])
                tx.wait()

    scale_value = float(
        torch.tensor(scale, dtype=torch.bfloat16).float().item()
    )
    if type(canonical_unit_scale) is not bool or (canonical_unit_scale and not (
            include_base_gradient and use_saved_rank and scale_value == 1.0)):
        raise ValueError("The canonical gradient alias requires the saved BF16 unit-scale contract")
    variant = (
        f"m{tokens}.k{input_features}.n{output_features}."
        f"r{physical_rank}.logical{logical}.s{scale_value:.9g}."
        f"mem{private_memory}.base{int(include_base_gradient)}.v9"
    )
    if use_saved_rank:
        variant += ".saved-rank-v1"
    if accumulate_input_gradient:
        variant += ".ordered-accumulate-v1"
    if adapter_gradient_first:
        # Separate identity; NEVER change the established base-first default.
        variant += ".adapter-first-v1"
    if base_gradient_plan is not None:
        variant += f".shared-dx-n{input_gradient_reference_columns}-v1"
    if rank_gradient_plan is not None:
        variant += f".shared-dh-n{rank_gradient_reference_columns}-v1"
    if canonical_unit_scale:
        variant += ".source-unit-scale-alias-v1"

    @ttl.operation(grid="full")
    def _probe_saved(inputs, output_gradient, weight, lora_a, lora_b,
                     rank_hidden, input_gradient_output,
                     lora_a_gradient_output, lora_b_gradient_output):
        source = ttl.make_dataflow_buffer_like(inputs, shape=(1, 1), block_count=1)
        target = ttl.make_dataflow_buffer_like(input_gradient_output, shape=(1, 1), block_count=1)

        @ttl.datamovement()
        def read():
            with source.reserve() as tile:
                tx = ttl.copy(inputs[0:1, 0:1], tile)
                tx.wait()

        @ttl.compute()
        def compute():
            with source.wait() as tile:
                with target.reserve() as result:
                    result.store(tile)

        @ttl.datamovement()
        def write():
            with target.wait() as tile:
                tx = ttl.copy(tile, input_gradient_output[0:1, 0:1])
                tx.wait()

    @ttl.operation(grid="full")
    def _probe_accumulated(inputs, output_gradient, weight, lora_a, lora_b,
                           rank_hidden, accumulated_input_gradient, input_gradient_output,
                           lora_a_gradient_output, lora_b_gradient_output):
        source = ttl.make_dataflow_buffer_like(inputs, shape=(1, 1), block_count=1)
        target = ttl.make_dataflow_buffer_like(input_gradient_output, shape=(1, 1), block_count=1)

        @ttl.datamovement()
        def read():
            with source.reserve() as tile:
                tx = ttl.copy(inputs[0:1, 0:1], tile)
                tx.wait()

        @ttl.compute()
        def compute():
            with source.wait() as tile:
                with target.reserve() as result:
                    result.store(tile)

        @ttl.datamovement()
        def write():
            with target.wait() as tile:
                tx = ttl.copy(tile, input_gradient_output[0:1, 0:1])
                tx.wait()

    probe = _probe_accumulated if accumulate_input_gradient else (_probe_saved if use_saved_rank else _probe)

    def implementation(*tensors):
        if use_saved_rank and tuple(tensors[5].shape) != (tokens, logical):
            raise ValueError("saved rank activation must expose the logical token/rank shape")
        if accumulate_input_gradient and tuple(tensors[6].shape) != (tokens, input_features):
            raise ValueError("accumulated input gradient must match the projection input shape")
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(*tensors)
        compiled = compiled_ttl_program(probe)
        compute = _compute_config()
        def exact_matmul(
            operands: list[int], *, transpose_a: bool = False,
            transpose_b: bool = False,
        ) -> dict[str, object]:
            if base_gradient_plan is not None and operands == [1, 2, 12]:
                return {**base_gradient_plan.descriptor(), "operand_indices": operands}
            if rank_gradient_plan is not None and operands == [10, 4, 11]:
                return {**rank_gradient_plan.descriptor(), "operand_indices": operands}
            # Internal results stay in L1, but the runtime derives the
            # numerical program from the canonical all-DRAM contract.  This
            # keeps reduction order parametric in M/K/N/R rather than
            # hard-coding qualification shapes in this planner.
            return {
                "operation": "ttnn.matmul",
                "operand_indices": operands,
                "transpose_a": transpose_a,
                "transpose_b": transpose_b,
                "compute_config": compute,
                "reference_dram_schedule": True,
            }
        # Public tensor IDs 0..7.  The full projection owner uses private IDs
        # 8..15; the LoRA-branch owner uses 8..13.
        #
        # Keep the reference operation order and output orientation.  Scaling
        # dY is an observable BF16 boundary; dA/dB deliberately compute the
        # canonical raw matrices and then use TTNN's physical permute.
        if include_base_gradient:
            compiled.program_sequence = [
                exact_matmul([0, 3, 8], transpose_b=True),
                {
                    "operation": "ttnn.full",
                    "operand_indices": [9],
                    "fill_value": scale_value,
                },
                {
                    "operation": "ttnn.multiply",
                    "operand_indices": [1, 9, 10],
                },
                exact_matmul([8, 10, 14], transpose_a=True),
                {
                    "operation": "ttnn.permute",
                    "operand_indices": [14, 7],
                    "permutation": [1, 0],
                },
                exact_matmul([10, 4, 11]),
                exact_matmul([0, 11, 15], transpose_a=True),
                exact_matmul([1, 2, 12]),
                exact_matmul([11, 3, 13]),
                {"operation": "ttnn.add", "operand_indices": [12, 13, 5]},
                {
                    "operation": "ttnn.permute",
                    "operand_indices": [15, 6],
                    "permutation": [1, 0],
                },
            ]
        else:
            # Keep the base Linear outside the opaque autograd boundary.  Its
            # dX and the LoRA dX then meet at the same outer AddBackward node
            # as ordinary PEFT, preserving cross-projection accumulation
            # order while this one call owns every LoRA-branch intermediate.
            # Operand 2 is the forward-saved rank-space activation in this
            # variant (the full owner uses it as the frozen base weight).
            compiled.program_sequence = [
                {
                    "operation": "ttnn.full",
                    "operand_indices": [8],
                    "fill_value": scale_value,
                },
                {
                    "operation": "ttnn.multiply",
                    "operand_indices": [1, 8, 9],
                },
                exact_matmul([2, 9, 11], transpose_a=True),
                {
                    "operation": "ttnn.permute",
                    "operand_indices": [11, 7],
                    "permutation": [1, 0],
                },
                exact_matmul([9, 4, 10]),
                exact_matmul([0, 10, 12], transpose_a=True),
                {
                    "operation": "ttnn.permute",
                    "operand_indices": [12, 6],
                    "permutation": [1, 0],
                },
                exact_matmul([10, 3, 5]),
            ]
        # Preserve the logical rank in every observable reduction.  TTNN's
        # tiled layout still rounds the backing storage to `physical_rank`,
        # but exposing that padding as a logical K dimension changes the dX
        # reduction tree for tail ranks (for example R73 -> R96) and is not
        # bit-exact with ordinary PEFT autograd.
        specs = (
            (
                [tokens, logical],
                [1, 1],
                [tokens, output_features],
                [tokens, logical],
                [tokens, input_features],
                [tokens, input_features],
                [logical, output_features],
                [input_features, logical],
            )
            if include_base_gradient
            else (
                [1, 1],
                [tokens, output_features],
                [tokens, logical],
                [logical, output_features],
                [input_features, logical],
            )
        )
        if use_saved_rank:
            # Insert saved H as public input 5, ahead of the three outputs.
            # Old private H (8) disappears, so private IDs 9..15 do not move.
            # No recomputation with a potentially different grouped K schedule.
            remap = {5: 6, 6: 7, 7: 8, 8: 5}
            compiled.program_sequence = [
                {**program, "operand_indices": [remap.get(i, i) for i in program["operand_indices"]]}
                for program in compiled.program_sequence[1:]
            ]
            specs = specs[1:]
        if adapter_gradient_first:
            # Only the final input-gradient arrival order changes. dH/dA/dB,
            # matmul reductions, saved rank and every buffer ID remain intact.
            # Selection requires caller-specific evidence; a CPU observation
            # alone does not authorize changing accepted compiled callers.
            compiled.program_sequence = [
                {**program, "operand_indices": [program["operand_indices"][1],
                    program["operand_indices"][0], program["operand_indices"][2]]}
                if program["operation"] == "ttnn.add" else program
                for program in compiled.program_sequence
            ]
        if accumulate_input_gradient:
            # Autograd accumulates each branch as it arrives, not the sum of
            # pre-grouped projection dX values. Keep both BF16 boundaries:
            # (previous dX + first branch) + second branch. Default remains
            # base then LoRA; adapter-first is a separately identified opt-in.
            # Inserting the previous dX
            # as input 6 moves all outputs/private tensors by one slot.
            programs = []
            for program in compiled.program_sequence:
                ids = [i+1 if i >= 6 else i for i in program["operand_indices"]]
                if program["operation"] == "ttnn.add":
                    programs.extend([
                        {"operation": "ttnn.add", "operand_indices": [6, ids[0], 17]},
                        {"operation": "ttnn.add", "operand_indices": [17, ids[1], ids[2]]},
                    ])
                else:
                    programs.append({**program, "operand_indices": ids})
            compiled.program_sequence = programs
            specs = (*specs, [tokens, input_features])
        if canonical_unit_scale:
            full, multiply, *remaining = compiled.program_sequence
            first_private = 9 + int(accumulate_input_gradient)
            literal, scaled = first_private, first_private + 1
            if (full["operation"] != "ttnn.full" or full["operand_indices"] != [literal]
                    or multiply["operation"] != "ttnn.multiply"
                    or multiply["operand_indices"] != [1, literal, scaled]):
                raise RuntimeError("The canonical unit-scale gradient layout changed")
            # The source compiler folds the BF16 unit scalar. Both adapter
            # GEMMs can borrow the original dY. Preserve their reduction
            # configurations and the existing order of the dX additions.
            def canonical_operand(index):
                if index == scaled:
                    return 1
                if index == literal:
                    raise RuntimeError("The unit scalar has an unexpected consumer")
                return index - 2 if index > scaled else index

            compiled.program_sequence = [
                {**program, "operand_indices": [canonical_operand(index)
                    for index in program["operand_indices"]]}
                for program in remaining
            ]
            specs = specs[2:]
        compiled.internal_tensors = [
            {
                "source_operand": 0,
                "memory": private_memory,
                "shape": shape,
                "data_format": "BFloat16",
                "layout": "tile",
            }
            for shape in specs
        ]
        return result

    # The installed TT-Lang decorator requires a static positional arity.
    if accumulate_input_gradient:
        def entry(inputs, output_gradient, weight, lora_a, lora_b, rank_hidden,
                  accumulated_input_gradient, input_gradient_output,
                  lora_a_gradient_output, lora_b_gradient_output):
            return implementation(inputs, output_gradient, weight, lora_a, lora_b, rank_hidden,
                                  accumulated_input_gradient, input_gradient_output,
                                  lora_a_gradient_output, lora_b_gradient_output)
    elif use_saved_rank:
        def entry(inputs, output_gradient, weight, lora_a, lora_b, rank_hidden,
                  input_gradient_output, lora_a_gradient_output, lora_b_gradient_output):
            return implementation(inputs, output_gradient, weight, lora_a, lora_b, rank_hidden,
                                  input_gradient_output, lora_a_gradient_output, lora_b_gradient_output)
    else:
        def entry(inputs, output_gradient, weight, lora_a, lora_b,
                  input_gradient_output, lora_a_gradient_output, lora_b_gradient_output):
            return implementation(inputs, output_gradient, weight, lora_a, lora_b,
                                  input_gradient_output, lora_a_gradient_output, lora_b_gradient_output)
    operation = tt_lang_operation(
        operation_id=f"tt_finetune.native_frozen_lora_backward.{variant}",
        arg_roles=("in",) * ((6 if use_saved_rank else 5)+int(accumulate_input_gradient)) + ("out",) * 3,
        version_tag=f"native-frozen-lora-backward-{variant}",
    )(entry)
    operation.artifact_format = 4
    operation.physical_programs = (11 if include_base_gradient else 8) - int(use_saved_rank) + int(accumulate_input_gradient)
    operation.public_custom_calls = 1
    operation.compiler_owned_tensors = (8 if include_base_gradient else 5) - int(use_saved_rank) + int(accumulate_input_gradient)
    if canonical_unit_scale:
        operation.physical_programs -= 2
        operation.compiler_owned_tensors -= 2
    operation.intermediate_dram_bytes = 0 if private_memory == "l1" else None
    operation.safe_default = False
    operation.experimental_backend = "native_frozen_lora_backward_ttnn_v7"
    operation._ttl_program = probe
    operation.uses_saved_rank = use_saved_rank
    operation.accumulates_input_gradient = accumulate_input_gradient
    operation.input_gradient_order = ("adapter", "base") if adapter_gradient_first else ("base", "adapter")
    operation.input_gradient_reference_columns = input_gradient_reference_columns
    return operation


__all__ = ["build_tt_lang_native_frozen_lora_backward"]

"""Canonical TTNN O-projection path nested in one artifact-v4 owner."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Callable

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_program_composition import compiled_ttl_program


ttl = None
tt_lang_operation = None


def _compute_config(*, math_approx_mode: bool) -> dict:
    return {
        "math_fidelity": "HiFi4",
        "math_approx_mode": bool(math_approx_mode),
        "fp32_dest_acc_en": True,
        "packer_l1_acc": False,
        "dst_full_sync_en": False,
    }


def _legal_subblock_width(block_width: int) -> int:
    """Largest divisor that fits Blackhole's four-tile subblock limit."""

    return max(
        width for width in range(1, min(4, block_width) + 1)
        if block_width % width == 0
    )


@lru_cache(maxsize=16)
def build_tt_lang_native_lora_o_path(
    *,
    tokens: int,
    hidden_features: int,
    logical_rank: int,
    scale: float,
    debug_stage: str = "full",
    memory_mode: str = "l1",
    frozen_weight_transposed: bool = False,
    rank_k_tiles_per_phase: int = 2,
    lora_active: bool = True,
    output_features: int | None = None,
    base_k_tiles_per_phase: int = 1,
    has_bias: bool = False,
    checkpoint_rank_k_tiles_per_phase: int | None = None,
    fused_bf16_epilogue: bool = False,
    epilogue_cb_ceiling: int | None = None,
) -> Callable:
    """Build exact ``base + scale * ((head @ A.T) @ B.T)``."""

    if type(fused_bf16_epilogue) is not bool:
        raise ValueError('fused BF16 epilogue selection requires an explicit boolean')
    if epilogue_cb_ceiling is not None and (type(epilogue_cb_ceiling) is not int or epilogue_cb_ceiling <= 0):
        raise ValueError('projection epilogue CB ceiling must be a positive byte count')
    if tokens <= 0 or tokens % 32:
        raise ValueError("tokens must be positive and tile aligned")
    if hidden_features <= 0 or hidden_features % 32:
        raise ValueError("hidden_features must be positive and tile aligned")
    geometry_schedule = output_features is not None
    output_features = hidden_features if output_features is None else output_features
    if output_features <= 0 or output_features % 32:
        raise ValueError("output_features must be positive and tile aligned")
    if geometry_schedule and memory_mode != "all_dram":
        raise ValueError("streamed projection requires all_dram intermediate destinations")
    if has_bias and not geometry_schedule:
        raise ValueError("biased projection requires the streamed geometry schedule")
    if base_k_tiles_per_phase <= 0 or (hidden_features//32) % base_k_tiles_per_phase:
        raise ValueError("base K phase must divide the input tile count")
    if type(logical_rank) is not int or logical_rank <= 0:
        raise ValueError("canonical O path requires a positive integer logical rank")
    if not geometry_schedule and logical_rank > 128:
        raise ValueError("fixed resident O path exceeds its represented L1 rank contract; use the geometry-driven DRAM owner")
    physical_rank = ((logical_rank + 31) // 32) * 32
    rank_tiles = physical_rank // 32
    if (
        rank_k_tiles_per_phase <= 0
        or (hidden_features // 32) % rank_k_tiles_per_phase
    ):
        raise ValueError("rank K phase must divide the hidden tile count")
    if debug_stage not in {"base", "delta", "scaled", "full"}:
        raise ValueError("debug_stage must be base, delta, scaled or full")
    if memory_mode not in {
        "l1", "all_dram", "base_dram", "delta_dram", "scaled_dram"
    }:
        raise ValueError(
            "memory_mode must be l1, all_dram, base_dram, delta_dram or "
            "scaled_dram"
        )
    if checkpoint_rank_k_tiles_per_phase is not None:
        if (type(checkpoint_rank_k_tiles_per_phase) is not int
                or checkpoint_rank_k_tiles_per_phase <= 0
                or (hidden_features // 32) % checkpoint_rank_k_tiles_per_phase
                or not geometry_schedule or memory_mode != 'all_dram'
                or debug_stage != 'full' or not lora_active):
            raise ValueError('rank checkpoint requires an active full DRAM projection and a represented K phase')
    checkpoint_rank_changed = (checkpoint_rank_k_tiles_per_phase is not None
        and checkpoint_rank_k_tiles_per_phase != rank_k_tiles_per_phase)

    global ttl, tt_lang_operation
    if ttl is None or tt_lang_operation is None:
        try:
            import ttl as ttl_module
            from tt_torch.tt_lang import tt_lang_operation as decorator
        except ImportError as exc:  # pragma: no cover - runtime-only path
            raise RuntimeError("native LoRA O path requires TT-XLA") from exc
        ttl, tt_lang_operation = ttl_module, decorator

    @ttl.operation(grid="full")
    def _probe(head, frozen_weight, lora_a, lora_b, output, rank_hidden):
        source = ttl.make_dataflow_buffer_like(
            head, shape=(1, 1), block_count=2
        )
        wide = ttl.make_dataflow_buffer_like(
            output, shape=(1, 1), block_count=1
        )
        narrow = ttl.make_dataflow_buffer_like(
            rank_hidden, shape=(1, 1), block_count=1
        )

        @ttl.datamovement()
        def read():
            with source.reserve() as tile:
                transaction = ttl.copy(head[0:1, 0:1], tile)
                transaction.wait()

        @ttl.compute()
        def compute():
            with source.wait() as tile:
                with wide.reserve() as result:
                    result.store(tile)
                with narrow.reserve() as result:
                    result.store(tile)

        @ttl.datamovement()
        def write():
            with wide.wait() as tile:
                transaction = ttl.copy(tile, output[0:1, 0:1])
                transaction.wait()
            with narrow.wait() as tile:
                transaction = ttl.copy(tile, rank_hidden[0:1, 0:1])
                transaction.wait()

    if has_bias:
        @ttl.operation(grid="full")
        def _biased_probe(head, frozen_weight, lora_a, lora_b, bias, output, rank_hidden):
            source = ttl.make_dataflow_buffer_like(head, shape=(1, 1), block_count=2)
            wide = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)
            narrow = ttl.make_dataflow_buffer_like(rank_hidden, shape=(1, 1), block_count=1)

            @ttl.datamovement()
            def read():
                with source.reserve() as tile:
                    transaction = ttl.copy(head[0:1, 0:1], tile)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with source.wait() as tile:
                    with wide.reserve() as result:
                        result.store(tile)
                    with narrow.reserve() as result:
                        result.store(tile)

            @ttl.datamovement()
            def write():
                with wide.wait() as tile:
                    transaction = ttl.copy(tile, output[0:1, 0:1])
                    transaction.wait()
                with narrow.wait() as tile:
                    transaction = ttl.copy(tile, rank_hidden[0:1, 0:1])
                    transaction.wait()
        _probe = _biased_probe

    if not lora_active and debug_stage not in {"base", "full"}:
        raise ValueError("inactive LoRA O projection supports base/full stages only")
    from .interleaved_matmul_contract import interleaved_matmul_k_phase
    reference_rank_k_override = bool(
        geometry_schedule and physical_rank > 32 and
        rank_k_tiles_per_phase != interleaved_matmul_k_phase(
            rows=tokens,reduction=hidden_features,columns=logical_rank))
    variant = (
        f"t{tokens}.h{hidden_features}.r{logical_rank}."
        f"s{float(scale):.9g}.{debug_stage}.{memory_mode}."
        f"wt{int(frozen_weight_transposed)}."
        f"rk{rank_k_tiles_per_phase}.rt{rank_tiles}."
        f"active{int(lora_active)}.v9"
    )
    if geometry_schedule:
        variant += f".n{output_features}.streamed-v1"
    if reference_rank_k_override:
        variant += ".grouped-rank-k-v1"
    if base_k_tiles_per_phase != 1:
        variant += f".basek{base_k_tiles_per_phase}"
    if has_bias:
        variant += ".bias-v5"
    if checkpoint_rank_changed:
        variant += f'.checkpoint-rank-k{checkpoint_rank_k_tiles_per_phase}-v1'

    # Public table: head, W, A, B, output, H.  Private L1 table:
    # base, delta, scalar, scaled-delta.  H is deliberately a public result in
    # this qualification owner; the attention owner will map it into its
    # private checkpoint arena.
    rank_program_config = {
        "grid": [11, 10],
        "in0_block_w": rank_k_tiles_per_phase,
        "out_subblock_h": 1,
        "out_subblock_w": 1,
        "out_block_h": 1,
        "out_block_w": 1,
        "per_core_m": 1,
        "per_core_n": 1,
        "fuse_batch": False,
    }
    if geometry_schedule:
        rank_program_config["per_core_m"] = math.ceil((tokens // 32) / 10)
        # Cover every physical rank column on the actual eleven-column grid.
        # R<=128 retains the exact old N1 schedule; wider output blocks keep
        # the four-tile destination subblock bound. No rank ceiling is used.
        rank_n_block = math.ceil(rank_tiles / 11)
        rank_program_config.update(per_core_n=rank_n_block, out_block_w=rank_n_block,
            out_subblock_w=_legal_subblock_width(rank_n_block))
    if logical_rank >= 32:
        # The rank-32 canonical graph selects the explicit 2-D family.  The
        # legacy rank-8/16 fingerprints were qualified through TTNN's older
        # mcast/gather spelling and must retain that exact schedule.
        rank_program_config.update({
            "family": "2d",
            "transpose_mcast": False,
        })
    else:
        rank_program_config.update({
            "mcast_in0": False,
            "gather_in0": False,
            "untilize_out": False,
        })
    rank_program = {
        "operation": "ttnn.matmul",
        "operand_indices": [0, 2, 5],
        "transpose_a": False,
        "transpose_b": True,
        "compute_config": _compute_config(math_approx_mode=True),
    }
    if physical_rank == 32 or reference_rank_k_override:
        # Retain the automatic wide-rank selector when its standalone K phase
        # matches the reference. Shared-LHS fusion can instead select a phase
        # from the combined output width (not this physical A matrix width).
        # Honor that caller-supplied phase explicitly, without changing scale,
        # adding concatenated weights, or selecting by checkpoint identity.
        rank_program["program_config"] = rank_program_config
    # Match the all-DRAM TTNN selector for both accepted production widths.
    # Blackhole has eleven worker columns, so the canonical 2-D schedule
    # widens each worker block just enough to cover the output N tiles:
    # SmolLM2 18 tiles -> 2, Qwen 28 tiles -> 3.
    base_n_block = math.ceil((output_features // 32) / 11)
    base_subblock_width = _legal_subblock_width(base_n_block)
    base_program = {
        "operation": "ttnn.matmul",
        "operand_indices": [
            0, 1, 4 if debug_stage == "base" or not lora_active else 6
        ],
        "transpose_a": False,
        "transpose_b": not frozen_weight_transposed,
        # Match TTNN's all-DRAM canonical schedule even though the full owner
        # keeps this result in L1.  Auto-selection sees the L1 destination and
        # otherwise switches to a 1-D reduction with different BF16 bits.
        "program_config": {
            "family": "2d",
            "grid": [11, 10],
            "in0_block_w": base_k_tiles_per_phase,
            "out_subblock_h": 1,
            "out_subblock_w": base_subblock_width,
            "out_block_h": 1,
            "out_block_w": base_n_block,
            "per_core_m": 1,
            "per_core_n": base_n_block,
            "fuse_batch": False,
            "transpose_mcast": False,
        },
        "compute_config": _compute_config(math_approx_mode=False),
    }
    if geometry_schedule:
        base_program["program_config"]["per_core_m"] = math.ceil((tokens // 32) / 10)
    delta_program = {
        "operation": "ttnn.matmul",
        "operand_indices": [
            5, 3, 4 if debug_stage == "delta" else 7
        ],
        "transpose_a": False,
        "transpose_b": True,
        "compute_config": _compute_config(math_approx_mode=False),
    }
    scale_program = {
        "operation": "ttnn.full",
        "operand_indices": [8],
        "fill_value": float(scale),
    }
    multiply_program = {
        "operation": "ttnn.multiply",
        "operand_indices": [7, 8, 4 if debug_stage == "scaled" else 9],
    }
    add_program = {
        "operation": "ttnn.add",
        "operand_indices": [6, 9, 4],
    }
    programs = [] if not lora_active else [rank_program]
    if not lora_active:
        programs.append(base_program)
    elif debug_stage == "base":
        programs.append(base_program)
    elif debug_stage == "delta":
        programs.append(delta_program)
    elif debug_stage == "scaled":
        programs.extend([delta_program, scale_program, multiply_program])
    else:
        programs.extend([
            base_program,
            delta_program,
            scale_program,
            multiply_program,
            add_program,
        ])

    if checkpoint_rank_changed:
        # Some original compiled checkpoints retain the reported Q/K/V output
        # but rematerialize A projections in a different common-LHS group.
        # Finish the ORIGINAL output first, then overwrite only its public
        # saved-rank destination. The sequential program owner guarantees that
        # delta consumed the forward rank before this last matmul reuses it.
        # No new buffer, changed forward value, scale, or reduction equation.
        checkpoint_config = dict(rank_program_config,
            in0_block_w=checkpoint_rank_k_tiles_per_phase)
        programs.append(dict(rank_program, program_config=checkpoint_config))

    if has_bias:
        # Insert bias before the two DPS outputs; shift outputs/private slots.
        # Reuse the proven linear descriptor so bias participates before the
        # base BF16 pack. A separate BF16 add here would change that contract.
        for program in programs:
            program["operand_indices"] = [i + 1 if i >= 4 else i
                                          for i in program["operand_indices"]]
        if base_program in programs:
            base_program.update(operation="ttnn.linear",
                operand_indices=[0, 1, 4, base_program["operand_indices"][-1]],
                bias_rank1=True,
                compute_config=_compute_config(math_approx_mode=True))
            # Keep the explicit K phase selected from the compiled group's
            # effective width. Automatic selection on this individual member
            # can choose a different reduction than the reference's combined
            # biased linear, despite identical logical arithmetic.

    epilogue_plan = None
    if (fused_bf16_epilogue and geometry_schedule and memory_mode == 'all_dram'
            and debug_stage == 'full' and lora_active):
        from .tt_lang_projection_epilogue import ProjectionEpiloguePlan, fuse_projection_epilogue_sequence
        try:
            epilogue_plan = ProjectionEpiloguePlan(tokens, output_features, float(scale))
        except ValueError:
            # An oversized optional L1 stage retains the qualified native
            # literal implementation; this never vetoes public R/B/S admission.
            epilogue_plan = None
        if (epilogue_plan is not None and epilogue_cb_ceiling is not None
                and epilogue_plan.cb_bytes > epilogue_cb_ceiling):
            epilogue_plan = None
        if epilogue_plan is not None:
            programs = fuse_projection_epilogue_sequence(programs, epilogue_plan, has_bias=has_bias)
    if fused_bf16_epilogue:
        variant += ('.bf16-epilogue-' + epilogue_plan.identity()[:16]
                    if epilogue_plan is not None else '.bf16-epilogue-literal-v1')

    def implementation(*tensors):
        if len(tensors) != (7 if has_bias else 6):
            raise ValueError("projection operands do not match its bias contract")
        if has_bias and tuple(tensors[4].shape) != (1, output_features):
            raise ValueError("projection bias must expose a logical [1, N] row")
        _clear_ttl_compile_wrapper_cache(_probe)
        result = _probe(*tensors)
        compiled = compiled_ttl_program(_probe)
        if epilogue_plan is not None and str(tensors[5 if has_bias else 4].dtype) != 'torch.bfloat16':
            raise ValueError('fused projection epilogue requires its declared BF16 DPS output')
        compiled.program_sequence = programs
        base_memory = (
            "clone" if memory_mode in {"all_dram", "base_dram"} else "l1"
        )
        delta_memory = (
            "clone" if memory_mode in {"all_dram", "delta_dram"} else "l1"
        )
        scaled_memory = (
            "clone" if memory_mode in {"all_dram", "scaled_dram"} else "l1"
        )
        output_operand = 5 if has_bias else 4
        compiled.internal_tensors = [
            {"source_operand": output_operand, "memory": base_memory},
            {"source_operand": output_operand, "memory": delta_memory},
            {
                "source_operand": output_operand,
                "memory": "l1",
                "shape": [1, 1],
            },
            {"source_operand": output_operand, "memory": scaled_memory},
        ]
        if epilogue_plan is not None:
            compiled.internal_tensors = compiled.internal_tensors[:2]
        return result

    # TT-Lang validates static positional arity and requires in* then out+.
    if has_bias:
        def entry(head, frozen_weight, lora_a, lora_b, bias, output, rank_hidden):
            return implementation(head, frozen_weight, lora_a, lora_b, bias, output, rank_hidden)
    else:
        def entry(head, frozen_weight, lora_a, lora_b, output, rank_hidden):
            return implementation(head, frozen_weight, lora_a, lora_b, output, rank_hidden)
    operation = tt_lang_operation(
        operation_id=f"tt_finetune.native_lora_o_path.{variant}",
        arg_roles=("in",) * (5 if has_bias else 4) + ("out", "out"),
        version_tag=f"native-lora-o-path-{variant}",
    )(entry)

    operation.artifact_format = 4
    operation.physical_programs = len(programs)
    operation.public_custom_calls = 1
    operation.compiler_owned_l1_tensors = 2 if epilogue_plan is not None else 4
    operation.projection_epilogue = ('generic_ttnn_bf16_fused_v1' if epilogue_plan is not None else 'literal_ttnn')
    operation.projection_epilogue_CB_bytes_per_core = (epilogue_plan.cb_bytes if epilogue_plan is not None else 0)
    operation.safe_default = False
    operation.experimental_backend = "native_lora_o_path_v1"
    operation.debug_stage = debug_stage
    operation.memory_mode = memory_mode
    operation.frozen_weight_transposed = bool(frozen_weight_transposed)
    operation.rank_k_tiles_per_phase = int(rank_k_tiles_per_phase)
    if checkpoint_rank_changed:
        operation.checkpoint_rank_k_tiles_per_phase = checkpoint_rank_k_tiles_per_phase
    operation.reference_rank_k_override = reference_rank_k_override
    operation.lora_active = bool(lora_active)
    operation.has_bias = bool(has_bias)
    operation.input_features = hidden_features
    operation.output_features = output_features
    operation.program_sequence = programs
    operation._ttl_program = _probe
    return operation


def build_tt_lang_native_lora_projection_forward(
    *, tokens: int, input_features: int, output_features: int,
    logical_rank: int, scale: float, rank_k_tiles_per_phase: int = 2,
    lora_active: bool = True, base_reduction_width: int | None = None,
    has_bias: bool = False,
) -> Callable:
    """Reuse the canonical native projection schedule for rectangular weights.

    All full-token intermediate tensors live in DRAM. Only bounded program
    tiles and the scalar live in L1; no full-sequence resident buffer is
    introduced. The legacy square O-owner schedule remains unchanged.
    Frozen weights are canonical [out,in], consumed with transpose-aware
    matmul rather than a physically materialized transpose.
    """
    from .model_workloads import EXACT_BASE_K_PHASES
    from .interleaved_matmul_contract import interleaved_matmul_k_phase
    geometry = (input_features,output_features)
    if geometry not in EXACT_BASE_K_PHASES:
        raise ValueError(f"native streamed projection lacks a qualified base reduction for {geometry}")
    return build_tt_lang_geometry_lora_projection_forward(
        tokens=tokens,input_features=input_features,output_features=output_features,
        logical_rank=logical_rank,scale=scale,rank_k_tiles_per_phase=rank_k_tiles_per_phase,
        lora_active=lora_active,base_reduction_width=base_reduction_width,has_bias=has_bias)


def build_tt_lang_geometry_lora_projection_forward(
    *, tokens: int, input_features: int, output_features: int,
    logical_rank: int, scale: float, rank_k_tiles_per_phase: int = 2,
    lora_active: bool = True, base_reduction_width: int | None = None,
    has_bias: bool = False, fused_bf16_epilogue: bool = False,
) -> Callable:
    """Experimental all-DRAM owner selected by actual projection geometry.

    Preserve the old qualified-shape wrapper above. This entry point does not
    claim historical acceptance for new dimensions. It owns the bundled TTNN
    interleaved reduction phase, including the caller's observed shared-LHS
    effective width, and delegates to the SAME program/operand ABI. Known
    dimensions therefore retain identical operation identities and arithmetic.
    Full-model resource and numerical qualification remain separate gates.
    """
    if type(fused_bf16_epilogue) is not bool:
        raise ValueError("fused BF16 epilogue selection must be boolean")
    from .interleaved_matmul_contract import interleaved_matmul_k_phase
    dimensions=(tokens,input_features,output_features)
    if any(isinstance(v,bool) or not isinstance(v,int) or v <= 0 or v%32 for v in dimensions):
        raise ValueError('geometry projection requires positive tiled tokens/features')
    if (isinstance(logical_rank,bool) or not isinstance(logical_rank,int) or logical_rank <= 0
            or isinstance(scale,bool) or not isinstance(scale,(int,float)) or not math.isfinite(scale) or scale <= 0
            or not isinstance(lora_active,bool) or not isinstance(has_bias,bool)):
        raise ValueError('geometry projection requires represented rank, finite positive scale and boolean roles')
    if (base_reduction_width is not None and (isinstance(base_reduction_width,bool)
            or not isinstance(base_reduction_width,int) or base_reduction_width < output_features)):
        raise ValueError('geometry projection effective base width cannot be smaller than its actual output')
    if (isinstance(rank_k_tiles_per_phase,bool) or not isinstance(rank_k_tiles_per_phase,int)
            or rank_k_tiles_per_phase <= 0 or (input_features//32)%rank_k_tiles_per_phase):
        raise ValueError('geometry projection rank K phase must divide actual input tiles')
    return build_tt_lang_native_lora_o_path(
        tokens=tokens, hidden_features=input_features,
        output_features=output_features, logical_rank=logical_rank, scale=scale,
        memory_mode="all_dram", frozen_weight_transposed=False,
        rank_k_tiles_per_phase=rank_k_tiles_per_phase, lora_active=lora_active,
        has_bias=has_bias,
        base_k_tiles_per_phase=interleaved_matmul_k_phase(
            rows=tokens,reduction=input_features,
            columns=output_features if base_reduction_width is None else base_reduction_width),
        # Keep the literal default operation/cache identity unchanged.
        **({"fused_bf16_epilogue": True} if fused_bf16_epilogue else {}),
    )


def build_replay_rank_child(forward, *, tokens, input_features, rank):
    """Reuse the complete projection's existing rank matmul as a single child."""
    import json

    rank_step = forward.program_sequence[0]
    if (forward.has_bias or not forward.lora_active or forward.memory_mode != "all_dram"
            or forward.debug_stage != "full" or hasattr(forward, "checkpoint_rank_k_tiles_per_phase")
            or rank_step["operation"] != "ttnn.matmul" or rank_step["operand_indices"] != [0, 2, 5]
            or rank_step.get("transpose_a") is not False or rank_step.get("transpose_b") is not True):
        raise ValueError("Replay rank requires the original single rank matmul descriptor")
    descriptor = {**rank_step, "operand_indices": [0, 1, 2]}
    return _replay_rank_child(tokens, input_features, rank, json.dumps(descriptor, sort_keys=True))


@lru_cache(maxsize=16)
def _replay_rank_child(tokens, input_features, rank, serialized):
    import hashlib
    import json

    descriptor = json.loads(serialized)
    tag = hashlib.sha256(serialized.encode()).hexdigest()[:20]
    identity = f"exact_replay_rank.{tokens}x{input_features}x{rank}.{tag}"

    # The full projection builder initializes the same probe dependencies.
    @ttl.operation(grid="full")
    def probe(value, adapter, output):
        source = ttl.make_dataflow_buffer_like(value, shape=(1, 1), block_count=1)
        target = ttl.make_dataflow_buffer_like(output, shape=(1, 1), block_count=1)

        @ttl.datamovement()
        def read():
            with source.reserve() as tile:
                tx = ttl.copy(value[0:1, 0:1], tile)
                tx.wait()

        @ttl.compute()
        def compute():
            with source.wait() as tile:
                with target.reserve() as result:
                    result.store(tile)

        @ttl.datamovement()
        def write():
            with target.wait() as result:
                tx = ttl.copy(result, output[0:1, 0:1])
                tx.wait()

    @tt_lang_operation(operation_id="tt_finetune." + identity,
                       arg_roles=("in", "in", "out"), version_tag=identity)
    def operation(value, adapter, output):
        if (tuple(value.shape), tuple(adapter.shape), tuple(output.shape)) != (
                (tokens, input_features), (rank, input_features), (tokens, rank)):
            raise ValueError("Replay rank operands differ from the original typed projection")
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(value, adapter, output)
        compiled = compiled_ttl_program(probe)
        compiled.program_sequence = [descriptor]
        compiled.internal_tensors = []
        return result

    operation.native_descriptor = descriptor
    operation.artifact_format = 4
    operation.physical_programs = 1
    return operation


__all__ = ["build_tt_lang_native_lora_o_path", "build_tt_lang_native_lora_projection_forward",
           "build_tt_lang_geometry_lora_projection_forward"]

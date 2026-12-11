"""One multi-core exact norm program for all packed logical gradients."""

from __future__ import annotations

import hashlib
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

from .optimizer_gradient_arena_planner import (
    plan_multi_layer_optimizer_gradient_arena,
)
from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache


ttl = None
tt_lang_operation = None

# 1.5 MiB physical L1, with 128 KiB reserved for runtime/program allocations.
# This is native program capacity, NOT model DRAM admission.
GROUPED_NORM_CB_BUDGET = 1536 * 1024 - 128 * 1024
# Flat variable layouts retain every job, but each physical program gives one
# job to each of the serialized 8x8 workers. Repeated flat jobs in one kernel
# have an observed completion-queue hang; do not inherit periodic-Qwen proof.
# This partitions scheduling only, never a tensor reduction or output slot.
FLAT_NORM_JOBS_PER_PROGRAM = 8 * 8


@dataclass(frozen=True)
class _FlatGradientNormSchedule:
    """One explicit job pattern, NOT one model/decoder layer.

    A variable-role layout need not be periodic across decoder layers. The
    existing grouped/spilled owners can schedule its actual global slices as
    one pattern without changing any slice, output page or reduction body.
    """
    slices: tuple
    layer_count: int = 1
    layer_gradient_pages: int = 0


def norm_job_schedule(plan):
    from tt_finetune.runtime.dense_packed_state import DenseGradientLayout
    if isinstance(plan, DenseGradientLayout):
        return _FlatGradientNormSchedule(plan.slices)
    return plan


def grouped_norm_cb_bytes(heights, widths, *, staged_reduction):
    if not heights or len(heights) != len(widths) or any(v <= 0 for v in (*heights,*widths)):
        raise ValueError('grouped norm needs positive matching tile geometry')
    # Six BF16 CBs: gradient2, scaler1, squareW, sum1, norm1, exponent1.
    # Staged W->H adds FP32 rowsH and a unit scaler1.
    square = max(widths) if staged_reduction else max(h*w for h,w in zip(heights,widths))
    return (6+square)*2048 + ((max(heights)+1)*4096 if staged_reduction else 0)


def plan_grouped_norm_batches(plan, *, staged_reduction, l1_budget_bytes=GROUPED_NORM_CB_BUDGET,
                              jobs_per_layer_indices=None):
    """Partition scheduling, never a tensor's arithmetic/reduction order.

    Selected per-layer roles retain their original norm-arena pages. Wide and
    tall jobs need not allocate BOTH worst-case CBs in one physical program.
    Existing fitting geometry returns the legacy unsplit identity (None,).
    """
    if type(l1_budget_bytes) is not int or l1_budget_bytes <= 0:
        raise ValueError('grouped norm L1 budget must be a positive byte count')
    plan = norm_job_schedule(plan)
    count = len(plan.slices)//plan.layer_count
    roles = plan.slices[:count]
    heights = tuple((r.logical_shape[0]+31)//32 for r in roles)
    widths = tuple((r.logical_shape[1]+31)//32 for r in roles)
    indices=tuple(range(count)) if jobs_per_layer_indices is None else jobs_per_layer_indices
    if (not isinstance(indices,tuple) or not indices or
            any(type(i) is not int or not 0<=i<count for i in indices) or tuple(sorted(set(indices)))!=indices):
        raise ValueError('grouped norm roles must be a sorted unique nonempty subset')
    flat_one_wave = isinstance(plan, _FlatGradientNormSchedule) and staged_reduction
    if (not flat_one_wave or len(indices) <= FLAT_NORM_JOBS_PER_PROGRAM) and grouped_norm_cb_bytes(
            tuple(heights[i] for i in indices),tuple(widths[i] for i in indices),
            staged_reduction=staged_reduction) <= l1_budget_bytes:
        return (None,) if jobs_per_layer_indices is None else (indices,)
    groups = []
    for index in indices:
        if grouped_norm_cb_bytes((heights[index],),(widths[index],),staged_reduction=staged_reduction) > l1_budget_bytes:
            raise ValueError('one logical gradient norm exceeds native L1 program capacity; batching cannot split its reduction')
        for group in groups:
            if flat_one_wave and len(group) >= FLAT_NORM_JOBS_PER_PROGRAM:
                continue
            candidate = (*group,index)
            if grouped_norm_cb_bytes(tuple(heights[i] for i in candidate),tuple(widths[i] for i in candidate),
                                     staged_reduction=staged_reduction) <= l1_budget_bytes:
                group.append(index)
                break
        else:
            groups.append([index])
    return tuple(tuple(group) for group in groups)


def _load_tt_lang() -> None:
    global ttl, tt_lang_operation
    if ttl is not None and tt_lang_operation is not None:
        return
    try:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
    except ImportError as exc:  # pragma: no cover - runtime-only path
        raise RuntimeError("grouped gradient norm requires TT-XLA") from exc
    ttl, tt_lang_operation = ttl_module, decorator


def _install_native_kernels(
    program,
    *,
    page_offsets: tuple[int, ...],
    heights: tuple[int, ...],
    widths: tuple[int, ...],
    layer_count: int,
    layer_page_stride: int,
    maximum_pages: int,
    grid_width: int,
    grid_height: int,
    multiply_sqrt_contract: bool = False,
    scalar_power_contract: bool = False,
    bf16_rounding_contract: bool = False,
    apply_sqrt: bool = True,
    output_role_indices: tuple[int, ...] | None = None,
    output_roles_per_layer: int | None = None,
) -> None:
    if layer_count <= 0 or len(page_offsets) % layer_count:
        raise ValueError("grouped norm jobs must divide evenly across layers")
    jobs_per_layer = len(page_offsets) // layer_count
    pattern_offsets = page_offsets[:jobs_per_layer]
    pattern_heights = heights[:jobs_per_layer]
    pattern_widths = widths[:jobs_per_layer]
    for layer in range(layer_count):
        begin = layer * jobs_per_layer
        end = begin + jobs_per_layer
        expected_offsets = tuple(
            offset + layer * layer_page_stride for offset in pattern_offsets
        )
        if page_offsets[begin:end] != expected_offsets:
            raise ValueError("grouped norm page offsets are not layer-periodic")
        if heights[begin:end] != pattern_heights:
            raise ValueError("grouped norm heights are not layer-periodic")
        if widths[begin:end] != pattern_widths:
            raise ValueError("grouped norm widths are not layer-periodic")

    staged_reduction = multiply_sqrt_contract or scalar_power_contract
    base = Path(__file__).with_name("cpp")
    replacements = {
        "@JOBS@": str(len(page_offsets)),
        "@JOBS_PER_LAYER@": str(jobs_per_layer),
        "@LAYER_PAGE_STRIDE@": str(layer_page_stride),
        "@PAGE_OFFSET_PATTERN@": ", ".join(map(str, pattern_offsets)),
        "@PAGE_COUNT_PATTERN@": ", ".join(
            str(height * width)
            for height, width in zip(pattern_heights, pattern_widths)
        ),
        "@HEIGHT_TILE_PATTERN@": ", ".join(map(str, pattern_heights)),
        "@WIDTH_TILE_PATTERN@": ", ".join(map(str, pattern_widths)),
        "@GRID_WIDTH@": str(grid_width),
        "@CORE_COUNT@": str(grid_width * grid_height),
        "@MULTIPLY_SQRT_CONTRACT@": str(int(multiply_sqrt_contract)),
        "@SCALAR_POWER_CONTRACT@": str(int(scalar_power_contract)),
        "@STAGED_REDUCTION@": str(int(staged_reduction)),
        "@APPLY_SQRT@": str(int(apply_sqrt)),
        "@BF16_ROUNDING_CONTRACT@": str(int(bf16_rounding_contract)),
        "@TOTAL_CB_COUNT@": "8" if staged_reduction else "6",
    }
    sources = {}
    for role in ("read", "compute", "write"):
        source = base.joinpath(
            f"grouped_gradient_l2_norm_{role}.cpp"
        ).read_text(encoding="utf-8")
        for marker, value in replacements.items():
            source = source.replace(marker, value)
        if "@" in source:
            raise RuntimeError(f"unresolved grouped norm marker in {role}")
        sources[role] = source

    if output_role_indices is not None:
        if (len(output_role_indices) != jobs_per_layer or output_roles_per_layer is None
                or any(not 0 <= i < output_roles_per_layer for i in output_role_indices)):
            raise ValueError('grouped norm output pages differ from selected role geometry')
        writer = sources['write']
        if writer.count('{.page_id = job}') != 1:
            raise RuntimeError('grouped norm writer page ABI changed')
        writer = writer.replace('    const uint32_t node =',
            f'    constexpr uint32_t output_roles[{jobs_per_layer}] = {{'+','.join(map(str,output_role_indices))+'};\n    const uint32_t node =',1)
        writer = writer.replace('{.page_id = job}',
            '{.page_id = (job / '+str(jobs_per_layer)+') * '+str(output_roles_per_layer)+
            ' + output_roles[job % '+str(jobs_per_layer)+']}')
        sources['write'] = writer

    closure = program.__closure__ or ()
    for name, cell in zip(program.__code__.co_freevars, closure):
        if name != "cache" or not isinstance(cell.cell_contents, dict):
            continue
        for compiled in cell.cell_contents.values():
            if len(compiled.cb_configs) != 6:
                raise RuntimeError(
                    "grouped gradient norm CB descriptor contract changed: "
                    f"expected 6, got {len(compiled.cb_configs)}"
                )
            compiled.cb_configs[2].block_count = (
                max(widths) if staged_reduction else maximum_pages
            )
            if staged_reduction:
                from .tt_lang_lora import _FP32_DTYPE_ONLY_TENSOR

                rows = copy(compiled.cb_configs[3])
                rows.tensor = _FP32_DTYPE_ONLY_TENSOR
                rows.shape = (1, 1)
                rows.block_count = max(heights)
                rows._cb_index = 6
                compiled.cb_configs.append(rows)
                h_scaler = copy(rows)
                h_scaler.block_count = 1
                h_scaler._cb_index = 7
                compiled.cb_configs.append(h_scaler)
            noc_paths = []
            for kernel_path, thread_type in compiled.kernel_paths:
                path = Path(kernel_path)
                if thread_type == "compute":
                    path.write_text(sources["compute"], encoding="utf-8")
                elif thread_type == "noc":
                    noc_paths.append(path)
            if len(noc_paths) != 2:
                raise RuntimeError(
                    "grouped gradient norm requires one reader and writer"
                )
            reader = next(
                (path for path in noc_paths if "read" in path.name), None
            )
            writer = next(
                (path for path in noc_paths if "write" in path.name), None
            )
            if reader is None or writer is None:
                raise RuntimeError("grouped norm NOC kernel roles changed")
            reader.write_text(sources["read"], encoding="utf-8")
            writer.write_text(sources["write"], encoding="utf-8")
        return
    raise RuntimeError("grouped norm compile cache was not materialized")


@lru_cache(maxsize=16)
def build_tt_lang_grouped_gradient_l2_norm(
    *,
    layer_count: int,
    sequence_length: int,
    hidden_features: int,
    intermediate_features: int,
    kv_features: int,
    physical_rank: int = 32,
    query_features: int | None = None,
    multiply_sqrt_contract: bool = False,
    scalar_power_contract: bool = False,
    bf16_rounding_contract: bool = False,
    apply_sqrt: bool = True,
    jobs_per_layer_indices: tuple[int, ...] | None = None,
    gradient_layout=None,
) -> Callable:
    """Compute all exact per-logical-tensor norms in one physical program.

    Each TT-Lang worker owns region ``node + grid_size*k``. Regions retain their
    original page order and independent BF16 square/reduce/sqrt boundary, so
    grouping changes scheduling but not the accepted numerical contract.
    """

    if bf16_rounding_contract and not multiply_sqrt_contract:
        raise ValueError("BF16 rounding requires the multiply/sqrt contract")
    if multiply_sqrt_contract and scalar_power_contract:
        raise ValueError("norm arithmetic contracts are mutually exclusive")
    if gradient_layout is not None:
        from tt_finetune.runtime.dense_packed_state import DenseGradientLayout
        if not isinstance(gradient_layout, DenseGradientLayout):
            raise ValueError('grouped dense norms require a validated gradient layout')
    plan = plan_multi_layer_optimizer_gradient_arena(
        layer_count=layer_count,
        tokens=sequence_length,
        hidden_features=hidden_features,
        intermediate_features=intermediate_features,
        kv_features=kv_features,
        physical_rank=physical_rank,
        query_features=query_features,
    ) if gradient_layout is None else norm_job_schedule(gradient_layout)
    # For a variable layout this is one scheduling pattern of global jobs,
    # not a fabricated decoder-layer or seven-projection model geometry.
    scheduling_layers = plan.layer_count
    roles_per_layer = len(plan.slices)//scheduling_layers
    if jobs_per_layer_indices is not None:
        if (not isinstance(jobs_per_layer_indices,tuple) or not jobs_per_layer_indices
                or any(type(i) is not int or not 0 <= i < roles_per_layer for i in jobs_per_layer_indices)
                or tuple(sorted(set(jobs_per_layer_indices))) != jobs_per_layer_indices):
            raise ValueError('grouped norm selected roles must be a sorted unique per-layer subset')
        selected = tuple(plan.slices[layer*roles_per_layer+i]
                         for layer in range(scheduling_layers) for i in jobs_per_layer_indices)
    else:
        selected = plan.slices
    page_offsets = tuple(region.page_offset for region in selected)
    heights = tuple(
        (region.logical_shape[0] + 31) // 32 for region in selected
    )
    widths = tuple(
        (region.logical_shape[1] + 31) // 32 for region in selected
    )
    maximum_pages = max(
        height * width for height, width in zip(heights, widths)
    )
    # TT-Lang currently serializes `grid="full"` as an 8x8 core range on
    # Blackhole.  Keep this explicit so native logical-core indexing exactly
    # matches the program descriptor.  A future 11x10 TT-Metal owner can update
    # both the descriptor and these planner values together.
    grid_width = 8
    grid_height = 8
    _load_tt_lang()

    @ttl.operation(grid="full", fp32_dest_acc_en=True)
    def grouped_norm_program(gradient_in, scaler_in, norm_out):
        gradient = ttl.make_dataflow_buffer_like(
            gradient_in, shape=(1, 1), block_count=2
        )
        scaler = ttl.make_dataflow_buffer_like(
            scaler_in, shape=(1, 1), block_count=1
        )
        square = ttl.make_dataflow_buffer_like(
            gradient_in,
            shape=(1, 1),
            block_count=min(maximum_pages, 32),
        )
        reduced = ttl.make_dataflow_buffer_like(
            norm_out, shape=(1, 1), block_count=1
        )
        norm = ttl.make_dataflow_buffer_like(
            norm_out, shape=(1, 1), block_count=1
        )
        exponent = ttl.make_dataflow_buffer_like(
            scaler_in, shape=(1, 1), block_count=1
        )

        @ttl.compute()
        def compute():
            for _ in range(maximum_pages):
                with gradient.wait() as value:
                    with square.reserve() as output:
                        output.store(value * value)
            with reduced.reserve() as output:
                with scaler.wait() as value:
                    output.store(value)
            with reduced.wait() as value:
                exponent.wait().pop()
                with norm.reserve() as output:
                    output.store(ttl.sqrt(value))

        @ttl.datamovement()
        def read():
            with scaler.reserve() as value:
                tx = ttl.copy(scaler_in[0:1, 0:1], value)
                tx.wait()
            with exponent.reserve() as value:
                tx = ttl.copy(scaler_in[1:2, 0:1], value)
                tx.wait()
            for page in range(maximum_pages):
                with gradient.reserve() as value:
                    tx = ttl.copy(
                        gradient_in[page : page + 1, 0:1], value
                    )
                    tx.wait()

        @ttl.datamovement()
        def write():
            with norm.wait() as value:
                tx = ttl.copy(value, norm_out[0:1, 0:1])
                tx.wait()

    digest = hashlib.sha256(
        (
            f"l{layer_count}:{sequence_length}:{hidden_features}:"
            f"{intermediate_features}:{kv_features}:r{physical_rank}:"
            f"multiplysqrt{int(multiply_sqrt_contract)}:sqrt{int(apply_sqrt)}:"
            f"scalarpower{int(scalar_power_contract)}:"
            f"bf16round{int(bf16_rounding_contract)}:"
            f"grouped-v15-row-stream-bf16-rounding"
            + (f":query{query_features}" if query_features is not None and query_features != hidden_features else "")
            + (f":selectedroles-v1{jobs_per_layer_indices}" if jobs_per_layer_indices is not None else "")
            + (f":flatgradient-v1:{gradient_layout.sha256}" if gradient_layout is not None else "")
        ).encode("ascii")
    ).hexdigest()[:16]

    @tt_lang_operation(
        operation_id=f"tt_finetune.grouped_gradient_l2_norm.{digest}",
        arg_roles=("in", "in", "out"),
        version_tag=f"grouped-gradient-l2-norm-{digest}",
    )
    def operation(gradient_in, scaler_in, norm_out):
        _clear_ttl_compile_wrapper_cache(grouped_norm_program)
        result = grouped_norm_program(gradient_in, scaler_in, norm_out)
        _install_native_kernels(
            grouped_norm_program,
            page_offsets=page_offsets,
            heights=heights,
            widths=widths,
            layer_count=scheduling_layers,
            layer_page_stride=plan.layer_gradient_pages,
            maximum_pages=maximum_pages,
            grid_width=grid_width,
            grid_height=grid_height,
            multiply_sqrt_contract=multiply_sqrt_contract,
            scalar_power_contract=scalar_power_contract,
            bf16_rounding_contract=bf16_rounding_contract,
            apply_sqrt=apply_sqrt,
            output_role_indices=jobs_per_layer_indices,
            output_roles_per_layer=roles_per_layer,
        )
        return result

    operation.physical_programs = 1
    operation.logical_gradient_tensors = len(plan.slices)
    operation.maximum_pages_per_core = maximum_pages
    operation.selected_roles = jobs_per_layer_indices
    operation.variable_gradient_layout_sha256 = None if gradient_layout is None else gradient_layout.sha256
    operation.norm_job_schedule_kind = 'periodic_decoder_roles' if gradient_layout is None else 'actual_global_gradient_slices'
    operation.configured_cb_bytes_per_core = grouped_norm_cb_bytes(heights,widths,
        staged_reduction=multiply_sqrt_contract or scalar_power_contract)
    operation.norm_arena_shape = (len(plan.slices) * 32, 32)
    operation.safe_default = False
    operation.experimental_backend = "grouped_exact_gradient_l2_norm_v1"
    operation._ttl_program = grouped_norm_program
    return operation

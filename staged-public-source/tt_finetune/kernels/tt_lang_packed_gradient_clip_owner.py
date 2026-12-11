"""One public owner for exact clipping over a packed gradient arena."""

from __future__ import annotations

from functools import lru_cache
import hashlib
from typing import Callable

from .optimizer_gradient_arena_planner import (
    plan_multi_layer_optimizer_gradient_arena,
)
from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_clip_coefficient import build_tt_lang_clip_coefficient
from .tt_lang_gradient_l2_norm import build_tt_lang_gradient_l2_norm, _validated_scalar_order
from .tt_lang_gradient_scale import build_tt_lang_gradient_scale
from .tt_lang_grouped_gradient_l2_norm import (
    build_tt_lang_grouped_gradient_l2_norm,
    plan_grouped_norm_batches,
)
from .tt_lang_spilled_gradient_l2_norm import (
    plan_grouped_norm_execution,build_spilled_norm_stage,spilled_norm_geometry,spilled_norm_h_intervals,
)
from .tt_lang_program_composition import (
    compile_serialized_child,
    remap_serialized_child,
    serialized_child_tensor_ids,
)


ttl = None
tt_lang_operation = None


def _remap_used(program: dict, mapping: dict[int, int]) -> dict:
    used = serialized_child_tensor_ids(program)
    return remap_serialized_child(
        program, {tensor: mapping[tensor] for tensor in used}
    )


@lru_cache(maxsize=8)
def build_tt_lang_packed_gradient_clip_owner(
    *, layer_count: int, sequence_length: int, hidden_features: int,
    intermediate_features: int, kv_features: int, physical_rank: int = 32,
    query_features: int | None = None,
    diagnostic_stage: str = "full",
    grouped_norms: bool = False,
    multiply_sqrt_contract: bool = False,
    scalar_power_contract: bool = False,
    bf16_rounding_contract: bool = False,
    global_norm_order: tuple[int, ...] | None = None,
    active_global_norm_order: tuple[int, ...] | None = None,
    gradient_layout=None,
    source_reciprocal_product: bool = False,
    l1_budget_bytes: int | None = None,
) -> Callable:
    if type(source_reciprocal_product) is not bool:raise ValueError('coefficient contract must be boolean')
    if bf16_rounding_contract and not multiply_sqrt_contract:
        raise ValueError("BF16 rounding requires the multiply/sqrt contract")
    if multiply_sqrt_contract and scalar_power_contract:
        raise ValueError("norm arithmetic contracts are mutually exclusive")
    if diagnostic_stage not in {"full", "norms", "coefficient"}:
        raise ValueError(
            "diagnostic_stage must be full, norms, or coefficient"
        )
    plan = plan_multi_layer_optimizer_gradient_arena(
        layer_count=layer_count,
        tokens=sequence_length,
        hidden_features=hidden_features,
        intermediate_features=intermediate_features,
        kv_features=kv_features,
        physical_rank=physical_rank,
        query_features=query_features,
    ) if gradient_layout is None else gradient_layout
    if gradient_layout is not None:
        # A distinct ABI for actual fused/ordinary projection sets. Never
        # reinterpret variable roles as the qualified fixed fourteen slots.
        from tt_finetune.runtime.dense_packed_state import DenseGradientLayout
        if not isinstance(gradient_layout,DenseGradientLayout):
            raise ValueError("custom clipping requires a validated dense gradient layout")
        if grouped_norms:
            raise ValueError("variable dense layout requires explicit per-region norm owners")
    gradient_pages = plan.total_pages-plan.scratch_pages
    norm_pages = len(plan.slices)
    if global_norm_order is not None and not bf16_rounding_contract:
        raise ValueError("global norm order requires the compact BF16 rounding contract")
    global_norm_order = _validated_scalar_order(global_norm_order, norm_pages)
    if active_global_norm_order is not None:
        from .tt_lang_gradient_l2_norm import _validated_active_scalar_order
        if not bf16_rounding_contract or global_norm_order is not None:
            raise ValueError("active-only norm gather requires its distinct compact BF16 contract")
        active_global_norm_order=_validated_active_scalar_order(active_global_norm_order,norm_pages,len(active_global_norm_order))
    total_norm_count=len(active_global_norm_order) if active_global_norm_order is not None else norm_pages
    # Dense variable-role layouts must use the same per-tensor W->FP32->H
    # reduction as the compiled TT contract. The old single-region HW owner
    # does not have that multi-tile reduction order. Reuse existing grouped
    # kernels and capacity/spool planning; no model-name or new arithmetic.
    dense_staged_norms = gradient_layout is not None and multiply_sqrt_contract
    row_norm_indices=getattr(gradient_layout,'row_norm_indices',())
    if row_norm_indices and not dense_staged_norms:
        raise ValueError('source vector norms require the distinct dense BF16 reduction contract')
    native_grouped_norms = grouped_norms or dense_staged_norms
    if l1_budget_bytes is not None and not (native_grouped_norms and multiply_sqrt_contract):
        raise ValueError("Measured clipping L1 limit requires the original grouped W/FP32/H owner")
    norm_batches,spilled_roles = (plan_grouped_norm_execution(plan,
        staged_reduction=multiply_sqrt_contract or scalar_power_contract,
        **(dict(l1_budget_bytes=l1_budget_bytes) if l1_budget_bytes is not None else {}),
        **(dict(excluded_roles=row_norm_indices)if row_norm_indices else {})) if native_grouped_norms else ((),()))
    spill_geometry=spilled_norm_geometry(plan,spilled_roles) if spilled_roles else None
    h_intervals=spilled_norm_h_intervals(spill_geometry) if spilled_roles else ()
    spill_contracts=dict(plan=plan,role_indices=spilled_roles,
        multiply_sqrt_contract=multiply_sqrt_contract,scalar_power_contract=scalar_power_contract,
        bf16_rounding_contract=bf16_rounding_contract)
    spill_stages=((build_spilled_norm_stage(stage='w',**spill_contracts),)+tuple(
        build_spilled_norm_stage(stage='h',job_interval=interval,**spill_contracts)
        for interval in h_intervals)) if spilled_roles else ()
    grouped_norm = [
        build_tt_lang_grouped_gradient_l2_norm(
            layer_count=layer_count,
            sequence_length=sequence_length,
            hidden_features=hidden_features,
            intermediate_features=intermediate_features,
            kv_features=kv_features,
            physical_rank=physical_rank,
            query_features=query_features,
            multiply_sqrt_contract=multiply_sqrt_contract,
            scalar_power_contract=scalar_power_contract,
            bf16_rounding_contract=bf16_rounding_contract,
            **({'jobs_per_layer_indices':batch} if batch is not None else {}),
            **({'gradient_layout':gradient_layout} if dense_staged_norms else {}),
        )
        for batch in norm_batches
    ]
    norm_operations = [
        build_tt_lang_gradient_l2_norm(
            page_offset=region.page_offset,
            height_tiles=(region.logical_shape[0] + 31) // 32,
            width_tiles=(region.logical_shape[1] + 31) // 32,
            output_page_offset=index,
            norm_arena_pages=norm_pages,
            multiply_sqrt_contract=multiply_sqrt_contract,
            scalar_power_contract=scalar_power_contract,
            bf16_rounding_contract=bf16_rounding_contract,
        )
        for index, region in enumerate(plan.slices)
    ] if not native_grouped_norms else []
    vector_norm_operations=[build_tt_lang_gradient_l2_norm(page_offset=plan.slices[index].page_offset,
        height_tiles=1,width_tiles=plan.slices[index].logical_shape[1]//32,
        row_reduction=True,output_page_offset=index,norm_arena_pages=norm_pages,
        multiply_sqrt_contract=multiply_sqrt_contract,scalar_power_contract=scalar_power_contract,
        bf16_rounding_contract=bf16_rounding_contract)for index in row_norm_indices]
    total_operation = build_tt_lang_gradient_l2_norm(
        page_offset=0,
        # The unobserved training reference reduces a compact norm vector
        # along W. A sparse scalar-per-tile HW reduction has a different
        # rounding schedule. Compact directly in reader L1, not through host
        # scalars or another public tensor/dispatch boundary.
        height_tiles=1 if bf16_rounding_contract else norm_pages,
        width_tiles=(total_norm_count + 31) // 32 if bf16_rounding_contract else 1,
        row_reduction=bf16_rounding_contract,
        compact_scalar_count=total_norm_count if bf16_rounding_contract else 0,
        compact_scalar_order=global_norm_order,
        **(dict(compact_active_scalar_order=active_global_norm_order,compact_scalar_source_count=norm_pages)
           if active_global_norm_order is not None else {}),
        output_page_offset=0,
        # The global reduction has one scalar output and no state to carry.
        # Keeping a multi-page arena here both wastes traffic and makes its
        # input template alias the packed norm input during child compilation.
        norm_arena_pages=1,
        multiply_sqrt_contract=multiply_sqrt_contract,
        scalar_power_contract=scalar_power_contract,
        bf16_rounding_contract=bf16_rounding_contract,
    )
    coefficient_operation = build_tt_lang_clip_coefficient(**(dict(source_reciprocal_product=True) if source_reciprocal_product else {}))
    scale_operation = build_tt_lang_gradient_scale(
        gradient_page_offset=plan.scratch_pages,
        gradient_pages=gradient_pages,
    )

    global ttl, tt_lang_operation
    if ttl is None:
        try:
            import ttl as ttl_module
            from tt_torch.tt_lang import tt_lang_operation as decorator
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("packed clipping owner requires TT-XLA") from exc
        ttl, tt_lang_operation = ttl_module, decorator

    @ttl.operation(grid=(1, 1))
    def _probe(
        gradient, scaler, norm_template, norm_output_template,
        constants, coefficient_template, clipped,
    ):
        source = ttl.make_dataflow_buffer_like(
            gradient, shape=(1, 1), block_count=1
        )
        output = ttl.make_dataflow_buffer_like(
            clipped, shape=(1, 1), block_count=1
        )

        @ttl.datamovement()
        def read():
            with source.reserve() as value:
                tx = ttl.copy(gradient[0:1, 0:1], value)
                tx.wait()

        @ttl.compute()
        def compute():
            with source.wait() as value:
                with output.reserve() as result:
                    result.store(value)

        @ttl.datamovement()
        def write():
            with output.wait() as value:
                tx = ttl.copy(value, clipped[0:1, 0:1])
                tx.wait()

    if spilled_roles:
        @ttl.operation(grid=(1,1))
        def _probe_spilled(gradient,scaler,norm_template,norm_output_template,
                           constants,coefficient_template,fp32_seed,clipped):
            source=ttl.make_dataflow_buffer_like(gradient,shape=(1,1),block_count=1)
            output=ttl.make_dataflow_buffer_like(clipped,shape=(1,1),block_count=1)
            @ttl.datamovement()
            def read():
                with source.reserve() as value:
                    tx=ttl.copy(gradient[0:1,0:1],value);tx.wait()
            @ttl.compute()
            def compute():
                with source.wait() as value:
                    with output.reserve() as result:result.store(value)
            @ttl.datamovement()
            def write():
                with output.wait() as value:
                    tx=ttl.copy(value,clipped[0:1,0:1]);tx.wait()
    selected_probe=_probe_spilled if spilled_roles else _probe

    variant = (
        f"l{layer_count}.{sequence_length}x{hidden_features}."
        f"i{intermediate_features}.kv{kv_features}.{diagnostic_stage}."
        f"grouped{int(grouped_norms)}.r{physical_rank}."
        f"multiplysqrt{int(multiply_sqrt_contract)}.scalarpower{int(scalar_power_contract)}."
        f"bf16round{int(bf16_rounding_contract)}.compactglobalnorm.v15"
    )
    if active_global_norm_order is not None:
        variant += ".active-norms-v1."+hashlib.sha256(repr((norm_pages,active_global_norm_order)).encode()).hexdigest()[:16]
    if source_reciprocal_product:variant += '.source-bf16-reciprocal-maximum.v1'
    if query_features is not None and query_features != hidden_features:
        variant += f".query{query_features}"
    if global_norm_order is not None:
        order_hash = hashlib.sha256(",".join(map(str, global_norm_order)).encode()).hexdigest()[:16]
        variant += f".normorder{order_hash}"
    if gradient_layout is not None:
        variant += f".denselayout{gradient_layout.sha256[:16]}"
    if dense_staged_norms:
        variant += '.dense-staged-w-fp32-h.v1'
    if len(norm_batches) > 1:
        variant += '.normbatches-v1.'+hashlib.sha256(repr(norm_batches).encode()).hexdigest()[:16]
    if spilled_roles:
        variant += '.normrow-dram-gmpool-v3.'+hashlib.sha256(repr(spilled_roles).encode()).hexdigest()[:16]
        if len(h_intervals)>1:
            variant += '.normh-onejob-v1.'+hashlib.sha256(repr(h_intervals).encode()).hexdigest()[:16]
    if bf16_rounding_contract and norm_pages <= 32:
        # Propagate the new single-tile child reader ABI to the public owner
        # identity. Qualified wider compact vectors keep their existing IDs.
        variant += ".singlecompactreader.v1"

    def implementation(
        gradient, scaler, norm_template, norm_output_template,
        constants, coefficient_template, clipped,fp32_seed=None,
    ):
        if spilled_roles and (fp32_seed is None or str(fp32_seed.dtype)!='torch.float32'
                              or tuple(fp32_seed.shape)!=(32,32)):
            raise ValueError('spilled norm scratch requires an explicit one-tile FP32 dtype seed')
        children = []
        if native_grouped_norms:
            child_target = 6 if diagnostic_stage == "norms" and not vector_norm_operations else 7
            for group in grouped_norm:
                child = compile_serialized_child(group, (gradient, scaler, norm_output_template))
                children.append(_remap_used(child, {0: 0, 1: 1, 2: child_target}))
            if spilled_roles:
                # Child TTL compilation requires a genuine runtime tensor,
                # not a torch meta tensor. The one-tile FP32 seed describes
                # the dtype/interleaved DRAM layout only; private artifact
                # ownership below supplies the full row scratch shape.
                rows=fp32_seed
                row_id={'norms':9,'coefficient':10,'full':11}[diagnostic_stage]
                w_child=compile_serialized_child(spill_stages[0],(gradient,scaler,rows))
                children.append(_remap_used(w_child,{0:0,1:1,2:row_id}))
                for h_stage in spill_stages[1:]:
                    h_child=compile_serialized_child(h_stage,(rows,scaler,norm_output_template))
                    children.append(_remap_used(h_child,{0:row_id,1:1,2:child_target}))
            current = child_target
            for index,norm_operation in enumerate(vector_norm_operations):
                target=(6 if diagnostic_stage=='norms'and index+1==len(vector_norm_operations)
                    else 8 if current==7 else 7)
                child=compile_serialized_child(norm_operation,(gradient,scaler,norm_template,norm_output_template))
                children.append(_remap_used(child,{0:0,1:1,2:current,3:target}))
                current=target
        else:
            current, target = 2, 7
            for index, norm_operation in enumerate(norm_operations):
                child_target = (
                    6
                    if diagnostic_stage == "norms" and index + 1 == norm_pages
                    else target
                )
                child = compile_serialized_child(
                    # These must be distinct symbolic tensors while compiling
                    # the child. TT-Lang aliases identical arguments; passing
                    # ``norm_template`` twice would read the fresh output.
                    norm_operation,
                    (gradient, scaler, norm_template, norm_output_template),
                )
                children.append(_remap_used(child, {
                    0: 0, 1: 1, 2: current, 3: child_target,
                }))
                current = child_target
                target = 8 if target == 7 else 7

        if diagnostic_stage == "norms":
            total = coefficient = scale = None
        else:
            # Internal IDs: 6/7 ping-pong norm arenas, 8 total norm arena,
            # 9 full coefficient tile.
            total = compile_serialized_child(
                total_operation,
                # ``constants`` is a distinct, unused carry template because
                # norm_arena_pages=1 replaces its sole page.  The one-tile
                # coefficient template is the correctly sized scalar output.
                (norm_template, scaler, constants, coefficient_template),
            )
            children.append(_remap_used(total, {0: current, 1: 1, 2: 4, 3: 9}))
            coefficient_target = 6 if diagnostic_stage == "coefficient" else 10
            coefficient = compile_serialized_child(
                coefficient_operation,
                (norm_template, constants, coefficient_template),
            )
            children.append(_remap_used(
                coefficient, {0: 9, 1: 4, 2: coefficient_target}
            ))
            if diagnostic_stage == "coefficient":
                scale = None
            else:
                scale = compile_serialized_child(
                    scale_operation, (gradient, coefficient_template, clipped)
                )
                children.append(_remap_used(scale, {0: 0, 1: 10, 2: 6}))

        # Keep the compact descriptors available for host-side ABI/lifetime
        # diagnostics.  They contain no tensor data and do not participate in
        # execution; exposing them avoids having to depend on TT-Lang's
        # short-lived compile cache after the custom-call artifact is emitted.
        if spilled_roles:
            # Public FP32 seed is ID6, before the required final output. The
            # old output and all private IDs move by one;
            # CB identities/runtime-argument positions are NOT rebased.
            children=[_remap_used(child,{tensor:tensor+int(tensor>=6)
                for tensor in serialized_child_tensor_ids(child)}) for child in children]
        operation._debug_program_sequence = tuple(children)

        _clear_ttl_compile_wrapper_cache(selected_probe)
        operands=(
            gradient, scaler, norm_template, norm_output_template,
            constants, coefficient_template, clipped,
        )
        result=selected_probe(*operands[:-1],fp32_seed,operands[-1]) if spilled_roles else selected_probe(*operands)
        closure = selected_probe.__closure__ or ()
        for name, cell in zip(selected_probe.__code__.co_freevars, closure):
            if name != "cache" or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                compiled.program_sequence = children
                compiled.internal_tensors = [
                    {"source_operand": 2, "memory": "clone"},
                    {"source_operand": 2, "memory": "clone"},
                    *(
                        [] if diagnostic_stage == "norms" else [
                            {"source_operand": 5, "memory": "clone"},
                            *(
                                [{"source_operand": 5, "memory": "clone"}]
                                if diagnostic_stage == "full" else []
                            ),
                        ]
                    ),
                ]
                if spill_geometry is not None:
                    compiled.internal_tensors.append(dict(source_operand=6,memory='clone',layout='tile',
                        data_format='Float32',shape=list(spill_geometry['row_shape'])))
            break
        return result

    if spilled_roles:
        @tt_lang_operation(operation_id=f'tt_finetune.packed_gradient_clip_owner.{variant}',
            arg_roles=('in',)*7+('out',),version_tag=f'packed-gradient-clip-owner-{variant}')
        def operation(gradient,scaler,norm_template,norm_output_template,
                      constants,coefficient_template,fp32_seed,clipped):
            return implementation(gradient,scaler,norm_template,norm_output_template,
                constants,coefficient_template,clipped,fp32_seed)
    else:
        @tt_lang_operation(operation_id=f'tt_finetune.packed_gradient_clip_owner.{variant}',
            arg_roles=('in',)*6+('out',),version_tag=f'packed-gradient-clip-owner-{variant}')
        def operation(gradient,scaler,norm_template,norm_output_template,
                      constants,coefficient_template,clipped):
            return implementation(gradient,scaler,norm_template,norm_output_template,
                constants,coefficient_template,clipped)

    operation.artifact_format = 4
    operation.physical_programs = (len(grouped_norm)+len(spill_stages)+len(vector_norm_operations) if native_grouped_norms else norm_pages) + {
        "norms": 0,
        "coefficient": 2,
        "full": 3,
    }[diagnostic_stage]
    operation.compiler_owned_internal_tensors = (
        (2 if diagnostic_stage == "norms" else 4)+int(bool(spilled_roles))
    )
    operation.diagnostic_stage = diagnostic_stage
    operation.logical_gradient_tensors = norm_pages
    operation.grouped_norms = grouped_norms
    operation.native_grouped_norms = native_grouped_norms
    operation.dense_staged_norms = dense_staged_norms
    operation.norm_reduction_contract = ('dense_staged_W_FP32_H_v1' if dense_staged_norms else 'existing_selected_contract')
    operation.gradient_layout_sha256 = None if gradient_layout is None else gradient_layout.sha256
    operation.norm_batches = norm_batches
    operation.spilled_norm_roles=spilled_roles
    operation.requires_fp32_seed=bool(spilled_roles)
    operation.spilled_norm_workspace_bytes=0 if spill_geometry is None else spill_geometry['row_bytes']
    operation.spilled_norm_h_intervals=h_intervals
    operation.spilled_norm_contract=None if spill_geometry is None else 'existing_W_FP32_tiles_DRAM_existing_complete_H_v1'
    operation.gradient_page_offset = plan.scratch_pages
    operation.gradient_pages = gradient_pages
    operation.safe_default = False
    operation.experimental_backend = "packed_exact_gradient_clip_owner_v1"
    operation._ttl_program = selected_probe
    return operation

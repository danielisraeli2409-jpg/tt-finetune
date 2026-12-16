"""Public, compilation-free Blackhole capability and admission query."""

from __future__ import annotations
from .runtime.physical_memory_policy import (allocator_driven_training)
from .runtime.physical_geometry import SequenceGeometry

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class SupportResult:
    supported: bool
    model: str
    architecture_recognized: bool
    canonical_semantics: dict[str, Any] | None
    lora_targets: tuple[str, ...]
    rank: int | None
    batch_size: int
    sequence_length: int
    precision: str
    adapter_type: str
    attention_strategy: str | None
    execution_path: str | None
    memory_admitted: bool
    estimated_device_bytes: int | None
    estimated_device_gib: float | None
    reason: str
    suggested_geometry: dict[str, int] | None
    evidence: str = "statically_predicted"
    memory_mode_requested: str = "bf16"
    memory_mode_selected: str = "bf16"
    memory_breakdown: dict[str, Any] | None = None
    use_rslora: bool = False
    use_dora: bool = False
    lora_plus_lr_ratio: float | None = None
    layers_to_transform: tuple[int, ...] | None = None
    ia3_feedforward_modules: tuple[str, ...] | None = None
    compiled_plan: dict[str, Any] | None = None
    automatic_plan: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        plan = self.automatic_plan
        if plan is not None and "candidate_audit" in plan:
            # Rejection has no finite analytical score. Keep the planner's
            # ordering sentinel internal while retaining its rejection reasons.
            audit = [
                {**candidate, "analytical_score": None}
                if not candidate["admitted"] and candidate["analytical_score"] == float("inf")
                else candidate
                for candidate in plan["candidate_audit"]
            ]
            plan = {**plan, "candidate_audit": audit}
        return {
            **vars(self),
            "automatic_plan": plan,
            "lora_targets": list(self.lora_targets),
            "silicon_qualified": self.evidence == "silicon_qualified",
        }

    @property
    def silicon_qualified(self) -> bool:
        return self.evidence == "silicon_qualified"

    def __bool__(self) -> bool:
        return self.supported


def _model_name(model: Any) -> str:
    if isinstance(model, (str, Path)):
        return str(model)
    value = getattr(model, "name_or_path", None)
    if value:
        return str(value)
    raise TypeError("model must be a Hugging Face ID/path or BlackholeModel")


def _resolve_targets(model, requested: str | Sequence[str], weight_map=None):
    import torch.nn as nn
    from transformers.pytorch_utils import Conv1D

    linear = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, (nn.Linear, Conv1D))
    }
    output = model.get_output_embeddings()
    eligible = {
        name: module
        for name, module in linear.items()
        if module is not output and name.rsplit(".", 1)[-1] != "lm_head"
    }
    if weight_map is not None:
        from tt_finetune.targeting import resolve_canonical_role_targets

        canonical = resolve_canonical_role_targets(
            requested,
            weight_map=weight_map,
            eligible_modules=eligible,
        )
        if canonical is not None:
            return {path: eligible[path] for path in canonical.paths}
    if isinstance(requested, str):
        requested = [requested]
    requested = list(requested)
    policy = requested[0] if len(requested) == 1 else None
    if policy in {"all-linear", "auto_all_linear", "auto-all-linear"}:
        return eligible
    attention = {
        name: module
        for name, module in eligible.items()
        if any(
            marker in part.lower()
            for part in name.split(".")
            for marker in ("attn", "attention")
        )
    }
    if policy in {
        "auto", "auto_qv", "auto-qv", "auto_attention", "auto-attention"
    }:
        leaves = {name.rsplit(".", 1)[-1] for name in attention}
        if policy in {"auto_attention", "auto-attention"}:
            selected_leaves = leaves
        else:
            selected_leaves = next(
                (
                    set(pair)
                    for pair in (("q_proj", "v_proj"), ("query", "value"), ("q", "v"))
                    if set(pair) <= leaves
                ),
                None,
            )
            if selected_leaves is None:
                fused = leaves & {
                    "query_key_value", "qkv", "qkv_proj", "wqkv", "c_attn"
                }
                selected_leaves = fused if len(fused) == 1 else set()
        selected = {
            name: module
            for name, module in attention.items()
            if name.rsplit(".", 1)[-1] in selected_leaves
        }
    else:
        selected = {
            name: module
            for name, module in eligible.items()
            if name in requested or name.rsplit(".", 1)[-1] in requested
        }
    if not selected:
        available = sorted({name.rsplit(".", 1)[-1] for name in eligible})
        raise ValueError(
            f"LoRA targets {requested!r} matched no supported projection; "
            f"available targets include {available}"
        )
    return selected


@allocator_driven_training
def query_support(
    *,
    model: Any,
    rank: int = 8,
    batch_size: int = 1,
    sequence_length: int = 128,
    target_modules: str | Sequence[str] = "auto",
    adapter_type: str = "lora",
    feedforward_modules: str | Sequence[str] = "ia3_feedforward",
    use_rslora: bool = False,
    use_dora: bool = False,
    lora_dropout: float = 0.0,
    lora_bias: str = "none",
    lora_plus_lr_ratio: float | None = None,
    layers_to_transform: Sequence[int] | None = None,
    precision: str = "bfloat16",
    revision: str | None = None,
    trust_remote_code: bool = False,
    memory_mode: str = "auto",
    execution_memory_contract: str = "generic",
    lora_alpha: float | None = None,
    streamed_numerical_family: str | None = None,
    streamed_reference_attention_backend: str = "auto",
    streamed_gradient_accumulation_steps: int = 1,
    streamed_scheduled_optimizer: bool = False,
    streamed_physical_sequences: Sequence[int] | None = None,
    streamed_tail_geometries: Sequence[tuple[int, int]] = (),
    streamed_prepared_geometry: SequenceGeometry | None = None,
) -> SupportResult:
    """Predict support and memory admission without touching TT silicon."""

    if execution_memory_contract not in ("generic", "streamed_v2"):
        raise ValueError("unknown execution memory contract")
    if streamed_prepared_geometry is not None and (
            type(streamed_prepared_geometry) is not SequenceGeometry
            or execution_memory_contract != "streamed_v2"
            or streamed_prepared_geometry.logical_sequence_length != sequence_length
            or not streamed_physical_sequences
            or streamed_numerical_family != "original_tt" or lora_alpha is None):
        raise ValueError("Prepared streamed geometry needs its logical request and observed replay buckets")
    from .api_config import public_memory_mode
    public_memory_mode(memory_mode)
    name = _model_name(model)
    normalized_precision = str(precision).lower().replace("torch.", "")
    method = adapter_type.lower().replace("-", "_")
    rankless = method in {"ia3", "token_rows"}
    if rankless:
        rank = None
    if method == "rslora":
        use_rslora = True
    elif method == "dora":
        use_dora = True
    elif method == "lora_plus" and lora_plus_lr_ratio is None:
        return SupportResult(
            False,
            model=name,
            rank=rank,
            batch_size=batch_size,
            sequence_length=sequence_length,
            precision=normalized_precision,
            adapter_type=method,
            architecture_recognized=False,
            canonical_semantics=None,
            lora_targets=(),
            attention_strategy=None,
            execution_path=None,
            memory_admitted=False,
            estimated_device_bytes=None,
            estimated_device_gib=None,
            reason="adapter_type='lora_plus' requires lora_plus_lr_ratio",
            suggested_geometry=None,
            memory_mode_requested=memory_mode,
            use_rslora=use_rslora,
            use_dora=use_dora,
            lora_plus_lr_ratio=lora_plus_lr_ratio,
            layers_to_transform=(
                tuple(layers_to_transform)
                if layers_to_transform is not None else None
            ),
        )
    base = dict(
        model=name,
        rank=rank,
        batch_size=batch_size,
        sequence_length=sequence_length,
        precision=normalized_precision,
        adapter_type=method,
        memory_mode_requested=memory_mode,
        use_rslora=use_rslora,
        use_dora=use_dora,
        lora_plus_lr_ratio=lora_plus_lr_ratio,
        layers_to_transform=(
            tuple(layers_to_transform)
            if layers_to_transform is not None else None
        ),
        ia3_feedforward_modules=None,
    )
    if (not rankless and (type(rank) is not int or rank <= 0)) or batch_size <= 0 or sequence_length <= 0:
        return SupportResult(
            False, architecture_recognized=False, canonical_semantics=None,
            lora_targets=(), attention_strategy=None, execution_path=None,
            memory_admitted=False, estimated_device_bytes=None,
            estimated_device_gib=None,
            reason=(
                "rank, batch_size and sequence_length must all be positive; "
                f"got R{rank}/B{batch_size}/S{sequence_length}"
            ),
            suggested_geometry=None, **base,
        )
    if method in {
        "prefix", "prefix_tuning", "prompt", "prompt_tuning", "p_tuning"
    }:
        return SupportResult(
            False, architecture_recognized=False, canonical_semantics=None,
            lora_targets=(), attention_strategy=None, execution_path=None,
            memory_admitted=False, estimated_device_bytes=None,
            estimated_device_gib=None,
            reason=(
                f"{adapter_type} is not supported by the current execution "
                "ABI because it changes the sequence/attention-state ABI "
                "(virtual tokens or prefix key/value state). The current "
                "single-P150a engine owns a fixed real-token causal-attention "
                "contract, so this requires a new architecture execution "
                "semantic rather than a projection adapter wrapper."
            ),
            suggested_geometry=None, **base,
        )
    if method not in {"lora", "rslora", "dora", "lora_plus", "ia3"}:
        reason = f"adapter_type={adapter_type!r} is not supported"
        evidence = "statically_predicted"
        if method == "token_rows":
            reason = ("adapter_type='token_rows' requires a loaded compact-row roster and "
                      "compiled placement. Use SFTTrainer.preflight() on the joint-row request.")
            evidence = "requires_loaded_numerical_contract"
        return SupportResult(
            False, architecture_recognized=False, canonical_semantics=None,
            lora_targets=(), attention_strategy=None, execution_path=None,
            memory_admitted=False, estimated_device_bytes=None,
            estimated_device_gib=None,
            reason=reason, evidence=evidence, suggested_geometry=None, **base,
        )
    if lora_plus_lr_ratio is not None and (
        lora_plus_lr_ratio <= 0 or lora_plus_lr_ratio == 1
    ):
        return SupportResult(
            False, architecture_recognized=False, canonical_semantics=None,
            lora_targets=(), attention_strategy=None, execution_path=None,
            memory_admitted=False, estimated_device_bytes=None,
            estimated_device_gib=None,
            reason=(
                "lora_plus_lr_ratio must be positive and different from 1"
            ),
            suggested_geometry=None, **base,
        )
    if normalized_precision not in {"bfloat16", "bf16"}:
        return SupportResult(
            False, architecture_recognized=False, canonical_semantics=None,
            lora_targets=(), attention_strategy=None, execution_path=None,
            memory_admitted=False, estimated_device_bytes=None,
            estimated_device_gib=None,
            reason=f"precision={precision!r} is not supported by the BF16 trainer",
            suggested_geometry=None, **base,
        )
    architecture_recognized = False
    canonical_semantics = None
    resolved_targets: tuple[str, ...] = ()
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        from tt_finetune.architecture import (
            describe_model,
            grouped_lora_target_geometry,
        )
        from tt_finetune.runtime import (
            DataShapeProfile,
            PlannerRequest,
            HardwareCapabilities,
            LoRATargetGeometry,
            compile_physical_training_plan,
            estimate_memory,
            plan_autotuned_execution,
            plan_execution,
        )

        config = AutoConfig.from_pretrained(
            name,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
        from tt_finetune.runtime.hf_meta_construction import (
            load_preflight_causal_model,
        )
        meta_model, _construction = load_preflight_causal_model(
            AutoModelForCausalLM.from_config,
            config,
            trust_remote_code=trust_remote_code,
        )
        descriptor, weight_map = describe_model(meta_model)
        descriptor = replace(
            descriptor,
            dtype=(
                "bfloat16"
                if normalized_precision in {"bfloat16", "bf16"}
                else "float32"
            ),
        )
        architecture_recognized = True
        canonical_semantics = descriptor.to_dict()
        selected = _resolve_targets(meta_model, target_modules, weight_map)
        selected_feedforward: dict[str, Any] = {}
        if method == "ia3":
            selected_feedforward = _resolve_targets(
                meta_model, feedforward_modules, weight_map
            )
        if layers_to_transform is not None:
            requested_layers = tuple(layers_to_transform)
            invalid_layers = sorted(
                index
                for index in requested_layers
                if not isinstance(index, int)
                or index < 0
                or index >= descriptor.layer_count
            )
            if invalid_layers:
                raise ValueError(
                    "requested adapter layers are outside the canonical "
                    f"range 0..{descriptor.layer_count - 1}: {invalid_layers}"
                )
            layer_by_path = {
                item.path: item.layer_index for item in weight_map.lora_targets
            }
            selected = {
                path: module
                for path, module in selected.items()
                if layer_by_path.get(path) in set(requested_layers)
            }
            if not selected:
                raise ValueError(
                    "the requested target roles do not exist in the selected "
                    f"layers {sorted(requested_layers)}"
                )
            if selected_feedforward:
                selected_feedforward = {
                    path: module
                    for path, module in selected_feedforward.items()
                    if layer_by_path.get(path) in set(requested_layers)
                }
        if method == "ia3":
            missing_feedforward = sorted(
                set(selected_feedforward) - set(selected)
            )
            if missing_feedforward:
                raise ValueError(
                    "IA3 feedforward modules must be a subset of targets: "
                    f"{missing_feedforward}"
                )
            if not selected_feedforward:
                raise ValueError(
                    "IA3 requires a canonical feedforward target"
                )
        resolved_targets = tuple(sorted(selected))
        canonical = {item.path for item in weight_map.lora_targets}
        noncanonical = sorted(set(selected) - canonical)
        if noncanonical:
            raise ValueError(
                "selected projections lack canonical training semantics: "
                f"{noncanonical}"
            )
        geometry = grouped_lora_target_geometry(
            weight_map,
            selected_paths=set(selected),
        )
        targets = tuple(
            LoRATargetGeometry(role, input_size, output_size, instances)
            for role, input_size, output_size, instances in geometry
        )
        typed_options={}
        if method == "ia3":
            from peft import IA3Config as PeftIA3Config, get_peft_model

            topology = get_peft_model(
                meta_model,
                PeftIA3Config(
                    target_modules=list(selected),
                    feedforward_modules=list(selected_feedforward),
                    task_type="CAUSAL_LM",
                    init_ia3_weights=False,
                ),
            )
            adapter_parameter_count = sum(
                parameter.numel()
                for parameter in topology.parameters()
                if parameter.requires_grad
            )
            from .runtime.execution_planner import TypedTrainableGeometry,ProjectionGeometry
            typed_options=dict(adapter_kind='ia3',typed_trainables=tuple(
                TypedTrainableGeometry(name,tuple(value.shape),str(value.dtype),'ia3_scale')
                for name,value in topology.named_parameters()if value.requires_grad),
                projection_targets=tuple(ProjectionGeometry(*row)for row in grouped_lora_target_geometry(weight_map)))
        plan = plan_execution(descriptor,rank=rank,batch_size=batch_size,sequence_length=sequence_length,
            lora_targets=targets if method!='ia3'else None,
            sequence_padding_multiple=(streamed_prepared_geometry.pad_to_multiple_of
                if streamed_prepared_geometry is not None else 1), **typed_options)
        if method!='ia3':adapter_parameter_count=plan.lora_parameter_count
        memory = estimate_memory(
            base_parameter_count=plan.estimated_base_parameter_count,
            lora_parameter_count=adapter_parameter_count,
            logical_tokens=plan.logical_tokens,
            hidden_size=descriptor.hidden_size,
            layer_count=descriptor.layer_count,
            requested_mode=memory_mode,
            trainable_itemsize=4 if method=='ia3'else 2,
        )
        dense_window = None
        if (streamed_gradient_accumulation_steps > 1 and method in ("lora", "rslora")
                and not use_dora and normalized_precision in ("bfloat16", "bf16")):
            from .runtime.streamed_memory import dense_gradient_window

            dense_window = dense_gradient_window(
                (shape for target in targets for _ in range(target.instances)
                 for shape in ((rank, target.input_features), (target.output_features, rank))),
                streamed_gradient_accumulation_steps)
        generic_memory = memory
        replay_prediction = None
        if (execution_memory_contract == "streamed_v2" and method in ("lora", "rslora")
                and normalized_precision in ("bfloat16", "bf16") and memory_mode in ("auto", "bf16")
                and not use_dora and lora_plus_lr_ratio is None and lora_dropout == 0
                and lora_bias == "none" and layers_to_transform is None):
            from .runtime.streamed_memory_admission import (
                cached_tail_geometry_reserve, estimate_streamed_memory,
                static_streamed_memory_candidate, predict_streamed_replay_memory,
                select_streamed_causal_edge_storage,
            )
            from .runtime.streamed_memory import StreamedStorageGeometry
            from .runtime.training_dropout import config_has_training_dropout

            if (not config_has_training_dropout(config)
                    and static_streamed_memory_candidate(descriptor, targets, rank=rank, batch_size=batch_size)):
                import os
                numerical_family=(os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto')
                    if streamed_numerical_family is None else streamed_numerical_family)
                if numerical_family not in ('auto','legacy','original_tt'):
                    raise ValueError('unknown streamed numerical family')
                attention_scale = None
                if numerical_family == "original_tt" and lora_alpha is not None:
                    from .runtime.dense_attention_semantics import observed_uniform_attention_scale

                    attention_scale = observed_uniform_attention_scale(
                        (meta_model.get_submodule(layer.attention_path) for layer in weight_map.layers),
                        descriptor.head_dimension)
                replay_prediction=predict_streamed_replay_memory(plan,lora_alpha=lora_alpha,
                    use_rslora=use_rslora,numerical_family=numerical_family,
                    reference_attention_backend=streamed_reference_attention_backend,
                    physical_sequences=streamed_physical_sequences,
                    prepared_geometry=streamed_prepared_geometry, attention_scale=attention_scale)
                physical_sequence = (replay_prediction.physical_sequence_buckets[-1]
                    if streamed_prepared_geometry is not None else ((sequence_length + 31) // 32) * 32)
                storage = StreamedStorageGeometry.from_descriptor(descriptor, rank=rank,
                    physical_rank=plan.physical_rank, sequence_length=physical_sequence, batch_size=batch_size)
                physical_sequences = ((storage.sequence_length,) if streamed_physical_sequences is None
                                      else tuple(streamed_physical_sequences))
                if any(sequence not in physical_sequences for _, sequence in streamed_tail_geometries):
                    raise ValueError("Smaller streamed geometry has no canonical sequence owner")
                tail_reserve = cached_tail_geometry_reserve(storage, streamed_tail_geometries,
                    vocabulary_size=descriptor.vocabulary_size, embedding_head_tied=descriptor.tied_embeddings,
                    layerwise_local_replay=(replay_prediction.layerwise_local_replay if replay_prediction else False),
                    replay_memory_schedule=(replay_prediction.replay_memory_schedule if replay_prediction else None),
                    public_loss_contract=("public_logits" if replay_prediction is not None else None))
                memory = estimate_streamed_memory(storage, physical_sequences=physical_sequences,
                    vocabulary_size=descriptor.vocabulary_size, embedding_head_tied=descriptor.tied_embeddings,
                    requested_mode=memory_mode, geometry_observed=False,
                    additional_reserved_bytes=(replay_prediction.additional_reserved_bytes if replay_prediction else 0),
                    layerwise_local_replay=(replay_prediction.layerwise_local_replay if replay_prediction else False),
                    replay_memory_schedule=(replay_prediction.replay_memory_schedule if replay_prediction else None),
                    public_loss_contract=('public_logits' if replay_prediction is not None else None),
                    geometry_cache_reserve_bytes=tail_reserve,
                    gradient_accumulation_steps=streamed_gradient_accumulation_steps,
                    scheduled_optimizer=streamed_scheduled_optimizer,
                    bucket_replay_reservations=(replay_prediction.bucket_replay_reservations if replay_prediction else ()))
                memory = select_streamed_causal_edge_storage(
                    memory, replay_prediction.contract if replay_prediction else None)
        compiled_plan = None
        if method=='ia3':
            # LoRA's fixed rank-kernel autotuner is not an IA3 execution plan.
            # The typed engine constructs its actual source/allocator plan.
            execution_profile=None
        else:
            try:
                from .runtime.memory_planner import (
                    P150A_ALLOCATABLE_DRAM_BYTES,
                )

                compiler_request = PlannerRequest(
                    architecture=descriptor,
                    safe_plan=plan,
                    # architecture intentionally retained its older conservative
                    # 24-GiB planning default. low-memory measured the actual P150a
                    # allocatable capacity and admits guarded 7B reduced-weight
                    # plans against it; autotuner must consume that same physical
                    # capacity or it silently drops every valid 7B candidate.
                    hardware=HardwareCapabilities(
                        dram_bytes=P150A_ALLOCATABLE_DRAM_BYTES,
                    ),
                    data=DataShapeProfile.fixed(sequence_length),
                    memory_mode=memory.selected_mode,
                    adapter_contract=tuple(sorted({
                        "method": method,
                        "use_rslora": bool(use_rslora),
                        "use_dora": bool(use_dora),
                        "dropout": float(lora_dropout),
                        "bias": str(lora_bias),
                    }.items())),
                    estimated_device_bytes=memory.estimated_peak_bytes,
                )
                # This is the production authority: exactly one semantic-to-
                # hardware plan, selected without a measured cache or online
                # candidate execution.  The portfolio below remains an audit and
                # explicit compile-profile facility while migration completes.
                if plan.capabilities.supported and memory.admitted:
                    compiled_plan = compile_physical_training_plan(
                        compiler_request
                    ).to_dict()
                execution_profile = plan_autotuned_execution(compiler_request)
            except ValueError:
                # The accepted safe planner remains authoritative if no optimized
                # autotuner candidate survives analytical pruning.
                execution_profile = None
        attention = plan.selection("attention").implementation
        suggestion = None
        if plan.capabilities.supported and not memory.admitted and memory is generic_memory:
            candidate = sequence_length
            while candidate > 32:
                candidate = max(32, (candidate // 2 // 32) * 32)
                smaller = plan_execution(
                    descriptor,
                    rank=rank,
                    batch_size=batch_size,
                    sequence_length=candidate,
                    lora_targets=targets if method!='ia3'else None,**typed_options,
                )
                smaller_memory = estimate_memory(
                    base_parameter_count=smaller.estimated_base_parameter_count,
                    lora_parameter_count=adapter_parameter_count,
                    trainable_itemsize=4 if method=='ia3'else 2,
                    logical_tokens=smaller.logical_tokens,
                    hidden_size=descriptor.hidden_size,
                    layer_count=descriptor.layer_count,
                    requested_mode=memory_mode,
                )
                if smaller_memory.admitted:
                    suggestion = {
                        "rank": rank,
                        "batch_size": batch_size,
                        "sequence_length": candidate,
                    }
                    break
        return SupportResult(
            supported=bool(plan.capabilities.supported and memory.admitted),
            architecture_recognized=True,
            canonical_semantics=canonical_semantics,
            lora_targets=resolved_targets,
            attention_strategy=attention,
            execution_path=(
                "generic_peft_ia3"
                if method == "ia3"
                else plan.selected_stack_backend
            ),
            memory_admitted=memory.admitted,
            estimated_device_bytes=memory.estimated_peak_bytes,
            estimated_device_gib=memory.estimated_peak_bytes / 1024**3,
            reason=(
                memory.selection_reason
                if plan.capabilities.supported
                else plan.admission_reason
            ),
            suggested_geometry=suggestion,
            memory_mode_selected=memory.selected_mode,
            memory_breakdown=({**memory.to_dict(), **({"gradient_window": dense_window} if dense_window else {})}
                if memory is generic_memory else
                {**memory.to_dict(), "generic_memory_estimate_unchanged": generic_memory.to_dict(),
                    **({'static_numerical_selection':dict(replay_prediction.provenance(),
                        prediction_NOT_actual_packing_or_position_observation=True,
                        actual_worker_contract_match_required_before_upload=True)} if replay_prediction else {})}),
            automatic_plan=(
                execution_profile.to_dict()
                if execution_profile is not None else None
            ),
            compiled_plan=compiled_plan,
            **{
                **base,
                "ia3_feedforward_modules": (
                    tuple(sorted(selected_feedforward))
                    if method == "ia3" else None
                ),
            },
        )
    except Exception as error:
        return SupportResult(
            False, architecture_recognized=architecture_recognized,
            canonical_semantics=canonical_semantics,
            lora_targets=resolved_targets,
            attention_strategy=None, execution_path=None,
            memory_admitted=False, estimated_device_bytes=None,
            estimated_device_gib=None,
            reason=f"{type(error).__name__}: {error}",
            suggested_geometry=None, **base,
        )

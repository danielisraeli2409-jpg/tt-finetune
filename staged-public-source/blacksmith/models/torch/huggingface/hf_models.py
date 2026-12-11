# SPDX-FileCopyrightText: (c) 2025 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
import warnings
import json
import math
import types
from dataclasses import replace
from fnmatch import fnmatch
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import IA3Config, LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

from blacksmith.tools.templates.configs import TrainingConfig


_P150A_ALLOCATABLE_DRAM_BYTES = 34_217_131_008
_P150A_MEMORY_SAFETY_FRACTION = 0.88
_FROZEN_WEIGHT_EXECUTABLE_COPIES = 2.0
_RUNTIME_MEMORY_RESERVE_BYTES = 768 * 1024**2
_TT_TILE_ELEMENTS = 32 * 32
_TT_TILE_BYTES = {
    "bf16": 2048,
    "bfp_bf8": 1088,
    "bfp_bf4": 576,
}


def _functional_causal_mask_with_cache_position(
    attention_mask: torch.Tensor | None,
    sequence_length: int,
    target_length: int,
    dtype: torch.dtype,
    cache_position: torch.Tensor,
    batch_size: int,
    **_kwargs,
) -> torch.Tensor:
    """Build the standard HF causal mask without an in-place slice scatter.

    Several decoder implementations spell the padding merge as an in-place
    slice assignment.  TT-MLIR recognizes that generic scatter as a paged KV
    cache update, which is not a legal training operation on the current
    backend.  This formulation is value-identical but keeps the graph purely
    functional, so it is valid for arbitrary decoder families exposing the
    standard cache-position mask contract.
    """

    if attention_mask is not None and attention_mask.dim() == 4:
        return attention_mask

    min_dtype = torch.finfo(dtype).min
    causal_mask = torch.full(
        (sequence_length, target_length),
        fill_value=min_dtype,
        dtype=dtype,
        device=cache_position.device,
    )
    if sequence_length != 1:
        causal_mask = torch.triu(causal_mask, diagonal=1)
    causal_mask = causal_mask * (
        torch.arange(target_length, device=cache_position.device)
        > cache_position.reshape(-1, 1)
    )
    causal_mask = causal_mask[None, None, :, :].expand(
        batch_size, 1, -1, -1
    )
    if attention_mask is None:
        return causal_mask

    mask_length = int(attention_mask.shape[-1])
    prefix = causal_mask[:, :, :, :mask_length]
    padding_mask = (
        prefix
        + attention_mask[:, None, None, :].to(causal_mask.device)
    ) == 0
    prefix = prefix.masked_fill(padding_mask, min_dtype)
    if mask_length == target_length:
        return prefix
    return torch.cat((prefix, causal_mask[:, :, :, mask_length:]), dim=-1)


def _install_functional_causal_mask_builders(model: nn.Module) -> int:
    """Replace the common HF scatter spelling by the functional equivalent."""

    installed = 0
    for module in model.modules():
        if not hasattr(
            module, "_prepare_4d_causal_attention_mask_with_cache_position"
        ):
            continue
        module._prepare_4d_causal_attention_mask_with_cache_position = (
            _functional_causal_mask_with_cache_position
        )
        installed += 1
    return installed


def _functional_fused_qkv_split_heads(
    module: nn.Module,
    fused_qkv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split an asymmetric fused-QKV tensor using slice views only.

    Advanced single-index lists (for example ``[..., [-2], :]``) lower their
    backward to additive StableHLO scatter.  TT-MLIR currently interprets that
    scatter shape as a paged cache update.  Contiguous one-element slices have
    identical values/shapes and lower to slice/pad gradient assembly instead.
    """

    batch_size, sequence_length, _ = fused_qkv.shape
    head_dim = int(module.head_dim)
    if bool(module.new_decoder_architecture):
        q_per_kv = int(module.num_heads) // int(module.num_kv_heads)
        qkv = fused_qkv.view(
            batch_size,
            sequence_length,
            -1,
            q_per_kv + 2,
            head_dim,
        )
        query = qkv[:, :, :, :-2, :]
        key = qkv[:, :, :, -2:-1, :].expand_as(query)
        value = qkv[:, :, :, -1:, :].expand_as(query)
        return tuple(value.flatten(2, 3) for value in (query, key, value))
    if not bool(module.multi_query):
        qkv = fused_qkv.view(
            batch_size,
            sequence_length,
            int(module.num_heads),
            3,
            head_dim,
        )
        return (
            qkv[:, :, :, 0:1, :].flatten(2, 3).view(
                batch_size, sequence_length, int(module.num_heads), head_dim
            ),
            qkv[:, :, :, 1:2, :].flatten(2, 3).view(
                batch_size, sequence_length, int(module.num_heads), head_dim
            ),
            qkv[:, :, :, 2:3, :].flatten(2, 3).view(
                batch_size, sequence_length, int(module.num_heads), head_dim
            ),
        )
    qkv = fused_qkv.view(
        batch_size,
        sequence_length,
        int(module.num_heads) + 2,
        head_dim,
    )
    return qkv[..., :-2, :], qkv[..., -2:-1, :], qkv[..., -1:, :]


def _install_functional_fused_qkv_splitters(model: nn.Module) -> int:
    """Install the slice-only split on compatible fused-QKV attention modules."""

    installed = 0
    for module in model.modules():
        if not all(
            hasattr(module, attribute)
            for attribute in (
                "_split_heads",
                "query_key_value",
                "head_dim",
                "num_heads",
                "num_kv_heads",
                "new_decoder_architecture",
                "multi_query",
            )
        ):
            continue
        module._split_heads = types.MethodType(
            _functional_fused_qkv_split_heads,
            module,
        )
        installed += 1
    return installed


def _tiled_weight_bytes(parameter, dtype: str) -> int:
    if parameter.ndim != 2:
        return parameter.numel() * parameter.element_size()
    rows, columns = map(int, parameter.shape)
    tiles = math.ceil(rows / 32) * math.ceil(columns / 32)
    return tiles * _TT_TILE_BYTES[dtype]


def _quantizable_frozen_weights(model) -> dict[str, torch.nn.Parameter]:
    """Find frozen matmul/linear RHS tensors without architecture names."""

    modules = dict(model.named_modules())
    output = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad or not name.endswith(".weight"):
            continue
        module_path = name.rsplit(".", 1)[0]
        module = modules.get(module_path)
        if module is None:
            continue
        # Transformers Conv1D is intentionally identified by its public class
        # semantic so this loader does not import a model-family implementation.
        if isinstance(module, torch.nn.Linear) or type(module).__name__ == "Conv1D":
            output[name] = parameter
    return output


def _load_override_config(value) -> dict[str, str]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    text = str(value)
    if text in {"bfp_bf4", "bfp_bf8", "bf16"}:
        return {"default": text}
    with Path(text).open(encoding="utf-8") as source:
        return json.load(source)


def _plan_frozen_weight_dtype(model, requested: str) -> dict:
    if requested not in {"auto", "bf16", "bf8_frozen", "bf4_frozen"}:
        raise ValueError(f"unsupported memory_mode: {requested}")
    weights = _quantizable_frozen_weights(model)
    bf16_bytes = sum(_tiled_weight_bytes(value, "bf16") for value in weights.values())
    other_frozen_bytes = sum(
        parameter.numel() * parameter.element_size()
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad and name not in weights
    )
    trainable_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    budget = int(
        _P150A_ALLOCATABLE_DRAM_BYTES * _P150A_MEMORY_SAFETY_FRACTION
    )

    # Frozen weights are consumed by independently compiled forward and dX
    # graphs in the generic TT-XLA path. Reduced program inputs currently
    # coexist with the lazy BF16 XLA parameter backing, so a low-memory peak is
    # the BF16 source plus two cached physical BFP copies. This was measured at
    # the Qwen-7B allocator boundary; omitting the source copy made predicted-
    # fit BF8 jobs fail around 30 GiB. It is a capacity-derived model, not a
    # checkpoint identity route.
    def estimate(dtype: str) -> int:
        weight_bytes = sum(
            _tiled_weight_bytes(value, dtype) for value in weights.values()
        )
        return int(
            weight_bytes * _FROZEN_WEIGHT_EXECUTABLE_COPIES
            + (bf16_bytes if dtype != "bf16" else 0)
            + other_frozen_bytes
            + trainable_bytes * 4
            + _RUNTIME_MEMORY_RESERVE_BYTES
        )

    estimates = {
        dtype: estimate(dtype)
        for dtype in ("bf16", "bfp_bf8", "bfp_bf4")
    }
    from tt_finetune.runtime.physical_memory_policy import allocator_driven_public_training
    if requested == "auto" and allocator_driven_public_training():
        selected = "bf16"
        reason = "public allocator-driven training preserves BF16; actual allocator determines fit"
    elif requested == "bf16":
        selected = "bf16"
        reason = "explicit BF16 memory contract"
    elif requested == "bf8_frozen":
        selected = "bfp_bf8"
        reason = "explicit BF8 frozen-weight memory contract"
    elif requested == "bf4_frozen":
        selected = "bfp_bf4"
        reason = "explicit BF4 frozen-weight memory contract"
    elif estimates["bf16"] <= budget:
        selected = "bf16"
        reason = "estimated BF16 execution state fits the guarded P150a budget"
    elif estimates["bfp_bf8"] <= budget:
        selected = "bfp_bf8"
        reason = "BF16 estimate exceeds the guarded budget; BF8 estimate fits"
    else:
        # Prefer a deterministic mixed native representation over reducing
        # every frozen weight to BF4. Start from BF8 and lower the largest
        # ordinary frozen matmul tensors only until the guarded budget fits.
        # The output embedding/head is retained at BF8 where it can be
        # identified semantically; logits are particularly sensitive and it
        # is unnecessary to spend that quality budget first.
        output_module = (
            model.get_output_embeddings()
            if hasattr(model, "get_output_embeddings")
            else None
        )
        modules = dict(model.named_modules())
        candidates = []
        for name, parameter in weights.items():
            module = modules.get(name.rsplit(".", 1)[0])
            if module is output_module:
                continue
            saving = (
                _tiled_weight_bytes(parameter, "bfp_bf8")
                - _tiled_weight_bytes(parameter, "bfp_bf4")
            ) * _FROZEN_WEIGHT_EXECUTABLE_COPIES
            candidates.append((int(saving), name))
        mixed_dtypes = {name: "bfp_bf8" for name in weights}
        mixed_estimate = estimates["bfp_bf8"]
        for saving, name in sorted(candidates, key=lambda item: (-item[0], item[1])):
            if mixed_estimate <= budget:
                break
            mixed_dtypes[name] = "bfp_bf4"
            mixed_estimate -= saving
        if mixed_estimate <= budget:
            selected = "mixed_bfp_bf8_bf4"
            estimates[selected] = int(mixed_estimate)
            reason = (
                "BF16 and full BF8 exceed the guarded budget; a "
                "geometry-driven BF8/BF4 frozen-weight mix fits"
            )
        else:
            selected = "bfp_bf4"
            reason = (
                "BF16, BF8, and the guarded BF8/BF4 mix exceed the budget; "
                "using the explicit lowest-memory native BF4 contract"
            )
            mixed_dtypes = {}
    return {
        "requested_mode": requested,
        "selected_weight_dtype": selected,
        "selection_reason": reason,
        "quantizable_tensor_count": len(weights),
        "quantizable_parameter_count": sum(value.numel() for value in weights.values()),
        "logical_bf16_weight_bytes": bf16_bytes,
        "other_frozen_logical_bytes": other_frozen_bytes,
        "trainable_logical_bytes": trainable_bytes,
        "guarded_dram_budget_bytes": budget,
        "allocatable_dram_bytes": _P150A_ALLOCATABLE_DRAM_BYTES,
        "estimated_execution_bytes": estimates,
        "executable_frozen_weight_copy_factor": _FROZEN_WEIGHT_EXECUTABLE_COPIES,
        "runtime_reserve_bytes": _RUNTIME_MEMORY_RESERVE_BYTES,
        "bf16_source_retained_in_reduced_modes": selected != "bf16",
        "automatic_weight_dtypes": (
            mixed_dtypes
            if selected == "mixed_bfp_bf8_bf4"
            else {name: selected for name in weights}
            if selected != "bf16"
            else {}
        ),
        "weights": weights,
    }


def _resolved_weight_overrides(model, automatic: dict, user_value) -> dict[str, str]:
    resolved = {}
    selected = automatic["selected_weight_dtype"]
    # User memory-policy overrides refine the same frozen matmul-weight set
    # admitted by the automatic planner.  In particular, ``default`` must not
    # mean every ``*.weight`` in the PEFT-wrapped model: that would annotate
    # LoRA parameters too and freeze their XLA storage through parametrization.
    eligible_names = set(automatic["weights"])
    if selected != "bf16":
        resolved.update(automatic.get("automatic_weight_dtypes", {}))
    user = _load_override_config(user_value)
    if user:
        default = user.pop("default", None)
        if default is not None:
            for name in eligible_names:
                resolved[name] = default
        for pattern, dtype in user.items():
            matches = [name for name in eligible_names if fnmatch(name, pattern)]
            if not matches:
                warnings.warn(
                    f"Weight dtype override pattern {pattern!r} matched no "
                    "eligible frozen matmul weights"
                )
            for name in matches:
                resolved[name] = dtype
    return resolved


def _is_trainable_param(model: torch.nn.Module, param_path: str) -> bool:
    """Look up a parameter by its pre-parametrize dotted path and return whether it's trainable.

    After register_parametrization the original lives at
    `<path-without-.weight>.parametrizations.<weight-name>.original`, so we try
    that location first and fall back to the original path.
    """
    module_path, param_name = param_path.rsplit(".", 1)
    try:
        module = model.get_submodule(module_path)
    except AttributeError:
        return False
    param = None
    if hasattr(module, "parametrizations") and param_name in getattr(module.parametrizations, "_modules", {}):
        param = getattr(module.parametrizations[param_name], "original", None)
    if param is None:
        param = getattr(module, param_name, None)
    return isinstance(param, torch.nn.Parameter) and param.requires_grad


def _xla_compiler_options(compile_options: dict) -> dict:
    """Translate TT backend options to the PJRT/TT-MLIR option surface."""

    output = {"enable_const_eval": compile_options["enable_const_eval"]}
    if "experimental_weight_dtype" in compile_options:
        output["experimental_weight_dtype"] = compile_options[
            "experimental_weight_dtype"
        ]
    if compile_options.get(
        "experimental_enable_dram_space_saving_optimization", False
    ):
        # PJRT's public spelling uses hyphens (the Python backend option
        # retains its established underscore spelling).
        output[
            "experimental-enable-dram-space-saving-optimization"
        ] = True
    return output


def _source_capture_lora_input_dropout_candidate(config) -> bool:
    """The actual Native Source worker's existing precision/RNG flag policy."""
    return config.adapter_type == 'lora' and float(config.lora_dropout) > 0


def _source_module_training_dtype(config: TrainingConfig) -> torch.dtype:
    """Actual original module .to(dtype) contract, shared by metadata preflight.

    Local IA3/LoRA precision restoration remains at its original caller; this
    contract describes base/module roots and never overrides those exceptions.
    """
    return config.torch_dtype()


def _finalize_training_dtype(model, config: TrainingConfig) -> None:
    """Cast ordinary models without corrupting backend-owned FP32 buffers."""

    if config.training_model_type not in {"lora", "peft"}:
        model.to(_source_module_training_dtype(config))


def get_model(config: TrainingConfig, device: torch.device, compile_model: bool = True):
    # This will be replaced with forge models loader, we should add adapter functions to modify the model as needed

    # Load a model
    load_kwargs = {
        "use_cache": False,
        "low_cpu_mem_usage": True,
        "revision": config.model_revision,
        "trust_remote_code": config.trust_remote_code,
    }
    if config.attn_implementation:
        load_kwargs["attn_implementation"] = config.attn_implementation
    if device.type == "cuda":
        # Stream weights directly to GPU to avoid CPU RAM spikes during load.
        load_kwargs["device_map"] = device

    from tt_finetune.runtime.dense_host_loading import (
        bounded_bf16_checkpoint_parameters, bounded_bf16_loading_allowed,
    )
    from tt_finetune.runtime.pretrained_loading import load_pretrained_causal_model
    if bounded_bf16_loading_allowed(config, device):
        # Keep historical FP32 construction (including unsaved positional
        # tables) and FP32 PEFT initialization. Only loaded base parameter
        # storage is narrowed, before the ordinary final model.to(BF16).
        with bounded_bf16_checkpoint_parameters() as host_loading:
            model = load_pretrained_causal_model(
                AutoModelForCausalLM.from_pretrained, config.model_name, **load_kwargs)
        model._tt_host_base_loading = dict(host_loading)
    else:
        model = load_pretrained_causal_model(
            AutoModelForCausalLM.from_pretrained, config.model_name, **load_kwargs)

    if config.use_tt and config.trust_remote_code:
        from tt_finetune.runtime.legacy_training_compat import (
            install_legacy_training_call_compatibility,
        )
        install_legacy_training_call_compatibility(
            model, enabled=True, explicit_attention_backend=config.attn_implementation,
        )

    if config.use_tt:
        model._tt_functional_causal_mask_builders = (
            _install_functional_causal_mask_builders(model)
        )
        model._tt_functional_fused_qkv_splitters = (
            _install_functional_fused_qkv_splitters(model)
        )
        from tt_finetune.runtime.training_dropout import (
            config_has_training_dropout,
            instantiated_has_training_dropout,
        )

        if (
            instantiated_has_training_dropout(model)
            and hasattr(model, "set_attn_implementation")
            and not config.attn_implementation
        ):
            # Opaque SDPA dropout consumes backend RNG internally.  Eager
            # attention exposes the same semantic dropout through F.dropout,
            # where the production loop supplies deterministic device-data
            # masks keyed by micro-step.
            needs_explicit_attention_dropout = True
            if config.lora_backend == 'native_experimental':
                from tt_finetune.runtime.dense_attention_semantics import (
                    observed_model_attention_dropout,
                )
                try:
                    needs_explicit_attention_dropout = observed_model_attention_dropout(model)
                except (ValueError, KeyError, NotImplementedError):
                    # Unknown observation preserves the historical spelling;
                    # it is NOT zero-dropout evidence or native admission.
                    # Complete native consumer gates still fail closed later.
                    pass
            if needs_explicit_attention_dropout:
                model.set_attn_implementation("eager")

    ia3_fp32_state = None

    # Apply training specific modifications
    # Apply LoRA if rank is specified
    if config.training_model_type in {"lora", "peft"}:
        initial_adapter_path = getattr(config, "initial_adapter_path", None)
        if initial_adapter_path:
            adapter_name = getattr(
                config, "initial_adapter_name", "default"
            )
            if adapter_name != "default":
                raise NotImplementedError(
                    "continued training materializes the selected adapter as "
                    "the default PEFT adapter; select a named adapter in the "
                    "public adapter lifecycle before compiling"
                )
            model = PeftModel.from_pretrained(
                model,
                initial_adapter_path,
                adapter_name=adapter_name,
                is_trainable=True,
            )
            model._tt_initial_adapter_report = {
                "path": str(initial_adapter_path),
                "name": adapter_name,
                "trainable_parameter_count": sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ),
                "loaded": True,
            }
        else:
            model = _apply_peft_adapter(model, config)
        # Architecture admission must observe the configured execution dtype,
        # not the checkpoint's host-storage dtype.  Large BF16 jobs were
        # otherwise rejected as FP32 before frozen-weight memory planning had
        # a chance to select its memory representation.  The later .to(dtype)
        # remains as an idempotent safeguard for non-LoRA training modes.
        if config.adapter_type == "ia3":
            ia3_fp32_state = {
                name: parameter.detach().cpu().float().clone()
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and ".ia3_l." in name
            }
        lora_source_state={}
        if getattr(config,'_tt_native_lora_input_dropout_candidate',False)is True:
            lora_source_state={name:parameter.detach()for name,parameter in model.named_parameters()
                if parameter.requires_grad and any(part in name for part in('.lora_A.','.lora_B.'))}
        model.to(_source_module_training_dtype(config))
        if lora_source_state:
            for name,parameter in model.named_parameters():
                if name in lora_source_state:
                    # Preserve actual PEFT precision/words; no BF16 roundtrip
                    # or duplicate frozen model. The held detach keeps the
                    # original trainable storage alive across Module.to().
                    parameter.data=lora_source_state[name].to(device=parameter.device)
        if bounded_bf16_loading_allowed(config, device):
            from tt_finetune.runtime.host_frozen_base import place_frozen_cpu_base

            # Before architecture discovery captures detached weight views.
            # Only immutable CPU base storage may become reclaimable; fitting
            # models keep their exact original storage and create no files.
            directory = Path(config.project_dir) / "host_frozen_base"
            reserve = getattr(config, "_tt_native_frozen_base_placement_reserve_bytes", None)
            if reserve is None:
                place_frozen_cpu_base(model, directory)
            else:
                place_frozen_cpu_base(model, directory, reserve_bytes=reserve)
        if config.adapter_type == "ia3":
            # IA3 vectors initialize at one.  BF16's spacing there is 1/128,
            # so ordinary 1e-4-scale AdamW updates can round away forever.
            # PEFT explicitly casts the scaled activation/result back to the
            # incoming dtype, making FP32 adapter vectors a local optimizer
            # precision policy rather than a base-model precision change.
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and ".ia3_l." in name:
                    parameter.data = ia3_fp32_state[name].to(
                        device=parameter.device,
                        dtype=torch.float32,
                    )
        lora_backend = getattr(config, "lora_backend", "auto")
        streamed_candidate = None
        numerical_declines = []
        if lora_backend == "native_experimental" and config.adapter_type in("lora","ia3"):
            from tt_finetune.runtime.dense_attention_backend_policy import select_native_softcap_backend
            # A registered SDPA interface can silently ignore an actually
            # forwarded softcap. Select its proved eager consumer deliberately,
            # with provenance; never override an explicit user backend or use
            # a model name/config attribute as numerical/admission evidence.
            select_native_softcap_backend(model, explicit_backend=config.attn_implementation)
            from tt_finetune.integration.dense_public import plan_public_native_candidate
            streamed_candidate = plan_public_native_candidate(model,config,declines=numerical_declines)
            if streamed_candidate is None:
                model._tt_native_numerical_declines = tuple(numerical_declines)
        if getattr(config, "_tt_require_streamed_memory_contract", False):
            from tt_finetune.runtime.streamed_memory_admission import require_streamed_memory_owner
            # BEFORE any generic installation/whole-model device transfer.
            # Static storage intent cannot establish the actual consumers.
            require_streamed_memory_owner(streamed_candidate,
                declines=getattr(model, "_tt_native_numerical_declines", ()))
        if getattr(config, "_tt_native_dense_layerwise", None) is not None:
            from tt_finetune.errors import NativeNumericalOwnerDeclined
            from tt_finetune.integration.dense_public import DENSE_STREAMED_IMPLEMENTATION

            if (streamed_candidate is None or not streamed_candidate[1].admitted
                    or streamed_candidate[0].plan.selection("transformer_stack").implementation
                    != DENSE_STREAMED_IMPLEMENTATION):
                raise NativeNumericalOwnerDeclined("Loaded model has no eligible dense Layerwise numerical owner. "
                                                  f"Observed declines: {tuple(numerical_declines)!r}")
        if streamed_candidate is not None:
            architecture_report,resident_admission = streamed_candidate
            model._tt_architecture_report = architecture_report
            model._tt_public_resident_admission = resident_admission
        elif lora_backend == "auto" and config.adapter_type == "lora":
            from tt_finetune.integration import plan_and_install_architecture

            architecture_report = plan_and_install_architecture(
                model,
                rank=int(config.lora_r),
                batch_size=int(config.batch_size),
                sequence_length=int(config.max_length),
                requested_attention_backend=str(getattr(
                    config, "tt_attention_backend", "auto"
                )),
                requested_moe_backend=str(getattr(
                    config, "tt_moe_backend", "auto"
                )),
                attention_query_chunk_tokens=int(getattr(
                    config, "tt_attention_query_chunk_tokens", 128
                )),
            )
            from tt_finetune.runtime import public_resident_admission

            resident_admission = public_resident_admission(
                config, architecture_report.plan
            )
            architecture_report = replace(
                architecture_report,
                executor_backend=resident_admission.backend,
                executor_fallback_reason=(
                    None
                    if resident_admission.admitted
                    else resident_admission.reason
                ),
            )
            model._tt_architecture_report = architecture_report
            model._tt_public_resident_admission = resident_admission
            if initial_adapter_path:
                from tt_finetune.integration.sparse_adapter_io import (
                    load_sparse_moe_adapter_extension,
                )

                sparse_adapter_report = load_sparse_moe_adapter_extension(
                    model, initial_adapter_path
                )
                model._tt_sparse_adapter_report = sparse_adapter_report
                model._tt_initial_adapter_report["sparse_moe_extension"] = (
                    sparse_adapter_report.to_dict()
                )
        elif lora_backend == "native_experimental":
            if config.adapter_type != "lora":
                raise ValueError(
                    "native_experimental is a LoRA-only backend"
                )
            from tt_finetune.integration import (
                install_native_grouped_lora_blocks,
                install_scalable_native_projection_backward,
            )

            scalable_full_projection = bool(getattr(
                config, "lora_scalable_full_projection", False
            ))
            if scalable_full_projection:
                # Scalable projection ownership is the proven fail-closed
                # path for arbitrary all-linear topologies.  Do not silently
                # widen it to the resident full-MLP owner: that owner has a
                # stricter multi-invocation lifecycle contract and is admitted
                # only when it was explicitly requested.  This keeps the
                # public rsLoRA path architecture-semantic while preserving a
                # native owner for every individually compatible projection.
                resident_mlp = bool(getattr(
                    config, "lora_resident_full_mlp_backward", False
                ))
                if resident_mlp:
                    grouped_mlp_report = install_native_grouped_lora_blocks(
                        model,
                        backend="native_experimental",
                        native_forward=True,
                        native_backward=True,
                        full_native_tail=True,
                        grouped_native_tail=True,
                        native_packing=False,
                        direct_logical=True,
                        resident_mlp_forward=True,
                        resident_full_mlp_backward=True,
                        install_mlp=True,
                        install_attention=False,
                    )
                    model._tt_native_grouped_mlp_install_report = (
                        grouped_mlp_report
                    )

                def scalar_projection(path, module):
                    if resident_mlp:
                        parent_path, _, child_name = path.rpartition(".")
                        if child_name != "o_proj" or not parent_path:
                            return False
                        parent = model.get_submodule(parent_path)
                        return all(
                            hasattr(parent, role)
                            for role in (
                                "q_proj", "k_proj", "v_proj", "o_proj"
                            )
                        ) and parent.o_proj is module
                    return True

                native_report = install_scalable_native_projection_backward(
                    model,
                    own_frozen_base=True,
                    strict_native=bool(getattr(
                        config, "lora_scalable_projection_strict", False
                    )),
                    path_filter=scalar_projection,
                )
                model._tt_native_lora_install_report = native_report
                if native_report.installed_count == 0:
                    raise RuntimeError(
                        "scalable full projection qualification installed no "
                        "native owner"
                    )
                # Q/K-normalized attention can compose directly with the
                # already-owned Q/K/V projections.  Its per-bucket arenas are
                # created lazily from physical tensor geometry, so the user's
                # context ceiling remains independent of deterministic data
                # buckets and no sequence-specific owner is installed.
                from tt_finetune.integration import (
                    install_native_composed_attention,
                )

                composed_report = install_native_composed_attention(
                    model,
                    sequence_length=int(config.max_length),
                    dynamic_sequence=True,
                )
                model._tt_native_composed_attention_install_report = (
                    composed_report
                )
                # This path is an explicit projection-owner experiment.  It
                # must not also install the grouped MLP/attention boundaries,
                # because overlapping module ownership would make the actual
                # executor impossible to audit.
                resident_attention = False
            else:
                resident_mlp = bool(
                    getattr(config, "lora_resident_full_mlp_backward", False)
                )
                resident_attention = bool(
                    getattr(
                        config,
                        "lora_resident_output_attention_backward",
                        False,
                    )
                )
                native_report = install_native_grouped_lora_blocks(
                    model,
                    backend="native_experimental",
                    # The accepted Blackhole path reads the ordinary logical
                    # PEFT tensors directly.  It avoids the padded rank-64
                    # packing dispatch and uses the exact native dX/dA tail.
                    native_forward=True,
                    native_backward=True,
                    full_native_tail=True,
                    grouped_native_tail=True,
                    native_packing=False,
                    direct_logical=True,
                    resident_mlp_forward=resident_mlp,
                    resident_full_mlp_backward=resident_mlp,
                    # A resident-MLP plan owns only the MLP boundary.  Do not
                    # silently widen it to the older grouped K/V attention
                    # experiment: that changes attention numerics and makes a
                    # supposedly MLP-only exactness qualification impossible
                    # to attribute.  The explicit resident-attention plan
                    # installs its own complete attention owner below.
                    install_attention=not (
                        resident_attention or resident_mlp
                    ),
                )
                model._tt_native_lora_install_report = native_report

            if resident_attention:
                from tt_finetune.integration import (
                    install_resident_attention_backward,
                )

                attention_report = install_resident_attention_backward(
                    model,
                    sequence_length=int(config.max_length),
                    native_backward=True,
                    full_block_backward=True,
                    native_projection_backward=True,
                    native_output_attention_backward=True,
                )
                model._tt_resident_attention_install_report = (
                    attention_report
                )
                if attention_report.installed_count == 0:
                    warnings.warn(
                        "resident output+attention requested, but no exact "
                        "module shape was installable; using generic PEFT "
                        "attention backward"
                    )
                elif attention_report.fallbacks:
                    warnings.warn(
                        "some resident output+attention modules fell back "
                        "to the previous exact attention path: "
                        f"{attention_report.fallbacks}"
                    )
            if native_report.installed_count == 0:
                warnings.warn(
                    "native_experimental LoRA requested, but no exact native "
                    "owner was installable"
                )
            elif scalable_full_projection:
                warnings.warn(
                    "native_experimental scalable full-projection ownership "
                    "is a qualification-only path. Unsupported runtime "
                    "geometries fail closed; use lora_backend='generic' for "
                    "the unrestricted safe path."
                )
            else:
                warnings.warn(
                    "native_experimental grouped LoRA backward is currently "
                    "validated bit-exact only for 128 flattened tokens. "
                    "Unsupported token-tile grids fail closed; use "
                    "lora_backend='generic' for unrestricted shapes."
                )
        elif lora_backend not in {"auto", "generic"}:
            raise ValueError(
                "lora_backend must be auto, generic, or "
                "native_experimental"
            )
    elif config.training_model_type == "adapters":
        _apply_adapters(model, config)
    elif config.training_model_type in {
        "token_rows",
        "token_rows_output_tied",
    }:
        _apply_token_rows(model, config)
        if config.training_model_type == "token_rows_output_tied":
            model.get_input_embeddings().new_delta.requires_grad_(False)
        if getattr(config,"initial_adapter_path",None):
            from tt_finetune.runtime.native_token_rows import load_row_artifact
            from tt_finetune.config import TokenRowsConfig
            load_row_artifact(model,config.initial_adapter_path,config=TokenRowsConfig(config.token_contract_path,
                token_row_mode="output_tied"if config.training_model_type=="token_rows_output_tied"else"joint"))
        model.to(_source_module_training_dtype(config))
        if (config.use_tt and getattr(config,'lora_backend','auto')=='native_experimental'
                and getattr(config,'_tt_native_trainable_module_candidate',False)is True):
            from tt_finetune.runtime.native_token_rows import plan_token_row_source
            plan_token_row_source(model,config)
    else:
        warnings.warn(
            f"Unknown training_model_type '{config.training_model_type}'; "
            "falling back to full fine-tuning (all parameters trainable)."
        )
        for param in model.parameters():
            param.requires_grad = True

    if config.use_tt and not getattr(model,'_tt_dense_native_dropout_owned',False) and (
        config_has_training_dropout(model.config)
        or float(getattr(config, "lora_dropout", 0.0)) > 0.0
    ):
        from tt_finetune.runtime.training_dropout import (
            install_explicit_training_dropout,
        )

        install_explicit_training_dropout(
            model,
            batch_size=int(config.batch_size),
            sequence_length=int(config.max_length),
        )

    if config.gradient_checkpointing:
        from tt_finetune.runtime.native_checkpointing import configure_model_checkpointing

        # Native owns rematerialization and source RNG. Framework checkpoint
        # wrapping would create a second independent execution policy.
        configure_model_checkpointing(model, config)

    # PEFT models were converted before backend installation above.  Do not
    # blanket-cast them a second time: native owners deliberately register a
    # small number of FP32 reduction/checkpoint buffers after that first cast.
    # A second ``Module.to(dtype)`` silently changed those buffers to BF16 and
    # made the public full-model graph disagree with the already-qualified
    # isolated owner ABI.  Non-PEFT modes still need their ordinary final cast.
    _finalize_training_dtype(model, config)
    if config.adapter_type == "ia3" and ia3_fp32_state is not None:
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and ".ia3_l." in name:
                parameter.data = ia3_fp32_state[name].to(
                    device=parameter.device,
                    dtype=torch.float32,
                )
    resident_public_execution = bool(
        getattr(
            getattr(model, "_tt_public_resident_admission", None),
            "admitted",
            False,
        )
    )
    if config.use_tt and not resident_public_execution:
        model.to(device)

    # The memory planner chooses reduced precision only for frozen
    # linear/matmul weights.
    # LoRA and every other trainable tensor retain the configured training
    # dtype. Per-tensor annotations must be registered before torch.compile so
    # the custom_call is visible to TT-MLIR.
    memory_plan = None
    resolved_overrides = {}
    if config.use_tt and not resident_public_execution:
        memory_plan = _plan_frozen_weight_dtype(
            model, getattr(config, "memory_mode", "auto")
        )
        resolved_overrides = _resolved_weight_overrides(
            model,
            memory_plan,
            getattr(config, "weight_dtype_overrides", None),
        )
    if config.use_tt and not resident_public_execution and resolved_overrides:
        from tt_finetune.runtime.frozen_weight_storage import annotate_frozen_weight_storage

        applied, storage_contract = annotate_frozen_weight_storage(
            model, memory_plan["weights"], resolved_overrides
        )
        memory_plan["frozen_storage_contract"] = storage_contract

        # register_parametrization does `set_(original, original)` internally,
        # which freezes XLA storage. If the target is trainable, the optimizer
        # later fails with "cannot mutate tensors with frozen storage" on the
        # first in-place update. Fail loudly here with an actionable message.
        trainable_hits = [name for name, _ in applied if _is_trainable_param(model, name)]
        if trainable_hits:
            raise RuntimeError(
                "weight_dtype_overrides matched trainable parameters, which is "
                "unsupported during training on XLA (torch parametrize freezes "
                "their storage and optimizer.step() will fail). Restrict the "
                "config to frozen weights only.\nOffending parameters:\n  - " + "\n  - ".join(trainable_hits)
            )
        memory_plan["applied_tensor_count"] = len(applied)
        memory_plan["applied_dtype_counts"] = {
            dtype: sum(1 for _, value in applied if value == dtype)
            for dtype in sorted({value for _, value in applied})
        }
    if memory_plan is not None:
        if "frozen_storage_contract" not in memory_plan:
            from tt_finetune.runtime.frozen_weight_storage import frozen_storage_contract
            memory_plan["frozen_storage_contract"] = frozen_storage_contract(
                model, memory_plan["weights"], {}
            )
        memory_plan.pop("weights", None)
        memory_plan.pop("automatic_weight_dtypes", None)
        memory_plan.setdefault("applied_tensor_count", 0)
        memory_plan.setdefault("applied_dtype_counts", {})
        memory_plan["numerical_contract"] = (
            memory_plan["frozen_storage_contract"]["numerical_contract"]
            if "frozen_storage_contract" in memory_plan else "bf16_exact"
        )
        model._tt_memory_mode_report = memory_plan

    native_owner_lazy_xla = bool(
        config.training_model_type in {"lora", "peft"}
        and getattr(config, "lora_backend", "auto")
        == "native_experimental"
        and getattr(config, "lora_scalable_full_projection", False)
    )
    if native_owner_lazy_xla:
        # The scalable projection and composed-attention owners already emit
        # TT-Lang/TT-Metal custom calls.  Embedding their list-valued DPS ABI
        # inside a second whole-model Dynamo graph currently fails while
        # destructuring a single custom-call result.  Running the surrounding
        # PyTorch/XLA graph lazily avoids that duplicate frontend without
        # changing either the native owner programs or the emitted StableHLO.
        # This is an explicit experimental execution family, not a silent
        # safe-path substitution.
        model._tt_execution_model_state = "native_owner_lazy_xla"

    if (
        config.use_tt
        and compile_model
        and not resident_public_execution
        and not native_owner_lazy_xla
    ):
        import torch_xla

        reduced_frozen_weights = bool(
            memory_plan is not None
            and memory_plan.get("frozen_storage_contract", {}).get(
                "has_reduced_frozen_storage", False
            )
        )
        # Keep frozen parameter transfers lazy until the compiled program can
        # request their final physical layouts. A global step marker in batch
        # preparation would otherwise materialize every parameter first in the
        # default tiled BF16 layout, forcing persistent BFP/row-major program
        # inputs to coexist with a full duplicate model.
        config.tt_selective_input_materialization = reduced_frozen_weights
        compile_options = {
            "tt_enable_torch_fx_fusion_pass": (
                config.tt_enable_torch_fx_fusion_pass
            ),
            "tt_legacy_compile": True,
            "tt_use_aot_autograd": False,
            # Const-eval retains its converted outputs for the executable
            # lifetime. A training step is split into several independently
            # compiled programs, so retaining multi-gigabyte frozen weights in
            # each program defeats the single-card block-float memory mode.
            # Reduced frozen weights instead enter every program as persistent
            # BFP PJRT inputs: ensure_layout packs each backing tensor once and
            # subsequent programs reuse that tensor. Ordinary BF16 execution
            # keeps the established const-eval behavior.
            "enable_const_eval": (
                config.enable_const_eval and not reduced_frozen_weights
            ),
        }
        if config.experimental_weight_dtype:
            compile_options["experimental_weight_dtype"] = config.experimental_weight_dtype
        if getattr(config, "memory_mode", "auto") != "bf16":
            # Enables TTNN lifetime reuse for large generic graphs. This pass
            # does not change arithmetic; it only shortens DRAM buffer lives.
            compile_options[
                "experimental_enable_dram_space_saving_optimization"
            ] = True

        # ``torch.compile(..., options=...)`` configures the Python TT backend
        # (legacy/AOT selection and FX passes), but TT-MLIR compilation happens
        # later through torch-xla's lazy graph executor.  Compiler options that
        # control TT-MLIR must therefore also be installed on torch-xla.  In
        # particular, merely placing ``enable_const_eval=False`` in the Dynamo
        # options dict left const-eval enabled and retained one converted copy
        # of every multi-gigabyte frozen-weight pack per executable.
        xla_compile_options = _xla_compiler_options(compile_options)
        torch_xla.set_custom_compile_options(xla_compile_options)
        if memory_plan is not None:
            memory_plan["xla_compile_options"] = dict(xla_compile_options)
        from tt_finetune.runtime.exported_output_contract import install_tt_exported_output_contract
        from tt_finetune.runtime.rotary_compiler_lowering import install_tt_rotary_compiler_lowering

        model._tt_exported_output_abi_report = install_tt_exported_output_contract()
        model._tt_rotary_compiler_lowering_report = install_tt_rotary_compiler_lowering(model)
        model = torch.compile(model, backend="tt", options=compile_options)

    if resident_public_execution:
        # The worker consumes the host PEFT module exactly once to construct
        # the packed resident ABI.  Moving or compiling it here would create a
        # duplicate generic graph and make exact checkpoint restoration occur
        # after packing instead of before it.
        model._tt_execution_model_state = "host_pending_resident_pack"

    return model


def _apply_peft_adapter(model, config: TrainingConfig):
    if config.adapter_type == "ia3":
        target_modules = config.lora_target_modules
        feedforward_modules = config.ia3_feedforward_modules
        if config.lora_layers_to_transform is not None:
            from tt_finetune.architecture import describe_model
            from tt_finetune.targeting import select_ia3_layer_targets

            architecture, weights = describe_model(model, dtype="bfloat16")
            target_modules, feedforward_modules = select_ia3_layer_targets(model, architecture, weights,
                targets=target_modules, feedforward=feedforward_modules,
                layers=config.lora_layers_to_transform, pattern=config.lora_layers_pattern)
        elif getattr(config, "_tt_native_projection_expression_candidate", False):
            from transformers.pytorch_utils import Conv1D

            from blackhole_training.preflight_lora import resolve_targets
            from tt_finetune.architecture import describe_model

            _, weights = describe_model(model, dtype="bfloat16")
            eligible = {name: module for name, module in model.named_modules()
                        if isinstance(module, (nn.Linear, Conv1D))}
            target_modules, _ = resolve_targets(target_modules, eligible, weights)
            feedforward_modules, _ = resolve_targets(feedforward_modules, eligible, weights)
        return get_peft_model(
            model,
            IA3Config(
                target_modules=target_modules,
                feedforward_modules=feedforward_modules,
                task_type=config.lora_task_type,
                modules_to_save=config.lora_modules_to_save,
                init_ia3_weights=config.init_ia3_weights,
            ),
        )
    if config.adapter_type != "lora":
        raise ValueError(
            f"unsupported PEFT adapter_type={config.adapter_type!r}"
        )

    # When unfreeze_embeddings is enabled, use modules_to_save to also train
    # the embedding layer alongside LoRA adapters. This is needed for models
    # like Falcon3 that have limited language coverage - unfreezing embeddings
    # allows the model to adapt token representations for unseen languages.
    modules_to_save = config.lora_modules_to_save
    if getattr(config, "unfreeze_embeddings", False):
        modules_to_save = sorted(set((modules_to_save or []) + ["embed_tokens"]))

    target_modules = (
        "all-linear"
        if config.lora_target_modules == ["all-linear"]
        else config.lora_target_modules
    )
    from tt_finetune.targeting import AUTO_TARGET_POLICIES

    if config.lora_layers_to_transform is not None:
        from tt_finetune.architecture import describe_model
        from tt_finetune.capabilities import _resolve_targets
        from tt_finetune.targeting import select_canonical_layer_targets

        architecture, mapping = describe_model(model, dtype="bfloat16")
        target_modules = sorted(select_canonical_layer_targets(
            _resolve_targets(model, target_modules, mapping), mapping,
            config.lora_layers_to_transform, layer_count=architecture.layer_count,
        ))
    elif len(config.lora_target_modules) == 1 and config.lora_target_modules[0] in AUTO_TARGET_POLICIES:
        from tt_finetune.capabilities import _resolve_targets

        # Use the same discovered projection paths as public inspection and PEFT export.
        target_modules = sorted(_resolve_targets(model, config.lora_target_modules))
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=target_modules,
        task_type=config.lora_task_type,
        lora_dropout=config.lora_dropout,
        bias=config.lora_bias,
        modules_to_save=modules_to_save,
        use_rslora=config.lora_use_rslora,
        use_dora=config.lora_use_dora,
        layers_to_transform=config.lora_layers_to_transform,
        layers_pattern=config.lora_layers_pattern,
        init_lora_weights=config.lora_init_weights,
    )
    if config.lora_layers_to_transform is not None and config.lora_layers_pattern is not None:
        from copy import copy
        from peft.tuners.tuners_utils import check_target_module_exists

        pattern_check = copy(lora_config)
        pattern_check.target_modules = {name.rsplit(".", 1)[-1] for name in target_modules}
        if any(check_target_module_exists(pattern_check, name) is not True for name in target_modules):
            raise ValueError("LoRA layers_pattern does not identify the selected decoder layers")

    return get_peft_model(model, lora_config)


def _apply_lora(model, config: TrainingConfig):
    """Backward-compatible private alias."""

    return _apply_peft_adapter(model, config)


class TrainableTailEmbedding(nn.Module):
    def __init__(self, embedding: nn.Embedding, base_vocab_size: int):
        super().__init__()
        self.base_weight = nn.Parameter(
            embedding.weight.detach(),
            requires_grad=False,
        )
        self.new_delta = nn.Parameter(
            torch.zeros_like(embedding.weight[base_vocab_size:])
        )
        self.base_vocab_size = base_vocab_size
        self.padding_idx = embedding.padding_idx

    @property
    def weight(self):
        return self.base_weight

    def forward(self, input_ids):
        base_embeddings = F.embedding(
            input_ids,
            self.base_weight,
            padding_idx=self.padding_idx,
        )
        relative_ids = (input_ids - self.base_vocab_size).clamp(
            min=0,
            max=self.new_delta.shape[0] - 1,
        )
        delta_embeddings = F.embedding(relative_ids, self.new_delta)
        new_token_mask = (input_ids >= self.base_vocab_size).unsqueeze(-1)
        return base_embeddings + delta_embeddings * new_token_mask


class TrainableTailLMHead(nn.Module):
    def __init__(self, linear: nn.Linear, base_vocab_size: int):
        super().__init__()
        self.base_weight = nn.Parameter(
            linear.weight.detach(),
            requires_grad=False,
        )
        new_token_count = linear.weight.shape[0] - base_vocab_size
        self.new_delta = nn.Parameter(
            torch.zeros_like(linear.weight[base_vocab_size:])
        )
        selector = torch.zeros(
            new_token_count,
            linear.weight.shape[0],
            dtype=linear.weight.dtype,
        )
        selector[:, base_vocab_size:] = torch.eye(
            new_token_count,
            dtype=linear.weight.dtype,
        )
        self.register_buffer("tail_selector", selector, persistent=False)

    @property
    def weight(self):
        return self.base_weight

    def forward(self, hidden_states):
        base_logits = F.linear(hidden_states, self.base_weight)
        delta_logits = F.linear(hidden_states, self.new_delta)
        return base_logits + torch.matmul(delta_logits, self.tail_selector)


def _apply_token_rows(model, config: TrainingConfig):
    if not config.token_contract_path:
        raise ValueError("token_contract_path is required for training_model_type=token_rows")
    contract_path = Path(config.token_contract_path)
    from tt_finetune.runtime.native_token_rows import token_contract
    identity=token_contract(contract_path)
    if getattr(config,"token_contract_sha256",identity["sha256"])not in(None,identity["sha256"]):
        raise ValueError("Token-row boundary contract changed after public preparation")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    # The pinned contract may explicitly distinguish actual added tokenizer
    # IDs from unused original model vocabulary rows. V1 bytes are unchanged.
    base_vocab_size = identity["base_vocab_size"]
    foundation_vocab_size = identity["foundation_vocab_size"]
    if model.config.vocab_size != foundation_vocab_size:
        raise ValueError(
            f"Model vocab_size={model.config.vocab_size} does not match "
            f"token contract foundation_vocab_size={foundation_vocab_size}"
        )
    if base_vocab_size >= foundation_vocab_size:
        raise ValueError("Token contract does not contain appended trainable rows")

    for parameter in model.parameters():
        parameter.requires_grad = False
    input_layer = model.get_input_embeddings()
    output_layer = model.get_output_embeddings()
    if not isinstance(input_layer, nn.Embedding) or not isinstance(output_layer, nn.Linear):
        raise TypeError(
            "token_rows currently requires nn.Embedding input and nn.Linear output modules"
        )
    model.set_input_embeddings(TrainableTailEmbedding(input_layer, base_vocab_size))
    model.set_output_embeddings(TrainableTailLMHead(output_layer, base_vocab_size))
    return model


def _apply_adapters(model, config: TrainingConfig):
    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False

    # Apply adapters
    if len(config.adapter_layers) == 0:
        adapter_layers = list(range(len(model.model.layers)))
    else:
        adapter_layers = config.adapter_layers

    for block_idx in adapter_layers:
        #### Insert first adapter
        original_layer_output = model.model.layers[block_idx].self_attn.o_proj
        adapted_layer = make_adapted_layer(original_layer_output, config)
        model.model.layers[block_idx].self_attn.o_proj = adapted_layer

        #### Insert second adapter
        original_layer_output = model.model.layers[block_idx].mlp.down_proj
        adapted_layer = make_adapted_layer(original_layer_output, config)
        model.model.layers[block_idx].mlp.down_proj = adapted_layer

    return model


def make_adapted_layer(linear, config: TrainingConfig):
    class ResidualAdapter(nn.Module):
        def __init__(self, linear, bottleneck_dim):
            super().__init__()
            self.linear = linear
            d = linear.out_features

            self.adapter = nn.Sequential(
                nn.Linear(d, bottleneck_dim),
                nn.GELU(),
                nn.Linear(bottleneck_dim, d),
            )

            # Start as identity
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)

        def forward(self, x):
            y = self.linear(x)
            return y + self.adapter(y)

    return ResidualAdapter(linear, config.adapter_bottleneck_dim)

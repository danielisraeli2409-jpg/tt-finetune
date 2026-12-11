"""Automatic execution bridge from a architecture plan to the frozen resident ABI.

The resident owner is deliberately not disguised as ordinary Hugging Face
autograd: it owns packed parameters, checkpoints, gradients, clipping and
AdamW state.  This bridge makes that ABI selectable from the canonical architecture
plan without introducing a model-name switch or changing frozen resident runtime code.
"""

from __future__ import annotations

from .dense_lora_input_dropout import dropout_state_controller

from dataclasses import dataclass, replace
import math
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .causal_lm import CausalLMDeviceEdges, CausalLMHostEdges
from tt_finetune.kernels.tt_lang_arena_page_copy import (
    build_tt_lang_arena_page_copy,
)
from .resident_engine import AdamWScalars, ResidentStackEngine, ResidentStepResult
from .segmented_resident_engine import SegmentedResidentStackEngine
from .packed_state import PackedTransformerStack, pack_transformer_stack
from .execution_planner import (
    ExecutionPlan,
    ResidentQualification,
    resident_qualification_for_plan,
)


@dataclass(frozen=True)
class ResidentBuildReport:
    semantic_fingerprint: str
    contract: str
    source_bundle: str
    descriptor_bundle: str
    source_bundle_sha256: str
    descriptor_bundle_sha256: str
    runtime_source_hash: str
    physical_plan_fingerprint: str
    public_custom_calls_per_step: int | None
    physical_programs_per_step: int | None
    physical_program_breakdown: dict[str, int] | None
    batch_size: int
    sequence_length: int
    rank: int
    packing_audit: dict[str, Any]
    host_batch_loop: bool = False
    host_gradient_materialization: bool = False
    execution_family: str = "monolithic_resident"
    partition_layer_counts: tuple[int, ...] = ()
    maximum_compiled_programs: int | None = None
    host_partition_scheduler: bool = False

    def to_dict(self) -> dict[str, Any]:
        return vars(self)


@dataclass(frozen=True)
class PublicResidentAdmission:
    """Product-level admission for the existing frozen resident ABI.

    The low-level planner only knows architecture and tensor geometry.  The
    public trainer also has to preserve optimizer, adapter, dropout and
    batching semantics.  Keeping that second gate explicit prevents the
    planner from advertising a resident plan that the worker later replaces
    with ordinary autograd.
    """

    admitted: bool
    backend: str
    reason: str

    def require_admitted(self) -> None:
        if not self.admitted:
            raise ValueError(self.reason)

    def to_dict(self) -> dict[str, Any]:
        return vars(self)


def public_resident_admission(
    config: Any,
    plan: ExecutionPlan,
    *,
    observed_layer_targets: bool = False,
    observed_lora_input_dropout: bool = False,
    observed_module_trainables: bool = False,
    observed_frozen_storage: object = None,
    observed_source_precision: object = None,
) -> PublicResidentAdmission:
    """Return whether the normal trainer can execute ``plan`` exactly.

    These checks describe the currently qualified ABI rather than a model
    identity.  Unsupported training semantics remain on the safe backend and
    receive one concrete, user-visible reason.
    """

    if plan.selected_stack_backend != "resident_exact":
        reason = plan.admission_reason
        selection = getattr(plan, "selection", None)
        if callable(selection):
            try:
                reason = selection("transformer_stack").reason
            except (KeyError, AttributeError):
                pass
        return PublicResidentAdmission(
            admitted=False,
            backend=plan.selected_stack_backend,
            reason=reason,
        )
    # Internal FP32 arithmetic does not select a full-FP32 base-model contract.
    source_storage = False
    source_fp32 = False
    checks = (
        (bool(getattr(config, "use_tt", False)), "resident execution requires a TT device"),
        (
            (str(getattr(config, "training_model_type", "")) in {"lora", "peft"}
             or (str(getattr(config,'training_model_type',''))in('token_rows','token_rows_output_tied')
                 and getattr(config,'adapter_type','lora')=='token_rows'
                 and getattr(plan,'adapter_kind','lora')=='modules'
                 and observed_module_trainables is True
                 and getattr(config,'_tt_native_trainable_module_candidate',False)is True)),
            "resident execution currently owns PEFT LoRA/rsLoRA training only",
        ),
        (
            (str(getattr(config, "adapter_type", "lora")) == "lora"or
             (str(getattr(config,'adapter_type','lora'))=='ia3'
              and getattr(plan,'adapter_kind','lora')=='ia3'
              and getattr(config,'_tt_native_projection_expression_candidate',False)is True)
             or (str(getattr(config,'adapter_type','lora'))=='token_rows'
                 and getattr(plan,'adapter_kind','lora')=='modules'
                 and observed_module_trainables is True
                 and getattr(config,'_tt_native_trainable_module_candidate',False)is True)),
            "adapter execution requires its actual source-typed numerical capability",
        ),
        (
            str(getattr(config, "dtype", "")) == "torch.bfloat16" or source_fp32,
            "resident execution requires the qualified BF16 numerical contract",
        ),
        (
            (int(getattr(config, "gradient_accumulation_steps", 1)) == 1
             or getattr(config, '_tt_native_accumulation_candidate', False) is True),
            "resident execution does not yet own multi-microbatch gradient accumulation",
        ),
        (
            type(getattr(config, "gradient_checkpointing", False)) is bool,
            "gradient_checkpointing must be boolean; Native binds its actual checkpoint/recompute owner before training",
        ),
        (
            (float(getattr(config, "lora_dropout", 0.0)) == 0.0 or
             (getattr(config,'_tt_native_lora_input_dropout_candidate',False)is True
              and observed_lora_input_dropout is True)),
            "resident LoRA dropout requires its observed source-typed projection-input capability",
        ),
        (
            (not bool(getattr(config, "lora_use_dora", False))or
             getattr(config,'_tt_native_projection_expression_candidate',False)is True),
            "DoRA is not represented by the frozen resident state ABI",
        ),
        (
            (getattr(config, "lora_plus_lr_ratio", None) is None
             or getattr(config,'_tt_native_dynamic_optimizer_candidate',False)is True),
            "LoRA+ per-matrix learning-rate groups are not represented by the frozen resident optimizer ABI",
        ),
        (
            (str(getattr(config, "lora_bias", "none")) == "none"or
             (getattr(config,'_tt_native_trainable_projection_bias_candidate',False)is True
              and str(getattr(config,'lora_bias','none'))=='lora_only')
             or(observed_module_trainables is True and str(getattr(config,'lora_bias','none'))in('all','lora_only'))),
            "trainable LoRA bias is not represented by the frozen resident state ABI",
        ),
        (
            getattr(config, "lora_modules_to_save", None) in (None, ()) or observed_module_trainables is True,
            "modules_to_save parameters are not represented by the frozen resident state ABI",
        ),
        (
            (getattr(config, "lora_layers_to_transform", None) in (None, ())
             or observed_layer_targets is True),
            "partial-layer adapter targeting requires its actual canonical trainable sites",
        ),
        (
            getattr(config, "max_grad_norm", None) is None or (type(getattr(config,"max_grad_norm",None)) in (int,float) and math.isfinite(config.max_grad_norm) and config.max_grad_norm>0),
            "resident clipping requires positive finite maximum or explicit None",
        ),
        (
            str(getattr(config, "memory_mode", "auto")) in {"auto", "bf16"} or source_storage,
            "the current resident weight ABI stores frozen weights in BF16",
        ),
        (
            getattr(config, "weight_dtype_overrides", None) is None or source_storage,
            "per-weight precision overrides are not represented by the frozen resident ABI",
        ),
        (
            getattr(config, "experimental_weight_dtype", None) is None,
            "compiler-wide reduced weight precision is not represented by the frozen resident ABI",
        ),
    )
    for accepted, reason in checks:
        if not accepted:
            return PublicResidentAdmission(False, "safe_torch_xla_autograd", reason)
    return PublicResidentAdmission(
        True,
        "resident_exact",
        ("architecture and public semantics select Native; the actual checkpoint/recompute owner must bind before training"
         if getattr(config, "gradient_checkpointing", False) else
         "architecture, geometry and public training semantics match the qualified resident ABI"),
    )


class ResidentCausalLMExecutor:
    """Narrow tokens-to-update executor for an admitted resident contract."""

    def __init__(
        self,
        *,
        plan: ExecutionPlan,
        qualification: ResidentQualification,
        packed: PackedTransformerStack,
        edges: CausalLMDeviceEdges,
        engine: ResidentStackEngine | SegmentedResidentStackEngine,
        model: nn.Module,
        packing_audit: dict[str, Any],
        source_bundle_sha256: str,
        descriptor_bundle_sha256: str,
        runtime_source_hash: str,
    ) -> None:
        self.plan = plan
        self.qualification = qualification
        self.packed = packed
        self.edges = edges
        self.engine = engine
        self.model = model
        self._requires_physical_plan_fingerprint = ("dense_adapter_abi" in packing_audit
            or 'streamed_position_semantics' in packing_audit
            or 'dense_public_bf16_nll_storage_identity' in packing_audit)
        physical_document = {
            "schema": "tt-finetune-physical-plan-v1",
            "semantic_fingerprint": plan.architecture.semantic_fingerprint,
            "rank": plan.rank,
            "batch_size": plan.batch_size,
            "sequence_length": plan.sequence_length,
            "targets": [vars(item) for item in plan.lora_targets],
            "contract": qualification.contract,
            "source_bundle_sha256": source_bundle_sha256,
            "descriptor_bundle_sha256": descriptor_bundle_sha256,
            "runtime_source_hash": runtime_source_hash,
            **(dict(adapter_kind=plan.adapter_kind,
                typed_trainables=[vars(item)for item in plan.typed_trainables],
                projection_targets=[vars(item)for item in plan.projection_targets])
                if getattr(plan,'adapter_kind','lora')!='lora'else{}),
            "public_custom_calls_per_step": engine.public_custom_calls_per_step,
            "physical_programs_per_step": engine.physical_programs_per_step,
            "physical_program_breakdown": engine.physical_program_breakdown,
            "execution_family": getattr(engine, "execution_family", (
                "segmented_resident"
                if isinstance(engine, SegmentedResidentStackEngine)
                else "monolithic_resident"
            )),
            "partition_layer_counts": list(
                getattr(engine, "partition_layer_counts", ())
            ),
            "maximum_compiled_programs": getattr(
                engine, "maximum_compiled_programs", None
            ),
        }
        if hasattr(engine, "sequence_buckets"):
            physical_document["sequence_buckets"] = list(engine.sequence_buckets)
            physical_document["context_ceiling"] = engine.max_seq_length
            if packed.abi_version=='plural_typed_matrix_parameters_v1':
                physical_document['typed_optimizer_lanes']=packed.terminal_layout().document()
                physical_document['optimizer_gradient_prefix_pages_by_lane']=[lane.gradient_plan.scratch_pages for lane in packed.typed_lanes.lanes]
            else:physical_document["optimizer_gradient_prefix_pages"] = packed.gradient_plan.scratch_pages
        if "logical_physical_sequence" in packing_audit:
            # Only a real irregular semantic ceiling adds this new identity.
            # Historical aligned checkpoint documents remain byte-identical.
            physical_document["logical_physical_sequence"]=packing_audit["logical_physical_sequence"]
            physical_document["context_ceiling"]=engine.logical_sequence_ceiling
            physical_document["physical_context_ceiling"]=engine.max_seq_length
        if "global_norm_parameter_order" in packing_audit:
            physical_document["global_norm_parameter_order"] = packing_audit["global_norm_parameter_order"]
            physical_document["global_norm_scalar_order"] = packing_audit["global_norm_scalar_order"]
        if 'streamed_position_semantics' in packing_audit:
            physical_document['streamed_position_semantics'] = packing_audit['streamed_position_semantics']
        if ('dense_adapter_abi' not in packing_audit
                and 'dense_public_bf16_nll_storage_identity' in packing_audit):
            # Selected streamed loss is part of resume identity too. Absent
            # policy leaves every existing streamed checkpoint document intact.
            physical_document['dense_public_bf16_nll_storage_identity']=packing_audit['dense_public_bf16_nll_storage_identity']
        if "dense_adapter_abi" in packing_audit:
            if 'dense_source_fp32_identity' in packing_audit:
                physical_document['dense_source_fp32_identity']=packing_audit['dense_source_fp32_identity']
            # The variable-role ABI cannot be identified by rank/page count
            # alone. Keep legacy/Qwen physical documents byte-for-byte intact.
            keys=(('dense_adapter_abi','dense_typed_optimizer_lanes','dense_projection_scales')
                if packed.abi_version=='plural_typed_matrix_parameters_v1'else
                ("dense_adapter_abi", "dense_state_regions", "dense_gradient_layout_sha256", "dense_projection_scales"))
            for key in keys:
                physical_document[key] = packing_audit[key]
            attention=packing_audit.get('dense_attention_geometry',{})
            if attention.get('backward_owner') in ('owned_bounded_eager','owned_flattened_mqa_bounded',
                                                   'owned_softcap_head_rows_bounded'):
                # Eager probability rounding and the actual mask table/window/
                # ceiling are part of checkpoint identity. Keep all existing
                # SDPA/Qwen physical documents byte-for-byte unchanged.
                physical_document['dense_eager_attention']=attention
            for key in ('dense_attention_backend_policy','dense_softcap_output','dense_input_semantics',
                        'dense_scalar_output','dense_scaled_pre_norm','dense_centered_parallel',
                        'dense_module_qk_rms','dense_functional_tied_output','dense_cached_key_scalar_identity'):
                if key in packing_audit:
                    physical_document[key]=packing_audit[key]
            if 'dense_partial_qkv' in packing_audit:
                # Two actual adapter owners, channel order and BF16 branch
                # arrival belong to checkpoint identity, not just page counts.
                # Absent for legacy/fused/separate/Qwen documents.
                physical_document['dense_partial_qkv']=packing_audit['dense_partial_qkv']
            if 'dense_native_norm_callers' in packing_audit:
                physical_document['dense_native_norm_callers']=packing_audit['dense_native_norm_callers']
            if 'dense_branch_norm_contracts' in packing_audit:
                physical_document['dense_branch_norm_contracts']=packing_audit['dense_branch_norm_contracts']
            if 'dense_numerical_contract' in packing_audit:
                physical_document['dense_numerical_contract']=packing_audit['dense_numerical_contract']
            if 'dense_adjacent_input_affine_identity' in packing_audit:
                physical_document['dense_adjacent_input_affine_identity']=packing_audit['dense_adjacent_input_affine_identity']
            if 'dense_compiled_frozen_bias_identity' in packing_audit:
                physical_document['dense_compiled_frozen_bias_identity']=packing_audit['dense_compiled_frozen_bias_identity']
            if 'dense_scaled_rms_numerical_identity' in packing_audit:
                physical_document['dense_scaled_rms_numerical_identity']=packing_audit['dense_scaled_rms_numerical_identity']
            if 'dense_affine_gated_numerical_identity' in packing_audit:
                physical_document['dense_affine_gated_numerical_identity']=packing_audit['dense_affine_gated_numerical_identity']
            if 'dense_shared_affine_numerical_identity' in packing_audit:
                physical_document['dense_shared_affine_numerical_identity']=packing_audit['dense_shared_affine_numerical_identity']
            if 'dense_centered_norm_numerical_identity' in packing_audit:
                physical_document['dense_centered_norm_numerical_identity']=packing_audit['dense_centered_norm_numerical_identity']
            if 'dense_centered_compiled_identity' in packing_audit:
                physical_document['dense_centered_compiled_identity']=packing_audit['dense_centered_compiled_identity']
            if 'dense_public_bf16_nll_storage_identity' in packing_audit:
                physical_document['dense_public_bf16_nll_storage_identity']=packing_audit['dense_public_bf16_nll_storage_identity']
            if 'dense_pre_post_norm_contracts' in packing_audit:
                physical_document['dense_pre_post_norm_contracts']=packing_audit['dense_pre_post_norm_contracts']
            if 'dense_fp32_split_position' in packing_audit:
                physical_document['dense_fp32_split_position']=packing_audit['dense_fp32_split_position']
            if 'dense_mapped_activation' in packing_audit:
                physical_document['dense_mapped_activation']=packing_audit['dense_mapped_activation']
            if 'dense_input_probe_metadata' in packing_audit:
                physical_document['dense_input_probe_metadata']=packing_audit['dense_input_probe_metadata']
            if 'dense_native_dropout' in packing_audit:
                physical_document['dense_native_dropout']=packing_audit['dense_native_dropout']
            if 'dense_frozen_lm_head' in packing_audit:
                physical_document['dense_frozen_lm_head']=packing_audit['dense_frozen_lm_head']
            if 'dense_global_causal_edges' in packing_audit:
                physical_document['dense_global_causal_edges']=packing_audit['dense_global_causal_edges']
        self.physical_plan_fingerprint = hashlib.sha256(
            json.dumps(
                physical_document, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()[:24]
        self.report = ResidentBuildReport(
            semantic_fingerprint=plan.architecture.semantic_fingerprint,
            contract=qualification.contract,
            source_bundle=qualification.source_bundle,
            descriptor_bundle=qualification.descriptor_bundle,
            source_bundle_sha256=source_bundle_sha256,
            descriptor_bundle_sha256=descriptor_bundle_sha256,
            runtime_source_hash=runtime_source_hash,
            physical_plan_fingerprint=self.physical_plan_fingerprint,
            public_custom_calls_per_step=engine.public_custom_calls_per_step,
            physical_programs_per_step=engine.physical_programs_per_step,
            physical_program_breakdown=engine.physical_program_breakdown,
            batch_size=plan.batch_size,
            sequence_length=plan.sequence_length,
            rank=plan.rank,
            packing_audit=packing_audit,
            execution_family=physical_document["execution_family"],
            partition_layer_counts=tuple(
                physical_document["partition_layer_counts"]
            ),
            maximum_compiled_programs=physical_document[
                "maximum_compiled_programs"
            ],
            host_partition_scheduler=bool(getattr(engine,"host_partition_scheduler",
                isinstance(engine, SegmentedResidentStackEngine))),
        )

    def step_tokens(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        scalars: AdamWScalars,
    ) -> ResidentStepResult:
        return self.engine.step_tokens(input_ids, labels, self.edges, scalars)

    def packed_state_dict(self) -> dict[str, Any]:
        """Materialize the canonical resident optimizer state for a checkpoint."""

        validate_boundary = getattr(self.engine, 'validate_checkpoint_boundary', None)
        if callable(validate_boundary):
            validate_boundary()
        state = {
            "format": "tt_finetune_resident_adamw_v1",
            "semantic_fingerprint": self.plan.architecture.semantic_fingerprint,
            "rank": self.plan.rank,
            "batch_size": self.plan.batch_size,
            "sequence_length": self.plan.sequence_length,
            "physical_plan_fingerprint": self.physical_plan_fingerprint,
        }
        plural=getattr(self.packed,'abi_version',None)=='plural_typed_matrix_parameters_v1'
        if plural:
            from .native_typed_checkpoint import _word_hash
            layout=self.packed.terminal_layout()
            values=layout.tensor_payload(self.bounded_to_cpu(self.engine.optimizer_state))
            state.update(native_typed_terminal_layout=layout.document(),optimizer_state_lanes=values,
                optimizer_state_lane_sha256={name:_word_hash(value)for name,value in values.items()})
        else:state['optimizer_state']=self.bounded_to_cpu(self.engine.optimizer_state)
        if not plural and self.engine.optimizer_state.dtype==torch.float32:
            from .native_state_dtype import source_state_precision
            state['native_state_precision']=source_state_precision(dict(state_dtype='torch.float32',
                state_itemsize=4,state_data_type_enum=0,state_tile_page_bytes=4096))
        controller=dropout_state_controller(self.engine)
        if controller is not None:
            state['dense_dropout_state']=controller.state_dict()
        return state

    def bounded_to_cpu(
        self,
        value: torch.Tensor,
        *,
        maximum_bytes: int = 8 * 1024 * 1024,
    ) -> torch.Tensor:
        """Read a large tile tensor without overflowing the dispatch queue.

        TT-Metal's fast dispatch path cannot always retire one monolithic
        device-to-host conversion for a 30--100 MiB packed arena after a long
        resident schedule.  Tile-row chunks preserve exact bytes while
        placing a hard bound on each readback command sequence.  Checkpoint
        and qualification reads are outside steady-step timing.
        """

        if maximum_bytes <= 0:
            raise ValueError("bounded host-copy size must be positive")
        if isinstance(value,tuple):
            return tuple(self.bounded_to_cpu(item,maximum_bytes=maximum_bytes)for item in value)
        if value.device.type == "cpu" or value.ndim != 2:
            return value.detach().cpu()
        row_bytes = int(value.shape[1]) * int(value.element_size())
        rows = max(1, maximum_bytes // max(1, row_bytes))
        if int(value.shape[0]) >= 32:
            rows = max(32, (rows // 32) * 32)
        if rows >= int(value.shape[0]):
            return value.detach().cpu()
        canonicalize = getattr(
            self.engine, "canonicalize_device_tensors", None
        )
        if not callable(canonicalize):
            return torch.cat([
                value[start : min(start + rows, int(value.shape[0]))]
                .detach()
                .cpu()
                for start in range(0, int(value.shape[0]), rows)
            ], dim=0)

        if int(value.shape[1]) % 32 or int(value.shape[0]) % 32:
            raise ValueError(
                "resident bounded readback requires a tile-aligned matrix"
            )
        chunks: list[torch.Tensor] = []
        for start in range(0, int(value.shape[0]), rows):
            stop = min(start + rows, int(value.shape[0]))
            chunk_rows = stop - start
            copy = build_tt_lang_arena_page_copy(
                rows=chunk_rows,
                columns=int(value.shape[1]),
                source_page_offset=(start // 32) * (int(value.shape[1]) // 32),
            )
            destination = torch.zeros(
                (chunk_rows, int(value.shape[1])), dtype=value.dtype
            ).to(value.device)
            device_chunk = canonicalize(copy(value, destination))[0]
            chunks.append(device_chunk.detach().cpu())
        return torch.cat(chunks, dim=0)

    def load_packed_state_dict(self, state: dict[str, Any]) -> None:
        """Restore parameters and AdamW moments without rebuilding the owner."""

        validate_boundary = getattr(self.engine, 'validate_checkpoint_boundary', None)
        if callable(validate_boundary):
            validate_boundary()
        if state.get("format") != "tt_finetune_resident_adamw_v1":
            raise ValueError("checkpoint does not contain resident optimizer state")
        expected = {
            "semantic_fingerprint": self.plan.architecture.semantic_fingerprint,
            "rank": self.plan.rank,
            "batch_size": self.plan.batch_size,
            "sequence_length": self.plan.sequence_length,
        }
        differing = {
            name: (state.get(name), value)
            for name, value in expected.items()
            if state.get(name) != value
        }
        checkpoint_fingerprint = state.get("physical_plan_fingerprint")
        if (
            (checkpoint_fingerprint is not None or self._requires_physical_plan_fingerprint)
            and checkpoint_fingerprint != self.physical_plan_fingerprint
        ):
            differing["physical_plan_fingerprint"] = (
                checkpoint_fingerprint,
                self.physical_plan_fingerprint,
            )
        if differing:
            raise ValueError(
                "resident checkpoint geometry differs from the executable: "
                f"{differing}"
            )
        controller=dropout_state_controller(self.engine)
        if controller is not None:
            controller.validate_state_dict(state.get('dense_dropout_state'))
        elif 'dense_dropout_state' in state:
            raise ValueError('resident checkpoint has unowned dropout state')
        if getattr(self.packed,'abi_version',None)=='plural_typed_matrix_parameters_v1':
            from .native_typed_checkpoint import _word_hash
            if 'optimizer_state'in state:raise ValueError('Plural checkpoint cannot also claim homogeneous optimizer state')
            values=state.get('optimizer_state_lanes')
            if not isinstance(values,dict):raise ValueError('Plural checkpoint omits original physical lanes')
            restored=self.packed.terminal_layout().restore_payload(values,saved_manifest=state.get('native_typed_terminal_layout'))
            if (any(value.device.type!='cpu' or not bool(value.isfinite().all())for value in restored)
                    or state.get('optimizer_state_lane_sha256')!={name:_word_hash(value)for name,value in values.items()}):
                raise ValueError('Plural checkpoint physical words, precision or padding changed')
            self.engine.optimizer_state=tuple(value.to(device=self.engine.device)for value in restored)
            if controller is not None:controller.load_state_dict(state['dense_dropout_state'])
            return
        value = state.get("optimizer_state")
        if not isinstance(value, torch.Tensor):
            raise TypeError("resident checkpoint optimizer_state is not a tensor")
        if tuple(value.shape) != tuple(self.engine.optimizer_state.shape):
            raise ValueError(
                "resident checkpoint optimizer state shape differs: "
                f"{tuple(value.shape)} != {tuple(self.engine.optimizer_state.shape)}"
            )
        if self._requires_physical_plan_fingerprint and value.dtype != self.engine.optimizer_state.dtype:
            raise ValueError("dense checkpoint optimizer dtype differs from the canonical state")
        self.engine.optimizer_state = value.to(
            device=self.engine.device,
            dtype=self.engine.optimizer_state.dtype,
        )
        if controller is not None:
            controller.load_state_dict(state['dense_dropout_state'])

    def sync_logical_model(self) -> dict[str, torch.Tensor]:
        """Copy current packed parameters into ordinary PEFT Parameters.

        This is a checkpoint/export boundary only; it is never called from the
        timed training step.  The packed device tensor remains authoritative
        between steps.
        """

        validate_boundary = getattr(self.engine, 'validate_checkpoint_boundary', None)
        if callable(validate_boundary):
            validate_boundary()
        state_host = self.bounded_to_cpu(self.engine.optimizer_state)
        if getattr(self.packed,'abi_version',None)=='plural_typed_matrix_parameters_v1':
            logical=self.packed.logical_planes(state_host)[0]
        else:
            rows = self.packed.trainable_pages.shape[0]
            logical = self.packed.logical_state(state_host[:rows])
        named = dict(self.model.named_parameters())
        missing = sorted(set(logical) - set(named))
        if missing:
            raise RuntimeError(
                f"resident parameter map is absent from the PEFT model: {missing[:8]}"
            )
        with torch.no_grad():
            for name, value in logical.items():
                parameter = named[name]
                if getattr(self.packed,'abi_version',None)=='plural_typed_matrix_parameters_v1'and parameter.dtype!=value.dtype:
                    raise ValueError('Plural export cannot cast an original source parameter precision')
                parameter.copy_(value.to(parameter.device, parameter.dtype))
        return logical


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _qualified_bundle(root: Path, relative: str) -> Path:
    """Resolve development or wheel-vendored resident source bundles."""

    development = root / relative
    if (development / "manifest.json").is_file():
        return development
    vendored = Path(__file__).resolve().parents[1] / "_resident_bundles" / Path(relative).name
    if (vendored / "manifest.json").is_file():
        return vendored
    return development


def _bundle_sha256(path: Path) -> str:
    """Hash one frozen execution bundle independent of its install path."""

    digest = hashlib.sha256()
    files = sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise FileNotFoundError(f"resident execution bundle is empty: {path}")
    for item in files:
        digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(item.read_bytes())
    return digest.hexdigest()


def _rotary_owner(model: nn.Module, decoder_path: str) -> nn.Module:
    decoder_parent = decoder_path.rsplit(".", 1)[0]
    decoder = model.get_submodule(decoder_parent)
    direct = getattr(decoder, "rotary_emb", None)
    if isinstance(direct, nn.Module):
        return direct
    candidates = [
        module
        for name, module in decoder.named_modules()
        if name and name.rsplit(".", 1)[-1] == "rotary_emb"
    ]
    identities = {id(module): module for module in candidates}
    if len(identities) != 1:
        raise ValueError(
            "resident runtime requires one discoverable shared rotary embedding"
        )
    return next(iter(identities.values()))


def build_resident_executor(
    model: nn.Module,
    *,
    plan: ExecutionPlan,
    decoder_path: str,
    device: torch.device,
    project_root: str | Path | None = None,
    runtime_source_hash: str | None = None,
) -> ResidentCausalLMExecutor:
    """Build the fastest qualified full-stack executor selected by ``plan``.

    The input model must still be host-resident because packing consumes its
    frozen BF16 weights.  Only exact structural/R/B/S matches are admitted.
    Unsupported plans fail before submitting a device program, leaving the
    caller free to use the safe autograd implementation.
    """

    def debug_build(stage: str, state: str) -> None:
        if os.environ.get(
            "TT_FINETUNE_DEBUG_PHASE_MARKERS", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            print(
                f"TT_FINETUNE_RESIDENT_BUILD {stage} {state}",
                flush=True,
            )

    plan.require_admitted()
    if plan.selected_stack_backend != "resident_exact":
        raise ValueError(
            "the architecture plan did not select a qualified resident stack"
        )
    qualification = resident_qualification_for_plan(plan)
    if qualification is None:
        raise RuntimeError("resident plan has no frozen qualification bundle")
    root = Path(project_root) if project_root is not None else _project_root()
    source = _qualified_bundle(root, qualification.source_bundle)
    descriptor = _qualified_bundle(root, qualification.descriptor_bundle)
    for kind, path in (("source", source), ("descriptor", descriptor)):
        if not (path / "manifest.json").is_file():
            raise FileNotFoundError(
                f"qualified resident {kind} bundle is missing: {path}"
            )
    source_bundle_sha256 = _bundle_sha256(source)
    descriptor_bundle_sha256 = _bundle_sha256(descriptor)
    runtime_source_hash = str(runtime_source_hash or "unreported")

    physical_sequence_length = (
        qualification.physical_sequence_length or plan.sequence_length
    )
    if physical_sequence_length < plan.sequence_length:
        raise RuntimeError(
            "resident physical sequence cannot be smaller than the logical "
            "qualification geometry"
        )
    if physical_sequence_length != plan.sequence_length:
        # A smaller deterministic data bucket may use a larger already-
        # qualified resident executable. The runtime pads labels with the
        # ignore index and validates that the logical bucket is no larger
        # than this physical plan, so model semantics and sample order remain
        # unchanged.
        plan = replace(
            plan,
            sequence_length=physical_sequence_length,
            sequence_blocks=(physical_sequence_length + 127) // 128,
            sequence_tail=(physical_sequence_length - 1) % 128 + 1,
            logical_tokens=plan.batch_size * physical_sequence_length,
            physical_tokens=plan.batch_size * physical_sequence_length,
        )

    if next(model.parameters()).device.type != "cpu":
        raise ValueError("resident executor must pack the model before device transfer")
    model.to(dtype=torch.bfloat16)
    rotary = _rotary_owner(model, decoder_path)
    positions_h = torch.arange(plan.sequence_length).reshape(1, -1)
    dummy_h = torch.zeros(
        (plan.batch_size, plan.sequence_length, plan.architecture.hidden_size),
        dtype=torch.bfloat16,
    )
    # RoPE tables are immutable packing inputs, not training-step device
    # outputs.  Computing them through PJRT and immediately copying them back
    # to the host creates an unnecessary execute/read boundary.  On the TT
    # runtime this boundary can wait indefinitely in TransferFromDevice for
    # the otherwise tiny Qwen cosine/sine outputs.  The native attention
    # qualification authority already uses the Transformers host spelling:
    # FP32 frequency matmul and trig, followed by the model's BF16 cast.  Keep
    # that exact spelling here and upload the resulting packed pages once with
    # the rest of the resident state.
    debug_build("rope", "started")
    with torch.no_grad():
        cosine, sine = rotary(dummy_h, positions_h)
    cosine = cosine.detach().cpu().contiguous()
    sine = sine.detach().cpu().contiguous()
    debug_build("rope", "completed")
    attention_mask = torch.triu(
        torch.full(
            (plan.sequence_length, plan.sequence_length),
            torch.finfo(torch.bfloat16).min,
            dtype=torch.bfloat16,
        ),
        diagonal=1,
    )
    debug_build("pack", "started")
    packed = pack_transformer_stack(
        model,
        cosine=cosine,
        sine=sine,
        attention_mask=attention_mask,
        batch_size=plan.batch_size,
        sequence_length=plan.sequence_length,
        logical_rank=plan.rank,
        physical_rank=plan.physical_rank,
    )
    debug_build("pack", "completed")
    packed_logical = packed.logical_state(packed.trainable_pages)
    named_parameters = dict(model.named_parameters())
    packing_exact = {
        name: (
            name in named_parameters
            and torch.equal(
                value,
                named_parameters[name].detach().cpu().to(value.dtype),
            )
        )
        for name, value in packed_logical.items()
    }
    packing_audit = {
        "contract": "logical_peft_to_resident_pages_bit_exact_v1",
        "exact_tensors": sum(packing_exact.values()),
        "total_tensors": len(packing_exact),
        "all_exact": all(packing_exact.values()),
        "first_mismatches": [
            name for name, exact in packing_exact.items() if not exact
        ][:16],
    }
    if not packing_audit["all_exact"]:
        raise RuntimeError(
            "resident packing changed logical PEFT parameters: "
            f"{packing_audit['first_mismatches']}"
        )
    debug_build("edges", "started")
    edges = CausalLMHostEdges.from_model(model).to(device)
    debug_build("edges", "completed")
    segmented = os.environ.get(
        "TT_FINETUNE_SEGMENTED_RESIDENT", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}
    if segmented:
        if os.environ.get("TT_FINETUNE_DEBUG_TOP_ATTENTION_STAGE") or os.environ.get(
            "TT_FINETUNE_DEBUG_FORWARD_CHECKPOINT_LAYER"
        ):
            raise ValueError(
                "segmented resident execution does not support monolithic "
                "checkpoint diagnostics"
            )
        partition_layers = int(os.environ.get(
            "TT_FINETUNE_RESIDENT_PARTITION_LAYERS", "4"
        ))
        debug_build("segmented-engine", "started")
        engine = SegmentedResidentStackEngine(
            packed,
            source_bundle=source,
            descriptor_bundle=descriptor,
            device=device,
            compact_forward=True,
            canonical_exact_attention=True,
            maximum_partition_layers=partition_layers,
            minimum_partition_layers=min(2, partition_layers),
        )
        debug_build("segmented-engine", "completed")
    else:
        engine = ResidentStackEngine(
            packed,
            source_bundle=source,
            descriptor_bundle=descriptor,
            device=device,
            compact_forward=True,
            canonical_exact_attention=True,
            diagnostic_top_attention_stage=os.environ.get(
                "TT_FINETUNE_DEBUG_TOP_ATTENTION_STAGE"
            ),
            diagnostic_forward_checkpoint_layer=(
                int(os.environ["TT_FINETUNE_DEBUG_FORWARD_CHECKPOINT_LAYER"])
                if "TT_FINETUNE_DEBUG_FORWARD_CHECKPOINT_LAYER" in os.environ
                else None
            ),
        )
    return ResidentCausalLMExecutor(
        plan=plan,
        qualification=qualification,
        packed=packed,
        edges=edges,
        engine=engine,
        model=model,
        packing_audit=packing_audit,
        source_bundle_sha256=source_bundle_sha256,
        descriptor_bundle_sha256=descriptor_bundle_sha256,
        runtime_source_hash=runtime_source_hash,
    )


__all__ = [
    "ResidentBuildReport",
    "ResidentCausalLMExecutor",
    "PublicResidentAdmission",
    "build_resident_executor",
    "public_resident_admission",
]

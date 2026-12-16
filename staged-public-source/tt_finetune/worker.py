"""Direct TT-XLA training worker driven by the tt-finetune runtime loop."""

from __future__ import annotations
from ._runtime_bootstrap import activate_bundled_runtime

# Package exports are lazy so CPU data preparation never loads the runtime.
# The actual worker retains the historical initialization before engine imports.
activate_bundled_runtime()

from .runtime.physical_memory_policy import (allocator_driven_training, public_physical_memory_report, set_device_allocation_phase, device_oom_details)

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback
from typing import Any

import yaml

from .runtime import LoopConfig, LoopState, TrainingLoop
from .training_control import (
    EvaluationController, evaluate_batches, evaluation_context,
    epoch_progress, format_training_progress, training_progress, format_evaluation_progress,
    require_fixed_batch_size,
    planned_optimizer_steps,
)
from .runtime.public_attention_memory_policy import (
    public_attention_memory_report, scoped_public_native_attention,
)

from .runtime.public_training_memory_policy import public_training_memory_report


AUTO_FORWARD_SPLIT_MAX_LOGITS_BYTES = 384 * 1024 * 1024
_INITIALIZED_XLA_CACHE: Path | None = None


from native_engine.runtime import run_prepared_native_program


def _initialize_xla_cache(path: Path) -> None:
    """Initialize torch-xla's process-global cache exactly once."""

    global _INITIALIZED_XLA_CACHE
    resolved = path.resolve()
    if _INITIALIZED_XLA_CACHE is not None:
        if _INITIALIZED_XLA_CACHE != resolved:
            raise RuntimeError(
                "the persistent TT runtime cannot switch XLA cache roots: "
                f"{_INITIALIZED_XLA_CACHE} != {resolved}"
            )
        return
    import torch_xla.runtime as xr

    resolved.mkdir(parents=True, exist_ok=True)
    xr.initialize_cache(str(resolved), readonly=False)
    _INITIALIZED_XLA_CACHE = resolved


def _tensor_digest(torch, named_tensors) -> dict:
    """Hash a small audited state without depending on NumPy BF16 support."""

    digest = hashlib.sha256()
    tensor_count = 0
    elements = 0
    for name, value in sorted(named_tensors, key=lambda item: item[0]):
        host = value.detach().cpu().contiguous()
        # torch.compile wraps parameters under ``_orig_mod``.  That wrapper
        # is an execution detail, not part of persisted training state; using
        # the canonical name makes CPU/reference and TT audits directly
        # comparable when tensor values are identical.
        canonical_name = str(name).removeprefix("_orig_mod.")
        digest.update(canonical_name.encode("utf-8"))
        digest.update(str(host.dtype).encode("ascii"))
        digest.update(str(tuple(host.shape)).encode("ascii"))
        digest.update(
            host.reshape(-1).view(torch.uint8).numpy().tobytes()
        )
        tensor_count += 1
        elements += host.numel()
    return {
        "sha256": digest.hexdigest(),
        "tensor_count": tensor_count,
        "elements": elements,
    }


def _tensor_finiteness(torch, named_tensors) -> dict:
    nonfinite = []
    tensor_count = 0
    for name, value in sorted(named_tensors, key=lambda item: item[0]):
        tensor_count += 1
        host = value.detach().cpu()
        if not bool(torch.isfinite(host).all().item()):
            nonfinite.append(name)
    return {
        "finite": not nonfinite,
        "tensor_count": tensor_count,
        "nonfinite_tensor_count": len(nonfinite),
        "nonfinite_tensor_names": nonfinite[:32],
    }



def _resident_optimizer_sections(torch,executor,packed_checkpoint):
    """Read actual checkpoint/owner planes without inventing a singular arena.

    This is checkpoint/export bookkeeping after completed training. Saved
    plural state is validated and reused directly, avoiding a duplicate device
    read. Adapter-only saves may inspect the existing live owner but cannot
    claim that exact optimizer resume state was saved.
    """
    packed=executor.packed
    if packed_checkpoint is None:packed_checkpoint={}
    if not isinstance(packed_checkpoint,dict):raise ValueError('Packed checkpoint metadata must be a source document')
    if getattr(packed,'abi_version',None)=='plural_typed_matrix_parameters_v1':
        if 'optimizer_state'in packed_checkpoint:
            raise ValueError('Plural source checkpoint cannot claim a homogeneous optimizer arena')
        keys=('optimizer_state_lanes','native_typed_terminal_layout','optimizer_state_lane_sha256')
        if any(key in packed_checkpoint for key in keys):
            if not all(key in packed_checkpoint for key in keys):
                raise ValueError('Saved plural checkpoint omits actual lane/layout/word metadata')
            values=packed_checkpoint['optimizer_state_lanes']
            layout=packed.terminal_layout()
            if not isinstance(values,dict):raise ValueError('Saved plural checkpoint needs every physical typed lane')
            lanes=layout.restore_payload(values,saved_manifest=packed_checkpoint['native_typed_terminal_layout'])
            from .runtime.native_typed_checkpoint import _word_hash
            if (any(value.device.type!='cpu'for value in lanes)
                    or packed_checkpoint['optimizer_state_lane_sha256']!={key:_word_hash(value)for key,value in values.items()}):
                raise ValueError('Saved plural checkpoint physical words or HOST ownership changed')
            saved=True
        else:
            lanes=executor.bounded_to_cpu(executor.engine.optimizer_state)
            saved=False
        parameters,first,second=packed.logical_planes(lanes)
        return dict(parameters=parameters,first_moment=first,second_moment=second),saved
    # Preserve the established homogeneous ABI and its exact logical views.
    packed_tensor=packed_checkpoint.get('optimizer_state')
    saved=isinstance(packed_tensor,torch.Tensor)
    if not saved:packed_tensor=executor.bounded_to_cpu(executor.engine.optimizer_state)
    rows=packed.trainable_pages.shape[0]
    return dict(parameters=packed.logical_state(packed_tensor[:rows]),
        first_moment=packed.logical_state(packed_tensor[rows:2*rows]),
        second_moment=packed.logical_state(packed_tensor[2*rows:])),saved

def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _timing_summary(
    values: list[float],
    *,
    warmup_count: int,
) -> dict:
    measured = values[warmup_count:]
    return {
        "warmup_count": min(warmup_count, len(values)),
        "sample_count": len(measured),
        "median_seconds": (
            statistics.median(measured) if measured else None
        ),
        "p10_seconds": _percentile(measured, 0.10),
        "p90_seconds": _percentile(measured, 0.90),
        "min_seconds": min(measured) if measured else None,
        "max_seconds": max(measured) if measured else None,
        "mean_seconds": (
            statistics.fmean(measured) if measured else None
        ),
    }


def _publish_data_execution_contract(
    metrics, records, *, context_ceiling, resident_physical_bucket=None
):
    """Attach the physical tensors actually consumed by the training loop."""

    pipeline = metrics.get("data_pipeline")
    if not isinstance(pipeline, dict):
        return
    logical_buckets = sorted({
        int(value)
        for record in records
        for value in record.sequence_lengths
    })
    physical_buckets = (
        [int(resident_physical_bucket)]
        if resident_physical_bucket is not None
        else logical_buckets
    )
    pipeline["execution"] = {
        "context_ceiling": int(context_ceiling),
        "observed_physical_sequence_buckets": physical_buckets,
        "observed_logical_sequence_buckets": logical_buckets,
        "useful_tokens": sum(int(record.useful_tokens) for record in records),
        "padded_physical_tokens": (
            sum(
                int(resident_physical_bucket) * len(record.sequence_lengths)
                for record in records
            )
            if resident_physical_bucket is not None
            else sum(int(record.padded_tokens) for record in records)
        ),
        "step_sequence_buckets": [
            (
                [int(resident_physical_bucket)] * len(record.sequence_lengths)
                if resident_physical_bucket is not None
                else list(map(int, record.sequence_lengths))
            )
            for record in records
        ],
        "step_logical_sequence_buckets": [
            list(map(int, record.sequence_lengths)) for record in records
        ],
        "selected_plan_matches_worker_tensors": all(
            value in set(pipeline.get("bucketing", {}).get("boundaries", ()))
            for value in logical_buckets
        ),
    }


def _steady_measurement_indices(
    record_count: int,
    *,
    warmup_count: int,
    first_use_indices: set[int],
) -> list[int]:
    """Exclude both declared warmups and every late compile-bucket use."""

    return [
        index
        for index in range(record_count)
        if index >= warmup_count and index not in first_use_indices
    ]


def _lora_plus_parameter_groups(named_trainable, *, base_lr, ratio):
    """Build stable LoRA+ AdamW groups without depending on model family.

    PEFT owns the parameter naming contract.  A remains at the base learning
    rate; B and DoRA's magnitude vector use the configured higher rate.  Any
    explicitly trainable bias/modules-to-save stay at the base rate.
    """

    a_parameters = [
        parameter
        for name, parameter in named_trainable
        if ".lora_A." in name
    ]
    high_lr_parameters = [
        parameter
        for name, parameter in named_trainable
        if ".lora_B." in name or "lora_magnitude_vector" in name
    ]
    assigned = {id(value) for value in (*a_parameters, *high_lr_parameters)}
    other_parameters = [
        parameter
        for _, parameter in named_trainable
        if id(parameter) not in assigned
    ]
    if not a_parameters or not high_lr_parameters:
        raise RuntimeError(
            "LoRA+ requested, but trainable LoRA A/B parameters were not "
            "both found after adapter installation"
        )
    groups = [
        {"params": a_parameters, "lr": base_lr},
        {"params": high_lr_parameters, "lr": base_lr * ratio},
    ]
    if other_parameters:
        groups.append({"params": other_parameters, "lr": base_lr})
    report = {
        "enabled": True,
        "lr_ratio": ratio,
        "a_learning_rate": base_lr,
        "b_learning_rate": base_lr * ratio,
        "a_tensor_count": len(a_parameters),
        "b_or_magnitude_tensor_count": len(high_lr_parameters),
        "other_tensor_count": len(other_parameters),
        "scheduler_contract": "shared_multiplier_preserves_ratio",
    }
    return groups, report


def _logical_memory_accounting(model, config, architecture_report) -> dict:
    """Describe logical persistent and training state without claiming peak."""

    named = list(model.named_parameters())
    frozen = [parameter for _, parameter in named if not parameter.requires_grad]
    trainable = [parameter for _, parameter in named if parameter.requires_grad]
    frozen_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in frozen
    )
    trainable_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in trainable
    )
    descriptor = (
        architecture_report.architecture if architecture_report is not None else None
    )
    activation_estimate = None
    attention_estimate = None
    if descriptor is not None:
        token_hidden = (
            int(config.batch_size)
            * int(config.max_length)
            * int(descriptor.hidden_size)
            * 2
        )
        # Conservative framework path: residual/norm/attention/MLP checkpoint
        # equivalents per layer. Resident/streamed paths reuse these arenas,
        # so this remains a labelled logical upper estimate.
        activation_estimate = token_hidden * int(descriptor.layer_count) * 6
        attention_estimate = (
            int(config.batch_size)
            * int(descriptor.attention_heads)
            * int(config.max_length)
            * int(config.max_length)
            * 4
        )
    memory_mode = getattr(model, "_tt_memory_mode_report", None)
    return {
        "contract": "logical_tensor_state_plus_labelled_workspace_estimates_v1",
        "trainable_parameters": sum(p.numel() for p in trainable),
        "total_parameters": sum(p.numel() for _, p in named),
        "frozen_parameter_logical_bytes": frozen_bytes,
        "trainable_parameter_logical_bytes": trainable_bytes,
        "gradient_logical_bytes": trainable_bytes,
        # Stock/packed AdamW moments follow trainable dtype in the accepted
        # TT path; scalar step tensors are reported separately after creation.
        "optimizer_moment_logical_bytes": trainable_bytes * 2,
        "activation_checkpoint_upper_estimate_bytes": activation_estimate,
        "dense_attention_scratch_upper_estimate_bytes": attention_estimate,
        "parameter_tensor_count": len(named),
        "frozen_tensor_count": len(frozen),
        "trainable_tensor_count": len(trainable),
        "weight_memory_mode": memory_mode,
        "not_directly_observable": [
            "layout_conversion_temporaries",
            "untilize_tilize_buffers",
            "compiler_runtime_owned_buffers",
            "transient_workspaces_allocated_after_program_compile",
        ],
    }


def _automatic_forward_split(
    *,
    batch_size: int,
    max_length: int,
    vocab_size: int,
    element_size: int,
) -> tuple[bool, int]:
    estimated_logits_bytes = (
        batch_size * max_length * vocab_size * element_size
    )
    return (
        estimated_logits_bytes
        <= AUTO_FORWARD_SPLIT_MAX_LOGITS_BYTES,
        estimated_logits_bytes,
    )


def _automatic_tile_packed_optimizer(
    architecture_report,
    *,
    requested: bool,
    foreach: bool,
    use_tt: bool,
) -> tuple[bool, bool]:
    """Honor explicit choices, otherwise consume the architecture optimizer plan."""

    if requested:
        return True, False
    if not use_tt or foreach or architecture_report is None:
        return False, False
    selection = architecture_report.plan.selection("optimizer")
    if selection.implementation == "tile_packed_adamw":
        return True, True
    return False, False


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--resume-from-checkpoint",
        nargs="?",
        const="last",
        help="Resume from the latest checkpoint or from the supplied path.",
    )
    parser.add_argument("--xla-cache", type=Path)
    parser.add_argument("--require-streamed-memory-contract", action="store_true",
        help="Require the actual streamed_v2 owner and revalidate its phase DRAM estimate before device upload; prohibit fallback.")
    parser.add_argument('--expected-streamed-numerical-contract',
        help='Require the same numerical owner as public streamed memory prediction before any native upload.')
    parser.add_argument(
        "--audit-training-state",
        action="store_true",
        help="Record exact initial/final trainable and optimizer state hashes.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        help="Diagnostic static sequence-length override.",
    )
    parser.add_argument(
        "--dtype",
        choices=("torch.bfloat16", "torch.float32"),
        help="Diagnostic/runtime precision override.",
    )
    parser.add_argument(
        "--token-row-mode",
        choices=("joint", "output_tied"),
        help=(
            "Use joint input/output token-row backward or train output rows "
            "and tie their learned delta into input rows at checkpoint time."
        ),
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        help=(
            "Stop this invocation after N optimizer steps without changing "
            "the configured scheduler horizon."
        ),
    )
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument(
        "--disable-grad-clip",
        action="store_true",
        help="Diagnostic override that sets max_grad_norm to null.",
    )
    parser.add_argument(
        "--audit-device-inputs",
        action="store_true",
        help=(
            "Round-trip input_ids/labels through the TT device and record "
            "per-step batch signatures."
        ),
    )
    parser.add_argument(
        "--backward-loss-scale",
        type=float,
        help=(
            "Divide the loss by this factor during backward, then exactly "
            "unscale during host-controlled clipping."
        ),
    )
    parser.add_argument(
        "--fuse-step",
        action="store_true",
        help=(
            "Defer the loss read until optimizer_step so TT-XLA may compile "
            "backward, gradient clipping, and AdamW as one graph."
        ),
    )
    parser.add_argument(
        "--profile-phases",
        action="store_true",
        help=(
            "Insert diagnostic barriers and time batch transfer, forward, "
            "cross-entropy, backward, clipping, and optimizer phases."
        ),
    )
    parser.add_argument(
        "--profile-warmup-steps",
        type=int,
        default=4,
        help=(
            "Exclude this many initial optimizer steps from phase timing "
            "summaries. Raw timings remain in training_metrics.json."
        ),
    )
    parser.add_argument(
        "--loss-read-interval",
        type=int,
        default=1,
        help=(
            "Read loss to the host every N optimizer steps. The final "
            "configured step is always read; default 1 preserves compatibility."
        ),
    )
    parser.add_argument(
        "--attention-query-block",
        type=int,
        default=None,
        help=(
            "Internal streamed-attention query chunk. This is "
            "normally selected by the geometry autotuner."
        ),
    )
    parser.add_argument(
        "--attention-backend",
        choices=("auto", "safe", "native"),
        default=None,
        help="Internal long-sequence attention schedule.",
    )
    parser.add_argument(
        "--peft-execution-strategy",
        choices=(
            "framework_safe",
            "native_grouped",
            "native_resident_mlp",
            "native_resident_mlp_attention",
            "native_scalable_projection",
        ),
        default="framework_safe",
        help=(
            "Internal PEFT ownership boundary selected by the "
            "geometry autotuner."
        ),
    )
    parser.add_argument(
        "--moe-execution-strategy",
        choices=("auto", "safe", "sparse", "dynamic"),
        default="auto",
        help="Internal routed-expert schedule.",
    )
    parser.add_argument(
        "--capture-profile-ir",
        action="store_true",
        help=(
            "Capture first-step StableHLO for forward, loss, and backward "
            "under the output directory."
        ),
    )
    parser.add_argument(
        "--capture-ttnn-forward-graph",
        action="store_true",
        help=(
            "Capture one steady-state TTNN runtime graph after the configured "
            "profile warmup steps. This does not enable per-op blocking."
        ),
    )
    parser.add_argument(
        "--torch-fx-fusion",
        action="store_true",
        help=(
            "Enable TT-Torch's experimental FX fusion pass for a measured "
            "correctness/performance trial."
        ),
    )
    parser.add_argument(
        "--split-clip-optimizer",
        action="store_true",
        help=(
            "Materialize clipped gradients before AdamW instead of compiling "
            "clipping and optimizer update as one TT-XLA graph."
        ),
    )
    parser.add_argument(
        "--packed-gradient-clip",
        action="store_true",
        help=(
            "Experimental exact-norm clipping trial: retain the native "
            "96-tensor norm order but scale pre-packed optimizer gradients."
        ),
    )
    parser.add_argument(
        "--split-optimizer-phases",
        action="store_true",
        help=(
            "Materialize packed gradients, AdamW updates, and split-parameter "
            "copyback as separate TT-XLA graphs."
        ),
    )
    parser.add_argument(
        "--split-after-forward",
        action="store_true",
        help="Materialize model logits before constructing the loss graph.",
    )
    parser.add_argument(
        "--auto-split-after-forward",
        action="store_true",
        help=(
            "Use the post-forward boundary only when the estimated logits "
            "buffer stays within the established Blackhole safety limit."
        ),
    )
    parser.add_argument(
        "--split-after-loss",
        action="store_true",
        help="Materialize cross-entropy before constructing backward.",
    )
    parser.add_argument(
        "--optimizer-foreach",
        action="store_true",
        help=(
            "Use PyTorch's multi-tensor AdamW path. Experimental on TT-XLA."
        ),
    )
    parser.add_argument(
        "--optimizer-tile-packed",
        action="store_true",
        help=(
            "Pack LoRA parameters and AdamW states into bounded "
            "32x32-aligned buffers."
        ),
    )
    parser.add_argument(
        "--optimizer-pack-bytes",
        type=int,
        default=1024 * 1024,
        help=(
            "Maximum tile-packed AdamW buffer size in bytes. This is an "
            "architecture-tuning option; the established safe default is "
            "1 MiB."
        ),
    )
    parser.add_argument(
        "--optimizer-packing-strategy",
        choices=("contiguous", "shape_grouped"),
        default="contiguous",
        help=(
            "Pack across shape boundaries, or reproduce the historical "
            "shape-grouped optimizer/checkpoint layout."
        ),
    )
    return parser.parse_args()


def _load_config(arguments: argparse.Namespace):
    from blacksmith.experiments.torch.qwen.configs import TrainingConfig

    raw = yaml.safe_load(Path(arguments.config).read_text(encoding="utf-8"))
    if arguments.output_dir:
        raw["project_dir"] = arguments.output_dir
        raw["wandb_project"] = Path(arguments.output_dir).name
        raw["wandb_run_name"] = Path(arguments.output_dir).name
    if arguments.dtype is not None:
        raw["dtype"] = arguments.dtype
    if arguments.token_row_mode == "output_tied":
        if raw.get("training_model_type") != "token_rows":
            raise ValueError(
                "--token-row-mode applies only to training_model_type=token_rows"
            )
        raw["training_model_type"] = "token_rows_output_tied"
    if arguments.max_steps is not None:
        raw["max_steps"] = arguments.max_steps
    if arguments.max_length is not None:
        if arguments.max_length <= 0:
            raise ValueError("--max-length must be positive")
        raw["max_length"] = arguments.max_length
    if arguments.no_eval:
        raw["do_eval"] = False
        raw["eval_strategy"] = "no"
        raw["run_final_validation"] = False
        raw["eval_files"] = []
    if arguments.resume_from_checkpoint:
        raw["resume_from_checkpoint"] = True
        if arguments.resume_from_checkpoint == "last":
            raw["resume_option"] = "last"
        else:
            raw["resume_option"] = "path"
            raw["checkpoint_path"] = arguments.resume_from_checkpoint
    if arguments.disable_grad_clip:
        raw["max_grad_norm"] = None
    if arguments.torch_fx_fusion:
        raw["tt_enable_torch_fx_fusion_pass"] = True
    raw["measure_e2e_time"] = True
    return TrainingConfig(**raw)


def _scheduler(config, optimizer, planned_steps):
    from transformers import get_scheduler

    warmup_steps = (
        config.warmup_steps
        if config.warmup_steps > 0
        else round(planned_steps * config.warmup_ratio)
    )
    if config.lr_scheduler_type == "constant" and warmup_steps == 0:
        return None, warmup_steps
    scheduler_name = (
        "constant_with_warmup"
        if config.lr_scheduler_type == "constant"
        else config.lr_scheduler_type
    )
    return (
        get_scheduler(
            scheduler_name,
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=planned_steps,
        ),
        warmup_steps,
    )


def _scheduler_values(config, planned_steps, *, evaluation_count=None):
    """Reproduce Transformers scheduler values without mutating TT AdamW."""

    import torch

    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW(
        [parameter],
        lr=config.learning_rate,
    )
    scheduler, warmup_steps = _scheduler(
        config,
        optimizer,
        planned_steps,
    )
    if evaluation_count is not None and (type(evaluation_count) is not int or evaluation_count < 1):
        raise ValueError('Scheduler evaluation count must be a positive integer')
    values = [float(optimizer.param_groups[0]["lr"])]
    for _ in range(planned_steps if evaluation_count is None else evaluation_count):
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        values.append(float(optimizer.param_groups[0]["lr"]))
    return values, warmup_steps


def _validate(model, dataloader, operations, *, max_batches=None, return_result=False):
    import torch

    with evaluation_context(model, torch_module=torch, operations=operations):
        result = evaluate_batches(
            dataloader, forward_loss=operations.forward_loss,
            sync=operations.sync, loss_value=operations.loss_value,
            max_batches=max_batches,
            ignored_index=getattr(operations, "ignored_index", -100),
        )
    return result if return_result else result.loss


def _tie_output_delta_into_input_checkpoint(
    torch,
    checkpoint: str,
    parameter_names: list[str],
) -> dict:
    input_names = [
        name
        for name in parameter_names
        if name.endswith(".embed_tokens.new_delta")
    ]
    output_names = [
        name
        for name in parameter_names
        if name.endswith(".lm_head.new_delta")
    ]
    if len(input_names) != 1 or len(output_names) != 1:
        raise RuntimeError(
            "Expected one input and one output token delta, got "
            f"input={input_names}, output={output_names}"
        )
    payload = torch.load(checkpoint, map_location="cpu")
    state = payload["model_state_dict"]
    output_name = output_names[0]
    if output_name not in state:
        raise RuntimeError(
            f"Output token delta is missing from checkpoint: {output_name}"
        )
    state[input_names[0]] = state[output_name].clone()
    torch.save(payload, checkpoint)
    return {
        "mode": "output_tied",
        "input_parameter": input_names[0],
        "output_parameter": output_name,
        "copied_elements": state[output_name].numel(),
    }


from .runtime.native_execution_policy import native_source_policy

@native_source_policy
def _run_public_resident_training(
    *,
    torch,
    config,
    model,
    architecture_report,
    device_manager,
    checkpoint_manager,
    logger,
    metrics,
    publish_metrics,
    record_stage,
    get_dataset,
    collate_fn_for_causal_lm,
    stop_after: int | None,
    profile_phases: bool,
    profile_warmup_steps: int,
    loss_read_interval: int,
    audit_device_inputs: bool,
    audit_training_state: bool,
    compile_sequence_buckets,
    compile_bucket_repeats: int,
) -> dict:
    """Run the public loop directly against the admitted resident ABI."""

    from .runtime import ResidentTrainingOps, build_resident_executor

    admission = getattr(model, "_tt_public_resident_admission", None)
    if admission is None or not admission.admitted:
        raise RuntimeError("public resident worker called without resident admission")
    if architecture_report.executor_backend != "resident_exact":
        raise RuntimeError(
            "emitted resident plan and public executor admission disagree"
        )
    if compile_sequence_buckets is not None:
        unsupported = sorted(
            value
            for value in set(map(int, compile_sequence_buckets))
            if value <= 0
            or value % 32
            or value > int(config.max_length)
        )
        if unsupported:
            raise ValueError(
                "resident logical sequence buckets must be positive 32-token "
                f"multiples no larger than {config.max_length}; got {unsupported}"
            )

    record_stage("optimizer_setup", "started")
    resume_payload = None
    layerwise_resume = getattr(config, "_tt_native_layerwise_resume", None)
    if config.resume_from_checkpoint:
        if layerwise_resume is not None:
            from .runtime.native_resume import validate_resume

            selected = checkpoint_manager.selected_checkpoint_path()
            if selected is None or Path(selected).resolve() != Path(layerwise_resume["checkpoint"]["path"]).resolve():
                raise ValueError("Layerwise worker selected a different resume checkpoint")
            validate_resume(layerwise_resume)
        resume_payload = checkpoint_manager.read_selected_checkpoint()
        if resume_payload is None:
            raise FileNotFoundError(
                "resume was requested but no matching checkpoint exists"
            )
        if layerwise_resume is not None:
            validate_resume(layerwise_resume)
        checkpoint_manager.restore_model_payload(resume_payload, model)
    elif layerwise_resume is not None:
        raise ValueError("Layerwise resume requires the selected checkpoint")
    resumed = (
        checkpoint_manager.checkpoint_metadata(resume_payload)
        if resume_payload is not None else {}
    )
    resumed_step = int(resumed.get("step", 0))
    resumed_epoch = int(resumed.get("epoch", 0))
    resumed_trainer_state = resumed.get("metrics", {}).get(
        "trainer_state", {}
    )
    if resumed_step and config.gradient_accumulation_steps>1 and "micro_step"not in resumed_trainer_state:
        raise ValueError("accumulated resume requires the actual saved microbatch clock")
    resumed_micro_step = int(resumed_trainer_state.get("micro_step", resumed_step))
    resumed_batch_in_epoch = int(
        resumed_trainer_state.get("batch_in_epoch", 0)
    )
    if getattr(config,"_tt_native_resume_data_prepositioned",False):
        # Private cold capture already starts its literal tape at this cursor.
        # Keep optimizer/RNG clocks absolute; do not skip these rows twice.
        if resume_payload is None:raise ValueError("Prepositioned Source data needs its actual checkpoint")
        position=config._tt_native_resume_data_prepositioned
        cursor_epoch = resumed_epoch
        if layerwise_resume is not None:
            expected = layerwise_resume["prepared_data"]
            if (resumed_trainer_state.get("prepared_data") != expected
                    or resumed_step != layerwise_resume["initial_optimizer_step"]
                    or resumed_micro_step != layerwise_resume["initial_micro_step"]):
                raise ValueError("Layerwise resume clocks or cursor differ from the selected checkpoint")
            cursor_epoch = expected["cursor"]["epoch"]
        if (not isinstance(position,dict)or set(position)!={"epoch"}
                or type(position["epoch"])is not int or not cursor_epoch<=position["epoch"]<=cursor_epoch+1):
            raise ValueError("Prepositioned epoch differs from the actual saved cursor")
        resumed_epoch=position["epoch"];resumed_batch_in_epoch=0


    from .integration.streamed_public import STREAMED_IMPLEMENTATION
    from .integration.dense_public import DENSE_STREAMED_IMPLEMENTATION
    stack_implementation = architecture_report.plan.selection("transformer_stack").implementation
    streamed = stack_implementation in (STREAMED_IMPLEMENTATION, DENSE_STREAMED_IMPLEMENTATION)
    dense_layerwise = getattr(config, "_tt_native_dense_layerwise", None) if streamed else None
    dataset = None
    eval_dataloader = None
    compile_policy = None
    if streamed:
        from .runtime.streamed_compile_policy import streamed_compile_policy
        from .runtime.streamed_executor import build_streamed_executor, streamed_data_geometry

        # Physical geometry must come from tokenized data, not the user's
        # context ceiling. Do not construct a fixed S4096 owner first.
        record_stage("dataset_preparation", "started")
        dataset = get_dataset(config=config,split="train",collate_fn=collate_fn_for_causal_lm)
        data_report = dataset.pipeline_report(epoch=resumed_epoch)
        from .runtime.streamed_buckets import BucketedStreamedTrainingEngine
        from .runtime.dense_buckets import BucketedDenseTrainingEngine
        from .training_control import require_batch_geometry
        geometry_owner=(BucketedStreamedTrainingEngine if stack_implementation==STREAMED_IMPLEMENTATION
                        else BucketedDenseTrainingEngine)
        require_batch_geometry(data_report,config.batch_size,split='Training',
            supports_smaller_batches=geometry_owner.supports_smaller_batches)
        sequence_geometry = architecture_report.plan.sequence_geometry
        streamed_data_geometry(data_report, context_ceiling=sequence_geometry.logical_sequence_length,
                               pad_to_multiple_of=sequence_geometry.pad_to_multiple_of)
        physical_sequences = list(data_report["bucketing"]["planned_physical_sequence_buckets"])
        if dense_layerwise is not None and (
                stack_implementation != DENSE_STREAMED_IMPLEMENTATION
                or tuple(sorted(set(physical_sequences))) != tuple(dense_layerwise["physical_sequences"])):
            raise ValueError("Loaded dense Layerwise owner differs from the prepared physical buckets")
        if config.do_eval:
            eval_dataset = get_dataset(config=config,split="validation",collate_fn=collate_fn_for_causal_lm)
            eval_report = eval_dataset.pipeline_report(epoch=0)
            require_batch_geometry(eval_report,config.batch_size,split='Evaluation',
                supports_smaller_batches=geometry_owner.supports_smaller_batches)
            streamed_data_geometry(eval_report, context_ceiling=sequence_geometry.logical_sequence_length,
                                   pad_to_multiple_of=sequence_geometry.pad_to_multiple_of)
            physical_sequences.extend(eval_report["bucketing"]["planned_physical_sequence_buckets"])
            data_report["bucketing"]["boundaries"] = sorted(set(data_report["bucketing"]["boundaries"]) |
                set(eval_report["bucketing"]["boundaries"]))
            eval_dataloader = eval_dataset.get_dataloader()
        record_stage("dataset_preparation", "completed")
        # Include real evaluation geometry without changing the training
        # owner's initial bucket or canonical optimizer ABI. Unused declared
        # boundaries must not change short-job compiler options.
        compile_policy = streamed_compile_policy(
            physical_sequences=physical_sequences,
            batch_size=architecture_report.plan.batch_size,
            vocabulary_size=architecture_report.plan.architecture.vocabulary_size,
        )
        from .runtime.native_execution_policy import compile_options
        compile_policy["options"]=compile_options(compile_policy["options"],config)
        frozen_storage_candidate=None
        metrics["streamed_compile_policy"] = compile_policy
        publish_metrics()
        import torch_xla
        torch_xla.set_custom_compile_options(dict(compile_policy["options"]))
        build_executor = build_streamed_executor
        executor_options={}
        if stack_implementation == STREAMED_IMPLEMENTATION:
            # Bind the frozen producer to the SAME options selected above
            # from actual train/eval buckets. Never guess placement from a
            # model name, context ceiling or a standalone module's behavior.
            executor_options.update(frozen_rotary_compile_options=dict(compile_policy["options"]))
            frozen_packed_reserve = getattr(config, "_tt_native_frozen_packed_placement_reserve_bytes", None)
            if frozen_packed_reserve is not None:
                executor_options["frozen_host_placement_reserve_bytes"] = frozen_packed_reserve
        if stack_implementation == STREAMED_IMPLEMENTATION and (
                getattr(config,'tt_attention_backend','auto') != 'auto'
                or getattr(config,'tt_attention_query_chunk_tokens',128) != 128):
            executor_options.update(reference_attention_backend=str(getattr(config,'tt_attention_backend','auto')),
                reference_query_chunk_tokens=int(getattr(config,'tt_attention_query_chunk_tokens',128)))
        if getattr(config, "_tt_require_streamed_memory_contract", False):
            if stack_implementation != STREAMED_IMPLEMENTATION:
                raise ValueError("streamed memory reservation cannot select a different dense owner")
            executor_options.update(require_memory_contract=True,
                memory_physical_sequences=tuple(sorted(set(physical_sequences))))
            tail_geometries = getattr(config, "_tt_native_layerwise_tail_geometries", None)
            if tail_geometries is not None:
                executor_options["memory_tail_geometries"] = tail_geometries
            accumulation = getattr(config, "_tt_native_layerwise_gradient_accumulation_steps", 1)
            if accumulation > 1:
                if accumulation != config.gradient_accumulation_steps:
                    raise ValueError("Actual accumulation differs from its Layerwise memory selection")
                executor_options["gradient_accumulation_steps"] = accumulation
            if getattr(config, "_tt_native_layerwise_scheduled_optimizer", False):
                executor_options["scheduled_optimizer"] = True
            expected=getattr(config,'_tt_expected_streamed_numerical_contract',None)
            if expected is not None:executor_options['expected_numerical_contract']=expected
        if stack_implementation == DENSE_STREAMED_IMPLEMENTATION:
            from .runtime.dense_executor import build_dense_executor
            build_executor = build_dense_executor
            reserve = getattr(config, "_tt_native_dense_gradient_window", None)
            if reserve is not None:
                if config.gradient_accumulation_steps != reserve["max_microbatches"]:
                    raise ValueError("Dense accumulation differs from the physical owner")
                model._tt_native_dense_gradient_window = reserve
            if dense_layerwise is not None:
                executor_options['variable_layerwise'] = True
            executor_options['frozen_rotary_compile_options']=dict(compile_policy['options'])
            if frozen_storage_candidate is not None:
                executor_options['frozen_storage_policy']=frozen_storage_candidate
            if getattr(model,'_tt_dense_native_dropout_owned',False):
                executor_options['dropout_seed']=int(config.seed)
        executor = build_executor(model,plan=architecture_report.plan,
            decoder_path=architecture_report.weight_map.decoder_path,device=device_manager.device,
            data_report=data_report,cache_root=Path(config.project_dir)/"native_program_cache",
            runtime_source_hash=os.environ.get("TT_FINETUNE_RUNTIME_SOURCE_SHA256"),**executor_options)
        if dense_layerwise is not None and (
                not isinstance(executor.engine, BucketedDenseTrainingEngine)
                or executor.engine.sequence_buckets != tuple(dense_layerwise["physical_sequences"])):
            raise ValueError("Dense Layerwise executor lost its admitted physical buckets")
        if getattr(config, "_tt_native_mixed_layerwise", None):
            from .runtime.dense_mixed_parallel_engine import MixedParallelTrainingEngine

            if (type(executor.engine) is not MixedParallelTrainingEngine
                    or executor.engine.profile.provenance()["contract"] != config._tt_native_mixed_layerwise):
                raise ValueError("Mixed Layerwise executor changed its admitted numerical owner")
        if getattr(config, "_tt_require_streamed_memory_contract", False):
            metrics["streamed_memory_admission"] = executor.report.packing_audit["streamed_memory_admission"]
            publish_metrics()
    else:
        executor = build_resident_executor(
            model,plan=architecture_report.plan,
            decoder_path=architecture_report.weight_map.decoder_path,
            device=device_manager.device,
            runtime_source_hash=os.environ.get("TT_FINETUNE_RUNTIME_SOURCE_HASH"),
        )
    from .runtime.native_checkpointing import bind_native_checkpointing
    checkpointing_policy = bind_native_checkpointing(model, executor)
    if checkpointing_policy is not None:
        metrics["native_gradient_checkpointing"] = checkpointing_policy
    materialize_device_state = getattr(
        executor.engine, "materialize_device_state", None
    )
    if callable(materialize_device_state):
        # Qualification reads the initial packed state before training.  For
        # a segmented owner, establish its bounded upload boundaries first;
        # otherwise that audit's host read synchronizes every still-lazy
        # partition through one unbounded TT-Metal dispatch burst.
        materialize_device_state()
    metrics["architecture"]["executor_backend"] = "resident_exact"
    metrics["architecture"]["executor_fallback_reason"] = None
    metrics["execution"] = {
        "selected_plan": architecture_report.plan.selected_stack_backend,
        "actual_executor": "resident_exact",
        "fallback": None,
        "resident": executor.report.to_dict(),
        "persistent_physical_state": True,
        "logical_parameter_refresh_per_step": False,
    }
    scaled_rms_profile=getattr(executor.engine,'scaled_rms_profile',None)
    if scaled_rms_profile is not None:
        publish_metrics=scaled_rms_profile.metrics_publisher(
            publish_metrics,executor.report.packing_audit)
    four_norm_profile=getattr(executor.engine,'four_norm_profile',None)
    if four_norm_profile is not None:
        publish_metrics=four_norm_profile.metrics_publisher(
            publish_metrics,executor.report.packing_audit)
    if getattr(executor.engine,'affine_gated_selection',None) is not None:
        publish_metrics=executor.engine.compiled_replay_owner.metrics_publisher(
            publish_metrics,executor.report.packing_audit)
    shared_affine_profile=getattr(executor.engine,'shared_affine_profile',None)
    if shared_affine_profile is not None:
        publish_metrics=shared_affine_profile.metrics_publisher(
            publish_metrics,executor.report.packing_audit)
    centered_profile=getattr(executor.engine,'centered_compiled_profile',None)
    if centered_profile is not None:
        publish_metrics=centered_profile.metrics_publisher(
            publish_metrics,executor.report.packing_audit)
    if compile_policy is not None:
        metrics["execution"]["compile_policy"] = compile_policy
    public_nll_binding=getattr(executor.engine,'public_bf16_nll_binding',None)
    if public_nll_binding is not None:
        publish_metrics=public_nll_binding.metrics_publisher(
            publish_metrics,executor.report.packing_audit)
    metrics["peft_execution_strategy"] = "resident_full_stack"
    metrics["optimizer_tile_packed"] = True
    metrics["optimizer_tile_packed_selected_automatically"] = config.optimizer_layout=="auto"
    from .runtime.native_execution_policy import current_policy
    requested_policy=current_policy()
    if requested_policy.custom_optimizer or requested_policy.execution_graph_layout!="auto" or requested_policy.experimental_fx_fusion:
        from .runtime.native_frontend_fx import receipt as frontend_fx_receipt
        metrics["execution"]["public_execution_policy"]=dict(requested=vars(requested_policy),
            frontend_fx_fusion=frontend_fx_receipt(),
            canonical_physical_optimizer_authority_preserved=True,
            mandatory_internal_lifetime_boundaries_preserved=True,hardware_qualification_not_implied=True)
    if audit_training_state:
        initial_state = executor.bounded_to_cpu(
            executor.engine.optimizer_state
        )
        if getattr(executor.packed,'abi_version',None)=='plural_typed_matrix_parameters_v1':
            initial_logical=executor.packed.logical_state(executor.packed.parameter_pages(initial_state))
        else:
            initial_rows = executor.packed.trainable_pages.shape[0]
            initial_logical = executor.packed.logical_state(initial_state[:initial_rows])
        expected_initial = executor.packed.logical_state()
        initial_mismatches = [
            name for name, expected in expected_initial.items()
            if not torch.equal(initial_logical[name], expected)
        ]
        metrics["initial_training_state"] = {
            "trainable": _tensor_digest(torch, list(initial_logical.items())),
            "host_packed_trainable": _tensor_digest(torch, list(expected_initial.items())),
            "device_initial_state_exact": not initial_mismatches,
            "device_initial_state_mismatches": initial_mismatches,
            "trainable_finiteness": _tensor_finiteness(
                torch, list(initial_logical.items())
            ),
        }
        if initial_mismatches:
            raise RuntimeError(
                "resident initial device state differs from host packed parameters: "
                f"{len(initial_mismatches)} tensors; first={initial_mismatches[0]}"
            )
        if os.environ.get("TT_FINETUNE_DEBUG_AUDIT_SEGMENT_INPUTS") == "1":
            for index, segment in enumerate(getattr(executor.engine, "segment_engines", ())):
                for name, expected in (
                    ("frozen", segment.packed.frozen_pages),
                    ("optimizer_state", torch.cat((
                        segment.packed.trainable_pages,
                        torch.zeros_like(segment.packed.trainable_pages),
                        torch.zeros_like(segment.packed.trainable_pages),
                    ))),
                ):
                    observed = executor.bounded_to_cpu(getattr(segment, name))
                    exact = torch.equal(expected, observed)
                    print(f"TT_FINETUNE_SEGMENT_INITIAL_AUDIT {index} {name} exact={exact}", flush=True)
                    if not exact:
                        raise RuntimeError(f"segment {index} staged {name} differs from host")
    record_stage("optimizer_setup", "completed")

    record_stage("dataset_preparation", "started")
    if dataset is None:
        dataset = get_dataset(config=config,split="train",collate_fn=collate_fn_for_causal_lm)
    data_pipeline_report = (
        dataset.pipeline_report(epoch=resumed_epoch)
        if hasattr(dataset, "pipeline_report") else None
    )
    saved_data_pipeline = resumed_trainer_state.get("data_pipeline", {})
    if (
        saved_data_pipeline
        and layerwise_resume is None
        and data_pipeline_report is not None
        and saved_data_pipeline.get("contract_hash")
        != data_pipeline_report.get("contract_hash")
    ):
        raise ValueError(
            "resume dataset contract differs from the checkpoint: "
            f"saved={saved_data_pipeline.get('contract_hash')} "
            f"current={data_pipeline_report.get('contract_hash')}"
        )
    if data_pipeline_report is not None:
        metrics["data_pipeline"] = data_pipeline_report
    if compile_sequence_buckets is not None:
        if not hasattr(dataset, "get_compile_warmup_dataloader"):
            raise ValueError(
                "the selected dataset does not support deterministic "
                "sequence-bucket compile warmup"
            )
        dataloader = dataset.get_compile_warmup_dataloader(
            compile_sequence_buckets,
            repeats=compile_bucket_repeats,
            epoch=resumed_epoch,
        )
        metrics["compile_warmup_schedule"] = dict(
            dataset.compile_warmup_schedule
        )
        dataloader_factory = lambda _epoch: dataloader
    else:
        dataloader = (dataset.get_dataloader_for_epoch(resumed_epoch)
                      if layerwise_resume is not None else dataset.get_dataloader())
        dataloader_factory = (
            dataset.get_dataloader_for_epoch
            if hasattr(dataset, "get_dataloader_for_epoch")
            else lambda _epoch: dataloader
        )
    steps_per_epoch = math.ceil(
        len(dataloader) / config.gradient_accumulation_steps
    )
    layerwise_horizon = getattr(config, "_tt_native_layerwise_horizon", None)
    planned_steps = layerwise_horizon if layerwise_horizon is not None else planned_optimizer_steps(
        num_epochs=config.num_epochs, accumulation=config.gradient_accumulation_steps,
        max_steps=config.max_steps, batches_per_epoch=len(dataloader),
        epoch_batch_count=(getattr(dataset, "batch_count_for_epoch", None)
                           if compile_sequence_buckets is None else None),
    )
    observed_epoch_ends = getattr(config, "_tt_native_layerwise_epoch_boundaries", None)
    learning_rates, warmup_steps = _scheduler_values(config, planned_steps)
    operations = ResidentTrainingOps(
        executor=executor,
        device_manager=device_manager,
        learning_rates=learning_rates,
        beta1=config.adam_beta1,
        beta2=config.adam_beta2,
        epsilon=config.adam_epsilon,
        weight_decay=config.weight_decay,
        initial_step=resumed_step,
        initial_micro_step=resumed_micro_step,
        profile_phases=profile_phases,
        audit_gradients=audit_training_state,
        audit_device_inputs=audit_device_inputs,
        max_grad_norm=config.max_grad_norm,
        allow_dynamic_optimizer_inputs=getattr(config,'_tt_native_dynamic_optimizer_candidate',False),
        lora_plus_lr_ratio=getattr(config,'lora_plus_lr_ratio',None),
        optimizer_schedule_changes=getattr(config,'_tt_native_optimizer_schedule_changes',False),
        execution_graph_layout=getattr(config,"execution_graph_layout","auto"),
        prepared_dense_frame_windows=(
            dataset._prepared_dense_frame_windows() if dense_layerwise is not None else None),
        prepared_dense_training_horizon=(
            planned_steps if dense_layerwise is not None and eval_dataloader is None
            and compile_sequence_buckets is None and (stop_after is None or stop_after >= planned_steps) else None),
    )
    if dense_layerwise is not None:
        metrics["execution"]["dense_chain_retirement"] = operations.dense_chain_retirement
    if getattr(config, "_tt_native_layerwise_scheduled_optimizer", False):
        metrics["execution"]["scheduled_optimizer_inputs"] = operations._optimizer_input_receipts
        if operations._uses_optimizer_data_inputs:
            executor.engine.retire_fixed_optimizer_destinations()
    if config.max_grad_norm is None:
        resident_report=metrics['execution']['resident']
        count_fields=('public_custom_calls_per_step','physical_programs_per_step','physical_program_breakdown')
        resident_report['construction_program_counts_before_gradient_policy']={name:resident_report.get(name)for name in count_fields}
        resident_report.update({name:getattr(executor.engine,name,None)for name in count_fields})
        metrics['execution']['selected_gradient_processing']=dict(mode='disabled_raw_passthrough',maximum=None,
            clipping_programs=0,existing_clipping_buffers_still_reserved=True,
            construction_plan_fingerprint_retained_as_construction_identity=True)
    optimizer = operations.optimizer
    if resume_payload is not None:
        optimizer_state = resume_payload.get("optimizer_state_dict")
        if optimizer_state is None:
            raise ValueError(
                "exact resident resume requires a checkpoint saved with optimizer state"
            )
        inner_micro=optimizer_state.get("completed_micro_steps",resumed_step if config.gradient_accumulation_steps==1 else None)
        if optimizer_state.get("optimizer_step")!=resumed_step or inner_micro!=resumed_micro_step:
            raise ValueError("Checkpoint optimizer and trainer update/microbatch clocks differ")
        operations.load_checkpoint_state(optimizer_state)
    record_stage("dataset_preparation", "completed")

    record_stage("training_schedule_setup", "started")
    running_losses = []
    running_seconds = []
    running_learning_rates = []
    checkpoint_events = []
    batch_identity_history = []
    compile_stage_completed = False
    if config.do_eval and eval_dataloader is None:
        raise ValueError(
            "Evaluation was requested, but this Native owner has no prepared "
            "qualified inference path. Evaluation was not silently skipped; "
            "no training updates were executed. Select a qualified inference "
            "owner or explicitly set eval_strategy='no'."
        )
    def validate_streamed():
        # Keep the existing inference owner; no training or fallback operation.
        with evaluation_context(torch_module=torch, operations=operations):
            return evaluate_batches(
                eval_dataloader, forward_loss=operations.evaluation_loss,
                loss_value=lambda loss: float(loss.cpu()),
                max_batches=config.max_eval_batches,
                ignored_index=config.ignored_index,
            )

    evaluation = EvaluationController.from_config(
        config, has_eval_dataset=eval_dataloader is not None, evaluate=validate_streamed
    )
    validation_history = evaluation.history
    metrics["evaluation_events"] = evaluation.events
    metrics["training_schedule"] = {
        "epochs": config.num_epochs, "optimizer_steps_per_epoch": steps_per_epoch,
        "microbatches_per_epoch": len(dataloader), "planned_optimizer_steps": planned_steps,
        "max_steps_overrides_epochs": config.max_steps is not None,
        "drop_last": config.dataloader_drop_last,
    }
    initial_eval = evaluation.start(
        resumed_step, resumed_epoch + resumed_batch_in_epoch / max(1, len(dataloader))
    )
    if initial_eval:
        metrics["initial_validation_loss"] = initial_eval["loss"]
        logger.info(format_evaluation_progress(initial_eval))
        publish_metrics()

    def trainer_checkpoint_state(state, *, batch_in_epoch=None, epoch=None):
        value = {
            "micro_step": state.micro_step,
            "batch_in_epoch": (
                state.batch_in_epoch
                if batch_in_epoch is None else batch_in_epoch
            ),
            "resident_optimizer_step": operations.optimizer_steps,
        }
        checkpoint_inputs = getattr(config, "_tt_native_layerwise_checkpoint_inputs", None)
        if checkpoint_inputs is not None:
            prepared = checkpoint_inputs[state.optimizer_step]
            if (prepared["completed_optimizer_updates"] != operations.optimizer_steps
                    or prepared["completed_microbatches"] != state.micro_step
                    or state.micro_step != operations.completed_micro_steps):
                raise ValueError("Layerwise checkpoint does not match completed training clocks")
            value["prepared_data"] = prepared
            value["batch_in_epoch"] = prepared["cursor"]["batch_cursor"]
            epoch = prepared["cursor"]["epoch"]
        if data_pipeline_report is not None:
            value["data_pipeline"] = {
                "algorithm": data_pipeline_report["algorithm"],
                "contract_hash": data_pipeline_report["contract_hash"],
                "epoch": state.epoch if epoch is None else epoch,
                "batch_offset": value["batch_in_epoch"],
                "shuffle_seed": config.seed,
                "prefetch_state": "deterministically_reconstructed",
            }
        return value

    def actual_epoch_end(record):
        if observed_epoch_ends is not None:
            return observed_epoch_ends[record.step]
        return record.batch_in_epoch >= record.batches_in_epoch

    def save_checkpoint(record, state, *, final=False):
        operations.sync_model_for_checkpoint()
        final_epoch = state.epoch
        if not final and actual_epoch_end(record):
            final_epoch += 1
        return checkpoint_manager.save_checkpoint(
            model,
            record if isinstance(record, int) else record.step,
            final_epoch,
            optimizer,
            metrics={"trainer_state": trainer_checkpoint_state(
                state, batch_in_epoch=0 if final_epoch > state.epoch else None,
                epoch=final_epoch if observed_epoch_ends is not None else None,
            )},
            checkpoint_name="final_model.pth" if final else None,
        )

    from .runtime import worker_fences

    def on_step(record, state):
        nonlocal compile_stage_completed
        worker_fences.observe("end", record.step - 1)
        due = (checkpoint_manager.should_save_checkpoint(record.step) or
               (observed_epoch_ends is not None and actual_epoch_end(record)
                and checkpoint_manager.should_save_checkpoint(record.step, epoch=record.epoch + 1)))
        if worker_fences.collecting():
            if due:
                # Mirror the device reads of save_checkpoint, without ever
                # publishing a checkpoint from a dry worker.
                worker_fences.observe("checkpoint-read", record.step - 1)
                operations.sync_model_for_checkpoint()
                operations.optimizer.state_dict()
                worker_fences.observe("checkpoint-done", record.step - 1)
            return
        if not compile_stage_completed:
            record_stage("device_compile_and_first_step", "completed")
            record_stage("steady_training", "started")
            compile_stage_completed = True
        running_losses.append(record.loss)
        running_seconds.append(record.seconds)
        running_learning_rates.append(record.learning_rate)
        batch_identity_history.append({
            "step": record.step,
            "host": operations.last_host_batch_signature,
            "device": operations.last_device_batch_signature,
        })
        eval_event = evaluation.after_step(record, state)
        progress = training_progress(record, state, total_steps=planned_steps,
                                     total_epochs=config.num_epochs if config.max_steps is None else None, evaluation=eval_event)
        metrics["training_progress"] = progress
        if (record.step == 1 or record.step % config.steps_freq == 0
                or record.step == planned_steps or eval_event):
            logger.info(format_training_progress(**progress))
        if due:
            worker_fences.observe("checkpoint-read", record.step - 1)
            path = save_checkpoint(record, state)
            worker_fences.observe("checkpoint-done", record.step - 1)
            checkpoint_events.append({"step": record.step, "path": path})
        metrics.update({
            "global_steps": record.step,
            "step_losses": running_losses,
            "step_learning_rates": running_learning_rates,
            "step_e2e_seconds": running_seconds,
            "checkpoint_events": checkpoint_events,
            "validation_history": validation_history,
            "batch_identity_history": batch_identity_history,
        })
        if record.step == 1 or record.step % config.steps_freq == 0 or eval_event:
            publish_metrics()

    loop_steps = stop_after if stop_after is not None else config.max_steps
    if layerwise_horizon is not None and loop_steps is not None:
        loop_steps = min(loop_steps, layerwise_horizon)
    loop = TrainingLoop(
        LoopConfig(
            num_epochs=config.num_epochs,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            max_steps=loop_steps,
            max_grad_norm=config.max_grad_norm,
            # Keep forward, backward, clipping and AdamW under one device
            # execution boundary.  Loss is read only after optimizer sync.
            fuse_backward_optimizer=True,
            loss_read_interval=loss_read_interval,
        ),
        operations,
        on_step=on_step,
    )
    record_stage("training_schedule_setup", "completed")
    record_stage("device_compile_and_first_step", "started")
    worker_fences.observe("prepared")
    state, records = loop.run(
        dataloader_factory,
        observed_epoch_ends=observed_epoch_ends,
        state=LoopState(
            epoch=resumed_epoch,
            optimizer_step=resumed_step,
            micro_step=resumed_micro_step,
            batch_in_epoch=resumed_batch_in_epoch,
        ),
    )
    if not compile_stage_completed:
        record_stage("device_compile_and_first_step", "completed")
        record_stage("steady_training", "started")
    record_stage("steady_training", "completed")

    record_stage("checkpoint_and_export", "started")
    eval_count = len(evaluation.events)
    final_eval = evaluation.finish(
        state.optimizer_step,
        epoch_progress(records[-1]) if records else float(state.epoch),
        records[-1].loss if records else None,
    )
    if final_eval:
        metrics["final_validation_loss"] = final_eval["loss"]
        if len(evaluation.events) > eval_count:
            logger.info(format_evaluation_progress(final_eval))
    worker_fences.observe("export-read")
    if worker_fences.collecting():
        if (operations.optimizer_steps != loop_steps or state.optimizer_step != loop_steps
                or len(records) != loop_steps):
            raise RuntimeError("Incomplete PJRT resource walk")
        operations.sync_model_for_checkpoint()
        operations.optimizer.state_dict()
        worker_fences.observe("terminal")
        raise worker_fences.Collected
    checkpoint = save_checkpoint(state.optimizer_step, state, final=True)
    worker_fences.observe("terminal")
    checkpoint_payload = torch.load(checkpoint, map_location="cpu")
    packed_checkpoint = checkpoint_payload.get("optimizer_state_dict", {})
    optimizer_sections,resume_state_saved=_resident_optimizer_sections(torch,executor,packed_checkpoint)
    metrics['execution']['exact_resume_state_saved']=resume_state_saved
    model_state = checkpoint_payload["model_state_dict"]
    if getattr(config, "_tt_native_mixed_layerwise", None):
        sections = {
            name: dict(digest=_tensor_digest(torch, list(values.items())),
                       finiteness=_tensor_finiteness(torch, list(values.items())),
                       nonzero_words=sum(int(torch.count_nonzero(value)) for value in values.values()))
            for name, values in optimizer_sections.items()
        }
        initial = _tensor_digest(torch, list(executor.packed.logical_state().items()))
        if (any(not report["finiteness"]["finite"] for report in sections.values())
                or operations.optimizer_steps != state.optimizer_step
                or operations.completed_micro_steps != state.micro_step):
            raise ValueError("Mixed Layerwise terminal optimizer state failed its completion check")
        metrics["mixed_layerwise_terminal_optimizer"] = dict(
            optimizer_steps=operations.optimizer_steps, completed_microsteps=operations.completed_micro_steps,
            dropout_microstep=executor.engine.dropout_controller.microstep,
            initial_parameters=initial, terminal_sections=sections, saved_resume_state=resume_state_saved,
            parameters_changed=initial != sections["parameters"]["digest"],
            numerical_progression=executor.engine.provenance()["whole_backward_replay"],
        )
    if audit_training_state:
        metrics["final_training_state"] = {
            "trainable": _tensor_digest(torch, list(model_state.items())),
            "trainable_finiteness": _tensor_finiteness(
                torch, list(model_state.items())
            ),
            "optimizer_logical": _tensor_digest(
                torch,
                [
                    (f"{section}.{name}", value)
                    for section, values in optimizer_sections.items()
                    for name, value in values.items()
                ],
            ),
            "optimizer_logical_finiteness": _tensor_finiteness(
                torch,
                [
                    (f"{section}.{name}", value)
                    for section, values in optimizer_sections.items()
                    for name, value in values.items()
                ],
            ),
            "checkpoint_sha256": hashlib.sha256(
                Path(checkpoint).read_bytes()
            ).hexdigest(),
        }
    phase_seconds = {
        name: list(values) for name, values in operations.phase_seconds.items()
    }
    step_seconds = [record.seconds for record in records]
    first_use_indices = set()
    if streamed:
        seen = set()
        for index,record in enumerate(records):
            geometry = tuple(record.sequence_lengths)
            if geometry not in seen:
                first_use_indices.add(index)
                seen.add(geometry)
    measured_indices = _steady_measurement_indices(len(records),warmup_count=profile_warmup_steps,
                                                   first_use_indices=first_use_indices)
    step_summary = (
        _timing_summary([step_seconds[i] for i in measured_indices], warmup_count=0)
        if streamed else _timing_summary(step_seconds, warmup_count=profile_warmup_steps)
    )
    metrics.update({
        "status": (
            "completed" if state.optimizer_step >= planned_steps else "interrupted"
        ),
        "planned_optimizer_steps": planned_steps,
        "warmup_steps": warmup_steps,
        "global_steps": state.optimizer_step,
        "epochs_completed": state.epoch,
        "step_losses": [record.loss for record in records],
        "step_learning_rates": [record.learning_rate for record in records],
        "step_e2e_seconds": step_seconds,
        "step_tokens_per_second": [
            record.useful_tokens / record.seconds for record in records
        ],
        "step_useful_tokens": [record.useful_tokens for record in records],
        "step_padded_tokens": [record.padded_tokens for record in records],
        "step_sequence_lengths": [
            list(record.sequence_lengths) for record in records
        ],
        "step_data_wait_seconds": [record.data_wait_seconds for record in records],
        "checkpoint_events": checkpoint_events,
        "validation_history": validation_history,
        "final_validation_loss": final_eval["loss"] if final_eval else None,
        "batch_identity_history": batch_identity_history,
        "gradient_clipping": {
            "max_grad_norm": config.max_grad_norm,
            "implementation": operations.tt_clip_mode,
            "history": [],
        },
        "gradient_audit": operations.gradient_audit,
        "resident_evolving_audit": operations.evolving_audit,
        "checkpoint": checkpoint,
        "optimizer_placement": "resident_packed_device",
        "phase_seconds": phase_seconds,
        "phase_summaries": {
            name: _timing_summary(
                values,
                warmup_count=0 if name == "zero_grad" else profile_warmup_steps,
            )
            for name, values in phase_seconds.items()
        },
        "step_e2e_summary": step_summary,
        "steady_step_e2e_summary": step_summary,
        "steady_step_seconds": step_summary["mean_seconds"],
        "steady_measurement_steps": [
            records[i].step for i in measured_indices
        ],
        "compile": {
            "first_step_seconds": step_seconds[0] if step_seconds else None,
            "compilation_excluded_from_steady_state": True,
            "excluded_first_physical_bucket_steps": [records[i].step for i in sorted(first_use_indices)],
            "resident_executor_reused_across_steps": True,
            "physical_sequence_bucket": None if streamed else operations.physical_sequence_length,
            "physical_sequence_buckets": sorted(operations.physical_sequence_lengths_seen),
            "logical_sequence_buckets": sorted(
                operations.logical_sequence_lengths_seen
            ),
            "resident_executor_reused_across_compatible_buckets": True,
            "per_bucket_parameter_repacking": False,
        },
    })
    _publish_data_execution_contract(
        metrics,
        records,
        context_ceiling=config.max_length,
        resident_physical_bucket=None if streamed else operations.physical_sequence_length,
    )
    record_stage("checkpoint_and_export", "completed")
    streamed_replay=getattr(executor.engine,'_streamed_compiled_replay_owner',None)
    if streamed_replay is not None:
        metrics['execution']['streamed_compiled_replay']=streamed_replay.provenance()
    native_provenance=getattr(executor.engine,'native_execution_provenance',None)
    if callable(native_provenance):
        metrics['execution']['native_owner_provenance']=native_provenance()
    metrics["startup_profile"]["current_stage"] = "completed"
    publish_metrics()
    return metrics


@allocator_driven_training
@scoped_public_native_attention
def run(
    config,
    *,
    audit_device_inputs: bool = False,
    stop_after: int | None = None,
    backward_loss_scale: float | None = None,
    fuse_step: bool = False,
    profile_phases: bool = False,
    profile_warmup_steps: int = 4,
    capture_profile_ir: bool = False,
    capture_ttnn_forward_graph: bool = False,
    optimizer_foreach: bool = False,
    optimizer_tile_packed: bool = False,
    optimizer_pack_bytes: int = 1024 * 1024,
    optimizer_packing_strategy: str = "contiguous",
    split_clip_optimizer: bool = False,
    split_optimizer_phases: bool = False,
    split_after_forward: bool = False,
    auto_split_after_forward: bool = False,
    split_after_loss: bool = False,
    packed_gradient_clip: bool = False,
    attention_query_block: int | None = None,
    attention_backend: str | None = None,
    peft_execution_strategy: str = "framework_safe",
    moe_execution_strategy: str = "auto",
    loss_read_interval: int = 1,
    xla_cache: Path | None = None,
    audit_training_state: bool = False,
    service_context: dict | None = None,
    compile_sequence_buckets: tuple[int, ...] | list[int] | None = None,
    compile_bucket_repeats: int = 4,
    require_streamed_memory_contract: bool = False,
    expected_streamed_numerical_contract: str | None = None,
    startup_output: Path | None = None,
) -> dict:
    startup_started = time.perf_counter()
    if type(require_streamed_memory_contract) is not bool:
        raise ValueError("require_streamed_memory_contract must be boolean")
    config._tt_require_streamed_memory_contract = require_streamed_memory_contract
    if expected_streamed_numerical_contract is not None:
        from .runtime.streamed_compiled_replay import is_original_compiled_contract
        if not require_streamed_memory_contract or not is_original_compiled_contract(expected_streamed_numerical_contract):
            raise ValueError('expected streamed numerical contract requires explicit represented memory admission')
    config._tt_expected_streamed_numerical_contract=expected_streamed_numerical_contract
    optimizer_tile_packed_requested = optimizer_tile_packed
    if stop_after is not None and stop_after <= 0:
        raise ValueError("stop_after must be positive")
    if profile_warmup_steps < 0:
        raise ValueError("profile_warmup_steps must be non-negative")
    if loss_read_interval <= 0:
        raise ValueError("loss_read_interval must be positive")
    if compile_bucket_repeats <= 0:
        raise ValueError("compile_bucket_repeats must be positive")
    if attention_query_block is not None and (
        attention_query_block <= 0 or attention_query_block % 32
    ):
        raise ValueError("attention_query_block must be a positive tile multiple")
    if attention_query_block is not None:
        config.tt_attention_query_chunk_tokens = int(attention_query_block)
    if attention_backend is not None:
        if attention_backend not in {"auto", "safe", "native"}:
            raise ValueError("unsupported attention_backend")
        config.tt_attention_backend = attention_backend
    if peft_execution_strategy not in {
        "framework_safe",
        "native_grouped",
        "native_resident_mlp",
        "native_resident_mlp_attention",
        "native_scalable_projection",
    }:
        raise ValueError("unsupported peft_execution_strategy")
    if peft_execution_strategy != "framework_safe":
        config.lora_backend = "native_experimental"
        config.lora_scalable_full_projection = (
            peft_execution_strategy == "native_scalable_projection"
        )
        config.lora_scalable_projection_strict = (
            peft_execution_strategy == "native_scalable_projection"
        )
        config.lora_resident_full_mlp_backward = peft_execution_strategy in {
            "native_resident_mlp",
            "native_resident_mlp_attention",
        }
        config.lora_resident_output_attention_backward = (
            peft_execution_strategy == "native_resident_mlp_attention"
        )
    if moe_execution_strategy not in {"auto", "safe", "sparse", "dynamic"}:
        raise ValueError("unsupported moe_execution_strategy")
    config.tt_moe_backend = moe_execution_strategy
    if backward_loss_scale is None:
        backward_loss_scale = (
            128.0
            if (
                config.use_tt
                and config.training_model_type == "token_rows"
                and config.max_grad_norm is not None
            )
            else 1.0
        )
    if backward_loss_scale < 1.0:
        raise ValueError("backward_loss_scale must be at least 1")
    if optimizer_foreach and optimizer_tile_packed:
        raise ValueError(
            "optimizer_foreach and optimizer_tile_packed are mutually exclusive"
        )
    if packed_gradient_clip and not optimizer_tile_packed:
        raise ValueError(
            "packed_gradient_clip requires optimizer_tile_packed"
        )
    if optimizer_pack_bytes <= 0:
        raise ValueError("optimizer_pack_bytes must be positive")
    if optimizer_packing_strategy not in {
        "contiguous",
        "shape_grouped",
    }:
        raise ValueError(
            "optimizer_packing_strategy must be contiguous or shape_grouped"
        )
    if split_after_forward and auto_split_after_forward:
        raise ValueError(
            "split_after_forward and auto_split_after_forward are mutually "
            "exclusive"
        )

    output = Path(config.project_dir)
    if startup_output is None:
        output.mkdir(parents=True, exist_ok=True)
    else:
        if (config.resume_from_checkpoint or capture_profile_ir
                or getattr(config, "profile_device_memory", False)
                or os.path.lexists(output)):
            raise ValueError("Deferred worker output requires a fresh, unprofiled output")
        startup_output.mkdir(exist_ok=False)
    if capture_profile_ir:
        profile_ir_dir = output / "profile_ir"
        profile_ir_dir.mkdir(parents=True, exist_ok=True)
        os.environ["XLA_SAVE_TENSORS_FILE"] = str(
            profile_ir_dir / "compiled_graphs.stablehlo.txt"
        )
        os.environ["XLA_SAVE_TENSORS_FMT"] = "stablehlo"

    import torch

    if bool(getattr(config, "profile_device_memory", False)):
        # Must be enabled before DeviceManager opens the PJRT-owned device.
        # TT_METAL_LOGS_PATH is supplied by the isolated public backend.
        import ttnn

        ttnn.device.EnableMemoryReports()

    if xla_cache is not None:
        _initialize_xla_cache(xla_cache)

    from blacksmith.datasets.torch.dataset_utils import get_dataset
    from blacksmith.models.torch.huggingface.hf_models import get_model
    from blacksmith.tools.checkpoints_manager import CheckpointManager
    from blacksmith.tools.device_manager import DeviceManager
    from .runtime.custom_call_identity import install_native_semantic_identity
    install_native_semantic_identity()
    from blacksmith.tools.logging_manager import TrainingLogger
    from blacksmith.tools.reproducibility_manager import ReproducibilityManager
    from blacksmith.tools.torch_helpers import collate_fn_for_causal_lm

    from .runtime.torch_xla_ops import TorchXlaTrainingOps
    from .runtime.training_dropout import (
        DropoutMaskController,
    )

    metrics_path = (startup_output or output) / "training_metrics.json"
    logger = TrainingLogger(config)
    reproducibility = ReproducibilityManager(config)
    reproducibility.setup()
    device_manager = DeviceManager(config)
    if startup_output is None:
        checkpoint_manager = CheckpointManager(config, logger, device_manager.device)
    metrics = {
        "status": "running",
        "engine": "tt_finetune.runtime.TrainingLoop",
        "model_name": config.model_name,
        "batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "effective_batch_size": (
            config.batch_size * config.gradient_accumulation_steps
        ),
        "max_length": config.max_length,
        "max_steps": config.max_steps,
        "execution_stop_after": stop_after,
        "tt_input_materialization_barrier": bool(config.use_tt),
        "tt_input_materialization_contract": (
            "batch_only_xla_sync_multi"
            if getattr(
                config, "tt_selective_input_materialization", False
            )
            else "global_xla_step_marker"
            if config.use_tt
            else "host_or_cuda_default"
        ),
        "backward_loss_scale": backward_loss_scale,
        "right_padding_safe_attention": bool(config.use_tt),
        "fuse_backward_optimizer": fuse_step,
        "profile_phases": profile_phases,
        "profile_warmup_steps": profile_warmup_steps,
        "loss_read_interval": loss_read_interval,
        "compile_cache": str(xla_cache) if xla_cache is not None else None,
        "capture_profile_ir": capture_profile_ir,
        "capture_ttnn_forward_graph": capture_ttnn_forward_graph,
        "torch_fx_fusion": config.tt_enable_torch_fx_fusion_pass,
        "optimizer_foreach": optimizer_foreach,
        "optimizer_tile_packed_requested": optimizer_tile_packed_requested,
        "optimizer_tile_packed": optimizer_tile_packed,
        "optimizer_pack_bytes": optimizer_pack_bytes,
        "optimizer_packing_strategy": optimizer_packing_strategy,
        "split_clip_optimizer": split_clip_optimizer,
        "packed_gradient_clip": packed_gradient_clip,
        "attention_query_block": int(getattr(
            config, "tt_attention_query_chunk_tokens", 128
        )),
        "attention_backend": str(getattr(
            config, "tt_attention_backend", "auto"
        )),
        "peft_execution_strategy": peft_execution_strategy,
        "moe_execution_strategy": moe_execution_strategy,
        "split_optimizer_phases": split_optimizer_phases,
        "split_after_forward_requested": split_after_forward,
        "auto_split_after_forward": auto_split_after_forward,
        "split_after_loss": split_after_loss,
        "lora_backend_requested": getattr(
            config, "lora_backend", "auto"
        ),
        "native_attention_memory_policy": public_attention_memory_report(),
        "persistent_runtime": service_context,
        "audit_training_state": audit_training_state,
        "startup_profile": {
            "contract": "public_startup_stages_v1",
            "current_stage": "runtime_initialization",
            "events": [],
        },
    }
    stage_started = startup_started

    def publish_metrics() -> None:
        metrics["native_training_memory_policy"] = public_training_memory_report()
        metrics["physical_memory_admission_policy"] = public_physical_memory_report()
        temporary = metrics_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(metrics, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(metrics_path)

    def record_stage(stage: str, status: str) -> None:
        nonlocal stage_started
        set_device_allocation_phase(stage)
        now = time.perf_counter()
        event = {
            "stage": stage,
            "status": status,
            "elapsed_seconds": now - startup_started,
        }
        if status == "completed":
            event["stage_seconds"] = now - stage_started
        else:
            stage_started = now
        profile = metrics["startup_profile"]
        profile["current_stage"] = (
            stage if status == "started" else f"{stage}_completed"
        )
        profile["events"].append(event)
        publish_metrics()
        logger.info(
            f"tt-finetune stage {stage}: {status} "
            f"({event['elapsed_seconds']:.1f}s elapsed)"
        )

    publish_metrics()
    record_stage("runtime_initialization", "completed")

    try:
        record_stage("model_loading", "started")
        logger.info("Loading model through tt-finetune direct worker")
        project_dir = config.project_dir
        try:
            # The loader can file-back frozen weights before it proves the
            # numerical owner. Keep that storage with the startup evidence.
            if startup_output is not None:
                config.project_dir = str(startup_output)
            model = get_model(config, device_manager.device, compile_model=True)
        finally:
            if startup_output is not None:
                config.project_dir = project_dir
        model.train()
        record_stage("model_loading", "completed")
        record_stage("optimizer_setup", "started")
        uncompiled_model = getattr(model, "_orig_mod", model)
        if require_streamed_memory_contract:
            from .runtime.streamed_memory_admission import require_streamed_memory_owner
            require_streamed_memory_owner((getattr(uncompiled_model, "_tt_architecture_report", None),
                getattr(uncompiled_model, "_tt_public_resident_admission", None)))
        if getattr(config, "_tt_native_mixed_layerwise", None):
            if not getattr(uncompiled_model, "_tt_dense_mixed_parallel_owned", False):
                raise ValueError("Loaded model does not supply its admitted mixed parallel-affine owner")
            uncompiled_model._tt_native_mixed_layerwise_budget_bytes = config._tt_native_mixed_layerwise_budget_bytes
        if startup_output is not None:
            # The real owner is now admitted. Claim only an absent public
            # directory and bind the established checkpoint lifecycle to it.
            output.mkdir(parents=True, exist_ok=False)
            checkpoint_manager = CheckpointManager(config, logger, device_manager.device)
            metrics_path = output / "training_metrics.json"
            publish_metrics()
        diagnostic_mlp_layer = os.environ.get(
            "TT_FINETUNE_DIAGNOSTIC_MLP_LAYER"
        )
        diagnostic_mlp_dump = os.environ.get(
            "TT_FINETUNE_DIAGNOSTIC_MLP_DUMP"
        )
        if diagnostic_mlp_layer is not None and diagnostic_mlp_dump:
            suffix = f".layers.{int(diagnostic_mlp_layer)}.mlp"
            matches = [
                (name, module)
                for name, module in uncompiled_model.named_modules()
                if name.endswith(suffix)
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    "diagnostic MLP hook expected one module ending in "
                    f"{suffix}, found {[name for name, _ in matches]}"
                )
            diagnostic_name, diagnostic_module = matches[0]
            diagnostic_children = {}
            diagnostic_child_inputs = {}
            diagnostic_rank_checkpoints = {}
            diagnostic_child_gradients = {}
            diagnostic_child_input_gradients = {}
            diagnostic_payload = {}

            def write_diagnostic_payload():
                dump = Path(diagnostic_mlp_dump)
                dump.parent.mkdir(parents=True, exist_ok=True)
                payload = dict(diagnostic_payload)
                payload["child_gradients"] = dict(
                    diagnostic_child_gradients
                )
                payload["child_inputs"] = dict(diagnostic_child_inputs)
                payload["rank_checkpoints"] = dict(
                    diagnostic_rank_checkpoints
                )
                payload["child_input_gradients"] = dict(
                    diagnostic_child_input_gradients
                )
                torch.save(payload, dump)

            def capture_child(role):
                def hook(_child, _inputs, child_output):
                    diagnostic_child_inputs[role] = (
                        _inputs[0].detach().cpu().clone()
                    )
                    diagnostic_children[role] = child_output

                    def capture_child_input_gradient(gradient):
                        diagnostic_child_input_gradients[role] = (
                            gradient.detach().cpu().clone()
                        )
                        write_diagnostic_payload()
                        return gradient

                    _inputs[0].register_hook(capture_child_input_gradient)

                    def capture_child_gradient(gradient):
                        diagnostic_child_gradients[role] = (
                            gradient.detach().cpu().clone()
                        )
                        write_diagnostic_payload()
                        return gradient

                    child_output.register_hook(capture_child_gradient)

                return hook

            for role in ("gate_proj", "up_proj", "down_proj"):
                child = getattr(diagnostic_module, role, None)
                if child is not None:
                    child.register_forward_hook(capture_child(role))
                    active_adapter = getattr(child, "active_adapter", None)
                    if isinstance(active_adapter, (list, tuple)):
                        active_adapter = (
                            active_adapter[0] if active_adapter else None
                        )
                    lora_a = getattr(child, "lora_A", None)
                    if lora_a is not None and active_adapter in lora_a:
                        def capture_rank(rank_role):
                            def hook(_module, _inputs, rank_output):
                                diagnostic_rank_checkpoints[rank_role] = (
                                    rank_output.detach().cpu().clone()
                                )
                            return hook

                        lora_a[active_adapter].register_forward_hook(
                            capture_rank(role)
                        )

            def capture_mlp(_module, inputs, output):
                captured_input = inputs[0]

                def capture_gradient(output_gradient):
                    import torch_xla

                    torch_xla.sync(wait=True)
                    diagnostic_payload.update({
                        "module": diagnostic_name,
                        "input": captured_input.detach().cpu().clone(),
                        "output": output.detach().cpu().clone(),
                        "output_gradient": (
                            output_gradient.detach().cpu().clone()
                        ),
                        "children": {
                            role: value.detach().cpu().clone()
                            for role, value in diagnostic_children.items()
                        },
                        "state": {
                            name: value.detach().cpu().clone()
                            for name, value in _module.state_dict().items()
                        },
                    })
                    write_diagnostic_payload()
                    return output_gradient

                output.register_hook(capture_gradient)

            diagnostic_module.register_forward_hook(capture_mlp)
        native_lora_report = getattr(
            uncompiled_model,
            "_tt_native_lora_install_report",
            None,
        )
        native_grouped_mlp_report = getattr(
            uncompiled_model,
            "_tt_native_grouped_mlp_install_report",
            None,
        )
        resident_attention_report = getattr(
            uncompiled_model,
            "_tt_resident_attention_install_report",
            None,
        )
        native_composed_attention_report = getattr(
            uncompiled_model,
            "_tt_native_composed_attention_install_report",
            None,
        )
        architecture_report = getattr(
            uncompiled_model,
            "_tt_architecture_report",
            None,
        )
        initial_adapter_report = getattr(
            uncompiled_model,
            "_tt_initial_adapter_report",
            None,
        )
        sparse_adapter_report = getattr(
            uncompiled_model,
            "_tt_sparse_adapter_report",
            None,
        )
        metrics["initial_adapter"] = initial_adapter_report
        metrics["host_base_loading"] = getattr(
            uncompiled_model, "_tt_host_base_loading", None
        )
        metrics["hf_import_compatibility"] = getattr(
            uncompiled_model, "_tt_hf_import_compatibility", None
        )
        metrics["pretrained_checkpoint_loading"] = getattr(
            uncompiled_model, "_tt_pretrained_loading", None
        )
        metrics["legacy_training_call_compatibility"] = getattr(
            uncompiled_model, "_tt_legacy_training_compatibility", None
        )
        metrics["host_frozen_base_storage"] = getattr(
            uncompiled_model, "_tt_host_frozen_base_storage", None
        )
        metrics["sparse_adapter_reload"] = (
            sparse_adapter_report.to_dict()
            if sparse_adapter_report is not None else None
        )
        metrics["architecture"] = (
            architecture_report.to_dict()
            if architecture_report is not None else None
        )
        metrics["memory_accounting"] = _logical_memory_accounting(
            uncompiled_model,
            config,
            architecture_report,
        )
        resident_admission = getattr(
            uncompiled_model,
            "_tt_public_resident_admission",
            None,
        )
        metrics["resident_admission"] = (
            resident_admission.to_dict()
            if resident_admission is not None else None
        )
        if resident_admission is not None and resident_admission.admitted:
            # The ordinary model intentionally remains on the host.  The
            # resident worker packs it once, keeps the physical state
            # authoritative across steps, and refreshes logical PEFT tensors
            # only at checkpoint/export boundaries.
            return _run_public_resident_training(
                torch=torch,
                config=config,
                model=uncompiled_model,
                architecture_report=architecture_report,
                device_manager=device_manager,
                checkpoint_manager=checkpoint_manager,
                logger=logger,
                metrics=metrics,
                publish_metrics=publish_metrics,
                record_stage=record_stage,
                get_dataset=get_dataset,
                collate_fn_for_causal_lm=collate_fn_for_causal_lm,
                stop_after=stop_after,
                profile_phases=profile_phases,
                profile_warmup_steps=profile_warmup_steps,
                loss_read_interval=loss_read_interval,
                audit_device_inputs=audit_device_inputs,
                audit_training_state=audit_training_state,
                compile_sequence_buckets=compile_sequence_buckets,
                compile_bucket_repeats=compile_bucket_repeats,
            )
        # The architecture report's executor_backend is the admitted public
        # plan, after all training-semantic checks.  Record that boundary for
        # the safe path too: users must never have to infer whether a resident
        # candidate was silently replaced by ordinary autograd.
        admitted_backend = (
            architecture_report.executor_backend
            if architecture_report is not None
            else "safe_torch_xla_autograd"
        )
        if admitted_backend != "safe_torch_xla_autograd":
            raise RuntimeError(
                "public execution plan is neither admitted resident nor the "
                f"safe executor: {admitted_backend}"
            )
        fallback_reason = (
            architecture_report.executor_fallback_reason
            if architecture_report is not None else
            "explicit generic adapter/runtime selection"
        )
        execution_model_state = getattr(
            uncompiled_model, "_tt_execution_model_state", None
        )
        if execution_model_state == "native_owner_lazy_xla":
            metrics["execution"] = {
                "selected_plan": "native_owner_lazy_xla_experimental",
                # This label is deliberately not NATIVE_ACCEPTED: projections
                # and attention are native owners, while decoder glue, loss
                # and the optimizer remain separate XLA programs.
                "actual_executor": "hybrid_native_owner_graph",
                "fallback": None,
                "resident_candidate": None,
                "persistent_physical_state": False,
                "logical_parameter_refresh_per_step": True,
            }
        else:
            metrics["execution"] = {
                "selected_plan": "safe_torch_xla_autograd",
                "actual_executor": "safe_torch_xla_autograd",
                "fallback": fallback_reason,
                "resident_candidate": (
                    architecture_report.plan.selected_stack_backend
                    if architecture_report is not None else None
                ),
                "persistent_physical_state": False,
                "logical_parameter_refresh_per_step": True,
            }
        (
            optimizer_tile_packed,
            optimizer_tile_packed_selected_automatically,
        ) = _automatic_tile_packed_optimizer(
            architecture_report,
            requested=optimizer_tile_packed_requested,
            foreach=optimizer_foreach,
            use_tt=bool(config.use_tt),
        )
        lora_plus_lr_ratio = getattr(config, "lora_plus_lr_ratio", None)
        if lora_plus_lr_ratio is not None and config.use_tt:
            # Stock capturable AdamW with independently scheduled Python LR
            # groups is not numerically safe on the installed TT-XLA stack.
            # The packed optimizer owns group multipliers as device data and
            # preserves the proven finite AdamW equation.
            optimizer_tile_packed = True
            optimizer_tile_packed_selected_automatically = True
        metrics["optimizer_tile_packed"] = optimizer_tile_packed
        metrics["optimizer_tile_packed_selected_automatically"] = (
            optimizer_tile_packed_selected_automatically
        )
        metrics["native_lora"] = (
            {
                "backend": native_lora_report.backend,
                "installed_count": native_lora_report.installed_count,
                "installed_paths": list(
                    native_lora_report.installed_paths
                ),
                "skipped": native_lora_report.skipped,
            }
            if native_lora_report is not None
            else {
                "backend": "generic",
                "installed_count": 0,
                "installed_paths": [],
                "skipped": {},
            }
        )
        metrics["native_grouped_mlp"] = (
            {
                "backend": native_grouped_mlp_report.backend,
                "installed_count": native_grouped_mlp_report.installed_count,
                "installed_paths": list(
                    native_grouped_mlp_report.installed_paths
                ),
                "skipped": native_grouped_mlp_report.skipped,
            }
            if native_grouped_mlp_report is not None
            else {
                "backend": "generic",
                "installed_count": 0,
                "installed_paths": [],
                "skipped": {},
            }
        )
        metrics["resident_attention"] = (
            {
                "installed_count": resident_attention_report.installed_count,
                "installed_paths": list(
                    resident_attention_report.installed_paths
                ),
                "skipped": resident_attention_report.skipped,
                "fallbacks": resident_attention_report.fallbacks,
            }
            if resident_attention_report is not None
            else {
                "installed_count": 0,
                "installed_paths": [],
                "skipped": {},
                "fallbacks": {},
            }
        )
        metrics["native_composed_attention"] = (
            {
                "installed_count": (
                    native_composed_attention_report.installed_count
                ),
                "installed_paths": list(
                    native_composed_attention_report.installed_paths
                ),
                "skipped": native_composed_attention_report.skipped,
                "dynamic_physical_sequence": True,
            }
            if native_composed_attention_report is not None
            else {
                "installed_count": 0,
                "installed_paths": [],
                "skipped": {},
                "dynamic_physical_sequence": False,
            }
        )
        effective_split_after_forward = split_after_forward
        estimated_logits_bytes = None
        if auto_split_after_forward:
            (
                effective_split_after_forward,
                estimated_logits_bytes,
            ) = _automatic_forward_split(
                batch_size=config.batch_size,
                max_length=config.max_length,
                vocab_size=model.config.vocab_size,
                element_size=torch.empty(
                    (),
                    dtype=config.torch_dtype(),
                ).element_size(),
            )
            if not effective_split_after_forward:
                logger.info(
                    "Automatic post-forward boundary disabled: estimated "
                    f"logits buffer {estimated_logits_bytes:,} bytes exceeds "
                    f"{AUTO_FORWARD_SPLIT_MAX_LOGITS_BYTES:,}-byte limit"
                )
        metrics.update(
            {
                "split_after_forward": effective_split_after_forward,
                "estimated_logits_bytes": estimated_logits_bytes,
                "auto_forward_split_max_logits_bytes": (
                    AUTO_FORWARD_SPLIT_MAX_LOGITS_BYTES
                    if auto_split_after_forward
                    else None
                ),
            }
        )
        publish_metrics()
        model_parameters = sum(
            parameter.numel() for parameter in model.parameters()
        )
        trainable_parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        named_trainable = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        trainable = [parameter for _, parameter in named_trainable]
        resume_payload = None
        if config.resume_from_checkpoint:
            resume_payload = checkpoint_manager.read_selected_checkpoint()
            if resume_payload is None:
                raise FileNotFoundError(
                    "resume was requested but no matching checkpoint exists"
                )
            # Restore logical model parameters before TilePackedAdamW aliases
            # them into packed buffers. Loading into an already-aliased rank
            # slice asks TTNN to pad a view whose MeshBuffer only owns the
            # slice, which fails runtime admission.
            checkpoint_manager.restore_model_payload(resume_payload, model)
            if config.use_tt:
                import torch_xla

                torch_xla.sync(wait=True)
        use_host_master_optimizer = (
            config.use_tt
            and config.training_model_type == "token_rows_output_tied"
        )
        host_master_parameters = None
        optimizer_parameters = trainable
        if lora_plus_lr_ratio is not None:
            optimizer_parameters, metrics["lora_plus"] = (
                _lora_plus_parameter_groups(
                    named_trainable,
                    base_lr=config.learning_rate,
                    ratio=lora_plus_lr_ratio,
                )
            )
        else:
            metrics["lora_plus"] = {"enabled": False}
        if use_host_master_optimizer:
            host_master_parameters = [
                torch.nn.Parameter(
                    parameter.detach().cpu().float(),
                    requires_grad=True,
                )
                for parameter in trainable
            ]
            optimizer_parameters = host_master_parameters
        model_parameter_names = [
            name for name, _ in model.named_parameters()
        ]
        optimizer_kwargs = {
            "capturable": (
                config.use_tt
                and not use_host_master_optimizer
                and not optimizer_foreach
            ),
            "foreach": optimizer_foreach,
            "lr": config.learning_rate,
            "betas": (config.adam_beta1, config.adam_beta2),
            "eps": config.adam_epsilon,
            "weight_decay": config.weight_decay,
        }
        if optimizer_tile_packed:
            if use_host_master_optimizer:
                raise ValueError(
                    "Tile-packed AdamW does not support host-master parameters"
                )
            from .optim import TilePackedAdamW

            optimizer = TilePackedAdamW(
                optimizer_parameters,
                max_pack_bytes=optimizer_pack_bytes,
                packing_strategy=optimizer_packing_strategy,
                profile_phases=profile_phases,
                split_phases=split_optimizer_phases,
                **optimizer_kwargs,
            )
            metrics["optimizer_packing"] = {
                "strategy": optimizer.packing_strategy,
                "logical_elements": optimizer.logical_elements,
                "padded_elements": optimizer.padded_elements,
                "tile_occupancy": (
                    optimizer.logical_elements / optimizer.padded_elements
                ),
                "original_tensor_count": len(optimizer.model_parameters),
                "packed_tensor_count": len(optimizer.packed_parameters),
                "shared_view_parameter_count": len(
                    optimizer.shared_view_indices
                ),
                "copyback_parameter_count": (
                    len(optimizer.model_parameters)
                    - len(optimizer.shared_view_indices)
                ),
                "max_pack_bytes": optimizer.max_pack_bytes,
            }
            parameter_bytes = sum(
                value.numel() * value.element_size()
                for value in optimizer.packed_parameters
            )
            metrics["memory_accounting"]["packed_optimizer"] = {
                "packed_parameter_bytes": parameter_bytes,
                "packed_gradient_bytes": parameter_bytes,
                "packed_moment_bytes": parameter_bytes * 2,
                "logical_elements": optimizer.logical_elements,
                "padded_elements": optimizer.padded_elements,
                "shares_model_parameter_storage_count": len(
                    optimizer.shared_view_indices
                ),
                "copyback_parameter_count": (
                    len(optimizer.model_parameters)
                    - len(optimizer.shared_view_indices)
                ),
            }
        else:
            # PyTorch explicitly rejects XLA from the capturable foreach
            # allow-list. The foreach experiment therefore keeps its scalar
            # step counters on the host while tensor updates stay on device.
            optimizer = torch.optim.AdamW(
                optimizer_parameters,
                **optimizer_kwargs,
            )

        resumed = {}
        if resume_payload is not None:
            checkpoint_manager.restore_optimizer_payload(
                resume_payload, optimizer
            )
            resumed = checkpoint_manager.checkpoint_metadata(resume_payload)
        resumed_step = int(resumed.get("step", 0))
        resumed_epoch = int(resumed.get("epoch", 0))
        resumed_trainer_state = resumed.get("metrics", {}).get(
            "trainer_state", {}
        )
        resumed_micro_step = int(resumed_trainer_state.get("micro_step", 0))
        resumed_batch_in_epoch = int(
            resumed_trainer_state.get("batch_in_epoch", 0)
        )
        if audit_training_state:
            metrics["initial_training_state"] = {
                "trainable": _tensor_digest(
                    torch,
                    [
                        (name, parameter)
                        for name, parameter in model.named_parameters()
                        if parameter.requires_grad
                    ],
                ),
                "optimizer_state_entries": len(optimizer.state),
                "resumed_step": resumed_step,
                "resumed_epoch": resumed_epoch,
                "resumed_micro_step": resumed_micro_step,
                "resumed_batch_in_epoch": resumed_batch_in_epoch,
            }

        record_stage("optimizer_setup", "completed")
        record_stage("dataset_preparation", "started")
        dataset = get_dataset(
            config=config,
            split="train",
            collate_fn=collate_fn_for_causal_lm,
        )
        data_pipeline_report = (
            dataset.pipeline_report(epoch=resumed_epoch)
            if hasattr(dataset, "pipeline_report")
            else None
        )
        saved_data_pipeline = resumed_trainer_state.get("data_pipeline", {})
        if (
            saved_data_pipeline
            and data_pipeline_report is not None
            and saved_data_pipeline.get("contract_hash")
            != data_pipeline_report.get("contract_hash")
        ):
            raise ValueError(
                "resume dataset contract differs from the checkpoint: "
                f"saved={saved_data_pipeline.get('contract_hash')} "
                f"current={data_pipeline_report.get('contract_hash')}. "
                "Use the same tokenization, packing, bucketing, seed, and "
                "source data for exact continuation."
            )
        if data_pipeline_report is not None:
            metrics["data_pipeline"] = data_pipeline_report
        if compile_sequence_buckets is not None:
            if not hasattr(dataset, "get_compile_warmup_dataloader"):
                raise ValueError(
                    "the selected dataset does not support deterministic "
                    "sequence-bucket compile warmup"
                )
            dataloader = dataset.get_compile_warmup_dataloader(
                compile_sequence_buckets,
                repeats=compile_bucket_repeats,
                epoch=resumed_epoch,
            )
            metrics["compile_warmup_schedule"] = dict(
                dataset.compile_warmup_schedule
            )
            dataloader_factory = lambda _epoch: dataloader
        else:
            dataloader = dataset.get_dataloader()
            dataloader_factory = (
                dataset.get_dataloader_for_epoch
                if hasattr(dataset, "get_dataloader_for_epoch")
                else lambda _epoch: dataloader
            )
        optimizer_steps_per_epoch = math.ceil(
            len(dataloader) / config.gradient_accumulation_steps
        )
        planned_steps = planned_optimizer_steps(
            num_epochs=config.num_epochs, accumulation=config.gradient_accumulation_steps,
            max_steps=config.max_steps, batches_per_epoch=len(dataloader),
            epoch_batch_count=(getattr(dataset, "batch_count_for_epoch", None)
                               if compile_sequence_buckets is None else None),
        )
        record_stage("dataset_preparation", "completed")
        record_stage("training_schedule_setup", "started")
        use_preloaded_learning_rates = (
            config.use_tt
            and optimizer_tile_packed
            and (
                config.lr_scheduler_type != "constant"
                or config.warmup_steps > 0
                or config.warmup_ratio > 0
            )
        )
        if use_preloaded_learning_rates:
            scheduler_values, warmup_steps = _scheduler_values(
                config,
                planned_steps,
            )
            device_schedule_buffer = torch.full(
                (32, 32),
                scheduler_values[resumed_step],
                dtype=torch.float32,
                device=trainable[0].device,
            )
            # Materialize one stable LR input tile.  TilePackedAdamW copies
            # the current host schedule value into this same buffer before
            # each update, so compile setup and device memory stay O(1) in
            # the number of training steps.
            import torch_xla

            torch_xla.sync(wait=True)
            optimizer.configure_learning_rate_schedule(
                [device_schedule_buffer],
                host_values=scheduler_values,
                initial_step=resumed_step,
            )
            scheduler = None
            metrics["optimizer_learning_rate_schedule"] = {
                "mode": "single_mutable_device_tile",
                "update_count": len(scheduler_values) - 1,
                "avoids_value_specialized_adamw_graphs": True,
                "device_buffer_count": 1,
            }
        else:
            scheduler, warmup_steps = _scheduler(
                config,
                optimizer,
                planned_steps,
            )
            if scheduler is not None and resumed_step:
                scheduler.last_epoch = resumed_step

        operations = TorchXlaTrainingOps(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device_manager=device_manager,
            ignored_index=config.ignored_index,
            tt_clip_mode=(
                "host"
                if (
                    config.use_tt
                    and config.training_model_type.startswith("token_rows")
                )
                else "packed_exact_norm"
                if packed_gradient_clip
                else "native"
            ),
            audit_device_inputs=audit_device_inputs,
            backward_loss_scale=backward_loss_scale,
            right_padding_safe_attention=bool(config.use_tt),
            host_master_parameters=host_master_parameters,
            profile_phases=profile_phases,
            profile_ir_dir=(
                output / "profile_ir" if capture_profile_ir else None
            ),
            ttnn_forward_graph_path=(
                output / "profile_ir" / "forward.ttnn_graph.json"
                if capture_ttnn_forward_graph
                else None
            ),
            ttnn_forward_graph_capture_after=profile_warmup_steps,
            split_clip_optimizer=split_clip_optimizer,
            split_after_forward=effective_split_after_forward,
            split_after_loss=split_after_loss,
            audit_gradients=audit_training_state,
            training_dropout=(
                DropoutMaskController(
                    uncompiled_model,
                    config.seed + 0xD09,
                    initial_micro_step=resumed_micro_step,
                )
                if config.use_tt and getattr(
                    uncompiled_model, "_tt_dropout_install_report", None
                ) is not None
                else None
            ),
        )
        eval_dataloader = None
        if config.do_eval:
            eval_dataset = get_dataset(
                config=config,
                split="validation",
                collate_fn=collate_fn_for_causal_lm,
            )
            eval_dataloader = eval_dataset.get_dataloader()
        evaluation = EvaluationController.from_config(
            config, has_eval_dataset=eval_dataloader is not None,
            evaluate=lambda: _validate(
                model, eval_dataloader, operations,
                max_batches=config.max_eval_batches, return_result=True,
            ),
        )
        validation_history = evaluation.history
        metrics["evaluation_events"] = evaluation.events
        metrics["training_schedule"] = {
            "epochs": config.num_epochs,
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
            "microbatches_per_epoch": len(dataloader),
            "planned_optimizer_steps": planned_steps,
            "max_steps_overrides_epochs": config.max_steps is not None,
            "drop_last": config.dataloader_drop_last,
        }
        initial_eval = evaluation.start(
            resumed_step, resumed_epoch + resumed_batch_in_epoch / max(1, len(dataloader))
        )
        if initial_eval:
            metrics["initial_validation_loss"] = initial_eval["loss"]
            logger.info(format_evaluation_progress(initial_eval))
            publish_metrics()
        gradient_norm_history = []
        batch_identity_history = []
        running_step_losses = []
        running_step_seconds = []
        running_step_learning_rates = []
        checkpoint_events = []
        compile_stage_completed = False
        expected_compile_buckets = set(
            int(value)
            for value in (
                (data_pipeline_report or {}).get("bucketing", {})
                .get("boundaries", [config.max_length])
            )
        )
        observed_compile_buckets: set[int] = set()

        def trainer_checkpoint_state(_state, *, batch_in_epoch=None):
            value = {
                "micro_step": _state.micro_step,
                "batch_in_epoch": (
                    _state.batch_in_epoch
                    if batch_in_epoch is None
                    else batch_in_epoch
                ),
            }
            if data_pipeline_report is not None:
                value["data_pipeline"] = {
                    "algorithm": data_pipeline_report["algorithm"],
                    "contract_hash": data_pipeline_report["contract_hash"],
                    "epoch": _state.epoch,
                    "batch_offset": value["batch_in_epoch"],
                    "shuffle_seed": config.seed,
                    "prefetch_state": "deterministically_reconstructed",
                }
            return value

        def on_step(record, _state):
            nonlocal compile_stage_completed
            observed_compile_buckets.update(record.sequence_lengths)
            if not compile_stage_completed:
                # The startup compile boundary is the first complete training
                # step. Rare later sequence shapes are independent first-use
                # bucket events, not evidence that all intervening training
                # was still "compiling".
                record_stage("device_compile_and_first_step", "completed")
                record_stage("steady_training", "started")
                compile_stage_completed = True
            running_step_losses.append(record.loss)
            running_step_seconds.append(record.seconds)
            running_step_learning_rates.append(record.learning_rate)
            save_for_step = checkpoint_manager.should_save_checkpoint(
                record.step
            )
            current_epoch_batches = (
                len(dataset.epoch_plan(_state.epoch).batches)
                if hasattr(dataset, "epoch_plan")
                else len(dataloader)
            )
            save_for_epoch = (
                _state.batch_in_epoch >= current_epoch_batches
                and checkpoint_manager.should_save_checkpoint(
                    record.step,
                    _state.epoch + 1,
                )
            )
            if save_for_step or save_for_epoch:
                checkpoint_at_epoch_boundary = (
                    _state.batch_in_epoch >= current_epoch_batches
                )
                checkpoint_path = checkpoint_manager.save_checkpoint(
                    model,
                    record.step,
                    (
                        _state.epoch + 1
                        if checkpoint_at_epoch_boundary
                        else _state.epoch
                    ),
                    optimizer,
                    metrics={"trainer_state": trainer_checkpoint_state(
                        _state,
                        batch_in_epoch=(
                            0
                            if checkpoint_at_epoch_boundary
                            else _state.batch_in_epoch
                        ),
                    )},
                )
                checkpoint_events.append({
                    "step": record.step,
                    "path": checkpoint_path,
                })
            if operations.last_host_batch_signature is not None:
                batch_identity_history.append(
                    {
                        "step": record.step,
                        "host": operations.last_host_batch_signature,
                        "device": operations.last_device_batch_signature,
                    }
                )
            if operations.last_gradient_norm is not None:
                gradient_norm_history.append(
                    {
                        "step": record.step,
                        "pre_clip_l2_norm": (
                            operations.last_gradient_norm
                        ),
                        "clip_coefficient": (
                            operations.last_clip_coefficient
                        ),
                        "applied_scaled_gradient_multiplier": (
                            operations.last_gradient_multiplier
                        ),
                        "tensors": operations.last_gradient_diagnostics,
                    }
                )
            eval_event = evaluation.after_step(record, _state)
            progress = training_progress(record, _state, total_steps=planned_steps,
                                         total_epochs=config.num_epochs if config.max_steps is None else None, evaluation=eval_event)
            metrics["training_progress"] = progress
            if (record.step == 1 or record.step % config.steps_freq == 0
                    or record.step == planned_steps or eval_event):
                logger.info(format_training_progress(**progress))
            if (
                record.step == 1
                or record.step % config.steps_freq == 0
                or record.step == planned_steps
                or save_for_step
                or save_for_epoch
                or eval_event
            ):
                metrics.update(
                    {
                        "global_steps": record.step,
                        "step_losses": running_step_losses,
                        "step_learning_rates": running_step_learning_rates,
                        "step_e2e_seconds": running_step_seconds,
                        "step_tokens_per_second": [
                            (
                                config.batch_size
                                * config.max_length
                                * config.gradient_accumulation_steps
                                / seconds
                            )
                            for seconds in running_step_seconds
                        ],
                        "checkpoint_events": checkpoint_events,
                        "validation_history": validation_history,
                        "batch_identity_history": batch_identity_history,
                        "gradient_clipping": {
                            "max_grad_norm": config.max_grad_norm,
                            "implementation": operations.tt_clip_mode,
                            "history": gradient_norm_history,
                        },
                    }
                )
                publish_metrics()

        loop = TrainingLoop(
            LoopConfig(
                num_epochs=config.num_epochs,
                gradient_accumulation_steps=(
                    config.gradient_accumulation_steps
                ),
                max_steps=(
                    stop_after
                    if stop_after is not None
                    else config.max_steps
                ),
                max_grad_norm=config.max_grad_norm,
                fuse_backward_optimizer=fuse_step,
                loss_read_interval=loss_read_interval,
            ),
            operations,
            on_step=on_step,
        )
        record_stage("training_schedule_setup", "completed")
        record_stage("device_compile_and_first_step", "started")
        state, records = loop.run(
            dataloader_factory,
            state=LoopState(
                epoch=resumed_epoch,
                optimizer_step=resumed_step,
                micro_step=resumed_micro_step,
                batch_in_epoch=resumed_batch_in_epoch,
            ),
        )
        if not compile_stage_completed:
            record_stage("device_compile_and_first_step", "completed")
            record_stage("steady_training", "started")
            compile_stage_completed = True
        if compile_stage_completed:
            record_stage("steady_training", "completed")
        record_stage("checkpoint_and_export", "started")
        eval_count = len(evaluation.events)
        final_eval = evaluation.finish(
            state.optimizer_step,
            epoch_progress(records[-1]) if records else float(state.epoch),
            records[-1].loss if records else None,
        )
        if final_eval:
            metrics["final_validation_loss"] = final_eval["loss"]
            if len(evaluation.events) > eval_count:
                logger.info(format_evaluation_progress(final_eval))
        final_resume_epoch = state.epoch
        checkpoint = checkpoint_manager.save_checkpoint(
            model,
            state.optimizer_step,
            final_resume_epoch,
            optimizer,
            metrics={"trainer_state": trainer_checkpoint_state(state)},
            checkpoint_name="final_model.pth",
        )
        if audit_training_state:
            checkpoint_payload = torch.load(checkpoint, map_location="cpu")
            model_state = checkpoint_payload.get("model_state_dict", {})
            optimizer_state = checkpoint_payload.get(
                "optimizer_state_dict", {}
            ).get("state", {})
            optimizer_tensors = []
            for index, values in optimizer_state.items():
                for name, value in values.items():
                    if torch.is_tensor(value):
                        optimizer_tensors.append(
                            (f"{index}.{name}", value)
                        )
            logical_optimizer_tensors = (
                optimizer.logical_state_tensors_from_state_dict(
                    checkpoint_payload.get("optimizer_state_dict", {})
                )
                if optimizer_tile_packed
                else optimizer_tensors
            )
            metrics["final_training_state"] = {
                "trainable": _tensor_digest(
                    torch, list(model_state.items())
                ),
                "trainable_finiteness": _tensor_finiteness(
                    torch, list(model_state.items())
                ),
                "optimizer": _tensor_digest(torch, optimizer_tensors),
                "optimizer_logical": _tensor_digest(
                    torch, logical_optimizer_tensors
                ),
                "optimizer_finiteness": _tensor_finiteness(
                    torch, optimizer_tensors
                ),
                "optimizer_logical_finiteness": _tensor_finiteness(
                    torch, logical_optimizer_tensors
                ),
                "checkpoint_sha256": hashlib.sha256(
                    Path(checkpoint).read_bytes()
                ).hexdigest(),
            }
            if not metrics["final_training_state"][
                "trainable_finiteness"
            ]["finite"]:
                raise FloatingPointError(
                    "non-finite trainable parameters detected in the final "
                    "checkpoint: "
                    + ", ".join(
                        metrics["final_training_state"][
                            "trainable_finiteness"
                        ]["nonfinite_tensor_names"][:8]
                    )
                )
            if not metrics["final_training_state"][
                "optimizer_finiteness"
            ]["finite"]:
                raise FloatingPointError(
                    "non-finite optimizer state detected in the final checkpoint"
                )
            if not metrics["final_training_state"][
                "optimizer_logical_finiteness"
            ]["finite"]:
                raise FloatingPointError(
                    "non-finite logical optimizer state detected in the final "
                    "checkpoint"
                )
        token_row_coupling = None
        if config.training_model_type == "token_rows_output_tied":
            token_row_coupling = _tie_output_delta_into_input_checkpoint(
                torch,
                checkpoint,
                model_parameter_names,
            )
        phase_seconds = {
            name: list(values)
            for name, values in operations.phase_seconds.items()
        }
        if optimizer_tile_packed:
            phase_seconds.update(
                {
                    name: list(values)
                    for name, values in optimizer.phase_seconds.items()
                }
            )
        phase_summaries = {
            name: _timing_summary(
                values,
                # zero_grad is also called at epoch boundaries, so it is a
                # call-level diagnostic rather than a one-sample-per-step
                # phase.
                warmup_count=(
                    0 if name == "zero_grad" else profile_warmup_steps
                ),
            )
            for name, values in phase_seconds.items()
        }
        step_e2e_seconds = [record.seconds for record in records]
        step_e2e_summary = _timing_summary(
            step_e2e_seconds,
            warmup_count=profile_warmup_steps,
        )
        first_use_indices = []
        seen_sequence_lengths: set[int] = set()
        for index, record in enumerate(records):
            new_lengths = set(record.sequence_lengths) - seen_sequence_lengths
            if new_lengths:
                first_use_indices.append((index, tuple(sorted(new_lengths))))
                seen_sequence_lengths.update(new_lengths)
        first_use_index_set = {index for index, _ in first_use_indices}
        steady_samples = [
            record.seconds
            for index, record in enumerate(records)
            if index not in first_use_index_set
        ]
        steady_measurement_indices = _steady_measurement_indices(
            len(records),
            warmup_count=profile_warmup_steps,
            first_use_indices=first_use_index_set,
        )
        steady_measurement_samples = [
            records[index].seconds for index in steady_measurement_indices
        ]
        steady_step_e2e_summary = _timing_summary(
            steady_measurement_samples,
            warmup_count=0,
        )
        steady_reference = (
            statistics.median(steady_samples)
            if steady_samples else None
        )
        estimated_compile_seconds = (
            sum(
                max(0.0, records[index].seconds - steady_reference)
                for index, _ in first_use_indices
            )
            if first_use_indices and steady_reference is not None else None
        )
        bucket_first_use = [
            {
                "step": records[index].step,
                "sequence_lengths": list(lengths),
                "seconds": records[index].seconds,
                "estimated_compile_seconds": (
                    max(0.0, records[index].seconds - steady_reference)
                    if steady_reference is not None else None
                ),
            }
            for index, lengths in first_use_indices
        ]
        peft_execution_paths: dict[str, int] = {}
        moe_execution_paths: dict[str, int] = {}
        moe_owner_runtime: list[dict[str, Any]] = []
        for module in uncompiled_model.modules():
            path = getattr(module, "last_execution_path", None)
            if isinstance(path, str):
                peft_execution_paths[path] = peft_execution_paths.get(path, 0) + 1
            moe_path = getattr(module, "last_execution_schedule", None)
            if isinstance(moe_path, str):
                moe_execution_paths[moe_path] = (
                    moe_execution_paths.get(moe_path, 0) + 1
                )
                selected_count = getattr(
                    module, "last_selected_assignment_count", None
                )
                packed_count = getattr(
                    module, "last_packed_slot_count", None
                )
                expert_count = getattr(module, "expert_count", None)
                top_k = getattr(module, "top_k", None)
                moe_owner_runtime.append({
                    "schedule": moe_path,
                    "expert_count": expert_count,
                    "top_k": top_k,
                    "selected_assignment_count": selected_count,
                    "physical_packed_slot_count": packed_count,
                    "ideal_selected_expert_fraction": (
                        float(top_k) / float(expert_count)
                        if isinstance(top_k, int)
                        and isinstance(expert_count, int)
                        and expert_count > 0 else None
                    ),
                })
        moe_numerical_contract = (
            "deterministic_no_drop_selected_block_bf16_fp32_validated_v2"
            if moe_execution_paths.get("dynamic_selected_block_batched", 0) > 0
            else "deterministic_no_drop_sparse_matmul_installed_default_v1"
            if moe_execution_paths.get("dynamic_native_expert_bucketed", 0) > 0
            else "safe_bf16_reference"
        )
        metrics.update(
            {
                "status": (
                    "completed"
                    if state.optimizer_step >= planned_steps
                    else "interrupted"
                ),
                "model_parameters": model_parameters,
                "trainable_parameters": trainable_parameters,
                "planned_optimizer_steps": planned_steps,
                "warmup_steps": warmup_steps,
                "global_steps": state.optimizer_step,
                "epochs_completed": state.epoch,
                "step_losses": [record.loss for record in records],
                "step_learning_rates": [
                    record.learning_rate for record in records
                ],
                "step_e2e_seconds": step_e2e_seconds,
                "step_tokens_per_second": [
                    record.useful_tokens / record.seconds
                    for record in records
                ],
                "step_useful_tokens": [
                    record.useful_tokens for record in records
                ],
                "step_padded_tokens": [
                    record.padded_tokens for record in records
                ],
                "step_sequence_lengths": [
                    list(record.sequence_lengths) for record in records
                ],
                "step_data_wait_seconds": [
                    record.data_wait_seconds for record in records
                ],
                "checkpoint_events": checkpoint_events,
                "validation_history": validation_history,
                "batch_identity_history": batch_identity_history,
                "unique_host_batches": len(
                    {
                        item["host"]
                        for item in batch_identity_history
                    }
                ),
                "gradient_clipping": {
                    "max_grad_norm": config.max_grad_norm,
                    "implementation": operations.tt_clip_mode,
                    "history": gradient_norm_history,
                },
                "gradient_audit": operations.gradient_audit,
                "safe_evolving_audit": operations.evolving_audit,
                "exported_output_abi": getattr(model, "_tt_exported_output_abi_report", None),
                "rotary_compiler_lowering": getattr(model, "_tt_rotary_compiler_lowering_report", None),
                "peft_execution_paths": peft_execution_paths,
                "moe_execution_paths": moe_execution_paths,
                "moe_execution_contract": {
                    "owners": moe_owner_runtime,
                    "host_token_routing_loop": (
                        False if moe_execution_paths else None
                    ),
                    "evaluates_all_experts": (
                        False if moe_execution_paths else None
                    ),
                    "capacity_semantics": (
                        "exact_no_drop_per_expert_token_bound"
                        if sum(
                            moe_execution_paths.get(name, 0)
                            for name in (
                                "dynamic_selected_block_batched",
                                "dynamic_native_expert_bucketed",
                            )
                        ) > 0 else None
                    ),
                    "routing_location": "device",
                    "expert_block_rows": (
                        32
                        if sum(
                            moe_execution_paths.get(name, 0)
                            for name in (
                                "dynamic_selected_block_batched",
                                "dynamic_native_expert_bucketed",
                            )
                        ) > 0 else None
                    ),
                },
                "moe_numerical_contract": moe_numerical_contract,
                "ttnn_forward_graph": {
                    "requested": capture_ttnn_forward_graph,
                    "captured": operations.ttnn_forward_graph_captured,
                    "path": (
                        str(operations.ttnn_forward_graph_path)
                        if operations.ttnn_forward_graph_path is not None
                        else None
                    ),
                    "capture_after_warmup_steps": profile_warmup_steps,
                },
                "dropout_runtime": {
                    "contract": (
                        operations.training_dropout.contract
                        if operations.training_dropout is not None
                        else "model_has_no_training_dropout"
                    ),
                    "initial_micro_step": resumed_micro_step,
                    "calls_per_forward": (
                        len(operations.training_dropout.modules)
                        if operations.training_dropout is not None
                        else 0
                    ),
                },
                "steady_step_seconds": (
                    steady_step_e2e_summary["mean_seconds"]
                ),
                "steady_measurement_steps": [
                    records[index].step
                    for index in steady_measurement_indices
                ],
                "checkpoint": checkpoint,
                "token_row_coupling": token_row_coupling,
                "optimizer_placement": (
                    "host_fp32_master"
                    if use_host_master_optimizer
                    else "device"
                ),
                "phase_seconds": phase_seconds,
                "phase_summaries": phase_summaries,
                "step_e2e_summary": step_e2e_summary,
                "steady_step_e2e_summary": steady_step_e2e_summary,
                "compile": {
                    "cache": str(xla_cache) if xla_cache is not None else None,
                    "first_step_seconds": (
                        step_e2e_seconds[0] if step_e2e_seconds else None
                    ),
                    "estimated_compile_seconds": estimated_compile_seconds,
                    "bucket_first_use": bucket_first_use,
                    "expected_sequence_buckets": sorted(
                        expected_compile_buckets
                    ),
                    "observed_sequence_buckets": sorted(
                        seen_sequence_lengths
                    ),
                    "cross_process_executable_reuse": False,
                    "limitation": (
                        "PJRT executable deserialization is not implemented; "
                        "the cache still reuses lower-level build artifacts"
                    ),
                },
            }
        )
        _publish_data_execution_contract(
            metrics, records, context_ceiling=config.max_length
        )
        record_stage("checkpoint_and_export", "completed")
        metrics["startup_profile"]["current_stage"] = "completed"
        metrics["startup_profile"]["total_seconds"] = (
            time.perf_counter() - startup_started
        )
        publish_metrics()
        logger.info(f"Saved direct-worker metrics: {metrics_path}")
        return metrics
    except Exception as error:
        allocation_failure=device_oom_details(error)
        if allocation_failure is not None:
            metrics["device_allocation_failure"]=allocation_failure
        metrics.update(
            {
                "status": "failed",
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        )
        metrics.setdefault("startup_profile", {})["current_stage"] = "failed"
        metrics["startup_profile"]["total_seconds"] = (
            time.perf_counter() - startup_started
        )
        publish_metrics()
        raise
    finally:
        logger.finish()


def main(*, run_worker=run) -> None:
    arguments = _arguments()
    config = _load_config(arguments)
    result = run_worker(
        config,
        audit_device_inputs=arguments.audit_device_inputs,
        stop_after=arguments.stop_after,
        backward_loss_scale=arguments.backward_loss_scale,
        fuse_step=arguments.fuse_step,
        profile_phases=arguments.profile_phases,
        profile_warmup_steps=arguments.profile_warmup_steps,
        capture_profile_ir=arguments.capture_profile_ir,
        capture_ttnn_forward_graph=arguments.capture_ttnn_forward_graph,
        optimizer_foreach=arguments.optimizer_foreach,
        optimizer_tile_packed=arguments.optimizer_tile_packed,
        optimizer_pack_bytes=arguments.optimizer_pack_bytes,
        optimizer_packing_strategy=arguments.optimizer_packing_strategy,
        split_clip_optimizer=arguments.split_clip_optimizer,
        split_optimizer_phases=arguments.split_optimizer_phases,
        split_after_forward=arguments.split_after_forward,
        auto_split_after_forward=arguments.auto_split_after_forward,
        split_after_loss=arguments.split_after_loss,
        packed_gradient_clip=arguments.packed_gradient_clip,
        attention_query_block=arguments.attention_query_block,
        attention_backend=arguments.attention_backend,
        peft_execution_strategy=arguments.peft_execution_strategy,
        moe_execution_strategy=arguments.moe_execution_strategy,
        loss_read_interval=arguments.loss_read_interval,
        xla_cache=arguments.xla_cache,
        audit_training_state=arguments.audit_training_state,
        require_streamed_memory_contract=arguments.require_streamed_memory_contract,
        expected_streamed_numerical_contract=arguments.expected_streamed_numerical_contract,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

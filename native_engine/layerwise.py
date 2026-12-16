"""Connect the original streamed training pipeline to an ordinary fit request."""

from tt_finetune.runtime.native_portable_elf import pjrt_pin
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp

from tt_finetune.backends.direct import DirectBlackholeBackend
from tt_finetune.runtime.native_optimizer_inputs import scheduled_optimizer_requested


def _supports_observed_inputs(plan, requirements, cadence, fixed_padding_proven):
    if requirements == ():
        return True
    from tt_finetune.runtime.native_prepared_data import observed_fixed_padded_sequence

    return fixed_padding_proven and observed_fixed_padded_sequence(plan, requirements, cadence) is not None


def _dense_window_fits(memory, maximum, *, mixed=False):
    if maximum == 1:
        return True
    reserve = memory.get("gradient_window", {})
    if reserve.get("max_microbatches") != maximum or not reserve.get("reserve_bytes"):
        return False
    # The mixed owner prices its retained checkpoints from the loaded model.
    # The worker reduces that owner's budget by this reservation before admission.
    base = 0 if mixed else memory["estimated_peak_bytes"]
    return base + reserve["reserve_bytes"] <= memory["guarded_dram_bytes"]


def prepare_explicit_mask_layerwise(context, plan):
    """Preserve the caller's physical mask when a causal-only owner cannot represent it."""
    from tt_finetune.config import LoRAConfig
    from tt_finetune.runtime.native_prepared_data import observed_fixed_padded_sequence
    from tt_finetune.runtime.native_execution_policy import NativeExecutionPolicy
    from .launch import launch_profile
    from .request import training_checkpoint

    args, model = context.args, context.model
    adapter = model.adapter_config
    if (not isinstance(adapter, LoRAConfig) or adapter.backend not in ("auto", "native_experimental")
            or not plan.dataset.replayable or model.trust_remote_code or args.experimental_fx_fusion
            or args.execution_graph_layout != "auto" or args.memory_mode not in ("auto", "bf16")
            or args.optim not in ("adamw", "adamw_torch") or adapter.bias != "none"
            or adapter.resident_full_mlp_backward or adapter.resident_output_attention_backward
            or adapter.scalable_full_projection or model.attn_implementation not in (None, "sdpa")
            or args.runtime_mode != "isolated" or args.audit_training_state
            or context.eval_dataset is not None
            or args.eval_strategy not in ("none", "auto") or model.adapter_path is not None
            or adapter.use_dora or adapter.lora_dropout or adapter.modules_to_save
            or adapter.layers_to_transform or adapter.lora_plus_lr_ratio is not None
            or scheduled_optimizer_requested(args) or NativeExecutionPolicy.from_config(args).custom_optimizer):
        return None
    data = context.data_config
    required = getattr(data, "_native_input_requirements", ())
    sequence = observed_fixed_padded_sequence(plan, required, getattr(data, "_native_geometry_cadence", None))
    if sequence is None and required:
        return None
    sequence = sequence or plan.max_seq_length
    if sequence % 32 or sequence < 32:
        return None
    profile = launch_profile(args)
    if profile is None:
        return None
    from transformers import AutoConfig
    from tt_finetune.architecture import describe_config
    from tt_finetune.runtime.dense_masked_module_sdpa import explicit_frame_semantics
    checkpoint, revision = training_checkpoint(context, profile)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    d = describe_config(config, dtype="bfloat16")
    semantics = explicit_frame_semantics(config, d)
    if not semantics or semantics == "boolean_causal" and plan.batch_size == 1:
        return None
    from tt_finetune.capabilities import query_support
    from tt_finetune.config import DataConfig
    from .compile_context import source_compile_context
    from .launch import cache_root

    model = replace(model, name_or_path=str(checkpoint), revision=revision,
                    lora=replace(adapter, backend="native_experimental"))
    batch = plan.batch_size
    support = query_support(model=model, rank=adapter.r, lora_alpha=adapter.lora_alpha,
                            precision=args.dtype, memory_mode=args.memory_mode, revision=revision,
                            target_modules=adapter.target_modules, use_rslora=adapter.use_rslora,
                            streamed_gradient_accumulation_steps=plan.accumulation,
                            batch_size=batch, sequence_length=sequence)
    memory = support.memory_breakdown or {}
    if semantics == "boolean_causal" and (support.canonical_semantics or {}).get("block_norm_placement") != "parallel_pre_norm":
        return None
    if (not support.supported or not support.memory_admitted or not memory.get("guarded_dram_bytes")
            or not _dense_window_fits(memory, plan.accumulation)):
        return None
    geometry = dict(R=adapter.r, B=batch, S=sequence)
    options, preserve = source_compile_context(checkpoint, geometry, source_descriptor=support.canonical_semantics)
    loss = dict(policy="public_logits", batch=batch, sequence=sequence, vocabulary=d.vocabulary_size)
    selection = dict(explicit_mask=semantics, batch_size=batch, physical_sequences=[sequence],
                     guarded_dram_bytes=memory["guarded_dram_bytes"], physical_fit_verified=False)
    support = replace(support, memory_breakdown=dict(memory, physical_sequences=(sequence,), dense_layerwise=selection))
    inputs = DataConfig(format="pretokenized", packing=False, truncation=False, append_eos_token=False,
                        dataloader_workers=data.dataloader_workers, prefetch_batches=data.prefetch_batches)
    workspaces = cache_root(args) / "native" / "layerwise-workspaces"
    workspaces.mkdir(parents=True, exist_ok=True)
    return OriginalLayerwiseExecution(
        workspace=mkdtemp(prefix="fit-", dir=workspaces), model=model, args=args,
        tokenizer=replace(context.tokenizer), train_dataset=plan.as_training_dataset(),
        eval_dataset=None, data_config=inputs, profile=profile, support=support, loss=loss,
        compiler_options=options, preserve_model_const_eval=preserve, physical_sequences=(sequence,),
        prepared_data=plan, prepared_evaluation=None, resume_identity=None)


def prepare_mixed_layerwise(context, plan, direct, *, resume):
    """Use the existing mixed owner for fixed true batches under workspace pressure."""
    if direct is None or resume or plan.batch_size < 2:
        return None
    profile, config, geometry, revision, architecture, _, _, _ = direct
    from tt_finetune.runtime.dense_batch_geometry import mixed_parallel_geometry

    if not mixed_parallel_geometry(architecture):
        return None
    from transformers import AutoConfig
    from tt_finetune.capabilities import query_support
    from tt_finetune.config import DataConfig
    from tt_finetune.runtime.dense_mixed_parallel_profile import CONTRACT, legacy_checkpoint_bytes
    from tt_finetune.runtime.native_execution_policy import NativeExecutionPolicy
    from tt_finetune.runtime.training_dropout import config_has_training_dropout
    from .compile_context import source_compile_context
    from .launch import cache_root

    args, model = context.args, context.model
    batch, sequence = geometry["B"], geometry["S"]
    adapter = model.adapter_config
    if (batch < 2 or not config["use_tt"] or config.get("adapter_type", "lora") != "lora"
            or args.runtime_mode != "isolated" or args.auto_smoke or args.audit_training_state
            or context.eval_dataset is not None
            or args.eval_strategy not in ("none", "auto") or model.adapter_path is not None
            or adapter.use_dora or adapter.lora_dropout or adapter.modules_to_save
            or adapter.layers_to_transform or adapter.lora_plus_lr_ratio is not None
            or scheduled_optimizer_requested(args) or NativeExecutionPolicy.from_config(args).custom_optimizer
            or not _supports_observed_inputs(plan, getattr(context.data_config, "_native_input_requirements", None),
                    getattr(context.data_config, "_native_geometry_cadence", None), True)):
        return None
    checkpoint = Path(config["model_name"])
    topology = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if not config_has_training_dropout(topology):
        return None
    model = replace(model, name_or_path=str(checkpoint), revision=revision,
                    lora=replace(adapter, backend="native_experimental"))
    support = query_support(model=model, rank=adapter.r, lora_alpha=adapter.lora_alpha,
                            precision=args.dtype, memory_mode=args.memory_mode, revision=revision,
                            target_modules=adapter.target_modules, use_rslora=adapter.use_rslora,
                            streamed_gradient_accumulation_steps=plan.accumulation,
                            batch_size=batch, sequence_length=sequence)
    # The config alone can describe the norm placement incorrectly. Use the
    # same module-tree observation that public capability preflight uses.
    observed = support.canonical_semantics or {}
    if observed.get("block_norm_placement") != "parallel_pre_norm":
        return None
    memory = support.memory_breakdown or {}
    target = memory.get("guarded_dram_bytes")
    estimate = legacy_checkpoint_bytes(architecture, sequence, batch_size=batch,
                                       intermediate_size=architecture.intermediate_size)
    if (target is None or estimate <= target
            or not _dense_window_fits(memory, plan.accumulation, mixed=True)):
        return None
    options, preserve = source_compile_context(checkpoint, geometry, source_descriptor=observed)
    loss = dict(policy="public_logits", batch=batch, sequence=sequence, vocabulary=architecture.vocabulary_size)
    memory = dict(memory, physical_sequences=(sequence,), mixed_layerwise=dict(contract=CONTRACT, legacy_checkpoint_bytes=estimate,
                  guarded_dram_bytes=target, physical_fit_verified=False))
    support = replace(support, memory_breakdown=memory)
    data = DataConfig(format="pretokenized", packing=False, truncation=False, append_eos_token=False,
                      dataloader_workers=context.data_config.dataloader_workers,
                      prefetch_batches=context.data_config.prefetch_batches)
    workspaces = cache_root(args) / "native" / "layerwise-workspaces"
    workspaces.mkdir(parents=True, exist_ok=True)
    return OriginalLayerwiseExecution(
        workspace=mkdtemp(prefix="fit-", dir=workspaces), model=model, args=args,
        tokenizer=replace(context.tokenizer), train_dataset=plan.as_training_dataset(),
        eval_dataset=None, data_config=data, profile=profile, support=support, loss=loss,
        compiler_options=options, preserve_model_const_eval=preserve, physical_sequences=(sequence,),
        prepared_data=plan, prepared_evaluation=None, resume_identity=None)


def _single_training_bucket(context, plan, requirements, cadence):
    """Bind a fixed training-only Layerwise alternative to literal input geometry."""
    from tt_finetune.runtime.native_prepared_data import observed_fixed_padded_sequence

    data, args = context.data_config, context.args
    if (plan.batch_size != 1 or context.eval_dataset is not None
            or getattr(data, "_native_resume_identity", None) is not None
            or args.eval_strategy not in ("none", "auto") or args.audit_training_state
            or args.experimental_fx_fusion or context.model.adapter_path is not None
            or context.model.attn_implementation not in (None, "sdpa")):
        return ()
    sequence = (plan.max_seq_length if requirements == ()
                else observed_fixed_padded_sequence(plan, requirements, cadence))
    if (sequence is None or sequence < 128 or sequence % 32
            or getattr(data, "_native_physical_geometries", ()) != ((1, sequence),)):
        return ()
    return (sequence,)


def prepare_original_layerwise(context, plan, *, batched_only=False, source_request=None, before_compile=False,
                               compare_full_loss_workspace=False, fixed_batched_evaluation=False,
                               direct_bounded_loss=None, fixed_single_fallback=False, declines=None):
    from tt_finetune.config import DataConfig, LoRAConfig
    from tt_finetune.runtime.native_batch_context import prepare_input_requirements
    from tt_finetune.runtime.native_clip_l1_capacity import bound_source_clip_l1_budget, grouped_clip_l1_scope
    from tt_finetune.runtime.native_source_policy import (
        original_bounded_loss_candidate, original_source_loss_candidate, original_streamed_loss_plan,
        padded_single_batch_loss_geometry,
    )
    from tt_finetune.runtime.public_bf16_nll_storage import BATCHED_WORD_HANDOFF_POLICY, HANDOFF_POLICY
    from tt_finetune.runtime.physical_geometry import SequenceGeometry
    from .compile_context import source_compile_context
    from .launch import cache_root, launch_profile
    from .request import training_checkpoint

    adapter = context.model.adapter_config
    if not isinstance(adapter, LoRAConfig) or adapter.backend not in ("auto", "native_experimental"):
        return None
    if (plan.batch_size > 1) != batched_only:
        return None
    scheduled = scheduled_optimizer_requested(context.args)
    if scheduled:
        from tt_finetune.runtime.native_execution_policy import NativeExecutionPolicy

        if NativeExecutionPolicy.from_config(context.args).custom_optimizer or context.args.experimental_fx_fusion:
            return None
    if before_compile and source_request is not None:
        raise ValueError("Early layerwise selection needs the current input plan")
    if compare_full_loss_workspace and not (before_compile and batched_only):
        raise ValueError("Full loss workspace handoff needs fixed batched Layerwise preparation")
    if direct_bounded_loss is not None and not compare_full_loss_workspace:
        raise ValueError("Direct loss ownership is only used to compare a compatible Layerwise plan")
    requirements = getattr(context.data_config, "_native_input_requirements", None)
    cadence = getattr(context.data_config, "_native_geometry_cadence", None)
    physical_sequences = ()
    tail_geometries = ()
    if fixed_single_fallback:
        # Only after Direct declines. A one-bucket request still has a
        # complete physical roster. Never infer one from the context ceiling.
        physical_sequences = _single_training_bucket(context, plan, requirements, cadence)
        if (not before_compile or batched_only or not physical_sequences
                or fixed_batched_evaluation or compare_full_loss_workspace):
            return None
    elif before_compile and not batched_only and requirements != ("physical_geometry_variants_v1",):
        return None
    elif before_compile and requirements == ("physical_geometry_variants_v1",):
        shapes = set(getattr(context.data_config, "_native_physical_geometries", ()))
        evaluation = getattr(context.data_config, "_native_evaluation_descriptor", None)
        if evaluation is not None:
            shapes.update(tuple(row["geometry"]) for row in evaluation["frames"])
        if (fixed_batched_evaluation and batched_only and evaluation is not None
                and evaluation["frames"] and all(row["supervised"] for row in evaluation["frames"])
                and not context.args.audit_training_state and not context.args.auto_tune_qualification_oracle
                and context.model.adapter_path is None
                and getattr(context.data_config, "_native_resume_identity", None) is None):
            from tt_finetune.runtime.native_execution_policy import NativeExecutionPolicy
            from tt_finetune.runtime.native_prepared_data import observed_fixed_padded_sequence

            # A single prepared bucket can use the same packed worker, including
            # its compact batched evaluation loss and committed-update boundary.
            physical = observed_fixed_padded_sequence(plan, requirements, cadence)
            policy = NativeExecutionPolicy.from_config(context.args)
            if (physical is not None and physical >= 128 and shapes == {(plan.batch_size, physical)}
                    and not policy.custom_optimizer and policy.execution_graph_layout == "auto"
                    and not context.args.experimental_fx_fusion
                    and context.args.optim in ("adamw", "adamw_torch")):
                physical_sequences = (physical,)
        elif (not fixed_batched_evaluation and shapes
                and all(0 < b <= plan.batch_size and s >= 128 and s % 32 == 0 for b, s in shapes)
                and (len(shapes) > 1 or any(b < plan.batch_size for b, _ in shapes))):
            physical_sequences = tuple(sorted({s for _, s in shapes}))
            tail_geometries = tuple(sorted((b, s) for b, s in shapes if b < plan.batch_size))
    if fixed_batched_evaluation and not physical_sequences:
        return None
    profile = launch_profile(context.args)
    if profile is None:
        return None
    checkpoint, revision = training_checkpoint(context, profile)
    topology = json.loads((checkpoint / "config.json").read_text())
    sequence_geometry = SequenceGeometry(plan.max_seq_length, plan.config.pad_to_multiple_of)
    shapes = cadence["shapes"] if cadence is not None else [(plan.batch_size, plan.max_seq_length)]
    observed_source = None
    original_loss = None
    padded = None
    fixed_padded_batch = (before_compile and batched_only and not fixed_batched_evaluation
                          and not physical_sequences and requirements == ("physical_geometry_variants_v1",))
    if compare_full_loss_workspace or fixed_padded_batch:
        from tt_finetune.runtime.native_prepared_data import observed_fixed_padded_sequence

        # Use the input planner's observations for this invocation. Mixed
        # physical buckets continue through their original dedicated selector.
        physical = observed_fixed_padded_sequence(plan, requirements, cadence)
        if (requirements == () and getattr(context.data_config, "_native_physical_geometries", ())
                == ((plan.batch_size, plan.max_seq_length),)):
            physical = plan.max_seq_length
        if (physical is None or physical < 128 or physical_sequences
                or str(context.args.dtype).removeprefix("torch.") not in ("bf16", "bfloat16")
                or context.args.eval_strategy != "none" or context.eval_dataset is not None
                or context.args.audit_training_state
                or getattr(context.data_config, "_native_resume_identity", None) is not None
                or context.model.adapter_path is not None):
            return None
        if physical > plan.max_seq_length:
            padded = dict(batch=plan.batch_size, logical_sequence=plan.max_seq_length,
                          physical_sequence=physical)
    if source_request is not None:
        from .structural import pin, read

        if pin(source_request["path"]) != source_request:
            raise ValueError("The current Source compiler request changed after physical planning")
        observed_source = read(source_request["path"])
        if observed_source["data_plan"] != plan.fingerprint:
            raise ValueError("Physical planning observed a different training data plan")
        policy = observed_source["source_numerical_policy"]
        original_loss = policy.get("original_batched_loss_candidate" if batched_only
                                   else "original_single_batch_loss_candidate")
        if original_loss is None or policy.get("original_safe_reference_for_bounded_loss") is not True:
            return None
    if physical_sequences:
        # The fixed-geometry direct compiler has no bucket switch. Bind the
        # original Layerwise loss owner and price all observed cached buckets.
        shapes = [(plan.batch_size, physical_sequences[-1])]
    elif before_compile:
        from types import SimpleNamespace

        args = context.args
        resolved = SimpleNamespace(
            adapter_type="lora", model_name=str(checkpoint), trust_remote_code=context.model.trust_remote_code,
            batch_size=plan.batch_size, max_length=plan.max_seq_length,
            dtype=args.dtype, memory_mode=args.memory_mode, gradient_checkpointing=args.gradient_checkpointing,
            lora_r=adapter.r, lora_alpha=adapter.lora_alpha, lora_target_modules=adapter.target_modules,
            lora_use_rslora=adapter.use_rslora, lora_use_dora=adapter.use_dora, lora_dropout=adapter.lora_dropout,
            lora_bias=adapter.bias, lora_plus_lr_ratio=adapter.lora_plus_lr_ratio,
            lora_layers_to_transform=adapter.layers_to_transform, lora_modules_to_save=adapter.modules_to_save,
            _tt_native_sequence_padding_multiple=sequence_geometry.pad_to_multiple_of,
        )
        if not batched_only:
            padded = padded_single_batch_loss_geometry(shapes, resolved, dict(
                input_requirements=requirements, initial_optimizer_step=0,
                resume_identity=getattr(context.data_config, "_native_resume_identity", None),
                terminal_evaluation=context.eval_dataset is not None,
                first_gradient_observation=context.args.audit_training_state,
                selected_adapter_identity=context.model.adapter_path),
                pad_to_multiple_of=plan.config.pad_to_multiple_of)
            if padded is None:
                return None
        if not (compare_full_loss_workspace or fixed_padded_batch):
            original_loss = original_source_loss_candidate(
                shapes, topology.get("vocab_size"), topology.get("hidden_size"), resolved,
                padded_loss_geometry=padded, gradient_accumulation_steps=args.gradient_accumulation_steps,
                scheduled_optimizer=scheduled)
        else:
            candidate = original_bounded_loss_candidate(
                shapes, topology.get("vocab_size"), topology.get("hidden_size"), complete_plan=True)
            if candidate is not None:
                if direct_bounded_loss is not None and candidate != direct_bounded_loss:
                    return None
                # Keep the original adjoint contract in both plans. Early
                # selection requires the default plan to exceed its guard.
                # A competing Direct candidate can use the comparison to
                # establish a smaller compatible alternative for startup.
                original_loss = original_streamed_loss_plan(
                    candidate, resolved, prefer_smaller=compare_full_loss_workspace,
                    require_matching_contract=True,
                    padded_loss_geometry=padded, gradient_accumulation_steps=args.gradient_accumulation_steps,
                    scheduled_optimizer=scheduled,
                    requested_reference_backend="safe" if direct_bounded_loss is not None else "auto")
        if original_loss is None:
            return None
        # Oversized loss alone selects a loss owner. Early Layerwise needs
        # matching whole-plan numerical contracts and a guarded phase ledger.
        # Preserve the selected owner's original compiler options.
        if ("complete_plan_estimate" not in original_loss and
                (not batched_only or original_streamed_loss_plan(
                    original_loss, resolved, require_matching_contract=True,
                    gradient_accumulation_steps=args.gradient_accumulation_steps,
                    scheduled_optimizer=scheduled) is None)):
            return None
    complete_plan = bool(physical_sequences) or (
        original_loss is not None and original_loss.get("complete_plan_estimate") is not None)
    loss = original_bounded_loss_candidate(shapes, topology.get("vocab_size"),
        topology.get("hidden_size"), complete_plan=complete_plan)
    expected = BATCHED_WORD_HANDOFF_POLICY if batched_only else HANDOFF_POLICY
    if loss is None and len(physical_sequences) > 1 and plan.batch_size == 1 and not tail_geometries:
        vocabulary = topology.get("vocab_size")
        if type(vocabulary) is not int or vocabulary <= 0:
            return None
        loss = dict(policy="public_logits", batch=1, sequence=physical_sequences[-1], vocabulary=vocabulary)
    elif loss is None or loss["policy"] != expected:
        return None
    if original_loss is not None and any(original_loss.get(key) != value for key, value in loss.items()):
        return None
    # The ordinary original data loader consumes a fixed physical bucket with
    # the standard causal positions and mask. Packed/custom positions still
    # go through the existing typed prepared-program path.
    if requirements is None:
        prepare_input_requirements(context, plan, original_streamed=True)
        requirements = getattr(context.data_config, "_native_input_requirements", None)
    if requirements is None:
        return None
    if (not (physical_sequences or _supports_observed_inputs(
                plan, requirements, cadence, observed_source is not None or padded is not None))
            or not hasattr(plan, "as_training_dataset")):
        return None
    if context.eval_dataset is not None and not hasattr(context.data_config, "_native_evaluation_plan"):
        return None
    evaluation = getattr(context.data_config, "_native_evaluation_plan", None)
    worker_args = context.args
    if worker_args.max_seq_length is None:
        worker_args = replace(worker_args, max_seq_length=plan.max_seq_length)
    if context.eval_dataset is not None and evaluation is None:
        # Input preparation found no event anywhere in this request's horizon.
        # The legacy manifest must not demand a held-out loader for that run.
        worker_args = replace(worker_args, eval_strategy="none")
    if context.args.runtime_mode != "isolated":
        return None
    model = replace(context.model, name_or_path=str(checkpoint), revision=revision,
                    lora=replace(adapter, backend="native_experimental"))
    clip_budget = bound_source_clip_l1_budget(source_request, plan.fingerprint)
    from tt_finetune.errors import TTOutOfMemoryError

    try:
        with grouped_clip_l1_scope(clip_budget):
            # Attention follows the logical request. The existing bucketed
            # worker sizes its packed storage from the largest staged bucket.
            support = OriginalLayerwiseExecution.admit(model, context.args, loss,
                physical_sequences=physical_sequences, tail_geometries=tail_geometries,
                prepared_geometry=sequence_geometry if physical_sequences else None,
                **(dict(declines=declines) if declines is not None else {}))
    except TTOutOfMemoryError:
        if before_compile:
            return None
        raise
    if support is None:
        return None
    if "dense_layerwise" in support.memory_breakdown:
        if (evaluation is not None or getattr(context.data_config, "_native_resume_identity", None) is not None
                or requirements != ("physical_geometry_variants_v1",)):
            return None
        # The existing dense worker owns public logits. The compact streamed
        # loss handoff was used only to evaluate the preferred streamed route.
        loss = dict(policy="public_logits", batch=loss["batch"], sequence=loss["sequence"],
                    vocabulary=loss["vocabulary"])
    data = DataConfig(format="pretokenized", packing=False, truncation=False,
                      append_eos_token=False, sequence_bucketing=context.data_config.sequence_bucketing,
                      sequence_buckets=context.data_config.sequence_buckets,
                      tokenization_workers=context.data_config.tokenization_workers,
                      dataloader_workers=context.data_config.dataloader_workers,
                      prefetch_batches=context.data_config.prefetch_batches)
    geometry = dict(R=adapter.r, B=loss["batch"], S=loss["sequence"])
    if loss["sequence"] > sequence_geometry.physical_sequence_length:
        raise ValueError("Layerwise loss geometry exceeds its prepared input envelope")
    preserve_model_const_eval = batched_only
    if physical_sequences:
        from tt_finetune.runtime.streamed_compile_policy import streamed_compile_policy

        streamed = streamed_compile_policy(physical_sequences=physical_sequences,
            batch_size=loss["batch"], vocabulary_size=loss["vocabulary"])
        options = dict(streamed["options"], enable_trace=False)
        preserve_model_const_eval = True
    elif original_loss is not None and batched_only:
        options, preserve_model_const_eval = source_compile_context(
            checkpoint, geometry, source_policy={"original_batched_loss_candidate": original_loss})
    elif batched_only:
        from tt_finetune.runtime.streamed_compile_policy import streamed_compile_policy

        # The standalone streamed worker had its own compiler policy. Keep
        # the model construction options used by that original v5 route.
        streamed = streamed_compile_policy(physical_sequences=(loss["sequence"],),
            batch_size=loss["batch"], vocabulary_size=loss["vocabulary"])
        options = dict(streamed["options"], enable_trace=False)
    else:
        options, _ = source_compile_context(checkpoint, geometry)
    if observed_source is not None and options != observed_source["native_compile_options"]:
        return None

    # The original trainer uses fixed generated filenames under the workspace.
    # Give each Fit its own workspace even when the two runs share a run name.
    workspaces = cache_root(context.args) / "native" / "layerwise-workspaces"
    workspaces.mkdir(parents=True, exist_ok=True)
    return OriginalLayerwiseExecution(
        workspace=mkdtemp(prefix="fit-", dir=workspaces),
        model=model, args=worker_args, tokenizer=replace(context.tokenizer),
        train_dataset=plan.as_training_dataset(),
        eval_dataset=evaluation.as_training_dataset() if evaluation is not None else None,
        data_config=data, profile=profile, support=support, loss=loss, compiler_options=options,
        preserve_model_const_eval=preserve_model_const_eval,
        physical_sequences=physical_sequences,
        tail_geometries=tail_geometries,
        prepared_data=plan, prepared_evaluation=evaluation,
        clip_l1_source=source_request if clip_budget is not None else None,
        clip_l1_budget=clip_budget,
        resume_identity=getattr(context.data_config, "_native_resume_identity", None))


class OriginalLayerwiseExecution(DirectBlackholeBackend):
    """Use original preparation/export and supervise the original worker."""

    def __init__(self, *, profile, support, loss, compiler_options, prepared_data,
                 preserve_model_const_eval, prepared_evaluation, resume_identity,
                 clip_l1_source=None, clip_l1_budget=None, physical_sequences=(), tail_geometries=(), **training):
        self._layerwise_profile = profile
        self._layerwise_support = support
        self._layerwise_loss = loss
        self._layerwise_options = compiler_options
        self._layerwise_physical_sequences = physical_sequences
        self._layerwise_tail_geometries = tail_geometries
        self._layerwise_preserve_model_const_eval = preserve_model_const_eval
        self._layerwise_prepared_data = prepared_data
        self._layerwise_prepared_evaluation = prepared_evaluation
        self._layerwise_resume_identity = resume_identity
        self._layerwise_clip_l1_source = clip_l1_source
        self._layerwise_clip_l1_budget = clip_l1_budget
        self._layerwise_worker_job = None
        super().__init__(**training)

    def original_public_loss_workspace(self):
        from tt_finetune.runtime.public_logits_loss_memory import PublicLogitsLossWorkspace

        loss = self._layerwise_loss
        batch, sequence, vocabulary = (loss[key] for key in ("batch", "sequence", "vocabulary"))
        reserve = PublicLogitsLossWorkspace(batch, sequence, vocabulary).private_loss_plane_reserve_bytes
        return dict(batch=batch, sequence=sequence, vocabulary=vocabulary,
                    private_loss_plane_reserve_bytes=reserve,
                    contract="ORIGINAL_PUBLIC_LOGITS_PRIVATE_WORKSPACE_V1")

    @staticmethod
    def admit(model, args, loss, *, physical_sequences=(), tail_geometries=(), prepared_geometry=None, declines=None):
        from tt_finetune.capabilities import query_support
        from tt_finetune.runtime.public_bf16_nll_batched_memory import layerwise_vjp_budget_scope
        from tt_finetune.runtime.public_training_memory_policy import (
            bind_streamed_source_loss, public_training_memory_scope,
        )
        from tt_finetune.runtime.public_bf16_nll_storage import BATCHED_WORD_HANDOFF_POLICY
        from tt_finetune.runtime.streamed_memory_admission import (
            STREAMED_MEMORY_CONTRACT, streamed_layerwise_causal_edge_scope,
        )

        if not DirectBlackholeBackend._supports_streamed_memory_contract(model, args, plan_gradient_window=True):
            return None
        adapter = model.adapter_config
        with (public_training_memory_scope(checkpointing_requested=args.gradient_checkpointing),
              layerwise_vjp_budget_scope(), streamed_layerwise_causal_edge_scope()):
            if loss["policy"] != "public_logits":
                bind_streamed_source_loss(loss["policy"])
            support = query_support(
                model=model, rank=adapter.r, lora_alpha=adapter.lora_alpha,
                batch_size=loss["batch"], sequence_length=(loss["sequence"] if prepared_geometry is None
                    else prepared_geometry.logical_sequence_length),
                target_modules=adapter.target_modules, use_rslora=adapter.use_rslora,
                precision=args.dtype, memory_mode=args.memory_mode,
                revision=model.revision, trust_remote_code=model.trust_remote_code,
                execution_memory_contract="streamed_v2", streamed_numerical_family="original_tt",
                streamed_reference_attention_backend="safe",
                streamed_gradient_accumulation_steps=args.gradient_accumulation_steps,
                streamed_scheduled_optimizer=scheduled_optimizer_requested(args),
                streamed_physical_sequences=physical_sequences or None,
                streamed_tail_geometries=tail_geometries,
                streamed_prepared_geometry=prepared_geometry)
        memory = support.memory_breakdown or {}
        if (memory.get("memory_contract") != STREAMED_MEMORY_CONTRACT
                or not memory.get("layerwise_local_replay")
                or not memory.get("static_numerical_selection")
                or (physical_sequences and tuple(memory["physical_sequences"]) != physical_sequences)):
            from tt_finetune.runtime.native_execution_policy import NativeExecutionPolicy

            # The already implemented dense worker can consume this cadence.
            # Generic preflight prices a candidate. The real model loader must
            # still bind the existing dense numerical owner before any upload.
            # A discarded smoke runs this same worker with a shorter
            # update horizon. Its staged frames must be a subset of the
            # full roster, which stays bound and priced in both runs.
            dense_buckets = (
                len(physical_sequences) > 1 and loss["batch"] == 1 and not tail_geometries
                and args.eval_strategy in ("none", "auto")
                and not args.audit_training_state and not args.experimental_fx_fusion
                and model.adapter_path is None and not scheduled_optimizer_requested(args)
                and not NativeExecutionPolicy.from_config(args).custom_optimizer
                and (prepared_geometry is not None
                     and physical_sequences[-1] <= prepared_geometry.physical_sequence_length)
                and memory.get("memory_contract") is None and support.supported and support.memory_admitted
                and type(memory.get("estimated_peak_bytes")) is int
                and type(memory.get("guarded_dram_bytes")) is int
                and 0 < memory["estimated_peak_bytes"] <= memory["guarded_dram_bytes"]
                and _dense_window_fits(memory, args.gradient_accumulation_steps))
            if dense_buckets:
                return replace(support, memory_breakdown=dict(memory, physical_sequences=list(physical_sequences),
                    dense_layerwise=dict(physical_sequences=list(physical_sequences),
                                         guarded_dram_bytes=memory["guarded_dram_bytes"])))
            if declines is not None:
                from .request import CandidateDeclined

                reason = "The existing Layerwise worker does not own the required streamed replay and physical buckets"
                if not support.supported:
                    reason += f" ({support.reason})"
                declines.append(CandidateDeclined("layerwise", "loaded_numerical_contract", "numerical_contract",
                    reason,
                    evidence=dict(memory_contract=memory.get("memory_contract"),
                                  physical_sequences=list(physical_sequences),
                                  capability_reason=support.reason,
                                  numerical_selection=memory.get("static_numerical_selection"))))
            return None
        if loss["policy"] == "public_logits":
            return None
        ledger = ("selected_public_batched_loss_memory" if loss["policy"] == BATCHED_WORD_HANDOFF_POLICY
                  else "selected_public_replay_loss_memory")
        if memory.get(ledger, {}).get("policy") != loss["policy"]:
            raise RuntimeError("Original layerwise planner selected a different loss owner")
        if memory["estimated_peak_bytes"] > memory["guarded_dram_bytes"]:
            from tt_finetune.errors import TTOutOfMemoryError

            reason = (f"Original layerwise peak estimate {memory['estimated_peak_bytes']} bytes "
                      f"exceeds its guarded DRAM budget of {memory['guarded_dram_bytes']} bytes")
            if declines is None:
                raise TTOutOfMemoryError(reason)
            from .request import CandidateDeclined

            declines.append(CandidateDeclined("layerwise", "preparation", "analytical_estimate", reason,
                evidence=dict(estimated_peak_bytes=memory["estimated_peak_bytes"],
                              guarded_dram_bytes=memory["guarded_dram_bytes"],
                              largest_estimated_phase=memory.get("largest_estimated_phase"),
                              physical_sequences=list(physical_sequences))))
            return None
        return support

    def _memory_support(self):
        return self._layerwise_support

    def _phase_owners(self):
        from tt_finetune.runtime.streamed_checkpoint_retention import PHYSICAL_CEILING_BYTES
        from tt_finetune.runtime.streamed_memory_admission import plan_layerwise_phase_owners

        memory = self._layerwise_support.memory_breakdown
        capacity = int(os.environ.get("TT_FINETUNE_CHECKPOINT_RETENTION_BYTES",
            min(PHYSICAL_CEILING_BYTES, memory["allocatable_dram_bytes"])))
        dense = "mixed_layerwise" in memory or "dense_layerwise" in memory
        owners = {} if dense else plan_layerwise_phase_owners(
            memory, retention_capacity_bytes=capacity, tail_geometries=self._layerwise_tail_geometries)
        return dense, capacity, owners

    def has_ordered_batched_tail(self):
        """The plain batched Direct adjoint expands a partial query into per-example chunks."""
        batch = self._layerwise_loss["batch"]
        if batch <= 1 or self._layerwise_physical_sequences or self._layerwise_tail_geometries:
            return False
        _, _, owners = self._phase_owners()
        attention = owners.get("ordered_attention") or {}
        transport = owners.get("batch_attention_grouped_transport") or {}
        return (attention.get("serial_example_replay_batch") == batch
                and attention.get("causal_packets") is True
                and attention.get("original_tail_query_tokens", 0) > 0
                and transport.get("tiled_projection_adjoint") is True)

    def numerical_candidate(self):
        memory = self._layerwise_support.memory_breakdown
        return dict(loss=self._layerwise_loss, physical_sequences=self._layerwise_physical_sequences,
                    tail_geometries=self._layerwise_tail_geometries, compiler_options=self._layerwise_options,
                    owners={name: memory.get(name) for name in (
                        "static_numerical_selection", "mixed_layerwise", "dense_layerwise")})

    def _smoke_execution_options(self):
        return dict(profile=self._layerwise_profile, support=self._layerwise_support,
                    loss=self._layerwise_loss, compiler_options=self._layerwise_options,
                    preserve_model_const_eval=self._layerwise_preserve_model_const_eval,
                    physical_sequences=self._layerwise_physical_sequences,
                    tail_geometries=self._layerwise_tail_geometries,
                    prepared_data=self._layerwise_prepared_data,
                    prepared_evaluation=self._layerwise_prepared_evaluation,
                    clip_l1_source=self._layerwise_clip_l1_source,
                    clip_l1_budget=self._layerwise_clip_l1_budget,
                    resume_identity=None)

    def train(self, resume=False, stop_after=None):
        # Fit counts updates in this invocation. The original worker's CLI
        # expresses the same stopping point as an absolute optimizer step.
        absolute_stop = stop_after
        if resume and stop_after is not None and self._layerwise_resume_identity is not None:
            absolute_stop += self._layerwise_resume_identity["initial_optimizer_step"]
        result = super().train(resume=resume, stop_after=absolute_stop)
        job = self._layerwise_worker_job
        return replace(result, run_log=job / "runtime.log",
                       artifacts={**result.artifacts, "execution_mode": "original_layerwise",
                                  "full_step_device_owned": False,
                                  "execution_selection": str(job / "selection.json")})

    def _stage_prepared_inputs(self, job, arguments):
        from hashlib import sha256
        from tt_finetune.runtime.native_input_tape import digest
        from tt_finetune.runtime.native_resume import validate_resume
        from tt_finetune.runtime.native_source_capture import write_batches, write_evaluation_batches
        from tt_finetune.runtime.native_source_schedule import training_horizon

        plan = self._layerwise_prepared_data
        resume = validate_resume(self._layerwise_resume_identity)
        initial_step = resume["initial_optimizer_step"] if resume else 0
        initial_micro = resume["initial_micro_step"] if resume else 0
        horizon = training_horizon(self.args, plan)
        # These fields determine the literal input binding and the evolving
        # update law. The original executor separately checks its physical ABI.
        training_fields = (
            "learning_rate", "weight_decay", "adam_beta1", "adam_beta2", "adam_epsilon",
            "max_grad_norm", "lr_scheduler_type", "warmup_steps", "warmup_ratio",
            "gradient_accumulation_steps", "gradient_checkpointing", "seed", "dtype", "optim", "memory_mode",
            "optimizer_layout", "optimizer_pack_bytes", "optimizer_packing_strategy",
            "execution_graph_layout", "experimental_fx_fusion",
        )
        contract = dict(schema="ORIGINAL_LAYERWISE_PREPARED_INPUTS_V1",
                        loss=self._layerwise_loss, horizon=horizon,
                        compiler_options=self._layerwise_options,
                        **({"physical_sequences": self._layerwise_physical_sequences}
                           if self._layerwise_physical_sequences else {}),
                        **({"tail_geometries": self._layerwise_tail_geometries}
                           if self._layerwise_tail_geometries else {}),
                        model=self.model.name_or_path, revision=self.model.revision,
                        adapter=self.model.adapter_config.to_dict(),
                        training={name: getattr(self.args, name) for name in training_fields})
        from tt_finetune.runtime.physical_geometry import SequenceGeometry

        if self._layerwise_loss["sequence"] > SequenceGeometry(plan.max_seq_length).physical_sequence_length:
            contract["collation_padding_multiple"] = plan.config.pad_to_multiple_of
            contract["logical_sequence_ceiling"] = plan.max_seq_length
        fingerprint = sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if resume and resume["prepared_data"].get("input_contract") != fingerprint:
            raise ValueError("Layerwise resume requires the same prepared-input and optimizer schedule contract")
        stop = int(arguments[arguments.index("--stop-after") + 1]) if "--stop-after" in arguments else horizon
        cursors = []
        batches, _ = write_batches(plan, job, steps=min(stop, horizon) - initial_step,
                                   resume_state=resume["prepared_data"] if resume else None,
                                   observe_epoch_boundaries=True,
                                   checkpoint_cursors=cursors)
        windows = job / "UPDATE_WINDOWS.json"
        cursor_path = job / "CHECKPOINT_CURSORS.json"
        cursor_path.write_text(json.dumps(dict(input_contract=fingerprint, cursors=cursors)) + "\n")
        selected = dict(data_plan=plan.fingerprint, staged_batches=dict(path=str(batches), sha256=digest(batches)),
                        update_windows=dict(path=str(windows), sha256=digest(windows)),
                        checkpoint_cursors=dict(path=str(cursor_path), sha256=digest(cursor_path)),
                        horizon=horizon, initial_step=initial_step, initial_micro_step=initial_micro,
                        resume=resume)
        if "collation_padding_multiple" in contract:
            selected["input_geometry"] = {
                name: contract[name] for name in ("logical_sequence_ceiling", "collation_padding_multiple")
            }
        if self._layerwise_prepared_evaluation is not None:
            evaluation = self._layerwise_prepared_evaluation
            path, _ = write_evaluation_batches(evaluation, job, max_batches=self.args.max_eval_batches)
            selected["evaluation"] = dict(path=str(path), sha256=digest(path),
                                          data_plan=evaluation.fingerprint)
        return selected

    def _run_local(self, *, device, arguments, telemetry_path=None, device_environment=None):
        if not device:
            return super()._run_local(device=False, arguments=arguments, telemetry_path=telemetry_path)
        import sys
        from .bindings import source_fingerprint
        from .launch import card_lease, guarded_worker_environment, supervise
        from .structural import pin, read
        from tt_finetune.runtime.native_input_tape import digest
        from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

        if arguments[:3] != ["python", "-m", "tt_finetune.worker"]:
            raise RuntimeError("Original layerwise pipeline requires the original worker entry point")
        job = Path(mkdtemp(prefix="original-layerwise-", dir=self._engine.generated_dir))
        self._layerwise_worker_job = job
        config = Path(arguments[arguments.index("--config") + 1])
        public_output = self._engine.public_output_dir
        execution_output = self._engine.execution_output_dir
        output_was_absent = not os.path.lexists(public_output)
        fresh = (self._layerwise_resume_identity is None
                 and "--resume-from-checkpoint" not in arguments)
        profile = self._layerwise_profile
        source_hash = source_fingerprint()
        with card_lease(profile) as (lane, descriptors, paths):
            sdk = NativeRuntimeSource.packaged()
            plugin = sdk.runtime_root / "pjrt_plugin_tt.so"
            memory = self._layerwise_support.memory_breakdown
            dense, retention_bytes, owners = self._phase_owners()
            prepared_inputs = self._stage_prepared_inputs(job, arguments)
            # The wider output-row transport was qualified on the existing B1
            # route. Batched v5 uses the original query-chunk execution.
            query_chunk = ({"output_rows": True, "reuse_mask_pages": True, "reader_transport": "invariant_l1"}
                           if self._layerwise_loss["batch"] == 1 else {})
            selection = dict(execution_mode="original_layerwise", full_step_device_owned=False,
                **prepared_inputs, config=str(config), config_sha256=digest(config),
                source_sha256=source_hash,
                loss=self._layerwise_loss, memory=memory, compiler_options=self._layerwise_options,
                preserve_model_const_eval=self._layerwise_preserve_model_const_eval,
                **owners,
                retained_checkpoint_capacity_bytes=retention_bytes,
                query_chunk_execution=query_chunk,
                runtime_libraries={"pjrt_plugin_tt.so": {
                    "path": str(plugin), "sha256": pjrt_pin(sdk)}},
                lease_descriptors=descriptors, lease_paths=paths)
            startup_output = None
            if (fresh and output_was_absent and self._engine.local_execution
                    and execution_output == public_output
                    and "mixed_layerwise" not in memory and not self.args.profile_device_memory):
                selection["pre_admission_public_output"] = str(public_output)
                startup_output = job / "startup"
            if self._layerwise_physical_sequences:
                selection["physical_sequences"] = self._layerwise_physical_sequences
            if self._layerwise_tail_geometries:
                selection["tail_geometries"] = self._layerwise_tail_geometries
            if self._layerwise_clip_l1_source is not None:
                selection.update(clip_l1_source=self._layerwise_clip_l1_source,
                                 clip_l1_budget=self._layerwise_clip_l1_budget)
            selection_path = job / "selection.json"
            selection_path.write_text(json.dumps(selection, indent=2) + "\n")
            selection_identity = pin(selection_path)
            environment = guarded_worker_environment(lane, profile, job=job)
            environment.update(device_environment or {})
            # Use the same small HOST teams as direct preparation for streamed
            # seed creation. A team spanning the host can spend longer at each
            # BF16 fill barrier than the fill itself and starve PJRT dispatch.
            # Preserve explicit thread policies and apply to every worker role.
            if not environment.get("OMP_NUM_THREADS") and not environment.get("MKL_NUM_THREADS"):
                environment.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            environment.update(TT_FINETUNE_ORIGINAL_LAYERWISE_SELECTION=str(selection_path),
                TT_FINETUNE_STREAMED_NUMERICAL_FAMILY="original_tt",
                TT_FINETUNE_RUNTIME_SOURCE_SHA256=source_hash,
                TT_FINETUNE_RUNTIME_SOURCE_HASH=source_hash,
                TT_FINETUNE_ALLOCATOR_DRIVEN_PUBLIC_TRAINING="1",
                WANDB_MODE="disabled", XLA_STABLEHLO_COMPILE="1")
            if dense:
                from .source_rng import configure_source_environment, source_cache_identity

                configure_source_environment(environment, source_cache_identity(
                    self.model.name_or_path, geometry=dict(R=self.model.adapter_config.r,
                        B=self._layerwise_loss["batch"], S=self._layerwise_loss["sequence"])))
            command = [sys.executable, "-B", "-m", "native_engine.layerwise_worker", *arguments[3:]]
            reason = "base_sdk_profile"
            if "deferred_layerwise_resources" in profile:
                from .pjrt_placement import placement_scope, run_planned
                reason = placement_scope(read(selection_path), command)
                if reason is None:
                    supervise = run_planned
            (job / "RESOURCE_SCOPE.json").write_text(json.dumps(dict(
                strategy="layerwise", planner="deferred_pjrt" if reason is None else "original_layerwise",
                reason=reason)) + "\n")
            from tt_finetune._terminal import current
            if (display := current()) is not None:
                display.selection("original_layerwise", selection["horizon"], lane=lane)
                display.watch_layerwise(job, execution_output, selection["initial_step"])
                display.stage("Preparing Layerwise program and memory")
            returncode = supervise(command, environment=environment, descriptors=descriptors,
                                   job=job, lane=lane, profile=profile)
        if returncode:
            from tt_finetune.backends.direct import _native_runtime_failure_diagnostic
            from tt_finetune.errors import TTOutOfMemoryError
            from tt_finetune.runtime.physical_memory_policy import device_oom_details_from_boundary
            from .request import CandidateDeclined

            log_path = job / "runtime.log"
            decline_path = job / "LAYERWISE_NUMERICAL_DECLINE.json"
            if decline_path.is_file() and fresh and output_was_absent and not os.path.lexists(public_output):
                decline = read(decline_path)
                supervision = read(job / "supervision.json")
                if (decline["selection"] != selection_identity or pin(selection_path) != selection_identity
                        or decline["data_plan"] != self._layerwise_prepared_data.fingerprint
                        or decline["initial_step"] != 0
                        or pin((startup_output or execution_output) / "training_metrics.json") != decline["worker_metrics"]
                        or supervision["returncode"] != returncode or supervision["safety_event"] is not None
                        or type(decline["reason"]) is not str or not decline["reason"]):
                    raise ValueError("Layerwise numerical decline does not match the active prepared request")
                raise CandidateDeclined("layerwise", "loaded_numerical_contract", "numerical_contract",
                                        decline["reason"], evidence=pin(decline_path))
            failure = _native_runtime_failure_diagnostic(log_path, start_offset=0)
            if failure is not None:
                allocation = failure["allocator"]
                error = TTOutOfMemoryError(
                    f"Blackhole DRAM allocation of {allocation['request']:,} bytes failed. "
                    f"Largest free block per bank was {allocation['largest']:,} bytes. "
                    f"Runtime log {log_path}"
                )
                error.allocation_details = device_oom_details_from_boundary(allocation, phase="UNKNOWN")
                raise error
            log = log_path.read_text(errors="replace").splitlines()
            raise subprocess.CalledProcessError(returncode, command, output="\n".join(log[-40:]))

"""Prepare the original packed training regions directly from a request."""

from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
from sys import getsizeof
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns, sleep
from types import SimpleNamespace

from tt_finetune.runtime.native_execution_policy import native_source_policy


def _checkpoint_retention(packed, descriptor, selection, allocator):
    """Price the original retained values against the direct schedule's DRAM budget."""
    from tt_finetune.runtime.streamed_checkpoint_retention import (
        PHYSICAL_CEILING_BYTES, plan_checkpoint_retention,
    )
    from tt_finetune.runtime.streamed_memory import StreamedStorageGeometry
    from tt_finetune.runtime.streamed_memory_admission import (
        PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE, estimate_streamed_memory,
    )

    from .direct_placement import DIRECT_COMMAND_RESERVATION_BYTES, DIRECT_SAFETY_RESERVATION_BYTES

    if (not selection.layerwise_local_replay
            or selection.replay_memory_schedule != PUBLIC_COMPACT_REPORTED_REPLAY_SCHEDULE):
        return None
    storage = StreamedStorageGeometry.from_packed(packed)
    memory = estimate_streamed_memory(storage, physical_sequences=selection.physical_sequence_buckets,
        vocabulary_size=descriptor.vocabulary_size, embedding_head_tied=descriptor.tied_embeddings,
        additional_reserved_bytes=selection.additional_reserved_bytes, layerwise_local_replay=True,
        replay_memory_schedule=selection.replay_memory_schedule, public_loss_contract="public_logits",
        public_loss_policy="", batched_loss_policy="").to_dict()
    memory["static_numerical_selection"] = selection.provenance()
    allocatable = min(allocator["available_bytes"],
                      allocator["largest_free_block_bytes"] * allocator["bank_count"])
    budget = min(PHYSICAL_CEILING_BYTES, memory["guarded_dram_bytes"],
                 allocatable - DIRECT_COMMAND_RESERVATION_BYTES - DIRECT_SAFETY_RESERVATION_BYTES)
    if budget <= memory["estimated_peak_bytes"]:
        return None
    # Only the existing direct numerical owners contribute costs here.
    # Physical placement is verified after lowering with the actual typed ports.
    return plan_checkpoint_retention(memory, norm={}, attention=None, activation=None,
                                     capacity_bytes=budget)


def _compile_regions(regions, updates, initializers, *, directory, plugin, tools, options,
                     initial_step=0, evaluations=()):
    from tt_finetune.runtime.native_update_contract import split_microbatch_role
    from .direct_counter import counter_compiler_options
    from .direct_regions import DirectRegionCompiler, open_compile_only_client
    from .launch import HOST_COMPILER_EVENTS

    checked = {value for row in updates for role, value in row["update_inputs"].items()
               if split_microbatch_role(role)[1] in ("input_ids", "labels")}
    checked.update(evaluation["labels"] for evaluation in evaluations)
    fixed_bool = {name for name, recipe in initializers.items()
                  if recipe["kind"] == "streamed_initializer" and recipe["dtype"] == "torch.bool"}
    for name, literal in initializers.items():
        bounds = literal.get("observed_signed_range")
        if bounds is not None and -2**31 <= bounds[0] <= bounds[1] < 2**31:
            checked.add(name)
    # Torch/XLA and the library compiler each own their PJRT descriptor.
    original_tmp = os.environ["TMPDIR"]
    events = directory.parent / HOST_COMPILER_EVENTS
    trace = events.open("a", encoding="utf-8") if events.is_file() else nullcontext()
    with trace as event_log, TemporaryDirectory(prefix="compiler-", dir=original_tmp) as temporary:
        observe = None
        if event_log is not None:
            def observe(stage, **details):
                row = dict(stage=stage, monotonic_ns=monotonic_ns(), pid=os.getpid(), **details)
                print(json.dumps(row, separators=(",", ":")), file=event_log, flush=True)
            observe("pjrt_client_begin", regions=len(regions))
        os.environ["TMPDIR"] = temporary
        try:
            compiler = DirectRegionCompiler(open_compile_only_client(plugin), compiler_options=options)
            if observe is not None:
                observe("pjrt_client_end")
            return compiler.compile_regions(regions, directory=directory,
                metadata_helper=tools["helpers"]["metadata"], checked_i32_inputs=checked,
                fixed_bool_inputs=fixed_bool, options_by_region=counter_compiler_options(
                    regions, updates, options, initial_step=initial_step), observe=observe)
        finally:
            os.environ["TMPDIR"] = original_tmp


def _prepare_token_row_sdk_repairs(model, config, directory, *, sdk_root):
    """Bind the existing physical descriptor for the observed embedding VJP."""
    from tt_finetune.runtime.native_qualified_sdk_repairs import prepare_source_repairs
    from tt_finetune.runtime.native_sdk_repair_selection import observe_topology
    from tt_finetune.text_data.core import write_json
    from .structural import pin

    topology = observe_topology(model, source_loader_dtype=config.torch_dtype())
    observation = directory / "SOURCE_SDK_REPAIR_REQUIREMENTS.json"
    write_json(observation, {"topology": topology}, overwrite=False)
    return prepare_source_repairs(pin(observation), directory=directory / "qualified-sdk-repairs",
                                  sdk_root=sdk_root)


@native_source_policy
def _compile_dense(model, descriptor, args, geometry, directory, *,
                   report, config, plugin, tools, options, runtime_digest, model_started, allocator,
                   initial_step, optimizer_state, evaluation=False, learning_rates=None, microbatch_counts=None,
                   evaluation_record_after=None, initial_microstep=0, initial_evaluation=False,
                   softcap_workspace_pressure=None, public_bf16_loss_pressure=None):
    import torch_xla
    from tt_finetune.runtime.native_execution_policy import compile_options
    from tt_finetune.runtime.native_l1_plan import normal_l1_cb_scope
    from tt_finetune.runtime.public_attention_memory_policy import public_native_attention_memory_scope
    from tt_finetune.runtime.public_training_memory_policy import public_training_memory_report
    from tt_finetune.runtime.promoted_fp32_nll import source_unit_loss_scope
    from tt_finetune.runtime.native_source_policy import source_dense_unscaled_batch_scope, source_numerical_policy
    from tt_finetune.runtime.physical_memory_policy import (
        PARALLEL_AFFINE_STORAGE, allocator_driven_training_scope, bind_allocator_observation,
    )
    from tt_finetune.runtime.streamed_compile_policy import streamed_compile_policy
    from . import NativeEngine
    from .direct_dense import trace_dense_updates
    from .direct_initializers import DirectInitializerStore
    from .direct_raw_initialization import materialize_raw_gqa_for_graph
    from .direct_rotary import (materialize_affine_gated_for_graph, materialize_centered_for_graph,
                                materialize_four_norm_for_graph, materialize_fp32_for_graph)
    from .original_frozen_loss import original_frozen_loss_scope

    # The original dense head election inspects a graph-keyed, metadata-only
    # executable in this invocation. No numerical reference updates run.
    torch_xla.set_custom_compile_options(options)
    torch_xla.runtime.initialize_cache(str(directory / "dense-head-election"), readonly=False)
    started = monotonic()
    sdk_repair = (_prepare_token_row_sdk_repairs(model, config, directory, sdk_root=Path(plugin).parent)
                  if config.adapter_type == "token_rows" else None)
    engine = NativeEngine()
    kernel_factories = engine.source_preparation_identity(config, geometry,
        source_norm_kind=descriptor.norm_kind, source_descriptor=descriptor.to_dict(), symbolic=True)
    engine.prepare_kernel_factories()
    timings = dict(original_dense_kernel_factories=kernel_factories)
    backing = directory / "INITIALIZER_WORDS.bin"
    frames = ((geometry["B"], geometry["S"]),)
    rotary_options = options
    if descriptor.block_norm_placement in ("branch_post_norm", "pre_post_norm"):
        # The original dense owners select their frozen rotary producer from
        # the worker's bucket policy, before the compiler adds graph options.
        worker_policy = streamed_compile_policy(physical_sequences=(geometry["S"],),
            batch_size=geometry["B"], vocabulary_size=descriptor.vocabulary_size)
        rotary_options = compile_options(worker_policy["options"], config)
        timings["original_frozen_rotary_worker_options"] = dict(rotary_options)
    phased = getattr(model, "_tt_dense_phased_sequential_owned", False)
    promoted_functional = getattr(model, "_tt_dense_promoted_functional", False)
    restore_phased_input = (phased and args.gradient_accumulation_steps == 1 and microbatch_counts is None
            and args.save_strategy == "none" and args.eval_strategy == "none"
            and not (initial_step or evaluation or initial_evaluation))
    if restore_phased_input:
        # The input completion alternates destination generations even when
        # the uniform fits one chunk. Keep witnesses for both original bodies.
        microbatch_counts = (1,) * 8
    from tt_finetune.kernels.tt_lang_projection_epilogue import (
        PROJECTION_EPILOGUE_CB_LIMIT, projection_epilogue_cb_bytes,
    )

    # The dense literal epilogue already creates an interleaved Normal-L1
    # scalar when the selected dimensions exceed its original fused limit.
    # Preserve the stock CB schedule when a Normal-L1 owner is not known
    # before compilation. The physical planner still checks the actual map.
    tokens = geometry["B"] * geometry["S"]
    normal_pool_required = any(
        projection_epilogue_cb_bytes(tokens, target.output_features) > PROJECTION_EPILOGUE_CB_LIMIT
        for target in report.plan.lora_targets)
    with (public_native_attention_memory_scope(config), allocator_driven_training_scope(),
          normal_l1_cb_scope(normal_pool_required=normal_pool_required) as normal_cb_budget,
          source_unit_loss_scope(args.gradient_accumulation_steps) if phased or promoted_functional else nullcontext(),
          source_dense_unscaled_batch_scope(source_numerical_policy(frames), frames),
          original_frozen_loss_scope(config, geometry, source_norm_kind=descriptor.norm_kind,
                                     source_descriptor=descriptor.to_dict(), symbolic=True) as frozen_loss,
          backing.open("xb") as words):
        if allocator is not None:
            bind_allocator_observation(allocator, planning_domain=PARALLEL_AFFINE_STORAGE)
        packed, regions, initializers, exports, updates, head_role = trace_dense_updates(
            model, report, args=replace(args, max_steps=5 if microbatch_counts is None else len(microbatch_counts)),
            geometry=geometry, compiler_options=rotary_options, runtime_digest=runtime_digest,
            directory=directory, initializer_store=DirectInitializerStore(words), phase_timings=timings,
            initial_step=initial_step, optimizer_state=optimizer_state, evaluation=evaluation,
            learning_rates=learning_rates, lora_plus_lr_ratio=config.lora_plus_lr_ratio,
            microbatch_counts=microbatch_counts, initial_microstep=initial_microstep,
            lora_dropout=config.lora_dropout > 0, initial_evaluation=initial_evaluation,
            restore_phased_input=restore_phased_input, softcap_workspace_pressure=softcap_workspace_pressure,
            public_bf16_loss_pressure=public_bf16_loss_pressure,
            raw_gqa_initialization=partial(materialize_raw_gqa_for_graph,
                                           checkpoint=config.model_name, job=directory.parent),
            affine_gated_position_materializer=partial(materialize_affine_gated_for_graph,
                checkpoint=config.model_name, rank=geometry["R"], options=options, job=directory.parent),
            centered_position_materializer=partial(materialize_centered_for_graph,
                checkpoint=config.model_name, rank=geometry["R"], options=options, job=directory.parent),
            fp32_position_materializer=partial(materialize_fp32_for_graph,
                checkpoint=config.model_name, rank=geometry["R"], region_options=options, job=directory.parent),
            four_norm_position_materializer=partial(materialize_four_norm_for_graph,
                checkpoint=config.model_name, rank=geometry["R"], job=directory.parent))
        memory_policy = public_training_memory_report()["configured_storage_policies"]
    if frozen_loss is not None:
        timings["original_frozen_loss"] = frozen_loss
        if (not frozen_loss["actual_frozen_owner_selected"]
                and frozen_loss["ordinary_loss_reservation_bytes"] > frozen_loss["planning_capacity_bytes"]):
            raise ValueError("The dense graph did not bind the required original bounded frozen loss owner")
    if sdk_repair is not None:
        from tt_finetune.runtime.native_qualified_sdk_repairs import FIELD

        exports[FIELD] = sdk_repair
    elapsed = monotonic() - started
    evaluations = {name: exports[name] for name in ("initial_heldout", "heldout") if name in exports}
    compiled, compiler_times = _compile_regions(
        regions, updates, initializers, directory=directory, plugin=plugin, tools=tools, options=options,
        initial_step=initial_step, evaluations=evaluations.values())
    if initial_evaluation:
        from tt_finetune.text_data.core import write_json
        from .direct_evaluation import bind_terminal_frontier, restore_initial_scratch

        first = evaluations["initial_heldout"]
        first["lowered"] = bind_terminal_frontier(compiled, first, updates=updates,
            recurrence=dict(prefix=0, period=1), initializers=initializers, compiler_root=directory,
            initial=True, other_regions=evaluations.get("heldout", {}).get("regions", ()))
        compiled, scratch = restore_initial_scratch(compiled, first, initializers)
        first["lowered"]["restored_shared_scratch"] = scratch
        write_json(directory / "INITIAL_HELDOUT_FRONTIER.json", dict(state=first["state"],
            regions=len(first["regions"]), restored_destinations=scratch), overwrite=False)
    if evaluations:
        from .direct_evaluation import bind_terminal_frontier
        from .direct_recurrence import infer_direct_recurrence

        evaluation_regions = {region for heldout in evaluations.values() for region in heldout["regions"]}
        training = {name: region for name, region in compiled.items() if name not in evaluation_regions}
        recurrence = infer_direct_recurrence(training, updates=updates, initializer_recipes=initializers)
        if evaluation and args.max_steps - initial_step < recurrence["prefix"] + recurrence["period"]:
            raise ValueError("The evaluation invocation cannot record the proved recurring optimizer bodies")
        if evaluation:
            heldout = evaluations["heldout"]
            heldout["lowered"] = bind_terminal_frontier(compiled, heldout, updates=updates,
                recurrence=recurrence, initializers=initializers, compiler_root=directory,
                record_after=evaluation_record_after,
                other_regions=evaluation_regions - set(heldout["regions"]))
    timings.update(compiler_times, normal_l1_cb_ceiling_bytes=normal_cb_budget,
                   model_load_and_pack_seconds=started-model_started,
                   symbolic_graph_seconds=elapsed, original_training_storage=memory_policy,
                   original_compiler_options=dict(options), numerical_contract="original_dense_packed",
                   checkpoint_retention=None, original_retention_interface=False)
    return (model.get_input_embeddings(), None, None, packed, descriptor, compiled,
            initializers, exports, updates, timings, backing, head_role)


def _configure_dense_source_inputs(config):
    from blacksmith.models.torch.huggingface.hf_models import _source_capture_lora_input_dropout_candidate

    typed_scales = config.adapter_type == "ia3" or bool(config.lora_use_dora)
    trainable_modules = config.adapter_type == "token_rows" or bool(config.lora_modules_to_save)
    dropout = _source_capture_lora_input_dropout_candidate(config)
    if typed_scales:
        config._tt_native_projection_expression_candidate = True
    if dropout:
        config._tt_native_lora_input_dropout_candidate = True
    if dropout or trainable_modules:
        # The original loader retains the actual precision of trainable roots.
        config._tt_native_trainable_module_candidate = True
    if typed_scales or dropout or trainable_modules:
        config._tt_native_dynamic_optimizer_candidate = True
    return typed_scales, trainable_modules, dropout


def _compile_graph(config, args, geometry, directory, *, plugin, tools, allocator=None,
                   original_retention=False, runtime_digest=None, initial_step=0,
                   optimizer_state=None, evaluation=False, learning_rates=None, microbatch_counts=None,
                   evaluation_record_after=None, initial_microstep=0, selected_adapter=None,
                   initial_evaluation=False, bounded_loss=None, plain_batched=False,
                   softcap_workspace_pressure=None, public_bf16_loss_pressure=None):
    import torch
    from blacksmith.models.torch.huggingface.hf_models import get_model
    from blacksmith.tools.reproducibility_manager import ReproducibilityManager
    from tt_finetune.architecture import describe_model
    from tt_finetune.runtime.descriptor_builder import build_adamw_descriptor_bundle
    from tt_finetune.runtime.execution_runtime import _rotary_owner
    from tt_finetune.runtime.native_checkpoint_identity import verify_selected_adapter_identity
    from tt_finetune.runtime.native_source_policy import source_dense_unscaled_batch_scope, source_numerical_policy
    from tt_finetune.runtime.packed_state import pack_transformer_stack
    from tt_finetune.runtime.public_attention_memory_policy import public_native_attention_memory_scope
    from tt_finetune.runtime.public_training_memory_policy import public_training_memory_report
    from tt_finetune.runtime.streamed_checkpoint_retention import checkpoint_retention_scope
    from tt_finetune.runtime.streamed_compiled_replay import (
        SAFE_STREAMED_CONTRACT, is_safe_streamed_contract,
        retained_replay_source_scope, select_streamed_numerical_contract,
    )
    from tt_finetune.runtime.streamed_position_observation import bind_streamed_model_positions

    from .compile_context import (
        direct_plain_batched_public_logits, original_native_options, paged_projection_scale, source_compile_context,
    )
    from .direct_initializers import DirectInitializerStore
    from .direct_rotary import (
        bounded_batched_streamed_loss, cpu_rotary_tables, materialize_for_graph,
        original_streamed_plan,
    )
    from .direct_streamed_update import trace_streamed_updates
    from .launch import available_bytes

    started = monotonic()
    ReproducibilityManager(config).setup()
    typed_scales, trainable_modules, dropout = _configure_dense_source_inputs(config)
    from tt_finetune.runtime.dense_compiled_dropout_selection import functional_forward_schedule

    if (not (initial_step or initial_microstep or evaluation or initial_evaluation or dropout or trainable_modules
             or config.lora_use_dora or learning_rates is not None)
            and functional_forward_schedule(args)):
        config._tt_direct_observe_functional_forward = True
    frames = ((geometry["B"], geometry["S"]),)
    if selected_adapter is not None:
        verify_selected_adapter_identity(selected_adapter)
    with (public_native_attention_memory_scope(config) if config.use_tt else nullcontext(),
          source_dense_unscaled_batch_scope(source_numerical_policy(frames), frames)
          if config.use_tt and typed_scales else nullcontext()):
        model = get_model(config, torch.device("cpu"), compile_model=False)
    if selected_adapter is not None:
        report = getattr(model, "_tt_initial_adapter_report", {})
        if (report.get("loaded") is not True
                or report.get("path") != selected_adapter["resolved_path"]
                or report.get("name") != selected_adapter["materialized_name"]
                or report.get("trainable_parameter_count", 0) <= 0):
            raise ValueError("The original loader did not materialize the selected trainable adapter")
        verify_selected_adapter_identity(selected_adapter)
    if model._tt_pretrained_loading["reported_missing_parameter_keys"]:
        raise ValueError("Direct numerical preparation requires the complete pretrained checkpoint")
    if trainable_modules:
        report = getattr(model, "_tt_architecture_report", None)
        if report is None or getattr(model, "_tt_dense_module_trainables_owned", False) is not True:
            raise ValueError("The original loader did not observe and bind the requested trainable modules")
        descriptor, mapping = report.architecture, report.weight_map
    else:
        descriptor, mapping = describe_model(model, dtype="bfloat16")
    options = original_native_options(config.model_name, geometry=geometry, source_descriptor=descriptor.to_dict(),
                                      source_weight_map=mapping.to_dict())
    if dropout or trainable_modules:
        from tt_finetune.runtime.native_execution_policy import compile_options
        from tt_finetune.runtime.streamed_compile_policy import streamed_compile_policy

        policy = streamed_compile_policy(physical_sequences=(geometry["S"],), batch_size=geometry["B"],
                                         vocabulary_size=descriptor.vocabulary_size)
        # The original typed projection and module owners compiled under the
        # physical-bucket policy, including its original constant placement.
        options = dict(compile_options(policy["options"], config), enable_trace=False)
    projection_scope = None
    family = None
    report = getattr(model, "_tt_architecture_report", None)
    from tt_finetune.integration.dense_public import DENSE_STREAMED_IMPLEMENTATION
    from tt_finetune.integration.streamed_public import STREAMED_IMPLEMENTATION

    stack_owner = (report.plan.selection("transformer_stack").implementation
                   if config.use_tt and report is not None else None)
    if plain_batched and bounded_loss is None and stack_owner == DENSE_STREAMED_IMPLEMENTATION:
        # The config-only candidate cannot observe loaded module topology.
        # Keep the actual admitted stack owner for ordinary public logits.
        plain_batched = False
    if bounded_loss is not None or plain_batched:
        from tt_finetune.runtime.native_source_policy import (
            bounded_loss_reference_backend, expected_streamed_contract, select_original_bounded_loss,
        )
        from tt_finetune.runtime.streamed_compiled_replay import original_attention_family_for_plan

        if (stack_owner != STREAMED_IMPLEMENTATION
                or bounded_loss != bounded_batched_streamed_loss(descriptor, geometry)):
            raise ValueError("Direct batched streamed graph lost its actual original model or loss owner")
        actual_plan = report.plan
        use_safe = bounded_loss is not None or (plain_batched and actual_plan.batch_size > 1
                    and actual_plan.selection("attention").fallback == "safe_streamed_causal")
        backend = bounded_loss_reference_backend(actual_plan, "auto", prefer_original_safe=use_safe)
        expected_contract = expected_streamed_contract(actual_plan, requested_backend=backend)
        family = original_attention_family_for_plan(actual_plan, requested_backend=backend)
        targets = [target.role + "_proj" for target in actual_plan.lora_targets
                   if target.instances == descriptor.layer_count]
        if plain_batched:
            if (bounded_loss is not None or not is_safe_streamed_contract(expected_contract)
                    or len(targets) != len(actual_plan.lora_targets)
                    or not direct_plain_batched_public_logits(
                        config, descriptor.to_dict(), geometry, args, resolved_targets=targets)):
                raise ValueError("Actual batched model lacks the original public-logit workload contract")
            # Only the ordinary safe-streamed adjoint owns this optional
            # unit multiply. The loaded head-RMS contract keeps its own VJP.
            if expected_contract == SAFE_STREAMED_CONTRACT:
                projection_scope = geometry
        else:
            if select_original_bounded_loss(bounded_loss, actual_plan, expected_contract) != bounded_loss["policy"]:
                raise ValueError("Actual packed model did not select the original bounded loss")
            options, paged_options = source_compile_context(config.model_name, geometry,
                source_policy={"original_batched_loss_candidate": bounded_loss},
                source_descriptor=descriptor.to_dict(), source_weight_map=mapping.to_dict())
            if paged_options and paged_projection_scale(config, descriptor.to_dict(), geometry,
                    bounded_loss, resolved_targets=targets):
                projection_scope = geometry
    # A loaded single-batch stack has the same ordered gradient window as
    # a directly packed stack. A verified cadence must not turn it into a
    # dense stack. Keep dense-only lifecycle and actual-batch contracts.
    streamed_window = (geometry["B"] == 1 and microbatch_counts is not None
                       and getattr(config, "_tt_native_accumulation_candidate", False) is True)
    if (config.use_tt and bounded_loss is None and not plain_batched
            and (stack_owner != STREAMED_IMPLEMENTATION
                 or (args.gradient_accumulation_steps != 1 and not streamed_window)
                 or evaluation or initial_evaluation or learning_rates is not None or optimizer_state is not None)):
        if report is None:
            from tt_finetune.errors import TTUnsupportedGeometryError

            declines = getattr(model, "_tt_native_numerical_declines", ())
            detail = "; ".join(f"{owner}: {reason}" for owner, reason in declines)
            raise TTUnsupportedGeometryError(
                f"The loaded {descriptor.block_norm_placement} {descriptor.norm_kind} model has no "
                f"admitted Native numerical owner for R{geometry['R']}/B{geometry['B']}/S{geometry['S']}"
                + (f". Owner decisions: {detail}" if detail else ""))
        from .original_frozen_loss import loss_pressure

        frozen_loss = loss_pressure(config, geometry, source_norm_kind=descriptor.norm_kind,
                                    source_descriptor=descriptor.to_dict())
        if frozen_loss is not None and "original_wide_frozen_compiler_options" in frozen_loss:
            options, _ = source_compile_context(config.model_name, geometry, frozen_loss=frozen_loss,
                source_descriptor=descriptor.to_dict(), source_weight_map=mapping.to_dict())
        return _compile_dense(model, descriptor, args, geometry, directory,
            report=report, config=config, plugin=plugin, tools=tools, options=options, runtime_digest=runtime_digest,
            model_started=started, allocator=allocator, initial_step=initial_step,
            optimizer_state=optimizer_state, evaluation=evaluation, learning_rates=learning_rates,
            microbatch_counts=microbatch_counts, evaluation_record_after=evaluation_record_after,
            initial_microstep=initial_microstep, initial_evaluation=initial_evaluation,
            softcap_workspace_pressure=softcap_workspace_pressure,
            public_bf16_loss_pressure=public_bf16_loss_pressure)
    if softcap_workspace_pressure is not None:
        raise ValueError("The observed softcap loss workspace requires the original dense compiler owner")
    if public_bf16_loss_pressure is not None:
        raise ValueError("Stock BF16 loss workspace pressure requires its actual dense head owner")
    if evaluation or initial_evaluation:
        raise ValueError("Direct held-out graph preparation needs the dense compiler owner")
    if original_retention:
        from .direct_retention_options import represented_compiler_inputs

        original_retention = represented_compiler_inputs(descriptor.to_dict(), geometry)
    if not descriptor.rope.uses_rope or descriptor.rope.rotary_dimension != descriptor.head_dimension:
        raise ValueError("The current direct graph requires the original full-width rotary owner")
    if bounded_loss is None and not plain_batched:
        _, family = original_streamed_plan(descriptor, geometry)
    sequence = geometry["S"]
    rotary = _rotary_owner(model, mapping.decoder_path)
    cpu_tables = partial(cpu_rotary_tables, rotary, hidden_features=descriptor.hidden_size)
    positions = bind_streamed_model_positions(model, mapping,
        head_dimension=descriptor.head_dimension, rotary_dimension=descriptor.rope.rotary_dimension,
        physical_sequences=(sequence,), initial_sequence=sequence)
    materialize_after_admission = False
    frozen_rotary = {}
    if family == "safe_streamed":
        from tt_finetune.runtime.compiled_bf16_rotary_materialization import requires_tt_rotary_materialization
        from tt_finetune.runtime.dense_compiled_rotary import compiled_bf16_scalar_rotary_provider
        from tt_finetune.runtime.native_execution_policy import compile_options
        from tt_finetune.runtime.streamed_compile_policy import streamed_compile_policy

        if any(position.mode != "split_half_rope" for position in positions):
            raise ValueError("Direct safe-streamed preparation requires the observed shared split-half rotary owner")
        # Source's worker selects its frozen owner before the surrounding
        # compile context binds the final XLA overrides.
        worker_policy = streamed_compile_policy(physical_sequences=(sequence,),
            batch_size=geometry["B"], vocabulary_size=descriptor.vocabulary_size)
        rotary_options = compile_options(worker_policy["options"], config)
        on_device = requires_tt_rotary_materialization(rotary_options)
        frozen_rotary = dict(worker_options=rotary_options,
            producer="actual_TT_module" if on_device else "historical_scalar_libm")
        if on_device:
            if plain_batched:
                # Follow the original worker: pack for actual resource admission,
                # then replace only these provisional rotary tables with TT words.
                cosine, sine = cpu_tables(sequence)
                materialize_after_admission = True
            else:
                cosine, sine = materialize_for_graph(rotary, checkpoint=config.model_name,
                    geometry=geometry, descriptor=descriptor, options=options, job=directory.parent)
        else:
            provider = compiled_bf16_scalar_rotary_provider(rotary, cpu_tables,
                head_dimension=descriptor.head_dimension, sequence_buckets=(sequence,))
            cosine, sine = provider(sequence)
    else:
        cosine, sine = cpu_tables(sequence)
    packed = pack_transformer_stack(model, cosine=cosine, sine=sine, attention_mask=None,
        logical_rank=geometry["R"], batch_size=geometry["B"], sequence_length=sequence, abi_version="streamed_v2",
        position_contracts=positions, borrow_frozen_matrices=True)
    graph_start = monotonic()
    descriptors = build_adamw_descriptor_bundle(directory / "optimizer-descriptors",
        rows=packed.trainable_pages.shape[0], prefix_pages=packed.gradient_plan.scratch_pages)
    backing = directory / "INITIALIZER_WORDS.bin"
    symbolic_timings = {}
    # Two startup bodies and three symbolic cycle witnesses. The runtime uses
    # the caller's own update count and the qualified evolving counter.
    scope = SimpleNamespace(use_tt=True, lora_backend="native_experimental",
                            gradient_checkpointing=args.gradient_checkpointing)
    from tt_finetune.runtime.streamed_layer_backward import original_projection_scale_scope

    with (public_native_attention_memory_scope(scope), backing.open("xb") as words,
          original_projection_scale_scope(projection_scope, plain_batched=plain_batched)):
        selection = select_streamed_numerical_contract(packed, device="xla:0",
            physical_sequences=(sequence,), numerical_family="original_tt", reference_attention_family=family)
        loss_memory = None
        packed_memory = None
        if bounded_loss is not None or plain_batched:
            from tt_finetune.runtime.public_training_memory_policy import bind_streamed_source_loss
            from tt_finetune.runtime.streamed_memory import StreamedStorageGeometry
            from tt_finetune.runtime.streamed_memory_admission import estimate_streamed_memory

            if selection.contract != expected_contract or not selection.layerwise_local_replay:
                raise ValueError("Actual streamed packing changed its original batched replay owner")
            loss_policy = None if bounded_loss is None else bounded_loss["policy"]
            if loss_policy is not None:
                bind_streamed_source_loss(loss_policy)
            embedding = model.get_input_embeddings().weight
            head = model.get_output_embeddings().weight
            if any(tuple(t.shape) != (descriptor.vocabulary_size, descriptor.hidden_size)
                   or t.dtype != torch.bfloat16 or t.device.type != "cpu" for t in (embedding, head)):
                raise ValueError("Actual causal edges disagree with the original batched memory reservation")
            tied = embedding.untyped_storage().data_ptr() == head.untyped_storage().data_ptr()
            memory = estimate_streamed_memory(StreamedStorageGeometry.from_packed(packed),
                physical_sequences=(sequence,), vocabulary_size=descriptor.vocabulary_size,
                embedding_head_tied=tied, geometry_observed=True,
                additional_reserved_bytes=selection.additional_reserved_bytes,
                layerwise_local_replay=selection.layerwise_local_replay,
                replay_memory_schedule=selection.replay_memory_schedule,
                public_loss_contract="public_logits", batched_loss_policy=loss_policy,
                gradient_accumulation_steps=args.gradient_accumulation_steps)
            packed_memory = memory.to_dict()
            if not memory.admitted:
                from .request import CandidateDeclined

                raise CandidateDeclined("direct", "packed_memory", "analytical_estimate",
                    memory.selection_reason, evidence=dict(
                        estimated_peak_bytes=packed_memory["estimated_peak_bytes"],
                        guarded_dram_bytes=packed_memory["guarded_dram_bytes"],
                        largest_estimated_phase=packed_memory["largest_estimated_phase"]))
            if loss_policy is not None:
                loss_memory = packed_memory
        if materialize_after_admission:
            from tt_finetune.runtime.compiled_bf16_rotary_materialization import rotary_materialization_reserve
            from tt_finetune.runtime.streamed_buckets import streamed_bucket_view

            startup = rotary_materialization_reserve(head_dimension=descriptor.head_dimension,
                hidden_features=descriptor.hidden_size, sequence_buckets=(sequence,))
            if max(startup, packed_memory["estimated_peak_bytes"]) > packed_memory["guarded_dram_bytes"]:
                from .request import CandidateDeclined

                raise CandidateDeclined("direct", "rotary", "analytical_estimate",
                    "Original batched rotary initialization or packed training exceeds the guarded estimate",
                    evidence=dict(rotary_startup_bytes=startup,
                                  estimated_peak_bytes=packed_memory["estimated_peak_bytes"],
                                  guarded_dram_bytes=packed_memory["guarded_dram_bytes"]))
            cosine, sine = materialize_for_graph(rotary, checkpoint=config.model_name,
                geometry=geometry, descriptor=descriptor, options=options, job=directory.parent,
                plain_batched=True)
            packed = streamed_bucket_view(packed, sequence_length=sequence, cosine=cosine, sine=sine)
        original_retention = original_retention and selection.layerwise_local_replay
        retention = (_checkpoint_retention(packed, descriptor, selection, allocator)
                     if allocator is not None and not original_retention else None)
        replay_scope = retained_replay_source_scope() if original_retention else nullcontext()
        with replay_scope, checkpoint_retention_scope(retention) as usage:
            regions, initializers, exports, updates = trace_streamed_updates(
                packed, model, descriptor, mapping, numerical_contract=selection.contract,
                descriptor_bundle=descriptors, args=replace(args, max_steps=5 if microbatch_counts is None else len(microbatch_counts)),
                initializer_store=DirectInitializerStore(words), phase_timings=symbolic_timings,
                initial_step=initial_step, learning_rates=learning_rates, lora_plus_lr_ratio=config.lora_plus_lr_ratio,
                microbatch_counts=microbatch_counts, loss_memory=loss_memory,
                fresh_optimizer_state=initial_step == 0 and optimizer_state is None)
        memory_policy = public_training_memory_report()["configured_storage_policies"]
        if retention is not None:
            microbatches = len(updates) if microbatch_counts is None else sum(microbatch_counts)
            expected = len(retention["layers"]) * microbatches
            if usage != {"retained": expected, "reused": expected}:
                raise ValueError("Compiled replay omitted a selected retained generation")
    trace_done = monotonic()
    graph_sizes = [(id(graph), getsizeof(graph)) for graph, _ in regions.values()]
    shared_graph_bytes = sum(size for _, size in graph_sizes) - sum(dict(graph_sizes).values())
    del graph_sizes
    embedding = model.get_input_embeddings()
    head_weight = model.get_submodule(mapping.lm_head_path).weight.detach()
    norm_weight = model.get_submodule(mapping.final_norm_path).weight.detach()
    del model
    host_before_compiler = available_bytes()
    avoided_frozen_copy = sum(value.numel() * value.element_size()
                              for block in packed.row_major_frozen for value in block)
    compiled, timing = _compile_regions(
        regions, updates, initializers, directory=directory, plugin=plugin, tools=tools, options=options,
        initial_step=initial_step)
    if packed_memory is not None:
        from .optimization import pin, save

        if plain_batched:
            memory_report = directory / "ORIGINAL_PLAIN_BATCHED_MEMORY.json"
            save(memory_report, packed_memory)
            timing["original_plain_batched_memory"] = pin(memory_report)
            timing["original_plain_batched_projection_scope"] = projection_scope
            timing["original_plain_batched_numerical_contract"] = selection.contract
        else:
            memory_report = directory / "ORIGINAL_BATCHED_LOSS_MEMORY.json"
            save(memory_report, packed_memory)
            timing["original_batched_loss_memory"] = pin(memory_report)
    timing.update(symbolic_timings, model_load_and_pack_seconds=graph_start-started,
                  symbolic_graph_seconds=trace_done-graph_start,
                  avoided_repeated_stablehlo_text_bytes=shared_graph_bytes,
                  host_available_bytes_before_TTNN=host_before_compiler,
                  avoided_host_frozen_copy_bytes=avoided_frozen_copy,
                  numerical_contract=selection.contract,
                  original_training_storage=memory_policy,
                  checkpoint_retention=retention,
                  original_retention_interface=original_retention,
                  original_compiler_options=dict(options))
    if frozen_rotary:
        timing["original_streamed_frozen_rotary"] = frozen_rotary
    return (embedding, head_weight, norm_weight, packed, descriptor, compiled, initializers,
            exports, updates, timing, backing, "lm_head_weight")


def _external_inputs(compiled):
    result, defined = {}, set()
    for region in compiled.values():
        for port in region["interface"]["port_bindings"]["inputs"]:
            name = region["inputs"][port["name"]]
            if name in defined or name in result:
                continue
            if "compact_row_checkpoint" in port:
                raise ValueError("Original compact row checkpoint cannot use an external input owner")
            descriptor = port["descriptor"]
            item = dict(shape=descriptor["shape"], dtype=port["logical_dtype"], descriptor=descriptor)
            for key in ("signed_input_range", "bool_creator_layout"):
                if key in port:
                    item[key] = port[key]
            result[name] = item
        defined.update(region["outputs"].values())
    return result


def _bind_graph(compiled, initializers, exports, updates, *, embedding, head_weight, norm_weight, packed,
                backing, geometry, steps, phase_timings, head_role, sequence_geometry, optimizer_state=None,
                optimizer_schedule=None, scheduled_state_layout=None, accumulation=1):
    from tt_finetune.runtime.native_update_contract import microbatch_role, split_microbatch_role
    from tt_finetune.runtime.native_splitmix_inputs import DIRECT_PREFIXES as SPLITMIX_PREFIXES
    from .direct_inputs import bind_training_frames
    from .direct_lowering import lower_direct_regions, normalize_direct_instances
    from .direct_recurrence import infer_direct_recurrence

    started = monotonic()
    from .direct_phased_recurrence import original_phased_seed_advances, verified_phased_period

    markers = exports.get("direct_input_completion") or ()
    if markers and (accumulation != 1 or not exports.get("threefry_inputs")):
        raise ValueError("Phased completion requires its original single-microbatch RNG contract")
    seed_advances = original_phased_seed_advances(exports["threefry_inputs"]) if markers else None
    recurrence = infer_direct_recurrence(compiled, updates=updates, initializer_recipes=initializers,
        failure_receipt=backing.with_name("FIRST_RECURRENCE_DIVERGENCE.json"), input_markers=markers,
        phased_seed_advances=seed_advances)
    if recurrence["period"] != 1 and accumulation == 1 and not verified_phased_period(recurrence, markers, compiled):
        raise ValueError("The direct single-microbatch owner needs one stationary recurrent body")
    count = recurrence["prefix"] + recurrence["period"]
    selected = updates[:count]
    unreachable = {name for update in updates[count:] for name in update["regions"]}
    selected_regions = {name: region for name, region in compiled.items() if name not in unreachable}
    splitmix_inputs = exports.get("splitmix_inputs")
    if splitmix_inputs is not None:
        from tt_finetune.runtime.native_splitmix_inputs import verify_direct_splitmix_inputs

        splitmix_inputs = verify_direct_splitmix_inputs(**splitmix_inputs, geometry=geometry, accumulation=accumulation,
                                                       compiled=compiled, updates=updates)
    selected_regions, normalization = normalize_direct_instances(selected_regions)
    phase_timings["recurrence_inference_and_region_normalization_seconds"] = monotonic() - started
    started = monotonic()
    update_regions = {name for update in selected for name in update["regions"]}
    prelude = set(selected_regions) - update_regions
    external = _external_inputs(selected_regions)
    losses = [
        [exports[microbatch_role(micro, f"loss.{update['step']}")]
         for micro, role in sorted(map(split_microbatch_role, update["update_inputs"]))
         if role == "labels"]
        for update in selected
    ]
    observed_input = exports.get("module_predecoder_output")
    from .direct_schedule import scheduled_destinations, state_lanes

    outputs = [*(loss for window in losses for loss in window), *state_lanes(selected[-1]["state_output"])]
    if observed_input is not None:
        outputs.append(observed_input)
    fragment = lower_direct_regions(selected_regions, external_values=external,
        state_carry=(), outputs=outputs,
        compiler_root=backing.parent)
    if markers and recurrence["period"] != 1:
        from .direct_phased_recurrence import compiled_marker_proof
        fragment["direct_phased_input_completion"] = compiled_marker_proof(
            recurrence, markers, selected_regions, seed_advances)
    if "direct_packed_optimizer_descriptor_manifest" in exports:
        fragment["direct_packed_optimizer_descriptor_manifest"] = exports["direct_packed_optimizer_descriptor_manifest"]
    fragment["experimental_cache_free_instance_normalization"] = normalization
    phase_timings["compiled_graph_port_binding_seconds"] = monotonic() - started
    started = monotonic()
    roles = ("initial_hidden", "input_ids", "labels", "attention_context")
    if optimizer_schedule is not None:
        from tt_finetune.runtime.native_optimizer_inputs import ROLES

        roles += ROLES
    frames = {value for update in selected for role, value in update["update_inputs"].items()
              if split_microbatch_role(role)[1] in roles
        or split_microbatch_role(role)[1].startswith(("ordinal_site_", "threefry_state_", *SPLITMIX_PREFIXES))}
    frontiers = [{value for name in update["regions"] for value in selected_regions[name]["inputs"].values()
                  if value in fragment["external_cells"] and value not in frames} for update in selected]
    fixed = {value for name in prelude for value in selected_regions[name]["inputs"].values()}
    fixed.update(role for role, count in Counter(role for sites in frontiers for role in sites).items() if count > 1)
    if "initial_heldout" in exports:
        fixed.update(role["value"] for role in exports["initial_heldout"]["lowered"]["frontier"].values()
                     if role["kind"] == "initializer" and role["value"] in external)
    if optimizer_schedule is not None:
        first = selected[0]
        for destination, old in zip(scheduled_destinations(selected_regions, first, scheduled_state_layout),
                                    state_lanes(first["state_input"]), strict=True):
            if destination == old:
                continue
            if destination not in initializers:
                raise ValueError("Scheduled AdamW startup destination lacks its original initializer")
            # This buffer carries the committed optimizer across subsequent
            # bodies. Initialize and sample its complete owner before launch.
            fixed.add(destination)
    tensors = {"norm_weight": norm_weight, "lm_head_weight": head_weight}
    if "optimizer_state" in external:
        pages = packed.trainable_pages
        if optimizer_state is None:
            optimizer_state = pages.new_zeros((3 * pages.shape[0], pages.shape[1]))
            optimizer_state[:pages.shape[0]].copy_(pages)
        tensors["optimizer_state"] = optimizer_state
    for layer in range(packed.shape.layers):
        for name in getattr(packed, "frozen_slot_names", ()):
            role = f"layer{layer}.frozen.{name}"
            if role in external:
                tensors[role] = packed.frozen_matrix(layer, name)
    sealed = bind_training_frames(fragment, updates=selected,
        update_owners=[sites - fixed for sites in frontiers],
        recurrent_seeds={role: recipe for variant in recurrence["variants"]
                         for role, recipe in variant["seed_inputs"].items()},
        initializer_recipes={name: recipe for name, recipe in initializers.items() if name in external},
        tensors={name: value for name, value in tensors.items() if name in external},
        backing=backing, embedding=embedding, geometry=geometry, steps=steps, head_role=head_role,
        sequence_geometry=sequence_geometry, optimizer_schedule=optimizer_schedule, accumulation=accumulation,
        recurrent_period=recurrence["period"], ordinal_controller=exports.get("ordinal_inputs"),
        module_input=exports.get("module_input"), threefry_inputs=exports.get("threefry_inputs"),
        splitmix_inputs=splitmix_inputs)
    if observed_input is not None:
        sealed["module_predecoder_output_cell"] = fragment["result_cells"][observed_input]
    phase_timings["initializer_and_input_descriptor_binding_seconds"] = monotonic() - started
    return sealed, selected, selected_regions, losses, recurrence


def checked_loss_workspace_failure(identity):
    """Recover the allocator witness from the ended invocation's pinned artifacts."""
    from .structural import pin, read

    def checked(item):
        if pin(item["path"]) != item:
            raise ValueError("Native softcap workspace retry evidence changed")
        return read(item["path"])

    receipt = checked(identity)
    if (receipt["reason"] not in {"original_workspace_exact_recorded_fragmentation",
                                   "original_workspace_live_generations_exceed_capacity"}
            or receipt["prior_mode"] != "full_step_resident" or receipt["full_step_updates_completed"] != 0):
        return None
    request = checked(receipt["invocation_request"])
    supervision = checked(receipt["supervision"])
    empty = receipt["empty_step_words"]
    if (pin(empty["path"]) != empty or Path(empty["path"]).stat().st_size
            or supervision["returncode"] != 1 or supervision["safety_event"] is not None
            or supervision["device"] != request["context"]["device"]
            or supervision["inherited_lease_descriptors"] != request["context"]["lease_descriptors"]
            or request["resume"] or checked(request["inputs"])["initial_state"]["data_plan"] != receipt["data_plan"]):
        raise ValueError("Loss workspace reconsideration requires a zero-update drained invocation")
    program = checked(receipt["failed_program"])
    failure = checked(receipt["report"])
    executed = failure["prepared_program_worker"]
    if (executed["program"]["sha256"] != receipt["failed_program"]["sha256"]
            or executed["program"]["template"] != receipt["template"]
            or failure["device_close_failure_owners_quarantined"] is not False
            or executed["runtime"]["sha256"] != checked(request["binding"])["runtime"]["sha256"]):
        raise ValueError("Loss workspace reconsideration lost its executed program")
    observed = receipt["workspace_capacity"]["snapshot"]
    if failure["allocator_failure_snapshot"]["sha256"] != observed["sha256"]:
        raise ValueError("Loss workspace snapshot changed")
    return program, dict(failure, allocator_failure_snapshot=observed), receipt["workspace_capacity"]


def checked_softcap_workspace_pressure(identity):
    from .memory_policy import original_softcap_loss_workspace_pressure

    failure = checked_loss_workspace_failure(identity)
    return None if failure is None else original_softcap_loss_workspace_pressure(*failure[:2])


def checked_public_bf16_loss_pressure(identity):
    from .memory_policy import arena_capacity_receipt
    from .original_optimizer_loader import original_scope
    from .stock_metadata_workspace import public_bf16_loss_capacity_pressure

    failure = checked_loss_workspace_failure(identity)
    if failure is None:
        return None
    program, failure, capacity = failure
    if arena_capacity_receipt(failure) != capacity:
        raise ValueError("Stock BF16 loss capacity receipt differs from its pinned allocator evidence")
    with original_scope(program.get("original_optimizer_resources")):
        return public_bf16_loss_capacity_pressure(program, failure, capacity)


def _prepare_numerical_graph(request, directory, args):
    import atexit
    import torch_xla
    from blacksmith.experiments.torch.qwen.configs import TrainingConfig
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.runtime.native_qualified_sdk_repairs import FIELD
    from tt_finetune.runtime.native_optimizer_inputs import (
        direct_optimizer_uses_typed_inputs, scheduled_optimizer_requested,
    )
    from tt_finetune.runtime.native_source_state_lanes import packed_state_layout
    from tt_finetune.runtime.native_resume import (
        direct_packed_resume_digest, load_direct_packed_state, load_direct_typed_state,
    )
    from .direct_counter import describe_direct_counter
    from .probe import read_allocator_observation

    # The pinned XLA shutdown hook waits on physical queues. This compiler
    # client has no device handles.
    atexit.unregister(torch_xla._prepare_to_exit)
    install_native_semantic_identity()
    geometry = request["geometry"]
    config = TrainingConfig(**request["model_config"])
    from tt_finetune.runtime.physical_geometry import SequenceGeometry

    inputs = request.get("input_geometry", {})
    sequence_geometry = SequenceGeometry(inputs.get("logical_sequence_ceiling", geometry["S"]),
                                         inputs.get("collation_padding_multiple", 1))
    if sequence_geometry.physical_sequence_length != geometry["S"]:
        raise ValueError("Direct compiler geometry differs from the prepared collation envelope")
    if config.use_tt and sequence_geometry.pad_to_multiple_of != 1:
        if config.max_length != sequence_geometry.logical_sequence_length:
            raise ValueError("Direct numerical owner differs from the prepared logical ceiling")
        config._tt_native_sequence_padding_multiple = sequence_geometry.pad_to_multiple_of
    resume = request.get("resume")
    initial = resume["initial_optimizer_step"] if resume else 0
    boundaries = request.get("direct_evaluation_boundaries", ())
    initial_evaluation = any(update == 0 for update, _ in boundaries)
    evaluation = request.get("terminal_evaluation_frames") is not None and (
        not initial_evaluation or any(update > 0 for update, _ in boundaries))
    evaluation_record_after = request.get("direct_evaluation_record_after")
    accumulation = args.gradient_accumulation_steps
    rates = None
    if scheduled_optimizer_requested(args):
        from tt_finetune.worker import _scheduler_values

        rates, _ = _scheduler_values(args, args.max_steps)
        rates = rates[:args.max_steps]
    elif direct_optimizer_uses_typed_inputs(args, adapter_type=config.adapter_type,
            use_dora=config.lora_use_dora, lora_plus_ratio=config.lora_plus_lr_ratio,
            lora_dropout=config.lora_dropout, trainable_modules=config.lora_modules_to_save):
        rates = [args.learning_rate] * args.max_steps
    from .direct_inputs import bind_update_cadence, optimizer_microbatch_prefix

    counts = None
    windows = bind_update_cadence(config, request.get("update_cadence"), accumulation, geometry, args.max_steps)
    if accumulation > 1:
        from math import lcm

        period = len(windows) if rates is not None else lcm(len(windows), 2)
        variable = len(set(windows)) > 1
        minimum = len(windows) + 2 if evaluation else period + 2
        # Training can execute a strict prefix of a proven recurrent plan.
        # Evaluation still needs its actual completion body for recording.
        if variable and (period > 64 or evaluation and args.max_steps - initial < minimum):
            raise ValueError("Direct optimizer windows exceed the original recurring scheduler scope")
        witnesses = 2 + 3 * period if variable else 5
        if evaluation and any(count != accumulation for count in windows):
            if (type(evaluation_record_after) is not int
                    or not minimum <= evaluation_record_after <= args.max_steps - initial):
                raise ValueError("Direct evaluation needs a recurring optimizer completion frontier")
            # End the symbolic graph at the same window phase as recording.
            if variable:
                witnesses += (evaluation_record_after - witnesses) % period
        counts = [windows[(initial + i) % len(windows)] for i in range(witnesses)]
    optimizer_state = None
    if resume:
        clock = optimizer_microbatch_prefix(windows, initial)
        if "typed_optimizer_layout" in resume:
            optimizer_state = load_direct_typed_state(resume, accumulation=accumulation, expected_micro_step=clock)
        else:
            optimizer_state = load_direct_packed_state(
                resume, expected_dtype="FP32" if config.adapter_type == "ia3" or config.lora_dropout > 0 else "BF16",
                accumulation=accumulation, expected_micro_step=clock)
    from .source_rng import configure_source_environment, input_decoder_clock, source_scope

    stochastic = request.get("original_stochastic_preparation")
    if stochastic is not None:
        environment = dict(os.environ)
        configure_source_environment(environment, stochastic)
        if environment["XLA_RNG_BIT_GENERATOR"] != os.environ.get("XLA_RNG_BIT_GENERATOR"):
            raise ValueError("Direct stochastic compiler is missing its original process generator")
    scope = (source_scope(input_decoder=input_decoder_clock(config.model_name, geometry))
             if stochastic is not None else nullcontext())
    softcap_workspace_pressure = None
    if "softcap_workspace_retry" in request:
        softcap_workspace_pressure = checked_softcap_workspace_pressure(request["softcap_workspace_retry"])
        if softcap_workspace_pressure is None:
            raise ValueError("The original softcap memory alternative lost its allocator evidence")
    public_bf16_loss_pressure = None
    if "public_bf16_loss_retry" in request:
        public_bf16_loss_pressure = checked_public_bf16_loss_pressure(request["public_bf16_loss_retry"])
        if public_bf16_loss_pressure is None:
            raise ValueError("Stock BF16 loss reconsideration lost its allocator evidence")
    with scope:
        (embedding, head_weight, norm_weight, packed, architecture, compiled, initializers,
         exports, updates, timing, backing, head_role) = _compile_graph(
            config, args, geometry, directory, plugin=request["plugin"], tools=request["tools"],
            allocator=read_allocator_observation(request["allocator"]),
            original_retention="retention_tools" in request,
            runtime_digest=request["runtime_contract"]["runtime"]["sha256"],
            initial_step=initial, optimizer_state=optimizer_state, evaluation=evaluation, learning_rates=rates,
            microbatch_counts=counts, evaluation_record_after=evaluation_record_after,
            initial_microstep=resume["initial_micro_step"] if resume else 0,
            selected_adapter=request.get("selected_adapter"), initial_evaluation=initial_evaluation,
            bounded_loss=request.get("bounded_loss"),
            plain_batched=request.get("plain_batched_public_logits", False),
            softcap_workspace_pressure=softcap_workspace_pressure, public_bf16_loss_pressure=public_bf16_loss_pressure)
    evaluations = {name: exports[name] for name in ("initial_heldout", "heldout") if name in exports}
    if evaluations:
        private_regions = {region for item in evaluations.values() for region in item["regions"]}
        compiled = {name: region for name, region in compiled.items() if name not in private_regions}
    now = monotonic()
    metadata = dict(format="tt_finetune_resident_adamw_v1",
        semantic_fingerprint=architecture.semantic_fingerprint, rank=geometry["R"],
        batch_size=geometry["B"], sequence_length=geometry["S"])
    if packed.abi_version == "plural_typed_matrix_parameters_v1":
        layout = dict(source_typed_optimizer_lanes=packed.terminal_layout().document(),
                      optimizer_metadata=metadata,
                      source_state_precision_contract="ORIGINAL_DISTINCT_PARAMETER_PRECISION_LANES_V1")
    else:
        pages = packed.trainable_pages
        layout = packed_state_layout(packed, shape=(3 * pages.shape[0], pages.shape[1]), dtype=pages.dtype,
                                     itemsize=pages.element_size(), metadata=metadata)
    if "ordinal_inputs" in exports:
        controller = exports["ordinal_inputs"]
        rng = {key: controller[key] for key in ("rng_contract", "seed", "consumer_signature")}
        # The immutable resume digest binds the RNG owner independently of the
        # absolute position. The checkpoint writer publishes its actual clock.
        initial_microstep = resume["initial_micro_step"] if resume else 0
        if resume and resume["dropout_state"] != dict(rng, microstep=initial_microstep):
            raise ValueError("The saved dropout RNG does not match the direct input owner and clock")
        layout["optimizer_metadata"]["dense_dropout_state"] = dict(rng, microstep=0)
    if request.get("checkpoint_files"):
        resume_digest = direct_packed_resume_digest(layout=layout, request=request,
                                                   compiler_options=timing["original_compiler_options"],
                                                   learning_rates=rates)
        if resume and resume_digest != resume["native_packed_resume_digest"]:
            raise ValueError("Direct checkpoint model, optimizer policy or packed lane layout differs")
        layout["optimizer_metadata"]["native_packed_resume_digest"] = resume_digest
    elif resume:
        raise ValueError("Direct resume requires the original model's pinned file contents")
    optimizer_schedule = None if rates is None else dict(initial=initial, learning_rates=rates)
    sealed, selected, regions, losses, recurrence = _bind_graph(compiled, initializers, exports, updates,
        embedding=embedding, head_weight=head_weight, norm_weight=norm_weight, packed=packed,
        backing=backing, geometry=geometry, steps=args.max_steps-initial, phase_timings=timing,
        head_role=head_role, sequence_geometry=sequence_geometry, optimizer_state=optimizer_state,
        optimizer_schedule=optimizer_schedule, scheduled_state_layout=layout, accumulation=accumulation)
    descriptor_started = monotonic()
    counter = (None if optimizer_schedule is not None else
               describe_direct_counter(compiled, updates, initializers, initial_step=initial))
    timing["counter_and_state_descriptor_seconds"] = monotonic() - descriptor_started
    timing["compiler_ports_and_initialization_seconds"] = monotonic() - now
    checkpointing = exports.get("native_gradient_checkpointing")
    if args.gradient_checkpointing and checkpointing is None:
        raise ValueError("The compiled numerical graph lacks its requested checkpointing owner")
    replay = exports.get("original_dense_replay_memory")
    if replay is not None:
        from tt_finetune.text_data.core import write_json
        from .structural import pin

        replay_path = directory / "ORIGINAL_DENSE_REPLAY_MEMORY.json"
        write_json(replay_path, replay, overwrite=False)
        replay = pin(replay_path)
    plain_loss_workspace = None
    if "original_plain_batched_memory" in timing:
        from .structural import pin, read

        report = timing["original_plain_batched_memory"]
        if pin(report["path"]) != report:
            raise ValueError("The original plain batched physical loss estimate changed")
        plain_loss_workspace = read(report["path"])["public_logits_loss_storage"][str(geometry["S"])]
    return dict(fragment=sealed, updates=selected, regions=regions, losses=losses,
                recurrence=recurrence, counter=counter, state_layout=layout,
                kernel_factory_dependencies=timing.get("original_dense_kernel_factories", {}).get("sources", []),
                plain_loss_workspace=plain_loss_workspace,
                checkpoint_retention=timing["checkpoint_retention"],
                original_retention_interface=timing["original_retention_interface"],
                original_frozen_static_upload_order=timing.get("original_frozen_loss", {})
                    .get("actual_frozen_owner_selected") is True,
                **({"original_dense_replay_memory": replay} if replay is not None else {}),
                **({FIELD: exports[FIELD]} if FIELD in exports else {}),
                **({"native_gradient_checkpointing": checkpointing} if checkpointing is not None else {}),
                **{name: item["lowered"] for name, item in evaluations.items()}), timing


def _numerical_graph(request, directory, args):
    from types import SimpleNamespace
    from tt_finetune.runtime.native_checkpoint_identity import local_checkpoint_files
    from .direct_graph_cache import graph_entry, load_graph, publish_graph
    from .direct_inputs import bind_lookup_horizon

    cache = request.get("numerical_cache")
    steps = args.max_steps - (request.get("resume") or {}).get("initial_optimizer_step", 0)
    now = monotonic()
    if cache is None:
        graph, timing = _prepare_numerical_graph(request, directory, args)
        return graph, dict(timing, numerical_graph_cache_hit=False,
                           numerical_graph_cache_reason="external_model_code")
    contract = cache["contract"]
    with graph_entry(cache["path"], contract) as entry:
        graph, reason = load_graph(entry, contract)
        lookup_seconds = monotonic() - now
        if graph is not None:
            graph["fragment"] = bind_lookup_horizon(graph["fragment"], directory=directory,
                geometry=request["geometry"], steps=steps)
            return graph, dict(numerical_graph_cache_hit=True, numerical_graph_cache_reason=reason,
                numerical_graph_cache_lookup_seconds=lookup_seconds,
                compiler_invocations=0, symbolic_graph_seconds=0.0, compiler_seconds=0.0,
                checkpoint_retention=graph["checkpoint_retention"],
                original_retention_interface=graph["original_retention_interface"])
        graph, timing = _prepare_numerical_graph(request, directory, args)
        now = monotonic()
        checkpoint = SimpleNamespace(name_or_path=request["model_config"]["model_name"], trust_remote_code=False)
        if local_checkpoint_files(checkpoint, logical_paths=True) != contract["checkpoint"]:
            raise ValueError("Model checkpoint files changed during direct graph preparation")
        publish_graph(entry, contract, directory / "NUMERICAL_GRAPH.json", graph)
        return graph, dict(timing, numerical_graph_cache_hit=False, numerical_graph_cache_reason=reason,
            numerical_graph_cache_lookup_seconds=lookup_seconds,
            numerical_graph_cache_publish_seconds=monotonic()-now)


def emit_prepared_graph(request_path):
    """HOST worker. Wait only for the exact original leased counter receipt."""
    from tt_finetune.errors import TTUnsupportedGeometryError
    from tt_finetune.text_data.core import write_json
    from .launch import host_graph_preparation
    from .memory_policy import IncompatibleCompiledMemoryScope
    from .original_optimizer_loader import original_scope
    from .request import CandidateDeclined
    from .structural import pin, read

    request = read(request_path)
    def record(decline):
        write_json(Path(request_path).parent / "CANDIDATE_DECLINE.json",
            dict(request=pin(request_path), **decline.to_dict()), overwrite=False)

    try:
        with (host_graph_preparation(request["profile"]) as wait,
              original_scope(request.get("original_optimizer_resources"))):
            return _emit_prepared_graph(request_path, host_wait_seconds=wait)
    except TTUnsupportedGeometryError as error:
        record(CandidateDeclined("direct", "graph_preparation", "numerical_contract", str(error)))
        raise
    except CandidateDeclined as decline:
        record(decline)
        raise
    except IncompatibleCompiledMemoryScope as error:
        if error.resource_kind is not None:
            record(CandidateDeclined("full_step_resident", "physical_plan", error.resource_kind,
                                     str(error), evidence=error.evidence))
        raise


def _emit_prepared_graph(request_path, *, host_wait_seconds=0):
    from tt_finetune._runtime_bootstrap import activate_bundled_runtime

    activate_bundled_runtime()
    from tt_finetune.config import TrainingArguments
    from tt_finetune.text_data.core import write_json

    from .direct_counter import bind_qualified_counter, prepare_optimizer_completion_anchor
    from .direct_placement import bind_direct_placement
    from .direct_schedule import emit_direct_schedule
    from .probe import WORKER_TOPOLOGY, read_allocator_worker_topology
    from .structural import pin, read

    if Path("/dev/tenstorrent").exists():
        raise RuntimeError("Direct compilation requires a HOST namespace without accelerator access")
    request_path = Path(request_path).resolve(strict=True)
    request = read(request_path)
    descriptor = request["system_descriptor"]
    if descriptor != pin(os.environ["TT_COMPILE_ONLY_SYSTEM_DESC"]):
        raise ValueError("Direct compilation requires the leased card's pinned descriptor")
    args = TrainingArguments.from_dict(request["training"])
    geometry = request["geometry"]
    steps = args.max_steps - (request.get("resume") or {}).get("initial_optimizer_step", 0)
    job = request_path.parent
    directory = job / "prepared"
    directory.mkdir()
    graph, timing = _numerical_graph(request, directory, args)
    timing["host_graph_admission_wait_seconds"] = host_wait_seconds
    sealed, recurrence, counter = (graph[field] for field in ("fragment", "recurrence", "counter"))
    write_json(job / "COUNTER.json", counter, overwrite=False)
    before_counter = monotonic()
    while not (job / "COUNTER_RESULT.json").is_file():
        if monotonic() - before_counter > 180:
            raise TimeoutError("Original leased compiler counter did not complete")
        sleep(.2)
    receipt = read(job / "COUNTER_RESULT.json")
    if counter is None:
        if receipt != {"owner": "typed_optimizer_data_inside_training_body"}:
            raise ValueError("Scheduled AdamW was bound to an external numerical counter")
        anchor = prepare_optimizer_completion_anchor(directory / "counter")
        qualified = None
    else:
        anchor = None
        qualified = bind_qualified_counter(counter, receipt=receipt["resource"], qualification_key=receipt["key"])
    timing["counter_wait_and_binding_seconds"] = monotonic() - before_counter
    start = monotonic()
    training = request["training"]
    original_frozen_static_upload_order = (graph.get("original_frozen_static_upload_order") is True
        and request.get("resume") is None
        and training["save_strategy"] == "none" and training["eval_strategy"] == "none"
        and training["gradient_accumulation_steps"] == 1
        and not any(name in graph for name in ("heldout", "initial_heldout")))
    schedule = emit_direct_schedule(sealed, graph["regions"], updates=graph["updates"], recurrence=recurrence,
        initialization=sealed["blocks"]["initialization"], update_creators=sealed["update_creators"],
        losses=graph["losses"], qualified_counter=qualified, emit_physical_boundaries=True,
        scheduled_state_layout=graph["state_layout"] if anchor is not None else None,
        defer_optimizer_scratch=original_frozen_static_upload_order)
    if anchor is not None:
        schedule.update(scalar_module=anchor, optimizer_data_inputs=sealed["optimizer_data_inputs"],
                        decay_factory=None)
    if "heldout" in graph or "initial_heldout" in graph:
        from .direct_evaluation import plan_heldout_owners

        for name in ("initial_heldout", "heldout"):
            if name in graph:
                sealed, schedule = plan_heldout_owners(sealed, schedule, graph[name])
    workers = read_allocator_worker_topology(request["allocator"], compiler_descriptor=descriptor)
    if workers is not None:
        # The optimized logical-program identity covers this schedule input.
        schedule[WORKER_TOPOLOGY] = workers
    timing["logical_schedule_emission_seconds"] = monotonic() - start
    # The original reset proof pairs the first body with the steady body.
    # Shorter runs with a steady body use the same finite lifetime contract.
    finite_reset_horizon = (2 <= steps <= 24 and request.get("resume") is None
        and training["save_strategy"] == "none" and training["eval_strategy"] == "none"
        and not any(name in graph for name in ("heldout", "initial_heldout"))
        and "original_physical_row_major_epoch_reset_targets_v1" in request["runtime_contract"]["runtime_capabilities"]
        and "original_physical_epoch_disjoint_reset_target_reuse_v2" in request["runtime_contract"]["runtime_capabilities"])
    from .original_runtime_authority import DIRECT_PAGED_CAPABILITY

    allow_original_paged = (request.get("resume") is None
        and training["gradient_accumulation_steps"] == 1
        and training["save_strategy"] == "none" and training["eval_strategy"] == "none"
        and not any(name in graph for name in ("heldout", "initial_heldout"))
        and DIRECT_PAGED_CAPABILITY in request["runtime_contract"]["runtime_capabilities"])
    program, calibration = bind_direct_placement(sealed, schedule, recurrence, directory=directory,
        steps=steps, tools=request["tools"], profile=request["profile"], phase_timings=timing,
        numerical_cache=request.get("numerical_cache"),
        retention_tools=request.get("retention_tools") if graph["original_retention_interface"] else None,
        resume=request.get("resume"), original_finite_streamed_reset_horizon=finite_reset_horizon,
        allow_original_paged=allow_original_paged,
        compiler_descriptor=descriptor,
        runtime_capabilities=request["runtime_contract"]["runtime_capabilities"],
        original_frozen_static_upload_order=original_frozen_static_upload_order,
        isolated_runtime=args.runtime_mode == "isolated")
    input_semantics = sealed["input_semantics"]
    if "training_attention_mask" in request:
        if request["training_attention_mask"] != "right_padding_causal":
            raise ValueError("Direct training needs the static right-padded causal input contract")
        # The compiled causal graph already implements the fixed tile envelope.
        # Prepared inputs validate the actual masks, positions and ignored labels.
        input_semantics = dict(input_semantics, attention_mask="right_padding_causal")
    prepared = _publish_physical_graph(program, graph["state_layout"], input_semantics,
                                       request=request, directory=directory, timing=timing,
                                       numerical_graph=graph)
    prepared["timings"]["original_physical_planning_seconds"] = monotonic() - start
    if calibration is not None and prepared["execution_mode"] == "full_step_resident":
        prepared["retention_calibration"] = calibration
    write_json(job / "PREPARATION.json", prepared, overwrite=False)


def _publish_physical_graph(program, layout, input_semantics, *, request, directory, timing,
                            numerical_graph=None):
    from tt_finetune.text_data.core import write_json
    from tt_finetune.runtime.native_qualified_sdk_repairs import FIELD
    from .assembly import finish_physical_plan
    from .planning import _ordered_blocks_identity
    from .preparation_lifetimes import (
        encode_direct_lifetimes, prepare_direct_dense_epoch_targets, prepare_direct_streamed_epoch_targets,
    )
    from .source_prefix_initialization import prepare_direct_dense_prefixes, prepare_direct_paged_prefix
    from .structural import pin

    physical_started = monotonic()
    has_evaluation = numerical_graph is not None and any(
        name in numerical_graph for name in ("heldout", "initial_heldout"))
    geometry = request["geometry"]
    runtime = request["runtime_contract"]["runtime"]
    program["model"] = request["model"]
    if "original_optimizer_resources" in request:
        program["original_optimizer_resources"] = request["original_optimizer_resources"]
    if numerical_graph is not None and "native_gradient_checkpointing" in numerical_graph:
        program["native_gradient_checkpointing"] = numerical_graph["native_gradient_checkpointing"]
    if numerical_graph is not None and FIELD in numerical_graph:
        program[FIELD] = numerical_graph[FIELD]
    resume = request.get("resume")
    if resume is not None:
        from .direct_inputs import update_window_counts

        program["resume_identity"] = resume
        program["initial_optimizer_step"] = resume["initial_optimizer_step"]
        key = "initial_optimizer_cells" if "typed_optimizer_layout" in resume else "initial_optimizer_cell"
        program["direct_optimizer_resume"] = {
            "native_packed_resume_digest": layout["optimizer_metadata"]["native_packed_resume_digest"],
            key: program["direct_physical_boundaries"][key],
        }
        if "input_window_variants" in program:
            training = request["training"]
            program["direct_optimizer_resume"]["absolute_window_counts"] = list(update_window_counts(
                request.get("update_cadence"), training["gradient_accumulation_steps"], geometry,
                finite_horizon=training["max_steps"]))
    if "input_geometry" in request:
        program["input_geometry"] = request["input_geometry"]
    training = request["training"]
    recorded = program.get("source_HOST_creation_lowering", {}).get("original_paged_recorded_Full")
    if recorded is not None:
        from .original_runtime_authority import matches_recorded_paged_runtime

        if not matches_recorded_paged_runtime(program, request["runtime_contract"], recorded):
            raise ValueError("Original paged prefix requires independently admitted current runtime")
        program = prepare_direct_paged_prefix(program, directory=directory / "original-direct-paged-prefix")
    else:
        program = prepare_direct_dense_prefixes(program, observation=request["allocator"],
            runtime_contract=request["runtime_contract"], directory=directory,
            replay_memory=(numerical_graph or {}).get("original_dense_replay_memory"))
        program = prepare_direct_streamed_epoch_targets(program, runtime_contract=request["runtime_contract"],
            observation=request["allocator"], directory=directory / "original-epoch-reset-targets")
        if (resume is None and not has_evaluation and training["save_strategy"] == "none"
                and training["eval_strategy"] == "none"
                and not (numerical_graph or {}).get("original_dense_replay_memory")):
            program = prepare_direct_dense_epoch_targets(program, runtime_contract=request["runtime_contract"],
                observation=request["allocator"], directory=directory / "original-epoch-reset-targets")
    template, state = directory / "PROGRAM.json", directory / "STATE_LAYOUT.json"
    layout = dict(layout, optimizer_metadata=dict(layout["optimizer_metadata"]))
    scope = program["direct_placement_scope"]
    layout["optimizer_metadata"]["physical_plan_fingerprint"] = _ordered_blocks_identity(scope)[:24]
    if "source_typed_optimizer_lanes" in layout:
        from tt_finetune.runtime.native_adapter_geometry import source_adapter_geometry
        from tt_finetune.runtime.native_plural_terminal import bind_direct_states

        write_json(state, layout, overwrite=False)
        bind_direct_states(program, state)
        if geometry["R"] is None:
            program["adapter_geometry"] = source_adapter_geometry(state, None)
    elif "optimizer_data_inputs" in program and (geometry["R"] is None or "ordinal_inputs" in program):
        from tt_finetune.runtime.native_adapter_geometry import source_adapter_geometry
        from tt_finetune.runtime.native_state_dtype import source_state_precision

        write_json(state, layout, overwrite=False)
        if geometry["R"] is None:
            program["adapter_geometry"] = source_adapter_geometry(state, None)
        program["source_optimizer_state_contract"] = dict(source_state_precision(layout),
                                                          source_layout=pin(state))
    program = finish_physical_plan(program, runtime=runtime, runtime_contract=request["runtime_contract"],
        geometry=dict(R=geometry["R"], B=geometry["B"], actual_S=geometry["S"], physical_S=geometry["S"]),
        source_root=directory, directory=directory, metadata_helper=request["tools"]["helpers"]["metadata"],
        preparation_profile=request["profile"], allocator_preflight=request["allocator"], staged_pressure=None,
        invocation_steps=request.get("native_invocation_steps"))
    timing["physical_mode_placement_and_transport_policy_seconds"] = monotonic() - physical_started
    loss_workspace = request.get("original_public_logits_workspace_admission")
    if (loss_workspace is not None and program["device_schedule"]["mode"] == "full_step_resident"
            and "experimental_owned_forward" in program):
        from .probe import read_allocator_observation

        original = (numerical_graph or {}).get("plain_loss_workspace")
        loss_keys = {
            "physical_batch_size": "batch", "physical_sequence": "sequence",
            "vocabulary_size": "vocabulary", "private_loss_plane_reserve_bytes": "private_loss_plane_reserve_bytes",
        }
        if (not request.get("plain_batched_public_logits") or original is None
                or original.get("contract") != "BF16_public_logits_cached_mask_arange_reshape_mapping_v1"
                or any(original[key] != loss_workspace[field] for key, field in loss_keys.items())):
            raise ValueError("Full Resident loss admission differs from the linked numerical owner")
        banks = read_allocator_observation(request["allocator"])["bank_count"]
        program["original_public_logits_workspace_admission"] = dict(loss_workspace, banks=banks)
    if "source_optimizer_state_contract" in program and program["direct_placement_scope"] != scope:
        raise ValueError("Physical placement changed the sealed optimizer ownership scope")
    if not has_evaluation and recorded is None:
        from .original_large_upload_lifetimes import prepare as prepare_large_upload_lifetimes
        from .preparation_lifetimes import prepare_direct_frozen_recorded_ownership

        start = monotonic()
        program = prepare_large_upload_lifetimes(program, directory=directory)
        timing["original_large_upload_retirement_seconds"] = monotonic() - start
        if request["training"]["save_strategy"] == "none":
            start = monotonic()
            program = prepare_direct_frozen_recorded_ownership(program, directory=directory)
            timing["original_frozen_recorded_retirement_seconds"] = monotonic() - start
    start = monotonic()
    program = encode_direct_lifetimes(program)
    timing["physical_lifetime_encoding_seconds"] = monotonic() - start
    if has_evaluation:
        from .direct_evaluation import prepare_terminal_evaluation

        start = monotonic()
        program = prepare_terminal_evaluation(program, numerical_graph, request=request, directory=directory)
        timing["terminal_evaluation_planning_seconds"] = monotonic() - start
    from .direct_static_tile import bind_fixed_pressure_clock, prepare as prepare_static_tile
    from .original_rms_row_replicas import prepare as prepare_RMS_replicas

    start = monotonic()
    program = bind_fixed_pressure_clock(program)
    program = prepare_static_tile(program, directory=directory / "original-static-tile-initialization",
        runtime_capabilities=request["runtime_contract"]["runtime_capabilities"])
    timing["original_static_tile_initialization_seconds"] = monotonic() - start
    start = monotonic()
    program = prepare_RMS_replicas(program, directory=directory / "original-RMS-replicas",
        metadata_helper=request["tools"]["helpers"]["metadata"])
    timing["original_RMS_row_replica_seconds"] = monotonic() - start
    start = monotonic()
    if "source_optimizer_state_contract" not in program:
        layout["optimizer_metadata"]["physical_plan_fingerprint"] = _ordered_blocks_identity(
            program["direct_placement_scope"])[:24]
        write_json(state, layout, overwrite=False)
    write_json(template, program, overwrite=False)
    template_identity, state_identity = pin(template), pin(state)
    timing["physical_artifact_publish_seconds"] = monotonic() - start
    return dict(template=template_identity, state_layout=state_identity, timings=timing, source_updates=0,
                execution_mode=program["device_schedule"]["mode"], input_semantics=input_semantics)


def emit_repriced_graph(request_path, evidence_path):
    """Finish the original physical plan from the same invocation's Native observation."""
    from .launch import host_graph_preparation
    from .original_optimizer_loader import original_scope
    from .structural import read

    request = read(request_path)
    with (host_graph_preparation(request["profile"]),
          original_scope(request.get("original_optimizer_resources"))):
        return _emit_repriced_graph(request_path, evidence_path)


def _verify_retention_runtime(request, worker, evidence, actual, steps):
    """Bind the allocator observation to the same controller selected at launch."""
    from .deferred_sdk import FIELD, worker_builds
    from .optimization import checked_reference
    from .structural import pin, read

    profile = request["profile"]
    expected = request["runtime_contract"]["runtime"]
    manifest = read(checked_reference(worker["binding"])["path"])
    if manifest["runtime"] != expected:
        raise ValueError("Retention binding differs from the requested base runtime")
    builds = worker_builds(profile, manifest, worker)
    approval = None
    if builds is not None:
        launch = dict(path=profile["profile_path"], sha256=profile["profile_sha256"])
        if worker["launch_profile"] != launch or read(checked_reference(launch)["path"])[FIELD] != profile[FIELD]:
            raise ValueError("Retention worker selected a different recording group")
        output = Path(worker["output"])
        decision = read(output / "recording" / "DECISION.json")
        recording = decision["recording"]
        expected = builds["physical"]["runtime"]
        if (Path(evidence["observation"]["path"]) != output / "execution" / "native_program_metrics.json"
                or decision["builds"] != profile[FIELD]
                or decision["request_sha256"] != evidence["request"]["sha256"]
                or decision["steps"] != steps or decision["program"] != actual["program"]
                or recording["inputs_sha256"] != worker["inputs"]["sha256"]
                or recording["controller_sha256"] != expected["sha256"]
                or pin(output / "recording" / "bound" / "APPROVED.json") != checked_reference(recording)):
            raise ValueError("Retention recording does not match its verified invocation")
        approval = read(recording["path"])
        if (approval["program_sha256"] != actual["program"]["sha256"]
                or approval["inputs_sha256"] != recording["inputs_sha256"] or approval["steps"] != steps):
            raise ValueError("Retention workspace approval differs from the calibration program")
    if actual["runtime"] != expected:
        raise ValueError("Retention observation used a different physical runtime")
    return approval


def _emit_repriced_graph(request_path, evidence_path):
    from tt_finetune.text_data.core import write_json
    from .direct_placement import prepare_direct_owners
    from .direct_retention_planning import reprice_retention
    from .optimization import checked_reference
    from .original_decoder_retention import apply_direct_retention
    from .probe import read_allocator_observation
    from .runtime import verify_prelaunch_allocation_observation
    from .structural import pin, read

    if Path("/dev/tenstorrent").exists():
        raise RuntimeError("Original retention selection requires the HOST-only namespace")
    started = monotonic()
    request = read(request_path)
    job = request_path.parent
    prepared = read(job / "PREPARATION.json")
    evidence = read(evidence_path)
    worker = read(checked_reference(evidence["request"])["path"])
    resume = request.get("resume")
    if (worker["context"].get("observe_prelaunch_allocations") is not True
            or worker["resume"] != (resume["checkpoint"]["path"] if resume else False)):
        raise ValueError("Original retention requires its same-Fit allocation-only observation")
    steps = request["training"]["max_steps"] - (resume["initial_optimizer_step"] if resume else 0)
    observed_path = Path(checked_reference(evidence["observation"])["path"])
    observation = read(observed_path)
    actual = observation["prepared_program_worker"]
    device = worker["context"]["device"]
    allocator = read_allocator_observation(request["allocator"])
    approval = _verify_retention_runtime(request, worker, evidence, actual, steps)
    if (allocator["device_identity"][1] != Path(device).name
            or actual["program"]["template"] != prepared["template"]
            or actual["prepared_input_frames"] != steps
            or actual["retained_python_input_frames_after_runtime_return"] != 0
            or observation["worker_status"] != "allocation_observed"):
        raise ValueError("Original retention observation differs from the actual compiled request")
    verify_prelaunch_allocation_observation(observation, steps=steps, device=device,
        committed_bytes=(observed_path.parent / "NATIVE_STEP_WORDS.bin").stat().st_size)
    bound = read(checked_reference(actual["program"])["path"])
    component = read(checked_reference(prepared["retention_calibration"])["path"])
    for field in ("options", "variants"):
        component[field] = {choice: {int(key): value for key, value in entries.items()}
                            for choice, entries in component[field].items()}
    proof = read(checked_reference(component["proof"])["path"])
    logical = read(checked_reference(proof["input"])["path"])
    selected, forecast = reprice_retention(observation, bound, logical, component,
                                          binding_identity=actual["program"]["sha256"], approval=approval)
    directory = job / "selected-retention"
    directory.mkdir()
    selection = directory / "RETENTION_PLACEMENT.json"
    write_json(selection, dict(
        observation=evidence["observation"], receipt=pin(evidence_path),
        components=prepared["retention_calibration"],
        selected={str(layer): choice for layer, choice in selected.items()}, forecast=forecast,
    ), overwrite=False)
    program = apply_direct_retention(logical, component["pairs"], component["options"],
        component["variants"], selected, proof=component["proof"], overlays=component["overlays"],
        selection=pin(selection), directory=directory / "original-retention")
    timing = {"original_retention_repricing_and_binding_seconds": monotonic() - started}
    program = prepare_direct_owners(program, directory=directory, phase_timings=timing)
    layout = read(checked_reference(prepared["state_layout"])["path"])
    final = _publish_physical_graph(program, layout, prepared["input_semantics"],
                                    request=request, directory=directory, timing=timing)
    if final["execution_mode"] != prepared["execution_mode"]:
        raise ValueError("Original retention repricing changed the observed execution scope")
    write_json(job / "REPRICED_PREPARATION.json", final, overwrite=False)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2:
        emit_prepared_graph(Path(sys.argv[1]))
    else:
        emit_repriced_graph(*(Path(value) for value in sys.argv[1:]))

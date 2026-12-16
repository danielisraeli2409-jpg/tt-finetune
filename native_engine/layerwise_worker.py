"""Run the original layerwise worker with the selected compiler and memory scope."""

from contextlib import ExitStack
import json
import os
from pathlib import Path


def bind_gradient_window(config, memory, accumulation):
    """Validate the worker clock against the actual selected memory owner."""
    mixed = memory.get("mixed_layerwise")
    streamed = mixed is None and memory.get("dense_layerwise") is None
    reserved_window = memory.get("gradient_window", {}).get("max_microbatches", 1)
    if accumulation != config.gradient_accumulation_steps or accumulation != reserved_window:
        raise ValueError("Layerwise accumulation windows differ from their admitted memory plan")
    if accumulation > 1:
        if not streamed:
            reserve = memory["gradient_window"]
            size = reserve["reserve_bytes"]
            if (size <= 0 or size != sum(reserve["storage"].values())
                    or size >= memory["guarded_dram_bytes"]):
                raise ValueError("Dense accumulation workspace is inconsistent")
            config._tt_native_dense_gradient_window = reserve
            if mixed is not None:
                config._tt_native_mixed_layerwise_budget_bytes -= size
            elif memory["estimated_peak_bytes"] + size > memory["dense_layerwise"]["guarded_dram_bytes"]:
                raise ValueError("Dense gradient window exceeds its available memory")
        config._tt_native_accumulation_candidate = True
        config._tt_native_layerwise_gradient_accumulation_steps = accumulation


def prepared_dataset_factory(selection, original):
    import torch
    from tt_finetune.runtime.native_input_tape import digest
    from tt_finetune.runtime.native_prepared_worker_data import bind_prepared_worker_data
    from tt_finetune.runtime.native_update_windows import validate_windows

    batches = selection["staged_batches"]
    windows = selection["update_windows"]
    evaluation = selection.get("evaluation")
    checkpoint_cursors = selection["checkpoint_cursors"]
    for item in filter(None, (batches, windows, evaluation, checkpoint_cursors)):
        if digest(Path(item["path"])) != item["sha256"]:
            raise ValueError("Original layerwise input changed before launch: " + item["path"])
    frames = torch.load(batches["path"], map_location="cpu", weights_only=True)
    window_data = json.loads(Path(windows["path"]).read_text())
    updates = validate_windows(window_data, frame_count=len(frames))
    eval_frames = torch.load(evaluation["path"], map_location="cpu", weights_only=True) if evaluation else []
    sequences = selection.get("physical_sequences", ())
    if not sequences and "input_geometry" in selection:
        fixed = (selection["loss"]["batch"], selection["loss"]["sequence"])
        if any(tuple(frame["input_ids"].shape) != fixed for frame in (*frames, *eval_frames)):
            raise ValueError("Layerwise fixed frames differ from the prepared padded geometry")
        planned_sequences = (fixed[1],)
    else:
        planned_sequences = sequences
    if sequences:
        tails = {tuple(shape) for shape in selection.get("tail_geometries", ())}
        admitted = {(selection["loss"]["batch"], s) for s in sequences} | tails
        observed = {tuple(frame["input_ids"].shape) for stream in (frames, eval_frames) for frame in stream}
        if (sequences != selection["memory"]["physical_sequences"]
                or max(sequences) != selection["loss"]["sequence"] or not observed <= admitted):
            raise ValueError("Layerwise prepared buffers differ from their admitted geometry roster")
    epoch_frames = {}
    for window in updates:
        epoch_frames.setdefault(window.epoch, []).extend(window.frame_indices)
    dataset = bind_prepared_worker_data(
        original, frames=frames, epoch_frames=epoch_frames, windows=updates,
        window_data=window_data, data_plan=selection["data_plan"],
        eval_frames=eval_frames, evaluation=evaluation, planned_sequences=planned_sequences)
    return dataset, updates, window_data["gradient_accumulation_steps"]


def prepared_checkpoints(selection, updates):
    """Bind each staged cursor to the clocks the actual worker must complete."""
    document = json.loads(Path(selection["checkpoint_cursors"]["path"]).read_text())
    initial, micro = selection["initial_step"], selection["initial_micro_step"]
    previous = selection["resume"]["prepared_data"]["cursor"] if selection["resume"] else None
    snapshots = {}
    for window, cursor in zip(updates, document["cursors"], strict=True):
        if (cursor["fingerprint"] != selection["data_plan"] or cursor["epoch"] != window.epoch
                or (previous is not None and window.epoch not in (previous["epoch"], previous["epoch"] + 1))):
            raise ValueError("Layerwise checkpoint cursor differs from the admitted input sequence")
        offset = previous["batch_cursor"] if previous is not None and previous["epoch"] == window.epoch else 0
        if cursor["batch_cursor"] != offset + window.divisor:
            raise ValueError("Layerwise checkpoint cursor differs from its actual microbatch window")
        step = initial + window.update
        micro += window.divisor
        snapshots[step] = dict(schema="tt-native-prepared-data-v1", data_plan=selection["data_plan"],
            input_contract=document["input_contract"], cursor=cursor,
            completed_optimizer_updates=step, completed_microbatches=micro)
        previous = cursor
    return snapshots


def main():
    from tt_finetune.errors import NativeNumericalOwnerDeclined
    from tt_finetune.runtime.native_clip_l1_capacity import bound_source_clip_l1_budget, grouped_clip_l1_scope
    from tt_finetune.runtime.native_input_tape import digest
    from tt_finetune.runtime.native_runtime_artifact import require_inherited_native_lease
    from tt_finetune.runtime.native_source_bootstrap import register_qualified_source_plugin
    from tt_finetune.runtime.public_bf16_nll_batched_memory import layerwise_vjp_budget_scope
    from tt_finetune.runtime.public_bf16_nll_storage import POLICY_ENV
    from tt_finetune.kernels.original_ordered_attention.selection import bound_ordered_attention
    from tt_finetune.runtime.streamed_activation_policy import streamed_swiglu_backward_scope
    from tt_finetune.runtime.streamed_batch_attention import batch_attention_grouped_transport_scope
    from tt_finetune.runtime.streamed_norm_seed import streamed_norm_seed_scope
    from tt_finetune.runtime.streamed_phase_attribution import phase_attribution
    from tt_finetune.runtime.streamed_checkpoint_retention import checkpoint_retention_scope
    from tt_finetune.runtime.streamed_memory_admission import (
        plan_layerwise_phase_owners, streamed_layerwise_causal_edge_scope,
    )
    from tt_finetune.kernels.tt_lang_query_chunk_execution import (
        QueryChunkExecutionPolicy, query_chunk_execution_scope,
    )
    from .compile_context import bound_options
    from .layerwise import scheduled_optimizer_requested
    from .structural import pin, read

    path = Path(os.environ["TT_FINETUNE_ORIGINAL_LAYERWISE_SELECTION"])
    selection_identity = pin(path)
    selection = json.loads(path.read_text())
    require_inherited_native_lease(selection["lease_descriptors"], selection["lease_paths"])
    if digest(Path(selection["config"])) != selection["config_sha256"]:
        raise ValueError("Original layerwise configuration changed before launch")
    from .bindings import source_fingerprint

    if source_fingerprint() != selection["source_sha256"]:
        raise ValueError("Original layerwise runtime source differs from the selected implementation")
    clip_budget = bound_source_clip_l1_budget(selection.get("clip_l1_source"), selection["data_plan"])
    if clip_budget != selection.get("clip_l1_budget"):
        raise ValueError("Original grouped clipping budget changed before layerwise launch")
    policy = selection["loss"]["policy"]
    mixed = selection["memory"].get("mixed_layerwise")
    dense_buckets = selection["memory"].get("dense_layerwise")
    if mixed is not None and dense_buckets is not None:
        raise ValueError("Layerwise workload has conflicting dense numerical owners")
    streamed = mixed is None and dense_buckets is None
    if streamed:
        if os.environ.get(POLICY_ENV) not in (None, "", policy):
            raise ValueError("Requested loss storage conflicts with the original layerwise schedule")
        os.environ[POLICY_ENV] = policy
    elif policy != "public_logits" or os.environ.get(POLICY_ENV) not in (None, ""):
        raise ValueError("Dense Layerwise requires its original public-logits loss")
    bootstrap = register_qualified_source_plugin(selection)
    (path.parent / "plugin.json").write_text(json.dumps(bootstrap, indent=2) + "\n")

    from tt_finetune import worker
    import torch_xla
    from blacksmith.datasets.torch import dataset_utils
    original_dataset = dataset_utils.get_dataset
    prepared_dataset, updates, accumulation = prepared_dataset_factory(selection, original_dataset)
    checkpoint_inputs = prepared_checkpoints(selection, updates)

    sequence = selection["loss"]["sequence"]
    if streamed:
        numerical = selection["memory"]["static_numerical_selection"]
        expected = numerical["contract"]
        query_policy = QueryChunkExecutionPolicy(**selection["query_chunk_execution"])
        owners = plan_layerwise_phase_owners(
            selection["memory"], retention_capacity_bytes=selection["retained_checkpoint_capacity_bytes"],
            tail_geometries=tuple(map(tuple, selection.get("tail_geometries", ()))))
        if any(selection[name] != owner for name, owner in owners.items()):
            raise ValueError("Original layerwise phase admission changed before the worker launch")
        ordered_attention = owners["ordered_attention"]
        norm_seed_plan = owners["streamed_norm_seeds"]
        activation = owners["streamed_swiglu_backward"]
        batch_transport = owners["batch_attention_grouped_transport"]
        retention = owners["retained_checkpoint_plan"]
        from tt_finetune.kernels.tt_lang_two_axis_query_chunk import PHASES

        chunk = numerical["query_chunk_tokens"]
        cache_size = (1 + len(PHASES)) * ((sequence + chunk - 1) // chunk)
    calls = []

    def run(config, **options):
        if "input_geometry" in selection:
            from tt_finetune.runtime.physical_geometry import SequenceGeometry

            inputs = selection["input_geometry"]
            geometry = SequenceGeometry(inputs["logical_sequence_ceiling"], inputs["collation_padding_multiple"])
            if (config.max_length != geometry.logical_sequence_length
                    or not geometry.logical_sequence_length < sequence <= geometry.physical_sequence_length):
                raise ValueError("Layerwise worker differs from its prepared logical and physical input ceiling")
            config._tt_native_sequence_padding_multiple = geometry.pad_to_multiple_of
        if streamed:
            if (not options["require_streamed_memory_contract"]
                    or options["expected_streamed_numerical_contract"] != expected
                    or options["attention_backend"] not in (None, "auto", "safe")):
                raise ValueError("Original layerwise runtime request differs from its selected owner")
            options["attention_backend"] = "safe"
        elif mixed is not None:
            from native_engine import NativeEngine
            from tt_finetune.runtime.dense_mixed_parallel_profile import CONTRACT

            if (mixed["contract"] != CONTRACT or options["require_streamed_memory_contract"]
                    or options["expected_streamed_numerical_contract"] is not None
                    or config.batch_size != selection["loss"]["batch"]
                    or config.do_eval or selection["resume"] is not None):
                raise ValueError("Mixed Layerwise worker does not match its selected contract")
            config._tt_native_mixed_layerwise = CONTRACT
            config._tt_native_mixed_layerwise_budget_bytes = mixed["guarded_dram_bytes"]
            NativeEngine().prepare_kernel_factories()
        else:
            from native_engine import NativeEngine

            if (options["require_streamed_memory_contract"]
                    or options["expected_streamed_numerical_contract"] is not None
                    or config.batch_size != (dense_buckets["batch_size"] if dense_buckets.get("explicit_mask") else 1)
                    or config.batch_size != selection["loss"]["batch"] or config.do_eval or selection["resume"] is not None
                    or dense_buckets["physical_sequences"] != selection["physical_sequences"]
                    or dense_buckets["guarded_dram_bytes"] != selection["memory"]["guarded_dram_bytes"]):
                raise ValueError("Dense Layerwise worker does not match the selected bucket contract")
            config._tt_native_dense_layerwise = dense_buckets
            NativeEngine().prepare_kernel_factories()
        if config.memory_mode == "auto":
            config.memory_mode = "bf16"
        if "enable_const_eval" in selection["compiler_options"] and not selection.get("preserve_model_const_eval"):
            config.enable_const_eval = selection["compiler_options"]["enable_const_eval"]
        initial, horizon = selection["initial_step"], selection["horizon"]
        if (type(horizon) is not int or type(initial) is not int
                or not 0 <= initial < initial + len(updates) <= horizon
                or (config.max_steps is not None and config.max_steps != horizon)):
            raise ValueError("Layerwise update windows differ from the planned optimizer horizon")
        config._tt_native_layerwise_horizon = horizon
        config._tt_native_layerwise_checkpoint_inputs = checkpoint_inputs
        config._tt_native_layerwise_resume = selection["resume"]
        public_output = selection.get("pre_admission_public_output")
        startup_output = None
        if public_output is not None:
            if (initial != 0 or selection["resume"] is not None or mixed is not None
                    or Path(config.project_dir) != Path(public_output)
                    or config.resume_from_checkpoint):
                raise ValueError("Deferred Layerwise output requires a fresh prepared request")
            startup_output = path.parent / "startup"
            options["startup_output"] = startup_output
        if "tail_geometries" in selection:
            config._tt_native_layerwise_tail_geometries = tuple(map(tuple, selection["tail_geometries"]))
        bind_gradient_window(config, selection["memory"], accumulation)
        scheduled = "scheduled_optimizer" in selection["memory"]
        if scheduled_optimizer_requested(config) != scheduled:
            raise ValueError("Layerwise optimizer schedule differs from its admitted memory plan")
        if scheduled:
            from tt_finetune.runtime.native_execution_policy import NativeExecutionPolicy

            optimizer_policy = NativeExecutionPolicy.from_config(config)
            if optimizer_policy.custom_optimizer or optimizer_policy.experimental_fx_fusion:
                raise ValueError("Layerwise scheduled AdamW differs from the admitted optimizer layout")
            config._tt_native_dynamic_optimizer_candidate = True
            config._tt_native_layerwise_scheduled_optimizer = True
        flags = {initial + window.update: window.epoch_end for window in updates}
        if any(type(complete) is not bool for complete in flags.values()):
            raise ValueError("Layerwise epoch policy requires actual prepared cursor boundaries")
        config._tt_native_layerwise_epoch_boundaries = flags
        if initial:
            config._tt_native_resume_data_prepositioned = dict(epoch=updates[0].epoch)
        dataset_utils.get_dataset = prepared_dataset
        try:
            with ExitStack() as scopes:
                if streamed:
                    query_operations = scopes.enter_context(query_chunk_execution_scope(query_policy, operation_cache_size=cache_size))
                    attention_usage = scopes.enter_context(bound_ordered_attention(ordered_attention))
                    norm_seed_usage = scopes.enter_context(streamed_norm_seed_scope(norm_seed_plan))
                    activation_usage = scopes.enter_context(streamed_swiglu_backward_scope(activation))
                    transport_usage = scopes.enter_context(batch_attention_grouped_transport_scope(batch_transport))
                    checkpoint_usage = scopes.enter_context(checkpoint_retention_scope(retention))
                    scopes.enter_context(layerwise_vjp_budget_scope())
                    if selection["memory"].get("host_lookup_only_causal_edges") is True:
                        scopes.enter_context(streamed_layerwise_causal_edge_scope(admitted=True,
                            shared_trainables=bool(selection["memory"].get("shared_bucket_trainable_bank")),
                            reuse_initial_state=bool(selection["memory"].get("initial_state_rotation"))))
                layer_timing = scopes.enter_context(phase_attribution(options["profile_phases"]))
                scopes.enter_context(grouped_clip_l1_scope(clip_budget))
                scopes.enter_context(bound_options(torch_xla, selection["compiler_options"], calls))
                result = worker.run(config, **options)
        except NativeNumericalOwnerDeclined as decline:
            if (selection["initial_step"] == 0 and selection["resume"] is None
                    and not config.resume_from_checkpoint):
                from tt_finetune.text_data.core import write_json

                metrics_path = (startup_output or Path(config.project_dir)) / "training_metrics.json"
                metrics = read(metrics_path)
                events = metrics["startup_profile"]["events"]
                if (metrics["status"] == "failed" and metrics["error"] == str(decline)
                        and events[-1]["stage"] in ("model_loading", "optimizer_setup")
                        and events[-1]["status"] == "started"):
                    write_json(path.with_name("LAYERWISE_NUMERICAL_DECLINE.json"), dict(
                        selection=selection_identity, data_plan=selection["data_plan"],
                        initial_step=selection["initial_step"], reason=str(decline),
                        worker_metrics=pin(metrics_path)), overwrite=False)
            raise
        finally:
            dataset_utils.get_dataset = original_dataset
        (path.parent / "compiler-options.json").write_text(json.dumps(calls, indent=2) + "\n")
        result["execution"].update(mode="original_layerwise", full_step_device_owned=False, source_optimizer_updates=0)
        if mixed is not None:
            result["execution"]["mixed_layerwise"] = mixed
        elif dense_buckets is not None:
            result["execution"]["dense_layerwise"] = dense_buckets
        else:
            result["execution"].update(
                                   query_chunk_execution=query_policy.provenance(),
                                   query_chunk_host_wrapper_cache=query_operations.cache_info()._asdict(),
                                   ordered_attention=ordered_attention, ordered_attention_usage=attention_usage,
                                   streamed_norm_seeds={**norm_seed_plan, "usage": norm_seed_usage},
                                   streamed_swiglu_backward=dict(plan=activation, usage=activation_usage),
                                   batch_attention_grouped_transport=dict(plan=batch_transport, usage=transport_usage),
                                   retained_checkpoint=dict(plan=retention, usage=checkpoint_usage))
        if clip_budget is not None:
            result["execution"]["grouped_clip_l1_budget_bytes"] = clip_budget
        if layer_timing:
            result["streamed_layer_wall_clocks"] = layer_timing
        metrics = Path(config.project_dir) / "training_metrics.json"
        metrics.write_text(json.dumps(result, indent=2) + "\n")
        return result

    worker.main(run_worker=run)


if __name__ == "__main__":
    if "TT_FINETUNE_PJRT_PLACEMENT" in os.environ:
        from .pjrt_placement import CONTEXT, run_scope
        run_scope(main, os.environ[CONTEXT])
    else:
        main()

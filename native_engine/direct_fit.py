"""Connect direct graph preparation to the ordinary Native training worker."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic, monotonic_ns, sleep
from types import SimpleNamespace


def direct_request(context, plan, *, resume, allow_terminal_evaluation=False, declines=None):
    """Identify requests represented by the original fixed packed owners."""
    from transformers import AutoConfig
    from tt_finetune.architecture import describe_config
    from tt_finetune.config import IA3Config, LoRAConfig, TokenRowsConfig
    from tt_finetune.runtime.dense_batch_geometry import (
        compiled_centered_replay_topology, projected_postnorm_batch_topology,
    )
    from tt_finetune.runtime.dense_compiled_dropout_selection import (
        functional_forward_schedule, functional_forward_topology, promoted_functional_ordinal_topology,
    )
    from tt_finetune.runtime.native_execution_policy import NativeExecutionPolicy
    from tt_finetune.runtime.native_optimizer_inputs import direct_optimizer_uses_typed_inputs
    from tt_finetune.runtime.native_prepared_data import observed_fixed_padded_sequence
    from tt_finetune.runtime.training_dropout import config_has_training_dropout
    from .compile_context import declares_scaled_rms_source, original_projected_postnorm_compile_inputs
    from .direct_rotary import bounded_batched_streamed_loss, original_streamed_plan
    from .launch import launch_profile
    from .request import training_checkpoint

    args, model = context.args, context.model
    adapter = model.adapter_config
    data = context.data_config
    evaluation = getattr(data, "_native_evaluation_descriptor", None)
    resume_identity = getattr(data, "_native_resume_identity", None) if resume else None
    ia3 = isinstance(adapter, IA3Config)
    token_rows = isinstance(adapter, TokenRowsConfig)
    lora = isinstance(adapter, LoRAConfig)
    trainable_modules = bool(getattr(adapter, "modules_to_save", None))
    if (not (lora or ia3 or token_rows)
            or adapter.backend not in ("auto", "native_experimental")
            or not plan.dataset.replayable
            or (evaluation is not None and (not allow_terminal_evaluation
                or any(0 < update < 2 for update, _ in evaluation.get("boundaries", ()))))
            or args.audit_training_state
            or args.experimental_fx_fusion
            or args.execution_graph_layout != "auto" or args.memory_mode not in ("auto", "bf16")
            or args.optim not in ("adamw", "adamw_torch")):
        return None
    if (lora and (
                adapter.bias != "none"
                or adapter.resident_full_mlp_backward
                or adapter.resident_output_attention_backward or adapter.scalable_full_projection)):
        return None
    if token_rows and (adapter.token_row_mode != "joint" or args.max_grad_norm is not None
            or resume or model.adapter_path or evaluation is not None or args.gradient_checkpointing
            or plan.batch_size != 1 or plan.accumulation != 1 or args.runtime_mode != "isolated"):
        if declines is not None:
            from .request import CandidateDeclined

            declines.append(CandidateDeclined("direct", "token_row_training", "numerical_contract",
                "Direct token-row training requires fresh joint rows, isolated runtime, B1/G1 "
                "and disabled clipping, evaluation and gradient checkpointing"))
        return None
    dora = lora and adapter.use_dora
    dropout = adapter.lora_dropout if lora else 0.0
    if dropout and evaluation is not None:
        return None
    lora_plus_ratio = adapter.lora_plus_lr_ratio if lora else None
    scheduled = direct_optimizer_uses_typed_inputs(args, adapter_type=adapter.adapter_type,
        use_dora=dora, lora_plus_ratio=lora_plus_ratio, lora_dropout=dropout,
        trainable_modules=trainable_modules)
    initial = 0
    if resume:
        mixed_state = trainable_modules and (ia3 or dropout > 0)
        if (resume_identity is None or model.trust_remote_code
                or not resume_identity.get("native_packed_resume_digest")
                or mixed_state != ("typed_optimizer_layout" in resume_identity)
                or not mixed_state and resume_identity.get("physical_optimizer_dtype") != (
                    "FP32" if ia3 or dropout else "BF16")
                or (resume_identity["dropout_state"] is not None) != bool(dropout)):
            return None
        initial = resume_identity["initial_optimizer_step"]
        if resume_identity["prepared_data"]["data_plan"] != plan.fingerprint:
            raise ValueError("Direct checkpoint belongs to a different prepared-data plan")
    planned_steps = args.max_steps
    if planned_steps is None:
        # Data preparation already counted the real optimizer windows for
        # every requested epoch, excluding the saved checkpoint prefix.
        remaining = getattr(data, "_native_probe_updates", None)
        if type(remaining) is not int:
            return None
        planned_steps = initial + remaining
    if not initial < planned_steps <= 1024 or evaluation is not None and planned_steps - initial < 3:
        return None
    requirements = getattr(data, "_native_input_requirements", ())
    padded_sequence = observed_fixed_padded_sequence(
        plan, requirements, getattr(data, "_native_geometry_cadence", None))
    if padded_sequence is None and requirements:
        return None
    sequence = padded_sequence or plan.max_seq_length
    if sequence < 128 or sequence % 32:
        return None
    if plan.accumulation > 1:
        from .direct_inputs import optimizer_microbatch_prefix, update_window_counts
        from math import lcm

        counts = update_window_counts(getattr(data, "_native_update_cadence", None), plan.accumulation,
                                      dict(B=plan.batch_size, S=sequence), finite_horizon=planned_steps)
        if not counts:
            return None
        if resume and resume_identity["initial_micro_step"] != optimizer_microbatch_prefix(counts, initial):
            raise ValueError("Direct checkpoint does not match the observed optimizer-window prefix")
        period = len(counts) if scheduled else lcm(len(counts), 2)
        # Compile witnesses cover both destination parities. A finite
        # evaluation run only needs the cycle the compiler actually proves.
        minimum = len(counts) + 2 if evaluation is not None else period + 2
        if len(set(counts)) > 1 and (period > 64
                or evaluation is not None and minimum > planned_steps - initial):
            return None
        post_update_evaluation = evaluation is not None and evaluation.get("boundaries") != [(0, "start")]
        if post_update_evaluation and any(count != plan.accumulation for count in counts):
            record_after = evaluation.get("record_after", 0)
            if record_after < minimum:
                return None
    elif resume and resume_identity["initial_micro_step"] != initial:
        raise ValueError("Direct checkpoint does not match the single-microbatch optimizer clock")
    profile = launch_profile(args)
    if profile is None:
        return None
    checkpoint, revision = training_checkpoint(context, profile)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True,
                                        trust_remote_code=model.trust_remote_code)
    descriptor = describe_config(config, dtype="bfloat16")
    if not descriptor.causal or descriptor.moe:
        return None
    streamed = (lora and not dora and not dropout and not trainable_modules
                and (padded_sequence is None or plan.batch_size > 1)
                and descriptor.block_norm_placement == "sequential_pre_norm"
                and not descriptor.attention_window and not descriptor.local_attention_layers
                and not descriptor.layer_geometries and descriptor.norm_kind == "rms_norm"
                and descriptor.qkv_projection_layout == "separate"
                and descriptor.mlp_kind == "swiglu" and descriptor.gate_up_layout == "separate"
                and descriptor.mlp_activation == "silu" and descriptor.rope.uses_rope
                and descriptor.rope.rotary_dimension == descriptor.head_dimension
                and not config_has_training_dropout(config))
    geometry = dict(R=adapter.r if lora else None, B=plan.batch_size, S=sequence)
    batched_loss = None
    plain_batched = False
    if streamed and plan.batch_size > 1:
        if (not resume and evaluation is None and not scheduled
                and not model.trust_remote_code and adapter.layers_to_transform is None):
            original_batched_loss = bounded_batched_streamed_loss(descriptor, geometry)
            # The bounded loss owns a single backward. Ordinary public logits
            # instead bind an explicit divisor for each observed window.
            if padded_sequence is None and plan.accumulation == 1:
                batched_loss = original_batched_loss
            # The ordinary public-logit owner consumes the physical bucket.
            # Prepared inputs separately prove the right-padded causal mask.
            if original_batched_loss is None and args.eval_strategy in ("auto", "none"):
                _, family = original_streamed_plan(descriptor, geometry, batched_logits=True)
                plain_batched = (family == "safe_streamed"
                    and not declares_scaled_rms_source(checkpoint, descriptor.hidden_size))
        streamed = batched_loss is not None or plain_batched
    # The normalized config describes the workload; the loader's actual
    # module map owns fused projections, frozen positions and actual dropout.
    dense_affine = (descriptor.block_norm_placement in ("sequential_pre_norm", "parallel_pre_norm")
             and not descriptor.layer_geometries and descriptor.norm_kind == "layer_norm"
             and descriptor.mlp_kind == "ordinary"
             and descriptor.attention_heads == descriptor.kv_heads
             and not model.trust_remote_code)
    dense_variable = (descriptor.block_norm_placement == "sequential_pre_norm"
                      and bool(descriptor.layer_geometries) and descriptor.norm_kind == "rms_norm"
                      and descriptor.mlp_kind == "swiglu" and descriptor.rope.uses_rope)
    # The existing fixed post-norm path binds learned causal positions and
    # independently observed residual masks. Its actual loader and compiled
    # mask-consumer proofs remain responsible for accepting the workload.
    projected_postnorm_batch = (plan.batch_size > 1 and projected_postnorm_batch_topology(descriptor)
             and bool(original_projected_postnorm_compile_inputs(checkpoint))
             and sequence <= config.max_position_embeddings
             and model.attn_implementation in (None, "sdpa")
             and lora and not adapter.use_rslora and adapter.lora_alpha == adapter.r
             and adapter.layers_to_transform is None)
    postnorm_residual_masks = (not resume and evaluation is None
             and not scheduled
             and not model.trust_remote_code and lora and not (dropout or dora or trainable_modules)
             and descriptor.block_norm_placement == "post_norm"
             and not descriptor.layer_geometries and descriptor.norm_kind == "layer_norm"
             and descriptor.mlp_kind == "ordinary" and not descriptor.rope.uses_rope
             and descriptor.attention_heads == descriptor.kv_heads
             and config_has_training_dropout(config)
             # The original TT worker uses a full causal mask and ordinal
             # positions for right-padded training, with ignored pad labels.
             # Keep the S128 compiled clock separate from the wider B1 owner.
             and (projected_postnorm_batch or (plan.batch_size == 1 and (
                 padded_sequence is None or (bool(original_projected_postnorm_compile_inputs(checkpoint))
                 and 128 < sequence <= config.max_position_embeddings)))))
    # Centered replay later checks the actual norm callers, mask consumers,
    # projections and selected frozen-position owner in the dense executor.
    dense_centered = (not resume and evaluation is None
             and padded_sequence is None and not scheduled and not model.trust_remote_code
             and lora and not (dropout or dora or trainable_modules or adapter.use_rslora)
             and adapter.layers_to_transform is None and adapter.lora_alpha == adapter.r
             and compiled_centered_replay_topology(descriptor)
             and not config_has_training_dropout(config))
    # Config-level candidacy reaches the same loaded consumer observation.
    # The actual projection, mask and RNG contracts are still required there.
    dense_functional_forward = (not resume and evaluation is None and not scheduled
             and lora and not (dropout or dora or trainable_modules)
             and not model.trust_remote_code and config_has_training_dropout(config)
             and functional_forward_schedule(args)
             and (functional_forward_topology(descriptor, plan.batch_size)
                  or promoted_functional_ordinal_topology(descriptor, plan.batch_size)))
    # DoRA's trainable magnitude vectors belong to the existing dense
    # projection-expression owner. The loaded model must still prove the
    # individual module, precision, gradient and optimizer contracts.
    dense = (ia3 or token_rows or dora or bool(dropout) or trainable_modules or dense_affine or dense_variable
             or postnorm_residual_masks or dense_centered or dense_functional_forward)
    if not (streamed or dense):
        from math import isfinite
        from tt_finetune.runtime.dense_affine_gated_profile import affine_gated_topology
        from tt_finetune.runtime.dense_two_axis_affine_gated_attention import POLICY_ENV, affine_gated_sequence_matches
        from tt_finetune.runtime.public_attention_memory_policy import OWNER_POLICY_DEFAULTS
        from tt_finetune.runtime.dense_batch_geometry import (
            compiled_four_norm_geometry, compiled_nonaffine_pre_norm_batch_topology, compiled_raw_affine_gqa_batch_topology,
            compiled_sequential_rms_batch_topology,
        )
        from tt_finetune.runtime.dense_cached_affine_norm import cached_affine_replay_candidate
        from tt_finetune.runtime.dense_promoted_partial_profile import promoted_partial_stochastic_topology

        raw_affine = compiled_raw_affine_gqa_batch_topology(descriptor)
        if raw_affine and padded_sequence is not None:
            from tt_finetune.runtime.dense_two_axis_raw_gqa_attention import raw_gqa_frozen_prefix_geometry_matches

            # Fixed causal right padding uses the compact RAW owner and its
            # completed-boundary storage contract for the physical bucket.
            # The input tape verifies ignored suffix labels and live positions.
            raw_affine = raw_gqa_frozen_prefix_geometry_matches(
                descriptor, sequence_length=sequence, batch_size=plan.batch_size)
        nonaffine = (not descriptor.layer_geometries and descriptor.qkv_projection_layout == "separate"
                     and compiled_nonaffine_pre_norm_batch_topology(descriptor))
        if nonaffine and padded_sequence is not None and plan.batch_size == 1:
            from tt_finetune.runtime.dense_two_axis_resident_replay_attention import (
                POLICY_ENV as REPLAY_POLICY, resident_replay_sequence_matches,
            )

            nonaffine = resident_replay_sequence_matches((sequence,), policy=OWNER_POLICY_DEFAULTS[REPLAY_POLICY])
        fixed_layer_norm_candidate = not model.trust_remote_code and (raw_affine or nonaffine)

        # A declaration does not expose the four actual RMS callsites. Let
        # the dense loader observe those callsites and the two softcap owners.
        softcaps = (getattr(config, "attn_logit_softcapping", None),
                    getattr(config, "final_logit_softcapping", None))
        four_norm_candidate = (
            not model.trust_remote_code and compiled_four_norm_geometry(descriptor)
            and (descriptor.block_norm_placement == "pre_post_norm"
                 or descriptor.block_norm_placement == "sequential_pre_norm"
                 and all(type(value) in (int, float) and isfinite(value) and value > 0
                         for value in softcaps)))
        if four_norm_candidate and (not resume and evaluation is None
                                    and not scheduled and not config_has_training_dropout(config)):
            dense = True
        # Legacy config dialects declare multiquery without the normalized
        # KV count. The loader checks the actual projection widths and callers.
        partial_stochastic = (promoted_partial_stochastic_topology(descriptor)
            and (getattr(config, 'attention_head_type', None) == 'multiquery'
                 or descriptor.qkv_projection_layout == 'q_plus_fused_kv' and descriptor.kv_heads == 1)
            and config_has_training_dropout(config) and not resume and evaluation is None
            and not scheduled and not (ia3 or dropout or dora or trainable_modules))
        dense = dense or partial_stochastic
        # The loaded RMS owner sees the actual batch and source callers.
        # Aligned scaled RMS can use the same owner while the original loss
        # pressure check still excludes geometries that need bounded logits.
        dense = dense or (not resume and evaluation is None
                 and not scheduled and not config_has_training_dropout(config)
                 and (fixed_layer_norm_candidate
                      or (plan.batch_size > 1 and compiled_sequential_rms_batch_topology(descriptor)
                          and (padded_sequence is not None or (
                              declares_scaled_rms_source(checkpoint, descriptor.hidden_size)
                              and bounded_batched_streamed_loss(descriptor, geometry) is None)))))
        # The original compact affine/SwiGLU profile also owns true batches.
        # The loaded norm, projections and attention still prove that owner.
        dense = dense or (not resume and evaluation is None
                         and not scheduled and not model.trust_remote_code and not config_has_training_dropout(config)
                         and affine_gated_topology(descriptor)
                         and affine_gated_sequence_matches((sequence,), batch_size=plan.batch_size,
                                                         policy=OWNER_POLICY_DEFAULTS[POLICY_ENV]))
        # Some configs omit parallel shared-norm metadata. The already
        # authorized loader and dense observer verify the actual callers.
        dense = dense or (not resume and evaluation is None
                         and not scheduled and padded_sequence is None
                         and adapter.lora_alpha == adapter.r and not adapter.use_rslora
                         and not config_has_training_dropout(config)
                         and cached_affine_replay_candidate(descriptor, rank=geometry["R"],
                             batch_size=geometry["B"], sequence_length=sequence))
        if not dense:
            if declines is not None:
                from .request import CandidateDeclined

                topology = {
                    field: getattr(descriptor, field) for field in (
                        "block_norm_placement", "norm_kind", "mlp_kind", "mlp_activation",
                        "qkv_projection_layout", "gate_up_layout", "attention_heads",
                        "kv_heads", "head_dimension", "attention_window",
                    )
                }
                declines.append(CandidateDeclined("direct", "normalized_numerical_contract",
                    "numerical_contract",
                    f"No existing direct owner accepts {topology['block_norm_placement']} "
                    f"{topology['norm_kind']}, {topology['mlp_kind']} MLP and "
                    f"{topology['attention_heads']}/{topology['kv_heads']} query/KV heads "
                    f"at physical B{geometry['B']}/S{geometry['S']}",
                    evidence=dict(geometry=geometry, topology=topology)))
            return None
    if lora and adapter.layers_to_transform is not None and not (streamed and not dense):
        return None
    optimizer_policy = NativeExecutionPolicy.from_config(args)
    if optimizer_policy.custom_optimizer and not (dense and scheduled):
        return None
    if evaluation is not None and (not dense or trainable_modules or any(
            frame["geometry"] != [plan.batch_size, sequence] or not frame["supervised"]
            for frame in evaluation["frames"])):
        return None
    if streamed:
        _, family = original_streamed_plan(descriptor, geometry, bounded_loss=batched_loss is not None,
                                           batched_logits=plain_batched)
        if batched_loss is not None and family != "safe_streamed":
            return None
        if (family == "safe_streamed" and model.trust_remote_code
                or family is None and (descriptor.attention_heads // descriptor.kv_heads) * (sequence // 32) > 110):
            return None
    targets = adapter.target_modules
    if isinstance(targets, str):
        targets = [targets]
    else:
        targets = list(targets)
    # The config does not declare the actual positional owner for remote
    # callables, or the placement of flat Q/K norms for equal-head attention.
    # These single-batch candidates need the original loader's stack selection
    # just as batched requests do. The loaded model still proves eligibility.
    observe_streamed_stack = (streamed and not dense and geometry["B"] == 1
        and (model.trust_remote_code or descriptor.kv_heads == descriptor.attention_heads))
    model_config = dict(model_name=str(checkpoint), model_revision=revision,
        trust_remote_code=model.trust_remote_code, attn_implementation=model.attn_implementation,
        use_tt=dense or batched_loss is not None or plain_batched or observe_streamed_stack,
        dtype="torch.bfloat16",
        seed=args.seed, lora_r=geometry["R"],
        lora_target_modules=targets, lora_dropout=dropout)
    if args.memory_mode == "bf16":
        model_config["memory_mode"] = args.memory_mode
    if adapter.layers_to_transform is not None:
        model_config["lora_layers_to_transform"] = list(adapter.layers_to_transform)
    if adapter.layers_pattern is not None:
        model_config["lora_layers_pattern"] = adapter.layers_pattern
    if ia3:
        model_config.update(adapter_type="ia3", lora_alpha=None, init_ia3_weights=adapter.init_ia3_weights,
                            ia3_feedforward_modules=adapter.feedforward_modules)
    elif token_rows:
        model_config.update(adapter_type="token_rows", training_model_type="token_rows", lora_alpha=None,
                            token_contract_path=adapter.token_contract_path,
                            token_contract_sha256=adapter.token_contract_sha256)
    else:
        model_config.update(lora_alpha=adapter.lora_alpha, lora_init_weights=adapter.init_lora_weights)
        if lora_plus_ratio is not None:
            model_config["lora_plus_lr_ratio"] = lora_plus_ratio
        if adapter.use_rslora:
            model_config["lora_use_rslora"] = True
        if dora:
            model_config["lora_use_dora"] = True
    if model_config["use_tt"]:
        model_config.update(lora_backend="native_experimental", batch_size=plan.batch_size,
                            max_length=plan.max_seq_length)
    if dense:
        if args.gradient_checkpointing:
            model_config["gradient_checkpointing"] = True
        if trainable_modules:
            model_config["lora_modules_to_save"] = list(adapter.modules_to_save)
        if optimizer_policy.custom_optimizer:
            model_config.update(optimizer_layout=optimizer_policy.optimizer_layout,
                                optimizer_pack_bytes=optimizer_policy.optimizer_pack_bytes,
                                optimizer_packing_strategy=optimizer_policy.optimizer_packing_strategy)
    # The window changes the update, never the arithmetic of a single
    # deterministic invocation. The compiler rechecks the cadence before
    # loading a stack and binds each backward to its actual loss divisor.
    if plan.accumulation > 1:
        model_config["gradient_accumulation_steps"] = plan.accumulation
    if plain_batched:
        from blacksmith.experiments.torch.qwen.configs import TrainingConfig
        from .compile_context import direct_plain_batched_public_logits

        resolved = [role + "_proj" for role in descriptor.lora_roles] if targets == ["all-linear"] else targets
        if not direct_plain_batched_public_logits(TrainingConfig(**model_config),
                descriptor.to_dict(), geometry, args, resolved_targets=resolved):
            return None
    return profile, model_config, geometry, revision, descriptor, batched_loss, plain_batched, planned_steps


def _prepare_graph(request, *, profile, lease, directory, sdk, args, numerical_contract):
    from tt_finetune.runtime.native_counter_qualification import qualify_counter
    from tt_finetune.text_data.core import write_json
    from .direct_graph_cache import compiler_environment_identity
    from .direct_rotary import prepare_rotary
    from .launch import HOST_COMPILER_MEMORY_DIAGNOSTIC, guarded_worker_environment, supervise
    from .request import CandidateDeclined
    from .structural import pin, read

    lane, _, _ = lease
    worker = shutil.which("bwrap")
    if worker is None:
        raise RuntimeError("Direct compile-only preparation needs bubblewrap for device and SDK isolation")
    environment = guarded_worker_environment(lane, profile, job=directory)
    # The read-only descriptor represents the selected hardware. The HOST
    # compiler namespace has no PCIe cluster to filter by BDF.
    environment.pop("TT_VISIBLE_DEVICES")
    # The launcher request ID changes even when the compiler environment is identical.
    environment.pop("CODEX_TOOL_CALL_ID", None)
    # SDK-generated kernels embed absolute header paths. Keep them stable
    # across requests while giving the compiler a private write directory.
    metal = Path(lane["metal_root"]).resolve(strict=True)
    generated = directory / "metal-generated"
    generated.mkdir()
    environment.update(TT_METAL_HOME=str(metal), TT_METAL_RUNTIME_ROOT=str(metal),
        TT_COMPILE_ONLY_SYSTEM_DESC=request["system_descriptor"]["path"],
        OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", USE_TORCH_XLA="1")
    if request["model_config"]["use_tt"]:
        from .source_rng import configure_source_environment, source_cache_identity

        environment["TT_FINETUNE_STREAMED_NUMERICAL_FAMILY"] = "original_tt"
        checkpoint = Path(request["model_config"]["model_name"])
        if (checkpoint / "config.json").is_file():
            stochastic = source_cache_identity(checkpoint, geometry=request["geometry"])
            if stochastic is not None:
                configure_source_environment(environment, stochastic)
                request["original_stochastic_preparation"] = stochastic
    if numerical_contract is not None:
        request["numerical_cache"] = dict(
            path=str(directory.parent.parent / "direct-numerical-graphs"),
            contract=dict(numerical_contract, schema="DIRECT_NUMERICAL_GRAPH_V1",
                          compiler_descriptor_sha256=request["system_descriptor"]["sha256"],
                          worker_environment_sha256=compiler_environment_identity(environment)))
    request_path = directory / "REQUEST.json"
    write_json(request_path, request, overwrite=False)
    request_identity = pin(request_path)

    def raise_candidate_decline():
        path = directory / "CANDIDATE_DECLINE.json"
        if not path.is_file():
            return
        decline = read(path)
        if decline.pop("request") != request_identity or pin(request_path) != request_identity:
            raise ValueError("Native preparation decline does not match the active request")
        if decline["kind"] == "capacity":
            evidence = decline["evidence"]
            if pin(evidence["path"]) != evidence:
                raise ValueError("Native physical capacity proof changed")
            proof = read(evidence["path"])
            stock = proof.get("retained_stock_streamed_resets")
            required = (proof["current_scope_required_bytes"]
                        if stock is not None or proof.get("retained_capacity_prefix_bytes")
                        else proof["required_lower_bound_bytes"])
            if (proof["pre_model_observation"] != request["allocator"]
                    or stock is not None and stock["invocation_steps"] != request.get("native_invocation_steps")
                    or required <= proof["pre_model_available_bytes"]):
                raise ValueError("Native physical capacity decline does not match the leased observation")
        raise CandidateDeclined(**decline)

    immutable = str(sdk.runtime_root.parent.parent)
    command = [worker, "--bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
        "--ro-bind", immutable, immutable, "--ro-bind", str(metal), str(metal),
        "--bind", str(generated), str(metal / "generated"), sys.executable, "-B", "-m",
        "native_engine.direct_preparation", str(request_path)]
    phases = {}
    started = monotonic()
    with ThreadPoolExecutor(max_workers=1) as host:
        finished = host.submit(supervise, command, environment=environment,
            descriptors=(), job=directory, lane=None, profile=profile,
            trace_host_compiler_memory=os.environ.get(HOST_COMPILER_MEMORY_DIAGNOSTIC) == "1")
        counter_path = directory / "COUNTER.json"
        rotary_request = directory / "ROTARY_REQUEST.json"
        rotary_materialized = False
        while not counter_path.is_file():
            if finished.done():
                code = finished.result()
                if code:
                    raise_candidate_decline()
                raise RuntimeError(f"Direct graph preparation exited {code} before counter binding. "
                                   f"See {directory / 'runtime.log'}")
            if rotary_request.is_file() and not rotary_materialized:
                now = monotonic()
                try:
                    prepare_rotary(rotary_request, profile=profile, lease=lease,
                                   allocator=request["allocator"], job=directory)
                except Exception as error:
                    write_json(directory / "ROTARY_FAILURE.json", dict(error=str(error)), overwrite=False)
                    raise
                phases["leased_frozen_rotary_materialization_seconds"] = monotonic() - now
                rotary_materialized = True
            sleep(.1)
        counter = read(counter_path)
        now = monotonic()
        if counter is None:
            receipt = dict(owner="typed_optimizer_data_inside_training_body")
        else:
            definition = counter["definition"]
            images = {row["binary"]["sha256"] for row in definition["original_schedule_variants"]}
            resource, key = qualify_counter(definition, images=images, runtime=request["runtime_contract"]["runtime"],
                args=args, profile=profile, lease=lease)
            phases["leased_counter_qualification_or_lookup_seconds"] = monotonic() - now
            receipt = dict(resource=resource, key=key)
        write_json(directory / "COUNTER_RESULT.json", receipt, overwrite=False)
        if finished.result():
            raise_candidate_decline()
            raise RuntimeError(f"Direct graph preparation failed. See {directory / 'runtime.log'}")
    phases["compile_only_worker_wall_seconds"] = monotonic() - started
    return read(directory / "PREPARATION.json"), phases


def _measure_first_update(fit_started_ns, launch_clocks, metrics, report, phases):
    batch = report.get("direct_first_training_batch")
    if batch is None:
        old = report.get("direct_finite_publication_monotonic_ns")
        if old is None:
            return None
        batch = dict(before_ready_publication=old["before_ready_publication"],
                     after_CQ_completion=old["after_terminal_CQ_completion"],
                     updates=metrics["invocation_steps"])
    ready_ns = batch["before_ready_publication"]
    from tt_finetune._terminal import current
    if (display := current()) is not None and ready_ns >= fit_started_ns:
        display.timing = (ready_ns - fit_started_ns) / 1e9
    handoff = launch_clocks["launch_handoff"]
    views = report.get("absolute_allocator_views_outside_execution_window", ())
    first_allocator = min((row["start_monotonic_ns"] for row in views), default=None)
    if first_allocator is not None and handoff <= first_allocator <= ready_ns:
        phases["launch_handoff_to_first_allocator_probe_seconds"] = (first_allocator-handoff)/1e9
        phases["first_allocator_probe_to_ready_seconds"] = (ready_ns-first_allocator)/1e9
    points = {**launch_clocks, **metrics.get("source_free_worker_clocks", {}),
              **(report.get("direct_preparation_monotonic_ns") or {}),
              "first_ready_publication": ready_ns}
    present = sorted(points.items(), key=lambda point: point[1])
    if all(handoff <= timestamp <= ready_ns for _, timestamp in present):
        for (start, left), (end, right) in zip(present, present[1:]):
            phases[f"{start}_to_{end}_seconds"] = (right-left)/1e9
    markings = report.get("device_phase_envelopes", {})
    rows = markings.get("steps", ())
    marker_count = batch["updates"]
    if (markings.get("markers_per_step") != 2 or not metrics.get("step_seconds")
            or not 1 <= marker_count <= len(rows) or ready_ns < fit_started_ns):
        return None
    # Device markers bracket the update. Use the first batch's HOST completion
    # and the device-measured suffix to bound the first update without inserting
    # a HOST handshake or changing the 4+20 steady timing measurement.
    remaining_ns = ((rows[marker_count-1]["end_tick"] - rows[0]["end_tick"])
                    / markings["device_reported_clock_MHz"] * 1000)
    lower = (ready_ns-fit_started_ns)/1e9 + metrics["step_seconds"][0]
    upper = (batch["after_CQ_completion"]-fit_started_ns-remaining_ns)/1e9
    if lower <= upper:
        return dict(lower_seconds=lower, upper_seconds=upper, first_batch_updates=marker_count)
    return None


def _finish_original_retention(backend, *, directory, profile, lease, resume=False):
    from tt_finetune.text_data.core import write_json
    from .launch import guarded_worker_environment, launch_training, supervise
    from .structural import read
    from .training import PreparedNativeExecution

    lane, _, _ = lease
    started = monotonic()
    observation_args = replace(backend.args, output_dir=str(directory / "allocation-observation"),
                               save_strategy="none", runtime_mode="isolated")
    probe = PreparedNativeExecution(backend.model, observation_args, backend.binding,
                                    backend.prepared_data, backend.tokenizer)
    observation = launch_training(probe, binding=backend.binding, prepared_data=backend.prepared_data,
        tokenizer=backend.tokenizer, resume=resume, stop_after=None, inherited_lease=lease,
        observe_prelaunch_allocations=True)
    timing = {"original_retention_device_allocation_observation_seconds": monotonic() - started}
    record = directory / "ALLOCATION_OBSERVATION.json"
    write_json(record, observation, overwrite=False)
    worker = shutil.which("bwrap")
    if worker is None:
        raise RuntimeError("Original retention requires the existing HOST compiler namespace")
    job = directory / "retention-host"
    job.mkdir()
    environment = guarded_worker_environment(lane, profile, job=job)
    environment.update(PJRT_DEVICE="CPU", USE_TORCH_XLA="0", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    environment.pop("LD_PRELOAD", None)
    environment.pop("TT_VISIBLE_DEVICES", None)
    command = [worker, "--bind", "/", "/", "--dev", "/dev", "--proc", "/proc", sys.executable, "-B",
               "-m", "native_engine.direct_preparation", str(directory / "REQUEST.json"), str(record)]
    if supervise(command, environment=environment, descriptors=(), job=job, lane=None, profile=profile):
        raise RuntimeError(f"Original HOST retention planning failed. See {job / 'runtime.log'}")
    selected = read(directory / "REPRICED_PREPARATION.json")
    return selected, dict(timing, **{"selected_" + key: value for key, value in selected["timings"].items()})


@contextmanager
def prepare_direct_fit(context, plan, selection, *, fit_started_ns, resume=False, stop_after=None,
                       loss_workspace=None, softcap_workspace_retry=None, public_bf16_loss_retry=None):
    """Prepare the same binding for training, compilation and inspection."""
    from tt_finetune.text_data.core import write_json
    from tt_finetune.runtime.native_optimizer_inputs import direct_optimizer_uses_typed_inputs
    from .bindings import input_closure, prepare_compiler_runtime, source_fingerprint, source_identity
    from .direct_retention_options import represented_compiler_inputs
    from .launch import cache_root, card_lease
    from .probe import observe_for_fit, read_allocator_observation
    from .structural import read
    from .training import (
        DIRECT_BINDING_STATUS, NativePublicBinding, PreparedNativeExecution, invocation_steps, request_contract,
    )

    profile, model_config, geometry, revision, descriptor, batched_loss, plain_batched, planned_steps = selection
    from tt_finetune._terminal import current, stage
    stage("Preparing compiler and weights")
    public_args, model = context.args, context.model
    args = replace(public_args, max_steps=planned_steps) if public_args.max_steps is None else public_args
    root = cache_root(args).resolve() / "native" / "compilations"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="direct-fit-", dir=root))
    request_seconds = (monotonic_ns() - fit_started_ns) / 1e9
    started = monotonic()
    sources = source_identity()
    request = json.loads(json.dumps(request_contract(model, public_args, context.data_config), default=str))
    selected_adapter = request["model"].get("selected_adapter_identity")
    if selected_adapter is not None:
        model_config = dict(model_config, initial_adapter_path=selected_adapter["resolved_path"],
                            initial_adapter_name=selected_adapter["materialized_name"])
    resume_identity = request["data"].get("native_resume_identity")
    evaluation = request["data"].get("native_evaluation_descriptor")
    evaluation_frames = list(range(len(evaluation["frames"]))) if evaluation is not None else None
    initial = resume_identity["initial_optimizer_step"] if resume_identity else 0
    _, _, physical_steps = invocation_steps(SimpleNamespace(args=args),
        SimpleNamespace(manifest={"initial_optimizer_step": initial}), stop_after)
    tools, sdk, spec, runtime, build, contract = prepare_compiler_runtime(args, capture=False)
    from .original_optimizer_resources import bind_for_fit

    original_resources = bind_for_fit(root.parent, sdk_runtime=sdk.runtime_root / "lib64/libTTMLIRRuntime.so")
    retention_tools = None
    # Model configs may omit biases installed by the loaded projection modules.
    # Bootstrap the tool here and verify the actual module effects in the compiler.
    if (geometry["R"] is not None and "native_prelaunch_allocation_observation_v1" in contract["runtime_capabilities"]
            and represented_compiler_inputs(descriptor.to_dict(), geometry, projections_observed=False)):
        from tt_finetune.runtime.native_creator_tools import prepare_retention_tools

        retention_tools = tools.get("retention_tools") or prepare_retention_tools(args)
    phases = dict(request_and_data_seconds=request_seconds,
                  shared_compiler_and_runtime_bootstrap_seconds=monotonic()-started)
    numerical_contract = None
    checkpoint_files = None
    if not model_config["trust_remote_code"]:
        from tt_finetune.runtime.native_checkpoint_identity import local_checkpoint_files

        now = monotonic()
        checkpoint = SimpleNamespace(name_or_path=model_config["model_name"], trust_remote_code=False)
        checkpoint_files = local_checkpoint_files(checkpoint, logical_paths=True)
        numerical_contract = dict(sources=source_fingerprint(sources), checkpoint=checkpoint_files,
            model_config=model_config, geometry=geometry, training=request["training"],
            runtime=runtime["sha256"], sdk=spec["source_manifest_sha256"],
            metadata_reader=tools["helpers"]["metadata"]["sha256"],
            original_retention_tools=retention_tools is not None)
        if selected_adapter is not None:
            numerical_contract["selected_adapter"] = selected_adapter
        if model_config.get("adapter_type") == "token_rows":
            numerical_contract["automatic_sdk_repair_policy"] = request.get("automatic_sdk_repair_policy")
        if original_resources is not None:
            numerical_contract["original_optimizer_resources"] = original_resources
        if direct_optimizer_uses_typed_inputs(args, adapter_type=model_config.get("adapter_type"),
                use_dora=model_config.get("lora_use_dora"), lora_plus_ratio=model_config.get("lora_plus_lr_ratio"),
                lora_dropout=model_config["lora_dropout"], trainable_modules=model_config.get("lora_modules_to_save")):
            numerical_contract["optimizer_input_horizon"] = planned_steps
        if evaluation_frames is not None:
            numerical_contract["terminal_evaluation_frames"] = evaluation_frames
            if any(update == 0 for update, _ in evaluation.get("boundaries", ())):
                numerical_contract["initial_evaluation"] = True
        if resume_identity is not None:
            numerical_contract["resume"] = resume_identity
        phases["numerical_cache_checkpoint_content_seconds"] = monotonic() - now
    with ExitStack() as ownership:
        session = None
        if args.runtime_mode == "persistent":
            from tt_finetune.runtime.native_persistent import _session, borrow_preparation_lease

            bootstrap = SimpleNamespace(manifest=dict(runtime=runtime, request=request, status=DIRECT_BINDING_STATUS))
            session = ownership.enter_context(_session(bootstrap, profile))
            preparation_lease = borrow_preparation_lease(session, job=directory)
        else:
            preparation_lease = card_lease(profile)
        compilation = ownership.enter_context(ExitStack())
        lease = compilation.enter_context(preparation_lease)
        lane, descriptors, paths = lease
        if (display := current()) is not None:
            display.on_device(lane)
        now = monotonic()
        allocator = observe_for_fit(profile=profile, lane=lane, descriptors=descriptors, paths=paths,
            runtime=runtime, directory=directory / "allocator", compiler_descriptor=True)
        if numerical_contract is not None:
            observation = read_allocator_observation(allocator)
            numerical_contract["retention_allocator"] = {
                name: observation[name] for name in ("available_bytes", "bank_count", "largest_free_block_bytes")
            }
        phases["leased_device_metadata_seconds"] = monotonic() - now
        identity = dict(repo=model.name_or_path, revision=revision)
        compile_request = dict(model=identity, model_config=model_config,
            geometry=geometry, training=args.to_dict(), plugin=str(sdk.runtime_root / "pjrt_plugin_tt.so"),
            system_descriptor=read(allocator["path"])["compiler_system_descriptor_after_stock_observation"],
            allocator=allocator, tools=tools, runtime_contract=contract, profile=profile,
            native_invocation_steps=physical_steps)
        if original_resources is not None:
            compile_request["original_optimizer_resources"] = original_resources
        if softcap_workspace_retry is not None:
            compile_request["softcap_workspace_retry"] = softcap_workspace_retry
            if numerical_contract is not None:
                numerical_contract["softcap_workspace_retry"] = softcap_workspace_retry
        if public_bf16_loss_retry is not None:
            compile_request["public_bf16_loss_retry"] = public_bf16_loss_retry
            if numerical_contract is not None:
                numerical_contract["public_bf16_loss_retry"] = public_bf16_loss_retry
        if batched_loss is not None:
            compile_request["bounded_loss"] = batched_loss
            if numerical_contract is not None:
                numerical_contract["bounded_loss"] = batched_loss
        if plain_batched:
            compile_request["plain_batched_public_logits"] = True
            if numerical_contract is not None:
                numerical_contract["plain_batched_public_logits"] = True
        if (loss_workspace is not None
                and "original_public_logits_workspace_admission_v1" in contract["runtime_capabilities"]):
            if not plain_batched or (loss_workspace["batch"], loss_workspace["sequence"]) != (
                    geometry["B"], geometry["S"]):
                raise ValueError("The original loss strategy has different training geometry")
            compile_request["original_public_logits_workspace_admission"] = loss_workspace
        if not getattr(context.data_config, "_native_all_training_tokens", True):
            compile_request["training_attention_mask"] = "right_padding_causal"
        if plan.accumulation > 1:
            cadence = request["data"]["native_update_cadence"]
            compile_request["update_cadence"] = cadence
            if numerical_contract is not None:
                numerical_contract["update_cadence"] = cadence
        if checkpoint_files:
            compile_request["checkpoint_files"] = checkpoint_files
        if selected_adapter is not None:
            compile_request["selected_adapter"] = selected_adapter
        if resume_identity is not None:
            compile_request["resume"] = resume_identity
        if evaluation_frames is not None:
            compile_request["terminal_evaluation_frames"] = evaluation_frames
            if "record_after" in evaluation:
                compile_request["direct_evaluation_record_after"] = evaluation["record_after"]
                if numerical_contract is not None:
                    numerical_contract["direct_evaluation_record_after"] = evaluation["record_after"]
            if "policy" in evaluation:
                compile_request["direct_evaluation_policy"] = evaluation["policy"]
                compile_request["direct_evaluation_boundaries"] = evaluation["boundaries"]
        if plan.max_seq_length != geometry["S"]:
            from tt_finetune.runtime.native_prepared_data import observed_fixed_padded_sequence

            cadence = request["data"].get("native_geometry_cadence")
            requirements = getattr(context.data_config, "_native_input_requirements", ())
            if (geometry["B"] != plan.batch_size
                    or observed_fixed_padded_sequence(plan, requirements, cadence) != geometry["S"]):
                raise ValueError("Direct padded input geometry lacks its prepared-data cadence")
            from tt_finetune.runtime.physical_geometry import SequenceGeometry

            compile_request["input_geometry"] = dict(logical_sequence_ceiling=plan.max_seq_length,
                physical_sequence_ceiling=geometry["S"], actual_source_frames=cadence["shapes"],
                padding_is_not_supervised_context=True)
            if geometry["S"] != SequenceGeometry(plan.max_seq_length).physical_sequence_length:
                compile_request["input_geometry"]["collation_padding_multiple"] = plan.config.pad_to_multiple_of
            if numerical_contract is not None:
                numerical_contract["input_geometry"] = compile_request["input_geometry"]
        if retention_tools is not None:
            compile_request["retention_tools"] = retention_tools
        stage("Compiling and planning training program")
        graph, clocks = _prepare_graph(compile_request,
            profile=profile, lease=lease, directory=directory, sdk=sdk, args=args,
            numerical_contract=numerical_contract)
        phases.update(clocks, **graph["timings"])
        now = monotonic()
        if source_identity() != sources or json.loads(json.dumps(
                request_contract(model, context.args, context.data_config), default=str)) != request:
            raise ValueError("Native source or model request changed during direct preparation")
        def bind_prepared(prepared, path):
            from tt_finetune.runtime.native_qualified_sdk_repairs import FIELD

            program = read(prepared["template"]["path"])
            manifest = dict(schema="tt-finetune-public-native-binding-v1", status=DIRECT_BINDING_STATUS,
                trace_replay_allowed=False, runtime_build=spec, runtime_build_receipt=build, runtime=runtime,
                template=prepared["template"], state_layout=prepared["state_layout"], source_files=sources,
                inputs=input_closure(program), input_semantics=prepared["input_semantics"], request=request,
                resolved_model=model_config["model_name"], planned_optimizer_steps=args.max_steps,
                initial_optimizer_step=initial, execution_scope=program["device_schedule"]["mode"],
                source_free_preparation=True, source_optimizer_updates=0)
            if FIELD in program:
                manifest[FIELD] = program[FIELD]
            if "bounded_input_transport" in program["device_schedule"]:
                manifest["bounded_input_transport"] = program["device_schedule"]["bounded_input_transport"]
            if resume_identity is not None:
                manifest["resume_identity"] = resume_identity
            write_json(path, manifest, overwrite=False)
            return NativePublicBinding(path, manifest)

        binding = bind_prepared(graph, directory / "binding.json")
        backend = PreparedNativeExecution(model, args, binding, plan, replace(context.tokenizer),
                                          prepared_evaluation=context._prepared_evaluation_data)
        if "retention_calibration" in graph:
            graph, clocks = _finish_original_retention(backend, directory=directory,
                                                       profile=profile, lease=lease, resume=resume)
            phases.update(clocks)
            binding = bind_prepared(graph, directory / "retained-binding.json")
            backend = PreparedNativeExecution(model, args, binding, plan, backend.tokenizer)
        phases["binding_and_source_verification_seconds"] = monotonic() - now
        if session is not None:
            compilation.close()
            lease = None
        yield backend, lease, session, phases


def run_direct_fit(context, plan, selection, *, fit_started_ns, resume=False, stop_after=None,
                   layerwise_alternate=None):
    """Use the normal tape, checkpoint, PEFT and leased device execution path."""
    from tt_finetune.runtime.native_autotune import native_tuning_requested, train_with_native_autotune
    from tt_finetune.runtime.native_smoke import train_with_native_smoke
    from tt_finetune.text_data.core import write_json
    from .launch import launch_training
    from .structural import read

    output = Path(context.args.output_dir).expanduser().absolute()
    if output.exists() and not resume:
        raise FileExistsError(f"Native output already exists: {output}")
    from .memory_policy import FullResidentMemoryDeclined

    plain_batched = selection[6]
    loss_workspace = (layerwise_alternate.original_public_loss_workspace()
                      if layerwise_alternate is not None and plain_batched else None)
    from tt_finetune.runtime.dense_batch_geometry import compiled_four_norm_geometry

    alternate_softcap = (not resume
                         and context.args.runtime_mode == "isolated"
                         and compiled_four_norm_geometry(selection[4]))
    alternate_public_loss = (not resume and context.args.runtime_mode == "isolated"
                             and context.args.dtype == "bfloat16" and context.args.eval_strategy == "none")
    softcap_retry = None
    public_bf16_loss_retry = None
    prior = None
    while True:
        try:
            with prepare_direct_fit(context, plan, selection, fit_started_ns=fit_started_ns, resume=resume,
                                    stop_after=stop_after, loss_workspace=loss_workspace,
                                    softcap_workspace_retry=softcap_retry,
                                    public_bf16_loss_retry=public_bf16_loss_retry) as (backend, lease, session, phases):
                from tt_finetune._terminal import current
                binding = backend.binding
                if (display := current()) is not None:
                    display.binding(binding.manifest)
                    display.stage("Binding inputs and verifying program")
                launch_clocks = {}

                def launch(*, inherited_lease=lease, **request):
                    if inherited_lease is not lease:
                        raise ValueError("Direct Native training lost the prepared card lease")
                    launch_clocks.clear()
                    launch_clocks["launch_handoff"] = monotonic_ns()
                    return launch_training(**request, inherited_lease=lease, reserved_session=session,
                        preparation_timing=launch_clocks,
                        allow_memory_handoff=(layerwise_alternate is not None
                            or (alternate_softcap and softcap_retry is None)),
                        allow_public_bf16_loss_handoff=(alternate_public_loss and public_bf16_loss_retry is None))

                request = dict(binding=binding, prepared_data=plan, tokenizer=backend.tokenizer,
                               resume=resume, stop_after=stop_after, launch=launch)
                if native_tuning_requested(context.args):
                    result = train_with_native_autotune(backend, **request,
                        data_config=context.data_config, inherited_lease=lease)
                else:
                    result = train_with_native_smoke(backend, **request)
        except FullResidentMemoryDeclined as decline:
            if decline.data_plan != plan.fingerprint:
                raise
            prior = dict(decline.receipt, preparation_phases=phases)
            if layerwise_alternate is not None:
                decline.preparation_phases = phases
                raise
            from .direct_preparation import checked_public_bf16_loss_pressure, checked_softcap_workspace_pressure
            from .structural import pin

            receipt = Path(decline.receipt["invocation_request"]["path"]).with_name("FULL_RESIDENT_WORKSPACE_ADMISSION.json")
            identity = pin(receipt)
            if read(receipt) != decline.receipt:
                raise
            if alternate_softcap and softcap_retry is None and checked_softcap_workspace_pressure(identity) is not None:
                softcap_retry = identity
                print("tt-finetune | reconsidering original softcap loss storage for verified simultaneous workspace pressure",
                      flush=True)
            elif (alternate_public_loss and public_bf16_loss_retry is None
                  and checked_public_bf16_loss_pressure(identity) is not None):
                public_bf16_loss_retry = identity
                print("tt-finetune | reconsidering existing private BF16 loss storage for verified compile/load pressure",
                      flush=True)
            else:
                raise
            continue
        break
    if prior is not None:
        receipt = Path(result.output_dir) / "FULL_RESIDENT_WORKSPACE_ADMISSION.json"
        outcome = (dict(reconsidered_softcap_workspace=softcap_retry) if public_bf16_loss_retry is None
                   else dict(reconsidered_public_bf16_loss_workspace=public_bf16_loss_retry))
        write_json(receipt, dict(prior, **outcome), overwrite=False)
        result.artifacts["full_resident_workspace_admission"] = str(receipt)
    metrics = read(result.metrics_path)
    report = read(metrics["native_runtime_report"])
    first = _measure_first_update(fit_started_ns, launch_clocks, metrics, report, phases)
    write_json(Path(result.metrics_path).parent / "FIT_PREPARATION.json", dict(source_optimizer_updates=0,
        elapsed_seconds=(monotonic_ns()-fit_started_ns)/1e9, time_to_first_update=first,
        measured_phases=phases, candidate=True), overwrite=False)
    return result

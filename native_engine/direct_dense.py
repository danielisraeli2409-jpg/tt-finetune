"""Prepare symbolic regions with the existing dense training owners."""

from contextlib import ExitStack
from pathlib import Path

import torch

from tt_finetune.runtime.loss_backward import loss_divisor_options
from tt_finetune.runtime.native_update_contract import microbatch_role

from .direct_streamed_update import (StreamedUpdateTrace, _symbolic_optimizer_schedule,
                                     symbolic_gradient_window, symbolic_window_counts)


def trace_dense_updates(model, architecture, *, geometry, compiler_options, args,
                        runtime_digest, directory, initializer_store, phase_timings,
                        initial_step=0, optimizer_state=None, evaluation=False, learning_rates=None,
                        lora_plus_lr_ratio=None, microbatch_counts=None, initial_microstep=0, lora_dropout=False,
                        initial_evaluation=False, raw_gqa_initialization=None,
                        fp32_position_materializer=None,
                        centered_position_materializer=None, four_norm_position_materializer=None,
                        affine_gated_position_materializer=None, restore_phased_input=False,
                        softcap_workspace_pressure=None, public_bf16_loss_pressure=None):
    from tt_finetune.integration.dense_public import DENSE_STREAMED_IMPLEMENTATION
    from tt_finetune.runtime.dense_attention_semantics import ObservedSDPATrainingDropout
    from tt_finetune.runtime.dense_executor import build_dense_executor
    from tt_finetune.runtime.dense_dropout import DenseDropoutController
    from tt_finetune.runtime.dense_compiled_dropout import CompiledTTDropoutController
    from tt_finetune.runtime.dense_mixed_packed_state import tensor_tree_boundary
    from tt_finetune.runtime.dense_mixed_parallel_engine import MixedParallelTrainingEngine
    from tt_finetune.runtime.dense_ordinal_partial_engine import OrdinalPartialTrainingEngine
    from tt_finetune.runtime.dense_promoted_dropout import OrdinalFP32DropoutController
    from tt_finetune.runtime.dense_phased_dropout import FunctionalForwardDropoutPlan, PhasedDropoutController
    from tt_finetune.runtime.native_splitmix_inputs import (
        PREFIX as SPLITMIX_PREFIX, PROBABILITY_PREFIX, direct_splitmix_mask_scope,
    )
    from tt_finetune.runtime.native_threefry_inputs import DIRECT_ROLE_PREFIX, direct_threefry_inputs
    from tt_finetune.runtime.training_dropout import instantiated_has_training_dropout
    from tt_finetune.runtime.segmented_resident_engine import symbolic_streamed_boundaries
    from .direct_placement import DIRECT_COMMAND_RESERVATION_BYTES, DIRECT_SAFETY_RESERVATION_BYTES

    plan = architecture.plan
    batch, sequence = geometry["B"], geometry["S"]
    if (plan.selection("transformer_stack").implementation != DENSE_STREAMED_IMPLEMENTATION
            or (plan.rank, plan.batch_size) != (geometry["R"], batch)
            or plan.sequence_geometry.physical_sequence_length != sequence):
        raise ValueError("Compiler needs the original admitted dense execution plan")

    from .direct_input_completion import PhasedInputCompletion

    builder = StreamedUpdateTrace(initializer_store)
    input_completion = PhasedInputCompletion(builder, enabled=restore_phased_input)
    trace = builder.trace
    counts = symbolic_window_counts(args, microbatch_counts)
    shape = (batch, sequence)
    # This CPU tensor supplies only the declared batch and geometry. The input
    # owner's symbolic lookup binds real training rows at Native execution.
    input_shape = torch.zeros(shape, dtype=torch.int64)
    buckets = [sequence]
    data_report = {"bucketing": {"boundaries": buckets, "planned_physical_sequence_buckets": buckets}}
    lanes = {}
    if optimizer_state is not None:
        states = optimizer_state if isinstance(optimizer_state, tuple) else (optimizer_state,)
        for index, state in enumerate(states):
            prefix = f"optimizer.lane{index}" if len(states) > 1 else "optimizer"
            for part, value in zip(("parameters", "first_moment", "second_moment"), state.chunk(3), strict=True):
                lanes[f"{prefix}.initial_{part}"] = value

    def initialize(name, tensor):
        value = lanes.pop(name, tensor)
        if value.shape != tensor.shape or value.dtype != tensor.dtype:
            raise ValueError("Checkpoint words do not fit the original optimizer initialization lane")
        return builder.initialized_input(name, value)

    rng_consumers = []
    probability_consumers = []
    rng_sources = {}

    def bind_frame(role, shape, dtype):
        if role.startswith("threefry_site:"):
            if tuple(shape) != (32, 32) or dtype != torch.int32:
                raise ValueError("The stochastic site changed its ThreeFry state tile")
            site = role.removeprefix("threefry_site:")
            input_completion.observe_frame(site)
            role = f"{DIRECT_ROLE_PREFIX}{len(rng_consumers):06d}"
            rng_consumers.append(site)
            value = builder.bind_frame_input(role, shape, dtype)
            # Capture the frame's producer name before a numerical owner
            # can rebind the wrapper to a completed destination.
            rng_sources[microbatch_role(builder.microbatch_index, role)] = trace.input_name(value)
            return value
        return builder.bind_frame_input(role, shape, dtype)

    with (ExitStack() as input_scopes,
          symbolic_streamed_boundaries(input_completion.boundary, initialize, builder.seed_input,
                                       input_frame=bind_frame, fixed_lookup_input=builder.fixed_lookup_input,
                                       auxiliary_outputs=input_completion.written,
                                       raw_gqa_initialization=raw_gqa_initialization),
          torch.autograd.set_multithreading_enabled(False)):
        try:
            executor = build_dense_executor(model, plan=plan, decoder_path=architecture.weight_map.decoder_path,
                device=torch.device("xla:0"), data_report=data_report, cache_root=Path(directory) / "dense-descriptors",
                runtime_source_hash=runtime_digest, frozen_rotary_compile_options=compiler_options,
                fp32_position_materializer=fp32_position_materializer,
                centered_position_materializer=centered_position_materializer,
                four_norm_position_materializer=four_norm_position_materializer,
                affine_gated_position_materializer=affine_gated_position_materializer,
                execution_reserved_bytes=DIRECT_COMMAND_RESERVATION_BYTES + DIRECT_SAFETY_RESERVATION_BYTES,
                public_bf16_loss_pressure=public_bf16_loss_pressure,
                **(dict(softcap_workspace_pressure=softcap_workspace_pressure) if softcap_workspace_pressure is not None else {}),
                dropout_seed=args.seed if lora_dropout or instantiated_has_training_dropout(model)
                or getattr(model, "_tt_dense_phased_sequential_owned", False) else None)
        except (NotImplementedError, ObservedSDPATrainingDropout) as error:
            from .request import CandidateDeclined

            evidence = dict(geometry=geometry)
            if isinstance(error, ObservedSDPATrainingDropout):
                evidence["attention_dropout_probability"] = error.probability
            raise CandidateDeclined("direct", "loaded_numerical_contract", "numerical_contract",
                str(error), evidence=evidence) from error
        engine, edges = executor.engine, executor.edges
        prepare_final_norm = getattr(getattr(edges, "output_edges", None), "prepare_symbolic_final_norm", None)
        if prepare_final_norm is not None:
            prepare_final_norm(batch_size=batch, sequence_length=sequence)
        phased = isinstance(engine.dropout_controller, PhasedDropoutController)
        promoted = (engine.promoted_probability_identity(sequence)
                    if isinstance(engine, OrdinalPartialTrainingEngine) else None)
        compact_attention = (promoted is not None or
            phased and type(engine.dropout_controller.frame().plan) is FunctionalForwardDropoutPlan)
        compiled_threefry = isinstance(engine.dropout_controller, CompiledTTDropoutController)
        from tt_finetune.runtime.dense_training_engine import DenseTrainingEngine

        # Promoted engines retire their active frame and advance their
        # own controller. Dense chains bind their frame from the same
        # completed prefix as the input tape.
        bind_clock = isinstance(engine, DenseTrainingEngine) and engine.dropout_controller is not None
        if (phased or compiled_threefry or promoted is not None) and (
                initial_step or initial_microstep or evaluation or initial_evaluation
                or (set(counts) != {1} and not callable(
                    getattr(engine, "validate_accumulation_window", None)))):
            raise ValueError("Direct ThreeFry dropout needs a fresh clock and an owned microbatch lifetime")
        splitmix = type(engine.dropout_controller) is DenseDropoutController
        if splitmix:
            from tt_finetune.runtime.native_splitmix_inputs import BATCHED_CLOCK

            authority = executor.report.packing_audit["dense_native_dropout"]
            if (batch != 1 and (authority.get("microstep_contract") != BATCHED_CLOCK
                    or authority.get("physical_batch_size") != batch)
                    or initial_step or initial_microstep
                    or evaluation or initial_evaluation or learning_rates is not None):
                raise ValueError("Direct SplitMix needs its observed fresh training clock")
            residual_width = architecture.architecture.hidden_size
            residual_rows = batch * sequence
            sites = {row["identity"]: (index, row) for index, row in enumerate(authority["sites"])}
            probability_sites = {
                layer.attention_execution_contract.probability_dropout
                for layer in engine.chain.layers
                if layer.attention_execution_contract.probability_dropout is not None
            }

            def bind_mask(frame, site, *, full_shape, row_start, rows):
                index, observed = sites[site.identity]
                if (frame.seed != authority["seed"] or not frame.training
                        or frame.microstep != clock - 1
                        or site.provenance() != observed or full_shape != (residual_rows, residual_width)
                        or rows != 32 or row_start % 32 or not 0 <= row_start <= residual_rows - rows):
                    raise ValueError("Direct mask differs from the original residual SplitMix owner")
                role = f"{SPLITMIX_PREFIX}{len(rng_consumers):06d}"
                rng_consumers.append((index, row_start))
                value = builder.bind_frame_input(role, (rows, residual_width), torch.bfloat16)
                rng_sources[microbatch_role(builder.microbatch_index, role)] = trace.input_name(value)
                return value

            def bind_probability(frame, site, geometry, *, row_start, column_start):
                index, observed = sites[site.identity]
                rows, columns = geometry.full_shape
                if (batch != 1 or frame.seed != authority["seed"] or not frame.training
                        or frame.microstep != clock - 1
                        or site not in probability_sites or site.provenance() != observed
                        or columns != sequence or rows % sequence or (row_start, column_start) != (0, 0)):
                    raise ValueError("Direct metadata differs from the canonical SplitMix probability owner")
                role = f"{PROBABILITY_PREFIX}{len(probability_consumers):06d}"
                probability_consumers.append((index, rows, columns))
                value = builder.bind_frame_input(role, (32, 32), torch.int32)
                rng_sources[microbatch_role(builder.microbatch_index, role)] = trace.input_name(value)
                return value

            input_scopes.enter_context(direct_splitmix_mask_scope(bind_mask, bind_metadata=bind_probability))
        ordinal = getattr(engine, "lora_input_dropout_runtime", None)
        base_ordinal = (isinstance(engine, (OrdinalPartialTrainingEngine, MixedParallelTrainingEngine))
                        and type(engine.dropout_controller) is OrdinalFP32DropoutController)
        if base_ordinal and ((set(counts) != {1} and not callable(
                getattr(engine, "validate_accumulation_window", None))) or initial_step or initial_microstep
                             or evaluation or initial_evaluation or learning_rates is not None
                             or ordinal is not None):
            raise ValueError("Direct promoted ordinal dropout requires its original fresh fixed training clock")
        ordinal_controller = (engine.dropout_controller if base_ordinal
                              else ordinal.controller if ordinal is not None else None)
        module_input = getattr(edges, "requires_native_module_input", False)
        plural = engine.packed.abi_version == "plural_typed_matrix_parameters_v1"
        if plural and (not module_input or learning_rates is None):
            raise ValueError("Distinct original optimizer lanes need explicit module and typed optimizer owners")
        typed_state = plural or (engine.packed.abi_version == "typed_matrix_parameters_v1"
                       and ((module_input and engine.packed.trainable_pages.dtype == torch.bfloat16)
                            or (engine.packed.trainable_pages.dtype == torch.float32
                                and (executor.plan.adapter_kind == "ia3" or ordinal is not None))))
        if (not typed_state and engine.packed.abi_version != "dense_adapters_v1"
                or (engine.dropout_controller is not None and not (phased or splitmix or base_ordinal or compiled_threefry))
                or lora_dropout != (ordinal is not None)
                or ordinal is not None and (not typed_state or evaluation or initial_evaluation)):
            raise ValueError("Dense preparation requires its original fixed-input packed update contract")
        if lanes:
            raise ValueError("The dense compiler did not bind all saved AdamW lanes")

        def loss_and_top(hidden, **options):
            builder.phase = "loss"
            return builder.boundary(edges.loss_and_top_gradient(
                hidden, labels, loss_contract="public_logits", **loss_divisor_options(count), **options))

        def recompute(hidden):
            builder.phase = "replay"
            # The original phase materializes this rank-3 hidden value. Its
            # replay owner also checks the identity passed to the causal head.
            result, = builder.boundary((engine.recompute_hidden(hidden),), preserve_wrappers=True)
            builder.phase = "loss"
            return result

        scalars = _symbolic_optimizer_schedule(args, engine, model, initial_step=initial_step,
            learning_rates=learning_rates, lora_plus_lr_ratio=lora_plus_lr_ratio)
        if module_input and (evaluation or initial_evaluation
                             or edges.vocabulary_size != model.get_input_embeddings().weight.shape[0]):
            raise ValueError("Direct module input requires the observed causal vocabulary and training endpoints")
        head_role = None if module_input else trace.input_name(edges.lm_head_weight)
        exports = {}
        if (phased and restore_phased_input) or base_ordinal:
            optimizer = engine.update_engine.adamw_owner
            if getattr(optimizer, "experimental_backend", None) == "adamw_descriptor_owner_metadata_templates_v2":
                from .structural import pin, read

                manifest = Path(optimizer.descriptor_bundle).resolve(strict=True) / "manifest.json"
                if read(manifest)["phase_sha256"] != optimizer.descriptor_hashes:
                    raise ValueError("Packed AdamW descriptor manifest differs from the selected numerical owner")
                exports["direct_packed_optimizer_descriptor_manifest"] = pin(manifest)
        replay_memory = executor.report.packing_audit.get("dense_scaled_rms_owned_memory")
        if replay_memory is not None and "replay_checkpoint_schedule" in replay_memory:
            exports["original_dense_replay_memory"] = {
                key: replay_memory[key] for key in (
                    "contract", "replay_checkpoint_schedule", "estimated_device_bytes",
                    "budget_bytes", "original_full_checkpoint_estimated_device_bytes",
                    "physical_batch_size", "physical_sequence_buckets",
                    "actual_completed_layer_cache_retirement",
                    "maximum_live_expanded_checkpoint_layers", "inputs_are_original_joint_NOT_reported_SDK",
                    "device_budget_unchanged",
                )
            }
        if module_input:
            from tt_finetune.runtime.native_module_inputs import source_document

            exports["module_input"] = source_document(executor)
        compact_rows = getattr(model, "_tt_token_row_native_contract", None)
        row_checkpoint_types = {}
        if args.gradient_checkpointing:
            from tt_finetune.runtime.native_checkpointing import bind_native_checkpointing

            policy = bind_native_checkpointing(model, executor)
            if policy is None:
                raise ValueError("The dense loader did not preserve the Native checkpointing request")
            exports["native_gradient_checkpointing"] = policy
        clock = initial_microstep
        if ordinal_controller is not None:
            controller = ordinal_controller.provenance()
            exports["ordinal_inputs"] = dict(controller, buckets={
                str(sequence): rows for sequence, rows in controller["buckets"].items()
            })
        if initial_evaluation:
            builder.trace.destination_rebindings = {}
            try:
                start = _trace_heldout(builder, engine, edges, input_shape, initial=True)
                exports["initial_heldout"] = dict(start, destination_rebindings=builder.trace.destination_rebindings)
            finally:
                builder.trace.destination_rebindings = None
        for index, (item, count) in enumerate(zip(scalars, counts, strict=True)):
            builder.step_index = index
            builder.microbatch_index = 0
            builder.input_frame.clear()
            rng_consumers.clear()
            probability_consumers.clear()
            rng_sources.clear()
            start = len(builder.regions)
            optimizer_inputs = None
            if learning_rates is not None:
                item, optimizer_inputs = builder.bind_scheduled_optimizer(engine, initial_step + index, learning_rates)
            if bind_clock:
                engine.dropout_controller.set_microstep(clock)
            window = symbolic_gradient_window(engine, count)
            frame_inputs = {}
            for micro in range(count):
                builder.microbatch_index = micro
                if phased or compiled_threefry or promoted is not None or splitmix:
                    probability_consumers.clear()
                    rng_consumers.clear()
                    rng_sources.clear()
                label_name = "labels" if index == 0 else f"labels.{index}"
                labels = trace.input(microbatch_role(micro, label_name), shape, torch.int64)
                builder.phase = "forward"
                if bind_clock:
                    engine.dropout_controller.set_microstep(clock)
                    clock += 1
                if ordinal is not None:
                    ordinal.prepare(sequence=sequence, batch_size=batch, microstep=clock, training=True)
                    clock += 1
                if module_input:
                    ids = builder.bind_frame_input("input_ids", shape, torch.int64)
                    hidden = edges.prepare_initial_hidden(input_shape, device_input_ids=ids)
                    if compact_rows is not None:
                        row_checkpoint_types.update(_compact_row_checkpoint_ports(edges.inputs, trace))
                    if index == 0 and micro == 0:
                        exports["module_predecoder_output"] = trace.input_name(hidden)
                else:
                    with input_completion.preparing(engine, sequence):
                        hidden = edges.embed(input_shape)
                        input_completion.complete(hidden)
                if compact_attention:
                    from tt_finetune.runtime.native_batch_context import bind_compact_context

                    context = builder.bind_frame_input("attention_context", (batch * sequence, 32), torch.float32)
                    bind_compact_context(executor, context)
                    frame_inputs[microbatch_role(micro, "attention_context")] = trace.input_name(context)
                final = engine.forward_hidden(hidden)
                if getattr(engine, "compiled_replay_owner", None) is None:
                    loss, top = loss_and_top(final)
                else:
                    # Materialize reported forward before replacing replay scratch.
                    final, = builder.boundary((final,))
                    loss, top = engine.compiled_replay_loss(hidden, final, loss_and_top, recompute=recompute)
                builder.phase = "backward"
                backward = engine.backward_raw(hidden, top)
                if plural:
                    # The original optimizer checks the identity of the
                    # completed gradient generation, including its tuple.
                    gradients, _ = backward
                    leaves, _ = tensor_tree_boundary(backward, builder.boundary)
                    if any(original is not leaf for original, leaf in zip(gradients, leaves, strict=True)):
                        raise ValueError("Direct backward changed the completed typed gradient owner")
                elif backward[1] is None:
                    # A frozen input owner may declare no input adjoint.
                    gradients, = builder.boundary((backward[0],))
                else:
                    gradients, _ = builder.boundary(backward)
                if window is not None:
                    gradients = window.accumulate(gradients)
                if module_input:
                    frame_inputs[microbatch_role(micro, "input_ids")] = trace.input_name(ids)
                else:
                    lookup = builder.input_frame[microbatch_role(micro, "token_lookup_rows")]
                    frame_inputs[microbatch_role(micro, "initial_hidden")] = trace.input_name(lookup)
                frame_inputs[microbatch_role(micro, "labels")] = trace.input_name(labels)
                if ordinal_controller is not None:
                    for site in range(len(ordinal_controller.sites_by_sequence[sequence])):
                        role = microbatch_role(micro, f"ordinal_site_{site:06d}")
                        frame_inputs[role] = trace.input_name(builder.input_frame[role])
                exports[microbatch_role(micro, f"loss.{index+1}")] = trace.input_name(loss)
                if phased or compiled_threefry or promoted is not None:
                    identity = (promoted if promoted is not None else
                                executor.report.packing_audit["dense_native_dropout"] if compiled_threefry
                                else engine.dropout_controller.provenance())
                    document = direct_threefry_inputs(identity, rng_consumers, geometry)
                    if exports.setdefault("threefry_inputs", document) != document:
                        raise ValueError("Direct ThreeFry updates changed their ordered stochastic consumers")
                    frame_inputs.update(rng_sources)
                if splitmix:
                    document = dict(identity=authority, order=tuple(rng_consumers), width=residual_width)
                    if probability_consumers:
                        document["probability"] = tuple(probability_consumers)
                    if exports.setdefault("splitmix_inputs", document) != document:
                        raise ValueError("Direct SplitMix frames changed their ordered stochastic consumers")
                    frame_inputs.update(rng_sources)
            if input_completion.markers:
                exports["direct_input_completion"] = input_completion.markers
            if builder.auxiliary_outputs:
                raise ValueError("Dense update left written destination aliases pending")
            builder.microbatch_index = 0
            builder.finish_update(engine, gradients, item, index=index, start=start,
                                  frame_inputs=frame_inputs, optimizer_inputs=optimizer_inputs)
            if window is not None:
                window.finish_update()
        exports["terminal_optimizer_state"] = builder.optimizer_state_roles(engine.update_engine.optimizer_state)
        if evaluation:
            exports["heldout"] = _trace_heldout(builder, engine, edges, input_shape)
    if row_checkpoint_types:
        produced, consumed = set(), set()
        for _, interface in builder.regions.values():
            for direction, seen in (("inputs", consumed), ("outputs", produced)):
                for port in interface[direction]:
                    if port["name"] in row_checkpoint_types:
                        port["compact_row_checkpoint"] = row_checkpoint_types[port["name"]]
                        seen.add(port["name"])
        if produced != consumed or produced != row_checkpoint_types.keys():
            raise ValueError("Compact row checkpoint must connect an actual forward producer and backward consumer")
    phase_timings.update(symbolic_region_count=len(builder.regions),
                         stablehlo_serialization_seconds=trace.stablehlo_seconds,
                         symbolic_port_discovery_seconds=trace.port_discovery_seconds)
    return engine.packed, builder.regions, builder.initializers, exports, builder.optimizer_generations, head_role


def _compact_row_checkpoint_ports(owner, trace):
    from tt_finetune.runtime.native_compact_token_row_family import compact_row_expression_relation
    from tt_finetune.runtime.native_owner_families import _metadata

    expression = owner.observation.expression
    relation = compact_row_expression_relation(_metadata(expression.provenance()))
    saved = owner.pending
    if (relation["kind"] != "compact_tail_embedding" or not relation["trainable_delta"]
            or relation["vocabulary"] > 2**31 or saved is None
            or saved.expression_sha256 != expression.sha256 or saved.generation != owner.generation):
        raise ValueError("Compact row checkpoint lost its actual bounded embedding source")
    nodes = {node.index: node for node in expression.forward_nodes}
    contracts = {
        "aten.clamp.default": ("Int32", [0, relation["rows"] - 1]),
        "aten.unsqueeze.default": ("BFloat16", [0, 1]),
    }
    ports = {}
    for index, tensor in saved.bindings:
        node = nodes[index]
        storage, bounds = contracts[node.operator]
        if tensor.dtype != node.dtype or tuple(tensor.shape) != node.shape:
            raise ValueError("Compact row checkpoint changed its observed saved tensor geometry or dtype")
        ports[trace.input_name(tensor)] = dict(storage=storage, bounds=bounds, expression_sha256=expression.sha256)
    if len(ports) != len(contracts):
        raise ValueError("Compact row checkpoint must retain its two distinct source indices and mask tensors")
    return ports


@torch.no_grad()
def _trace_heldout(builder, engine, edges, input_shape, *, initial=False):
    """Use the live packed parameter generation and a separate evaluation frame."""
    from tt_finetune.runtime.causal_lm import causal_evaluation_loss

    engine.validate_checkpoint_boundary()
    trace = builder.trace
    state = engine.optimizer_state
    state_role = trace.input_name(state)
    training_initializers = set(builder.initializers)
    builder.step_index = -1 if initial else len(builder.optimizer_generations)
    builder.input_frame.clear()
    label_role = "initial_evaluation.labels" if initial else "evaluation.labels"
    labels = trace.input(label_role, input_shape.shape, torch.int64)
    start = len(builder.regions)
    builder.phase = "evaluation_forward"
    # This is the supported fixed-input dense owner. Other input semantics
    # need their own typed roles and cannot borrow the training lookup frame.
    if (getattr(edges, "requires_native_module_input", False)
            or getattr(edges, "requires_training_lifetime", False)
            or getattr(engine, "native_dynamic_rotary_inputs", None) is not None):
        raise ValueError("Dense evaluation requires its declared static input owner")
    hidden = engine.forward_inference(edges.embed(input_shape, training=False))
    builder.phase = "evaluation_loss"
    loss = causal_evaluation_loss(edges, hidden, labels)
    loss, = builder.boundary((loss,))
    engine.validate_checkpoint_boundary()
    if trace.input_name(engine.optimizer_state) != state_role or engine.optimizer_state is not state:
        raise ValueError("Dense evaluation changed the optimizer state generation")
    return dict(state=state_role, labels=trace.input_name(labels), loss=trace.input_name(loss),
                token_lookup=trace.input_name(builder.input_frame["token_lookup_rows"]),
                initializers=sorted(builder.initializers.keys() - training_initializers),
                regions=list(builder.regions)[start:])

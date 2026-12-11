"""Trace the original streamed update's numerical regions and ownership edges."""

from functools import partial
from types import SimpleNamespace

import torch

from tt_finetune.runtime.native_update_contract import microbatch_role

from .direct_causal import causal_loss_region
from .direct_initializers import original_dense_seed_identity, tensor_bytes
from .direct_regions import DirectRegionTrace


class StreamedUpdateTrace:
    def __init__(self, initializer_store=None):
        self.trace = DirectRegionTrace()
        self.regions = {}
        self.initializers = {}
        self.loss_parameters = {}
        self.optimizer_generations = []
        self.initializer_store = initializer_store
        self.phase = "initialize"
        self.input_frame = {}
        self.auxiliary_outputs = {}
        self.step_index = 0
        self.microbatch_index = 0

    def seed(self, layer, name, shape, dtype, prefix):
        role = f"layer{layer}.seed.{name}"
        return self.seed_input(role, shape, dtype, prefix,
                               streamed_seed_role=microbatch_role(self.microbatch_index, f"{self.phase}.{role}")
                               if len(prefix) == 11 else None)

    def seed_input(self, name, shape, dtype, prefix, *, streamed_seed_role=None):
        if dtype == torch.int32 and len(prefix) == 12:
            # Original ThreeFry destinations have the same dense tag digits,
            # but converting them to Int32 leaves only the terminal one.
            tag = torch.tensor(prefix, dtype=dtype)
            if (tuple(shape) != (32, 32) or streamed_seed_role is not None
                    or tag.tolist() != [0] * 11 + [1]):
                raise ValueError("Direct Int32 workspace changed its original state destination tag")
            initial = torch.zeros(shape, dtype=dtype)
            initial.reshape(-1)[:len(prefix)].copy_(tag)
            return self.initialized_input(name, initial)
        role = f"{name}.{len(self.initializers)}"
        recipe = dict(kind="streamed_seed", shape=list(shape), dtype=str(dtype), prefix=list(prefix))
        self.initializers[role] = recipe
        if streamed_seed_role is not None:
            recipe["streamed_seed_role"] = streamed_seed_role
        elif len(prefix) == 12:
            words = tensor_bytes(torch.tensor(prefix, dtype=dtype))
            recipe["dense_seed_identity"] = original_dense_seed_identity(words, dtype=str(dtype), shape=shape)
        return self.trace.input(role, shape, dtype)

    def initialized_input(self, name, tensor):
        from hashlib import sha256

        role = f"{name}.{len(self.initializers)}"
        self.initializers[role] = {
            "kind": "streamed_initializer", "shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "literal_initializer_role": name,
        }
        if tensor.dtype == torch.int64:
            low, high = torch.aminmax(tensor)
            self.initializers[role]["observed_signed_range"] = [int(low), int(high)]
        if self.initializer_store is None:
            self.initializers[role]["sha256"] = sha256(tensor_bytes(tensor)).hexdigest()
        else:
            recipe = self.initializer_store.literal(tensor)
            self.initializers[role].update(sha256=recipe["sha256"], native=recipe)
        return self.trace.input(role, tensor.shape, tensor.dtype)

    def fixed_lookup_input(self, name, tensor, source_producer):
        value = self.initialized_input(name, tensor)
        recipe = self.initializers[self.trace.input_name(value)]
        recipe["fixed_lookup_source"] = source_producer
        return value

    def defer_auxiliary_outputs(self, values):
        """Seal all written destinations at the next existing region fence."""
        for value in values:
            if id(value) in self.auxiliary_outputs or self.trace.is_input(value):
                raise ValueError("A written alias must have one pending generation")
            self.trace.input_name(value)  # Reject undeclared or functional destinations.
            self.auxiliary_outputs[id(value)] = value

    def boundary(self, tensors, *, preserve_wrappers=False):
        pending = {id(value): value for value in tensors if not self.trace.is_input(value)}
        if not pending:
            return tensors
        pending.update(self.auxiliary_outputs)
        self.auxiliary_outputs.clear()
        outputs = self.record_boundary(pending.values())
        leaves = {identity: self.trace.publish_output(role, value, preserve_wrapper=preserve_wrappers)
                  for identity, (role, value) in zip(pending, outputs.items(), strict=True)}
        return tuple(leaves.get(id(value), value) for value in tensors)

    def record_boundary(self, values):
        name = f"{self.phase}.{len(self.regions)}"
        outputs = {f"{name}.{index}": value for index, value in enumerate(values)}
        graph, interface = self.trace.finish(outputs, region_boundary=True)
        interface = dict(interface, training_phase=self.phase)
        if self.microbatch_index:
            interface["microbatch_index"] = self.microbatch_index
        self.regions[name] = graph, interface
        return outputs

    def bind_frame_input(self, role, shape, dtype):
        role = microbatch_role(self.microbatch_index, role)
        if role in self.input_frame:
            raise ValueError("A training region needs a separate input owner for each lookup")
        name = role if self.step_index == 0 else f"{role}.{self.step_index}"
        value = self.trace.input(name, shape, dtype)
        self.input_frame[role] = value
        return value

    def bind_scheduled_optimizer(self, engine, previous_step, learning_rates):
        from tt_finetune.runtime.native_optimizer_inputs import scheduled_adamw_inputs, source_values

        # The last symbolic generations may extend beyond the invocation. The
        # rate is a typed data port, never a compile-time specialization.
        rate = learning_rates[min(previous_step, len(learning_rates) - 1)]
        values = source_values(previous_step, rate)
        inputs = {role: self.bind_frame_input(role, tensor.shape, tensor.dtype)
                  for role, tensor in values.items() if previous_step or role != "optimizer_previous_step"}
        return scheduled_adamw_inputs(inputs, initial_update=previous_step == 0, device=engine.device), inputs

    def optimizer_state_roles(self, state):
        lanes = state if isinstance(state, tuple) else (state,)
        if not all(self.trace.is_input(lane) for lane in lanes):
            raise ValueError("AdamW must bind its actual declared state generations")
        roles = tuple(self.trace.input_name(lane) for lane in lanes)
        if not isinstance(state, tuple):
            return roles[0]
        if len(roles) < 2 or len(set(roles)) != len(roles):
            raise ValueError("Typed AdamW must use distinct declared precision lanes")
        return roles

    def finish_update(self, engine, gradients, scalars, *, index, start, frame_inputs,
                      optimizer_inputs=None):
        self.phase = "optimizer"
        optimizer = engine.update_engine
        trace = self.trace
        state = optimizer.optimizer_state
        state_role = self.optimizer_state_roles(state)
        if optimizer_inputs is None:
            if isinstance(state_role, tuple):
                raise ValueError("Distinct optimizer lanes require the original typed AdamW schedule")
            bank = optimizer._optimizer_output_index
            destination = optimizer._optimizer_outputs[bank]
            if destination is state or not trace.is_input(destination):
                raise ValueError("AdamW must bind distinct input and destination generations")
            destination_role = trace.input_name(destination)
            update_ports = dict(decay=trace.input_name(scalars.decay_factor),
                                denominator_scale=trace.input_name(scalars.denominator_scale),
                                scaled_epsilon=trace.input_name(scalars.scaled_epsilon))
            updated = engine.clip_adamw(gradients, scalars)
            if optimizer._optimizer_outputs[bank] is not updated or optimizer._optimizer_output_index == bank:
                raise ValueError("Packed optimizer failed to rotate its physical destination owner")
        else:
            bank = destination_role = None
            update_ports = {name: trace.input_name(value) for name, value in optimizer_inputs.items()}
            updated = engine.clip_adamw(gradients, scalars)
            if optimizer.optimizer_state is not updated:
                raise ValueError("Typed AdamW did not publish its actual committed result")
        updated_role = self.optimizer_state_roles(updated)
        old = (state_role,) if isinstance(state_role, str) else state_role
        new = (updated_role,) if isinstance(updated_role, str) else updated_role
        if len(old) != len(new) or set(old).intersection(new):
            raise ValueError("AdamW did not advance its state generation")
        self.optimizer_generations.append(dict(
            step=index + 1, destination_bank=bank, state_input=state_role,
            destination=destination_role, state_output=updated_role,
            regions=list(self.regions)[start:],
            update_inputs={**frame_inputs, **update_ports},
        ))


def _fixed_packed_schedule(args, engine, *, initial_step=0):
    from tt_finetune.runtime.resident_training_ops import _adamw_scalars, _adamw_schedule_steps

    if (args.optim not in ("adamw", "adamw_torch") or args.lr_scheduler_type != "constant"
            or args.warmup_steps or args.warmup_ratio
            or args.max_steps is None or args.max_steps <= 0 or args.learning_rate <= 0
            or args.per_device_train_batch_size != engine.packed.shape.batch_size
            or (args.adam_beta1, args.adam_beta2, args.adam_epsilon) != (0.9, 0.999, 1e-8)):
        raise ValueError("Fixed-LR packed AdamW trace requires the original eligible training contract")
    engine.configure_gradient_clipping(args.max_grad_norm)
    schedule = _adamw_schedule_steps(args.max_steps + initial_step, device=engine.device)[initial_step:]
    scalars = []
    for step in schedule:
        item = _adamw_scalars(step=step, learning_rate=args.learning_rate, beta1=args.adam_beta1,
                              beta2=args.adam_beta2, epsilon=args.adam_epsilon,
                              weight_decay=args.weight_decay, device=engine.device)
        scalars.append(type(item)(*engine.canonicalize_device_tensors(
            item.decay_factor, item.denominator_scale, item.scaled_epsilon)))
    return scalars


def _symbolic_optimizer_schedule(args, engine, model, *, initial_step, learning_rates, lora_plus_lr_ratio):
    if learning_rates is None:
        return _fixed_packed_schedule(args, engine, initial_step=initial_step)

    from tt_finetune.runtime.native_optimizer_inputs import scheduled_parameter_multipliers

    multipliers = (scheduled_parameter_multipliers(model, lora_plus_lr_ratio)
                   if lora_plus_lr_ratio is not None else dict.fromkeys(engine.packed.norm_parameter_order, 1.0))
    engine.configure_gradient_clipping(args.max_grad_norm)
    engine.update_engine.configure_scheduled_optimizer(multipliers=multipliers,
        beta1=args.adam_beta1, beta2=args.adam_beta2, epsilon=args.adam_epsilon, weight_decay=args.weight_decay)
    return (None,) * args.max_steps


def symbolic_window_counts(args, counts):
    if counts is None and args.gradient_accumulation_steps == 1:
        return (1,) * args.max_steps
    if (counts is None or len(counts) != args.max_steps
            or any(type(count) is not int or not 1 <= count <= args.gradient_accumulation_steps for count in counts)):
        raise ValueError("Symbolic accumulation needs the exact observed microbatch counts")
    return counts


def symbolic_gradient_window(engine, count):
    from tt_finetune.runtime.native_gradient_window import PackedGradientWindow

    return PackedGradientWindow(engine, microbatches=count) if count > 1 else None


def trace_streamed_gradients(packed, model, descriptor, mapping, *, numerical_contract):
    """Build forward, replay, causal loss and packed backward without device I/O."""
    from tt_finetune.runtime.segmented_resident_engine import symbolic_streamed_boundaries

    builder = StreamedUpdateTrace()
    with symbolic_streamed_boundaries(builder.boundary, builder.initialized_input):
        engine, hidden = _bind_streamed(builder, packed, numerical_contract)
        inputs, loss_expression = _loss_inputs(builder, packed, model, descriptor, mapping, 0)
        loss, gradients, bottom_gradient = _emit_gradients(builder, engine, hidden, inputs, loss_expression)
        exported = {"loss": builder.trace.input_name(loss), "packed_gradients": builder.trace.input_name(gradients),
                    "bottom_gradient": builder.trace.input_name(bottom_gradient)}
    return builder.regions, builder.initializers, exported


def trace_streamed_updates(packed, model, descriptor, mapping, *, numerical_contract,
                          descriptor_bundle, args, initializer_store=None, phase_timings=None,
                          initial_step=0, learning_rates=None, lora_plus_lr_ratio=None, microbatch_counts=None,
                          loss_memory=None, fresh_optimizer_state=False):
    """Verify several transitions of the original packed optimizer.

    Each update is expanded for checking destination rotation and evolving
    state. Production planning will fold equivalent regions into recurrence.
    """
    from tt_finetune.runtime.segmented_resident_engine import symbolic_streamed_boundaries

    builder = StreamedUpdateTrace(initializer_store)
    trace = builder.trace
    exported = {}
    counts = symbolic_window_counts(args, microbatch_counts)
    materialize_batched_head_inputs = (loss_memory is not None
        and loss_memory.get("selected_public_batched_loss_memory") is not None)
    with symbolic_streamed_boundaries(builder.boundary, builder.initialized_input, builder.seed_input):
        engine, first_hidden = _bind_streamed(builder, packed, numerical_contract,
            descriptor_bundle=descriptor_bundle,
            initialize_original_packed_state=materialize_batched_head_inputs and fresh_optimizer_state)
        if args.gradient_checkpointing:
            from tt_finetune.runtime.native_checkpointing import bind_native_checkpointing_owner

            exported["native_gradient_checkpointing"] = bind_native_checkpointing_owner(model, engine)
        bind_edges = None
        if loss_memory is not None:
            from tt_finetune.runtime.public_bf16_nll_batched_memory import require_bound_batched_replay_loss_memory
            from tt_finetune.runtime.public_bf16_nll_storage import BATCHED_WORD_HANDOFF_POLICY, configure_public_bf16_nll_storage

            engine.sequence_buckets = (packed.shape.sequence_length,)
            def bind_edges(edges):
                current = getattr(engine, "public_bf16_nll_binding", None)
                if current is not None:
                    if not (current.edges.lm_head_weight is edges.lm_head_weight
                            and current.edges.final_norm_weight is edges.final_norm_weight):
                        raise ValueError("Bounded loss changed its frozen head owners")
                    return current.edges
                binding = configure_public_bf16_nll_storage(edges, engine,
                    batch_size=packed.shape.batch_size, sequence_buckets=engine.sequence_buckets,
                    policy=BATCHED_WORD_HANDOFF_POLICY)
                require_bound_batched_replay_loss_memory(loss_memory, binding)
                return edges
        scalars = _symbolic_optimizer_schedule(args, engine, model, initial_step=initial_step,
            learning_rates=learning_rates, lora_plus_lr_ratio=lora_plus_lr_ratio)
        for index, (item, count) in enumerate(zip(scalars, counts, strict=True)):
            builder.step_index = index
            builder.microbatch_index = 0
            builder.input_frame.clear()
            start = len(builder.regions)
            optimizer_inputs = None
            if learning_rates is not None:
                item, optimizer_inputs = builder.bind_scheduled_optimizer(engine, initial_step + index, learning_rates)
            window = symbolic_gradient_window(engine, count)
            frame_inputs = {}
            for micro in range(count):
                builder.microbatch_index = micro
                hidden_role = microbatch_role(micro, "initial_hidden")
                hidden = first_hidden if index == 0 and micro == 0 else trace.input(
                    f"{hidden_role}.{index}", first_hidden.shape, first_hidden.dtype,
                )
                inputs, loss_expression = _loss_inputs(builder, packed, model, descriptor, mapping, index,
                                                      loss_divisor=count, bind_edges=bind_edges)
                loss, gradients, _ = _emit_gradients(builder, engine, hidden, inputs, loss_expression,
                    materialize_batched_head_inputs=materialize_batched_head_inputs)
                if window is not None:
                    gradients = window.accumulate(gradients)
                frame_inputs[hidden_role] = trace.input_name(hidden)
                frame_inputs[microbatch_role(micro, "labels")] = trace.input_name(inputs["labels"])
                exported[microbatch_role(micro, f"loss.{index+1}")] = trace.input_name(loss)
            builder.microbatch_index = 0
            builder.finish_update(engine, gradients, item, index=index, start=start,
                                  frame_inputs=frame_inputs, optimizer_inputs=optimizer_inputs)
            if window is not None:
                window.finish_update()
        exported["terminal_optimizer_state"] = trace.input_name(engine.update_engine.optimizer_state)
    if phase_timings is not None:
        phase_timings.update(symbolic_region_count=len(builder.regions),
                             stablehlo_serialization_seconds=trace.stablehlo_seconds,
                             symbolic_port_discovery_seconds=trace.port_discovery_seconds)
    return builder.regions, builder.initializers, exported, builder.optimizer_generations


def _bind_streamed(builder, packed, numerical_contract, *, descriptor_bundle=None,
                   initialize_original_packed_state=False):
    from tt_finetune.runtime.resident_engine import PackedUpdateEngine
    from tt_finetune.runtime.streamed_layer import streamed_rotary_tables
    from tt_finetune.runtime.streamed_layer_chain import StreamedLayerChain
    from tt_finetune.runtime.streamed_training_engine import StreamedTrainingEngine

    trace = builder.trace
    shape = packed.shape
    state = None
    if descriptor_bundle is None or not initialize_original_packed_state:
        rows, columns = packed.trainable_pages.shape
        state = trace.input("optimizer_state", (3 * rows, columns), packed.trainable_pages.dtype)
    initial_hidden = trace.input("initial_hidden",
                                 (shape.batch_size, shape.sequence_length, shape.hidden_features),
                                 torch.bfloat16)
    frozen = [
        {name: trace.input(f"layer{layer}.frozen.{name}", tensor.shape, tensor.dtype)
         for name, tensor in zip(packed.frozen_slot_names, packed.block_template, strict=True)}
        for layer in range(shape.layers)
    ]
    rotary = None
    modes = [shape.position_mode(layer) for layer in range(shape.layers)]
    if "split_half_rope" in modes:
        if packed.rotary_pages is None or packed.rotary_pages.device.type != "cpu":
            raise ValueError("Direct graph requires the original frozen CPU rotary pages")
        tables = tuple(value.contiguous() for value in streamed_rotary_tables(packed))
        # The original owner unpacks the tables on HOST before device layout.
        # Distinct caller inputs keep the layer owners independent.
        rotary = [
            None if mode == "none" else tuple(
                builder.initialized_input(f"layer{layer}.rotary.{name}", table)
                for name, table in zip(("cosine", "sine"), tables, strict=True)
            )
            for layer, mode in enumerate(modes)
        ]
    chain = StreamedLayerChain(
        packed, device=initial_hidden.device, numerical_contract=numerical_contract,
        placed_frozen=frozen, seed_input=builder.seed, placed_rotary=rotary,
    )
    optimizer = (SimpleNamespace(optimizer_state=state) if descriptor_bundle is None else
                 PackedUpdateEngine(packed, descriptor_bundle=descriptor_bundle, device=initial_hidden.device,
                                    compiled_norm_math=True, bf16_rounding_contract=True, prepared_state=state))
    engine = StreamedTrainingEngine._bind_symbolic_components(
        chain, optimizer, numerical_contract=numerical_contract,
    )
    if descriptor_bundle is not None:
        engine.materialize_device_state()
    return engine, initial_hidden


def _loss_inputs(builder, packed, model, descriptor, mapping, index, *, loss_divisor=1, bind_edges=None):
    ports, expression, edges_for = causal_loss_region(
        model, descriptor, mapping, batch_size=packed.shape.batch_size,
        sequence_length=packed.shape.sequence_length, loss_divisor=loss_divisor,
    )
    values = {}
    for name, (extent, dtype) in ports.items():
        if name == "hidden":
            continue
        if name != "labels" and name in builder.loss_parameters:
            values[name] = builder.loss_parameters[name]
            continue
        role = microbatch_role(builder.microbatch_index, name if index == 0 else f"{name}.{index}") if name == "labels" else name
        values[name] = builder.trace.input(role, extent, dtype)
        if name != "labels":
            builder.loss_parameters[name] = values[name]
    if bind_edges is not None:
        expression = partial(expression, edges=bind_edges(edges_for(values)))
    return values, expression


def _emit_gradients(builder, engine, initial_hidden, loss_inputs, loss_expression, *,
                    materialize_batched_head_inputs=False):
    chain = engine.chain
    builder.phase = "forward"
    final_hidden = engine.forward_hidden(initial_hidden)
    if materialize_batched_head_inputs:
        # The original batched loss takes completed rank-three hidden generations.
        final_hidden, = chain._boundary((final_hidden,))
    builder.phase = "replay"
    replayed = engine.recompute_hidden(initial_hidden)
    if materialize_batched_head_inputs:
        replayed, = chain._boundary((replayed,))
    builder.phase = "loss"
    output = loss_expression({**loss_inputs, "hidden": final_hidden}, replay=replayed)
    loss, top_gradient = chain._boundary((output["loss"], output["decoder_gradient"]))
    builder.phase = "backward"
    gradients, bottom_gradient = engine.backward_raw(initial_hidden, top_gradient)
    gradients, bottom_gradient = chain._boundary((gradients, bottom_gradient))
    return loss, gradients, bottom_gradient

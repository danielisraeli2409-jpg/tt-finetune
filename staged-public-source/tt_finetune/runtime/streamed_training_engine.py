"""Opt-in composition of the streamed decoder and existing exact optimizer.

No new numerical kernels or automatic public admission. The public resident
training adapter can consume this interface once evolving qualification passes.
"""
import torch

from .resident_engine import PackedUpdateEngine, ResidentStepResult
from .streamed_layer_chain import StreamedLayerChain


class StreamedTrainingEngine:
    execution_family = "streamed_resident"
    host_partition_scheduler = True
    # These counts require emitted-IR/program evidence, not multiplication of
    # Python wrapper counts. Never label the layered chain one custom call.
    public_custom_calls_per_step = None
    physical_programs_per_step = None
    physical_program_breakdown = None

    def __init__(self,packed,*,descriptor_bundle,device,numerical_contract=None):
        from .streamed_compiled_replay import is_original_compiled_contract
        if numerical_contract is not None and not is_original_compiled_contract(numerical_contract):
            raise ValueError('unknown streamed numerical contract')
        self._bind_state(packed, device=device, numerical_contract=numerical_contract)
        selection=({'numerical_contract':numerical_contract} if numerical_contract is not None else {})
        self.chain = StreamedLayerChain(packed,device=device,**selection)
        self.update_engine = PackedUpdateEngine(packed,descriptor_bundle=descriptor_bundle,
            device=device,compiled_norm_math=True,bf16_rounding_contract=True)
        self.materialize_device_state()
        self._bind_replay()

    def _bind_state(self, packed, *, device, numerical_contract):
        self.numerical_contract=numerical_contract
        self._streamed_compiled_replay_owner=None
        self.packed = packed
        self.device = torch.device(device)
        # Frozen decoder activations and trainable optimizer state can have
        # different source types (e.g. BF16 model with FP32 IA3 scales).
        self.activation_dtype=getattr(getattr(packed,'canonical',None),'embedding_weight',packed.trainable_pages).dtype
        self.compiled_backward_recompute = False
        self._materialized = False
        self._pending_shape = None
        self._pending_gradients = None
    def _bind_replay(self):
        if self.numerical_contract is not None:
            from .streamed_compiled_replay import StreamedCompiledReplay
            self._streamed_compiled_replay_owner=StreamedCompiledReplay(self)
            self.compiled_backward_recompute=True

    @classmethod
    def _bind_symbolic_components(cls, chain, update_engine, *, numerical_contract):
        from .segmented_resident_engine import building_symbolic_streamed_graph
        if not building_symbolic_streamed_graph():
            raise RuntimeError("Symbolic owners belong to the isolated compiler worker")
        engine = cls.__new__(cls)
        engine._bind_state(chain.packed, device=chain.device, numerical_contract=numerical_contract)
        engine.chain = chain
        engine.update_engine = update_engine
        engine._bind_replay()
        return engine

    def canonicalize_device_tensors(self,*values):
        return self.chain._boundary(values)

    def validate_checkpoint_boundary(self):
        if getattr(self, '_gradient_window', None) is not None:
            raise RuntimeError('Checkpoint requires a complete accumulated optimizer update')
        self.validate_geometry_boundary()

    def validate_geometry_boundary(self):
        # Rebinding a loss workspace does not publish or replace optimizer
        # state. Only retired microbatches may retain the owned accumulator.
        window = getattr(self, '_gradient_window', None)
        if window is not None:
            window.require_next_microbatch(self)
        # Preserve unselected legacy behavior. Selected loss transactions must
        # be idle before saving/exporting/replacing any shared optimizer state.
        binding=getattr(self,'public_bf16_nll_binding',None)
        if binding is None:
            return
        binding.validate_idle()
        if (self._pending_shape is not None or self._pending_gradients is not None
                or self.chain._pending or self.chain._failed):
            raise RuntimeError('selected streamed loss requires a healthy idle checkpoint generation')

    def configure_gradient_clipping(self,maximum):
        if (getattr(self,'_pending_shape',None) is not None or getattr(self,'_pending_gradients',None) is not None
                or getattr(self, '_gradient_window', None) is not None):
            raise RuntimeError('gradient policy requires an idle training owner')
        self.update_engine.configure_gradient_clipping(maximum)

    def materialize_device_state(self):
        if self._materialized:
            return
        values = self.update_engine.device_state_tensors()
        leaves = []
        for start in range(0,len(values),4):
            leaves.extend(self.canonicalize_device_tensors(*values[start:start+4]))
        self.update_engine.rebind_device_state_tensors(tuple(leaves))
        self.update_engine.stage_adamw_device_layout(self.canonicalize_device_tensors)
        self._materialized = True

    def retire_fixed_optimizer_destinations(self):
        """Scheduled AdamW has its own publication owner after materialization."""
        self.validate_checkpoint_boundary()
        update = self.update_engine
        if (not self._materialized or not hasattr(update, "_scheduled_optimizer")
                or len(update._optimizer_outputs) != 2 or update._optimizer_output_index != 0
                or any(value is update.optimizer_state for value in update._optimizer_outputs)):
            raise RuntimeError("Cannot retire fixed AdamW destinations outside the initial scheduled boundary")
        update._optimizer_outputs = ()
        update.optimizer_output = None

    def bind_initial_state_rotation(self):
        """Start the fixed AdamW owner in the same state as after a completed write.

        Stage all original destinations first. Only the unused second output
        loses its reference. The first write still goes to the other bank.
        """
        self.validate_checkpoint_boundary()
        update = self.update_engine
        if (not self._materialized or hasattr(update, '_scheduled_optimizer')
                or getattr(update, '_debug_split_adamw', False) or getattr(update, '_debug_zero_adamw', False)
                or update._requested_optimizer_policy.custom_optimizer
                or len(update._optimizer_outputs) != 2 or update._optimizer_output_index != 0
                or update.optimizer_output is not update._optimizer_outputs[0]
                or self._pending_gradients is not None or self._pending_shape is not None
                or getattr(self, '_rotating_fixed_state', False)):
            raise RuntimeError('Initial state rotation requires the fresh, fixed-layout AdamW owner')
        state = update.optimizer_state
        if (not isinstance(state, torch.Tensor) or state.dtype != torch.bfloat16
                or tuple(state.shape) != (3 * update.adamw_owner.rows, 32)
                or len({id(state), *(id(t) for t in update._optimizer_outputs)}) != 3
                or any(t.device != state.device or t.dtype != state.dtype or t.shape != state.shape
                       for t in update._optimizer_outputs)):
            raise RuntimeError('Invalid staged AdamW state or destination')
        self._rotating_fixed_state = True
        self._bind_current_generation(state)

    def _bind_current_generation(self, state):
        update = self.update_engine
        if update._optimizer_outputs:
            slots = list(update._optimizer_outputs)
            if getattr(self, '_rotating_fixed_state', False) and state is slots[update._optimizer_output_index]:
                raise RuntimeError('AdamW reader aliases the next writer')
            slots[update._optimizer_output_index ^ 1] = state
            update._optimizer_outputs = tuple(slots)
        update.optimizer_state = state

    @property
    def optimizer_state(self):
        return self.update_engine.optimizer_state

    @optimizer_state.setter
    def optimizer_state(self,value):
        if getattr(self, '_gradient_window', None) is not None:
            raise RuntimeError('Cannot replace optimizer state during an accumulated update')
        binding=getattr(self,'public_bf16_nll_binding',None)
        if binding is not None:
            self.validate_checkpoint_boundary()
        if self._pending_shape is not None or self._pending_gradients is not None:
            raise RuntimeError("cannot replace optimizer state during a pending training step")
        if self.packed.abi_version=='plural_typed_matrix_parameters_v1':
            if self.packed.validate_lanes(value,planes=3)!=self.device:
                raise ValueError('Replacement optimizer lanes changed their execution device')
        elif value.shape != self.optimizer_state.shape or value.dtype != self.optimizer_state.dtype or value.device != self.device:
            raise ValueError("replacement optimizer state has incompatible shape, dtype or device")
        state = self.canonicalize_device_tensors(value)[0]
        if getattr(self, '_rotating_fixed_state', False):
            self._bind_current_generation(state)
        else:
            self.update_engine.optimizer_state = state

    @property
    def clipped_gradient_output(self):
        return self.update_engine.clipped_gradient_output

    def current_parameter_pages(self):
        if self.packed.abi_version=='plural_typed_matrix_parameters_v1':
            return self.packed.parameter_pages(self.optimizer_state)
        return self.optimizer_state[:self.packed.trainable_pages.shape[0]]

    def forward_hidden(self,hidden):
        replay=getattr(self,'_streamed_compiled_replay_owner',None)
        if replay is not None:replay.begin_reported_forward()
        if self._pending_shape is not None or self._pending_gradients is not None:
            raise RuntimeError("consume the pending training step before another forward")
        if hidden.device != self.device or hidden.dtype != self.activation_dtype:
            raise ValueError("hidden input must use the engine device and training dtype")
        shape = tuple(hidden.shape)
        physical = self.chain.packed.shape
        batch_size = getattr(physical,'batch_size',1)
        expected = (batch_size*physical.sequence_length,self.packed.shape.hidden_features)
        if shape not in (expected,(batch_size,physical.sequence_length,expected[-1])):
            raise ValueError("hidden input does not match the streamed physical geometry")
        output = self.chain.forward_hidden(hidden.reshape(expected),self.current_parameter_pages())
        self._pending_shape = shape
        return output.reshape(shape)

    def forward_inference(self,hidden):
        """Validation forward using current parameters, without a pending backward."""
        replay=getattr(self,'_streamed_compiled_replay_owner',None)
        if replay is not None:replay.select_reported_destinations()
        if self._pending_shape is not None or self._pending_gradients is not None:
            raise RuntimeError("consume the pending training step before validation")
        physical = self.chain.packed.shape
        batch_size = getattr(physical,'batch_size',1)
        expected = (batch_size*physical.sequence_length,self.packed.shape.hidden_features)
        shape = tuple(hidden.shape)
        if hidden.device != self.device or hidden.dtype != self.activation_dtype or shape not in (
                expected,(batch_size,physical.sequence_length,expected[-1])):
            raise ValueError("validation hidden input does not match the active physical geometry")
        return self.chain.forward_hidden(hidden.reshape(expected),self.current_parameter_pages(),
                                        save_backward=False).reshape(shape)

    def recompute_hidden(self,hidden):
        replay=getattr(self,'_streamed_compiled_replay_owner',None)
        if replay is None:
            raise RuntimeError('streamed recompute requires an explicit compiled replay contract')
        return replay.recompute_hidden(hidden)

    def _original_loss_projection(self, replay):
        binding = getattr(self, "public_bf16_nll_binding", None)
        if binding is None or replay is None:
            return False

        from .public_bf16_nll_replay_memory import CONTRACT as REPLAY_MEMORY_CONTRACT
        from .public_bf16_nll_storage import HANDOFF_POLICY, PublicBF16NLLBinding
        from .streamed_compiled_replay import SAFE_STREAMED_CONTRACT

        physical = self.chain.packed.shape
        sequence = physical.sequence_length
        if (not isinstance(binding, PublicBF16NLLBinding)
                or binding.engine is not self or binding._bound_packed is not self.packed
                or binding._replay_owner is not replay or replay.chain is not self.chain
                or self.numerical_contract != SAFE_STREAMED_CONTRACT
                or binding.policy != HANDOFF_POLICY or physical.batch_size != 1
                or tuple(self.sequence_buckets) != (sequence,)):
            return False
        identity = binding.replay_identity
        memory = getattr(binding, "_selected_replay_memory", {})
        geometry = binding.geometries.get(sequence)
        return (
            identity == dict(kind="streamed_original_head_replay", numerical_contract=SAFE_STREAMED_CONTRACT)
            and memory.get("contract") == REPLAY_MEMORY_CONTRACT
            and memory.get("policy") == HANDOFF_POLICY
            and memory.get("physical_sequences") == [sequence]
            and geometry is not None
            and geometry.batch_size == 1
            and geometry.sequence_length == sequence
        )

    def backward_raw(self,initial_hidden,top_gradient,*,on_layer_scratch_retired=None):
        if self._pending_shape is None:
            raise RuntimeError("streamed backward requires a preceding forward")
        shape = self._pending_shape
        if tuple(top_gradient.shape) != shape or tuple(initial_hidden.shape) != shape:
            raise ValueError("streamed backward inputs do not match the saved forward")
        replay=getattr(self,'_streamed_compiled_replay_owner',None)
        local=getattr(replay,'layerwise_local_replay',False)
        options=({'recompute_layer':replay.materialize_local_layer} if local else {})
        if self._original_loss_projection(replay):
            options["original_loss_projection"] = True
        if on_layer_scratch_retired is not None:
            options['on_layer_scratch_retired'] = on_layer_scratch_retired
        arena,dx = self.chain.backward_raw(top_gradient.reshape(-1,shape[-1]),**options)
        if local:replay.finish_local_backward()
        self._pending_shape = None
        self._pending_gradients = arena
        return arena,dx.reshape(shape)

    def retire_accumulation_microbatch(self, gradients, window):
        window.require_owner()
        if (getattr(self, '_gradient_window', None) is not window
                or self._pending_gradients is not gradients or self._pending_shape is not None):
            raise RuntimeError('Only the completed owning gradient window may retire this microbatch')
        self._pending_gradients = None

    def bind_accumulated_gradients(self, gradients, window):
        window.require_owner()
        if (getattr(self, '_gradient_window', None) is not window
                or window.completed != window.microbatches or gradients is not window.arena
                or self._pending_gradients is not None or self._pending_shape is not None):
            raise RuntimeError('Only a complete idle gradient window may bind the optimizer input')
        self._pending_gradients = gradients

    def clip_adamw(self,gradients,scalars):
        if self._pending_gradients is None or gradients is not self._pending_gradients:
            raise RuntimeError("optimizer must consume this step's native gradients")
        window = getattr(self, '_gradient_window', None)
        if window is not None:
            window.require_owner()
            if not window.bound or gradients is not window.arena:
                raise RuntimeError('Optimizer must consume the final accumulated gradient generation')
        if getattr(self, '_rotating_fixed_state', False):
            update = self.update_engine
            index = update._optimizer_output_index
            if (len(update._optimizer_outputs) != 2
                    or update.optimizer_state is not update._optimizer_outputs[index ^ 1]
                    or update.optimizer_state is update._optimizer_outputs[index]):
                raise RuntimeError('Fixed AdamW state generation ownership changed')
        updated = self.update_engine.clip_adamw(gradients,scalars,
            clipped_boundary=lambda value:self.canonicalize_device_tensors(value)[0],
            adamw_input_boundary=self.canonicalize_device_tensors)
        updated = self.canonicalize_device_tensors(updated)[0]
        self._bind_current_generation(updated)
        self.update_engine.optimizer_output = updated
        self._pending_gradients = None
        if window is not None:
            window.optimizer_consumed = True
        return updated

    def step(self,initial_hidden,loss_and_top_gradient,scalars):
        hidden = self.forward_hidden(initial_hidden)
        if getattr(self,'_streamed_compiled_replay_owner',None) is not None:
            replay=self.recompute_hidden(initial_hidden)
            loss,top=loss_and_top_gradient(hidden,backward_hidden=replay,compiled_backward_math=True)
        else:
            loss,top = loss_and_top_gradient(hidden)
        gradients,dx = self.backward_raw(initial_hidden,top)
        state = self.clip_adamw(gradients,scalars)
        return ResidentStepResult(loss=loss,final_hidden=hidden,
            final_input_gradient=dx,optimizer_state=state)

    def step_tokens(self,input_ids,labels,edges,scalars):
        expected = (self.chain.packed.shape.batch_size,self.chain.packed.shape.sequence_length)
        if tuple(input_ids.shape) != expected or tuple(labels.shape) != expected:
            raise ValueError("token/label tensors must match the physical batch and sequence")
        return self.step(edges.embed(input_ids),
            lambda hidden,**kwargs:edges.loss_and_top_gradient(hidden,labels,loss_contract="public_logits",**kwargs),scalars)

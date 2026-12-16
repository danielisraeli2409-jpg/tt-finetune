"""Actual-role dense chain connected to the existing clip/AdamW owner.

Explicit candidate only: this does not wire or admit a public backend, and
counts/program identity require emitted evidence rather than Python counts.
No new optimizer arithmetic, moment forwarding or state alias semantics.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import torch

from .dense_layer_chain import DenseLayerChain
from .resident_engine import PackedUpdateEngine, ResidentStepResult
from .streamed_training_engine import StreamedTrainingEngine


class DenseTrainingEngine(StreamedTrainingEngine):
    execution_family = 'dense_streamed_resident_experimental'

    def __init__(self,packed,*,model,descriptor_bundle,device,cosine,sine,dropout_controller=None,
                 external_mask_observations=None,frozen_block_inputs=None,global_edges=None,
                 numerical_contract=None,raw_affine_norm_profile=None,four_norm_profile=None,
                 scaled_rms_selection=None,affine_gated_selection=None,shared_affine_selection=None,unscaled_rms_batch_selection=None,
                 cached_key_scalar_precision=None,centered_norm_contract=None,centered_position_factory=None,
                 prepared_source_chain=None):
        if numerical_contract not in (None, 'original_compiled_tt_branch_replay', 'original_compiled_tt_pre_norm_replay',
                'original_tt_safe_streamed_branch_reported_checkpoints_v1',
                'architecture_safe_compiled_tt_affine_pre_norm_replay',
                'architecture_safe_compiled_tt_parallel_affine_replay'):
            raise ValueError('unknown dense engine numerical contract')
        self.unscaled_rms_batch_selection=unscaled_rms_batch_selection
        self.numerical_contract = numerical_contract
        self.centered_norm_contract = centered_norm_contract
        self.centered_position_factory=centered_position_factory
        if centered_position_factory is not None and centered_norm_contract is None:
            raise ValueError('centered position factory requires its literal centered engine')
        if centered_norm_contract is not None:
            from .dense_centered_norm_contract import centered_norm_checkpoint_identity
            if any(value is not None for value in (numerical_contract,raw_affine_norm_profile,four_norm_profile,
                    scaled_rms_selection,affine_gated_selection,shared_affine_selection,global_edges,
                    frozen_block_inputs,dropout_controller,cached_key_scalar_precision)):
                raise ValueError('literal centered engine cannot replace another numerical/global owner')
            centered_norm_checkpoint_identity(packed.canonical,contract=centered_norm_contract,
                sequence_buckets=(packed.shape.sequence_length,))
        if raw_affine_norm_profile is not None:
            from .dense_raw_affine_profile import DenseRawAffineNormProfile
            if (not isinstance(raw_affine_norm_profile,DenseRawAffineNormProfile)
                    or numerical_contract is not None or global_edges is not None or frozen_block_inputs is not None):
                raise ValueError('raw affine norm profile cannot replace another numerical/global contract')
            raw_affine_norm_profile.validate(packed.canonical,packed.shape.sequence_length)
        self.raw_affine_norm_profile=raw_affine_norm_profile
        if four_norm_profile is not None:
            from .dense_four_norm_profile import DenseFourNormCompiledProfile
            if (not isinstance(four_norm_profile,DenseFourNormCompiledProfile) or numerical_contract is not None
                    or raw_affine_norm_profile is not None or global_edges is not None or frozen_block_inputs is not None):
                raise ValueError('four-norm engine requires its distinct explicit numerical profile')
            four_norm_profile.validate(packed.canonical,packed.shape.sequence_length)
        self.four_norm_profile=four_norm_profile
        self.scaled_rms_profile=None
        self.shared_affine_profile=None
        if shared_affine_selection is not None:
            from .dense_shared_affine_profile import SharedAffineSelection
            if (not isinstance(shared_affine_selection,SharedAffineSelection) or numerical_contract is not None
                    or raw_affine_norm_profile is not None or four_norm_profile is not None
                    or scaled_rms_selection is not None or affine_gated_selection is not None
                    or global_edges is not None or frozen_block_inputs is not None or dropout_controller is not None):
                raise ValueError('shared affine engine cannot replace another numerical/global profile')
            shared_affine_selection.validate(packed.canonical,packed.shape.sequence_length)
        self.affine_gated_selection=affine_gated_selection
        if affine_gated_selection is not None:
            from .dense_affine_gated_profile import AffineGatedSelection
            if (not isinstance(affine_gated_selection,AffineGatedSelection) or numerical_contract is not None
                    or raw_affine_norm_profile is not None or four_norm_profile is not None
                    or scaled_rms_selection is not None or global_edges is not None
                    or frozen_block_inputs is not None or dropout_controller is not None):
                raise ValueError('affine gated engine cannot replace another numerical/global profile')
            affine_gated_selection.validate(packed.canonical,packed.shape.sequence_length,batch_size=packed.shape.batch_size)
        if scaled_rms_selection is not None:
            from .dense_scaled_rms_profile import ScaledRMSSelection
            if (not isinstance(scaled_rms_selection,ScaledRMSSelection) or numerical_contract is not None
                    or raw_affine_norm_profile is not None or four_norm_profile is not None
                    or global_edges is not None or frozen_block_inputs is not None):
                raise ValueError('scaled RMS replay cannot replace another numerical/global profile')
            scaled_rms_selection.validate(packed.canonical,packed.shape.sequence_length,batch_size=packed.shape.batch_size)
        selection = ({'numerical_contract': numerical_contract} if numerical_contract is not None else {})
        if centered_norm_contract is not None:
            selection['centered_norm_contract']=centered_norm_contract
        if centered_position_factory is not None:
            selection['centered_position_factory']=centered_position_factory
        self.cached_key_scalar_precision=cached_key_scalar_precision
        if cached_key_scalar_precision is not None:
            selection['cached_key_scalar_precision']=cached_key_scalar_precision
        self.packed,self.device = packed,torch.device(device)
        self.activation_dtype=packed.canonical.embedding_weight.dtype
        self.global_edges=global_edges
        self.dropout_controller=dropout_controller
        if prepared_source_chain is not None:
            from .dense_source_fp32_regions import SourceFP32DecoderLayerBinding
            from .dense_source_precision import observe_fp32_source_precision
            if (type(prepared_source_chain)is not DenseLayerChain
                    or prepared_source_chain.packed is not packed
                    or prepared_source_chain.device!=self.device
                    or prepared_source_chain.global_edges is not global_edges
                    or not prepared_source_chain.layers
                    or any(not isinstance(layer,SourceFP32DecoderLayerBinding)for layer in prepared_source_chain.layers)
                    or any(value is not None for value in (numerical_contract,raw_affine_norm_profile,
                        four_norm_profile,scaled_rms_selection,affine_gated_selection,shared_affine_selection,
                        unscaled_rms_batch_selection,cached_key_scalar_precision,centered_norm_contract,
                        centered_position_factory,dropout_controller,external_mask_observations,frozen_block_inputs))):
                raise ValueError('Prepared F32 source chain cannot substitute another numerical/memory/RNG owner')
            observe_fp32_source_precision(model).validate_descriptor(packed.canonical)
        if shared_affine_selection is not None:
            from .dense_shared_affine_replay import SharedAffineRuntime
            self.shared_affine_profile=SharedAffineRuntime(shared_affine_selection,self)
        self.chain = prepared_source_chain if prepared_source_chain is not None else DenseLayerChain(packed,model=model,device=device,cosine=cosine,sine=sine,
                                     dropout_controller=dropout_controller,
                                     **(dict(unscaled_rms_batch_selection=unscaled_rms_batch_selection)
                                         if unscaled_rms_batch_selection is not None else{}),
                                     external_mask_observations=external_mask_observations,
                                     frozen_block_inputs=frozen_block_inputs,global_edges=global_edges,**selection,
                                     **(dict(raw_affine_norm_profile=raw_affine_norm_profile) if raw_affine_norm_profile is not None else {}),
                                     **(dict(four_norm_profile=four_norm_profile) if four_norm_profile is not None else {}),
                                     **(dict(affine_gated_selection=affine_gated_selection) if affine_gated_selection is not None else {}),
                                     **(dict(scaled_rms_selection=scaled_rms_selection) if scaled_rms_selection is not None else {}),
                                     **(dict(shared_affine_profile=self.shared_affine_profile) if self.shared_affine_profile is not None else {}))
        self.update_engine = PackedUpdateEngine(packed,descriptor_bundle=descriptor_bundle,
            device=device,grouped_norms=False,compiled_norm_math=True,bf16_rounding_contract=True,
            gradient_layout=packed.gradient_plan)
        self.compiled_backward_recompute = False
        self.compiled_replay_owner = None
        self.forward_checkpoint_lifetime = None
        self._materialized = False
        self._pending_shape = self._pending_gradients = None
        self.materialize_device_state()
        if four_norm_profile is not None:
            four_norm_profile.bind_engine(self)
        if global_edges is not None:
            global_edges.bind_engine(self)
        if numerical_contract is not None:
            self.enable_compiled_replay()
        if scaled_rms_selection is not None:
            from .dense_scaled_rms_profile import ScaledRMSProfile
            self.scaled_rms_profile=ScaledRMSProfile(self,scaled_rms_selection)
        if affine_gated_selection is not None:
            from .dense_affine_gated_replay import DenseAffineGatedReplay
            self.compiled_replay_owner=DenseAffineGatedReplay(self)
            self.compiled_backward_recompute=True
        from .dense_cached_split_attention import COMPILED_CACHED_REPLAY_CONTRACTS
        if cached_key_scalar_precision in COMPILED_CACHED_REPLAY_CONTRACTS:
            from .dense_cached_affine_replay import DenseCachedAffineReplay
            self.compiled_replay_owner = DenseCachedAffineReplay(self, model=model)
            self.compiled_backward_recompute = True
        checkpoint_profile = next((profile for profile in (raw_affine_norm_profile,four_norm_profile)
            if profile is not None and profile.physical_memory is not None),None)
        if shared_affine_selection is not None and shared_affine_selection.physical_memory is not None:
            from .dense_forward_checkpoint_lifetime import FORWARD_INPUT_CHECKPOINT_SCHEDULE
            memory=shared_affine_selection.physical_memory
            if memory.get('replay_checkpoint_schedule')==FORWARD_INPUT_CHECKPOINT_SCHEDULE:
                if checkpoint_profile is not None:
                    raise ValueError('shared checkpoint lifetime cannot replace another selected owner')
                checkpoint_profile=shared_affine_selection
        if checkpoint_profile is not None:
            from .dense_forward_checkpoint_lifetime import DenseForwardCheckpointLifetime, FORWARD_INPUT_CHECKPOINT_SCHEDULE
            from .execution_planner import HardwareCapabilities
            memory=checkpoint_profile.physical_memory
            buckets=(checkpoint_profile.physical_sequence_buckets if raw_affine_norm_profile is checkpoint_profile
                else checkpoint_profile.sequence_buckets)
            if (memory.get('replay_checkpoint_schedule') != FORWARD_INPUT_CHECKPOINT_SCHEDULE
                    or memory.get('physical_batch_size', 1) != packed.shape.batch_size
                    or memory['physical_sequence_buckets'] != list(buckets)
                    or not memory_contract_valid(memory['estimated_device_bytes'],memory['budget_bytes'],legacy_upper_bound=HardwareCapabilities().dram_bytes)):
                raise ValueError('ordinary checkpoint lifetime requires its actual unchanged-budget physical admission')
            self.forward_checkpoint_lifetime=DenseForwardCheckpointLifetime(self)
            self.chain.forward_checkpoint_lifetime=self.forward_checkpoint_lifetime

    @property
    def optimizer_state(self):
        return self.update_engine.optimizer_state

    @optimizer_state.setter
    def optimizer_state(self,value):
        self.validate_checkpoint_boundary()
        profile=getattr(self,'four_norm_profile',None)
        if profile is not None and profile.float_top is not None:
            raise RuntimeError('cannot replace optimizer authority during a pending final-norm handoff')
        edges=getattr(self,'global_edges',None)
        if edges is not None and (edges.pending or edges.validation_pending or edges._failed):
            raise RuntimeError('cannot replace optimizer authority during a pending/unhealthy global edge lifetime')
        StreamedTrainingEngine.optimizer_state.fset(self,value)

    def validate_checkpoint_boundary(self):
        if getattr(self, '_gradient_window', None) is not None:
            raise RuntimeError('Checkpoint requires a complete accumulated optimizer update')
        """The explicit replay may checkpoint/restore only a healthy idle state.

        Other numerical owners retain their existing boundary checks. No
        parameter/moment read or implicit synchronization is introduced.
        """
        runtime=getattr(self,'lora_input_dropout_runtime',None)
        if runtime is not None:runtime.validate_idle()
        softcap_output=getattr(self,'softcap_output_storage_binding',None)
        if softcap_output is not None:
            softcap_output.validate_idle()
        nll_binding=getattr(self,'public_bf16_nll_binding',None)
        if nll_binding is not None:
            nll_binding.validate_idle()
        lifetime=getattr(self,'forward_checkpoint_lifetime',None)
        if lifetime is not None:
            lifetime.validate_idle()
        adjacent=getattr(self,'adjacent_input_profile',None)
        if adjacent is not None:
            adjacent.validate_idle()
        centered=getattr(self,'centered_compiled_profile',None)
        if centered is not None:
            centered.validate_idle()
        scaled=getattr(self,'scaled_rms_profile',None)
        from .dense_cached_affine_replay import DenseCachedAffineReplay
        replay = getattr(self, 'compiled_replay_owner', None)
        if isinstance(replay, DenseCachedAffineReplay):
            replay.validate_idle()
        shared=getattr(self,'shared_affine_profile',None)
        if shared is not None:
            if (self._pending_shape is not None or self._pending_gradients is not None
                    or self.chain._pending or self.chain._failed):
                raise RuntimeError('shared affine checkpoint/optimizer requires a healthy idle generation')
            shared.validate_idle()
        if getattr(self,'affine_gated_selection',None) is not None:
            replay=getattr(self,'compiled_replay_owner',None)
            if (self._pending_shape is not None or self._pending_gradients is not None
                    or self.chain._pending or self.chain._failed
                    or (replay is not None and replay.float_top is not None)
                    or any(layer.pending is not None or layer.gated_mlp.pending is not None for layer in self.chain.layers)):
                raise RuntimeError('affine gated checkpoint/optimizer requires a healthy idle replay generation')
        if scaled is not None and (self._pending_shape is not None or self._pending_gradients is not None
                or self.chain._pending or self.chain._failed or scaled.phase!='reported'
                or scaled.replay.ready or scaled.replay.head_ready or scaled.replay.parameters is not None
                or any(layer.pending is not None or layer.gated_mlp.pending is not None for layer in self.chain.layers)):
            raise RuntimeError('scaled RMS checkpoint/optimizer requires a healthy idle replay generation')

    def _require_retired_inputs(self):
        edges = getattr(self, "global_edges", None)
        if (self.chain._pending or self.chain._failed or
                (edges is not None and (edges.pending or edges.validation_pending or edges._failed))):
            raise RuntimeError("Dense accumulation still has pending decoder or projection edges")

    def validate_accumulation_window(self):
        from .dense_dropout import DenseDropoutController

        from .dense_phased_dropout import PhasedDropoutController
        from .dense_compiled_dropout import CompiledTTDropoutController

        controller = self.dropout_controller
        if not (type(controller) in (DenseDropoutController, PhasedDropoutController)
                or isinstance(controller, CompiledTTDropoutController)):
            raise RuntimeError("Missing accumulated lifetime for this dense stochastic controller")
        self.validate_checkpoint_boundary()
        self._require_retired_inputs()
        return controller, controller.frame(), controller.state_dict()

    def retire_accumulation_microbatch(self, gradients, window):
        if self.dropout_controller is not None:
            controller, initial, state = window.microbatch_lifetime
            frame = controller.frame()
            if (controller is not self.dropout_controller or type(frame) is not type(initial)
                    or controller.state_dict() != dict(state, microstep=frame.microstep)
                    or not frame.training or frame.microstep != initial.microstep + window.completed - 1):
                raise RuntimeError("Dense gradient retirement lost its stochastic microbatch")
            self._require_retired_inputs()
        super().retire_accumulation_microbatch(gradients, window)

    def forward_hidden(self,hidden):
        if self.compiled_replay_owner is not None:
            return self.compiled_replay_owner.forward_hidden(hidden)
        edges=getattr(self,'global_edges',None)
        if edges is not None:
            edges.require_decoder_forward(hidden,training=True)
        return super().forward_hidden(hidden)

    def enable_compiled_replay(self):
        """Bind the explicit original-TT contract to already typed owners.

        This is not default admission or a model-family switch. Construction
        must already have selected compatible norm/attention owners, and the
        replay validates their actual semantics and idle state before binding.
        """
        if self.compiled_replay_owner is not None:
            raise RuntimeError('compiled replay contract already bound')
        from .dense_compiled_replay import DenseCompiledReplay
        replay_class = DenseCompiledReplay
        if self.numerical_contract == 'original_tt_safe_streamed_branch_reported_checkpoints_v1':
            from .dense_safe_streamed_branch import DenseSafeStreamedBranchReplay
            replay_class=DenseSafeStreamedBranchReplay
        elif self.numerical_contract == 'original_compiled_tt_pre_norm_replay':
            from .dense_compiled_pre_norm_replay import DenseCompiledPreNormReplay
            replay_class = DenseCompiledPreNormReplay
        elif self.numerical_contract == 'architecture_safe_compiled_tt_affine_pre_norm_replay':
            from .dense_compiled_affine_replay import DenseCompiledAffineReplay
            replay_class = DenseCompiledAffineReplay
        elif self.numerical_contract == 'architecture_safe_compiled_tt_parallel_affine_replay':
            from .dense_compiled_parallel_replay import DenseCompiledParallelReplay
            replay_class = DenseCompiledParallelReplay
        owner = replay_class(self)
        self.compiled_replay_owner = owner
        self.compiled_backward_recompute = True
        return owner

    def recompute_hidden(self,hidden):
        if self.compiled_replay_owner is None:
            raise RuntimeError('dense recompute requires an explicit compiled replay contract')
        return self.compiled_replay_owner.recompute_hidden(hidden)

    def backward_raw(self, initial_hidden, top_gradient, *, on_layer_scratch_retired=None):
        from .dense_cached_affine_replay import DenseCachedAffineReplay
        replay = self.compiled_replay_owner
        if isinstance(replay, DenseCachedAffineReplay):
            replay.require_backward(initial_hidden)
        options = ({'on_layer_scratch_retired': on_layer_scratch_retired}
                   if on_layer_scratch_retired is not None else {})
        result = super().backward_raw(initial_hidden, top_gradient, **options)
        if isinstance(replay, DenseCachedAffineReplay):
            replay.finish_backward()
        return result

    def enable_compiled_parallel_replay(self):
        """Explicit represented parallel policy; NOT public/default admission.

        Compatible compiled-affine/attention owners must already be selected
        from actual semantics. This does not substitute a numerical reference.
        """
        from .dense_compiled_parallel_replay import DenseCompiledParallelReplay
        owner = DenseCompiledParallelReplay(self)
        self.compiled_replay_owner = owner
        self.compiled_backward_recompute = True
        return owner

    def compiled_replay_loss(self, initial_hidden, hidden, loss_and_top_gradient, *, recompute=None):
        if recompute is None:
            recompute = self.recompute_hidden
        nll = getattr(self, 'public_bf16_nll_binding', None)
        if nll is not None and nll.loss_before_decoder_replay:
            return loss_and_top_gradient(hidden, deferred_backward_hidden=lambda: recompute(initial_hidden),
                                         compiled_backward_math=True)
        backward_hidden = recompute(initial_hidden)
        return loss_and_top_gradient(hidden, backward_hidden=backward_hidden, compiled_backward_math=True)

    def step(self,initial_hidden,loss_and_top_gradient,scalars):
        if self.compiled_replay_owner is None:
            return super().step(initial_hidden,loss_and_top_gradient,scalars)
        hidden = self.forward_hidden(initial_hidden)
        loss, top = self.compiled_replay_loss(initial_hidden, hidden, loss_and_top_gradient)
        gradients,dx = self.backward_raw(initial_hidden,top)
        state = self.clip_adamw(gradients,scalars)
        return ResidentStepResult(loss=loss,final_hidden=hidden,
            final_input_gradient=dx,optimizer_state=state)

    def step_tokens(self,input_ids,labels,edges,scalars):
        if self.compiled_replay_owner is None:
            return super().step_tokens(input_ids,labels,edges,scalars)
        expected = (self.chain.packed.shape.batch_size,self.chain.packed.shape.sequence_length)
        if tuple(input_ids.shape) != expected or tuple(labels.shape) != expected:
            raise ValueError('compiled replay tokens/labels must match the actual batch/sequence geometry')
        from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges
        output = getattr(edges,'output_edges',edges)
        from .dense_centered_compiled_replay import CenteredReplayDeviceEdges
        if isinstance(output,CenteredReplayDeviceEdges):
            if (output.profile is not getattr(self,'centered_compiled_profile',None)
                    or output.profile.replay is not self.compiled_replay_owner):
                raise ValueError('centered token step lost its actual paired replay output edge')
            return self.step(edges.embed(input_ids),lambda hidden,**kwargs:edges.loss_and_top_gradient(
                hidden,labels,loss_contract='public_logits',**kwargs),scalars)
        from .dense_cached_affine_replay import DenseCachedAffineReplay, CachedReplayDeviceEdges
        if isinstance(self.compiled_replay_owner, DenseCachedAffineReplay):
            if (not isinstance(output, CachedReplayDeviceEdges)
                    or output.replay_binding.get('owner') is not self.compiled_replay_owner):
                raise ValueError('cached token step requires its actual bound causal replay edge')
            return self.step(edges.embed(input_ids), lambda hidden, **kwargs: edges.loss_and_top_gradient(
                hidden, labels, loss_contract='public_logits', **kwargs), scalars)
        if self.scaled_rms_profile is not None:
            if getattr(output,'scaled_rms_binding',{}).get('profile') is not self.scaled_rms_profile:
                raise ValueError('scaled RMS token step requires its actual bound public causal edge')
            return self.step(edges.embed(input_ids),
                lambda hidden,**kwargs:edges.loss_and_top_gradient(
                    hidden,labels,loss_contract='public_logits',**kwargs),scalars)
        from .dense_module_compiled_replay import DenseModuleCompiledReplay
        if isinstance(self.compiled_replay_owner,DenseModuleCompiledReplay):
            output=getattr(output,'base',output)
        if not isinstance(output,DenseNativeNormDeviceEdges):
            raise ValueError('compiled replay token step requires its actual literal final causal edge')
        output.bind_compiled_replay(self.compiled_replay_owner)
        return self.step(edges.embed(input_ids),
            lambda hidden,**kwargs:edges.loss_and_top_gradient(hidden,labels,loss_contract='public_logits',**kwargs),scalars)

    def forward_inference(self,hidden):
        edges=getattr(self,'global_edges',None)
        if edges is not None:
            edges.require_decoder_forward(hidden,training=False)
        return super().forward_inference(hidden)

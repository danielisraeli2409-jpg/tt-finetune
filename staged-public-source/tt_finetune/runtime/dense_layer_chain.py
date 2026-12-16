"""Bounded native dense chain over actual variable-role adapter pages.

Experimental implementation, not automatic public admission. A layer owns
its backward checkpoints until consumed; each boundary retires its lazy
graphs without copying activations/gradients to the host. Optimizer state is
the sole mutable parameter authority, not the initially loaded PEFT model.
"""
import torch

from .dense_ordinary_layer import DenseOrdinaryLayer


class DenseLayerChain:
    collect_parameter_views = False

    def __init__(self,packed,*,model,device,cosine,sine,seed_namespace=0,shared_frozen_from=None,
                 dropout_controller=None,external_mask_observations=None,frozen_block_inputs=None,global_edges=None,
                 numerical_contract=None,raw_affine_norm_profile=None,four_norm_profile=None,
                 affine_gated_selection=None,scaled_rms_selection=None,unscaled_rms_batch_selection=None,shared_affine_profile=None,cached_key_scalar_precision=None,
                 centered_norm_contract=None,centered_position_factory=None):
        if numerical_contract not in (None, 'original_compiled_tt_branch_replay', 'original_compiled_tt_pre_norm_replay',
                'original_tt_safe_streamed_branch_reported_checkpoints_v1',
                'architecture_safe_compiled_tt_affine_pre_norm_replay',
                'architecture_safe_compiled_tt_parallel_affine_replay'):
            raise ValueError('unknown dense chain numerical contract')
        frames = getattr(model, "_tt_layer_frame_owner", None)
        if frames is not None:
            from .dense_frame_layerwise import FrameOwner
            if (not isinstance(frames, FrameOwner) or frames.packed is not packed or frames.model is not model
                    or frames.device != torch.device(device) or shared_frozen_from is not None
                    or any(x is not None for x in (numerical_contract, global_edges, frozen_block_inputs,
                                                  dropout_controller, external_mask_observations))):
                raise ValueError("Frame-owned layers cannot replace an existing numerical, dropout or storage owner")
            self.packed, self.device, self.global_edges = packed, frames.device, None
            self.layers = frames.bind_layers(self._boundary)
            self._pending = self._failed = self.track_completed_bucket_scratch = False
            return
        if numerical_contract is not None and (global_edges is not None or frozen_block_inputs is not None):
            raise NotImplementedError('compiled branch replay does not own frozen/global decoder semantics')
        selection = ({'numerical_contract': numerical_contract} if numerical_contract is not None else {})
        if centered_position_factory is not None:
            from .dense_centered_position_factory import CenteredFrozenPositionFactory
            if (not isinstance(centered_position_factory,CenteredFrozenPositionFactory)
                    or centered_norm_contract is None or centered_position_factory.canonical is not packed.canonical
                    or centered_position_factory.device!=torch.device(device)):
                raise ValueError('centered position factory requires its exact canonical literal chain/device')
            selection['centered_position_factory']=centered_position_factory
        if packed.shape.batch_size != 1:
            raw_batch_profile=False
            four_norm_batch_profile=False
            frozen_batch_profile=False
            shared_batch_profile=False
            from .dense_batch_geometry import compiled_module_qk_batch_candidate
            from .dense_module_qk_observation import ModuleQKCausalBucket
            from .dense_two_axis_module_attention import module_attention_memory_owner_class,DenseTwoAxisModuleAttention
            module_batch_profile=(numerical_contract is None
                and compiled_module_qk_batch_candidate(packed.canonical,packed.shape.batch_size)
                and isinstance(external_mask_observations,dict)
                and set(external_mask_observations)==set(range(len(packed.canonical.layers)))
                and all(isinstance(value,tuple) and len(value)==3 and isinstance(value[2],ModuleQKCausalBucket)
                    and value[2].observation.batch_size==packed.shape.batch_size
                    and value[2].observation.tokens==packed.shape.sequence_length
                    for value in external_mask_observations.values())
                and module_attention_memory_owner_class() is DenseTwoAxisModuleAttention)
            if shared_affine_profile is not None:
                from .dense_shared_affine_replay import SharedAffineRuntime
                if not isinstance(shared_affine_profile,SharedAffineRuntime) or numerical_contract is not None:
                    raise ValueError('shared batch chain requires its distinct actual runtime profile')
                shared_affine_profile.selection.validate(packed.canonical,packed.shape.sequence_length,
                    batch_size=packed.shape.batch_size)
                shared_batch_profile=True
            if frozen_block_inputs is not None:
                import os
                from .dense_frozen_block_inputs import DenseFrozenBlockInputPlan
                from .dense_compiled_frozen_profile import compiled_frozen_profile_matches
                from .dense_two_axis_frozen_score_attention import compiled_frozen_score_attention_owner_class,DenseTwoAxisFrozenScoreAttention
                frozen_batch_profile=(isinstance(frozen_block_inputs,DenseFrozenBlockInputPlan)
                    and frozen_block_inputs.batch_size==packed.shape.batch_size
                    and frozen_block_inputs.tokens==packed.shape.sequence_length
                    and compiled_frozen_profile_matches(packed.canonical,frozen_score_observed=True,
                        requested_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto'),
                        device=device,dropout_controller=dropout_controller,other_numerical_contract=numerical_contract)
                    and compiled_frozen_score_attention_owner_class() is DenseTwoAxisFrozenScoreAttention)
                if not frozen_batch_profile:
                    raise ValueError('frozen batch chain requires its actual observed bounded profile')
            from .dense_batch_geometry import compiled_centered_batch_candidate
            from .dense_centered_norm_contract import LITERAL_CONTRACT
            from .dense_centered_parallel_layer import DenseCausalBucketContract
            centered_batch_profile=(centered_norm_contract==LITERAL_CONTRACT
                and numerical_contract is None and compiled_centered_batch_candidate(packed.canonical,packed.shape.batch_size)
                and isinstance(external_mask_observations,dict)
                and set(external_mask_observations)==set(range(len(packed.canonical.layers)))
                and all(isinstance(v,DenseCausalBucketContract) and v.batch_size==packed.shape.batch_size
                    and v.tokens==packed.shape.sequence_length for v in external_mask_observations.values()))
            if four_norm_profile is not None:
                from .dense_four_norm_profile import DenseFourNormCompiledProfile
                four_norm_batch_profile=(isinstance(four_norm_profile,DenseFourNormCompiledProfile)
                    and numerical_contract is None and four_norm_profile.canonical is packed.canonical
                    and four_norm_profile.batch_size==packed.shape.batch_size
                    and packed.shape.sequence_length in four_norm_profile.sequence_buckets)
            if raw_affine_norm_profile is not None:
                from .dense_raw_affine_profile import DenseRawAffineNormProfile
                raw_batch_profile=(isinstance(raw_affine_norm_profile,DenseRawAffineNormProfile)
                    and numerical_contract is None
                    and raw_affine_norm_profile.canonical is packed.canonical
                    and raw_affine_norm_profile.batch_size==packed.shape.batch_size
                    and packed.shape.sequence_length in raw_affine_norm_profile.physical_sequence_buckets
                    and raw_affine_norm_profile.compact_gqa_geometry
                    and raw_affine_norm_profile.compiled_gqa_adjoint)
            from .dense_compiled_prenorm_profile import uses_compiled_prenorm_batch
            prenorm_batch_profile = (numerical_contract is None
                and uses_compiled_prenorm_batch(dropout_controller, batch_size=packed.shape.batch_size,
                                                sequence_length=packed.shape.sequence_length))
            from .dense_batch_geometry import projected_postnorm_batch_candidate
            from .dense_dropout import DenseDropoutController
            from .dense_global_causal_edges import DenseGlobalCausalDeviceEdges
            from .dense_phased_dropout import FunctionalForwardDropoutPlan, PhasedDropoutController
            functional_forward=(type(dropout_controller) is PhasedDropoutController
                and type(dropout_controller.frame().plan) is FunctionalForwardDropoutPlan)
            if functional_forward and (numerical_contract is not None or global_edges is not None
                    or frozen_block_inputs is not None or not isinstance(external_mask_observations,dict)
                    or set(external_mask_observations)!=set(range(packed.shape.layers))):
                raise ValueError('functional forward chain needs its fixed complete original mask observations')
            postnorm_batch_profile=(numerical_contract is None
                and projected_postnorm_batch_candidate(packed.canonical,packed.shape.batch_size)
                and isinstance(global_edges,DenseGlobalCausalDeviceEdges)
                and type(dropout_controller) is DenseDropoutController
                and global_edges.controller is dropout_controller)
            if numerical_contract not in ('architecture_safe_compiled_tt_affine_pre_norm_replay',
                    'original_compiled_tt_pre_norm_replay',
                    'original_compiled_tt_branch_replay','original_tt_safe_streamed_branch_reported_checkpoints_v1',
                    'architecture_safe_compiled_tt_parallel_affine_replay') and affine_gated_selection is None and scaled_rms_selection is None and unscaled_rms_batch_selection is None and not raw_batch_profile and not four_norm_batch_profile and not centered_batch_profile and not frozen_batch_profile and not shared_batch_profile and not module_batch_profile and not prenorm_batch_profile and not postnorm_batch_profile and not functional_forward:
                raise ValueError('dense batch chain needs its actual affine/eager or bounded branch owner')
            selection['batch_size'] = packed.shape.batch_size
            if shared_batch_profile:
                selection['shared_affine_batch_selection']=shared_affine_profile.selection
            if affine_gated_selection is not None:
                from .dense_affine_gated_profile import AffineGatedSelection
                if not isinstance(affine_gated_selection,AffineGatedSelection) or numerical_contract is not None:
                    raise ValueError('batch chain requires its distinct actual affine gated selection')
                affine_gated_selection.validate(packed.canonical,packed.shape.sequence_length,
                    batch_size=packed.shape.batch_size)
                selection['affine_gated_batch_selection']=affine_gated_selection
            if scaled_rms_selection is not None:
                from .dense_scaled_rms_profile import ScaledRMSSelection
                if (not isinstance(scaled_rms_selection,ScaledRMSSelection) or numerical_contract is not None
                        or affine_gated_selection is not None):
                    raise ValueError('batch chain requires its distinct actual scaled RMS selection')
                scaled_rms_selection.validate(packed.canonical,packed.shape.sequence_length,
                    batch_size=packed.shape.batch_size)
                selection['scaled_rms_batch_selection']=scaled_rms_selection
        if unscaled_rms_batch_selection is not None:
            from .dense_unscaled_rms_batch import UnscaledRMSBatchSelection
            if(not isinstance(unscaled_rms_batch_selection,UnscaledRMSBatchSelection)
                    or any(value is not None for value in(numerical_contract,raw_affine_norm_profile,
                        four_norm_profile,affine_gated_selection,scaled_rms_selection,shared_affine_profile,
                        centered_norm_contract,dropout_controller))):
                raise ValueError('Unscaled RMS batch chain needs its distinct actual typed source selection')
            unscaled_rms_batch_selection.validate(packed.canonical,packed.shape.sequence_length,batch_size=packed.shape.batch_size)
            selection['unscaled_rms_batch_selection']=unscaled_rms_batch_selection
        if centered_norm_contract is not None:
            from .dense_centered_norm_contract import centered_norm_checkpoint_identity
            if any(value is not None for value in (numerical_contract,raw_affine_norm_profile,four_norm_profile,
                    affine_gated_selection,shared_affine_profile,global_edges,frozen_block_inputs,dropout_controller,
                    cached_key_scalar_precision)):
                raise ValueError('literal centered chain cannot replace another numerical/global owner')
            centered_norm_checkpoint_identity(packed.canonical,contract=centered_norm_contract,
                sequence_buckets=(packed.shape.sequence_length,))
            selection['centered_norm_contract']=centered_norm_contract
        if cached_key_scalar_precision is not None:
            from .dense_cached_split_attention import COMPILED_CACHED_PRECISION_CONTRACTS
            if cached_key_scalar_precision not in COMPILED_CACHED_PRECISION_CONTRACTS:
                raise ValueError('unknown cached key scalar precision contract')
            selection['cached_key_scalar_precision']=cached_key_scalar_precision
        if shared_affine_profile is not None:
            from .dense_shared_affine_replay import SharedAffineRuntime
            if (not isinstance(shared_affine_profile,SharedAffineRuntime) or numerical_contract is not None
                    or raw_affine_norm_profile is not None or four_norm_profile is not None
                    or affine_gated_selection is not None or global_edges is not None
                    or frozen_block_inputs is not None or dropout_controller is not None
                    or shared_frozen_from is not None):
                raise ValueError('shared affine chain requires its distinct actual numerical owner')
            shared_affine_profile.selection.validate(packed.canonical,packed.shape.sequence_length)
        if affine_gated_selection is not None:
            from .dense_affine_gated_profile import AffineGatedSelection
            if (not isinstance(affine_gated_selection,AffineGatedSelection) or numerical_contract is not None
                    or raw_affine_norm_profile is not None or four_norm_profile is not None
                    or global_edges is not None or frozen_block_inputs is not None or dropout_controller is not None):
                raise ValueError('affine gated chain cannot replace another numerical/global owner')
            affine_gated_selection.validate(packed.canonical,packed.shape.sequence_length)
        if four_norm_profile is not None:
            from .dense_four_norm_profile import DenseFourNormCompiledProfile
            if (not isinstance(four_norm_profile,DenseFourNormCompiledProfile) or numerical_contract is not None
                    or raw_affine_norm_profile is not None or global_edges is not None or frozen_block_inputs is not None):
                raise ValueError('four-norm chain requires its distinct explicit numerical profile')
            four_norm_profile.validate(packed.canonical,packed.shape.sequence_length)
            if four_norm_profile.batch_size != packed.shape.batch_size:
                raise ValueError('four-norm chain changed its actual physical batch authority')
            selection['four_norm_profile']=four_norm_profile
        if raw_affine_norm_profile is not None:
            from .dense_raw_affine_profile import DenseRawAffineNormProfile
            if (not isinstance(raw_affine_norm_profile,DenseRawAffineNormProfile) or numerical_contract is not None
                    or global_edges is not None or frozen_block_inputs is not None):
                raise ValueError('raw affine norm chain needs its distinct explicit profile')
            raw_affine_norm_profile.validate(packed.canonical,packed.shape.sequence_length)
            selection['raw_affine_norm_profile']=raw_affine_norm_profile
        if global_edges is not None:
            from .dense_global_causal_edges import DenseGlobalCausalDeviceEdges
            if not isinstance(global_edges,DenseGlobalCausalDeviceEdges):
                raise ValueError('global decoder chain requires complete typed causal edge ownership')
            global_edges.validate_chain(packed,device)
        if (packed.abi_version not in('dense_adapters_v1','typed_matrix_parameters_v1','plural_typed_matrix_parameters_v1')
                or (not getattr(global_edges,'owns_trainable_module_edges',False)
                    and bool(packed.canonical.global_projections)!=(global_edges is not None))):
            raise ValueError('dense ordinary chain requires its actual adapter ABI and no unowned global adapters')
        self.packed,self.device = packed,torch.device(device)
        self.global_edges=global_edges
        self.dropout_controller=dropout_controller
        if shared_frozen_from is not None and (
                not isinstance(shared_frozen_from,DenseLayerChain)
                or shared_frozen_from.packed.canonical is not packed.canonical
                or shared_frozen_from.device!=self.device):
            raise ValueError('shared dense chain requires the same canonical state and device')
        self._pending = self._failed = False
        self.track_completed_bucket_scratch = False
        self.forward_checkpoint_lifetime = None
        self.layers = []
        external_masks={} if external_mask_observations is None else dict(external_mask_observations)
        for index in range(packed.shape.layers):
            common=dict(layer=index,tokens=packed.shape.sequence_length,device=device,
                shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.layers[index],
                namespace=seed_namespace*2**24+index,dropout_controller=dropout_controller)
            owner = (DenseOrdinaryLayer.from_frozen_baddbmm_model(model,packed.canonical,
                frozen_inputs=frozen_block_inputs,**common) if frozen_block_inputs is not None else
                DenseOrdinaryLayer.from_model(model,packed.canonical,layer=index,
                tokens=packed.shape.sequence_length,device=device,cosine=cosine,sine=sine,
                shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.layers[index],
                namespace=seed_namespace*2**24+index,dropout_controller=dropout_controller,
                external_mask_observations=external_masks,**selection))
            if affine_gated_selection is not None:
                from .dense_affine_gated_replay import prepare_affine_gated_layer
                prepare_affine_gated_layer(owner,selection=affine_gated_selection,cosine=cosine,sine=sine)
            if shared_affine_profile is not None:
                shared_affine_profile.prepare_layer(owner)
            owner.rebind(self._boundary)
            self.layers.append(owner)
        self.layers = tuple(self.layers)

    def _boundary(self,values):
        values = tuple(values)
        if any(isinstance(value,tuple)for value in values):
            from .dense_mixed_packed_state import tensor_tree_boundary
            return tensor_tree_boundary(values,self._boundary)
        if self.device.type == 'xla':
            from .segmented_resident_engine import _device_data_leaves
            return _device_data_leaves(values,allow_materialized_aliases=True)
        return values

    @torch.no_grad()
    def forward_hidden(self,hidden,current_parameters,*,save_backward=True):
        if self._failed or self._pending:
            raise RuntimeError('dense chain must be healthy and have no pending backward')
        actual_device=(self.packed.validate_lanes(current_parameters,planes=1)
            if self.packed.abi_version=='plural_typed_matrix_parameters_v1'else current_parameters.device)
        if actual_device != self.device:
            raise ValueError('dense chain requires current parameter pages on its device')
        forward_lifetime=getattr(self,'forward_checkpoint_lifetime',None) if save_backward else None
        if forward_lifetime is not None:
            forward_lifetime.begin()
        self._pending = save_backward
        try:
            hidden,current_parameters = self._boundary((hidden,current_parameters))
            logical = self.packed.logical_state(current_parameters)
            # A slice is a lazy XLA view. Binding each layer separately converts
            # the entire current AdamW parameter plane to tiles once per layer.
            # Join all slices at the first existing refresh boundary. The layer
            # owner validates and deduplicates roots, including its own A and B.
            # Only the current forward owns this mapping, never the next update.
            collect = save_backward and self.collect_parameter_views and len(self.layers) > 1
            for owner in self.layers:
                owner.refresh(logical)
                from .dense_source_modules import source_module_norm_owners
                for norm in source_module_norm_owners(owner):
                    norm.refresh(logical)
                    norm._source_save_backward=save_backward
                if collect:
                    leaves = owner.rebind(self._boundary, tuple(logical.values()))
                    logical = dict(zip(logical, leaves, strict=True))
                    collect = False
                else:
                    owner.rebind(self._boundary)
                lifetime=getattr(getattr(owner,'compiled_replay_owner',None),'joint_checkpoint_lifetime',None)
                joint_input = hidden if lifetime is not None and save_backward else None
                forward_input = hidden if forward_lifetime is not None else None
                if getattr(getattr(owner,'compiled_replay_owner',None),
                        'defer_forward_affine_source_retirement',False):
                    hidden = owner.forward(hidden,save_backward=save_backward,
                        defer_affine_source_retirement=True)
                else:
                    hidden = owner.forward(hidden,save_backward=save_backward)
                hidden, = owner.rebind(self._boundary,(hidden,))
                completed=getattr(getattr(owner,'compiled_replay_owner',None),'completed_reported_boundary',None)
                if completed is not None and save_backward:
                    completed(owner,retired_tensors=tuple(owner.destinations.values.values()))
                if lifetime is not None and save_backward:
                    lifetime.capture(owner,joint_input)
                if forward_lifetime is not None:
                    forward_lifetime.capture(owner,forward_input)
            if forward_lifetime is not None:
                forward_lifetime.finish()
            return hidden
        except Exception:
            self._failed = True
            raise

    def retire_completed_bucket_scratch(self):
        """Drop the outgoing shape's declared scratch before constructing another bucket."""
        if not self.track_completed_bucket_scratch:
            return
        if self._pending or self._failed:
            raise RuntimeError('Dense bucket retirement requires a healthy completed step')
        completed = []
        for owner in self.layers:
            if type(owner) is DenseOrdinaryLayer:
                names, leaves = owner.completed_bucket_scratch()
                if names:
                    completed.append((owner, names, leaves))
        for owner, names, leaves in completed:
            owner.release_completed_bucket_scratch(names, leaves)

    @torch.no_grad()
    def backward_raw(self,top_gradient,*,on_layer_scratch_retired=None):
        if self._failed or not self._pending:
            raise RuntimeError('dense chain backward requires its healthy saved forward')
        try:
            gradient, = self._boundary((top_gradient,))
            named = {}
            forward_lifetime=getattr(self,'forward_checkpoint_lifetime',None)
            for owner in reversed(self.layers):
                if forward_lifetime is not None:
                    forward_lifetime.materialize(owner)
                gradient,values = owner.backward(gradient)
                values=dict(values)
                from .dense_source_modules import source_module_norm_owners
                for norm in source_module_norm_owners(owner):
                    contribution=norm.take_gradients()
                    if values.keys()&contribution.keys():
                        raise ValueError('Shared norm requires its independently observed source gradient arrival owner')
                    values.update(contribution)
                rebind_options = ({'observe_completed_bucket_scratch': True}
                    if self.track_completed_bucket_scratch and type(owner) is DenseOrdinaryLayer else {})
                leaves = owner.rebind(self._boundary,(gradient,*values.values()), **rebind_options)
                completed=getattr(getattr(owner,'compiled_replay_owner',None),'completed_layer_boundary',None)
                if completed is not None:
                    completed(owner,retired_tensors=tuple(owner.gated_mlp.destinations.values.values()))
                lifetime=getattr(getattr(owner,'compiled_replay_owner',None),'joint_checkpoint_lifetime',None)
                if lifetime is not None:
                    lifetime.complete(owner)
                if forward_lifetime is not None:
                    forward_lifetime.complete(owner)
                gradient = leaves[0]
                local = dict(zip(values,leaves[1:],strict=True))
                if named.keys() & local.keys():
                    raise ValueError('dense layer chain produced duplicate parameter gradients')
                named.update(local)
                if on_layer_scratch_retired is not None:
                    # The returned gradient leaves now own any storage they
                    # share with the scratch cache through the next consumer.
                    names, scratch = owner.completed_bucket_scratch()
                    if names:
                        owner.release_completed_bucket_scratch(names, scratch)
                        del scratch
                        on_layer_scratch_retired(len(names))
            arena=(self.packed.pack_logical_gradients(named) if self.global_edges is None else
                   self.global_edges.merge_backward(named,gradient))
            arena,gradient = self._boundary((arena,gradient))
            self._pending = False
            return arena,gradient
        except Exception:
            self._failed = True
            raise

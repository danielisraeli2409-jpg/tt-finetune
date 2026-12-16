"""Actual dense physical buckets with one optimizer and shared frozen operands.

Experimental component, NOT automatic admission or lifecycle acceptance.
There is no fake rotary table, repacking on switch, host gradient fallback,
or second optimizer. Positional input edges must match the selected bucket.
"""
from dataclasses import replace

import torch

from .dense_layer_chain import DenseLayerChain
from .dense_training_engine import DenseTrainingEngine


def dense_bucket_view(packed,*,sequence_length,batch_size=None):
    batch_size=packed.shape.batch_size if batch_size is None else batch_size
    if (packed.abi_version not in('dense_adapters_v1','typed_matrix_parameters_v1','plural_typed_matrix_parameters_v1') or type(packed.shape.batch_size) is not int or packed.shape.batch_size<=0
            or isinstance(sequence_length,bool) or not isinstance(sequence_length,int)
            or sequence_length<=0 or sequence_length%32
            or type(batch_size)is not int or not 0<batch_size<=packed.shape.batch_size):
        raise ValueError('dense bucket views require the tiled B1 variable-role ABI')
    return replace(packed,execution_shape=replace(packed.shape,sequence_length=sequence_length,batch_size=batch_size))


class BucketedDenseTrainingEngine(DenseTrainingEngine):
    supports_smaller_batches = True

    def __init__(self,packed,*,model,descriptor_bundle,device,sequence_buckets,max_seq_length,
                 rotary_provider=None,dropout_controller=None,external_mask_observations=None,frozen_block_inputs=None,
                 global_edges=None,numerical_contract=None,raw_affine_norm_profile=None,four_norm_profile=None,
                 scaled_rms_selection=None,affine_gated_selection=None,shared_affine_selection=None,unscaled_rms_batch_selection=None,
                 cached_key_scalar_precision=None,centered_norm_contract=None,centered_position_factory=None,
                 tiled_parameter_prefix=False):
        buckets=tuple(sorted(set(sequence_buckets)))
        if numerical_contract not in (None, 'original_compiled_tt_branch_replay', 'original_compiled_tt_pre_norm_replay',
                'original_tt_safe_streamed_branch_reported_checkpoints_v1',
                'architecture_safe_compiled_tt_affine_pre_norm_replay',
                'architecture_safe_compiled_tt_parallel_affine_replay'):
            raise ValueError('unknown bucketed dense numerical contract')
        if numerical_contract == 'architecture_safe_compiled_tt_parallel_affine_replay':
            from .dense_compiled_attention import compiled_split_root_sequence_matches
            if len(buckets) != 1 or not compiled_split_root_sequence_matches(buckets[0]):
                raise NotImplementedError('compiled parallel replay needs one complete-head tiled physical bucket')
        elif numerical_contract == 'architecture_safe_compiled_tt_affine_pre_norm_replay':
            from .dense_compiled_eager_attention import compiled_eager_sequence_matches
            if not all(compiled_eager_sequence_matches(sequence)for sequence in buckets):
                raise NotImplementedError('compiled affine replay needs actual tiled physical buckets')
        elif numerical_contract is not None:
            from .dense_two_axis_resident_replay_attention import resident_replay_sequence_matches
            if not resident_replay_sequence_matches(buckets):
                raise NotImplementedError('compiled branch replay needs one S128 bucket only in legacy mode; '
                    'two-axis replay requires one actual tiled physical bucket')
        if (not buckets or isinstance(max_seq_length,bool) or not isinstance(max_seq_length,int)
                or any(isinstance(s,bool) or not isinstance(s,int) or s<=0 or s%32 for s in buckets)
                or max(buckets)>max_seq_length or packed.shape.sequence_length not in buckets):
            raise ValueError('dense physical buckets must include the initial tiled geometry and fit the context ceiling')
        self._frozen_block_inputs={} if frozen_block_inputs is None else frozen_block_inputs
        if centered_norm_contract is not None:
            from .dense_centered_norm_contract import centered_norm_checkpoint_identity
            centered_norm_checkpoint_identity(packed.canonical,contract=centered_norm_contract,
                sequence_buckets=buckets)
        if shared_affine_selection is not None and (len(buckets)!=1
                or buckets!=shared_affine_selection.sequence_buckets):
            raise ValueError('shared affine profile requires its complete selected singleton physical bucket set')
        if affine_gated_selection is not None and buckets!=affine_gated_selection.sequence_buckets:
            raise ValueError('affine gated profile requires its complete selected physical bucket set')
        if scaled_rms_selection is not None and buckets!=scaled_rms_selection.sequence_buckets:
            raise ValueError('scaled RMS profile requires its complete selected physical bucket set')
        if four_norm_profile is not None and buckets!=four_norm_profile.sequence_buckets:
            raise ValueError('four-norm profile requires its actual complete physical bucket set')
        if raw_affine_norm_profile is not None:
            from .dense_raw_affine_profile import DenseRawAffineNormProfile
            if (not isinstance(raw_affine_norm_profile,DenseRawAffineNormProfile)
                    or buckets!=raw_affine_norm_profile.physical_sequence_buckets):
                raise ValueError('raw affine norm profile needs the exact selected physical buckets')
        if self._frozen_block_inputs:
            from .dense_frozen_block_inputs import DenseFrozenBlockInputPlan
            if (set(self._frozen_block_inputs)!=set(buckets) or rotary_provider is not None
                    or any(not isinstance(plan,DenseFrozenBlockInputPlan) or plan.tokens!=sequence
                        for sequence,plan in self._frozen_block_inputs.items())):
                raise ValueError('frozen score buckets need actual complete inputs and no rotary tables')
        elif getattr(model, '_tt_layer_frame_owner', None) is not None:
            if buckets != (packed.shape.sequence_length,) or rotary_provider is not None:
                raise ValueError("Only the actual decoder frame may bind its position operands")
        elif packed.canonical.architecture.rope.uses_rope:
            if not callable(rotary_provider):
                raise ValueError('rotary dense buckets require actual per-geometry tables')
        elif rotary_provider is not None:
            raise ValueError('unrotated dense buckets must not acquire fake rotary tables')
        if tiled_parameter_prefix and (len(buckets) < 2 or torch.device(device).type != 'xla'
                or packed.abi_version != 'dense_adapters_v1'
                or packed.trainable_pages.dtype != torch.bfloat16
                or packed.trainable_pages.shape[1] != 32 or packed.trainable_pages.shape[0] % 32):
            raise ValueError('Tiled parameter prefix needs a variable Layerwise BF16 page arena')
        self._tiled_parameter_prefix = tiled_parameter_prefix
        self.sequence_buckets,self.max_seq_length=buckets,max_seq_length
        self._model,self._rotary_provider=model,rotary_provider
        self._external_mask_observations={} if external_mask_observations is None else external_mask_observations
        cosine,sine=self._tables(packed.shape.sequence_length)
        super().__init__(packed,model=model,descriptor_bundle=descriptor_bundle,device=device,
                         cosine=cosine,sine=sine,dropout_controller=dropout_controller,
                         external_mask_observations=self._external_mask_observations.get(packed.shape.sequence_length),
                         frozen_block_inputs=self._frozen_block_inputs.get(packed.shape.sequence_length),global_edges=global_edges,
                         **({'numerical_contract': numerical_contract} if numerical_contract is not None else {}),
                         **(dict(raw_affine_norm_profile=raw_affine_norm_profile) if raw_affine_norm_profile is not None else {}),
                         **(dict(four_norm_profile=four_norm_profile) if four_norm_profile is not None else {}),
                         **(dict(scaled_rms_selection=scaled_rms_selection) if scaled_rms_selection is not None else {}),
                         **(dict(unscaled_rms_batch_selection=unscaled_rms_batch_selection)if unscaled_rms_batch_selection is not None else{}),
                         **(dict(affine_gated_selection=affine_gated_selection) if affine_gated_selection is not None else {}),
                         **(dict(shared_affine_selection=shared_affine_selection) if shared_affine_selection is not None else {}),
                         **(dict(centered_norm_contract=centered_norm_contract) if centered_norm_contract is not None else {}),
                         **(dict(centered_position_factory=centered_position_factory) if centered_position_factory is not None else {}),
                         **(dict(cached_key_scalar_precision=cached_key_scalar_precision) if cached_key_scalar_precision is not None else {}))
        self._initial_chain=self.chain
        from .segmented_resident_engine import building_symbolic_streamed_graph

        self.chain.track_completed_bucket_scratch = (self.device.type == 'xla'
            and not building_symbolic_streamed_graph()
            and (len(buckets) > 1 or packed.shape.batch_size > 1))
        self._chains={packed.shape.sequence_length:self.chain}
        self._geometry_replay_owners={packed.shape.sequence_length:getattr(self,'compiled_replay_owner',None)}
        self._constructed_geometries={(packed.shape.batch_size, packed.shape.sequence_length)}
        self._next_chain_namespace = 1

    def current_parameter_pages(self):
        if not getattr(self, '_tiled_parameter_prefix', False):
            return super().current_parameter_pages()
        from tt_finetune.kernels.tt_lang_arena_page_copy import build_tt_lang_arena_page_copy
        from .resident_engine import _device_seed

        rows, columns = self.packed.trainable_pages.shape
        state = self.optimizer_state
        if state.shape != (3 * rows, columns) or state.dtype != torch.bfloat16 or state.device != self.device:
            raise RuntimeError('Tiled parameter prefix lost its current packed optimizer state')
        copy = build_tt_lang_arena_page_copy(rows=rows, columns=columns, source_page_offset=0)
        destination = _device_seed((rows, columns), dtype=state.dtype, device=state.device)
        return copy(state, destination)

    def _tables(self,sequence):
        return (None,None) if self._rotary_provider is None else self._rotary_provider(sequence)

    @property
    def selected_sequence_bucket(self):
        return self.chain.packed.shape.sequence_length

    @property
    def constructed_sequence_buckets(self):
        return tuple(sorted({sequence for _, sequence in self._constructed_geometries}))

    @property
    def selected_batch_size(self):
        return self.chain.packed.shape.batch_size

    @property
    def constructed_geometries(self):
        return tuple(sorted(self._constructed_geometries))

    def supports_completed_chain_retirement(self):
        """Use the ordinary variable-width decoder's established boundaries."""
        return (type(self) is BucketedDenseTrainingEngine and self._tiled_parameter_prefix
                and self.device.type == 'xla' and self.packed.shape.batch_size == 1
                and self.global_edges is None and self.dropout_controller is None
                and self.compiled_replay_owner is None and self.forward_checkpoint_lifetime is None
                and not self.compiled_backward_recompute
                and self._ordinary_chain(self._initial_chain))

    @staticmethod
    def _ordinary_chain(chain):
        from .dense_gated_mlp import DenseGatedMLP
        from .dense_head_attention import DenseLogicalHeadAttention
        from .dense_ordinary_layer import DenseOrdinaryLayer
        from .dense_projection import DenseProjectionOwner

        return (type(chain) is DenseLayerChain and chain.track_completed_bucket_scratch
                and chain.global_edges is None and chain.forward_checkpoint_lifetime is None
                and bool(chain.layers) and all(
                    type(layer) is DenseOrdinaryLayer and type(layer.gated_mlp) is DenseGatedMLP
                    and type(layer.logical_head_attention) is DenseLogicalHeadAttention
                    and layer.dropout_controller is None
                    and all(type(owner) is DenseProjectionOwner
                            for owner in (*layer.projections.values(), *layer.gated_mlp.projections.values()))
                    for layer in chain.layers))

    def completed_chain_generation(self, chain):
        if (not self._ordinary_chain(chain) or self._pending_shape is not None
                or self._pending_gradients is not None or chain._pending or chain._failed):
            raise RuntimeError('Dense chain retirement requires its healthy completed decoder')
        generations = []
        for layer in chain.layers:
            owners = (layer, layer.gated_mlp, *layer.projections.values(), *layer.gated_mlp.projections.values())
            if any(owner.pending is not None or owner.generation <= 0 for owner in owners):
                raise RuntimeError('Dense chain retirement requires completed owner generations')
            generations.append(tuple(owner.generation for owner in owners))
        return tuple(generations)

    def retire_completed_chain(self, chain, generations):
        key = chain.packed.shape.sequence_length
        if (chain is self.chain or chain is self._initial_chain or self._chains.get(key) is not chain
                or self._geometry_replay_owners.get(key) is not None
                or self.completed_chain_generation(chain) != generations):
            raise RuntimeError('Dense chain retirement changed its inactive completed generation')
        del self._chains[key]

    def select_sequence_bucket(self,sequence):
        return self.select_geometry(self.packed.shape.batch_size,sequence)

    def select_geometry(self,batch_size,sequence):
        edges=getattr(self,'global_edges',None)
        if edges is not None:
            edges.require_bucket_switch(sequence)
        if (self._pending_shape is not None or self._pending_gradients is not None
                or self.chain._pending or self.chain._failed):
            raise RuntimeError('cannot switch dense bucket during a pending or unhealthy training step')
        if isinstance(sequence,bool) or not isinstance(sequence,int) or sequence not in self.sequence_buckets:
            raise ValueError('physical sequence is not in the selected dense bucket plan')
        if type(batch_size)is not int or not 0<batch_size<=self.packed.shape.batch_size:
            raise ValueError('physical batch is outside the selected dense geometry plan')
        key=sequence if batch_size==self.packed.shape.batch_size else(batch_size,sequence)
        if self.chain is not self._chains.get(key):
            self.chain.retire_completed_bucket_scratch()
        if key not in self._chains:
            cosine,sine=self._tables(sequence)
            view=dense_bucket_view(self.packed,sequence_length=sequence,batch_size=batch_size)
            namespace = self._next_chain_namespace
            self._next_chain_namespace += 1
            self._chains[key]=DenseLayerChain(view,model=self._model,device=self.device,
                cosine=cosine,sine=sine,shared_frozen_from=self._initial_chain,
                seed_namespace=namespace,dropout_controller=getattr(self,'dropout_controller',None),
                **(dict(numerical_contract=self.numerical_contract)if getattr(self,'numerical_contract',None) is not None else {}),
                external_mask_observations=getattr(self,'_external_mask_observations',{}).get(sequence),
                **(dict(unscaled_rms_batch_selection=self.unscaled_rms_batch_selection)
                    if getattr(self,'unscaled_rms_batch_selection',None)is not None else{}),
                **(dict(centered_norm_contract=self.centered_norm_contract)
                    if getattr(self,'centered_norm_contract',None) is not None else {}),
                **(dict(centered_position_factory=self.centered_position_factory)
                    if getattr(self,'centered_position_factory',None) is not None else {}),
                **(dict(four_norm_profile=self.four_norm_profile) if getattr(self,'four_norm_profile',None) is not None else {}),
                **(dict(cached_key_scalar_precision=self.cached_key_scalar_precision)
                    if getattr(self,'cached_key_scalar_precision',None) is not None else {}),
                global_edges=getattr(self,'global_edges',None),
                **(dict(frozen_block_inputs=getattr(self,'_frozen_block_inputs',{})[sequence])
                    if getattr(self,'_frozen_block_inputs',{}) else {}))
            self._chains[key].track_completed_bucket_scratch = self._initial_chain.track_completed_bucket_scratch
            self._constructed_geometries.add((batch_size, sequence))
        self.chain=self._chains[key]
        if getattr(self,'numerical_contract',None)=='architecture_safe_compiled_tt_affine_pre_norm_replay':
            if key not in self._geometry_replay_owners:
                self.compiled_replay_owner=None
                self.enable_compiled_replay()
                self._geometry_replay_owners[key]=self.compiled_replay_owner
            else:self.compiled_replay_owner=self._geometry_replay_owners[key]

    def forward_hidden(self,hidden):
        self.select_geometry(int(hidden.shape[0])if hidden.ndim==3 else self.selected_batch_size,int(hidden.shape[-2])if hidden.ndim==3 else int(hidden.shape[-2])//self.selected_batch_size)
        if getattr(self, '_tiled_parameter_prefix', False):
            self.chain.collect_parameter_views = (
                self.supports_completed_chain_retirement() and self._ordinary_chain(self.chain))
        return super().forward_hidden(hidden)

    def forward_inference(self,hidden):
        self.select_geometry(int(hidden.shape[0])if hidden.ndim==3 else self.selected_batch_size,int(hidden.shape[-2])if hidden.ndim==3 else int(hidden.shape[-2])//self.selected_batch_size)
        return super().forward_inference(hidden)

    def step_tokens(self,input_ids,labels,edges,scalars):
        if input_ids.ndim!=2 or labels.shape!=input_ids.shape:
            raise ValueError('token and label tensors must match the actual B1 physical geometry')
        self.select_geometry(int(input_ids.shape[0]),int(input_ids.shape[1]))
        return super().step_tokens(input_ids,labels,edges,scalars)

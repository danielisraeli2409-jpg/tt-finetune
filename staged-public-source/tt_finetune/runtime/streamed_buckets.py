"""Physical bucket selection over the existing streamed native training engine.

One canonical optimizer owns parameters and m/v for every bucket. Decoder
chains share immutable frozen device weights and have private activations.
An admitted serial chain can reuse one adapter destination bank at idle
geometry handoffs.
"""
from dataclasses import replace

import torch

from .packed_state import _packed_tile_pages
from .streamed_layer_chain import StreamedLayerChain
from .streamed_training_engine import StreamedTrainingEngine


def streamed_bucket_view(packed, *, sequence_length, cosine, sine, batch_size=None):
    """Change activation/RoPE geometry without repacking weights or gradients.

    The streamed decoder never uses the legacy gradient arena's scratch
    prefix for activations. Keeping the original gradient plan therefore
    preserves a single accepted optimizer ABI for all sequence buckets.
    Only this bucket's RoPE tables are newly allocated; no S-by-S mask exists.
    Tables must be supplied for the requested geometry, not silently sliced
    from another dynamic-RoPE context.
    """
    if (packed.abi_version != 'streamed_v2' or type(packed.shape.batch_size) is not int
            or packed.shape.batch_size <= 0):
        raise ValueError('bucket views require the streamed ABI and an actual positive batch')
    if isinstance(sequence_length,bool) or not isinstance(sequence_length,int) or sequence_length <= 0 or sequence_length % 32:
        raise ValueError('physical sequence bucket must be a positive tile multiple')
    batch_size=packed.shape.batch_size if batch_size is None else batch_size
    if type(batch_size) is not int or not 0 < batch_size <= packed.shape.batch_size:
        raise ValueError('physical batch is outside the selected streamed geometry plan')
    shape = (sequence_length,packed.shape.head_dim)
    tables = []
    for table in (cosine,sine):
        if (not isinstance(table,torch.Tensor) or table.device.type != 'cpu' or
            table.dtype != torch.bfloat16 or tuple(table.shape) not in (shape,(1,*shape))):
            raise ValueError('bucket rotary tables must be host BF16 tensors matching S/head_dim')
        tables.append(table.reshape(shape).contiguous())
    return replace(packed,shape=replace(packed.shape,sequence_length=sequence_length,batch_size=batch_size),
                   rotary_pages=_packed_tile_pages(*tables))


class BucketedStreamedTrainingEngine(StreamedTrainingEngine):
    """Choose a real executable shape without padding to the context ceiling."""

    supports_smaller_batches = True

    def __init__(self,packed,*,descriptor_bundle,device,sequence_buckets,
                 max_seq_length,rotary_provider,resource_admission=None,numerical_contract=None,
                 share_bucket_trainables=False):
        buckets = tuple(sorted(set(sequence_buckets)))
        if (not buckets or any(isinstance(s,bool) or not isinstance(s,int) or s <= 0 or s % 32 for s in buckets)
            or max(buckets) > max_seq_length or packed.shape.sequence_length not in buckets):
            raise ValueError('physical buckets must be tiled, include the initial geometry and fit the context ceiling')
        if not callable(rotary_provider):
            raise TypeError('bucket execution requires a rotary-table provider')
        if resource_admission is not None and not callable(resource_admission):
            raise TypeError('bucket resource admission must be callable or absent')
        self._resource_admission = resource_admission
        self.share_bucket_trainables = share_bucket_trainables
        if resource_admission is not None:
            commit=resource_admission(packed.shape.sequence_length)
            if callable(commit):commit()
        self.sequence_buckets = buckets
        self.max_seq_length = max_seq_length
        self._rotary_provider = rotary_provider
        selection=({'numerical_contract':numerical_contract} if numerical_contract is not None else {})
        super().__init__(packed,descriptor_bundle=descriptor_bundle,device=device,**selection)
        self._initial_chain = self.chain
        self._chains = {packed.shape.sequence_length:self.chain}
        self._geometry_replay_owners={packed.shape.sequence_length:self._streamed_compiled_replay_owner}

    @property
    def selected_sequence_bucket(self):
        return self.chain.packed.shape.sequence_length

    @property
    def constructed_sequence_buckets(self):
        return tuple(sorted({c.packed.shape.sequence_length for c in self._chains.values()}))

    @property
    def selected_batch_size(self):
        return self.chain.packed.shape.batch_size

    @property
    def constructed_geometries(self):
        return tuple(sorted((c.packed.shape.batch_size,c.packed.shape.sequence_length)
                            for c in self._chains.values()))

    def verify_shared_trainable_bank(self):
        if not self.share_bucket_trainables:
            raise RuntimeError("Streamed adapter bank was not selected")
        canonical = self._initial_chain.layers
        for chain in self._chains.values():
            for layer, source in zip(chain.layers, canonical, strict=True):
                if layer.state.trainable is not source.state.trainable:
                    raise RuntimeError("Constructed geometry has a separate streamed adapter bank")

    def select_sequence_bucket(self,sequence_length):
        return self.select_geometry(self.packed.shape.batch_size,sequence_length)

    def select_geometry(self,batch_size,sequence_length):
        from .streamed_compiled_replay import StreamedCompiledReplay,validate_streamed_chain_idle
        if self._pending_shape is not None or self._pending_gradients is not None:
            raise RuntimeError('cannot switch physical bucket during a pending training step')
        if type(sequence_length) is not int or sequence_length not in self.sequence_buckets:
            raise ValueError('physical sequence is not in the selected bucket plan')
        if type(batch_size) is not int or not 0 < batch_size <= self.packed.shape.batch_size:
            raise ValueError('physical batch is outside the selected streamed geometry plan')
        window = getattr(self, '_gradient_window', None)
        if window is not None:
            window.require_next_microbatch(self)
        old_chain=self.chain
        old_owner=getattr(self,'_streamed_compiled_replay_owner',None)
        if old_owner is not None:old_owner._active_engine()
        binding=getattr(self,'public_bf16_nll_binding',None)
        if binding is not None:binding.validate_idle()
        for chain in self._chains.values():validate_streamed_chain_idle(chain)
        owners=getattr(self,'_geometry_replay_owners',{})
        for owner in owners.values():
            if owner is not None:owner.validate_geometry_idle(require_retired_buffers=True)
        key=sequence_length if batch_size==self.packed.shape.batch_size else (batch_size,sequence_length)
        if key in self._chains and self._chains[key] is old_chain:
            return
        admission_commit=None
        new_chain=self._chains.get(key)
        new_owner=owners.get(key)
        if new_chain is None:
            resource=getattr(self,'_resource_admission',None)
            if resource is not None:
                if batch_size==self.packed.shape.batch_size:admission_commit=resource(sequence_length)
                else:admission_commit=resource(sequence_length,batch_size=batch_size)
            cosine,sine=self._rotary_provider(sequence_length)
            view=streamed_bucket_view(self.packed,sequence_length=sequence_length,
                                      batch_size=batch_size,cosine=cosine,sine=sine)
            new_chain=StreamedLayerChain(view,device=self.device,
                tensor_power_norms=self._initial_chain.tensor_power_norms,
                shared_frozen_from=self._initial_chain,seed_namespace=len(self._chains),
                numerical_contract=getattr(self,'numerical_contract',None),
                **({'share_bucket_trainables':True} if getattr(self,'share_bucket_trainables',False) else {}))
            if old_owner is not None:new_owner=StreamedCompiledReplay(self,chain=new_chain)
        if old_owner is not None:
            if not isinstance(new_owner,StreamedCompiledReplay):
                raise ValueError('selected compiled numerical contract has no represented physical bucket owner')
            old_owner.select_reported_destinations()
        # Loss rebind checks the registered chain/owner and shared optimizer.
        # Roll back pointer/cache changes if any invariant rejects the handoff.
        is_new=key not in self._chains
        self._chains[key]=new_chain;owners[key]=new_owner
        self._geometry_replay_owners=owners
        self.chain=new_chain;self._streamed_compiled_replay_owner=new_owner
        try:
            if getattr(self,'share_bucket_trainables',False):
                self.verify_shared_trainable_bank()
            if binding is not None:binding.select_geometry_replay(new_owner,previous_owner=old_owner)
            if callable(admission_commit):admission_commit()
        except BaseException:
            self.chain=old_chain;self._streamed_compiled_replay_owner=old_owner
            if is_new:self._chains.pop(key);owners.pop(key)
            raise
        if getattr(self,'share_bucket_trainables',False):
            # The outgoing geometry's activation/replay leases are already
            # closed. On re-entry it must copy the contemporary optimizer
            # pages before using any projection destination from this bank.
            for layer in old_chain.layers:
                layer.state._trainables_loaded = False

    def forward_hidden(self,hidden):
        self.select_geometry(int(hidden.shape[0]) if hidden.ndim==3 else self.selected_batch_size,
            int(hidden.shape[-2]) if hidden.ndim==3 else int(hidden.shape[-2])//self.selected_batch_size)
        return super().forward_hidden(hidden)

    def forward_inference(self,hidden):
        self.select_geometry(int(hidden.shape[0]) if hidden.ndim==3 else self.selected_batch_size,
            int(hidden.shape[-2]) if hidden.ndim==3 else int(hidden.shape[-2])//self.selected_batch_size)
        return super().forward_inference(hidden)

    def step_tokens(self,input_ids,labels,edges,scalars):
        if input_ids.ndim != 2 or tuple(labels.shape) != tuple(input_ids.shape):
            raise ValueError('token and label tensors must have the same batch/sequence shape')
        self.select_geometry(int(input_ids.shape[0]),int(input_ids.shape[1]))
        return super().step_tokens(input_ids,labels,edges,scalars)

"""Explicit global A/B ownership over the existing rectangular projection.

Component only: actual input/output caller observation and public engine
integration are still required. Mapping a role does not prove its execution
order. No default admission is widened by this module.
"""
from dataclasses import replace

import torch

from .dense_projection import DenseDestinations,DenseProjectionOwner


class DenseGlobalProjectionEdge:
    """One bucket-private lifetime, shared frozen weights, current packed A/B.

    Never refresh from the initially loaded PEFT model. The caller must supply
    the current optimizer's parameter pages explicitly for each generation.
    No second optimizer, frozen trainable substitute or host gradient replay.
    """
    def __init__(self,canonical,*,role,tokens,device,namespace,shared_frozen_from=None,batch_size=1):
        matches=[projection for projection in canonical.global_projections if projection.role==role]
        if role not in ('embedding_in','embedding_out') or len(matches)!=1:
            raise ValueError('global edge requires one actual canonical input/output projection role')
        if (type(batch_size) is not int or batch_size<=0 or batch_size!=1
                and (type(tokens) is not int or tokens<=0 or tokens%32)):
            raise ValueError('global edge requires an explicit batch and tiled sequence')
        self.canonical,self.role,self.tokens=canonical,role,tokens
        self.batch_size,self.rows=batch_size,batch_size*tokens
        self.device=torch.device(device)
        if shared_frozen_from is not None and (
                not isinstance(shared_frozen_from,DenseGlobalProjectionEdge)
                or shared_frozen_from.canonical is not canonical or shared_frozen_from.role!=role
                or shared_frozen_from.batch_size!=batch_size
                or shared_frozen_from.device!=self.device):
            raise ValueError('shared global edge requires the same canonical role and device')
        self.projection=matches[0]
        self.destinations=DenseDestinations(device,namespace=namespace)
        self.owner=DenseProjectionOwner(self.projection,tokens=self.rows,device=device,destinations=self.destinations,
            shared_frozen_from=None if shared_frozen_from is None else shared_frozen_from.owner)
        self._pending_shape=None
        self._failed=False

    def refresh_from_parameter_pages(self,packed,current_parameter_pages):
        if self._failed or self._pending_shape is not None or self.owner.pending is not None:
            raise RuntimeError('global edge needs a healthy idle lifetime before refreshing packed authority')
        if (packed.abi_version!='dense_adapters_v1' or packed.canonical is not self.canonical
                or current_parameter_pages.device!=self.device):
            raise ValueError('global edge requires this canonical packed parameter authority on its device')
        if self.batch_size!=1 and (packed.shape.batch_size,packed.shape.sequence_length)!=(
                self.batch_size,self.tokens):
            raise ValueError('packed global edge authority differs from the observed batched bucket')
        self.owner.refresh(packed.logical_state(current_parameter_pages))

    @torch.no_grad()
    def forward(self,source,*,save_backward=True):
        if self._failed or self._pending_shape is not None:
            raise RuntimeError('global edge must be healthy and idle before forward')
        expected=(self.rows,self.owner.inputs)
        shape=tuple(source.shape)
        if self.batch_size==1 and shape not in (expected,(1,*expected)):
            raise ValueError('global edge requires actual B1 physical token/input feature geometry')
        if self.batch_size!=1 and shape!=(self.batch_size,self.tokens,self.owner.inputs):
            raise ValueError('global edge requires its observed batched token/input feature geometry')
        if type(save_backward) is not bool:
            raise ValueError('global edge backward lifetime must be explicit')
        try:
            output=self.owner.forward(source.reshape(expected),save_backward=save_backward)
            if save_backward:
                self._pending_shape=shape
            return output.reshape((*shape[:-1],self.owner.outputs))
        except Exception:
            self._failed=True
            raise

    @torch.no_grad()
    def backward(self,gradient):
        shape=self._pending_shape
        if self._failed or shape is None:
            raise RuntimeError('global edge backward requires its healthy saved forward')
        if tuple(gradient.shape)!=(*shape[:-1],self.owner.outputs):
            raise ValueError('global edge gradient differs from its saved physical geometry')
        try:
            dx,named=self.owner.backward(gradient.reshape(self.rows,self.owner.outputs))
            expected={self.projection.a_parameter_name,self.projection.b_parameter_name}
            if set(named)!=expected:
                raise ValueError('global edge must return its actual A/B gradients exactly once')
            self._pending_shape=None
            return dx.reshape(shape),named
        except Exception:
            self._failed=True
            raise

    def rebind(self,boundary,extra=()):
        """Retire lazy operands/checkpoints on device without dropping edge state."""
        owner=self.owner
        tensors=[value for value in (owner.weight,owner.bias,owner.a,owner.b) if value is not None]
        tensors.extend((*self.destinations.values.values(),*extra))
        if owner.pending is not None:
            saved=owner.pending
            tensors.extend((saved.source,saved.rank_hidden,saved.lora_a,saved.lora_b))
        unique=tuple({id(value):value for value in tensors}.values())
        leaves=tuple(boundary(unique))
        if len(leaves)!=len(unique) or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
                for a,b in zip(unique,leaves)):
            raise ValueError('global edge boundary changed its tensor contract')
        mapping=dict(zip(map(id,unique),leaves))
        rebind=lambda value:None if value is None else mapping[id(value)]
        owner.weight,owner.bias,owner.a,owner.b=map(rebind,(owner.weight,owner.bias,owner.a,owner.b))
        self.destinations.values.update({name:rebind(value) for name,value in self.destinations.values.items()})
        if owner.pending is not None:
            saved=owner.pending
            owner.pending=replace(saved,source=rebind(saved.source),rank_hidden=rebind(saved.rank_hidden),
                lora_a=rebind(saved.lora_a),lora_b=rebind(saved.lora_b))
        return tuple(map(rebind,extra))


def pack_dense_decoder_and_edge_gradients(packed,decoder_gradients,edge_gradient_groups):
    """Merge all actual global and decoder trainables once BEFORE clip/AdamW.

    Packing and global-norm parameter order remain the existing canonical ABI.
    No zero-filled omission, in-place page write or per-edge optimizer exists.
    """
    if packed.abi_version!='dense_adapters_v1':
        raise ValueError('global gradient merge requires actual dense adapter pages')
    canonical=packed.canonical
    decoder_names={name for layer in canonical.layers for projection in layer.projections
        for name in (projection.a_parameter_name,projection.b_parameter_name)}
    if set(decoder_gradients)!=decoder_names:
        raise ValueError('decoder gradients must own the complete actual layer parameter set')
    expected={frozenset((projection.a_parameter_name,projection.b_parameter_name))
        for projection in canonical.global_projections}
    groups=tuple(edge_gradient_groups)
    seen=set()
    values=dict(decoder_gradients)
    for group in groups:
        names=frozenset(group)
        if names not in expected or names in seen or values.keys() & group.keys():
            raise ValueError('global gradient groups must own unique actual complete A/B pairs')
        seen.add(names)
        values.update(group)
    if seen!=expected:
        raise ValueError('global gradients must include every actual global projection')
    return packed.pack_logical_gradients(values)

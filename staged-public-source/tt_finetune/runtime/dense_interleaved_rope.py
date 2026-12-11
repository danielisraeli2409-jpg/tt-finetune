"""Typed interleaved BF16-input/FP32-table rotary component, NOT admission.

This is a distinct contract from split-half BF16 RoPE. Forward promotes each
BF16 product to FP32; backward crosses back to BF16 on EACH product branch,
before inverse pairing and accumulation. A single FP32 inverse followed by one
BF16 cast is not interchangeable. Static table expansion is host-only; evolving
operands/derivatives remain on device. Native qualification is separate.
"""
import functools
import os
import threading

import torch


def _complete_position_call(function):
    """Complete every literal intermediate root at one whole-owner boundary.

    Each root is retained through the wait-true device-data join. Cached DPS
    identities are handed to the completed leaves before another call can
    reuse them. This changes submission boundaries, never rotary arithmetic.
    """
    @functools.wraps(function)
    def execute(self,*args,**kwargs):
        if (self.device.type!='xla' or os.environ.get('TT_LANG_RETURN_FUNCTIONAL_OUTPUTS')=='1'
                or os.environ.get('TT_LANG_RETURN_DPS_PAIR')=='1'):
            return function(self,*args,**kwargs)
        if self._pending_retirements is not None:
            raise RuntimeError('overlapping position-owner calls cannot share DPS destinations')
        pending=[]
        self._pending_retirements=(threading.get_ident(),pending)
        try:
            result=function(self,*args,**kwargs)
            if not pending or pending[-1] is not result:
                raise RuntimeError('position completion requires its literal terminal retirement')
            roots=tuple({id(value):value for value in pending}.values())
            from .dense_projection import DenseDestinations,_ScopedDenseDestinations
            from .segmented_resident_engine import _device_data_leaves
            destinations=self.destinations
            while isinstance(destinations,_ScopedDenseDestinations):
                destinations=destinations.parent
            if not isinstance(destinations,DenseDestinations):
                raise TypeError('position completion requires its typed DPS authority')
            identities={id(value) for value in roots}
            cached=[(name,value) for name,value in destinations.values.items() if id(value) in identities]
            leaves=tuple(_device_data_leaves(roots,allow_materialized_aliases=True))
            if len(leaves)!=len(roots) or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
                    for a,b in zip(roots,leaves,strict=True)):
                raise ValueError('position completion changed tensor metadata')
            mapping=dict(zip(map(id,roots),leaves,strict=True))
            if any(destinations.values.get(name) is not value for name,value in cached):
                raise RuntimeError('position DPS cache changed before completed handoff')
            for name,value in cached:
                destinations.rebind_after_boundary(name,source=value,replacement=mapping[id(value)],retired_tensors=leaves)
            row=self._completion_counts[function.__name__]
            row['calls']+=1
            row['requested_retirements']+=len(pending)
            row['completed_roots']+=len(roots)
            row['DPS_roots_rebound']+=len(cached)
            return mapping[id(result)]
        finally:
            self._pending_retirements=None
    return execute


class DenseInterleavedMixedRope:
    """Heads-major component with explicitly declared slice/concat semantics."""
    def __init__(self,sine,cosine,*,head_dimension,split_prefix_tail,device,destinations,batch_size=1):
        if (not isinstance(sine,torch.Tensor) or not isinstance(cosine,torch.Tensor)
                or sine.device.type!='cpu' or cosine.device!=sine.device
                or sine.dtype!=torch.float32 or cosine.dtype!=sine.dtype
                or sine.ndim!=3 or sine.shape[0]!=1 or cosine.shape!=sine.shape
                or sine.requires_grad or cosine.requires_grad or sine.shape[1]<=0
                or not torch.isfinite(sine).all() or not torch.isfinite(cosine).all()
                or type(head_dimension) is not int or head_dimension<=0 or head_dimension%32
                or type(split_prefix_tail) is not bool or type(batch_size) is not int or batch_size<=0):
            raise ValueError('interleaved mixed rotary requires frozen FP32 half-width tables and explicit geometry')
        self.rotary_dimension=sine.shape[-1]*2
        if not 0<self.rotary_dimension<=head_dimension:
            raise ValueError('interleaved rotary prefix exceeds its physical head')
        if not split_prefix_tail and self.rotary_dimension!=head_dimension:
            raise ValueError('partial rotary needs its actual split/concat consumer')
        self.device=torch.device(device)
        if self.device.type not in ('cpu','xla') or destinations.device!=self.device:
            raise ValueError('interleaved rotary requires shared CPU diagnostic or native XLA destinations')
        self.destinations=destinations
        self._pending_retirements=None
        self._completion_counts={name:dict(calls=0,requested_retirements=0,completed_roots=0,DPS_roots_rebound=0)
            for name in ('forward','backward')}
        self.sequence,self.head_dimension=sine.shape[1],head_dimension
        self.batch_size=batch_size
        if self.device.type=='xla' and self.sequence%32:
            raise ValueError('interleaved native transport requires tiled physical rows')
        self.split_prefix_tail=split_prefix_tail
        self.order=tuple(c^1 if c<self.rotary_dimension else c for c in range(head_dimension))
        padding=head_dimension-self.rotary_dimension
        from .segmented_resident_engine import stream_initialized_input

        self.sine=stream_initialized_input("interleaved_rope.sine",
            torch.nn.functional.pad(sine.repeat_interleave(2,-1),(0,padding),value=0).unsqueeze(1), self.device)
        self.cosine=stream_initialized_input("interleaved_rope.cosine",
            torch.nn.functional.pad(cosine.repeat_interleave(2,-1),(0,padding),value=1).unsqueeze(1), self.device)
        indices=torch.arange(head_dimension)
        prefix=indices<self.rotary_dimension
        self.prefix=stream_initialized_input("interleaved_rope.prefix", prefix.reshape(1,1,1,-1), self.device)
        self.forward_negative=stream_initialized_input("interleaved_rope.forward_negative",
            (prefix&(indices%2==0)).reshape(1,1,1,-1), self.device)
        self.backward_negative=stream_initialized_input("interleaved_rope.backward_negative",
            (prefix&(indices%2==1)).reshape(1,1,1,-1), self.device)

    @property
    def tensors(self):
        return self.sine,self.cosine,self.prefix,self.forward_negative,self.backward_negative

    def rebind(self,mapping):
        self.sine,self.cosine,self.prefix,self.forward_negative,self.backward_negative=(mapping[id(v)] for v in self.tensors)

    def _check(self,value,dtype):
        if (value.ndim!=4 or value.shape[0]!=self.batch_size or value.shape[1]<=0
                or tuple(value.shape[2:])!=(self.sequence,self.head_dimension)
                or value.device!=self.device or value.dtype!=dtype):
            raise ValueError('interleaved rotary operand differs from its typed heads-major geometry')

    def _retire(self,value):
        if self._pending_retirements is not None:
            thread,pending=self._pending_retirements
            if threading.get_ident()!=thread:
                raise RuntimeError('a position completion root belongs to its invoking thread')
            pending.append(value)
            return value
        if self.device.type=='xla':
            from .segmented_resident_engine import _device_data_leaves
            value,=_device_data_leaves((value,),allow_materialized_aliases=True)
        return value

    def _permute(self,value,name):
        if self.device.type=='cpu':
            return value[...,self.order]
        from tt_finetune.kernels.tt_lang_dense_column_permutation import build_tt_lang_dense_column_permutation
        matrix=value.reshape(self.batch_size*value.shape[1]*self.sequence,self.head_dimension)
        owner=build_tt_lang_dense_column_permutation(rows=matrix.shape[0],columns=self.head_dimension,
            order=self.order,dtype=value.dtype)
        output=owner(matrix,self.destinations.buffer('interleaved_rope.'+name,matrix.shape,value.dtype))
        return self._retire(output).reshape_as(value)

    def _bf16_add(self,left,right,name):
        if self.device.type=='cpu':
            return left+right
        from tt_finetune.kernels.tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
        shape=left.shape
        left,right=left.reshape(-1,self.head_dimension),right.reshape(-1,self.head_dimension)
        owner=build_tt_lang_exact_residual_add(rows=left.shape[0],columns=self.head_dimension)
        return self._retire(owner(left,right,self.destinations.buffer('interleaved_rope.'+name,left.shape))).reshape(shape)

    @torch.no_grad()
    @_complete_position_call
    def forward(self,value,*,name):
        self._check(value,torch.bfloat16)
        promoted=value.to(torch.float32)
        # Actual rotate_every_two negates/gathers the BF16 projection BEFORE
        # multiplication by FP32 tables. CPU equivalence does not authorize
        # moving that negative operation into FP32 or replacing it by a multiply.
        rotated=self._permute(value,name+'.forward')
        rotated=torch.where(self.forward_negative,-rotated,rotated)
        prefix=promoted*self.cosine+rotated*self.sine
        # Concatenation promotes the untouched BF16 tail; don't compute it as
        # x*1+x*0, which is not a bit-preserving signed-zero boundary.
        return self._retire(torch.where(self.prefix,prefix,promoted))

    @torch.no_grad()
    @_complete_position_call
    def backward(self,gradient,*,name):
        self._check(gradient,torch.float32)
        cosine_branch=(gradient*self.cosine).to(torch.bfloat16)
        sine_branch=(gradient*self.sine).to(torch.bfloat16)
        rotated=self._permute(sine_branch,name+'.backward')
        rotated=torch.where(self.backward_negative,-rotated,rotated)
        # rotate_every_two's two disjoint SliceBackward paths zero-expand
        # and add. Preserve that boundary BEFORE the direct cosine branch.
        rotated=self._bf16_add(rotated,torch.zeros_like(rotated),name+'.pair_slices')
        prefix=self._bf16_add(cosine_branch,rotated,name+'.product_branches')
        result=torch.where(self.prefix,prefix,gradient.to(torch.bfloat16))
        # Explicit prefix/tail concat creates another disjoint-slice add,
        # including a full-width prefix when the original tail is empty.
        if self.split_prefix_tail:
            result=self._bf16_add(result,torch.zeros_like(result),name+'.prefix_slices')
        return self._retire(result)

    def provenance(self):
        return dict(contract='interleaved_bf16_input_fp32_tables_v1',
            input_dtype='torch.bfloat16',output_dtype='torch.float32',table_dtype='torch.float32',
            sequence=self.sequence,head_dimension=self.head_dimension,
            rotary_dimension=self.rotary_dimension,split_prefix_tail=self.split_prefix_tail,
            completion_contract='complete_position_roots_wait_true_v1',
            completion_counts={name:dict(value) for name,value in self._completion_counts.items()},
            CPU_and_existing_functional_debug_boundaries_unchanged=True,
            native_numerical_accepted=False,actual_consumer_observed=False)

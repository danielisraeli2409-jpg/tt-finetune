"""Explicit FP32 parallel/shared-affine block with distinct O adapter replay.

Actual role/geometry inputs only; model discovery/admission is separate. No
decoder autograd, CPU training fallback, altered SDK loss output, or change to
the existing accepted sequential/parallel replay profiles.
"""
import math

import torch

from .dense_promoted_lora_projection import PromotedLoRAProjection
from .dense_promoted_affine_block import gelu_forward, gelu_backward
from .dense_typed_parallel_math import (DenseTypedPartialSplitPosition,
    typed_affine_forward, typed_affine_adjoint_pieces)
from .dense_typed_logical_attention import DenseTypedLogicalAttention


TYPED_PARALLEL_BLOCK_CONTRACT = 'compiled_tt_typed_parallel_shared_affine_v1'


class DenseTypedParallelBlock:
    def __init__(self, projections, norm_weight, norm_bias, *, epsilon,
                 position, attention, boundary, contract, activation_source_replay=False):
        if (contract != TYPED_PARALLEL_BLOCK_CONTRACT or set(projections) != {'q','k','v','o','up','down'}
                or not all(isinstance(p, PromotedLoRAProjection) for p in projections.values())
                or not isinstance(position, DenseTypedPartialSplitPosition)
                or not isinstance(attention, DenseTypedLogicalAttention) or not callable(boundary)
                or type(activation_source_replay) is not bool
                or isinstance(epsilon, bool) or not math.isfinite(epsilon) or epsilon <= 0):
            raise ValueError('typed parallel block needs its explicit owners, shared affine and semantic contract')
        self.tokens, self.heads, self.dimension = attention.tokens, attention.heads, attention.dimension
        self.batch_size = attention.batch_size
        self.rows = self.batch_size*self.tokens
        self.hidden, self.device = self.heads*self.dimension, attention.device
        if (self.device.type != 'xla' or position.device != self.device
                or (position.batch_size,position.tokens,position.dimension) != (self.batch_size,self.tokens,self.dimension)
                or any(p.tokens != self.rows or p.device != self.device for p in projections.values())
                or any(p.inputs != self.hidden or p.outputs != self.hidden for role,p in projections.items()
                    if role in {'q','k','v','o'})
                or projections['up'].inputs != self.hidden or projections['down'].outputs != self.hidden
                or projections['up'].outputs != projections['down'].inputs
                or any(v.shape != (self.hidden,) or v.dtype != torch.bfloat16
                    or v.device != self.device or v.requires_grad for v in (norm_weight,norm_bias))):
            raise ValueError('typed parallel block changed actual MHA/MLP/shared-affine device geometry')
        self.projections = dict(projections)
        self.weight, self.bias = norm_weight, norm_bias
        self.epsilon, self.position, self.attention = epsilon, position, attention
        self.boundary, self.contract = boundary, contract
        self.activation_source_replay = activation_source_replay
        self.pending, self._failed = None, False
        self.forward_calls = self.backward_calls = 0

    def _retire(self, *values):
        return tuple(self.boundary(tuple(values)))

    def _projection(self, role, value, *, save_backward=True):
        return self.projections[role].forward(value.reshape(self.rows,-1),
            save_backward=save_backward).reshape(self.batch_size,self.tokens,-1)

    def _projection_backward(self, role, value, parameters, *, accumulated_input=None):
        accumulated = None if accumulated_input is None else accumulated_input.reshape(self.rows,-1)
        dx, da, db = self.projections[role].backward(value.reshape(self.rows,-1), accumulated_input=accumulated)
        parameters[role] = da, db
        return dx.reshape(self.batch_size,self.tokens,-1)

    def _check(self, value):
        if (value.shape != (self.batch_size,self.tokens,self.hidden)
                or value.dtype != torch.float32 or value.device != self.device):
            raise ValueError('typed parallel block requires its actual FP32 batch/token/hidden phase')

    @torch.no_grad()
    def forward(self, source, masks, *, save_backward=True, logical_attention=False):
        if type(save_backward) is not bool or type(logical_attention) is not bool or (logical_attention and not save_backward):
            raise ValueError('typed parallel forward needs explicit loss/checkpoint/replay ownership')
        self._check(source)
        if self._failed or self.pending is not None or any(p.pending is not None for p in self.projections.values()):
            raise RuntimeError('typed parallel block requires a healthy idle backward lifetime')
        if (set(masks) != {'attention_output','mlp_output'}
                or any(v.shape != source.shape or v.dtype != torch.float32 or v.device != self.device
                    or v.requires_grad for v in masks.values())):
            raise ValueError('typed parallel block requires both actual FP32 ordinal residual masks')
        try:
            normalized, norm = typed_affine_forward(source,self.weight,self.bias,self.epsilon)
            normalized, = self._retire(normalized)
            norm = norm.rebind(self.boundary)
            q,k,v = (self._projection(role,normalized,save_backward=save_backward).reshape(
                self.batch_size,self.tokens,self.heads,self.dimension).transpose(1,2)
                for role in ('q','k','v'))
            q,k,v = self._retire(self.position.forward(q),self.position.forward(k),v)
            head = self.attention.forward(q,k,v,save_backward=save_backward,logical_output=logical_attention)
            out = self._projection('o',head.reshape(self.batch_size,self.tokens,self.hidden),save_backward=save_backward)
            up = self._projection('up',normalized,save_backward=save_backward)
            source_only = self.activation_source_replay and logical_attention
            activated, gelu = gelu_forward(up,retain_tangent=not source_only)
            if source_only:
                activated, gelu_source = self._retire(activated,gelu[0])
                tangent = None
            else:
                activated, gelu_source, tangent = self._retire(activated,*gelu)
            down = self._projection('down',activated,save_backward=save_backward)
            output, = self._retire((out*masks['attention_output']+down*masks['mlp_output'])+source)
            # Only O's source/rank checkpoint consumes rematerialized P@V.
            # Do not clear pending state privately or rerun its frozen-base GEMM.
            if save_backward:
                if not logical_attention:
                    replay = self.attention.rematerialize_output(expected_checkpoint=self.attention.pending)
                    projection = self.projections['o']
                    projection.replay_backward_source(replay.reshape(self.rows,self.hidden), expected_checkpoint=projection.pending)
                self.pending = dict(norm=norm,gelu=(gelu_source,tangent),masks=dict(masks),
                    generations={role:p.generation for role,p in self.projections.items()})
            self.forward_calls += 1
            return output
        except Exception:
            self._failed = True
            raise

    @torch.no_grad()
    def backward(self, gradient):
        self._check(gradient)
        saved = self.pending
        if (self._failed or saved is None or any(p.pending is None or p.generation != saved['generations'][role]
                for role,p in self.projections.items())):
            raise RuntimeError('typed parallel backward requires its actual healthy saved projection generations')
        try:
            parameters, masks = {}, saved['masks']
            activation = self._projection_backward('down',gradient*masks['mlp_output'],parameters)
            up = gelu_backward(saved['gelu'],activation,
                checkpoint_boundary=self.boundary if self.activation_source_replay else None)
            normalized = self._projection_backward('up',up,parameters)
            head = self._projection_backward('o',gradient*masks['attention_output'],parameters)
            dq,dk,dv = self.attention.backward(head.reshape(self.batch_size,self.tokens,self.heads,self.dimension))
            dq,dk,dv = self._retire(self.position.backward(dq),self.position.backward(dk),dv)
            # Actual shared-normalization input arrivals: UP then V/K/Q,
            # preserving prior -> adapter-cast derivative -> base derivative.
            for role,value in (('v',dv),('k',dk),('q',dq)):
                normalized = self._projection_backward(role,
                    value.transpose(1,2).reshape(self.batch_size,self.tokens,self.hidden),parameters,accumulated_input=normalized)
            centered, mean = typed_affine_adjoint_pieces(saved['norm'],normalized)
            result, = self._retire((gradient+centered)+mean)
            self.pending = None
            self.backward_calls += 1
            return result, parameters
        except Exception:
            self._failed = True
            raise

    def provenance(self):
        return dict(contract=self.contract,actual_shape=[self.batch_size,self.tokens,self.hidden],query_heads=self.heads,
            head_dimension=self.dimension,source_phase='torch.float32',
            output_tree='(attention*ordinal_mask0+mlp*ordinal_mask1)+input',
            shared_norm_adjoint_arrivals=['up','v.adapter','v.base','k.adapter','k.base','q.adapter','q.base'],
            O_backward_source='logical typed P@V; separate generation-owned adapter source/rank replay',
            loss_forward='unchanged SDK attention output',decoder_autograd=False,CPU_training_fallback=False,
            forward_calls=self.forward_calls,backward_calls=self.backward_calls,
            pending_checkpoint=self.pending is not None,failed=self._failed,
            automatic_model_admission=False,whole_model_numerical_accepted=False)

"""Actual frozen-score projection bridge; construction is not acceptance.

CPU is an explicit staged-compiled-contract diagnostic, NOT CPU fused baddbmm
exactness and NEVER an XLA fallback. XLA uses only the separate native owner.
No rotary/identity tables, guessed head slopes or model-name decisions.
"""
import torch

from .dense_baddbmm_observation import DenseBaddbmmAttentionObservation
from .dense_eager_attention import DenseBoundedEagerAttention,DenseEagerAttentionPlan,dense_eager_block_tokens
from .dense_native_baddbmm_attention import DenseNativeFrozenBaddbmmAttention
from .dense_frozen_block_inputs import _words_sha256


class _CPUCompiledBaddbmmDiagnostic(DenseBoundedEagerAttention):
    _probabilities = DenseNativeFrozenBaddbmmAttention._probabilities
    _head_probabilities = DenseNativeFrozenBaddbmmAttention._head_probabilities
    _score_gradient = DenseNativeFrozenBaddbmmAttention._score_gradient

    def __init__(self,plan,observation,**dropout):
        super().__init__(plan,observation.arithmetic,mask_contract=observation.mask_contract,**dropout)
        self.observation,self.bias = observation,observation.bias
        self.stored_alpha = float(torch.tensor(observation.alpha,dtype=torch.bfloat16))
        self.native_qualified = False

    def _matmul(self,lhs,rhs,*,role,transpose_a=False,transpose_b=False):
        value = super()._matmul(lhs,rhs,role=role,transpose_a=transpose_a,transpose_b=transpose_b)
        return value*self.stored_alpha if role in ('dq','dk') else value


class DenseFrozenBaddbmmLayerAttention:
    def __init__(self,*,observation,tokens,device,destinations,dropout_controller=None,_physical_dimension=None,
            compiled_frontend=False):
        self.device = torch.device(device)
        if not isinstance(observation,DenseBaddbmmAttentionObservation):
            raise ValueError('frozen baddbmm layer requires its actual immutable tiled bucket observation')
        self.batch_size=observation.batch_size
        dimension = observation.head_dimension if _physical_dimension is None else _physical_dimension
        if (not isinstance(observation,DenseBaddbmmAttentionObservation)
                or observation.physical_tokens != tokens or tokens%32
                or dimension%32 and not compiled_frontend or observation.beta != 1
                or self.device.type not in ('cpu','xla') or destinations.device != self.device
                or type(self.batch_size) is not int or self.batch_size<=0
                or observation.bias.shape != (self.batch_size*observation.query_heads,1,tokens)
                or observation.bias.dtype != torch.bfloat16
                or _words_sha256(observation.bias) != observation.bias_sha256):
            raise ValueError('frozen baddbmm layer requires its actual immutable tiled bucket observation')
        self.observation,self.contract,self.destinations = observation,observation.arithmetic,destinations
        native_owner = DenseNativeFrozenBaddbmmAttention
        if compiled_frontend:
            from .dense_two_axis_frozen_score_attention import compiled_frozen_score_attention_owner_class
            native_owner = compiled_frozen_score_attention_owner_class()
        if self.batch_size!=1 and (self.device.type!='xla' or not compiled_frontend
                or not getattr(native_owner,'actual_batch_owned',False)):
            raise ValueError('frozen batch bridge requires its actual bounded XLA owner; no CPU/legacy fallback')
        tile_tokens = getattr(native_owner,'fixed_attention_tile_tokens',None)
        self.plan = DenseEagerAttentionPlan(tokens,observation.query_heads,observation.kv_heads,
            dimension,block_tokens=tile_tokens if tile_tokens is not None else dense_eager_block_tokens(tokens),
            window=observation.mask_contract.window,mask_fill=observation.mask_contract.mask_fill)
        dropout = {}
        if self.contract.probability_dropout is not None:
            from .dense_dropout import DenseDropoutController,DenseDropoutOwner
            if not isinstance(dropout_controller,DenseDropoutController):
                raise ValueError('frozen baddbmm probability dropout requires actual shared step authority')
            dropout = dict(dropout_owner=DenseDropoutOwner(self.contract.probability_dropout,
                device=device,destinations=destinations),dropout_controller=dropout_controller)
        if observation.compiled_frozen_product is not None and not compiled_frontend:
            raise ValueError('unrounded frozen product belongs only to the explicit compiled frontend')
        if compiled_frontend:
            if self.device.type!='xla' or _physical_dimension is not None or dropout:
                raise ValueError('compiled frontend must retain its separate logical XLA/no-dropout owner')
        self.owner = (native_owner(self.plan,observation,device=device,
            destinations=destinations,physical_dimension=_physical_dimension,**dropout) if self.device.type == 'xla' else
            _CPUCompiledBaddbmmDiagnostic(self.plan,observation,**dropout))

    @property
    def tensors(self):
        return (self.owner.bias,)

    def rebind(self,mapping):
        self.owner.bias = mapping[id(self.owner.bias)]

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        p = self.plan
        if (query.shape != (self.batch_size,p.tokens,p.query_heads,p.dimension)
                or key.shape != (self.batch_size,p.tokens,p.kv_heads,p.dimension)
                or value.shape != (self.batch_size,p.kv_heads,p.tokens,p.dimension)
                or scale != self.contract.score_scale
                or any(v.dtype != torch.bfloat16 or v.device != self.device for v in (query,key,value))):
            raise ValueError('frozen baddbmm inputs differ from their actual raw projection ABI')
        q,k,value = self.owner._retire(query.transpose(1,2),key.transpose(1,2),value)
        return self.owner.forward(context,q,k,value,training=getattr(context,'training',True))

    @torch.no_grad()
    def backward(self,context,gradient):
        gradient, = self.owner._retire(gradient)
        dq,dk,dv = self.owner.backward(context,gradient)
        return dq.transpose(1,2),dk.transpose(1,2),dv

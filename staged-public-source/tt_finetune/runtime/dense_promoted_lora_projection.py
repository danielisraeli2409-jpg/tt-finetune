"""Experimental explicit FP32-base/BF16-adapter projection; not public admission.

Generic matrix semantics, not checkpoint routing. Reuses existing native
LoRA-only owners. Legacy BF16 projections and all accepted contracts untouched.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

from .segmented_resident_engine import bind_symbolic_auxiliary_outputs


@dataclass(frozen=True)
class Checkpoint:
    source_bf16: torch.Tensor
    rank_bf16: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    generation: int
    replayed: bool = False


class PromotedLoRAProjection:
    def __init__(self, weight_in_out, bias, *, tokens, rank, scale,
                 destinations, forward_lora, backward_lora, boundary,trainable_bias=False,
                 linear_caller_shape=None):
        if (weight_in_out.ndim != 2 or weight_in_out.dtype != torch.bfloat16
                or weight_in_out.requires_grad or type(tokens) is not int or tokens <= 0 or tokens % 32
                or type(rank) is not int or rank <= 0
                or isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0):
            raise ValueError('promoted projection needs frozen BF16 matrix/tiled tokens/logical rank')
        self.inputs, self.outputs = weight_in_out.shape
        if any(n % 32 for n in weight_in_out.shape):
            raise ValueError('promoted projection needs tile-aligned feature dimensions')
        if bias is not None and (bias.shape != (self.outputs,) or bias.dtype != weight_in_out.dtype
                or bias.device != weight_in_out.device or bias.requires_grad):
            raise ValueError('promoted projection bias must be frozen and match its base matrix')
        self.weight, self.bias = weight_in_out, bias
        if type(trainable_bias)is not bool or (trainable_bias and bias is None):
            raise ValueError('promoted trainable bias requires its observed vector owner')
        self.trainable_bias=trainable_bias
        if linear_caller_shape is not None and (
                type(linear_caller_shape) is not tuple or len(linear_caller_shape)!=3
                or any(type(n) is not int or n<=0 for n in linear_caller_shape)
                or math.prod(linear_caller_shape[:-1])!=tokens or linear_caller_shape[-1]!=self.inputs
                or weight_in_out.device.type!='xla'):
            raise ValueError('promoted Linear needs its observed native physical B/S/width caller')
        self.linear_caller_shape=linear_caller_shape
        self.device, self.tokens, self.rank = weight_in_out.device, tokens, rank
        self.physical_rank, self.scale = (rank+31)//32*32, float(scale)
        self.destinations, self.forward_lora, self.backward_lora = destinations, forward_lora, backward_lora
        self.boundary, self.generation, self.pending = boundary, 0, None
        self.a = self.b = None
        self._failed = False
        self.replay_checkpoint_calls = 0

    def refresh(self, a, b,bias=None):
        if self._failed:
            raise RuntimeError('promoted projection has a failed replay lifetime')
        if self.pending is not None:
            raise RuntimeError('unconsumed projection checkpoint')
        if (a.shape != (self.rank,self.inputs) or b.shape != (self.outputs,self.rank)
                or a.dtype != torch.bfloat16 or b.dtype != a.dtype or a.device != self.device or b.device != self.device):
            raise ValueError('promoted projection requires actual BF16 logical adapter state')
        if self.trainable_bias:
            if (bias is None or bias.shape!=(self.outputs,)or bias.dtype!=a.dtype or bias.device!=a.device):
                raise ValueError('promoted projection requires its current BF16 bias vector')
            self.bias=bias
        elif bias is not None:raise ValueError('frozen promoted projection cannot accept mutable bias state')
        self.a, self.b, self.generation = a, b, self.generation+1

    @torch.no_grad()
    def forward(self, source, *, save_backward=True):
        if type(save_backward) is not bool:
            raise ValueError('promoted projection checkpoint ownership must be explicit Boolean')
        if self._failed:
            raise RuntimeError('promoted projection has a failed replay lifetime')
        if self.a is None or self.pending is not None:
            raise RuntimeError('promoted projection must have idle current adapter state')
        if source.shape != (self.tokens,self.inputs) or source.dtype != torch.float32 or source.device != self.device:
            raise ValueError('promoted projection requires explicit FP32 input geometry')
        adapter_source = source.to(torch.bfloat16)
        delta, rank = self.forward_lora(adapter_source, self.weight.T,
            F.pad(self.a,(0,0,0,self.physical_rank-self.rank)),
            F.pad(self.b,(0,self.physical_rank-self.rank)),
            self.destinations.buffer('delta',(self.tokens,self.outputs)),
            self.destinations.buffer('rank',(self.tokens,self.physical_rank)))
        bind_symbolic_auxiliary_outputs((delta, rank))
        if self.linear_caller_shape is not None:
            # Original Linear lowers BSH to mixed F32×BF16 dot, then casts the
            # BF16 bias to F32 at the separate add. Keep BF16 weight storage.
            base=F.linear(source.reshape(self.linear_caller_shape),self.weight.T,self.bias)
            if base.dtype!=torch.float32:
                raise ValueError('promoted Linear changed the original base projection boundary')
            output=(base+delta.reshape_as(base).float()).reshape(self.tokens,self.outputs)
        elif self.bias is None:
            base = source @ self.weight.float()
            output=base+delta.float()
        else:
            base = torch.addmm(self.bias.float(), source, self.weight.float())
            output=base+delta.float()
        output, adapter_source, rank = self.boundary((output,adapter_source,rank[:,:self.rank]))
        if save_backward:
            self.pending = Checkpoint(adapter_source,rank,self.a,self.b,self.generation)
        return output

    @torch.no_grad()
    def replay_backward_source(self, source, *, expected_checkpoint):
        """Rebuild ONLY the adapter source/rank for an explicit remat contract.

        The SDK loss output and current parameter generation stay unchanged.
        Separate replay DPS storage cannot overwrite a still-live loss rank or
        delta. No frozen-base GEMM is needed to reconstruct this checkpoint.
        Default callers never select this boundary.
        """
        saved = self.pending
        if (self._failed or saved is None or saved is not expected_checkpoint
                or saved.generation != self.generation or saved.replayed
                or saved.a is not self.a or saved.b is not self.b):
            raise RuntimeError('projection replay requires its exact unreplayed current checkpoint/generation')
        if (not isinstance(source, torch.Tensor) or source.shape != (self.tokens, self.inputs)
                or source.dtype != torch.float32 or source.device != self.device):
            raise ValueError('projection replay source needs its actual FP32 geometry/device')
        try:
            adapter_source = source.bfloat16()
            delta, rank = self.forward_lora(adapter_source, self.weight.T,
                F.pad(self.a, (0, 0, 0, self.physical_rank-self.rank)),
                F.pad(self.b, (0, self.physical_rank-self.rank)),
                self.destinations.buffer('replay_delta', (self.tokens, self.outputs)),
                self.destinations.buffer('replay_rank', (self.tokens, self.physical_rank)))
            bind_symbolic_auxiliary_outputs((delta, rank))
            adapter_source, rank = self.boundary((adapter_source, rank[:, :self.rank]))
            self.pending = Checkpoint(adapter_source, rank, self.a, self.b, self.generation, replayed=True)
            self.replay_checkpoint_calls += 1
        except Exception:
            # Native work may already have run. Never consume the old state or
            # accept a new generation after an incomplete checkpoint operation.
            self._failed = True
            raise

    @torch.no_grad()
    def backward(self, gradient, *, accumulated_input=None):
        if self._failed:
            raise RuntimeError('promoted projection has a failed replay lifetime')
        saved = self.pending
        if saved is None or saved.generation != self.generation:
            raise RuntimeError('promoted projection backward needs its actual saved generation')
        if gradient.shape != (self.tokens,self.outputs) or gradient.dtype != torch.float32 or gradient.device != self.device:
            raise ValueError('promoted projection requires its FP32 output adjoint')
        if accumulated_input is not None and (not isinstance(accumulated_input, torch.Tensor)
                or accumulated_input.shape != (self.tokens, self.inputs)
                or accumulated_input.dtype != torch.float32 or accumulated_input.device != self.device):
            raise ValueError('promoted projection accumulated input requires its actual FP32 input-adjoint ABI')
        dx_adapter, da, db = self.backward_lora(saved.source_bf16, gradient.bfloat16(),
            saved.rank_bf16, saved.a, saved.b,
            self.destinations.buffer('dx_adapter',(self.tokens,self.inputs)),
            self.destinations.buffer('da',saved.a.shape),self.destinations.buffer('db',saved.b.shape))
        bind_symbolic_auxiliary_outputs((dx_adapter,))
        # CastBackward from the BF16 adapter input arrives at the FP32 source
        # as FP32. It must not be summed with the base in BF16 storage.
        if self.linear_caller_shape is not None:
            original_gradient=gradient.reshape(*self.linear_caller_shape[:-1],self.outputs)
            dx_base=F.linear(original_gradient,self.weight)
            if dx_base.dtype!=torch.float32:
                raise ValueError('promoted Linear changed the original mixed input adjoint boundary')
            adapter=dx_adapter.reshape(self.linear_caller_shape).float()
            initial=adapter if accumulated_input is None else accumulated_input.reshape_as(adapter)+adapter
            dx=(initial+dx_base).reshape(self.tokens,self.inputs)
        elif accumulated_input is None:
            dx = dx_adapter.float() + gradient @ self.weight.float().T
        else:
            # Observed shared-input autograd arrival: prior consumer, adapter
            # cast derivative, THEN this frozen base derivative. Grouping this
            # branch first loses FP32 words even when every adapter is exact.
            dx = (accumulated_input + dx_adapter.float()) + gradient @ self.weight.float().T
        values=(dx,da,db)
        if self.trainable_bias:
            # Original addmm uses bias.float(); its FP32 sum casts back at
            # CastBackward. Do not reduce the BF16 adapter-output adjoint.
            values=(*values,gradient.sum(dim=[0],keepdim=True).view(self.outputs).bfloat16())
        values=self.boundary(values)
        self.pending = None
        return values


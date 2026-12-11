"""Bind the same frozen causal head to its explicit compiled affine adjoint."""
from dataclasses import dataclass, fields
import math

import torch

from .causal_lm import CausalLMDeviceEdges
from .dense_native_norm_causal_edges import DenseNativeNormDeviceEdges, _NativeFinalNormFunction
from .dense_compiled_affine_norm import DenseCompiledAffineNorm
from .dense_projection import DenseDestinations
from .dense_state import DenseNormState


@dataclass(frozen=True)
class DenseCompiledAffineDeviceEdges(DenseNativeNormDeviceEdges):
    def final_norm(self, hidden_states):
        shape = self.compiled_replay_binding.get('owner')
        shape = None if shape is None else shape.engine.chain.packed.shape
        if (shape is None or hidden_states.ndim != 3 or hidden_states.shape[:2] != (shape.batch_size,shape.sequence_length)
                or hidden_states.shape[-1] != self.final_norm_weight.numel()
                or hidden_states.dtype != torch.bfloat16 or hidden_states.device != self.lm_head_weight.device
                or not self.compiled_replay_binding):
            raise ValueError('compiled affine final norm requires its bound B1 BF16 replay')
        rows = math.prod(hidden_states.shape[:-1])
        if rows not in self.norm_owners:
            norm = DenseNormState('final', 'layer_norm', self.final_norm_weight,
                self.final_norm_bias, self.final_norm_epsilon)
            self.norm_owners[rows] = DenseCompiledAffineNorm(norm, rows=rows,
                device=hidden_states.device,
                destinations=DenseDestinations(hidden_states.device, namespace=(1 << 46)+rows),
                prefix='final_compiled_affine', adjoint_boundary='consumer',
                join_gradient_source_retirement=True)
        return _NativeFinalNormFunction.apply(hidden_states, self.norm_owners[rows],
            self.compiled_replay_binding['owner'])


def bind_compiled_affine_output(edges, replay):
    """Reuse every uploaded tensor; do not load/copy a second model or head."""
    from .dense_compiled_affine_replay import DenseCompiledAffineReplay
    from .dense_compiled_parallel_replay import DenseCompiledParallelReplay
    if (type(edges) is not CausalLMDeviceEdges or edges.final_norm_kind != 'layer_norm'
            or edges.final_norm_weight is None or edges.final_norm_bias is None
            or not isinstance(replay, (DenseCompiledAffineReplay, DenseCompiledParallelReplay))):
        raise ValueError('compiled affine causal edge needs its actual frozen affine head and typed replay')
    output_class = (DenseCompiledParallelDeviceEdges if isinstance(replay, DenseCompiledParallelReplay)
        else DenseCompiledAffineDeviceEdges)
    result = output_class(**{item.name:getattr(edges, item.name)
        for item in fields(CausalLMDeviceEdges)})
    result.bind_compiled_replay(replay)
    return result


@dataclass(frozen=True)
class DenseCompiledParallelDeviceEdges(DenseCompiledAffineDeviceEdges):
    """Parallel replay keeps the saved rounded final-norm adjoint boundary.

    Unlike the sequential affine/branch owners, no adjacent norm consumes an
    extra FP32 derivative. Retaining that extra output would change the graph
    being compared. Reuse the existing norm and head math, not a new oracle.
    """
    def final_norm(self, hidden_states):
        if not self.compiled_replay_binding:
            raise ValueError('compiled parallel final norm requires its bound B1 physical BF16 replay')
        shape = self.compiled_replay_binding['owner'].engine.chain.packed.shape
        rows = shape.batch_size * shape.sequence_length
        if (hidden_states.ndim != 3
                or hidden_states.shape[:2] != (shape.batch_size, shape.sequence_length)
                or hidden_states.shape[-1] != self.final_norm_weight.numel()
                or hidden_states.dtype != torch.bfloat16 or hidden_states.device != self.lm_head_weight.device
                or not self.compiled_replay_binding):
            raise ValueError('compiled parallel final norm requires its bound B1 physical BF16 replay')
        if rows not in self.norm_owners:
            norm = DenseNormState('final', 'layer_norm', self.final_norm_weight,
                self.final_norm_bias, self.final_norm_epsilon)
            self.norm_owners[rows] = DenseCompiledAffineNorm(norm, rows=rows,
                device=hidden_states.device, destinations=DenseDestinations(hidden_states.device, namespace=1 << 47),
                prefix='compiled_parallel_final', adjoint_boundary='consumer')
        return _NativeFinalNormFunction.apply(hidden_states, self.norm_owners[rows])

    def loss_and_top_gradient(self, *args, backward_hidden=None, compiled_backward_math=False,
                              deferred_backward_hidden=None, **kwargs):
        if (not self.compiled_replay_binding or not compiled_backward_math
                or (backward_hidden is None) == (deferred_backward_hidden is None)):
            raise ValueError('compiled parallel causal edge requires its paired backward hidden contract')
        owner = self.compiled_replay_binding['owner']
        if deferred_backward_hidden is None:
            owner.require_head_replay(backward_hidden)
        return CausalLMDeviceEdges.loss_and_top_gradient(self, *args,
            backward_hidden=backward_hidden, compiled_backward_math=compiled_backward_math,
            deferred_backward_hidden=deferred_backward_hidden, **kwargs)

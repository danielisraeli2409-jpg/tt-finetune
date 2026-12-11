"""Actual per-head RMS before module/chunk position; explicit device adjoint.

Uses existing word transports, actual typed RMS graph and qualified module
position component. No attention algorithm, whole-model admission or host
gradient replay on XLA. All saved norm state is exposed to lifetime rebinding.
"""
import torch

from .dense_module_chunk_position import DenseModuleChunkRowPosition
from .dense_module_qk_observation import ModuleQKAttentionObservation
from .dense_native_layer_norm import build_native_norm, validate_native_norm_state


class DenseModuleQKPosition:
    def __init__(self, *, role, observation, norm, cosine, sine, device, destinations, prefix):
        if not isinstance(observation, ModuleQKAttentionObservation) or role not in ('q', 'k'):
            raise ValueError('module QK position needs its actual typed consumer and norm role')
        layout = observation.fused_layout
        heads = layout.query_heads if role == 'q' else layout.kv_heads
        caller = observation.query_caller if role == 'q' else observation.key_caller
        path = observation.query_norm_path if role == 'q' else observation.key_norm_path
        if norm.path != path or norm.native_caller != caller or caller.hidden_width != layout.head_dimension:
            raise ValueError('module QK position differs from actual mapped per-head norm authority')
        validate_native_norm_state(norm, hidden_width=layout.head_dimension)
        self.observation, self.role, self.device = observation, role, torch.device(device)
        self.destinations, self.prefix = destinations, prefix
        from .dense_compiled_module_position import (
            CompiledModuleChunkPositionContract, DenseCompiledModuleChunkRowPosition)
        compiled = isinstance(observation.position, CompiledModuleChunkPositionContract)
        position_owner = DenseCompiledModuleChunkRowPosition if compiled else DenseModuleChunkRowPosition
        self.position = position_owner(heads=heads, tokens=observation.tokens,
            dimension=layout.head_dimension, device=device, destinations=destinations,
            cosine=cosine, sine=sine, contract=observation.position, prefix=prefix+'.position',
            batch_size=observation.batch_size)
        self.norm = build_native_norm(norm, rows=observation.batch_size*heads*observation.tokens, device=device,
            destinations=destinations, prefix=prefix+'.rms',
            # The original per-head adjoint remains a shaped caller result
            # before its fused-QKV transport. A matrix root here selects the
            # different TT tensor-power contract. Retire the recorded caller
            # first; do not change its arithmetic or default native norm path.
            **(dict(execution_contract='recorded_caller_checkpoints',adjoint_boundary='caller',
                    **(dict(caller_batch_size=observation.batch_size) if observation.batch_size!=1 else {}))
                if compiled else {}))
        self.pending = None

    @property
    def tensors(self):
        return (*self.position.tensors, *self.norm.boundary_tensors(),
                *(() if self.pending is None else self.pending.tensors))

    def rebind(self, mapping):
        self.position.rebind(mapping)
        self.norm.rebind_leaves(mapping)
        if self.pending is not None:
            self.pending = self.pending.rebind(lambda values: tuple(mapping[id(value)] for value in values))

    def pack(self, value, *, name):
        return self.position.pack(value, name=name)

    def unpack(self, value, *, name):
        return self.position.unpack(value, name=name)

    @torch.no_grad()
    def forward(self, projection, *, name, save_backward=True):
        if self.pending is not None:
            raise RuntimeError('module QK position requires an idle unchanged norm checkpoint')
        rows = self.position.pack(projection, name=name+'.norm_source')
        normalized, saved = self.norm.forward(rows)
        # Both transport legs preserve original BF16 words. Reuse the proven
        # position component ABI rather than moving normalization after rotary.
        token_major = self.position.unpack(normalized, name=name+'.normalized')
        result = self.position.forward(token_major, name=name+'.position')
        if save_backward:
            self.pending = saved
        return result

    @torch.no_grad()
    def forward_score_edges(self, projection, *, name, save_backward=True):
        """Actual compiled Query: unchanged norm checkpoint, two position edges."""
        from .dense_compiled_module_position import DenseCompiledModuleChunkRowPosition
        if self.role != 'q' or not isinstance(self.position, DenseCompiledModuleChunkRowPosition):
            raise ValueError('FP32 score edge requires the actual compiled Query position owner')
        if self.pending is not None:
            raise RuntimeError('module QK position requires an idle unchanged norm checkpoint')
        rows = self.position.pack(projection, name=name+'.norm_source')
        normalized, saved = self.norm.forward(rows)
        token_major = self.position.unpack(normalized, name=name+'.normalized')
        primal, score = self.position.forward_score_edges(token_major, name=name+'.position')
        if save_backward:
            self.pending = saved
        return primal, score

    @torch.no_grad()
    def backward(self, gradient, *, name):
        if self.pending is None:
            raise RuntimeError('module QK input adjoint requires its unchanged saved forward')
        if gradient.dtype==torch.float32:
            from .dense_compiled_module_position import DenseCompiledModuleChunkRowPosition
            if self.role!='q' or not isinstance(self.position,DenseCompiledModuleChunkRowPosition):
                raise ValueError('FP32 inverse-position adjoint requires the actual compiled Query owner')
            token_major=self.position.backward_fp32(gradient,name=name+'.position')
        else:
            token_major = self.position.backward(gradient, name=name+'.position')
        rows = self.position.pack(token_major, name=name+'.norm_gradient')
        derivative = self.norm.backward(self.pending, rows)
        self.pending = None
        return self.position.unpack(derivative, name=name+'.source_gradient')

    def provenance(self):
        return dict(contract='actual_per_head_rms_then_module_chunk_position_device_adjoint_v1',
            role=self.role, consumer=self.observation.provenance(), norm=self.norm.provenance(),
            ordering='head-row_word_pack -> actual_RMS -> word_unpack -> actual_module_position',
            backward_ordering='module_chunk_adjoint -> head-row_word_pack -> actual_RMS_adjoint -> word_unpack',
            all_pending_and_frozen_state_exposed=True, native_numerical_accepted=False,
            full_model_accepted=False, lifecycle_accepted=False)

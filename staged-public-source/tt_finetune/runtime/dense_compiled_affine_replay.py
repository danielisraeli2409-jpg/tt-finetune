"""Separate architecture-safe compiled-TT sequential affine/ordinary replay.

Explicit candidate, not public/default selection or family accuracy acceptance.
Uses the existing native projection, bounded eager attention and packed optimizer
owners. No decoder autograd, CPU reference, model-name routing or Qwen changes.
"""
import math

import torch
import torch.nn.functional as F

from .dense_activation import DenseActivationCheckpoint
from .dense_compiled_replay import DenseCompiledReplay


CONTRACT = 'architecture_safe_compiled_tt_affine_pre_norm_replay'


def bf16_literal(value):
    """Frozen emitted BF16 scalar, never an evolving host tensor read."""
    return float(torch.tensor(value, dtype=torch.bfloat16))


@torch.no_grad()
def compiled_gelu_forward(source):
    if source.ndim != 2 or source.dtype != torch.bfloat16:
        raise ValueError('compiled GELU needs its actual flat BF16 projection output')
    value = source.reshape(1, *source.shape)
    # The reference forward has a fused TTNN GELU. Its rematerialized backward
    # separately retains the actual BF16 tanh expression, NOT an FP32 GELU
    # derivative or a CPU-word-preserving staged replacement.
    tangent = torch.tanh(bf16_literal(math.sqrt(2./math.pi)) * (
        value + bf16_literal(.044715) * torch.pow(value, 3.)))
    output = F.gelu(value, approximate='none').reshape_as(source)
    return output, DenseActivationCheckpoint('compiled_tt_gelu_new', source, tangent.reshape_as(source))


@torch.no_grad()
def compiled_gelu_backward(saved, gradient):
    if (not isinstance(saved, DenseActivationCheckpoint) or saved.kind != 'compiled_tt_gelu_new'
            or saved.tanh is None or gradient.shape != saved.source.shape
            or gradient.dtype != torch.bfloat16 or gradient.device != saved.source.device
            or saved.tanh.shape != gradient.shape or saved.tanh.dtype != gradient.dtype
            or saved.tanh.device != gradient.device):
        raise ValueError('compiled GELU adjoint needs its actual BF16 rematerialized checkpoint')
    half_source = saved.source * .5
    tangent_gradient = gradient * half_source
    tangent_gradient = tangent_gradient * (1. - torch.pow(saved.tanh, 2.))
    direct_inner = tangent_gradient * bf16_literal(math.sqrt(2./math.pi))
    cubic_inner = direct_inner * bf16_literal(.044715)
    squared = torch.pow(saved.source.reshape(1, *saved.source.shape), 2.) * 3.
    cubic = cubic_inner * squared.reshape_as(gradient)
    direct = (gradient * (saved.tanh + 1.)) * .5
    return (direct_inner + cubic) + direct


class DenseCompiledAffineReplay(DenseCompiledReplay):
    norm_execution_contract = 'recorded_architecture_safe_affine'
    # DenseLayerChain owns the immediate all-root completion after forward.
    # Direct norm/layer calls and the shared parallel owner keep their seams.
    defer_forward_affine_source_retirement = True

    def __init__(self, engine):
        from .dense_ordinary_layer import DenseOrdinaryLayer
        from .dense_compiled_affine_norm import DenseCompiledAffineNorm
        from .dense_compiled_eager_attention import DenseCompiledEagerLayerAttention
        layers = engine.chain.layers
        if (engine.device.type != 'xla' or engine.global_edges is not None
                or engine.dropout_controller is not None or not layers
                or engine._pending_shape is not None or engine._pending_gradients is not None
                or engine.chain._failed or engine.chain._pending):
            raise ValueError('compiled affine replay needs a healthy idle no-dropout/no-global engine')
        for layer in layers:
            if (not isinstance(layer, DenseOrdinaryLayer) or layer.numerical_contract != CONTRACT
                    or layer.contract.parallel or layer.post_norm
                    or layer.contract.attention_norm == layer.contract.mlp_norm
                    or layer.gated_mlp is not None or layer.mlp_activation_contract is not None
                    or layer.descriptor.mlp_activation != 'gelu_new'
                    or not isinstance(layer.eager_attention, DenseCompiledEagerLayerAttention)
                    or layer.logical_head_attention is not None or layer.pending is not None
                    or set(layer.native_norms) != {'input', 'post'}
                    or any(not isinstance(norm, DenseCompiledAffineNorm)
                        or norm.adjoint_boundary != 'caller' for norm in layer.native_norms.values())):
                raise ValueError('compiled affine replay requires its sequential affine/ordinary/eager owners')
        self.engine = engine
        self.input_hidden = self.parameters = self.replay_hidden = self.float_top = None
        self.ready, self.replay_calls = False, 0
        self.adjacent_norm_handoffs, self.branch_arrivals = [], []
        for layer in layers:
            layer.compiled_replay_owner = self

    @torch.no_grad()
    def recompute_hidden(self, hidden):
        if (self.engine._pending_shape is None or self.ready or hidden is not self.input_hidden
                or self.engine.optimizer_state is not self.parameters
                or self.engine.chain._pending or self.engine.chain._failed):
            raise RuntimeError('compiled affine replay lost its input/optimizer generation')
        try:
            rows = self.engine.packed.trainable_pages.shape[0]
            result = self.engine.chain.forward_hidden(hidden.reshape(-1, hidden.shape[-1]),
                self.engine.optimizer_state[:rows], save_backward=True)
            self.ready, self.replay_calls = True, self.replay_calls + 1
            self.replay_hidden = result.reshape(self.engine._pending_shape)
            return self.replay_hidden
        except BaseException:
            self.engine.chain._failed = True
            self.engine._pending_shape, self.ready = None, False
            raise

    @torch.no_grad()
    def backward_layer(self, owner, gradient):
        saved = owner.pending
        if (saved is None or saved['generation'] != owner.generation
                or gradient.shape != (owner.tokens, owner.descriptor.hidden_size)
                or gradient.dtype != torch.bfloat16 or gradient.device != owner.device):
            raise RuntimeError('compiled affine backward lost its physical checkpoint')
        if owner is self.engine.chain.layers[-1]:
            handoff = self.float_top
            if handoff is None or handoff[1] is not self.engine.optimizer_state:
                raise RuntimeError('compiled affine final adjoint lost its optimizer generation')
            self.float_top = None
            self.adjacent_norm_handoffs.append(dict(final_norm_raw_dtype='torch.float32',
                residual_dtype='torch.bfloat16', final_raw_NOT_an_adjacent_norm_input=True))
        named = {}
        def projection(role, dy, accumulated=None):
            dx, values = owner.projections[role].backward(dy, accumulated=accumulated,
                adapter_gradient_first=True)
            if named.keys() & values.keys():
                raise RuntimeError('compiled affine replay produced duplicate adapter gradients')
            named.update(values)
            return dx
        product_gradient = projection('mlp_down', gradient)
        up_gradient = compiled_gelu_backward(saved['activation'], product_gradient)
        post_gradient = projection('mlp_up', up_gradient)
        mlp_dx = owner.native_norms[owner.contract.mlp_norm].backward(
            saved['norms'][owner.contract.mlp_norm], post_gradient)
        residual = owner._add(gradient, mlp_dx, 'original_affine.backward_residual')
        head_gradient = projection('o', residual)
        dq, dk, dv = saved['attention_owner'].backward(saved['attention'],
            head_gradient.reshape(getattr(owner,'batch_size',1),getattr(owner,'sequence_length',owner.tokens),
                owner.query_heads,owner.head_dimension).transpose(1, 2))
        joined = None
        for role, dy in (('v', dv.transpose(1, 2)), ('k', dk), ('q', dq)):
            joined = projection(role, dy.reshape(owner.tokens, -1), joined)
        attention_dx = owner.native_norms[owner.contract.attention_norm].backward(
            saved['norms'][owner.contract.attention_norm], joined)
        dx = owner._add(residual, attention_dx, 'original_affine.backward_input')
        owner.pending = None
        self.branch_arrivals.append(dict(layer=owner.layer.index,
            attention=('v.adapter', 'v.base', 'k.adapter', 'k.base', 'q.adapter', 'q.base'),
            residual_join_after_each_actual_norm_adjoint=True))
        return dx, named

    def provenance(self):
        report = super().provenance()
        report.update(norm_execution_contract=self.norm_execution_contract,
            forward_source_retirement='existing_layer_all_root_join',
            actual_block_semantic='sequential_pre_norm_affine_ordinary_eager',
            adjacent_final_to_branch_norm_FP32_adjoint=False,
            final_norm_BF16_residual_boundary_preserved=True,
            reference_family='existing_architecture_safe_compiled_TT', numerical_accepted=False)
        return report

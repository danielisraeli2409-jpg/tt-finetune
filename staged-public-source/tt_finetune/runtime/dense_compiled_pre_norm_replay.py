"""Explicit original compiled-TT replay for sequential non-affine pre-norm.

Reuse the existing compiled MHA/SiLU machinery, one native checkpoint set and
one packed optimizer. This represents an observed numerical contract, not a
model-name switch or automatic public numerical acceptance.
"""
import torch

from .dense_compiled_replay import DenseCompiledReplay


@torch.no_grad()
def backward_pre_norm_mlp(owner, gradient):
    """UP adapter/base, then GATE adapter/base, before the actual norm adjoint.

    No residual is injected inside the MLP: sequential pre-norm has its own
    shared residual node AFTER the norm derivative. Branch-postnorm's accepted
    residual injection remains a different operation and is not changed.
    """
    if (owner.pending is None or owner.pending[2] != owner.generation
            or owner.activation_contract is not None or owner.device.type != 'xla'):
        raise RuntimeError('compiled pre-norm MLP needs its unchanged native checkpoint')
    gate, up = owner.pending[:2]
    product_gradient, named = owner.projections['down'].backward(gradient, adapter_gradient_first=True)
    from tt_finetune.kernels.tt_lang_swiglu import build_tt_lang_swiglu_backward
    gate_parts, up_parts = [], []
    for start in range(0, owner.tokens, owner.rows_per_chunk):
        stop = min(start + owner.rows_per_chunk, owner.tokens)
        operation = build_tt_lang_swiglu_backward(tokens=stop-start,
            intermediate_features=owner.intermediate, math_approx_mode=False,
            preserve_fp32_unpack=True, exact_bf16_multiply=True)
        pair = operation(product_gradient[start:stop], gate[start:stop], up[start:stop],
            owner.destinations.buffer(f'activation_pair.{start}', (2*(stop-start), owner.intermediate)))
        gate_parts.append(pair[:stop-start]); up_parts.append(pair[stop-start:])
    gate_gradient, up_gradient = torch.cat(gate_parts), torch.cat(up_parts)
    dx, up_named = owner.projections['up'].backward(up_gradient, adapter_gradient_first=True)
    dx, gate_named = owner.projections['gate'].backward(gate_gradient, accumulated=dx,
        adapter_gradient_first=True)
    owner.pending = None
    return dx, {**named, **up_named, **gate_named}


class DenseCompiledPreNormReplay(DenseCompiledReplay):
    norm_execution_contract = 'recorded_compiled_nonaffine'

    def __init__(self, engine):
        from .dense_ordinary_layer import DenseOrdinaryLayer
        from .dense_compiled_attention import DenseCompiledAttention
        from .dense_compiled_nonaffine_norm import DenseCompiledNonAffineNorm
        layers = engine.chain.layers
        if (engine.device.type != 'xla' or engine.global_edges is not None
                or engine.dropout_controller is not None or not layers
                or engine._pending_shape is not None or engine._pending_gradients is not None
                or engine.chain._failed or engine.chain._pending):
            raise ValueError('compiled pre-norm replay requires a healthy idle no-dropout/no-global engine')
        for layer in layers:
            if (not isinstance(layer, DenseOrdinaryLayer)
                    or layer.numerical_contract != 'original_compiled_tt_pre_norm_replay'
                    or layer.contract.parallel or layer.post_norm
                    or layer.contract.attention_norm == layer.contract.mlp_norm
                    or not isinstance(layer.logical_head_attention, DenseCompiledAttention)
                    or layer.logical_head_attention.replay_position_contract != 'bf16_heads'
                    or layer.gated_mlp is None or layer.gated_mlp.activation_contract is not None
                    or layer.pending is not None or layer.gated_mlp.pending is not None
                    or set(layer.native_norms) != {'input', 'post'}
                    or any(not isinstance(norm, DenseCompiledNonAffineNorm)
                        or norm.adjoint_boundary != 'caller' for norm in layer.native_norms.values())):
                raise ValueError('compiled pre-norm replay requires actual sequential non-affine/MHA/SwiGLU owners')
        self.engine = engine
        self.input_hidden = self.parameters = self.replay_hidden = self.float_top = None
        self.ready = False
        self.replay_calls = 0
        self.adjacent_norm_handoffs, self.branch_arrivals = [], []
        for layer in layers:
            layer.compiled_replay_owner = self

    @torch.no_grad()
    def backward_layer(self, owner, gradient):
        saved = owner.pending
        if (saved is None or saved['generation'] != owner.generation
                or gradient.shape != (owner.tokens, owner.descriptor.hidden_size)
                or gradient.dtype != torch.bfloat16 or gradient.device != owner.device):
            raise RuntimeError('compiled pre-norm adjoint lost its physical checkpoint')
        if owner is self.engine.chain.layers[-1]:
            # Unlike branch-postnorm, there is NO adjacent norm consumer of the
            # raw final FP32 derivative. All residual/MLP consumers receive its
            # actual rounded BF16 root. Do not bypass that cast.
            handoff = self.float_top
            if (handoff is None or handoff[1] is not self.engine.optimizer_state
                    or handoff[0].shape != gradient.shape or handoff[0].dtype != torch.float32
                    or handoff[0].device != gradient.device):
                raise RuntimeError('compiled pre-norm final edge lost its optimizer generation')
            self.float_top = None
            self.adjacent_norm_handoffs.append(dict(step=len(self.adjacent_norm_handoffs)+1,
                final_norm_raw_dtype='torch.float32', residual_dtype='torch.bfloat16',
                final_raw_NOT_an_adjacent_norm_input=True, residual_uses_unchanged_public_BF16_top=True))
        post_gradient, named = backward_pre_norm_mlp(owner.gated_mlp, gradient)
        mlp_dx = owner.native_norms[owner.contract.mlp_norm].backward(
            saved['norms'][owner.contract.mlp_norm], post_gradient)
        residual = owner._add(gradient, mlp_dx, 'original_pre_norm.backward_residual')
        head_gradient, values = owner.projections['o'].backward(residual, adapter_gradient_first=True)
        named.update(values)
        d = owner.descriptor
        dq, dk, dv = owner.logical_head_attention.backward(saved['attention'],
            head_gradient.reshape(getattr(owner,'batch_size',1),getattr(owner,'sequence_length',owner.tokens),
                d.attention_heads,d.head_dimension).transpose(1, 2))
        joined = None
        for role, dy in (('v', dv.transpose(1, 2)), ('k', dk), ('q', dq)):
            joined, values = owner.projections[role].backward(dy.reshape(owner.tokens, -1),
                accumulated=joined, adapter_gradient_first=True)
            named.update(values)
        attention_dx = owner.native_norms[owner.contract.attention_norm].backward(
            saved['norms'][owner.contract.attention_norm], joined)
        dx = owner._add(residual, attention_dx, 'original_pre_norm.backward_input')
        owner.pending = None
        self.branch_arrivals.append(dict(layer=owner.layer.index,
            mlp=('up.adapter', 'up.base', 'gate.adapter', 'gate.base'),
            attention=('v.adapter', 'v.base', 'k.adapter', 'k.base', 'q.adapter', 'q.base'),
            residual_injected_before_projection_branches=False,
            residual_join_after_each_actual_norm_adjoint=True))
        return dx, named

    def provenance(self):
        report = super().provenance()
        report.update(norm_execution_contract=self.norm_execution_contract,
            actual_block_semantic='sequential_pre_norm', adjacent_final_to_branch_norm_FP32_adjoint=False,
            final_norm_BF16_residual_boundary_preserved=True, numerical_accepted=False)
        return report

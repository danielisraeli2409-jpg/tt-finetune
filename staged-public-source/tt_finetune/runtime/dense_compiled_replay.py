"""Original compiled-TT decoder rematerialization and precision-edge lifetime.

Explicit contract binding only, not default family acceptance. SDK forward owns
reported loss; a distinct native replay owns the sole backward checkpoint set.
Current typed branch-norm/MHA/SwiGLU owners are required. No CPU decoder,
generic autograd decoder, second optimizer, formula reassociation or Qwen switch.
"""
import torch

from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_replay


def projection_adjoint_arrivals(projections, arrivals, residual):
    """Original compiled branch arrival: residual, then adapter/base per role.

    Do not sum a branch independently and only then add the residual. Existing
    projection owners already expose this exact BF16 accumulation contract.
    """
    if residual is None:
        raise ValueError('original branch arrival requires an actual residual derivative')
    joined, named = residual, {}
    for role, gradient in arrivals:
        joined, values = projections[role].backward(gradient, accumulated=joined, adapter_gradient_first=True)
        if named.keys() & values.keys():
            raise ValueError('original branch arrival produced duplicate named gradients')
        named.update(values)
    return joined, named

@torch.no_grad()
def forward_replay_mlp(owner, hidden, *, save_backward=True):
    if owner.pending is not None or owner.generation == 0 or owner.activation_contract is not None or not save_backward:
        raise RuntimeError('original sigmoid replay requires healthy actual SwiGLU backward checkpoint ownership')
    gate = owner.projections['gate'].forward(hidden, save_backward=True)
    up = owner.projections['up'].forward(hidden, save_backward=True)
    if not hasattr(owner, '_original_product_owner'):
        owner._original_product_owner = build_compiled_replay(kind='swiglu', shape=tuple(gate.shape))
    product = owner._original_product_owner(gate, up,
        owner.destinations.buffer('original_replay.product', tuple(gate.shape)))
    result = owner.projections['down'].forward(product, save_backward=True)
    owner.pending = (gate, up, owner.generation)
    return result

@torch.no_grad()
def backward_residual_mlp(owner, gradient, *, residual=None):
    if residual is None:
        raise ValueError('compiled MLP requires its actual residual derivative')
    if (owner.pending is None or owner.pending[2] != owner.generation
            or owner.activation_contract is not None or owner.device.type != 'xla'):
        raise RuntimeError('original branch arrival needs the unchanged native SwiGLU checkpoint')
    gate, up = owner.pending[:2]
    product_gradient, down_gradients = owner.projections['down'].backward(gradient)
    # This existing accepted derivative already matches %1994--%2002 of
    # the original compiled graph. Do NOT replace/reassociate SiLU math.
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
    dx, named = projection_adjoint_arrivals(owner.projections,
        (('up', up_gradient), ('gate', gate_gradient)), residual)
    owner.pending = None
    return dx, {**down_gradients, **named}


class DenseCompiledReplay:
    norm_execution_contract = 'recorded_caller_checkpoints'

    def __init__(self, engine):
        from .dense_branch_norm_layer import DenseBranchNormLayer
        from .dense_compiled_attention import DenseCompiledAttention
        from .dense_literal_norm import DenseLiteralNorm
        from .dense_rms_norm_caller import DenseRMSNormCaller
        layers = engine.chain.layers
        if (engine.device.type != 'xla' or engine.global_edges is not None
                or engine.dropout_controller is not None or not layers
                or engine._pending_shape is not None or engine._pending_gradients is not None
                or engine.chain._failed or engine.chain._pending):
            raise ValueError('compiled replay requires a healthy native no-dropout/no-global idle engine')
        for layer in layers:
            if (not isinstance(layer, DenseBranchNormLayer)
                    or not isinstance(layer.logical_head_attention, DenseCompiledAttention)
                    or layer.gated_mlp.activation_contract is not None
                    or layer.pending is not None or layer.gated_mlp.pending is not None
                    or set(layer.native_norms) != {'input', 'post', 'q', 'k'}
                    or any(not isinstance(norm, DenseLiteralNorm)
                        or not isinstance(norm.caller, DenseRMSNormCaller)
                        or norm.adjoint_boundary != 'caller'
                        for norm in layer.native_norms.values())):
                raise ValueError('compiled replay requires actual branch/RMS/MHA/SwiGLU contract owners')
        self.engine = engine
        self.input_hidden = self.parameters = self.replay_hidden = self.float_top = None
        self.ready = False
        self.replay_calls = 0
        self.adjacent_norm_handoffs, self.branch_arrivals = [], []
        for layer in layers:
            layer.compiled_replay_owner = self

    def require_head_replay(self, hidden):
        if (not self.ready or hidden is not self.replay_hidden or self.float_top is not None
                or self.engine.optimizer_state is not self.parameters
                or not self.engine.chain._pending or self.engine.chain._failed):
            raise RuntimeError('causal head requires its unchanged pending replay/optimizer generation')

    def accept_final_norm_adjoint(self, raw):
        self.require_head_replay(self.replay_hidden)
        if (raw.shape != (getattr(self.engine.chain.packed.shape,'batch_size',1) * self.engine.chain.packed.shape.sequence_length, self.engine.packed.shape.hidden_features)
                or raw.dtype != torch.float32 or raw.device != self.engine.device):
            raise ValueError('adjacent final norm requires its actual FP32 edge')
        self.float_top = (raw, self.engine.optimizer_state)

    def require_final_norm_adjoint(self):
        if self.float_top is None or self.float_top[1] is not self.engine.optimizer_state:
            raise RuntimeError('causal head lost its unconsumed FP32 adjacent-norm edge')

    @torch.no_grad()
    def forward_hidden(self, hidden):
        if (self.engine._pending_shape is not None or self.engine._pending_gradients is not None
                or self.float_top is not None
                or self.engine.chain._failed or self.engine.chain._pending):
            raise RuntimeError('original replay forward requires a healthy idle generation')
        shape = tuple(hidden.shape)
        physical = self.engine.chain.packed.shape
        batch_size = getattr(physical,'batch_size',1)
        expected = (batch_size * physical.sequence_length, self.engine.packed.shape.hidden_features)
        batched = (batch_size, physical.sequence_length, expected[-1])
        if hidden.device != self.engine.device or hidden.dtype != self.engine.optimizer_state.dtype or shape not in (expected, batched):
            raise ValueError('original replay hidden changed physical ABI')
        rows = self.engine.packed.trainable_pages.shape[0]
        result = self.engine.chain.forward_hidden(hidden.reshape(expected), self.engine.optimizer_state[:rows], save_backward=False)
        # SDK forward remains caller-owned for reported loss. No pending
        # layer checkpoint is overwritten: replay creates the ONLY backward set.
        self.engine._pending_shape = shape
        self.input_hidden = hidden
        self.parameters = self.engine.optimizer_state
        self.ready = False
        return result.reshape(shape)

    @torch.no_grad()
    def recompute_hidden(self, hidden):
        if (self.engine._pending_shape is None or self.ready
                or hidden is not self.input_hidden
                or self.engine.optimizer_state is not self.parameters
                or self.engine.chain._pending or self.engine.chain._failed):
            raise RuntimeError('original replay needs the unchanged initial input/current optimizer generation')
        layers = self.engine.chain.layers
        try:
            for layer in layers:
                layer.logical_head_attention._original_replay_phase = True
                layer.gated_mlp._original_replay_phase = True
            rows = self.engine.packed.trainable_pages.shape[0]
            result = self.engine.chain.forward_hidden(hidden.reshape(-1, hidden.shape[-1]),
                self.engine.optimizer_state[:rows], save_backward=True)
            self.ready = True
            self.replay_calls += 1
            self.replay_hidden = result.reshape(self.engine._pending_shape)
            return self.replay_hidden
        except BaseException:
            self.engine.chain._failed = True
            self.engine._pending_shape = None
            self.ready = False
            raise
        finally:
            for layer in layers:
                layer.logical_head_attention._original_replay_phase = False
                layer.gated_mlp._original_replay_phase = False

    @torch.no_grad()
    def backward_layer(self, owner, gradient):
        saved = owner.pending
        if (saved is None or saved['generation'] != owner.generation
                or gradient.shape != (owner.tokens, owner.descriptor.hidden_size)
                or gradient.dtype != torch.bfloat16 or gradient.device != owner.device):
            raise RuntimeError('original branch adjoint requires its unchanged physical checkpoint')
        def norm(slot, value):
            return owner.native_norms[slot].backward(saved['norms'][slot], value)
        engine = self.engine
        carried = owner is engine.chain.layers[-1]
        if carried:
            handoff = self.float_top
            if (handoff is None or handoff[1] is not engine.optimizer_state
                    or handoff[0].shape != gradient.shape or handoff[0].dtype != torch.float32
                    or handoff[0].device != gradient.device):
                raise RuntimeError('adjacent norm handoff lost its original optimizer generation')
            post = owner.native_norms[owner.contract.mlp_output_norm]
            post_gradient, _ = post.backward_edges(
                saved['norms'][owner.contract.mlp_output_norm], handoff[0])
            self.float_top = None
            self.adjacent_norm_handoffs.append(dict(step=len(self.adjacent_norm_handoffs)+1,
                adjacent_norm_input_dtype='torch.float32', residual_dtype=str(gradient.dtype),
                residual_uses_unchanged_public_BF16_top=True,
                extra_device_outputs_or_fences=False))
        else:
            post_gradient = norm(owner.contract.mlp_output_norm, gradient)
        joined, named = owner.gated_mlp.backward(post_gradient, residual=gradient)
        head_gradient, values = owner.projections['o'].backward(norm(owner.contract.attention_output_norm, joined))
        named.update(values)
        d = owner.descriptor
        dq, dk, dv = owner.logical_head_attention.backward(saved['attention'],
            head_gradient.reshape(getattr(owner,'batch_size',1),
                getattr(owner,'sequence_length',owner.tokens),d.attention_heads,d.head_dimension).transpose(1,2))
        dq, dk = norm('q', dq.reshape(owner.tokens, -1)), norm('k', dk.reshape(owner.tokens, -1))
        dx, values = projection_adjoint_arrivals(owner.projections,
            (('v', dv.transpose(1, 2).reshape(owner.tokens, -1)), ('k', dk), ('q', dq)), joined)
        named.update(values)
        owner.pending = None
        self.branch_arrivals.append(dict(layer=owner.layer.index if hasattr(owner.layer, 'index') else 'UNKNOWN',
            mlp=('up.adapter', 'up.base', 'gate.adapter', 'gate.base'),
            attention=('v.adapter', 'v.base', 'k.adapter', 'k.base', 'q.adapter', 'q.base'),
            residual_injected_before_projection_branches=True))
        return dx, named

    def provenance(self):
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,
            replay_calls=self.replay_calls, one_optimizer_authority=True,
            original_SDK_forward_preserved_for_loss=True,
            actual_typed_norm_checkpoint_on_replay=True,
            original_residual_projection_arrival_order=True,
            adjacent_final_to_branch_norm_FP32_adjoint=True,
            branch_backward_calls=self.branch_arrivals,
            adjacent_norm_handoffs=self.adjacent_norm_handoffs,
            remaining_unconsumed_float_handoff=self.float_top is not None,
            default_public_selected=False, numerical_accepted=False,
            full_lifecycle_accepted=False, whole_family_accepted=False)


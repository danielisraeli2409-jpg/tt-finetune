"""Explicit original compiled-TT causal MHA forward/adjoint owner.

SDK loss-forward and original backward rematerialization are distinct contracts.
BF16 residual edges must not consume the raw FP32 adjacent-norm derivative.
The default remains B1/S128/D128 aligned MHA. An explicit compiled split-root
loss-forward contract additionally represents aligned D64 construction and
tiled sequences whose complete head fits the worker grid; construction is not
whole-model or long-sequence qualification. GQA and padded heads are NOT
qualified by this owner. Selection is by observed
semantics/geometry, never checkpoint names. Default logical/Qwen owners remain.
"""
from pathlib import Path
import hashlib
import math
import struct

import torch
import torch.nn.functional as F

from .dense_head_attention import DenseLogicalHeadAttention
from tt_finetune.kernels.tt_lang_attention_resident_backward import build_tt_lang_attention_resident_backward
from tt_finetune.kernels.tt_lang_compiled_dense import build_compiled_probability, build_compiled_replay


def _position_contract_provenance(rope):
    """Serialize typed position identity without touching its execution owner."""
    contract = getattr(rope, 'contract', 'legacy_full_width_partial_rope')
    report = getattr(contract, 'provenance', None)
    return report() if callable(report) else contract


def compiled_mha_head_waves(*, heads, tokens):
    """Whole independent heads only; never split a head's reduction/sequence."""
    from tt_finetune.kernels.tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID
    if type(heads) is not int or heads <= 0 or type(tokens) is not int or tokens <= 0 or tokens % 32:
        raise ValueError('compiled MHA head scheduling needs positive aligned geometry')
    max_heads = math.prod(BLACKHOLE_P150A_GRID) // (tokens // 32)
    if max_heads < 1:
        raise ValueError('one complete compiled MHA head exceeds the worker grid')
    return tuple((begin, min(heads, begin + max_heads)) for begin in range(0, heads, max_heads))


def compiled_split_root_sequence_matches(tokens):
    """Represent complete-head scheduling only, not capacity or exactness.

    No query-row/reduction splitting is introduced to make a head fit. The
    default SDK-causal contract has its separate, unchanged S128 guard.
    """
    if type(tokens) is not int or tokens <= 0 or tokens % 32:
        return False
    from tt_finetune.kernels.tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID
    return tokens // 32 <= math.prod(BLACKHOLE_P150A_GRID)


class _CompiledMHAHeadWaveBackward:
    """Existing core per whole head range plus lossless dQ/dK/dV word joins.

    MHA has no cross-head K/V reduction. Each program retains ALL sequence rows
    and its unchanged per-head C++ arithmetic/NoC reduction order. Distinct DPS
    buffers own every wave; no intermediate arithmetic moves to the host.
    """
    def __init__(self, *, heads, tokens, dimension, destinations, prefix, waves, cores):
        self.heads, self.tokens, self.dimension = heads, tokens, dimension
        self.destinations, self.prefix, self.head_waves, self.cores = destinations, prefix, waves, cores
        self.output_tile_shape = (3 * heads * tokens, dimension)
        assert len(waves) == len(cores) > 1
        indices = cores[0].original_register_indices
        if any(core.original_register_indices != indices for core in cores):
            raise ValueError('compiled MHA waves lost the common precision contract')
        self.original_register_indices = indices

    @torch.no_grad()
    def __call__(self, probability, gradient, query, key, value, destination):
        rows = self.heads * self.tokens
        operands = (probability, gradient, query, key, value)
        if (tuple(destination.shape) != self.output_tile_shape or destination.dtype != torch.float32
                or probability.shape != (rows, self.tokens)
                or any(v.shape != (rows, self.dimension) for v in operands[1:])
                or any(v.dtype != torch.float32 or v.device != destination.device for v in operands)):
            raise ValueError('compiled MHA wave operands changed the actual FP32 packed ABI')
        outputs = [[], [], []]
        for (begin, end), core in zip(self.head_waves, self.cores, strict=True):
            first, last = begin * self.tokens, end * self.tokens
            target = self.destinations.buffer(self.prefix + f'.heads{begin}to{end}',
                core.output_tile_shape, torch.float32)
            packed = core(*(v[first:last] for v in operands), target)
            for category, part in zip(outputs, packed.split(last - first, dim=0), strict=True):
                category.append(part)
        # Joining complete heads/categories is word transport, not a reduction
        # or a new FP32/BF16 boundary. The caller's full destination is not
        # written; returned words are owned by the distinct wave destinations.
        return torch.cat([torch.cat(parts, dim=0) for parts in outputs], dim=0)


def build_compiled_mha_backward(*, heads, tokens, dimension, destinations, prefix, root_scale=None):
    """Preserve the exact original single-program object whenever it fits."""
    waves = compiled_mha_head_waves(heads=heads, tokens=tokens)
    if root_scale is not None and not compiled_mha_resident_l1_fits(tokens=tokens,dimension=dimension):
        from .dense_batched_mha_adjoint import BatchedFP32MHAAdjoint
        return BatchedFP32MHAAdjoint(heads=heads,tokens=tokens,dimension=dimension,
            root_scale=root_scale,destinations=destinations,prefix=prefix+'.batched')
    options = dict(sequence_length=tokens, head_dim=dimension, scale=1., dtype_name='float32',
                   compiled_tt_fp32_contract=True)
    if root_scale is not None:
        options['prescaled_qk_root_scale'] = root_scale
    if len(waves) == 1:
        return build_tt_lang_attention_resident_backward(query_heads=heads, kv_heads=heads, **options)
    cores = tuple(build_tt_lang_attention_resident_backward(query_heads=end-begin, kv_heads=end-begin,
        **options) for begin, end in waves)
    return _CompiledMHAHeadWaveBackward(heads=heads, tokens=tokens, dimension=dimension,
        destinations=destinations, prefix=prefix, waves=waves, cores=cores)


def compiled_mha_resident_l1_fits(*,tokens,dimension):
    """Use the unchanged resident planner, never a raised L1 budget.

    Per-core MHA storage is independent of the number of whole-head waves.
    Only a real L1 rejection selects the distinct prescaled FP32 composition;
    malformed geometry/errors do not turn into execution-time fallback.
    """
    if type(tokens) is not int or type(dimension) is not int or min(tokens,dimension)<=0:
        raise ValueError('compiled MHA L1 planning needs actual positive integer geometry')
    from tt_finetune.kernels.attention_block_planner import plan_attention_block
    try:
        plan_attention_block(batch_size=1,sequence_length=tokens,query_heads=1,kv_heads=1,
            head_dim=dimension,resident_exact_bf16=False)
    except ValueError as error:
        if str(error).startswith('attention worker L1 budget exceeded:'):
            return False
        raise
    return True


def compiled_sdpa_loss_scale(scale, *, contract='sdk_causal'):
    """Preserve the selected loss-forward scalar, not an algebraic rewrite.

    The original compiled SDPA lowering can fuse two FP32 sqrt(scale)
    multiplies. Their rounded product is not necessarily f32(scale), even for
    a power-of-two scale. Existing SDK-causal callers retain their old scalar.
    This is an explicit compiler contract, not a checkpoint/head-name heuristic.
    The separately owned adjoint still consumes each original FP32 root scale.
    """
    if contract not in ('sdk_causal', 'compiled_tt_split_root_scale'):
        raise ValueError('unrepresented compiled attention loss-forward contract')
    if (isinstance(scale, bool) or not isinstance(scale, (int, float))
            or not math.isfinite(scale) or scale <= 0):
        raise ValueError('compiled attention loss scale must be finite and positive')
    if contract == 'sdk_causal':
        return float(scale)
    def f32(value):
        return struct.unpack('<f', struct.pack('<f', value))[0]
    try:
        root = f32(math.sqrt(scale))
        result = f32(root * root)
    except (OverflowError, struct.error) as error:
        raise ValueError('compiled split-root loss scale must fit positive FP32') from error
    if not math.isfinite(result) or result <= 0:
        raise ValueError('compiled split-root loss scale must fit positive FP32')
    return result


def compiled_attention_geometry_matches(query_geometry, kv_geometry, *, tokens,
                                        scale, loss_forward_contract='sdk_causal'):
    """Construction guard only; no model numerical/capacity acceptance."""
    compiled_sdpa_loss_scale(scale, contract=loss_forward_contract)
    dimensions = (128,) if loss_forward_contract == 'sdk_causal' else (64, 128)
    qg, kg = query_geometry, kv_geometry
    sequence_matches = (type(tokens) is int and tokens == 128
        if loss_forward_contract == 'sdk_causal' else compiled_split_root_sequence_matches(tokens))
    return (sequence_matches and qg.heads == kg.heads
        and qg.logical_dimension == kg.logical_dimension
        and qg.logical_dimension == qg.physical_dimension == kg.physical_dimension
        and qg.logical_dimension in dimensions and scale == qg.attention_scale)


def split_position_forward_unrounded(value, cosine, sine, *, token_major=False):
    """Actual original compiled adjoint keeps this sum F32, despite HF's cast.

    Q is heads-major; original compiled K rotates in token-major layout before
    its final permutation. Preserve BF16 neg/cat and the separate F32 products.
    This is NOT a replacement for the original SDK-forward BF16 position.
    """
    if (value.dtype != torch.bfloat16 or cosine.dtype != torch.float32
            or sine.dtype != torch.float32 or cosine.shape != sine.shape
            or value.ndim != 4 or cosine.ndim != 3
            or value.shape[0] <= 0 or cosine.shape[0] != 1
            or value.shape[2] != cosine.shape[1] or value.shape[3] != cosine.shape[2]
            or value.shape[-1] % 2 or type(token_major) is not bool
            or value.device != cosine.device or value.device != sine.device):
        raise ValueError('unrounded split position needs its actual BF16 heads/F32 tables')
    current = value.transpose(1, 2) if token_major else value
    dimension = 2 if token_major else 1
    half = current.shape[-1] // 2
    rotated = torch.cat((-current[..., half:], current[..., :half]), dim=-1)
    result = current.float() * cosine.unsqueeze(dimension) + rotated.float() * sine.unsqueeze(dimension)
    return result.transpose(1, 2) if token_major else result


def split_position_backward_unrounded(gradient, cosine, sine, *, token_major=False):
    """Round table products, NOT their F32 upstream derivative, to BF16.

    Retain SliceBackward's zero-expanded branch addition before the direct
    branch join. In particular, signed zeros are not algebraically simplified.
    """
    if (gradient.dtype != torch.float32 or gradient.ndim != 4
            or cosine.dtype != torch.float32 or sine.dtype != torch.float32
            or cosine.ndim != 3 or cosine.shape != sine.shape
            or gradient.shape[0] <= 0 or cosine.shape[0] != 1
            or gradient.shape[2:] != cosine.shape[1:] or gradient.shape[-1] % 2
            or gradient.device != cosine.device or gradient.device != sine.device
            or type(token_major) is not bool):
        raise ValueError('original unrounded position adjoint requires F32 derivative')
    current = gradient.transpose(1, 2) if token_major else gradient
    dimension = 2 if token_major else 1
    half = current.shape[-1] // 2
    sine_term = (current * sine.unsqueeze(dimension)).bfloat16()
    rotated = F.pad(sine_term[..., half:], (0, half)) + F.pad(-sine_term[..., :half], (half, 0))
    direct = (current * cosine.unsqueeze(dimension)).bfloat16()
    result = direct + rotated
    return result.transpose(1, 2) if token_major else result


def split_position_replay_forward(value, cosine, sine, *, contract, key=False):
    """Preserve the selected compiled reference's position cast AND layout.

    Sequential pre-norm retains BF16 Q/K before SDPA's FP32 widening. The
    branch-postnorm reference instead retains unrounded Q/head and K/token
    intermediates. Neither spelling is a universal model-family reference.
    """
    if contract not in ('bf16_heads', 'fp32_q_heads_k_tokens') or type(key) is not bool:
        raise ValueError('unrepresented compiled position replay contract')
    result = split_position_forward_unrounded(value, cosine, sine,
        token_major=key and contract == 'fp32_q_heads_k_tokens')
    return result.bfloat16().float() if contract == 'bf16_heads' else result


def split_position_replay_backward(gradient, cosine, sine, *, contract, key=False):
    if contract not in ('bf16_heads', 'fp32_q_heads_k_tokens') or type(key) is not bool:
        raise ValueError('unrepresented compiled position replay contract')
    # CastBackward at the actual rounded position output precedes either
    # table product. Do not substitute rounding only the products downstream.
    if contract == 'bf16_heads':
        gradient = gradient.bfloat16().float()
    return split_position_backward_unrounded(gradient, cosine, sine,
        token_major=key and contract == 'fp32_q_heads_k_tokens')


class DenseCompiledAttention(DenseLogicalHeadAttention):
    @staticmethod
    def _geometry_matches(query_geometry, kv_geometry, **kwargs):
        # Keep this owner's aligned guard unchanged. Distinct physical head
        # contracts reuse the arithmetic through an explicitly typed subclass.
        return compiled_attention_geometry_matches(query_geometry, kv_geometry, **kwargs)

    def __init__(self, *, replay_position_contract='fp32_q_heads_k_tokens',
                 loss_forward_contract='sdk_causal', **kwargs):
        if replay_position_contract not in ('bf16_heads', 'fp32_q_heads_k_tokens'):
            raise ValueError('unrepresented compiled position replay contract')
        if loss_forward_contract not in ('sdk_causal', 'compiled_tt_split_root_scale'):
            raise ValueError('unrepresented compiled attention loss-forward contract')
        self.replay_position_contract = replay_position_contract
        self.loss_forward_contract = loss_forward_contract
        super().__init__(**kwargs)
        qg, kg = self.query_geometry, self.kv_geometry
        contract = kwargs.get('execution_contract')
        if (self.device.type != 'xla' or contract is None or contract.algorithm != 'sdpa'
                or not self._geometry_matches(qg, kg, tokens=self.tokens,
                    scale=self.scale, loss_forward_contract=loss_forward_contract)):
            raise ValueError('compiled TT owner needs observed aligned causal MHA and its explicit sequence/D64/D128 contract')
        contract.requires_streamed_sdpa()
        self.loss_forward_scale = compiled_sdpa_loss_scale(self.scale, contract=loss_forward_contract)
        self.root_scale = math.sqrt(self.scale)
        self.descriptor_changes = []
        self.probability_owner = build_compiled_probability(heads=qg.heads,
            tokens=self.tokens, head_dimension=qg.physical_dimension)
        core = build_compiled_mha_backward(heads=qg.heads, tokens=self.tokens,
            dimension=qg.physical_dimension, destinations=self.destinations,
            prefix='original_contract.adjoint_wave', root_scale=self.root_scale)
        self.backward_owner = core
        allowed = torch.arange(self.tokens)[:, None] >= torch.arange(self.tokens)[None, :]
        mask = torch.where(allowed, torch.tensor(0., dtype=torch.float32),
            torch.tensor(float('-inf'), dtype=torch.float32)).reshape(1, 1, self.tokens, self.tokens)
        self.causal_mask = mask.to(self.device)
        self.forward_calls = self.backward_calls = 0

    @property
    def tensors(self):
        return (*super().tensors, self.causal_mask)

    def rebind(self, mapping):
        super().rebind(mapping)
        self.causal_mask = mapping[id(self.causal_mask)]

    @torch.no_grad()
    def forward(self, context, query, key, value, scale):
        if getattr(self, '_original_replay_phase', False):
            return self.forward_replay(context, query, key, value, scale)
        qg, kg = self.query_geometry, self.kv_geometry
        if (query.shape != (1, self.tokens, qg.heads, qg.logical_dimension)
                or key.shape != (1, self.tokens, kg.heads, kg.logical_dimension)
                or value.shape != (1, kg.heads, self.tokens, kg.logical_dimension)
                or scale != self.scale
                or any(v.device != self.device or v.dtype != torch.bfloat16 for v in (query, key, value))):
            raise ValueError('compiled attention changed logical projection ABI')
        qm = self.query_scale(query.reshape(self.tokens, qg.logical_columns))
        km = key.reshape(self.tokens, kg.logical_columns)
        q = (self._heads(qm, self.query_transport, 'q') if self.query_position is None
            else self.query_position.forward(qm, name='q'))
        k = (self._heads(km, self.kv_transport, 'k') if self.key_position is None
            else self.key_position.forward(km, name='k'))
        v = self._heads(value.transpose(1, 2).reshape(self.tokens, kg.logical_columns), self.kv_transport, 'v')
        import tt_torch.custom_ops  # Register the existing SDK custom call.
        result = torch.ops.tt.scaled_dot_product_attention(q, k, v, None, True, self.loss_forward_scale)
        # Original adjoint preprocessing: widen BF16 -> FP32, then multiply
        # EACH Q/K by sqrt(scale). Do not BF16-pack or coalesce into score scale.
        qs, ks = q.float() * self.root_scale, k.float() * self.root_scale
        p = self.probability_owner(qs, ks, self.causal_mask,
            self.destinations.buffer('original_contract.probability',
                (1, qg.heads, self.tokens, self.tokens), torch.float32))
        context.save_for_backward(qs, ks, v, p)
        self.forward_calls += 1
        if getattr(self, '_compiled_parallel_replay_phase', False):
            # Explicit parallel-affine replay uses the saved whole-graph
            # FP32 P@V boundary, not the reported SDK Flash output. Default
            # and existing full-split replay paths retain their exact options.
            result = (p @ v.float()).bfloat16()
        logical = self._matrix(result, self.query_transport, 'output')
        return logical.reshape(1, self.tokens, qg.heads, qg.logical_dimension).transpose(1, 2)

    @torch.no_grad()
    def backward(self, context, gradient):
        if context is getattr(self, '_original_unrounded_context', None):
            return self.backward_replay(context, gradient)
        qg, kg = self.query_geometry, self.kv_geometry
        if (len(context.saved_tensors) != 4
                or gradient.shape != (1, qg.heads, self.tokens, qg.logical_dimension)
                or gradient.device != self.device or gradient.dtype != torch.bfloat16):
            raise ValueError('compiled attention needs actual checkpoint and logical BF16 DY')
        qs, ks, v, p = context.saved_tensors
        do = self._heads(gradient.transpose(1, 2).reshape(self.tokens, qg.logical_columns), self.query_transport, 'do')
        rows, dimension = qg.heads * self.tokens, qg.physical_dimension
        packed = self.backward_owner(p.reshape(rows, self.tokens), do.float().reshape(rows, dimension),
            qs.reshape(rows, dimension), ks.reshape(rows, dimension), v.float().reshape(rows, dimension),
            self.destinations.buffer('original_contract.adjoint_arena',
                self.backward_owner.output_tile_shape, torch.float32))
        # The resident core explicitly performs the original terminal BF16
        # rounding before widening its FP32 arena. This cast is word transport.
        dq, dk, dv = (part.bfloat16().reshape(1, qg.heads, self.tokens, dimension)
            for part in packed.split(rows, dim=0))
        qm = (self._matrix(dq, self.query_transport, 'dq') if self.query_position is None
            else self.query_position.backward(dq, name='dq'))
        km = (self._matrix(dk, self.kv_transport, 'dk') if self.key_position is None
            else self.key_position.backward(dk, name='dk'))
        vm = self._matrix(dv, self.kv_transport, 'dv')
        self.backward_calls += 1
        return (self.query_scale(qm, backward=True).reshape(1, self.tokens, qg.heads, qg.logical_dimension),
            km.reshape(1, self.tokens, kg.heads, kg.logical_dimension),
            vm.reshape(1, self.tokens, kg.heads, kg.logical_dimension).transpose(1, 2))

    def provenance(self):
        result = dict(owner_class=f'{type(self).__module__}.{type(self).__qualname__}',
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            logical_head_dimension=self.query_geometry.logical_dimension,
            query_heads=self.query_geometry.heads, kv_heads=self.kv_geometry.heads,
            physical_sequence=self.tokens, score_scale=self.scale, root_scale=self.root_scale,
            forward_owner='existing SDK causal Flash BF16',
            loss_forward_contract=self.loss_forward_contract,
            loss_forward_scale=self.loss_forward_scale,
            saved_forward_contract='actual_fp32_prescaled_Q_K_actual_BF16_V_actual_device_FP32_P',
            backward_owner='existing resident FP32 original-adjoint core; explicit CB28 register Fp32; raw MHA additionally CB25/identity',
            full_probability_bytes=self.probability_owner.full_probability_storage_bytes,
            compiler_private_score_bytes=self.probability_owner.private_score_storage_bytes,
            forward_calls=self.forward_calls, backward_calls=self.backward_calls,
            descriptor_changes=self.descriptor_changes,
            explicit_compiled_tt_fp32_register_contract=True,
            terminal_BF16_core_register_indices=self.backward_owner.original_register_indices,
            backward_head_waves=getattr(self.backward_owner, 'head_waves', ((0, self.query_geometry.heads),)),
            complete_per_head_sequence_and_reduction_preserved=True,
            raw_replay_register_indices=(self._original_unrounded_backward_owner.original_register_indices
                if hasattr(self, '_original_unrounded_backward_owner') else ()),
            replay_position_contract=self.replay_position_contract,
            loss_position_contract=self.aligned_partial_split_contract,
            position_owners=(None if self.query_position is None else {
                role:dict(owner_class=type(position.rope).__module__+'.'+type(position.rope).__qualname__,
                    contract=_position_contract_provenance(position.rope))
                for role,position in (('query',self.query_position),('key',self.key_position))}),
            numerical_accepted=False,
            long_sequence_bounded_memory_accepted=False, default_public_selected=False)
        if getattr(self.backward_owner,'native_batched_contract',None) is not None:
            result.update(backward_owner='native resource-selected FP32 batched MHA adjoint composition',
                explicit_compiled_tt_fp32_register_contract=False,
                native_batched_adjoint=self.backward_owner.provenance())
        return result

    @torch.no_grad()
    def forward_replay(self, context, query, key, value, scale):
        from tt_finetune.runtime.dense_fp32_split_position import DenseFP32SplitRope
        qg, kg = self.query_geometry, self.kv_geometry
        if (qg.heads != kg.heads or qg.logical_dimension != qg.physical_dimension
                or scale != self.scale or query.shape != (1, self.tokens, qg.heads, qg.logical_dimension)
                or key.shape != (1, self.tokens, kg.heads, kg.logical_dimension)
                or value.shape != (1, kg.heads, self.tokens, kg.logical_dimension)
                or any(v.dtype != torch.bfloat16 or v.device != self.device for v in (query, key, value))
                or self.query_position is None or self.key_position is None
                or not isinstance(self.query_position.rope, DenseFP32SplitRope)
                or not isinstance(self.key_position.rope, DenseFP32SplitRope)):
            raise ValueError('original F32 replay needs observed full split position/aligned MHA ABI')
        qm = self.query_scale(query.reshape(self.tokens, qg.logical_columns))
        q = qm.reshape(1, self.tokens, qg.heads, qg.logical_dimension).transpose(1, 2)
        k = key.transpose(1, 2)
        qr, kr = self.query_position.rope, self.key_position.rope
        qs = split_position_replay_forward(q, qr.cosine, qr.sine,
            contract=self.replay_position_contract) * self.root_scale
        ks = split_position_replay_forward(k, kr.cosine, kr.sine,
            contract=self.replay_position_contract, key=True) * self.root_scale
        v = self._heads(value.transpose(1, 2).reshape(self.tokens, kg.logical_columns), self.kv_transport, 'v')
        p = self.probability_owner(qs, ks, self.causal_mask,
            self.destinations.buffer('original_contract.probability',
                (1, qg.heads, self.tokens, self.tokens), torch.float32))
        context.save_for_backward(qs, ks, v, p)
        if not hasattr(self, '_original_unrounded_backward_owner'):
            raw = build_compiled_mha_backward(heads=qg.heads, tokens=self.tokens,
                dimension=qg.physical_dimension, destinations=self.destinations,
                prefix='original_replay.unrounded_adjoint_wave')
            self._original_unrounded_backward_owner = raw
        self._original_unrounded_context = context
        self.forward_calls += 1
        if not hasattr(self, '_original_value_owner'):
            self._original_value_owner = build_compiled_replay(kind='probability_value', shape=tuple(v.shape))
        result = self._original_value_owner(p, v.float(),
            self.destinations.buffer('original_replay.attention_fp32', tuple(v.shape), torch.float32))
        # Preserve original P@V FP32 -> BF16 boundary through the ordinary
        # compiler cast. An in-composition BF16 DPS typecast returned ROW_MAJOR
        # while the compiler's following concat-heads required TILE (attempt002).
        result = result.bfloat16()
        logical = self._matrix(result, self.query_transport, 'replay_output')
        g = self.query_geometry
        return logical.reshape(1, self.tokens, g.heads, g.logical_dimension).transpose(1, 2)

    @torch.no_grad()
    def backward_replay(self, context, gradient):
        if context is not getattr(self, '_original_unrounded_context', None):
            raise RuntimeError('compiled attention adjoint lost its replay context')
        qg, kg = self.query_geometry, self.kv_geometry
        if (len(context.saved_tensors) != 4 or gradient.dtype != torch.bfloat16
                or gradient.device != self.device
                or gradient.shape != (1, qg.heads, self.tokens, qg.logical_dimension)):
            raise ValueError('original F32 replay adjoint changed saved/context/DY ABI')
        qs, ks, v, p = context.saved_tensors
        do = self._heads(gradient.transpose(1, 2).reshape(self.tokens, qg.logical_columns), self.query_transport, 'do')
        rows, dimension = qg.heads * self.tokens, qg.physical_dimension
        core = self._original_unrounded_backward_owner
        packed = core(p.reshape(rows, self.tokens), do.float().reshape(rows, dimension),
            qs.reshape(rows, dimension), ks.reshape(rows, dimension), v.float().reshape(rows, dimension),
            self.destinations.buffer('original_replay.unrounded_adjoint', core.output_tile_shape, torch.float32))
        dq, dk, dv = (part.reshape(1, qg.heads, self.tokens, dimension) for part in packed.split(rows, dim=0))
        qr, kr = self.query_position.rope, self.key_position.rope
        dq = split_position_replay_backward(dq * self.root_scale, qr.cosine, qr.sine,
            contract=self.replay_position_contract)
        dk = split_position_replay_backward(dk * self.root_scale, kr.cosine, kr.sine,
            contract=self.replay_position_contract, key=True)
        qm = self._matrix(dq, self.query_transport, 'dq')
        km = self._matrix(dk, self.kv_transport, 'dk')
        vm = self._matrix(dv.bfloat16(), self.kv_transport, 'dv')
        self._original_unrounded_context = None
        self.backward_calls += 1
        return (self.query_scale(qm, backward=True).reshape(1, self.tokens, qg.heads, qg.logical_dimension),
            km.reshape(1, self.tokens, kg.heads, kg.logical_dimension),
            vm.reshape(1, self.tokens, kg.heads, kg.logical_dimension).transpose(1, 2))


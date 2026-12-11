"""Actual compiled-TT math-SDPA contract on existing two-axis FP32 kernels.

Distinct from the accepted BF16 SDK-primal/raw-GQA family. Source14304 widens
before grouped-head expansion, retains FP32 probabilities/PV, and reduces
repeat adjoints BEFORE BF16 casts. Original full-width split-half position
uses its literal compiler-recognized primal and SliceBackward adjoint joins.
No new attention arithmetic kernel, full attention matrix or CPU fallback.
"""
import math

import torch
from torch.nn import functional as F

from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_head_geometry import DenseHeadGeometry

SOURCE_MATH_GQA_CONTRACT='ORIGINAL_TT_PROMOTED_MATH_GQA_SOURCE_POSITION_REPEAT_V1'


def has_observed_source_math_gqa_call(contract,*,query_heads,kv_heads):
    """Actual SDPA-call facts, not inference from model/residual class names."""
    if not isinstance(contract,DenseAttentionExecutionContract):return False
    expected=dict(enable_gqa=True,mask_is_none=True,is_causal=True,
        query_heads=query_heads,key_heads=kv_heads,value_heads=kv_heads,
        qkv_dtypes=('torch.bfloat16',)*3)
    actual=dict(contract.sdpa_source_call)
    return (len(contract.sdpa_source_call)==len(expected)and actual==expected
        and actual.get('enable_gqa')is True and actual.get('mask_is_none')is True
        and actual.get('is_causal')is True
        and type(actual.get('query_heads'))is int and type(actual.get('key_heads'))is int
        and type(actual.get('value_heads'))is int and query_heads>kv_heads
        and query_heads%kv_heads==0 and not contract.position_provenance)


def source_split_half_forward(value, cosine, sine):
    half = value.shape[-1] // 2
    rotated = torch.cat((-value[..., half:], value[..., :half]), dim=-1)
    return value * cosine + rotated * sine


def source_split_half_backward(gradient, cosine, sine):
    # Actual14304 IR: two zero-expanded SliceBackward branches first, then
    # the direct cosine arrival. Subtract(rotate) drops those signed-zero joins.
    half = gradient.shape[-1] // 2
    sine_term = gradient * sine
    negative_first = F.pad(-sine_term[..., :half], (half, 0))
    positive_second = F.pad(sine_term[..., half:], (0, half))
    return (negative_first + positive_second) + gradient * cosine


def source_gqa_reduce(value, *, batch_size, query_heads, kv_heads, tokens, dimension):
    if (value.shape != (batch_size, query_heads, tokens, dimension)
            or value.dtype != torch.float32 or query_heads % kv_heads):
        raise ValueError('Original repeat adjoint requires its complete FP32 B/H/S/D member tensor')
    return value.reshape(batch_size, kv_heads, query_heads // kv_heads, tokens, dimension).sum(dim=2)


class SourceFullWidthSplitPosition:
    """Frozen current table leaves; literal actual B/H/S/D source operation."""
    def __init__(self, cosine, sine, *, batch_size, sequence_length, dimension, device):
        if (any(type(n) is not int or n <= 0 for n in (batch_size, sequence_length, dimension))
                or dimension % 32 or sequence_length % 32
                or not isinstance(cosine, torch.Tensor) or cosine.device.type != 'cpu'
                or sine.device != cosine.device or cosine.shape != (1, sequence_length, dimension)
                or sine.shape != cosine.shape or cosine.dtype != torch.bfloat16 or sine.dtype != cosine.dtype):
            raise ValueError('Source split position requires its actual frozen BF16 full-width B/S/D contract')
        self.batch_size, self.sequence, self.dimension = batch_size, sequence_length, dimension
        self.device = torch.device(device)
        from .segmented_resident_engine import stream_initialized_input

        self.cosine = stream_initialized_input("source_gqa.rotary.cosine", cosine.unsqueeze(1), self.device)
        self.sine = stream_initialized_input("source_gqa.rotary.sine", sine.unsqueeze(1), self.device)

    @property
    def tensors(self):
        return self.cosine, self.sine

    def rebind(self, mapping):
        self.cosine, self.sine = (mapping[id(v)] for v in self.tensors)

    def _require(self, value):
        if (value.ndim != 4 or value.shape[0] != self.batch_size
                or value.shape[2:] != (self.sequence, self.dimension)
                or value.dtype != torch.bfloat16 or value.device != self.device):
            raise ValueError('Source position lost its original BF16 B/H/S/D geometry')

    @torch.no_grad()
    def forward(self, value):
        self._require(value)
        return source_split_half_forward(value, self.cosine, self.sine)

    @torch.no_grad()
    def backward(self, gradient):
        self._require(gradient)
        return source_split_half_backward(gradient, self.cosine, self.sine)


class DenseSourceMathGQAAttention:
    """Compose the source position/repeat contract with the SAME FP32 core."""
    checkpoint_bound_destination_lifetime = True

    def __init__(self, *, batch_size, query_heads, kv_heads, logical_dimension, tokens, scale,
                 cosine, sine, device, destinations, execution_contract=None,
                 statistics_precision='fp32-scratch-adjoint-v2', source_execution_contract=None):
        from .dense_source_fp32_attention import SourceFP32AttentionContract, SourceFP32TwoAxisAttention
        from .dense_two_axis_eager_attention import TwoAxisEagerPlan
        from ..kernels.tt_lang_explicit_scale_sdpa import ExplicitScaleSDPAPlan
        if (not isinstance(execution_contract, DenseAttentionExecutionContract)
                or execution_contract.algorithm != 'sdpa' or execution_contract.query_scale_operations
                or execution_contract.score_scale != scale
                or statistics_precision != 'fp32-scratch-adjoint-v2'
                or type(batch_size) is not int or batch_size <= 0
                or source_execution_contract not in (None,SOURCE_MATH_GQA_CONTRACT)
                or batch_size==1 and (source_execution_contract!=SOURCE_MATH_GQA_CONTRACT
                    or not has_observed_source_math_gqa_call(execution_contract,
                        query_heads=query_heads,kv_heads=kv_heads))
                or any(type(n) is not int or n <= 0 for n in (query_heads, kv_heads, logical_dimension, tokens))
                or query_heads <= kv_heads or query_heads % kv_heads
                or logical_dimension % 32 or tokens % 32):
            raise ValueError('Math-GQA needs the original promoted causal grouped SDPA contract and geometry')
        execution_contract.requires_streamed_sdpa()
        self.source_execution_contract=SOURCE_MATH_GQA_CONTRACT
        self.device, self.destinations = torch.device(device), destinations
        if self.device.type != 'xla' or destinations.device != self.device:
            raise ValueError('Math-GQA has no CPU or alternate-device training implementation')
        self.batch_size, self.sequence_length, self.tokens = batch_size, tokens, batch_size * tokens
        self.scale, self.root_scale = float(scale), math.sqrt(scale)
        self.statistics_precision = statistics_precision
        self.query_geometry = DenseHeadGeometry.tiled(heads=query_heads, logical_dimension=logical_dimension)
        self.kv_geometry = DenseHeadGeometry.tiled(heads=kv_heads, logical_dimension=logical_dimension)
        self.geometry = TwoAxisEagerPlan(batch_size, query_heads, tokens, logical_dimension)
        self.plan = ExplicitScaleSDPAPlan(batch_size, query_heads, kv_heads, tokens, logical_dimension, self.scale)
        self.position = SourceFullWidthSplitPosition(cosine, sine, batch_size=batch_size,
            sequence_length=tokens, dimension=logical_dimension, device=self.device)
        # Source scales operands before the dot. The core's explicit raw mode
        # must NOT insert a post-score multiply-by-one or another PACK stage.
        contract = SourceFP32AttentionContract(batch_size, query_heads, kv_heads, tokens,
            logical_dimension, score_scale=1.0, operands_already_scaled=True)
        self.core = SourceFP32TwoAxisAttention(contract, device=self.device, destinations=destinations)
        self.native_forward_plan, self.native_backward_plans = self.core.forward_plan, self.core.backward_plans
        self.pending = None
        self.generation = self.forward_calls = self.backward_calls = self.discarded_checkpoint_calls = 0

    @property
    def tensors(self):
        return self.position.tensors

    def rebind(self, mapping):
        self.position.rebind(mapping)
        if self.pending is not None:
            saved = self.pending.source_math_gqa_checkpoint
            replacement = saved.rebind(lambda values: tuple(mapping[id(v)] for v in values))
            self.pending.source_math_gqa_checkpoint = replacement

    def _retire(self, *values):
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values), allow_materialized_aliases=True)

    @torch.no_grad()
    def forward(self, context, query, key, value, scale):
        b, h, s, d = self.geometry.vector_shape
        hk = self.kv_geometry.heads
        training = getattr(context, 'training', True)
        if (self.pending is not None or type(training) is not bool or scale != self.scale
                or query.shape != (b, s, h, d) or key.shape != (b, s, hk, d)
                or value.shape != (b, hk, s, d)
                or any(v.dtype != torch.bfloat16 or v.device != self.device for v in (query, key, value))):
            raise ValueError('Math-GQA forward changed the original projection/value ports')
        q = self.position.forward(query.transpose(1, 2))
        k = self.position.forward(key.transpose(1, 2))
        q, k = self._retire(q, k)
        # Actual source order: widen K before repeat, transpose then root;
        # value remains FP32 through repeat and the probability/value dot.
        qs = q.float() * self.root_scale
        ks = k.float().repeat_interleave(h // hk, dim=1)
        ks = (ks.transpose(-1, -2) * self.root_scale).transpose(-1, -2)
        vs = value.float().repeat_interleave(h // hk, dim=1)
        output, saved = self.core.forward(qs, ks, vs, save_backward=training)
        result, = self._retire(output.bfloat16())
        context.saved_tensors = ()
        if training:
            self.generation += 1
            context.source_math_gqa_generation = self.generation
            context.source_math_gqa_checkpoint = saved
            context.save_for_backward(*saved.tensors)
            self.pending = context
        self.forward_calls += 1
        return result

    @torch.no_grad()
    def backward(self, context, gradient):
        b, h, s, d = self.geometry.vector_shape
        hk = self.kv_geometry.heads
        saved = getattr(context, 'source_math_gqa_checkpoint', None)
        if (self.pending is not context or getattr(context, 'source_math_gqa_generation', None) != self.generation
                or saved is None or self.core.pending is not saved
                or len(context.saved_tensors) != 5
                or any(a is not b for a,b in zip(context.saved_tensors,saved.tensors,strict=True))
                or gradient.shape != (b, h, s, d)
                or gradient.dtype != torch.bfloat16 or gradient.device != self.device):
            raise RuntimeError('Math-GQA backward needs its unchanged same-generation completed checkpoint')
        dq, dk, dv = self.core.backward(saved, gradient.float())
        dq = (dq * self.root_scale).bfloat16()
        # ActualSource104..110: transposed dK dot -> root -> transpose ->
        # repeat-adjoint FP32 sum -> ONE BF16 cast, before inverse position.
        dk = (dk.transpose(-1, -2) * self.root_scale).transpose(-1, -2)
        dk = source_gqa_reduce(dk, batch_size=b, query_heads=h, kv_heads=hk, tokens=s, dimension=d).bfloat16()
        dv = source_gqa_reduce(dv, batch_size=b, query_heads=h, kv_heads=hk, tokens=s, dimension=d).bfloat16()
        dq, dk, dv = self._retire(dq, dk, dv)
        qm, km = self.position.backward(dq), self.position.backward(dk)
        qm, km, dv = self._retire(qm.transpose(1, 2), km.transpose(1, 2), dv)
        self.pending = None
        context.saved_tensors = ()
        context.source_math_gqa_checkpoint = None
        self.backward_calls += 1
        return qm, km, dv

    def discard_completed_checkpoint(self, context, *, completed_boundary=False):
        if (completed_boundary is not True or self.pending is not context
                or getattr(context, 'source_math_gqa_generation', None) != self.generation
                or self.core.pending is not getattr(context, 'source_math_gqa_checkpoint', None)
                or len(context.saved_tensors) != 5
                or any(a is not b for a,b in zip(context.saved_tensors,self.core.pending.tensors,strict=True))
                or self.core.pending.versions != tuple(t._version for t in self.core.pending.tensors)):
            raise RuntimeError('Math-GQA discard needs its actual existing completed forward boundary')
        self.pending = self.core.pending = None
        context.saved_tensors = ()
        context.source_math_gqa_checkpoint = None
        self.discarded_checkpoint_calls += 1

    def provenance(self):
        return dict(contract='original_TT_FP32_math_GQA_source_position_and_repeat_order_v1',
            owner_class=type(self).__module__+'.'+type(self).__qualname__,
            source_execution_contract=self.source_execution_contract,
            actual_geometry=vars(self.geometry), core=self.core.provenance(),
            independent_source='ACTUAL_ORIGINAL_TT_GQA_FRONTEND_FP32_DECOMPOSITION_14304',
            unused_SDK_FLOAT32_primitive_is_NOT_the_reference=True,
            primal='Source-fused full-width split RoPE; FP32 scaled-QK/softmax/PV thenBF16',
            group_adjoint='FP32 member reduction BEFORE compact BF16 dK/dV',
            position_adjoint='actual zero-expanded SliceBackward sum then direct cosine arrival',
            compact_checkpoint='five sequence-linear FP32 core tensors; no attention matrices',
            forward_calls=self.forward_calls, backward_calls=self.backward_calls,
            discarded_checkpoint_calls=self.discarded_checkpoint_calls,
            numerical_qualified=False, whole_model_accepted=False, physical_peak='UNKNOWN')

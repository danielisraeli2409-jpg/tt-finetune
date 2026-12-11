"""Actual centered parallel block + per-bucket promoted interleaved/NoPE SDPA.

Every complete physical mask/position consumer is observed before allocation.
Windowed consumers are admitted only while their ACTUAL mask is full causal.
No descriptor is rewritten, no identity RoPE is supplied to a NoPE layer and
no model/checkpoint labels participate in selection. Numerical acceptance is
separate from this structural construction.
"""
from dataclasses import dataclass, replace
import hashlib
import inspect
from types import FunctionType, MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from .dense_attention_return_observation import _ShapeProjection, _Readonly, observe_dense_attention_return
from .dense_attention_semantics import observe_attention_execution_contract
from .dense_block_observation import observe_dense_block_contract
from .dense_centered_norm_caller import DenseCenteredNormCaller
from .dense_external_mask import _FrozenMaskFlow, _LiteralConstants, _producer_identity, _AllMasksObserved
from .dense_input_edges import _isolated_modules
from .dense_promoted_interleaved_position import observe_promoted_interleaved_position, promoted_interleaved_forward
from .dense_fp32_split_position import _words


def is_centered_parallel_state(canonical):
    d = canonical.architecture
    return (d.norm_kind == 'layer_norm' and d.block_norm_placement == 'parallel_pre_norm'
        and canonical.final_norm is not None and isinstance(canonical.final_norm.native_caller, DenseCenteredNormCaller)
        and bool(canonical.layers) and all(isinstance(layer.input_norm.native_caller, DenseCenteredNormCaller)
            and layer.post_norm is None for layer in canonical.layers))


@dataclass(frozen=True)
class DenseCausalBucketContract:
    tokens: int
    position: object | None
    table_dtype: torch.dtype
    producer_sha256: str
    consumer_sha256: str
    mask_sha256: str | None
    window: int | None
    table_sha256: tuple
    batch_size: int = 1

    def semantic_identity(self):
        identity=(self.position, self.table_dtype, self.producer_sha256, self.consumer_sha256, self.window)
        return identity if self.batch_size==1 else (*identity,self.batch_size)

    def provenance(self):
        result=dict(contract='actual_complete_bucket_full_causal_sdpa_promoted_interleaved_or_nope_v1',
            actual_physical_sequence_length=self.tokens, producer_sha256=self.producer_sha256,
            consumer_sha256=self.consumer_sha256, actual_mask_sha256=self.mask_sha256,
            actual_consumer_window=self.window, full_causal_geometry_proved=True,
            actual_table_sha256=self.table_sha256,
            position='actually_absent' if self.position is None else self.position.provenance(),
            numerical_accepted=False, lifecycle_accepted=False)
        if self.batch_size!=1:result['actual_physical_batch_size']=self.batch_size
        return result


class _PatternProjection(nn.Module):
    def __init__(self, width, tokens, role, dimension, batch_size=1):
        super().__init__()
        self.width, self.tokens, self.role, self.dimension = width, tokens, role, dimension
        self.batch_size=batch_size
        # Bounded deterministic geometry-distinct words, not real model GEMM.
        offset = {'q': 1, 'k': 3, 'v': 7}[role]
        self.value = ((torch.arange(batch_size * tokens * width).reshape(batch_size, tokens, width) * offset) % 31 - 15).to(torch.bfloat16) / 8

    def forward(self, value):
        if value.shape[:2] != (self.batch_size, self.tokens) or value.dtype != torch.bfloat16 or value.device.type != 'cpu':
            raise ValueError('full centered attention probe receives different physical source geometry')
        return self.value


def _observe_consumer(model, canonical, mapping, *, tokens, mask, tables, producer, flow, batch_size=1):
    d = canonical.architecture.for_layer(mapping.index)
    original = model.get_submodule(mapping.attention_path)
    view = _isolated_modules(original)
    view.train()
    qkv = {}
    for role, heads in (('q', d.attention_heads), ('k', d.kv_heads), ('v', d.kv_heads)):
        projection = mapping.projection(role)
        relative = projection.path.removeprefix(mapping.attention_path + '.')
        parent, _, name = relative.rpartition('.')
        stub = _PatternProjection(heads * d.head_dimension, tokens, role, d.head_dimension,batch_size)
        (view.get_submodule(parent) if parent else view)._modules[name] = stub
        qkv[role] = stub.value.reshape(batch_size, tokens, heads, d.head_dimension).transpose(1, 2)
    relative = mapping.projection('o').path.removeprefix(mapping.attention_path + '.')
    parent, _, name = relative.rpartition('.')
    (view.get_submodule(parent) if parent else view)._modules[name] = _ShapeProjection(d.hidden_size)
    function = inspect.unwrap(getattr(original.forward, '__func__', original.forward))
    helper = function.__globals__.get('apply_rotary_pos_emb')
    calls = []
    if not callable(helper):
        raise ValueError('centered parallel position needs an observable real helper/NoPE branch')
    def consumed(q, k, c, s, *args, **kwargs):
        if calls or args or kwargs or c is not tables[0] or s is not tables[1]:
            raise ValueError('shared promoted interleaved tables lack one unchanged actual consumer')
        contract = observe_promoted_interleaved_position(original, head_dimension=d.head_dimension,
            rotary_dimension=d.rope.rotary_dimension, table_dtype=c.dtype)
        result = helper(q, k, c, s)
        if any(not _words(a, promoted_interleaved_forward(v, c.unsqueeze(1), s.unsqueeze(1)))
               for v, a in zip((q, k), result, strict=True)):
            raise ValueError('actual full bucket position differs from its typed promoted interleaved helper')
        calls.append(contract)
        return result
    isolated = FunctionType(function.__code__, dict(function.__globals__, apply_rotary_pos_emb=consumed),
        function.__name__, function.__defaults__, function.__closure__)
    isolated.__kwdefaults__ = function.__kwdefaults__
    view.forward = MethodType(isolated, view)
    consumed_calls = []
    mask_checksum = None
    window = getattr(original, 'sliding_window', None)
    if window is not None and (type(window) is not int or window <= 0 or tokens > window):
        raise NotImplementedError('actual window no longer equals full causal at this physical bucket')
    class Capture(TorchFunctionMode):
        def __torch_function__(self, op, types, args=(), kwargs=None):
            nonlocal mask_checksum
            if op is not F.scaled_dot_product_attention:
                return op(*args, **(kwargs or {}))
            kwargs = kwargs or {}
            if consumed_calls:
                raise ValueError('full bucket has more than one SDPA consumer')
            q, k, v = args[:3]
            actual_mask = kwargs.get('attn_mask', args[3] if len(args) > 3 else None)
            dropout = kwargs.get('dropout_p', args[4] if len(args) > 4 else 0.)
            causal = kwargs.get('is_causal', args[5] if len(args) > 5 else False)
            scale = kwargs.get('scale', d.head_dimension ** -.5)
            if dropout != 0. or scale != d.head_dimension ** -.5:
                raise ValueError('full bucket SDPA has unowned dropout/scalar phases')
            expected_q, expected_k = qkv['q'], qkv['k']
            if calls:
                expected_q = promoted_interleaved_forward(expected_q, tables[0].unsqueeze(1), tables[1].unsqueeze(1))
                expected_k = promoted_interleaved_forward(expected_k, tables[0].unsqueeze(1), tables[1].unsqueeze(1))
            groups = d.attention_heads // d.kv_heads
            if k.shape[1] == d.attention_heads and groups != 1:
                expected_k = expected_k.repeat_interleave(groups, 1)
                expected_v = qkv['v'].repeat_interleave(groups, 1)
            else:
                expected_v = qkv['v']
                if groups != 1 and not kwargs.get('enable_gqa', False):
                    raise ValueError('actual GQA consumer neither repeats KV nor enables GQA')
            if not all(_words(a, b) for a, b in ((q, expected_q), (k, expected_k), (v, expected_v))):
                raise ValueError('actual full SDPA operands differ from the observed projection/position geometry')
            if actual_mask is None:
                if mask is not None or causal is not True:
                    raise ValueError('actual absent SDPA mask requires explicit full causal semantics')
            else:
                # HF can crop an actual full mask to key length using an
                # identity slice/view. Prove STATIC lineage and ALL consumed
                # words instead of requiring the same Python Tensor object.
                if (mask is None or flow.info(actual_mask)[0] or causal or actual_mask.device.type != 'cpu'
                        or actual_mask.requires_grad or actual_mask.shape not in ((1,1,tokens,tokens),(batch_size,1,tokens,tokens))
                        or actual_mask.dtype not in (torch.bool, torch.bfloat16, torch.float32)):
                    raise ValueError('actual SDPA mask/causal boundary is not a full static per-example mask')
                checksum = hashlib.sha256()
                keys = torch.arange(tokens).unsqueeze(0)
                for example in range(actual_mask.shape[0]):
                    for start in range(0, tokens, 128):
                        stop = min(tokens, start + 128)
                        allowed = keys <= torch.arange(start, stop).unsqueeze(1)
                        expected = (allowed if actual_mask.dtype == torch.bool else
                            torch.zeros(stop - start, tokens, dtype=actual_mask.dtype).masked_fill(~allowed, float('-inf')))
                        actual = actual_mask[example, 0, start:stop].contiguous()
                        if not _words(actual, expected):
                            raise ValueError('actual full SDPA mask is not byte-proved full causal')
                        checksum.update(actual.view(torch.uint8).numpy().tobytes())
                mask_checksum = checksum.hexdigest()
            consumed_calls.append(True)
            return torch.zeros_like(q)
    values = dict(hidden_states=torch.zeros(batch_size, tokens, d.hidden_size, dtype=torch.bfloat16),
        attention_mask=mask, position_embeddings=tables, cache_position=torch.arange(tokens),
        position_ids=torch.arange(tokens).reshape(1, tokens), past_key_values=None, past_key_value=None,
        use_cache=False, output_attentions=False)
    signature = inspect.signature(view.forward)
    if any(p.default is inspect.Parameter.empty and n not in values and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
           for n, p in signature.parameters.items()):
        raise ValueError('actual full centered attention has unrepresented required arguments')
    with torch.random.fork_rng(devices=[]), torch.no_grad(), _Readonly(view), Capture():
        view(**{n: values[n] for n in signature.parameters if n in values})
    if consumed_calls != [True]:
        raise ValueError('actual centered attention does not reach one full causal SDPA consumer')
    return DenseCausalBucketContract(tokens, calls[0] if calls else None, tables[0].dtype,
        producer, hashlib.sha256(inspect.getsource(function).encode()).hexdigest(), mask_checksum, window,
        tuple(hashlib.sha256(v.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for v in tables),batch_size)


def observe_centered_causal_buckets(model, canonical, *, tokens, batch_size=1):
    """Actual decoder visits every layer; no dense GEMM, S*S scores or host copy."""
    if (not is_centered_parallel_state(canonical) or type(tokens) is not int or tokens < 2 or canonical.global_projections
            or type(batch_size) is not int or batch_size<=0):
        raise ValueError('centered bucket discovery needs actual complete parallel centered state')
    d = canonical.architecture
    producer = _producer_identity(model, canonical)
    variants = []
    for variant in (0, 1):
        view = _isolated_modules(model)
        view.train()
        ids = (torch.arange(batch_size*tokens).reshape(batch_size, tokens) * variant) % canonical.embedding_weight.shape[0]
        physical_mask = torch.ones_like(ids)
        flow = _FrozenMaskFlow(view, ids, physical_mask)
        results = {}
        class Probe(nn.Module):
            def __init__(self, mapping):
                super().__init__()
                self.mapping = mapping
                self.original = _isolated_modules(model.get_submodule(mapping.path))
            def __getattr__(self, name):
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    value = getattr(super().__getattr__('original'), name)
                    if value is None or type(value) in (str, int, float, bool):
                        return value
                    raise AttributeError('unrepresented actual block metadata')
            def forward(self, hidden_states, *args, **kwargs):
                if args or kwargs.get('past_key_values') is not None or kwargs.get('use_cache') not in (None, False):
                    raise ValueError('centered bucket cannot infer cached/incremental semantics')
                mask = kwargs.get('attention_mask')
                if mask is not None and flow.info(mask)[0]:
                    raise ValueError('actual bucket mask depends on token/hidden values')
                tables = kwargs.get('position_embeddings')
                if (not isinstance(tables, tuple) or len(tables) != 2
                        or any(not isinstance(v, torch.Tensor) or v.shape != (1, tokens, d.head_dimension)
                               or v.dtype not in (torch.bfloat16, torch.float32) or v.device.type != 'cpu'
                               or v.requires_grad for v in tables) or tables[0].dtype != tables[1].dtype):
                    raise ValueError('actual shared position producer does not match full physical bucket geometry')
                if self.mapping.index in results:
                    raise ValueError('actual decoder revisits a layer')
                contract = _observe_consumer(model, canonical, self.mapping,
                    tokens=tokens, mask=mask, tables=tables, producer=producer, flow=flow,batch_size=batch_size)
                # Tables are immutable bucket inputs, never evolved activations.
                results[self.mapping.index] = contract
                if self.mapping.index == len(canonical.layers) - 1:
                    raise _AllMasksObserved()
                return hidden_states
        for mapping in canonical.mapping.layers:
            parent, _, name = mapping.path.rpartition('.')
            view.get_submodule(parent)._modules[name] = Probe(mapping)
        try:
            with torch.random.fork_rng(devices=[]), torch.no_grad(), flow, _LiteralConstants(flow):
                view(input_ids=ids, attention_mask=physical_mask, use_cache=False)
        except _AllMasksObserved:
            pass
        if set(results) != set(range(len(canonical.layers))):
            raise ValueError('actual physical bucket did not visit every mapped layer')
        variants.append(results)
    if variants[0] != variants[1]:
        raise ValueError('actual bucket mask/position consumer depends on token values')
    return variants[0]


from .dense_ordinary_layer import DenseOrdinaryLayer


class DenseCenteredParallelLayer(DenseOrdinaryLayer):
    @classmethod
    def from_model(cls, model, canonical, *, layer, tokens, device, cosine, sine,
                   namespace=0, shared_frozen_from=None, dropout_controller=None, external_mask_observations=None,
                   centered_norm_contract=None,centered_position_factory=None,batch_size=1):
        d, mapping = canonical.architecture.for_layer(layer), canonical.mapping.layers[layer]
        if (not is_centered_parallel_state(canonical) or dropout_controller is not None
                or d.attention_qk_norm is not None or d.mlp_kind != 'swiglu' or d.gate_up_layout != 'separate'
                or d.mlp_activation != 'silu' or d.rope.rotary_dimension != d.head_dimension or d.head_dimension % 32
                or {p.role for p in canonical.layers[layer].projections} != {'q', 'k', 'v', 'o', 'gate', 'up', 'down'}):
            raise ValueError('centered parallel layer requires actual separate tiled promoted-interleaved/NoPE SiLU semantics')
        observations = {} if external_mask_observations is None else external_mask_observations
        if not observations:
            observations.update(observe_centered_causal_buckets(model, canonical, tokens=tokens,batch_size=batch_size))
        bucket = observations[layer]
        if not isinstance(bucket, DenseCausalBucketContract) or bucket.tokens != tokens or bucket.batch_size!=batch_size:
            raise ValueError('centered layer needs its own actual complete physical bucket observation')
        if (cosine is None or sine is None or cosine.dtype != bucket.table_dtype or sine.dtype != bucket.table_dtype
                or any(v.device.type != 'cpu' or v.shape != (1,tokens,d.head_dimension) for v in (cosine,sine))
                or tuple(hashlib.sha256(v.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                         for v in (cosine,sine)) != bucket.table_sha256):
            raise ValueError('centered layer tables differ from the actual shared producer→consumer bucket words')
        attention = model.get_submodule(mapping.attention_path)
        structure = observe_dense_attention_return(model, mapping, hidden_features=d.hidden_size,
            rotary_dimension=d.rope.rotary_dimension)
        block = observe_dense_block_contract(model, mapping, hidden_features=d.hidden_size,
            attention_return_contract=structure)
        if not block.parallel or block.attention_norm != block.mlp_norm:
            raise ValueError('centered parallel block must share the actual normalized input')
        execution = observe_attention_execution_contract(attention,
            projection_attributes={role: mapping.projection(role).path.removeprefix(mapping.attention_path + '.')
                for role in ('q', 'k', 'v')}, query_heads=d.attention_heads, kv_heads=d.kv_heads,
            head_dimension=d.head_dimension, hidden_dimension=d.hidden_size, rotary_dimension=d.rope.rotary_dimension)
        execution.requires_streamed_sdpa()
        provenance = (dict(contract='actually_absent_position_v1', consumer_sha256=bucket.consumer_sha256)
            if bucket.position is None else bucket.position.provenance())
        execution = replace(execution, position_provenance=tuple(provenance.items()))
        owner = cls(canonical, layer=layer, tokens=tokens, device=device, fused_layout=None,
            block_contract=block, cosine=None if bucket.position is None else cosine,
            sine=None if bucket.position is None else sine, attention_scale=execution.score_scale,
            namespace=namespace, shared_frozen_from=shared_frozen_from, attention_execution_contract=execution,
            centered_causal_bucket=bucket,
            **(dict(batch_size=batch_size) if batch_size!=1 else {}),
            **(dict(centered_norm_contract=centered_norm_contract) if centered_norm_contract is not None else {}),
            **(dict(centered_position_factory=centered_position_factory) if centered_position_factory is not None else {}))
        return owner

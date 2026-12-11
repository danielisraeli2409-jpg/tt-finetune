"""Actual fused QKV -> per-head RMS -> two-input module -> SDPA observation.

This proves the real bounded consumer, not model/native admission. Diagnostic
projection/norm operands never modify source weights. Finite-min masks retain
their exact zero signs and require a separate frozen-affine equivalence proof
before an implicit-causal native owner may consume them.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import inspect

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from .dense_attention_return_observation import DenseAttentionReturnContract, _Readonly, _ShapeProjection
from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_input_edges import _isolated_modules
from .dense_module_chunk_position import observe_module_chunk_position
from .dense_qkv import FusedQKVLayout
from .dense_rms_norm_caller import observe_rms_norm_caller


def _words(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype and
        torch.equal(left.detach().contiguous().view(torch.uint8), right.detach().contiguous().view(torch.uint8)))


def _sha(value):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def observe_full_sdpa_mask(mask, *, tokens, is_causal, batch_size=1):
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('actual full SDPA mask needs a positive physical batch')
    if mask is None:
        if is_causal is not True:
            raise ValueError('absent mask does not prove causal SDPA')
        return ('explicit_is_causal', None)
    if (is_causal is not False or not isinstance(mask, torch.Tensor) or mask.device.type != 'cpu'
            or mask.requires_grad or mask.ndim != 4 or mask.shape[0] not in (1, batch_size)
            or mask.shape[1:] != (1, tokens, tokens)
            or mask.dtype not in (torch.bool, torch.bfloat16, torch.float32)):
        raise ValueError('actual full SDPA mask requires static complete physical batch geometry')
    if any(not _words(example, mask[0]) for example in mask[1:]):
        raise ValueError('actual full SDPA mask has differing per-example words or zero signs')
    allowed = torch.arange(tokens).unsqueeze(0) <= torch.arange(tokens).unsqueeze(1)
    if mask.dtype == torch.bool:
        if not _words(mask[0, 0], allowed):
            raise ValueError('boolean SDPA mask is not complete full causal')
        return ('boolean_full_causal', _sha(mask))
    permitted, blocked = mask[0, 0][allowed], mask[0, 0][~allowed]
    if not torch.equal(permitted, torch.zeros_like(permitted)):
        raise ValueError('allowed mask cells are not zero')
    if torch.isneginf(blocked).all():
        sign = 'negative_zero' if torch.signbit(permitted).all() else (
            'positive_zero' if not torch.signbit(permitted).any() else 'mixed_zero')
        # +zero/mixed-zero add can change a score's negative-zero word. Do not
        # silently grant the distinct word-preserving implicit-mask contract.
        return ('negative_infinity_full_causal_' + sign, _sha(mask))
    if (torch.equal(blocked, torch.full_like(blocked, torch.finfo(mask.dtype).min))
            and torch.signbit(permitted).all()):
        return ('finite_min_full_causal_negative_zero', _sha(mask))
    raise ValueError('actual finite SDPA mask has an unrepresented floor/zero-sign contract')


@dataclass(frozen=True)
class ModuleQKAttentionObservation:
    tokens: int
    hidden_dimension: int
    fused_layout: FusedQKVLayout
    query_caller: object
    key_caller: object
    position: object
    position_path: str
    query_norm_path: str
    key_norm_path: str
    execution: DenseAttentionExecutionContract
    return_contract: DenseAttentionReturnContract
    consumer_sha256: str
    mask_kind: str
    mask_sha256: str | None
    gqa_mode: str = 'unobserved'
    sdpa_enable_gqa: bool = False
    batch_size: int = 1
    mask_batch_size: int = 1
    mask_pattern_sha256: str | None = None

    def __post_init__(self):
        if (type(self.batch_size) is not int or self.batch_size <= 0
                or type(self.mask_batch_size) is not int or self.mask_batch_size not in (1, self.batch_size)
                or self.batch_size != 1 and self.mask_sha256 is not None and
                   (not isinstance(self.mask_pattern_sha256, str) or len(self.mask_pattern_sha256) != 64)):
            raise ValueError('module QK observation lost its complete batch/mask pattern authority')

    def provenance(self):
        result = dict(contract='actual_fused_per_head_rms_module_position_sdpa_v1',
            actual_physical_sequence_length=self.tokens, hidden_dimension=self.hidden_dimension,
            fused_layout=asdict(self.fused_layout), query_caller_sha256=self.query_caller.sha256,
            key_caller_sha256=self.key_caller.sha256, position=self.position.provenance(),
            actual_position_path=self.position_path, actual_query_norm_path=self.query_norm_path,
            actual_key_norm_path=self.key_norm_path, consumer_sha256=self.consumer_sha256,
            actual_mask_kind=self.mask_kind, actual_mask_sha256=self.mask_sha256,
            actual_gqa_mode=self.gqa_mode, actual_sdpa_enable_gqa=self.sdpa_enable_gqa,
            raw_fused_layout_and_head_norm_position_gqa_consumers_observed=True,
            actual_outer_mask_producer_observed=False, implicit_mask_equivalence_certified=False,
            native_numerical_accepted=False, public_model_accepted=False)
        if self.batch_size != 1:
            result.update(actual_physical_batch_size=self.batch_size,
                actual_mask_batch_size=self.mask_batch_size,
                per_example_mask_pattern_sha256=self.mask_pattern_sha256)
        return result


@dataclass(frozen=True)
class ModuleQKCausalBucket:
    observation: ModuleQKAttentionObservation
    producer_sha256: str
    constructor_boolean_mask_buffers: tuple

    def semantic_identity(self):
        """Frozen semantics only; EACH physical bucket still needs observation.

        Physical mask/table hashes remain in provenance and owner validation.
        This identity permits sharing immutable projection operands, not copying
        a shorter bucket's masks, tables, destinations or saved activations.
        """
        observation=self.observation
        position=observation.position
        execution=replace(observation.execution,position_provenance=())
        return (self.producer_sha256,self.constructor_boolean_mask_buffers,
            observation.hidden_dimension,observation.fused_layout,
            observation.query_caller,observation.key_caller,
            observation.position_path,observation.query_norm_path,observation.key_norm_path,
            observation.return_contract,observation.consumer_sha256,observation.mask_kind,
            observation.gqa_mode,observation.sdpa_enable_gqa,execution,
            position.head_dimension,position.helper_sha256,position.table_dtype,
            position.operators,position.query_heads,position.kv_heads,
            position.context_ceiling,position.table_attributes,
            type(position),getattr(position,'frequency_buffer',None),
            getattr(position,'frequency_sha256',None))

    def provenance(self):
        return dict(contract='actual_outer_module_qk_complete_causal_bucket_v1',
            actual_physical_sequence_length=self.observation.tokens,
            actual_outer_mask_producer_observed=True, producer_sha256=self.producer_sha256,
            constructor_boolean_mask_buffers=self.constructor_boolean_mask_buffers,
            consumer=self.observation.provenance(), two_input_value_variants_agree=True,
            implicit_mask_equivalence_certified=False, numerical_accepted=False, model_accepted=False)


class _PatternProjection(nn.Module):
    def __init__(self, tokens, width, batch_size=1):
        super().__init__()
        columns = torch.arange(width).reshape(1, 1, -1)
        rows = torch.arange(tokens).reshape(1, -1, 1)
        examples = torch.arange(batch_size).reshape(-1, 1, 1)
        self.value = (((columns * 13 + rows * 7 + examples * 29) % 241 - 120).float() / 64
            + (columns // 241).float() / 256).bfloat16()

    def forward(self, hidden_states):
        if hidden_states.shape[:2] != self.value.shape[:2] or hidden_states.dtype != torch.bfloat16:
            raise ValueError('actual fused probe receives different physical source geometry')
        return self.value


def _replace_relative(view, path, module):
    parent, _, name = path.rpartition('.')
    owner = view.get_submodule(parent) if parent else view
    if name not in owner._modules:
        raise ValueError('actual mapped consumer path is not a child module')
    owner._modules[name] = module


def observe_module_qk_attention(model, mapping, descriptor, *, tokens, attention_mask, cache_position=None,
                                batch_size=1):
    """Actual whole physical consumer, without GEMM or S*S attention execution.

    Outer producer provenance is intentionally separate. Passing a diagnostic
    mask here does not promote it into an actual model data/mask authority.
    """
    if (type(tokens) is not int or tokens < 2 or type(batch_size) is not int or batch_size <= 0
            or descriptor.attention_qk_norm != 'rms_norm'
            or not descriptor.rope.uses_rope or descriptor.rope.rotary_dimension != descriptor.head_dimension
            or mapping.query_norm_path is None or mapping.key_norm_path is None):
        raise ValueError('module QK observation requires actual complete per-head RMS/full rotary geometry')
    original = model.get_submodule(mapping.attention_path)
    q, k, dimension = descriptor.attention_heads, descriptor.kv_heads, descriptor.head_dimension
    query_original, key_original = (model.get_submodule(path) for path in
        (mapping.query_norm_path, mapping.key_norm_path))
    query_caller = observe_rms_norm_caller(query_original, hidden_width=dimension)
    key_caller = observe_rms_norm_caller(key_original, hidden_width=dimension)
    position_candidates = []
    for path, child in original.named_modules():
        if not path or any(True for _ in child.parameters()):
            continue
        signature = inspect.signature(child.forward)
        required = [p for p in signature.parameters.values() if p.default is inspect.Parameter.empty
            and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        if len(required) == 2:
            position_candidates.append((path, child))
    if len(position_candidates) != 1:
        raise ValueError('actual attention has no unique parameter-free two-input position module')
    position_path, position_original = position_candidates[0]
    cosine, sine, position = observe_module_chunk_position(position_original, query_heads=q,
        kv_heads=k, head_dimension=dimension, tokens=tokens, batch_size=batch_size)
    view = _isolated_modules(original)
    view.train()
    fused_role = mapping.projection('qkv')
    output_role = mapping.projection('o')
    if (fused_role.input_features != descriptor.hidden_size
            or fused_role.output_features != (q + 2*k)*dimension
            or output_role.input_features != q*dimension or output_role.output_features != descriptor.hidden_size):
        raise ValueError('actual fused/output projection geometry differs from this layer')
    projection = _PatternProjection(tokens, fused_role.output_features, batch_size)
    _replace_relative(view, fused_role.path.removeprefix(mapping.attention_path + '.'), projection)
    _replace_relative(view, output_role.path.removeprefix(mapping.attention_path + '.'),
                      _ShapeProjection(descriptor.hidden_size))
    norm_records, position_records = {}, []
    for role, path, caller in (('q', mapping.query_norm_path, query_caller),
                              ('k', mapping.key_norm_path, key_caller)):
        norm = view.get_submodule(path.removeprefix(mapping.attention_path + '.'))
        # META preflight has no actual affine words. Private diagnostic affine
        # probes prove the actual callable phase, never the checkpoint values.
        if norm.weight.device.type == 'meta':
            norm._parameters['weight'] = nn.Parameter(torch.linspace(-.75, .875, dimension).bfloat16(), requires_grad=False)
        def capture_norm(module, args, output, role=role, caller=caller):
            if role in norm_records or len(args) != 1:
                raise ValueError('actual head norm is not consumed exactly once')
            source = args[0]
            heads = q if role == 'q' else k
            if source.shape != (batch_size, heads, tokens, dimension) or source.dtype != torch.bfloat16:
                raise ValueError('actual norm is not after the head reshape on the last D axis')
            expected, _ = caller.host_forward(source.detach().reshape(1, batch_size*heads*tokens, dimension), module.weight)
            if not _words(output, expected.reshape_as(output)):
                raise ValueError('actual 4D head norm differs from the observed last-axis RMS graph')
            norm_records[role] = (source, output)
        norm.register_forward_hook(capture_norm)
    position_view = view.get_submodule(position_path)
    def capture_position(module, args, output):
        if position_records or len(args) != 2 or set(norm_records) != {'q', 'k'}:
            raise ValueError('actual position must follow both observed head norms exactly once')
        if not all(_words(value, norm_records[role][1]) for role, value in zip(('q', 'k'), args)):
            raise ValueError('actual norm-to-position edge includes unowned arithmetic')
        if not isinstance(output, tuple) or len(output) != 2:
            raise ValueError('actual position return is not the observed Q/K pair')
        position_records.append((args, output))
    position_view.register_forward_hook(capture_position)
    sdpa_records = []
    class Capture(TorchFunctionMode):
        def __torch_function__(self, function, types, args=(), kwargs=None):
            if function is not F.scaled_dot_product_attention:
                return function(*args, **(kwargs or {}))
            kwargs = kwargs or {}
            if sdpa_records or len(position_records) != 1:
                raise ValueError('actual module consumer must reach exactly one SDPA after position')
            query, key, value = args[:3]
            actual_mask = kwargs.get('attn_mask', args[3] if len(args) > 3 else None)
            dropout = kwargs.get('dropout_p', args[4] if len(args) > 4 else 0.)
            causal = kwargs.get('is_causal', args[5] if len(args) > 5 else False)
            scale = kwargs.get('scale', None)
            enable_gqa = kwargs.get('enable_gqa', False)
            if dropout != 0. or scale not in (None, dimension**-.5) or type(enable_gqa) is not bool:
                raise ValueError('module SDPA has unrepresented dropout or scalar phases')
            layouts = [FusedQKVLayout(order, q, k, dimension) for order in ('concat_qkv', 'kv_grouped_qkv')]
            layouts += [FusedQKVLayout('partitioned_qvk', q, k, dimension, partitions)
                for partitions in range(1, k+1) if q % partitions == 0 and k % partitions == 0]
            matches = []
            for layout in layouts:
                raw_query, raw_key, raw_value = [tensor.transpose(1, 2) for tensor in layout.split(projection.value)]
                if not (_words(raw_query, norm_records['q'][0]) and _words(raw_key, norm_records['k'][0])):
                    continue
                expected_q, expected_k = position_records[0][1]
                expected_v = raw_value
                if key.shape[1] == q and q != k:
                    expected_k = expected_k.repeat_interleave(q // k, 1)
                    expected_v = expected_v.repeat_interleave(q // k, 1)
                elif q != k and not kwargs.get('enable_gqa', False):
                    raise ValueError('actual GQA neither repeats KV nor explicitly enables GQA')
                if all(_words(a, b) for a, b in ((query, expected_q), (key, expected_k), (value, expected_v))):
                    matches.append(layout)
            if not matches:
                raise ValueError('actual fused/norm/position/GQA SDPA operands have unowned geometry or arithmetic')
            chosen = matches[0]
            if any(not all(_words(a, b) for a, b in zip(chosen.split(projection.value), other.split(projection.value)))
                   for other in matches[1:]):
                raise ValueError('actual fused layout remains ambiguous')
            # Defer the verifier's literal mask-word reads until OUTSIDE the
            # actual-caller read-only guard. Never relax that guard to permit
            # data-dependent Python branches in a model's forward.
            gqa_mode=('mha' if q==k else 'repeat_kv' if key.shape[1]==q else 'enable_gqa')
            sdpa_records.append((chosen, actual_mask, causal,gqa_mode,enable_gqa))
            return torch.zeros_like(query)
    values = dict(hidden_states=torch.zeros(batch_size, tokens, descriptor.hidden_size, dtype=torch.bfloat16),
        attention_mask=attention_mask, cache_position=torch.arange(tokens) if cache_position is None else cache_position,
        position_ids=torch.arange(tokens).reshape(1, tokens), past_key_value=None, past_key_values=None,
        output_attentions=False, use_cache=False)
    signature = inspect.signature(view.forward)
    if any(name not in values and p.default is inspect.Parameter.empty and
            p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL) for name, p in signature.parameters.items()):
        raise ValueError('actual module attention has unrepresented required inputs')
    with torch.random.fork_rng(devices=[]), torch.no_grad(), _Readonly(view), Capture():
        output = view(**{name: values[name] for name in signature.parameters if name in values})
    primary = output[0] if isinstance(output, tuple) and output else output
    if (len(sdpa_records) != 1 or not isinstance(primary, torch.Tensor)
            or primary.shape != values['hidden_states'].shape or primary.dtype != torch.bfloat16
            or isinstance(output, tuple) and any(value is not None for value in output[1:])):
        raise ValueError('actual module attention return has unowned state or shape')
    return_contract = (DenseAttentionReturnContract('tuple', len(output)) if isinstance(output, tuple)
                       else DenseAttentionReturnContract('tensor', None))
    layout, actual_mask, causal,gqa_mode,enable_gqa = sdpa_records[0]
    mask_kind, mask_sha = observe_full_sdpa_mask(actual_mask, tokens=tokens, is_causal=causal,
                                               batch_size=batch_size)
    execution = DenseAttentionExecutionContract('sdpa', (), dimension**-.5, torch.bfloat16, None, None,
        position_provenance=tuple(position.provenance().items()))
    function = inspect.unwrap(getattr(original.forward, '__func__', original.forward))
    observation = ModuleQKAttentionObservation(tokens, descriptor.hidden_size, layout, query_caller, key_caller,
        position, mapping.attention_path + '.' + position_path, mapping.query_norm_path, mapping.key_norm_path,
        execution, return_contract, hashlib.sha256(inspect.getsource(function).encode()).hexdigest(),
        mask_kind, mask_sha,gqa_mode,enable_gqa,batch_size,
        1 if actual_mask is None else actual_mask.shape[0],
        None if batch_size == 1 or actual_mask is None else _sha(actual_mask[:1]))
    return cosine, sine, observation


def observe_module_qk_causal_buckets(model, canonical, *, tokens, batch_size=1):
    """Real outer training caller/mask producer; no full weight or score load.

    Observe all complete physical masks first, OUTSIDE the inner consumer
    verification contexts. No device admission and no implicit-mask exemption.
    """
    from .dense_external_mask import _AllMasksObserved, _FrozenMaskFlow, _LiteralConstants, _producer_identity
    if (type(tokens) is not int or tokens < 2 or type(batch_size) is not int or batch_size <= 0
            or not canonical.mapping.layers):
        raise ValueError('module causal buckets require complete actual physical geometry')
    embedding = model.get_submodule(canonical.mapping.embedding_path)
    if not isinstance(embedding, nn.Embedding) or embedding.weight.shape[1] != canonical.architecture.hidden_size:
        raise ValueError('module mask producer needs its actual mapped embedding geometry')
    producer = _producer_identity(model, canonical)
    tables = []
    # The actual constructor's frozen boolean upper-triangle buffer is static
    # ONLY after all words are proved. Never mark arbitrary model buffers static.
    for path, value in model.named_buffers():
        if (value.device.type == 'cpu' and value.dtype == torch.bool and value.ndim == 2
                and value.shape[0] == value.shape[1] and value.shape[0] >= tokens):
            expected = torch.triu(torch.ones_like(value), diagonal=1)
            if _words(value, expected):
                tables.append((path, _sha(value)))
    variants = []
    for variant in (0, 1):
        view = _isolated_modules(model)
        view.train()
        ids = (torch.arange(batch_size*tokens).reshape(batch_size, tokens) * variant) % embedding.weight.shape[0]
        physical_mask = torch.ones_like(ids)
        flow = _FrozenMaskFlow(view, ids, physical_mask)
        for path, checksum in tables:
            value = view.get_buffer(path)
            if _sha(value) != checksum:
                raise ValueError('constructor causal buffer words changed')
            flow.remember(value, False)
        records = {}
        class EmbeddingProbe(nn.Module):
            def forward(self, indices):
                if indices.shape != (batch_size, tokens):
                    raise ValueError('actual outer embedding sees a different physical token geometry')
                result = (indices.float() % 5 / 8).bfloat16().unsqueeze(-1).expand(
                    batch_size, tokens, canonical.architecture.hidden_size).contiguous()
                flow.remember(result, True)
                return result
        _replace_relative(view, canonical.mapping.embedding_path, EmbeddingProbe())
        class BlockProbe(nn.Module):
            def __init__(self, mapping):
                super().__init__()
                self.mapping = mapping
                self.signature = inspect.signature(model.get_submodule(mapping.path).forward)
                self.original = _isolated_modules(model.get_submodule(mapping.path))

            def __getattr__(self, name):
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    original = super().__getattr__('original')
                    value = getattr(original, name)
                    if value is None or type(value) in (str, int, float, bool):
                        return value
                    raise AttributeError('unrepresented outer block structural attribute')

            def forward(self, *args, **kwargs):
                values = self.signature.bind_partial(*args, **kwargs).arguments
                source, mask = values.get('hidden_states'), values.get('attention_mask')
                if (not isinstance(source, torch.Tensor) or source.shape != (batch_size, tokens, canonical.architecture.hidden_size)
                        or source.dtype != torch.bfloat16 or self.mapping.index in records):
                    raise ValueError('actual outer caller visits a different/repeated module block geometry')
                if mask is not None and flow.info(mask)[0]:
                    raise ValueError('actual outer mask has unowned/value-dependent lineage')
                position = values.get('cache_position')
                if position is not None and flow.info(position)[0]:
                    raise ValueError('actual outer cache position has value-dependent lineage')
                records[self.mapping.index] = (mask, position)
                if self.mapping.index == len(canonical.mapping.layers)-1:
                    raise _AllMasksObserved()
                flow.remember(source, True)
                return (source,)
        for mapping in canonical.mapping.layers:
            _replace_relative(view, mapping.path, BlockProbe(mapping))
        try:
            with torch.random.fork_rng(devices=[]), torch.no_grad(), flow, _LiteralConstants(flow):
                view(input_ids=ids, attention_mask=physical_mask, use_cache=False, output_attentions=False)
        except _AllMasksObserved:
            pass
        if set(records) != set(range(len(canonical.mapping.layers))):
            raise ValueError('actual outer producer failed to visit every mapped layer')
        results = {}
        for mapping in canonical.mapping.layers:
            mask, position = records[mapping.index]
            cosine, sine, observation = observe_module_qk_attention(model, mapping,
                canonical.architecture.for_layer(mapping.index), tokens=tokens,
                attention_mask=mask, cache_position=position, batch_size=batch_size)
            results[mapping.index] = (cosine, sine, ModuleQKCausalBucket(observation, producer, tuple(tables)))
        variants.append(results)
    if any(variants[0][index][2] != variants[1][index][2] or
           not all(_words(a, b) for a, b in zip(variants[0][index][:2], variants[1][index][:2]))
           for index in variants[0]):
        raise ValueError('actual module causal bucket depends on input token values')
    for path, checksum in tables:
        if _sha(model.get_buffer(path)) != checksum:
            raise ValueError('actual source causal buffer was modified')
    return variants[0]

"""Actual frozen-bias baddbmm caller/consumer, not ordinary eager admission.

Observe actual block -> attention arguments at the COMPLETE physical bucket;
intercept its first full-size score before any S*S score allocation. A separate
two-token actual consumer establishes result/softmax/probability boundaries.
No checkpoint/activation/ALiBi-name routing, guessed slopes or model mutation.
CPU baddbmm and qualified compiled baddbmm have different recorded boundaries;
this observation is NOT a numerical or native executor acceptance claim.
"""
from dataclasses import dataclass
from contextlib import nullcontext
import inspect
import math

import torch
from torch import nn
from torch.nn import functional as F

from .dense_attention_semantics import (_ExecutionObservation, _ObserveExecutionSDPA,
    _ConstantProjection, _AttentionObserved)
from .dense_external_mask import (_FrozenMaskFlow, _LiteralConstants,
    _full_additive_contract, _AdditiveConsumer)
from .dense_frozen_block_inputs import DenseFrozenBlockInputPlan, _words_sha256
from .dense_input_edges import _isolated_modules


class _CapturedAttention(BaseException):
    pass


class _AttentionCall(nn.Module):
    def __init__(self, signature):
        super().__init__()
        self.signature, self.arguments = signature, None

    def forward(self, *args, **kwargs):
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        self.arguments = dict(bound.arguments)
        raise _CapturedAttention()


def _attention_arguments(model, canonical, mapping, plan):
    """Run real block prefix, not assume block arguments are passed unchanged."""
    view = _isolated_modules(model.get_submodule(mapping.path))
    view.train()
    if not mapping.attention_path.startswith(mapping.path+'.'):
        raise ValueError('baddbmm caller needs its actual mapped attention child')
    relative = mapping.attention_path[len(mapping.path)+1:]
    parent, _, attribute = relative.rpartition('.')
    owner = view.get_submodule(parent) if parent else view
    attention = _AttentionCall(inspect.signature(model.get_submodule(mapping.attention_path).forward))
    owner._modules[attribute] = attention
    hidden = torch.zeros(plan.batch_size, plan.tokens, canonical.architecture.hidden_size, dtype=torch.bfloat16)
    ids = torch.zeros(plan.batch_size, plan.tokens, dtype=torch.int64)
    mask = torch.ones_like(ids)
    flow = _FrozenMaskFlow(view, ids, mask)
    flow.remember(hidden, True)
    arguments = dict(hidden_states=hidden)
    for name, (kind, value) in dict(plan.bindings)[mapping.index]:
        actual = plan.tables[value][1] if kind == 'table' else value
        arguments[name] = actual
        if isinstance(actual, torch.Tensor):
            flow.remember(actual, False)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad(), flow, _LiteralConstants(flow):
            view(**arguments)
    except _CapturedAttention:
        pass
    if attention.arguments is None:
        raise ValueError('actual baddbmm block did not reach its mapped attention')
    static = {}
    for name, value in attention.arguments.items():
        if name in ('hidden_states', 'residual'):
            if not isinstance(value, torch.Tensor) or value.shape != hidden.shape or value.dtype != hidden.dtype:
                raise ValueError('actual baddbmm caller changes the represented dynamic input geometry')
            continue  # Norm/skip ownership is independently observed.
        if isinstance(value, torch.Tensor):
            if flow.info(value)[0] or value.requires_grad or value.device.type != 'cpu':
                raise ValueError('actual baddbmm side operand is not a frozen producer value')
            static[name] = value.detach().clone()
        elif value is None or type(value) in (bool, int, float, str):
            static[name] = value
        elif value in ({}, ()):
            continue
        else:
            raise ValueError('actual baddbmm caller has unrepresented mutable/cache operands')
    return static


class _FirstBaddbmm(BaseException):
    pass


class _FullConsumerObserved(BaseException):
    pass


class _BaddbmmProjection(_ConstantProjection):
    def forward(self, hidden):
        value = super().forward(hidden)
        # Structural ones stand for runtime projection values, not constants.
        self.observer.flow.remember(value, True)
        return value


class _BaddbmmExecution(_ExecutionObservation):
    def __init__(self, flow, *, stop_first):
        super().__init__()
        self.flow, self.stop_first = flow, stop_first
        self.epilogue = None
        self.bias = None
        self.mask_consumer = None

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if str(function) == 'aten.select.int' and self.tags.get(id(args[0])) == 'qkv':
            source, dimension, index = args
            if (source.ndim != 5 or dimension % source.ndim != source.ndim-2
                    or source.shape[-2] != 3 or index not in (0, 1, 2)):
                raise ValueError('baddbmm fused projection has an unrepresented feature selection')
            # Actual packed triplet selector only; its component layout is
            # independently qualified before any native projection admission.
            return self.tag(function(*args, **(kwargs or {})), 'qkv')
        if str(function) != 'aten.baddbmm.default':
            return super().__torch_dispatch__(function, types, args, kwargs)
        kwargs = kwargs or {}
        if self.first_score is not None or len(args) != 3:
            raise ValueError('attention needs one actual first baddbmm score')
        bias, query, key = args
        alpha, beta = kwargs.get('alpha', 1), kwargs.get('beta', 1)
        if (any(type(value) not in (int, float) or not math.isfinite(value) for value in (alpha, beta))
                or alpha <= 0 or any(value.dtype != torch.bfloat16 for value in (bias, query, key))
                or self.flow.info(bias)[0] or bias.requires_grad
                or self.tags.get(id(query)) not in ('q', 'qkv') or self.tags.get(id(key)) not in ('k', 'qkv')
                or self.query_operations):
            raise ValueError('baddbmm needs actual raw BF16 Q/K and its frozen typed epilogue')
        self.first_score = (query, key)
        self.bias = bias.detach().clone()
        self.epilogue = (float(alpha), float(beta))
        if self.stop_first:
            raise _FirstBaddbmm()
        result = function(*args, **kwargs)
        self.score_output_dtype = result.dtype
        self.tag(result, 'scores')
        if self.mask_consumer is not None:
            self.mask_consumer.score_dtype = result.dtype
            self.mask_consumer.tag(result, 'score')
        return result


class _MetadataBaddbmm(_BaddbmmExecution):
    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if (str(function) == 'aten.bmm.default' and self.first_score is not None
                and self.tags.get(id(args[0])) == 'probability'):
            self.probability_dtype = args[0].dtype
            raise _FullConsumerObserved()
        return super().__torch_dispatch__(function, types, args, kwargs)


class _MetadataAdditiveConsumer(_AdditiveConsumer):
    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if str(function) == 'prim.device.default':
            # FakeTensor requests metadata while reshaping. No value operation
            # or tensor lineage is introduced by this device query.
            return function(*args, **(kwargs or {}))
        return super().__torch_dispatch__(function, types, args, kwargs)


class _MetadataObserveSDPA(_ObserveExecutionSDPA):
    def __init__(self, observer, namespace, expected_dropout):
        super().__init__(observer, namespace)
        self.expected_dropout = expected_dropout

    def __torch_function__(self, function, types, args=(), kwargs=None):
        if function is F.dropout:
            kwargs = kwargs or {}
            probability = kwargs.get('p', args[1] if len(args)>1 else .5)
            training = kwargs.get('training', args[2] if len(args)>2 else True)
            inplace = kwargs.get('inplace', args[3] if len(args)>3 else False)
            if training and probability != 0:
                source = kwargs.get('input', args[0] if args else None)
                site = self.expected_dropout
                if (inplace or self.observer.tags.get(id(source)) != 'probability'
                        or self.observer.probability_dropout is not None or site is None
                        or probability != site.probability or source.dtype != site.dtype):
                    raise ValueError('full baddbmm probability dropout differs from its actual tiny consumer')
                # Reuse the REAL tiny-call scalar contract. Constructing its
                # BF16 keep word inside FakeTensor would demand a data read.
                self.observer.probability_dropout = site
                return self.observer.tag(source.clone(), 'probability')
        return super().__torch_function__(function, types, args, kwargs)


def _require_mask_consumer(consumer):
    if (consumer.adds != 1 or consumer.softmax != 1 or consumer.clamps != 0
            or consumer.pre_mask_scales or consumer.post_mask_scales):
        raise ValueError('actual baddbmm mask consumer must be one unscaled additive softmax')


def _full_consumer_metadata(original, descriptor, attributes, static, tokens, tiny, layer,*,batch_size=1):
    """Observe full score-to-mask-to-P@V lineage without allocating S*S scores.

    Full CPU prefix proves actual raw Q/K and frozen bias words. Tiny real CPU
    consumer proves arithmetic types. This THIRD actual metadata call prevents
    extrapolating tiny-mask usage across a geometry-dependent Python branch.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad(), FakeTensorMode(allow_non_fake_inputs=True) as fake:
            view = _isolated_modules(original)
            view.train()
            private = {}
            for module in view.modules():
                for name, value in module._parameters.items():
                    if value is not None and id(value) not in private:
                        private[id(value)] = nn.Parameter(fake.from_tensor(value), requires_grad=value.requires_grad)
                module._parameters = {name: None if value is None else private[id(value)]
                    for name, value in module._parameters.items()}
                module._buffers = {name: None if value is None else fake.from_tensor(value)
                    for name, value in module._buffers.items()}
            hidden = torch.zeros(batch_size, tokens, descriptor.hidden_size, dtype=torch.bfloat16)
            flow = _FrozenMaskFlow(view, torch.zeros(batch_size, tokens, dtype=torch.int64),
                torch.ones(batch_size, tokens, dtype=torch.int64))
            flow.remember(hidden, True)
            observer = _MetadataBaddbmm(flow, stop_first=False)
            for role, path in attributes.items():
                parent, _, attribute = path.rpartition('.')
                owner = view.get_submodule(parent) if parent else view
                width = ((descriptor.attention_heads+2*descriptor.kv_heads)*descriptor.head_dimension if role == 'qkv'
                    else (descriptor.attention_heads if role == 'q' else descriptor.kv_heads)*descriptor.head_dimension)
                owner._modules[attribute] = _BaddbmmProjection(width, role, observer)
            arguments = dict(hidden_states=hidden, residual=hidden)
            for name, value in static.items():
                if isinstance(value, torch.Tensor):
                    value = fake.from_tensor(value)
                    flow.remember(value, False)
                arguments[name] = value
            observer.mask_consumer = _MetadataAdditiveConsumer(arguments['attention_mask'])
            completed = False
            try:
                with flow, _LiteralConstants(flow), observer.mask_consumer, observer, _MetadataObserveSDPA(
                        observer, f'decoder.layer.{layer}.attention', tiny.probability_dropout):
                    view(**arguments)
            except _FullConsumerObserved:
                completed = True
            _require_mask_consumer(observer.mask_consumer)
            if (not completed or observer.epilogue != tiny.epilogue
                    or observer.query_operations != tiny.query_operations
                    or observer.score_operations != tiny.score_operations
                    or observer.score_output_dtype != tiny.score_output_dtype
                    or observer.softmax_input_dtype != tiny.softmax_input_dtype
                    or observer.softmax_output_dtype != tiny.softmax_output_dtype
                    or observer.probability_dtype != tiny.probability_dtype
                    or observer.probability_dropout != tiny.probability_dropout):
                raise ValueError('actual full baddbmm consumer differs from its tiny arithmetic boundaries')
    except Exception as error:
        raise ValueError('actual full baddbmm mask/consumer geometry is not represented') from error


@dataclass(frozen=True)
class DenseBaddbmmAttentionObservation:
    physical_tokens: int
    query_heads: int
    kv_heads: int
    head_dimension: int
    alpha: float
    beta: float
    bias: torch.Tensor
    bias_sha256: str
    producer_sha256: str
    arithmetic: object
    mask_contract: object
    compiled_frozen_product: object=None
    batch_size: int=1

    def provenance(self):
        result=dict(contract='actual_frozen_baddbmm_attention_consumer_v1', physical_tokens=self.physical_tokens,
            query_heads=self.query_heads, kv_heads=self.kv_heads, logical_head_dimension=self.head_dimension,
            alpha=self.alpha, beta=self.beta, bias_shape=tuple(self.bias.shape), bias_dtype=str(self.bias.dtype),
            bias_sha256=self.bias_sha256, producer_sha256=self.producer_sha256,
            post_score_arithmetic=self.arithmetic.provenance(), mask=self.mask_contract.provenance(),
            score_construction='actual_baddbmm_not_post_qk_scalar_phase', native_accepted=False,
            numerical_reference_contract='UNKNOWN until separately qualified; CPU fused and compiled BF16 phase contracts are not interchangeable')
        if self.compiled_frozen_product is not None:
            result['compiled_static_FP32_product']=self.compiled_frozen_product.identity()
        if self.batch_size!=1:
            result['physical_batch_size']=self.batch_size
        return result

    def requires_bounded_eager(self):
        raise ValueError('baddbmm epilogue cannot borrow an ordinary eager score owner')


def observe_dense_baddbmm_attention(model, canonical, *, layer, frozen_inputs):
    # A config-only position default can say "standard" even when the actual
    # callable has no rotary consumer. Raw Q/K lineage and complete geometry
    # below, NOT that default or a family label, establish this observation.
    if (not isinstance(frozen_inputs, DenseFrozenBlockInputPlan)
            or not 0 <= layer < len(canonical.mapping.layers)):
        raise ValueError('baddbmm observation requires actual unrotated frozen bucket inputs')
    frozen_inputs.validate_integrity()
    batch_size=frozen_inputs.batch_size
    descriptor, mapping = canonical.architecture.for_layer(layer), canonical.mapping.layers[layer]
    static = _attention_arguments(model, canonical, mapping, frozen_inputs)
    original = model.get_submodule(mapping.attention_path)
    attributes = {projection.role: projection.path[len(mapping.attention_path)+1:]
        for projection in mapping.projections if projection.role in ('q', 'k', 'v', 'qkv')
        and projection.path.startswith(mapping.attention_path+'.')}
    if set(attributes) not in ({'q', 'k', 'v'}, {'qkv'}):
        raise ValueError('baddbmm requires actual mapped separate or fused projection roles')
    observations = []
    for tokens in (frozen_inputs.tokens, 2):
        view = _isolated_modules(original)
        view.train()
        hidden = torch.zeros(batch_size, tokens, descriptor.hidden_size, dtype=torch.bfloat16)
        flow = _FrozenMaskFlow(view, torch.zeros(batch_size, tokens, dtype=torch.int64), torch.ones(batch_size, tokens, dtype=torch.int64))
        flow.remember(hidden, True)
        observer = _BaddbmmExecution(flow, stop_first=tokens != 2)
        for role, path in attributes.items():
            parent, _, attribute = path.rpartition('.')
            owner = view.get_submodule(parent) if parent else view
            width = ((descriptor.attention_heads+2*descriptor.kv_heads)*descriptor.head_dimension if role == 'qkv'
                else (descriptor.attention_heads if role == 'q' else descriptor.kv_heads)*descriptor.head_dimension)
            owner._modules[attribute] = _BaddbmmProjection(width, role, observer)
        arguments = dict(hidden_states=hidden, residual=hidden)
        for name, value in static.items():
            if isinstance(value, torch.Tensor) and tokens == 2:
                if value.shape == (batch_size, 1, frozen_inputs.tokens, frozen_inputs.tokens):
                    value = value[:, :, :2, :2].clone()
                elif value.ndim == 3 and value.shape[1:] == (1, frozen_inputs.tokens):
                    value = value[..., :2].clone()
                elif value.shape == (frozen_inputs.tokens,):
                    value = value[:2].clone()
                else:
                    raise ValueError('baddbmm tiny consumer has an unrepresented frozen prefix geometry')
            arguments[name] = value
            if isinstance(value, torch.Tensor):
                flow.remember(value, False)
        if tokens == 2:
            mask = arguments.get('attention_mask')
            if not isinstance(mask, torch.Tensor):
                raise ValueError('baddbmm requires its actual complete external causal mask')
            observer.mask_consumer = _AdditiveConsumer(mask)
        try:
            with torch.random.fork_rng(devices=[]), torch.no_grad(), flow, _LiteralConstants(flow), (
                    observer.mask_consumer or nullcontext()), observer, _ObserveExecutionSDPA(
                    observer, f'decoder.layer.{layer}.attention'):
                view(**arguments)
        except (_FirstBaddbmm, _AttentionObserved):
            pass
        if observer.epilogue is None or observer.first_score is None:
            raise ValueError('actual attention did not expose its first baddbmm score')
        query, key = observer.first_score
        if (query.shape != (batch_size*descriptor.attention_heads, tokens, descriptor.head_dimension)
                or key.shape != (batch_size*descriptor.attention_heads, descriptor.head_dimension, tokens)
                or observer.bias.shape != (batch_size*descriptor.attention_heads, 1, tokens)
                or not torch.equal(query, torch.ones_like(query)) or not torch.equal(key, torch.ones_like(key))):
            raise ValueError('actual baddbmm raw projection/bias geometry is not represented')
        observations.append(observer)
    full, tiny = observations
    arithmetic = tiny.contract
    _require_mask_consumer(tiny.mask_consumer)
    if (arithmetic is None or full.epilogue != tiny.epilogue or arithmetic.query_scale_operations
            or arithmetic.score_scale_operations or arithmetic.score_output_dtype != torch.bfloat16
            or arithmetic.softmax_input_dtype != torch.float32 or arithmetic.softmax_output_dtype != torch.float32
            or arithmetic.probability_dtype != torch.bfloat16):
        raise ValueError('actual baddbmm result/softmax/probability boundaries are not represented')
    _full_consumer_metadata(original, descriptor, attributes, static, frozen_inputs.tokens, tiny, layer,batch_size=batch_size)
    # This separate actual frozen mask is not inferred from a config window or
    # two-token prefix. Its complete words must be the represented causal band.
    mask = static.get('attention_mask')
    if mask is None:
        raise ValueError('baddbmm requires its actual complete external causal mask')
    mask_contract = _full_additive_contract(mask, tokens=frozen_inputs.tokens, expected_window=None,
        producer_sha256=frozen_inputs.producer_sha256,batch_size=batch_size)
    from dataclasses import replace
    mask_contract = replace(mask_contract, score_mask_operation='additive', clamp_min=None, mask_after_phase=0)
    from .dense_compiled_frozen_bias import actual_product_for
    product=actual_product_for(frozen_inputs,full.bias) if frozen_inputs.compiled_products else None
    return DenseBaddbmmAttentionObservation(frozen_inputs.tokens, descriptor.attention_heads, descriptor.kv_heads,
        descriptor.head_dimension, *full.epilogue, full.bias, _words_sha256(full.bias),
        frozen_inputs.producer_sha256, arithmetic, mask_contract,product,batch_size=batch_size)

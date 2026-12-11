"""Actual semantic admission for the explicit typed phased numerical family.

Read-only tiny structural probes and complete physical mask observations, not
full CPU model arithmetic or checkpoint-name dispatch. Marker geometry is an
explicit qualified compiler contract; it is never guessed from a model label.
"""
from dataclasses import dataclass
import inspect
import json
import os
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from .dense_input_edges import observe_dense_input_edges
from .dense_mixed_sequential_block import MixedSequentialContract
from .dense_phased_dropout import (
    PhasedDropoutPlan, PhasedDropoutSite, SeedPhase, PhasedSeedRegime, RegimePhasedDropoutPlan)
from .dense_phased_sequential_plan import PhasedSequentialExecutionPlan

ENVIRONMENT = 'TT_FINETUNE_DENSE_PHASED_DROPOUT_SCHEDULE'
CONTRACT = 'compiled_tt_typed_phased_separate_sequential_affine_v1'


@dataclass(frozen=True)
class PhasedSequentialSchedule:
    root_seed: int
    markers_per_microstep: int
    phases: tuple
    regimes: tuple = ()

    def __post_init__(self):
        # Reuse all integer/order bounds from the real stochastic plan.
        sites = tuple(PhasedDropoutSite(p.identity, p.identity, 0, .1, (1, 32, 32), 'bf16') for p in self.phases)
        self.build_plan(sites)
        if tuple(p.identity for p in self.phases) != ('input', 'decoder'):
            raise ValueError('phased sequential schedule requires explicit input and decoder phases')

    def build_plan(self, sites):
        if not isinstance(self.regimes, tuple):
            raise ValueError('phased schedule regimes must be explicit immutable metadata')
        args = (self.root_seed, self.markers_per_microstep, self.phases, sites)
        return RegimePhasedDropoutPlan(*args, self.regimes) if self.regimes else PhasedDropoutPlan(*args)


def requested_phased_sequential_schedule():
    raw = os.environ.get(ENVIRONMENT)
    if raw is None:
        from native_engine.source_rng import requested_schedule
        selected = requested_schedule('input_decoder')
        if selected is None:
            return None
        raw = json.dumps(selected)
    if os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY', 'auto') != 'original_tt':
        raise ValueError('phased sequential replay requires the explicit original_tt numerical family')
    if os.environ.get('TT_FINETUNE_DENSE_COMPILED_DROPOUT_SCHEDULE') is not None:
        raise ValueError('one-phase and phased stochastic schedules cannot both own one execution')
    try:
        value = json.loads(raw)
        if (not isinstance(value, dict) or set(value) not in (
                {'root_seed', 'markers_per_microstep', 'phases'}, {'root_seed', 'markers_per_microstep', 'phases', 'regimes'})
                or not isinstance(value['phases'], list)
                or any(not isinstance(p, dict) or set(p) != {'identity', 'markers_before'} for p in value['phases'])):
            raise ValueError('phased schedule requires exact root, marker and phase fields')
        regimes = []
        if 'regimes' in value:
            if not isinstance(value['regimes'], list):
                raise ValueError('phased regimes must be an explicit ordered list')
            for regime in value['regimes']:
                if (not isinstance(regime, dict) or set(regime) != {'start_microstep', 'markers_per_microstep', 'phases'}
                        or not isinstance(regime['phases'], list)
                        or any(not isinstance(p, dict) or set(p) != {'identity', 'markers_before', 'reservations_before'}
                            for p in regime['phases'])):
                    raise ValueError('phased regime requires exact transition, stride and reservation-phase fields')
                regimes.append(PhasedSeedRegime(regime['start_microstep'], regime['markers_per_microstep'],
                    tuple(SeedPhase(p['identity'], p['markers_before']) for p in regime['phases']),
                    tuple(p['reservations_before'] for p in regime['phases'])))
        return PhasedSequentialSchedule(value['root_seed'], value['markers_per_microstep'],
            tuple(SeedPhase(**p) for p in value['phases']), tuple(regimes))
    except (TypeError, KeyError, ValueError) as error:
        raise ValueError('invalid explicit phased sequential schedule: ' + str(error)) from error


def _require_direct_erf_gelu(model, mapping, hidden, *, batch_size=1):
    """Observe the actual up -> F.gelu(none) -> down value lineage.

    Existing structural stubs remove weights/attention, but leave the real
    direct-FC caller/activation operations in place. An activation label alone
    is not enough; casts, extra arithmetic or activation dropout fail closed.
    """
    from .dense_block_observation import _build_dense_block_probe
    # The direct sequential block returns its regular tuple; no fabricated
    # attention result schema is needed for this already observed caller.
    if mapping.mlp_path and mapping.mlp_path != mapping.path:
        raise ValueError('phased sequential activation needs its actual direct ordinary FC caller')
    view, trace, dropout = _build_dense_block_probe(model, mapping, dropout_namespace='phased.activation')
    up = view.get_submodule(mapping.projection('mlp_up').path.removeprefix(mapping.path+'.'))
    down = view.get_submodule(mapping.projection('mlp_down').path.removeprefix(mapping.path+'.'))
    produced, consumed, calls = [], [], []
    handles = [up.register_forward_hook(lambda _m, _a, result: produced.append(result)),
        down.register_forward_pre_hook(lambda _m, args: consumed.append(args[0]))]
    class Gelu(TorchFunctionMode):
        def __torch_function__(self, function, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            result = function(*args, **kwargs)
            if function is F.gelu:
                approximation = kwargs.get('approximate', args[1] if len(args) > 1 else 'none')
                calls.append((args[0], result, approximation))
            return result
    source = trace.tagged(torch.zeros(batch_size, 2, hidden, dtype=torch.bfloat16), ('input',))
    values = dict(hidden_states=source, attention_mask=None, encoder_hidden_states=None,
        layer_head_mask=None, cross_attn_layer_head_mask=None, past_key_value=None,
        use_cache=False, output_attentions=False)
    signature = inspect.signature(view.forward)
    try:
        missing = [n for n, p in signature.parameters.items() if p.default is inspect.Parameter.empty
            and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL) and n not in values]
        if missing:
            raise ValueError('phased direct activation has unrepresented required caller inputs')
        with torch.random.fork_rng(devices=[]), torch.no_grad(), trace, dropout, Gelu():
            view(**{n: values[n] for n in signature.parameters if n in values})
    finally:
        for handle in handles:
            handle.remove()
    if (len(produced) != 1 or len(consumed) != 1 or len(calls) != 1
            or calls[0][0] is not produced[0] or calls[0][1] is not consumed[0] or calls[0][2] != 'none'):
        raise ValueError('actual direct MLP is not the represented unmodified erf-GELU consumer')
    if batch_size != 1:
        return tuple((site.probability, dropout.operand_shapes[site.identity]) for site in dropout.sites)


def _require_batch_head_order(model, mapping, descriptor, batch_size, probability):
    """Observe example/head order through the actual short eager caller."""
    from .dense_input_edges import _isolated_modules

    attention = _isolated_modules(model.get_submodule(mapping.attention_path))
    attention.train()
    heads, width = descriptor.attention_heads, descriptor.head_dimension
    hidden_shape = (batch_size, 2, descriptor.hidden_size)
    generator = torch.Generator(device='cpu').manual_seed(0)
    projected = {}
    for role in ('q', 'k', 'v', 'o'):
        path = mapping.projection(role).path.removeprefix(mapping.attention_path + '.')
        parent, _, name = path.rpartition('.')
        owner = attention.get_submodule(parent) if parent else attention
        replacement = torch.nn.Identity()
        if role != 'o':
            value = torch.rand(hidden_shape, generator=generator).bfloat16()
            projected[role] = value
            replacement.register_forward_hook(lambda _module, _args, _value, words=value: words.clone())
        owner._modules[name] = replacement

    def groups(value):
        return value.reshape(batch_size, 2, heads, width).transpose(1, 2).reshape(-1, 2, width)

    query = groups(projected['q'] * width**-.5)
    key, value = groups(projected['k']).transpose(1, 2), groups(projected['v'])
    floor = torch.finfo(torch.bfloat16).min
    mask = torch.zeros(batch_size, 1, 2, 2, dtype=torch.bfloat16)
    mask[:, 0, 0, 1] = floor
    mask[1::2, 0, 1, 1] = floor
    scores = torch.bmm(query, key).reshape(batch_size, heads, 2, 2)
    probabilities = torch.maximum(scores + mask, mask.new_tensor(floor)).reshape(-1, 2, 2).softmax(-1)
    expected = torch.bmm(probabilities, value).reshape(batch_size, heads, 2, width).transpose(1, 2)
    expected = expected.reshape(hidden_shape)

    def same_words(left, right):
        return (isinstance(left, torch.Tensor) and left.shape == right.shape and left.dtype == right.dtype
                and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))

    class Probe(TorchFunctionMode):
        products = 0
        dropout = None

        def __torch_function__(self, function, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if function in (torch.bmm, torch.Tensor.bmm):
                operands = ((query, key), (self.dropout, value))
                if (self.products >= len(operands)
                        or any(target is None or not same_words(actual, target)
                               for actual, target in zip(args[:2], operands[self.products], strict=True))):
                    raise ValueError('phased attention changed its actual example/head product order')
                self.products += 1
            if function is F.dropout:
                source = kwargs.get('input', args[0] if args else None)
                rate = kwargs.get('p', args[1] if len(args) > 1 else .5)
                training = kwargs.get('training', args[2] if len(args) > 2 else True)
                inplace = kwargs.get('inplace', args[3] if len(args) > 3 else False)
                if (not training or inplace or rate != probability or self.products != 1
                        or self.dropout is not None or not same_words(source, probabilities)):
                    raise ValueError('phased probability dropout changed its actual flattened example/head order')
                self.dropout = source.clone()
                return self.dropout
            return function(*args, **kwargs)

    with torch.random.fork_rng(devices=[]), torch.no_grad(), Probe() as probe:
        result = attention(hidden_states=torch.zeros(hidden_shape, dtype=torch.bfloat16),
                           attention_mask=mask, output_attentions=False)
    result = result[0] if isinstance(result, tuple) else result
    if probe.products != 2 or probe.dropout is None or not same_words(result, expected):
        raise ValueError('phased attention changed its actual example/head return order')


def observe_phased_sequential_profile(model, canonical, *, sequence_buckets, schedule=None, budget_bytes=None,
                                      batch_size=1, attention_memory_policy=None):
    from .dense_two_axis_phased_attention import selected_policy, ENVIRONMENT as ATTENTION_POLICY_ENV, LEGACY, COMPACT
    from peft.tuners.lora.layer import Linear
    from tt_finetune.integration.stable_layer_norm import StableLayerNorm
    from .dense_external_mask import observe_dense_external_masks
    from .dense_ordinary_layer import DenseOrdinaryLayer
    from .dense_dropout import DenseDropoutController
    from .dense_promoted_observation import observe_promoted_plain_output
    from .dense_promoted_profile import promoted_memory_estimate
    from .execution_planner import HardwareCapabilities
    schedule = requested_phased_sequential_schedule() if schedule is None else schedule
    if not isinstance(schedule, PhasedSequentialSchedule):
        raise ValueError('phased sequential profile requires an explicit qualified marker schedule')
    buckets = tuple(sorted(set(sequence_buckets)))
    if not buckets or any(type(s) is not int or s <= 0 or s % 32 for s in buckets):
        raise ValueError('phased profile needs actual tiled physical buckets')
    configured_policy = selected_policy()
    policy = configured_policy if attention_memory_policy is None else attention_memory_policy
    if ATTENTION_POLICY_ENV in os.environ and configured_policy != policy:
        raise ValueError('phased observation conflicts with the configured attention memory policy')
    if (type(batch_size) is not int or batch_size <= 0 or policy not in (LEGACY, COMPACT)
            or batch_size != 1 and policy != COMPACT):
        raise ValueError('phased batches require actual batch geometry and the compact attention owner')
    batch_kwargs = dict(batch_size=batch_size) if batch_size != 1 else {}
    # Only actual ordinary PEFT Linear callers. A compatible shape is not
    # permission to substitute Conv1D/fused/reimplemented affine semantics.
    for p in canonical.projections:
        module = model.get_submodule(p.path)
        if (type(module) is not Linear or type(module.get_base_layer()) is not torch.nn.Linear
                or getattr(module.forward, '__func__', None) is not Linear.forward
                or getattr(module.get_base_layer().forward, '__func__', None) is not torch.nn.Linear.forward
                or module.fan_in_fan_out):
            raise ValueError('phased profile needs actual unmodified PEFT standard Linear callers')
    norms = [canonical.final_norm] + [n for layer in canonical.layers for n in (layer.input_norm, layer.post_norm)]
    for norm in norms:
        if norm is None:
            raise ValueError('phased profile requires its actual affine normalization state')
        module = model.get_submodule(norm.path)
        if (type(module) not in (torch.nn.LayerNorm, StableLayerNorm)
                or getattr(module.forward, '__func__', None) not in (torch.nn.LayerNorm.forward, StableLayerNorm.forward)):
            raise ValueError('phased profile has an unrepresented affine norm callable')
    probe = DenseDropoutController(seed=0)
    inputs, rng, contracts, masks, observations = {}, {}, {}, {}, []
    for tokens in buckets:
        inputs[tokens] = observe_dense_input_edges(model, canonical, sequence_length=tokens,
            dropout_namespace='phased.input', **batch_kwargs)
        input_plan = inputs[tokens]
        if input_plan.tree[:2] != ('dropout', 0) or len(input_plan.dropout_sites) != 1:
            raise ValueError('phased profile requires one actual outer frozen-input dropout')
        input_site, = input_plan.dropout_sites
        sites = [PhasedDropoutSite(input_site.identity, 'input', 0, input_site.probability,
            (batch_size, tokens, canonical.architecture.hidden_size), 'bf16', 'functional_dropout')]
        external = observe_dense_external_masks(model, canonical, tokens=tokens, dropout_controller=probe,
            **batch_kwargs)
        typed, tables = [], []
        for index, layer in enumerate(canonical.layers):
            d = canonical.architecture.for_layer(index)
            owner = DenseOrdinaryLayer.from_model(model, canonical, layer=index, tokens=tokens, device='cpu',
                cosine=None, sine=None, dropout_controller=probe, external_mask_observations=external,
                host_attention_probe=True)
            block, attention, mask = owner.contract, owner.attention_execution_contract, owner.attention_mask_contract
            actual_residuals = _require_direct_erf_gelu(model, canonical.mapping.layers[index], d.hidden_size,
                **batch_kwargs)
            if (block.parallel or block.attention_norm != 'input' or block.mlp_norm != 'post'
                    or len(block.dropout_sites) != 2 or any(c.sites for c in owner.output_dropout_contracts)):
                raise ValueError('phased profile requires its actual sequential two-residual consumers')
            a, m = block.dropout_sites
            if batch_size != 1 and actual_residuals != (
                    (a.probability, (batch_size, 2, d.hidden_size)),
                    (m.probability, (batch_size, 2, d.hidden_size))):
                raise ValueError('actual phased residual dropout differs from the example-major caller')
            residual = ('add', ('input',), ('dropout', a.identity, ('attention',)))
            if (block.mlp_source_tree != residual or block.output_tree != ('add', residual,
                    ('dropout', m.identity, ('mlp',)))):
                raise ValueError('phased residual ordering differs from its actual sequential owner')
            if (attention.algorithm != 'eager' or attention.query_scale_operations != (('mul', d.head_dimension**-.5),)
                    or attention.score_scale_operations or attention.score_scale != 1.
                    or attention.score_operand_dtype != torch.bfloat16 or attention.position_provenance
                    or attention.probability_dropout is None or mask is None
                    or mask.score_mask_operation != 'additive_maximum' or mask.window is not None
                    or mask.mask_dtype != torch.bfloat16 or mask.mask_fill != torch.finfo(torch.bfloat16).min
                    or mask.clamp_min != mask.mask_fill):
                raise ValueError('phased attention requires actual query-prescale/additive-maximum/probability consumers')
            if batch_size != 1 and tokens == buckets[0]:
                _require_batch_head_order(model, canonical.mapping.layers[index], d, batch_size,
                                          attention.probability_dropout.probability)
            mask.require_geometry(tokens=tokens, expected_window=None)
            dtype = torch.bfloat16 if index == 0 else torch.float32
            typed.append(MixedSequentialContract(tokens, d.attention_heads, d.head_dimension, dtype, dtype, dtype,
                d.head_dimension**-.5, frozen_input=index == 0,
                post_residual_order='norm_then_residual' if index == 0 else 'residual_then_mean', **batch_kwargs))
            if batch_size == 1 or not tables:
                allowed = torch.ones(tokens, tokens, dtype=torch.bool).tril()
                table = torch.zeros(1, 1, tokens, tokens, dtype=torch.bfloat16).masked_fill(~allowed, mask.mask_fill)
                tables.append(table.expand(batch_size, -1, -1, -1) if batch_size != 1 else table)
            else:
                tables.append(tables[0])
            for ordinal, role, probability, shape, tag in (
                    (0, 'probability', attention.probability_dropout.probability,
                        (batch_size * d.attention_heads, tokens, tokens), 'f32'),
                    (1, 'attention_residual', a.probability, (batch_size, tokens, d.hidden_size), 'f32'),
                    (2, 'mlp_residual', m.probability, (batch_size, tokens, d.hidden_size),
                        'bf16' if index == 0 else 'f32')):
                sites.append(PhasedDropoutSite(f'layer{index}.{role}', 'decoder', 3*index+ordinal,
                    probability, shape, tag))
            if tokens == buckets[0]:
                observations.append(dict(layer=index, residual_tree=block.output_tree, attention=attention.provenance(),
                    mask=mask.provenance(), actual_activation='observed_direct_F_gelu_approximate_none',
                    dtype_policy='explicit_compiled_TT_first_frozen_BF16_then_lifted_FP32_NOT_stock_CPU_dtype_inference',
                    **(dict(actual_flattened_example_head_order=True) if batch_size != 1 else {})))
            del owner
        rng[tokens] = schedule.build_plan(tuple(sites))
        contracts[tokens], masks[tokens] = tuple(typed), tuple(tables)
    output = observe_promoted_plain_output(model, canonical)
    memory = promoted_memory_estimate(canonical, buckets, **batch_kwargs)
    baseline = dict(memory)
    # Additional conservative matrix/uniform/backward destinations beyond the
    # lifted-affine baseline. This reserves real quadratic owners, not an old
    # streamed-attention bounded-memory assumption.
    extra = batch_size * sum(4*(20*canonical.architecture.for_layer(i).attention_heads*s*s
        + 12*s*layer.projection('mlp_up').weight_out_in.shape[0])
        for s in buckets for i, layer in enumerate(canonical.layers))
    memory.update(extra_phased_owner_bytes=extra, estimated_device_bytes=memory['estimated_device_bytes']+extra,
        budget_bytes=HardwareCapabilities().dram_bytes if budget_bytes is None else budget_bytes,
        actual_output=output, capacity_proven_by_estimate=False)
    if policy == COMPACT:
        from .dense_phased_attention_memory import compact_phased_memory
        selected = compact_phased_memory(canonical, buckets, contracts, rng, baseline)
        memory.update(selected)
    return PhasedSequentialExecutionPlan(canonical, inputs, rng, contracts, masks, tuple(observations), memory,
        attention_memory_policy=policy, **batch_kwargs)

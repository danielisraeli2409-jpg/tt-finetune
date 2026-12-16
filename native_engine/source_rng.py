"""Original stochastic Source context, shared by both compiler frontends.

Clock parameters come from existing original contracts. The original consumer
observers still select the numerical family. No RNG, dropout, or neural kernel
is implemented here, and no model identity participates in selection.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import json
from pathlib import Path
import hashlib

_ACTIVE = ContextVar('original_native_source_rng_context', default=None)
_KINDS = ('single_phase', 'input_decoder')


def clock_contracts():
    path = Path(__file__).parent/'resources/source-rng-clocks.json'
    value = json.loads(path.read_text())
    if value['schema'] != 'ORIGINAL_SOURCE_STOCHASTIC_CLOCK_CONTRACTS_V1':
        raise ValueError('Original stochastic Source clock contract changed')
    return value


def input_decoder_clock(checkpoint, geometry):
    from .compile_context import original_wide_scaled_position_compile_inputs

    clocks = clock_contracts()
    if original_wide_scaled_position_compile_inputs(checkpoint, geometry):
        return clocks['compact_scaled_input_decoder']
    return clocks['input_decoder']


def source_cache_identity(checkpoint, *, geometry=None):
    """Seal changed stochastic selection only for possibly stochastic sources.

    This is cache identity, not owner selection. Actual consumers still decide
    the family. Nonstochastic completed captures keep their existing contract.
    """
    from types import SimpleNamespace
    from tt_finetune.runtime.training_dropout import config_has_training_dropout
    config = json.loads((Path(checkpoint)/'config.json').read_text())
    def positive(value):
        return isinstance(value,dict) and (config_has_training_dropout(SimpleNamespace(**value))
            or any(positive(child) for child in value.values() if isinstance(child,dict)))
    if not positive(config):
        return None
    from tt_finetune.runtime import (dense_compiled_dropout_selection, dense_compiled_dropout,
        dense_compiled_prenorm_profile, dense_compiled_padded_bf16_attention, dense_compiled_linear_base,
        dense_phased_sequential_observation, dense_two_axis_phased_attention, native_threefry_inputs)
    from tt_finetune.kernels import tt_lang_threefry_logical_uniform
    paths = (Path(__file__), Path(__file__).parent/'resources/source-rng-clocks.json',
             Path(dense_compiled_dropout_selection.__file__), Path(dense_phased_sequential_observation.__file__),
             Path(dense_two_axis_phased_attention.__file__), Path(dense_compiled_dropout.__file__),
             Path(dense_compiled_prenorm_profile.__file__), Path(dense_compiled_padded_bf16_attention.__file__),
             Path(dense_compiled_linear_base.__file__), Path(tt_lang_threefry_logical_uniform.__file__),
             Path(native_threefry_inputs.__file__))
    identity = dict(contract='ORIGINAL_AUTO_STOCHASTIC_SOURCE_SELECTION_V1',
        compiler_rng_kind=clock_contracts()['compiler_rng_kind'],
        inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        selection_requires_original_actual_consumer_probe=True)
    clock = input_decoder_clock(checkpoint, geometry)
    if clock['schedule'].get('regimes'):
        identity['input_decoder_contract_sha256'] = clock['original_contract_sha256']
    return identity


def configure_source_environment(environment, identity):
    """Bind the original generator before loading the isolated XLA worker."""
    if identity is None:
        return
    expected = clock_contracts()['compiler_rng_kind']
    if identity.get('compiler_rng_kind') != expected:
        raise ValueError('Source stochastic compiler identity changed')
    explicit = environment.get('XLA_RNG_BIT_GENERATOR')
    if explicit not in (None, expected):
        raise ValueError('Explicit XLA generator conflicts with original stochastic Source contract')
    environment['XLA_RNG_BIT_GENERATOR'] = expected


def requested_attention_policy():
    """Original phased memory owner, only inside its selected Source scope."""
    context = _ACTIVE.get()
    if context is not None and context['selected'] is not None:
        if context['selected']['kind'] == 'input_decoder':
            from tt_finetune.runtime.dense_two_axis_phased_attention import COMPACT
            return COMPACT
    return None


def requested_schedule(kind):
    if kind not in _KINDS:
        raise ValueError('Unknown original stochastic Source topology')
    context = _ACTIVE.get()
    if context is None or context['selected'] is None or context['selected']['kind'] != kind:
        return None
    return deepcopy(context['selected']['schedule'])


def selected_true_batch():
    context = _ACTIVE.get()
    return bool(context is not None and context['selected'] is not None
                and context['selected'].get('observed_true_batch', False))


@contextmanager
def source_scope(*, input_decoder=None):
    context = dict(selected=None, observations=[], input_decoder_clock=input_decoder,
        no_model_name_selection=True, original_numerical_observers_unchanged=True)
    token = _ACTIVE.set(context)
    try:
        yield context
    finally:
        context.pop('input_decoder_clock')
        _ACTIVE.reset(token)


def select_for_model(model, config, canonical, *, module_trainables=False):
    """Bind an original clock only after its existing semantic probe passes.

    This runs during original HOST model planning, before constructing any
    device owner. A nonmatching observer is an ordinary selection result;
    runtime failures and memory errors are never retried through another math.
    """
    import os
    context = _ACTIVE.get()
    if context is None or context['selected'] is not None:
        return
    explicit = ('TT_FINETUNE_DENSE_COMPILED_DROPOUT_SCHEDULE',
                'TT_FINETUNE_DENSE_PHASED_DROPOUT_SCHEDULE')
    if any(os.environ.get(key) is not None for key in explicit):
        return  # The original explicit contract retains precedence.
    batch_size = int(config.batch_size)
    if (os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY', 'auto') != 'original_tt'
            or module_trainables or getattr(config, 'adapter_type', 'lora') != 'lora'
            or (int(config.gradient_accumulation_steps) != 1 and getattr(config, "_tt_native_accumulation_candidate", False) is not True)
            or getattr(config, '_tt_native_lora_input_dropout_candidate', False)):
        return
    phased_batch = False
    if batch_size != 1:
        from tt_finetune.runtime.dense_batch_geometry import (
            compiled_phased_sequential_batch_candidate, compiled_stochastic_prenorm_batch_candidate)
        phased_batch = compiled_phased_sequential_batch_candidate(canonical, batch_size)
        if not phased_batch and not compiled_stochastic_prenorm_batch_candidate(canonical, batch_size):
            return
    from tt_finetune.runtime.training_dropout import instantiated_has_training_dropout
    if not instantiated_has_training_dropout(model):
        return
    if canonical.global_projections:
        # Existing global owners include the actual input/output adapters.
        # The plain input observer deliberately rejects this contract.
        from tt_finetune.runtime.dense_global_edge_observation import observe_dense_global_edges
        from tt_finetune.runtime.dense_global_causal_edges import validate_global_observation
        inputs = observe_dense_global_edges(model, canonical, sequence_length=32,
                                           dropout_namespace='phased.input')
        validate_global_observation(canonical, inputs)
    else:
        from tt_finetune.runtime.dense_input_edges import observe_dense_input_edges
        inputs = observe_dense_input_edges(model, canonical, sequence_length=32,
                                          dropout_namespace='phased.input',
                                          **({'batch_size': batch_size} if phased_batch else {}))
    kind = 'input_decoder' if inputs.dropout_sites else 'single_phase'
    if batch_size != 1 and (kind == 'input_decoder') != phased_batch:
        return
    clock = (context['input_decoder_clock'] if kind == 'input_decoder' else None) or clock_contracts()[kind]
    try:
        if kind == 'input_decoder':
            from tt_finetune.runtime.dense_phased_sequential_observation import (
                PhasedSequentialSchedule, observe_phased_sequential_profile)
            from tt_finetune.runtime.dense_phased_dropout import SeedPhase, PhasedSeedRegime
            raw = clock['schedule']
            phases = tuple(SeedPhase(**row) for row in raw['phases'])
            regimes = tuple(PhasedSeedRegime(row['start_microstep'], row['markers_per_microstep'],
                tuple(SeedPhase(p['identity'], p['markers_before']) for p in row['phases']),
                tuple(p['reservations_before'] for p in row['phases'])) for row in raw.get('regimes', ()))
            schedule = PhasedSequentialSchedule(raw['root_seed'], raw['markers_per_microstep'], phases, regimes)
            from tt_finetune.runtime.public_training_memory_policy import public_training_memory_semantic_probe
            extra = {}
            if phased_batch:
                from tt_finetune.runtime.dense_two_axis_phased_attention import COMPACT
                extra.update(batch_size=batch_size, attention_memory_policy=COMPACT)
            with public_training_memory_semantic_probe():
                observed = observe_phased_sequential_profile(model, canonical, sequence_buckets=(32,),
                                                             schedule=schedule, **extra)
        else:
            from tt_finetune.runtime.dense_compiled_dropout import CompiledTTDropoutSchedule
            from tt_finetune.runtime.dense_compiled_dropout_selection import observe_compiled_dropout_controller
            from tt_finetune.runtime.physical_geometry import SequenceGeometry

            schedule = CompiledTTDropoutSchedule(**clock['schedule'])
            sequence = int(config.max_length)
            if batch_size != 1 or getattr(config, '_tt_native_sequence_padding_multiple', 1) != 1:
                sequence = SequenceGeometry.from_training_config(config).physical_sequence_length
            observed = observe_compiled_dropout_controller(model, canonical, seed=config.seed,
                schedule=schedule, sequence_buckets=(sequence,),
                batch_size=batch_size, input_sites=(), observed_true_batch=batch_size != 1)
    except ValueError as error:
        context['observations'].append(dict(kind=kind, selected=False,
            original_semantic_observer_result=str(error)))
        return
    context['selected'] = dict(kind=kind, schedule=deepcopy(clock['schedule']),
        original_contract_sha256=clock['original_contract_sha256'],
        selected_by_actual_original_consumer_probe=True,
        observed_type=type(observed).__module__+'.'+type(observed).__qualname__,
        **(dict(observed_true_batch=True) if batch_size != 1 else {}))

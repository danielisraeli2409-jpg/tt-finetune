"""Typed transport for the original compiled ThreeFry scalar-state producer.

Only keys are prepared on HOST. The existing device kernels still generate
every mask. Input generation is speculative; PreparedData's completed-update
receipt, rather than this adapter, owns checkpoint/cursor publication.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from .dense_phased_dropout import FUNCTIONAL_FORWARD_CONTRACT, PROMOTED_PROBABILITY_CONTRACT

CONTRACT = 'ORIGINAL_COMPILED_THREEFRY_TYPED_INPUTS_V1'
DIRECT_CONTRACT = 'DIRECT_COMPILED_PHASED_THREEFRY_TYPED_INPUTS_V1'
DIRECT_SINGLE_PHASE_CONTRACT = 'DIRECT_COMPILED_SINGLE_PHASE_THREEFRY_TYPED_INPUTS_V1'
DIRECT_FUNCTIONAL_FORWARD_CONTRACT = 'DIRECT_ORIGINAL_WHOLE_FORWARD_THREEFRY_TYPED_INPUTS_V1'
DIRECT_PROMOTED_PROBABILITY_CONTRACT = 'DIRECT_ORIGINAL_PROMOTED_PROBABILITY_THREEFRY_TYPED_INPUTS_V1'
DIRECT_ROLE_PREFIX = 'threefry_state_'
FIXED_PHASED_CONTRACT = 'compiled_tt_typed_phased_stochastic_native_candidate_v1'
REGIME_PHASED_CONTRACT = 'compiled_tt_typed_phased_stochastic_regime_native_candidate_v1'
PHASED_CONTRACTS = {
    FIXED_PHASED_CONTRACT,
    REGIME_PHASED_CONTRACT,
    FUNCTIONAL_FORWARD_CONTRACT,
    PROMOTED_PROBABILITY_CONTRACT,
}


def _phased_controller_from_identity(identity):
    from .dense_phased_dropout import (
        PhasedDropoutController, PhasedDropoutSite, SeedPhase, PhasedSeedRegime,
        PhasedDropoutPlan, RegimePhasedDropoutPlan, FunctionalForwardDropoutPlan,PromotedProbabilityDropoutPlan)
    value = identity['plan']
    sites = tuple(PhasedDropoutSite(**dict(row, shape=tuple(row['shape']))) for row in value['sites'])
    phases = tuple(SeedPhase(**row) for row in value['phases'])
    args = (value['root_seed'], value['markers_per_microstep'], phases, sites)
    if 'regimes' in value:
        regimes = tuple(PhasedSeedRegime(row['start_microstep'], row['markers_per_microstep'],
            tuple(SeedPhase(p['identity'], p['markers_before']) for p in row['phases']),
            tuple(p['reservations_before'] for p in row['phases'])) for row in value['regimes'])
        plan = RegimePhasedDropoutPlan(*args, regimes)
    elif identity.get('contract') == FUNCTIONAL_FORWARD_CONTRACT:
        plan = FunctionalForwardDropoutPlan(*args)
    elif identity.get('contract') == PROMOTED_PROBABILITY_CONTRACT:
        plan = PromotedProbabilityDropoutPlan(*args)
    else:
        plan = PhasedDropoutPlan(*args)
    controller = PhasedDropoutController(plan, model_seed=identity['model_seed'])
    # Additional production provenance (attention/memory) is bound by the
    # separate actual-owner proof; every RNG identity field must match exactly.
    if any(identity.get(k) != v for k, v in controller.provenance().items()):
        raise ValueError('phased RNG identity differs from production controller')
    return controller


def controller_from_identity(identity):
    if identity.get('contract') in PHASED_CONTRACTS:
        return _phased_controller_from_identity(identity)
    # Same producer and identity checks as the original
    # modular_compiled_threefry_HOST_provider_319 implementation.
    from .dense_compiled_dropout import (CompiledTTDropoutController,
        CompiledTTDropoutSchedule, RNG_CONTRACT, FORWARD_CONTRACT, BACKWARD_CONTRACT)
    from .dense_dropout import DenseDropoutSite
    if identity['rng_contract'] != RNG_CONTRACT:
        raise ValueError('Different stochastic reference contract')
    sites = []
    for row in identity['sites']:
        spec = row['observed_site']
        site = DenseDropoutSite(spec['identity'], spec['probability'])
        if (site.provenance() != spec or row['forward_boundary'] != FORWARD_CONTRACT
                or row['backward_boundary'] != BACKWARD_CONTRACT):
            raise ValueError('Actual ThreeFry site/boundary identity changed')
        sites.append(site)
    if ([site.identity for site in sites] != identity['site_order']
            or identity['seed'] != identity['model_seed']):
        raise ValueError('ThreeFry site order or model seed changed')
    return CompiledTTDropoutController(seed=identity['seed'],
        schedule=CompiledTTDropoutSchedule(**identity['schedule']), sites=tuple(sites))


def fixed_phased_identity(identity):
    """Bind the original fixed clock while preserving the observed RNG sites."""
    controller_from_identity(identity)
    if identity.get('contract') in (FUNCTIONAL_FORWARD_CONTRACT,PROMOTED_PROBABILITY_CONTRACT):
        return identity
    return dict(identity, contract=FIXED_PHASED_CONTRACT,
                plan={k:v for k,v in identity['plan'].items() if k != 'regimes'})


def completed_capture_clock(metrics, *, initial, steps, expected_input_decoder_clock=None):
    """Use a completed prefix only when it cannot observe the removed transition."""
    identity = (metrics.get('execution', {}).get('resident', {})
                .get('packing_audit', {}).get('dense_native_dropout'))
    selected = (metrics.get('native_source_stochastic_context') or {}).get('selected') or {}
    if (selected.get('kind') != 'input_decoder'
            or selected.get('selected_by_actual_original_consumer_probe') is not True):
        return identity
    if identity is None or identity.get('contract') != REGIME_PHASED_CONTRACT:
        if expected_input_decoder_clock is not None:
            raise ValueError('Source did not return its requested original phased clock')
        return identity
    from native_engine.source_rng import clock_contracts
    clocks = clock_contracts()
    old = selected['schedule']
    if expected_input_decoder_clock is not None:
        expected = clocks['compact_scaled_input_decoder']
        if (expected_input_decoder_clock != expected['original_contract_sha256']
                or selected.get('original_contract_sha256') != expected_input_decoder_clock
                or old != expected['schedule']
                or {k:v for k,v in identity['plan'].items() if k != 'sites'} != old):
            raise ValueError('Source observations differ from the requested original phased clock')
        controller_from_identity(identity)
        return identity
    current = clocks['input_decoder']['schedule']
    if old == current:
        return identity
    regimes = old.get('regimes', ())
    if (not regimes or identity['plan'].get('regimes') != regimes
            or {k:v for k,v in old.items() if k != 'regimes'} != current
            or {k:v for k,v in identity['plan'].items() if k not in ('sites', 'regimes')} != current
            or not 0 <= initial < initial + steps <= min(row['start_microstep'] for row in regimes)):
        raise ValueError('Saved Source observations can see a different automatic ThreeFry clock')
    return fixed_phased_identity(identity)


def _validate_phased_batch_identity(identity, *, batch, sequence):
    if type(batch) is not int or batch < 2 or type(sequence) is not int or sequence <= 0:
        raise ValueError('Phased ThreeFry needs its actual batched physical bucket')
    sites = _phased_controller_from_identity(identity).frame().plan.sites
    input_site, *decoder = sites
    if (input_site.phase != 'input' or input_site.api != 'functional_dropout'
            or len(input_site.shape) != 3 or input_site.shape[:2] != (batch, sequence)
            or not decoder or len(decoder) % 3):
        raise ValueError('Phased ThreeFry changed its actual outer batch operand or layer roster')
    residual_shape = input_site.shape
    for layer in range(len(decoder) // 3):
        probability, attention, mlp = decoder[3*layer:3*layer+3]
        if (not all(site.phase == 'decoder' and site.api == 'native_dropout'
                    for site in (probability, attention, mlp))
                or (probability.identity,attention.identity,mlp.identity) != (
                    f'layer{layer}.probability',f'layer{layer}.attention_residual',f'layer{layer}.mlp_residual')
                or len(probability.shape) != 3 or probability.shape[1:] != (sequence, sequence)
                or probability.shape[0] < batch or probability.shape[0] % batch
                or (probability.dtype,attention.dtype,mlp.dtype) != ('f32','f32','bf16' if layer == 0 else 'f32')
                or attention.shape != residual_shape or mlp.shape != residual_shape):
            raise ValueError('Phased ThreeFry changed an observed head or residual batch operand')


def validate_compiled_batch_identity(identity, *, batch, sequence):
    """Bind scalar keys to the exact operand ABI observed by the source owner."""
    if identity.get('contract') == FUNCTIONAL_FORWARD_CONTRACT:
        plan=_phased_controller_from_identity(identity).frame().plan
        if type(batch) is not int or type(sequence) is not int or plan.sites[0].shape[:2]!=(batch,sequence):
            raise ValueError('whole-forward ThreeFry differs from its observed physical B/S')
        return
    if identity.get('contract') == PROMOTED_PROBABILITY_CONTRACT:
        plan=_phased_controller_from_identity(identity).frame().plan
        if type(batch) is not int or type(sequence) is not int or (batch,sequence)!=plan.sites[0].shape[::2]:
            raise ValueError('promoted probability ThreeFry differs from its observed physical B/S')
        return
    if batch == 1 and 'observed_dropout_operand_shapes' not in identity:
        return
    if identity.get('contract') in PHASED_CONTRACTS:
        _validate_phased_batch_identity(identity, batch=batch, sequence=sequence)
        return
    from .dense_compiled_prenorm_profile import PRENORM_NUMERICAL_PROFILE
    from ..kernels.tt_lang_threefry_logical_uniform import bounded_uniform_shapes
    sites = identity.get('site_order', ())
    shapes = identity.get('observed_dropout_operand_shapes', {})
    layers = identity.get('layer_geometries', ())
    if (type(batch) is not int or batch <= 1 or type(sequence) is not int or sequence <= 0
            or identity.get('numerical_profile') != PRENORM_NUMERICAL_PROFILE
            or (identity.get('batch_size'), identity.get('sequence_length')) != (batch, sequence)
            or not isinstance(shapes, dict) or set(shapes) != set(sites)
            or len(sites) != 2*len(layers) or not layers):
        raise ValueError('ThreeFry source lacks its actual typed prenorm batch identity')
    for index, site in enumerate(sites):
        hidden = layers[index//2][2]
        shape = tuple(shapes[site])
        if shape not in ((batch*sequence, hidden), (batch, sequence, hidden)):
            raise ValueError('ThreeFry source changed an observed batch operand')
        bounded_uniform_shapes(shape)


def source_fields(plan, windows, markers):
    """Bind actual current source words using the unchanged production keys.

    This is the original prove_current_compiled_rng_inputs_1952 word-matching
    procedure applied to the compiler's current capture, not historical masks.
    """
    import torch
    from .dense_compiled_dropout import RNG_CONTRACT, pack_threefry_state
    source = Path(plan['original_capture']['path']).parent / 'SOURCE_RESULT.json'
    metrics = json.loads(source.read_text())
    initial = plan.get('initial_optimizer_step', 0)
    request = json.loads(Path(plan['source']['path']).read_text())
    expected_clock = (request.get('original_stochastic_source_context') or {}).get('input_decoder_contract_sha256')
    identity = completed_capture_clock(metrics, initial=initial, steps=len(windows),
                                       expected_input_decoder_clock=expected_clock)
    if identity is None or (identity.get('rng_contract') != RNG_CONTRACT
            and identity.get('contract') not in PHASED_CONTRACTS):
        return None
    if (metrics['gradient_accumulation_steps'] != 1
            or any(window.divisor != 1 for window in windows)):
        raise ValueError('ThreeFry source needs its original single-microbatch clock')
    validate_compiled_batch_identity(identity, batch=metrics['batch_size'], sequence=metrics['max_length'])
    if metrics['batch_size'] > 1:
        selected = metrics['native_source_stochastic_context']['selected']
        if identity.get('contract') in PHASED_CONTRACTS:
            selected_schedule = {key:value for key,value in identity['plan'].items() if key != 'sites'}
            exact = selected['kind'] == 'input_decoder' and selected['schedule'] == selected_schedule
        else:
            exact = (selected['kind'] == 'single_phase' and selected['schedule'] == identity['schedule']
                     and identity.get('physical_sequence_buckets') == [metrics['max_length']])
        if selected.get('observed_true_batch') is not True or not exact:
            raise ValueError('ThreeFry source did not use its exact selected batch clock and bucket')
    controller = controller_from_identity(identity)
    sites = (controller.frame().plan.sites if identity.get('contract') in PHASED_CONTRACTS
             else controller.sites)
    uses = {wrapper for event in plan['events'] for wrapper in event['inputs']}
    tag = torch.zeros((32, 32), dtype=torch.int32)
    tag.reshape(-1)[11] = 1
    raw = lambda value: value.contiguous().view(torch.uint8).numpy().tobytes()
    tag_bytes = raw(tag)
    frames, initializers, port_sites = {}, {}, None
    with Path(plan['HOST_boundary_word_file']).open('rb') as stream:
        for window in windows:
            step = window.update
            controller.set_microstep(initial + step - 1)
            frame = controller.frame(training=True)
            keys = {raw(pack_threefry_state(frame.key(site))): site.identity
                    for site in sites}
            if len(keys) != len(sites):
                raise ValueError('ThreeFry source keys have ambiguous site identities')
            rows = []
            for event in plan['events']:
                if not (markers[f'step{step}_input_prepare_begin'] <= event['call_id']
                        < markers[f'step{step}_optimizer_begin']
                        and event['kind'] in ('create_owned_host', 'create_borrowed_host')
                        and event['data_type_enum'] == 12):
                    continue
                payload, = event['host_payloads']
                if (payload['shape'], payload['stride'], payload['bytes'], payload['itemsize']) != (
                        [32, 32], [32, 1], 4096, 4):
                    raise ValueError('Unrepresented typed Int32 creator in ThreeFry source')
                stream.seek(payload['offset'])
                data = stream.read(payload['bytes'])
                if data == tag_bytes:
                    if step != 1:
                        raise ValueError('ThreeFry destination tag escaped first initialization')
                    initializers[str(event['call_id'])] = dict(
                        role='SOURCE_DEFINED_INT32_DESTINATION_TAG', bytes_verified=4096,
                        sha256=hashlib.sha256(data).hexdigest())
                    continue
                if data not in keys or event['outputs'][0] not in uses:
                    raise ValueError('Int32 source creator is not an actual production ThreeFry key')
                rows.append(dict(role=f'threefry_state_{len(rows):06d}',
                    source_threefry_site=keys[data], creator_call=event['call_id'],
                    wrapper=event['outputs'][0],
                    **{key:payload[key] for key in ('shape','stride','bytes','itemsize','data_type_enum')},
                    expected_HOST_bytes_sha256=hashlib.sha256(data).hexdigest()))
            names = [row['source_threefry_site'] for row in rows]
            if set(names) != {site.identity for site in sites}:
                raise ValueError('ThreeFry source omitted or added a stochastic consumer')
            if port_sites is None:
                port_sites = names
            elif names != port_sites:
                raise ValueError('ThreeFry source changed its ordered port/site binding')
            frames[step] = rows
    document = dict(contract=CONTRACT, identity=identity, port_sites=port_sites,
        initial_optimizer_step=initial, source_result=dict(path=str(source),
            sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        source_frames=len(frames), source_words_exact=True,
        scalar_key_metadata_only=True, masks_generated_by_original_device_kernels=True)
    plan['original_compiled_threefry_inputs'] = document
    plan['original_threefry_initializers'] = initializers
    return frames


def direct_threefry_inputs(identity, port_sites, geometry):
    phased = identity.get('contract') in PHASED_CONTRACTS
    controller = controller_from_identity(identity)
    validate_compiled_batch_identity(identity, batch=geometry['B'], sequence=geometry['S'])
    sites = controller.frame().plan.sites if phased else controller.sites
    names = {site.identity for site in sites}
    if not port_sites or set(port_sites) != names:
        raise ValueError('Direct ThreeFry changed its observed stochastic site roster')
    contract=DIRECT_CONTRACT if phased else DIRECT_SINGLE_PHASE_CONTRACT
    if identity.get('contract') in (FUNCTIONAL_FORWARD_CONTRACT,PROMOTED_PROBABILITY_CONTRACT):
        if tuple(dict.fromkeys(port_sites))!=tuple(site.identity for site in sites):
            raise ValueError('Direct whole-forward ThreeFry changed the original first-consumption order')
        contract=(DIRECT_FUNCTIONAL_FORWARD_CONTRACT if identity['contract']==FUNCTIONAL_FORWARD_CONTRACT
            else DIRECT_PROMOTED_PROBABILITY_CONTRACT)
    return dict(contract=contract,
                identity=identity, port_sites=list(port_sites),
                geometry=dict(geometry), scalar_key_metadata_only=True,
                masks_generated_by_original_device_kernels=True)


# Each Direct producer proves the typed key generation and exact site
# order from its identity. Captured tapes have only an update clock.
DIRECT_FRAME_CONTRACTS = (DIRECT_CONTRACT, DIRECT_SINGLE_PHASE_CONTRACT,
                          DIRECT_FUNCTIONAL_FORWARD_CONTRACT, DIRECT_PROMOTED_PROBABILITY_CONTRACT)


def attach_threefry_auxiliary(program, ordinary, contract):
    document = program.get('original_compiled_threefry_inputs')
    if document is None:
        return ordinary
    if document['contract']==DIRECT_PROMOTED_PROBABILITY_CONTRACT:
        ordinal=program.get('experimental_device_original_ordinal_rng',{})
        bodies=ordinal.get('body_ports',{})
        if ('ordinal_inputs' not in program or ordinal.get('contract')!='SOURCE_LINEAR_ORDINAL_DEVICE_WORDS_V1'
                or ordinal.get('clock',{}).get('initial_completed_microsteps')!=0
                or not bodies.get('first')
                or any(row['config_seed']!=document['identity']['model_seed']
                    for rows in bodies.values() for row in rows)):
            raise ValueError('Promoted probability needs its original lifted module producer and fresh update frontier')
    if document['contract'] in DIRECT_FRAME_CONTRACTS:
        if document != direct_threefry_inputs(document['identity'], document['port_sites'], program['geometry']):
            raise ValueError('Direct ThreeFry consumer or physical input proof changed')
    elif document['contract'] != CONTRACT or document['source_words_exact'] is not True:
        raise ValueError('Unknown or unbound original ThreeFry input contract')
    from .dense_compiled_dropout import pack_threefry_state
    controller = controller_from_identity(document['identity'])
    sites = (controller.frame().plan.sites if document['identity'].get('contract') in PHASED_CONTRACTS
             else controller.sites)
    by_name = {site.identity:site for site in sites}
    names = document['port_sites']
    if not names or any(name not in by_name for name in names):
        raise ValueError('ThreeFry port does not name an actual observed source site')

    from .native_update_contract import NativeUpdateContracts
    windowed = isinstance(contract, NativeUpdateContracts)
    if windowed and document['contract'] not in DIRECT_FRAME_CONTRACTS:
        raise ValueError('Windowed ThreeFry transport requires a verified Direct frame clock')

    def for_microbatch(batch, active, *, optimizer_update, microbatch_index, completed_microbatches):
        if (type(optimizer_update) is not int or optimizer_update < 0
                or type(microbatch_index) is not int or microbatch_index < 0
                or type(completed_microbatches) is not int
                or completed_microbatches < optimizer_update + microbatch_index
                or (windowed and (microbatch_index >= contract.accumulation
                    or completed_microbatches > optimizer_update * contract.accumulation + microbatch_index))
                or (not windowed and (microbatch_index or completed_microbatches != optimizer_update))):
            raise ValueError('ThreeFry transport requires its actual prepared microbatch clock')
        validate_compiled_batch_identity(document['identity'], batch=active.batch_size,
                                         sequence=active.sequence_length)
        if hasattr(ordinary, 'for_update'):
            values = dict(ordinary.for_update(batch, active,
                optimizer_update=optimizer_update, microbatch_index=microbatch_index))
        else:
            values = dict(ordinary.for_contract(batch, active)
                if hasattr(ordinary, 'for_contract') else ordinary(batch))
        ports = {row[0]:row[1:] for row in active.ports if row[0].startswith('threefry_state_')}
        expected = {f'threefry_state_{index:06d}':name for index,name in enumerate(names)}
        if (set(ports) != set(expected) or any(
                (code,width,tuple(shape),tuple(stride),size) != (12,4,(32,32),(32,1),4096)
                for code,width,shape,stride,size in ports.values())):
            raise ValueError('ThreeFry transport changed the actual source port ABI')
        controller.set_microstep(completed_microbatches)
        frame = controller.frame(training=True)
        generated = {role:pack_threefry_state(frame.key(by_name[name]))
                     for role,name in expected.items()}
        if set(values) & set(generated):
            raise ValueError('Two owners supplied the same ThreeFry input role')
        return dict(values, **generated)

    def prepare(batch):
        raise ValueError('ThreeFry input preparation needs the explicit update clock')
    if windowed:
        prepare.for_microbatch = for_microbatch
    else:
        def for_update(batch, active, *, optimizer_update, microbatch_index):
            return for_microbatch(batch, active, optimizer_update=optimizer_update,
                                  microbatch_index=microbatch_index, completed_microbatches=optimizer_update)
        prepare.for_update = for_update
    return prepare

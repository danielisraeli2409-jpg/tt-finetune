"""Metadata binding to actual existing source-owned ordinal stochastic inputs.

No random generation, model arithmetic, readback or retained tensor copies.
The device producer remains separately qualified and must own every bound role.
"""
from __future__ import annotations


import hashlib
import json
from pathlib import Path

CLOCK_CONTRACT = 'ABSOLUTE_ACTUAL_MICROBATCH_PREFIX_V1'
DIRECT_INPUTS = 'NATIVE_DIRECT_ORDINAL_INPUTS_V1'


def direct_ordinal_sites(controller, geometry):
    """Recover the actual ordered coefficients from the symbolic owner."""
    from .dense_ordinal_probability_tiles import OrdinalProbabilityGeometry
    from .dense_promoted_dropout import OrdinalFP32DropoutController

    batch, sequence = geometry["B"], geometry["S"]
    actual = OrdinalFP32DropoutController(
        {int(key): rows for key, rows in controller["buckets"].items()}, seed=controller["seed"])
    if _json_value(actual.provenance()) != _json_value(controller):
        raise ValueError("Direct ordinal controller provenance changed")
    result = {}
    for ordinal, row in enumerate(actual.sites_by_sequence[sequence]):
        role = f"ordinal_site_{ordinal:06d}"
        shape = row["shape"]
        site = dict(source_path=row["path"], ordinal=ordinal, probability=row["probability"], itemsize=4)
        if len(shape) == 4:
            if shape[0] != batch or shape[-2:] != (sequence, sequence):
                raise ValueError("Direct ordinal probability changes its original B/H/S/S caller geometry")
            pages = OrdinalProbabilityGeometry(shape[1], sequence, row["probability"], batch_size=batch)
            site.update(shape=list(pages.metadata_shape), coefficient_shape=list(shape),
                        semantic="ATTENTION_PROBABILITY_MT_STATE_PAGES", data_type_enum=12)
        else:
            if len(shape) != 3 or shape[:2] != (batch, sequence):
                raise ValueError("Direct ordinal coefficient changes its original caller geometry")
            site.update(shape=list(shape), semantic="ORIGINAL_ORDINAL_FP32_COEFFICIENTS", data_type_enum=0)
        result[role] = site
    return result


def actual_microstep_prefix(initial, divisors):
    """Absolute RNG epochs from actual windows, including short tails."""
    if type(initial) is not int or not 0 <= initial < 2**32:
        raise ValueError('Ordinal initial microstep exceeds the device counter ABI')
    result, current = [], initial
    for count in divisors:
        if type(count) is not int or count < 1 or current + count > 2**32:
            raise ValueError('Ordinal actual microbatch prefix exceeds the device counter ABI')
        result.append(tuple(range(current, current + count)))
        current += count
    return tuple(result), current


def validate_source_frames(plan, document, windows, frames):
    if document.get('schema') != 'NATIVE_OBSERVED_ORDINAL_INPUTS_V1':
        raise ValueError('Unknown original ordinal source declaration')
    resume = plan.get('resume_identity')
    initial = resume['initial_micro_step'] if resume is not None else 0
    clocks, terminal = actual_microstep_prefix(initial, [window.divisor for window in windows])
    expected = [(window.update, micro, index, clocks[i][micro])
                for i, window in enumerate(windows) for micro, index in enumerate(window.frame_indices)]
    if len(document['frames']) != len(expected):
        raise ValueError('Original ordinal source has missing or repeated microbatch frames')
    for row, (step, micro, index, clock) in zip(document['frames'], expected, strict=True):
        if ((row['update'], row['micro'], row['absolute_completed_microsteps']) != (step, micro, clock)
                or list(frames[index]['input_ids'].shape) != [row['actual_B'], row['actual_S']]):
            raise ValueError('Original ordinal source differs from its actual geometry or microbatch clock')
    return terminal


def _json_value(value):
    return json.loads(json.dumps(value, sort_keys=True))


def observed_source_values(frame):
    """Regenerate only the original observed stochastic INPUT producers.

    Used during discarded source lowering, never during training. Probability
    sites retain compact MT state pages; no full probability matrix is made.
    """
    from .dense_promoted_dropout import OrdinalFP32DropoutController
    from .dense_ordinal_probability_tiles import prepare_ordinal_probability

    if frame.get('schema') != 'NATIVE_OBSERVED_ORDINAL_INPUT_FRAME_V1':
        raise ValueError('Unknown observed ordinal input frame')
    original = frame['controller']
    controller = OrdinalFP32DropoutController(
        {int(sequence): rows for sequence, rows in original['buckets'].items()},
        seed=original['seed'], microstep=frame['absolute_completed_microsteps'])
    if _json_value(controller.provenance()) != _json_value(original):
        raise ValueError('Original ordinal producer identity or Torch RNG implementation changed')
    sequence = frame['actual_S']
    rows = controller.sites_by_sequence[sequence]
    if len(rows) != len(frame['sites']):
        raise ValueError('Observed ordinal source roster changed')
    for ordinal, (row, site) in enumerate(zip(rows, frame['sites'], strict=True)):
        if (site['ordinal'] != ordinal or site['source_path'] != row['path']
                or site['probability'] != row['probability']
                or site['coefficient_shape'] != list(row['shape'])
                or row['shape'][0] != frame['actual_B']):
            raise ValueError('Observed ordinal source consumer geometry or order changed')
        if site['semantic'] == 'ATTENTION_PROBABILITY_MT_STATE_PAGES':
            prepared = prepare_ordinal_probability(controller, sequence=sequence, path=row['path'])
            if _json_value(prepared.provenance()) != _json_value(site['input']):
                raise ValueError('Original compact probability producer identity changed')
            value = prepared.pages
        elif site['semantic'] == 'ORIGINAL_ORDINAL_FP32_COEFFICIENTS':
            value = controller.host_input(sequence, row['path'])
        else:
            raise ValueError('Unrepresented original ordinal input semantic')
        yield site, value


def observed_evaluation_source_values(original,state,*,sequence):
    """Actual read-only input factories, with the current training clock.

    These are mask/state INPUT bytes only. No model arithmetic or reference
    outputs are reconstructed. Evaluation never advances the original clock.
    """
    import torch
    from .dense_promoted_dropout import OrdinalFP32DropoutController
    from .dense_ordinal_probability_tiles import prepare_ordinal_probability
    controller=OrdinalFP32DropoutController({int(s):rows for s,rows in original['buckets'].items()},
        seed=original['seed'],microstep=state['microstep'])
    if (_json_value(controller.provenance())!=_json_value(original)
            or _json_value(controller.state_dict())!=_json_value(state)):
        raise ValueError('Evaluation ordinal owner differs from its pinned original producer')
    before=controller.state_dict()
    for ordinal,row in enumerate(controller.sites_by_sequence[sequence]):
        if len(row['shape'])==4 and tuple(row['shape'][-2:])==(sequence,sequence):
            prepared=prepare_ordinal_probability(controller,sequence=sequence,path=row['path'],training=False)
            value=prepared.pages
            site=dict(semantic='EVALUATION_PROBABILITY_MT_STATE_PAGES',input=prepared.provenance())
        else:
            value=controller.host_input(sequence,row['path'],training=False)
            site=dict(semantic='EVALUATION_FP32_UNIT_COEFFICIENTS')
        yield dict(site,ordinal=ordinal,source_path=row['path'],probability=row['probability'],
            coefficient_shape=list(row['shape']),shape=list(value.shape),itemsize=value.element_size(),
            data_type_enum=12 if value.dtype==torch.int32 else 0),value
    if controller.state_dict()!=before:raise ValueError('Evaluation input generation advanced training RNG')


def bind_evaluation_source_fields(plan,source,document,state,*,sequence,begin,end):
    """Declare complete original inference input producers, including MT pages."""
    import torch
    if document.get('schema')!='NATIVE_OBSERVED_ORDINAL_INPUTS_V1':
        raise ValueError('Unknown original ordinal evaluation producer')
    controller=document['frames'][0]['controller'];ports=[];selected=set()
    creators=[event for event in plan['events']if begin<=event['call_id']<end
        and event['kind']in('create_owned_host','create_borrowed_host')]
    for site,value in observed_evaluation_source_values(controller,state,sequence=sequence):
        raw=value.contiguous().view(torch.uint8).numpy().tobytes()
        abi=dict(shape=list(value.shape),stride=list(value.stride()),itemsize=value.element_size(),
                 data_type_enum=site['data_type_enum'],bytes=len(raw))
        matches=[]
        for event in creators:
            if event['call_id']in selected:continue
            payload,=event['host_payloads']
            if any(payload[k]!=v for k,v in abi.items()):continue
            source.seek(payload['offset'])
            if source.read(payload['bytes'])==raw:matches.append(event)
        # Inference unit coefficients can be identical. Preserve the actual
        # controller's ordered factory sites and the Source publication order;
        # every matched word and the full producer roster remain explicit.
        if not matches:raise ValueError('Evaluation ordinal input lacks its exact source creator')
        event=min(matches,key=lambda row:row['call_id'])
        selected.add(event['call_id'])
        ports.append(dict(role='ordinal_site_'+format(site['ordinal'],'06d'),creator_call=event['call_id'],
            wrapper=event['outputs'][0],**abi,expected_HOST_bytes_sha256=hashlib.sha256(raw).hexdigest(),
            evaluation_source_site=site,training=False,additional_rng_or_optimizer_updates=0))
    return ports,selected


def bind_source_fields(plan, source, document, *, step, micro, begin, end, excluded=()):
    """Bind exact source words, including probability uploads after prepare."""
    import torch

    if document.get('schema') != 'NATIVE_OBSERVED_ORDINAL_INPUTS_V1':
        raise ValueError('Unknown original ordinal source declaration')
    frames = [row for row in document['frames'] if row['update'] == step and row['micro'] == micro]
    if len(frames) != 1:
        raise ValueError('Original ordinal inputs need one actual microbatch frame')
    frame, = frames
    excluded = set(excluded)
    creators = [event for event in plan['events'] if begin <= event['call_id'] < end
                and event['kind'] in ('create_owned_host', 'create_borrowed_host')
                and event['call_id'] not in excluded]
    ports, selected = [], set()
    for site, value in observed_source_values(frame):
        raw = value.contiguous().view(torch.uint8).numpy().tobytes()
        code = {torch.float32: 0, torch.int32: 12}[value.dtype]
        abi = dict(shape=list(value.shape), stride=list(value.stride()), itemsize=value.element_size(),
                   data_type_enum=code, bytes=len(raw))
        if site['shape'] != abi['shape'] or site['data_type_enum'] != code or site['itemsize'] != abi['itemsize']:
            raise ValueError('Observed ordinal source has a different typed ABI')
        matches = []
        for event in creators:
            payload, = event['host_payloads']
            if event['call_id'] in selected or any(payload[key] != expected for key, expected in abi.items()):
                continue
            source.seek(payload['offset'])
            if source.read(payload['bytes']) == raw:
                matches.append(event)
        replay = None
        if len(matches) != 1:
            from .native_ordinal_replay import verify_same_input_replay
            replay = verify_same_input_replay(plan, document, frame, site, matches, raw)
        event = min(matches, key=lambda row: row['call_id'])
        selected.update(row['call_id'] for row in matches)
        role = 'ordinal_site_' + format(site['ordinal'], '06d')
        ports.append(dict(role=(role if micro == 0 else f'micro{micro}.' + role),
            creator_call=event['call_id'], wrapper=event['outputs'][0], **abi,
            expected_HOST_bytes_sha256=hashlib.sha256(raw).hexdigest(),
            source_ordinal=site['ordinal'], microbatch_index=micro,
            absolute_completed_microsteps=frame['absolute_completed_microsteps'],
            source_site=site, **(dict(source_replay=replay,
                source_replay_creators=replay['targets']) if replay is not None else {})))
    return ports, selected


def ordinal_placeholders(program, active, *, microbatch_index=0):
    """Typed transport only; the bound device producer supplies all RNG words."""
    import torch
    from .native_input_tape import digest

    actual = {row[0]: row for row in active.ports if row[0].startswith('ordinal_site_')}
    producer = program.get('experimental_device_original_ordinal_rng')
    if not actual:
        return {}
    if producer is None or 'ordinal_inputs' not in program:
        raise ValueError('Ordinal transport requires its bound original device producer')
    item = program['ordinal_inputs']
    clock = producer.get('clock', {})
    if clock.get('contract') != CLOCK_CONTRACT or clock.get('source_inputs') != item:
        raise ValueError('Ordinal transport requires its bound absolute microbatch device clock')
    if type(microbatch_index)is not int or microbatch_index<0:
        raise ValueError('Ordinal transport requires the actual microbatch index')
    if digest(item['path']) != item['sha256']:
        raise ValueError('Observed ordinal source declaration changed')
    document = json.loads(Path(item['path']).read_text())
    authorized = {}
    if document.get('schema') == DIRECT_INPUTS:
        if document["geometry"] != program["geometry"]:
            raise ValueError("Direct ordinal input geometry changed")
        for role, site in direct_ordinal_sites(document["controller"], document["geometry"]).items():
            authorized[role] = {(site['data_type_enum'], site['itemsize'], tuple(site['shape']))}
    elif document.get('schema') == 'NATIVE_OBSERVED_ORDINAL_INPUTS_V1':
        for frame in document['frames']:
            for site in frame['sites']:
                role = 'ordinal_site_' + format(site['ordinal'], '06d')
                authorized.setdefault(role, set()).add((site['data_type_enum'], site['itemsize'], tuple(site['shape'])))
    else:
        raise ValueError('Unknown ordinal source declaration')
    result = {}
    for role, (_, code, width, shape, stride, size) in actual.items():
        if (code, width, tuple(shape)) not in authorized.get(role, ()) or code not in (0, 12):
            raise ValueError('Ordinal placeholder differs from its observed original source ABI')
        wire_role=(role if microbatch_index==0 else f'micro{microbatch_index}.'+role)
        producer_ports=[row for rows in producer.get('body_ports',{}).values()for row in rows]
        matching=[row for row in producer_ports if row['input_role']==wire_role
                  and row['microbatch_index']==microbatch_index
                  and (row['data_type_enum'],row['itemsize'],tuple(row['shape']),tuple(row['stride']),row['bytes'])
                      ==(code,width,tuple(shape),tuple(stride),size)]
        if not matching:
            raise ValueError('Ordinal placeholder has no exact bound device-producer port')
        value = torch.zeros(shape, dtype={0: torch.float32, 12: torch.int32}[code], device='cpu')
        if tuple(value.stride()) != tuple(stride) or value.numel() * value.element_size() != size:
            raise ValueError('Ordinal placeholder extent or stride changed')
        result[role] = value
    return result


def attach_ordinal_auxiliary(program, ordinary, contract):
    if 'ordinal_inputs' not in program:
        return ordinary
    def for_update(batch, active, *, optimizer_update, microbatch_index):
        if hasattr(ordinary,'for_update'):
            values=dict(ordinary.for_update(batch,active,optimizer_update=optimizer_update,microbatch_index=microbatch_index))
        else:
            values=dict(ordinary.for_contract(batch,active)if hasattr(ordinary,'for_contract')else ordinary(batch))
        values.update(ordinal_placeholders(program, active,microbatch_index=microbatch_index))
        return values
    def for_contract(batch,active):
        return for_update(batch,active,optimizer_update=None,microbatch_index=0)
    def prepare(batch):
        active = contract.for_batch(batch) if hasattr(contract, 'for_batch') else contract
        return for_contract(batch, active)
    prepare.for_contract = for_contract
    prepare.for_update = for_update
    return prepare


def capture_ordinal_frame(engine, batch, *, update, micro, expected_microstep):
    import torch
    from .dense_lora_input_dropout import dropout_state_controller
    from .dense_promoted_dropout import OrdinalFP32DropoutController
    from .dense_ordinal_probability_tiles import PreparedOrdinalProbability
    from .training_dropout import DropoutMaskController

    controller=dropout_state_controller(engine)
    if not isinstance(controller,OrdinalFP32DropoutController):
        return None  # Other stochastic contracts retain their own admission.
    input_owner=getattr(engine,'lora_input_dropout_runtime',engine)
    active=getattr(input_owner,'_active',None)
    sequence=int(batch['input_ids'].shape[1]);batch_size=int(batch['input_ids'].shape[0])
    if (type(update)is not int or update<1 or type(micro)is not int or micro<0
            or type(expected_microstep)is not int or not 0<=expected_microstep<2**32
            or engine.packed.shape.batch_size!=batch_size
            or active is None or active.training is not True or active.sequence!=sequence
            or active.frame!=controller.frame(training=True)
            or controller.microstep!=expected_microstep):
        raise ValueError('Native ordinal capture requires the actual current input generation')
    observed=input_owner.profile.sites_by_sequence[sequence]
    controlled=controller.sites_by_sequence[sequence]
    if len(observed)!=len(controlled)or set(active.values)!={row['path']for row in controlled}:
        raise ValueError('Native ordinal capture changed the actual stochastic consumer roster')
    rows=[]
    for ordinal,(site,owned)in enumerate(zip(observed,controlled,strict=True)):
        for key in ('path','probability','elements','packed_start'):
            if site[key]!=owned[key]:raise ValueError('Native ordinal consumer identity changed: '+key)
        if tuple(site['shape'])!=owned['shape']:
            raise ValueError('Native ordinal consumer geometry changed')
        value=active.values[site['path']]
        record=dict(ordinal=ordinal,role=site['role'],source_path=site['path'],
                    coefficient_shape=list(owned['shape']),probability=site['probability'])
        if site['role']=='probability':
            if (not isinstance(value,PreparedOrdinalProbability)or value.path!=site['path']
                    or value.ordinal!=ordinal or value.frame!=active.frame
                    or value.consumer_signature!=controller.consumer_signature
                    or value.original_site_seed!=DropoutMaskController._seed_for(controller,ordinal)
                    or value.geometry.tokens!=sequence or value.geometry.batch_size!=batch_size
                    or value.geometry.probability!=site['probability']
                    or value.pages.device.type!='cpu'or value.pages.dtype!=torch.int32
                    or tuple(value.pages.shape)!=value.geometry.metadata_shape):
                raise ValueError('Native ordinal probability needs its actual compact source state pages')
            record.update(semantic='ATTENTION_PROBABILITY_MT_STATE_PAGES',input=value.provenance(),
                          shape=list(value.pages.shape),data_type_enum=12,itemsize=4)
        else:
            if (not isinstance(value,torch.Tensor)or value.dtype!=torch.float32
                    or tuple(value.shape)!=owned['shape']):
                raise ValueError('Native ordinal coefficients must preserve their actual FP32 geometry')
            record.update(semantic='ORIGINAL_ORDINAL_FP32_COEFFICIENTS',
                          shape=list(value.shape),data_type_enum=0,itemsize=4)
        rows.append(record)
    return dict(schema='NATIVE_OBSERVED_ORDINAL_INPUT_FRAME_V1',update=update,micro=micro,
                actual_B=batch_size,actual_S=sequence,absolute_completed_microsteps=expected_microstep,
                controller=controller.provenance(),sites=rows,
                actual_window_clock_contract='ONE_INCREMENT_PER_RETIRED_ACTUAL_MICROBATCH',
                stochastic_values_or_model_tensors_retained=False)

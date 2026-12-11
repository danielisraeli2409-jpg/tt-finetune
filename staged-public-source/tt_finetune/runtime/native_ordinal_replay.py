"""Prove repeated uploads of one existing same-input ordinal checkpoint.

The public input role and RNG frame remain unique. Each Source creator,
conversion and first numerical consumer stays explicit and separately owned.
No pointer-number alias inference or new stochastic value is admitted.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

CONTRACT = 'SAME_SOURCE_ORDINAL_REPLAY_TARGETS_V1'
CHECKPOINT = 'ordinal_original_forward_inputs_same_stochastic_input_local_checkpoint_v1'


def _pin(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def expand_source_ports(ports):
    """One logical public port, all separately captured Source creators."""
    used = set()
    for port in ports:
        targets = port.get('source_replay_creators')
        if targets is None:
            if port['creator_call'] in used:
                raise ValueError('Source creator is owned by two logical input roles')
            used.add(port['creator_call'])
            yield port
            continue
        proof = port.get('source_replay')
        if (not isinstance(proof, dict) or proof.get('contract') != CONTRACT
                or len(targets) != 2 or proof.get('targets') != targets
                or targets[0]['creator_call'] != port['creator_call']
                or targets[0]['wrapper'] != port['wrapper']
                or port['source_site']['semantic'] != 'ATTENTION_PROBABILITY_MT_STATE_PAGES'
                or proof['source_site'] != port['source_site']
                or port['source_ordinal'] != port['source_site']['ordinal']
                or port['role'] != (f"micro{port['microbatch_index']}." if port['microbatch_index'] else '')
                    + 'ordinal_site_' + format(port['source_ordinal'], '06d')
                or proof['source_words_sha256'] != port['expected_HOST_bytes_sha256']
                or proof['frame']['absolute_completed_microsteps'] != port['absolute_completed_microsteps']
                or proof['frame']['micro'] != port['microbatch_index']):
            raise ValueError('Repeated ordinal creator lost its exact source/site/frame proof')
        for index, target in enumerate(targets):
            if target['creator_call'] in used:
                raise ValueError('Repeated Source creator belongs to two input roles or replay targets')
            used.add(target['creator_call'])
            yield dict(port, creator_call=target['creator_call'], wrapper=target['wrapper'],
                       source_replay_target_index=index)


def verify_same_input_replay(plan, document, frame, site, matches, raw):
    """Only the actual completed one-forward/one-local-remat owner qualifies.

    Full captured bytes establish the value; original binary/port identities
    establish its numerical consumer. HOST pointer values grant no authority.
    """
    if len(matches) != 2 or site['semantic'] != 'ATTENTION_PROBABILITY_MT_STATE_PAGES':
        raise ValueError('Original ordinal input requires one exact source creator: ' + site['source_path'])
    try:
        identity = plan['original_capture']
        capture_path = Path(identity['path'])
        if _pin(capture_path) != identity:
            raise ValueError('Ordinal replay source capture identity changed')
        capture = json.loads(capture_path.read_text())
        if capture['events'] != plan['events']:
            raise ValueError('Ordinal replay events differ from their pinned source capture')
        if any(capture[key] for key in ('recording_failed', 'captures_device_intermediate_payloads',
                'retains_runtime_tensor_handles', 'adds_waits_readbacks_or_numerical_operations', 'trace_replay')):
            raise ValueError('Ordinal replay requires the unchanged literal source capture')
        result_path = capture_path.parent / 'SOURCE_RESULT.json'
        result_identity = _pin(result_path)
        result = json.loads(result_path.read_text())
        ordinal_identity = plan['ordinal_inputs']
        if _pin(ordinal_identity['path']) != ordinal_identity:
            raise ValueError('Ordinal replay source input declaration changed')
        if json.loads(Path(ordinal_identity['path']).read_text()) != document:
            raise ValueError('Ordinal replay source declaration differs from its pinned inputs')
        checkpoint = result['native_gradient_checkpointing']
        report = result['execution']['native_owner_provenance']['forward_input_checkpoint_storage'][str(frame['actual_S'])]
        frames = [row for row in document['frames'] if row['actual_S'] == frame['actual_S']]
        probability_sites = [row for row in frame['sites']
                             if row['semantic'] == 'ATTENTION_PROBABILITY_MT_STATE_PAGES']
        count = len(frames) * len(probability_sites)
        if (result['status'] != 'completed' or checkpoint['status'] != 'bound_existing_native_owner'
                or checkpoint['owner'] != 'tt_finetune.runtime.dense_ordinal_checkpoint_lifetime.OrdinalForwardInputLifetime'
                or checkpoint['checkpoint_schedule'] != CHECKPOINT or report['contract'] != CHECKPOINT
                or report['state'] != 'done' or report['failed'] is not False
                or report['captured_original_forward_inputs'] != count
                or report['local_rematerializations'] != count
                or report['completed_local_backwards'] != count
                or report['completed_backward_generations'] != len(frames)
                or report['retained_original_forward_inputs'] != 0
                or report['active_expanded_checkpoint_layers'] != 0
                or report['same_actual_original_probability_inputs'] is not True
                or report['new_RNG_draws_for_replay'] != 0
                or report['parameter_refresh_during_replay'] is not False
                or any(len([row for row in own['sites'] if row['source_path'] == site['source_path']
                            and row['ordinal'] == site['ordinal']
                            and row['semantic'] == site['semantic']]) != 1 for own in frames)):
            raise ValueError('Repeated ordinal uploads lack the actual completed same-input rematerialization owner')
        events = plan['events']
        layouts = {event['layout_wrapper_global_id']: event for event in events if event['kind'] == 'getLayout'}
        images = {row['binary_id']: row for row in plan['binaries']}
        targets, keys = [], []
        for event in sorted(matches, key=lambda row: row['call_id']):
            if event['kind'] != matches[0]['kind'] or event['inputs'] or len(event['outputs']) != 1:
                raise ValueError('Ordinal replay creator changed its actual factory ownership')
            wrapper, = event['outputs']
            uses = [row for row in events if wrapper in row['inputs']]
            if len(uses) != 1 or uses[0]['kind'] != 'toLayout' or uses[0]['inputs'] != [wrapper]:
                raise ValueError('Ordinal replay needs exactly one original conversion per source creator')
            conversion, = uses
            if len(conversion['outputs']) != 1 or conversion['call_id'] <= event['call_id']:
                raise ValueError('Ordinal replay conversion target/order changed')
            layout = layouts[conversion['layout_wrapper_global_id']]
            device_root, = conversion['outputs']
            consumers = [row for row in events if device_root in row['inputs']]
            if not consumers:
                raise ValueError('Ordinal replay input has no original numerical consumer')
            consumer = consumers[0]
            if (consumer['kind'] != 'submit' or consumer['call_id'] <= conversion['call_id']
                    or consumer['inputs'].count(device_root) != 1):
                raise ValueError('Ordinal replay first consumer is not its literal original numerical port')
            image = images[layout['binary_id']]
            consumer_image = images[consumer['binary_id']]
            if _pin(image['path']) != {key: image[key] for key in ('path', 'sha256')}:
                raise ValueError('Ordinal replay conversion image changed')
            if _pin(consumer_image['path']) != {key: consumer_image[key] for key in ('path', 'sha256')}:
                raise ValueError('Ordinal replay first consumer image changed')
            port = consumer['inputs'].index(device_root)
            if (layout['binary_id'], layout['program'], layout['input_port']) != (
                    consumer['binary_id'], consumer['program'], port):
                raise ValueError('Ordinal replay conversion differs from the first actual consumer input port')
            targets.append(dict(creator_call=event['call_id'], wrapper=wrapper,
                conversion_call=conversion['call_id'], conversion_output=device_root,
                layout=conversion['layout_wrapper_global_id'], retain_option=conversion['retain_option'],
                layout_source=dict(binary_id=layout['binary_id'], image=image,
                                   program=layout['program'], port=layout['input_port']),
                first_consumer=dict(call=consumer['call_id'], binary_id=consumer['binary_id'],
                    image=consumer_image, program=consumer['program'], port=port,
                    inputs=len(consumer['inputs']), outputs=len(consumer['outputs']))))
            keys.append((image['sha256'], layout['program'], layout['input_port'], conversion['retain_option'],
                         consumer_image['sha256'], consumer['program'], port,
                         len(consumer['inputs']), len(consumer['outputs'])))
        if len(set(keys)) != 1 or len({row['wrapper'] for row in targets}) != 2 or len({
                row['conversion_output'] for row in targets}) != 2:
            raise ValueError('Ordinal replay target/consumer identity differs from the original forward input')
        return dict(contract=CONTRACT, source_capture=identity, source_result=result_identity,
            ordinal_inputs=ordinal_identity, source_site=site,
            frame={key: frame[key] for key in ('update', 'micro', 'absolute_completed_microsteps', 'actual_B', 'actual_S')},
            source_words_sha256=hashlib.sha256(raw).hexdigest(), targets=targets,
            completed_same_input_owner=report, logical_input_roles=1,
            additional_RNG_draws=0, extra_microclock_advances=0,
            original_creators_conversions_and_consumers_preserved=True,
            physical_alias_credit=False)
    except (KeyError, OSError, TypeError) as error:
        raise ValueError('Repeated ordinal uploads lack complete pinned same-input source provenance') from error

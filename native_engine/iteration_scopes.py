"""Original reversible iteration-local Binary scope preparation.

Relocated from prepare_modular_iteration_scopes_069.normalize unchanged.
This is not content-based instance sharing. The returned runtime requirement
must be carried through the original private-device-template preparation;
this function alone never authorizes Native execution.
"""
from bisect import bisect_right
from collections import defaultdict
import copy
from .structural import templates


def normalize(plan):
    result = copy.deepcopy(plan)
    events = result['events']
    begins = [step['begin_call'] for step in plan['steps']]
    span = begins[2] - begins[1]
    structural = [dict(step, body_end_call=(begins[i + 1] - 1 if i + 1 < len(begins) else begins[i] + span - 1))
                  for i, step in enumerate(plan['steps'])]
    rows = templates(dict(plan, steps=structural))
    assert len(rows) >= 5 and len({len(row['original_calls']) for row in rows[1:]}) == 1
    images = {row['binary_id']: row for row in plan['binaries']}
    uses = defaultdict(set)
    for event in events:
        if event['kind'] in ('getLayout', 'submit'):
            uses[event['binary_id']].add(bisect_right(begins, event['call_id']))
    mappings = {}
    families = {}
    for ordinal, call in enumerate(rows[1]['original_calls']):
        first = events[call]
        if first['kind'] not in ('getLayout', 'submit'):
            continue
        original_ids = [events[row['original_calls'][ordinal]]['binary_id'] for row in rows[1:]]
        canonical = original_ids[0]
        assert all(events[row['original_calls'][ordinal]]['kind'] == first['kind'] for row in rows[1:])
        if len(set(original_ids)) == 1:
            continue
        assert len(set(original_ids)) == len(original_ids), 'NONLOCAL_BINARY_INSTANCE_GENERATION_PATTERN'
        assert uses[canonical] <= {0, 1, 2}
        assert all(uses[original] == {step} for step, original in enumerate(original_ids[1:], 3)), 'BINARY_SCOPE_ESCAPES_ITS_ITERATION'
        assert len({images[original]['sha256'] for original in original_ids}) == 1, 'NUMERICAL_IMAGE_CHANGED_BETWEEN_GENERATIONS'
        assert canonical not in families or families[canonical] == original_ids
        families[canonical] = original_ids
        for original in original_ids:
            assert original not in mappings or mappings[original] == canonical
            mappings[original] = canonical
    assert families, 'NO_ITERATION_LOCAL_BINARY_SCOPES'
    # Never combine distinct scopes within an iteration, even for equal images.
    for index in range(len(rows) - 1):
        generation = [values[index] for values in families.values()]
        assert len(generation) == len(set(generation))
    for event in events:
        if event['kind'] in ('getLayout', 'submit') and event['binary_id'] in mappings:
            event['binary_id'] = mappings[event['binary_id']]
    normalized = templates(dict(result, steps=structural))
    assert all(row['signature'] == normalized[1]['signature'] for row in normalized[2:]), 'DIVERGENCE_BEYOND_ITERATION_LOCAL_SCOPE_LABELS'
    ledger = []
    for canonical, original_ids in sorted(families.items()):
        ledger.append(dict(binary_id=canonical, image=images[canonical],
                           source_generations=[dict(step=step, binary_id=original) for step, original in enumerate(original_ids, 2)]))
    # Prove exact reversibility: no call order, wrappers, math or cache-sharing
    # relationships changed. Only generation-specific Binary labels differ.
    reversed_events = copy.deepcopy(events)
    inverse = {(row['binary_id'], item['step']): item['binary_id'] for row in ledger for item in row['source_generations']}
    for event in reversed_events:
        if event['kind'] in ('getLayout', 'submit'):
            step = bisect_right(begins, event['call_id'])
            event['binary_id'] = inverse.get((event['binary_id'], step), event['binary_id'])
    assert reversed_events == plan['events']
    result.update(iteration_local_program_scopes=ledger,
        scope_alpha_renaming_exactly_reversible=True,
        runtime_MUST_reinstantiate_private_Binary_scopes_after_step2=True,
        equal_content_Binary_scopes_MUST_NOT_be_merged=True)
    return result

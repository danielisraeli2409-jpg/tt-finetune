"""Profile-guided placement only; recorded frees remain the sole retirement rule.

Future lifetime estimates choose the end of a free span. They never authorize
aliasing, early retirement, extra capacity or a different numerical operation.
This is a HOST replay of a failed prefix, not complete model-fit evidence.
"""
import argparse
import collections
import inspect
import json
import statistics
import time
from pathlib import Path
import replay_workspace_placement9802 as original

source = inspect.getsource(original.replay)
before = "        high=mode=='high'or(mode=='small_high'and size<threshold)or(mode=='large_high'and size>=threshold)"
after = "        high=mode.get(generation,False) if isinstance(mode,dict) else mode=='high'"
assert source.count(before) == 1
exec(compile(source.replace(before, after), __file__, 'exec'), globals())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    snapshot_path = a.stage / 'FAILED_ALLOCATION_SNAPSHOT.json'
    s = json.loads(snapshot_path.read_text())
    r = json.loads((a.stage / 'RESULT.json').read_text())
    import re
    message = r['error']
    assert message.startswith('OWNED_PHASE_WORKSPACE_CAPACITY_EXCEEDED;not_a_physical_allocator_OOM;')
    value = lambda key: int(re.search(r'(?:;|^)' + key + r'=(\d+)', message)[1])
    failed = dict(bytes_per_bank=value('requested_aligned_per_bank'), alignment=value('alignment'))
    allocations, births, deaths = [], {}, {}
    for i, row in enumerate(s['allocation_receipts']):
        if row[0] == 0:
            births[row[6]] = i
            allocations.append(dict(generation=row[6], bytes_per_bank=row[8], alignment=row[10]))
        elif row[0] == 1:
            deaths[row[6]] = i
    end = len(s['allocation_receipts']) + 1
    lengths = sorted(deaths[g] - at for g, at in births.items() if g in deaths)
    assert lengths
    thresholds = sorted({0} | {lengths[int((len(lengths)-1)*q)] for q in (.5, .75, .9, .95)})
    calibration = replay(s, failed, 'high')
    assert not calibration['fits'] and calibration['all_original_saved_addresses_exact']
    cases, winner, started = [], None, time.monotonic()
    for threshold in thresholds:
        for long_high in (False, True):
            direction = {g: ((g not in deaths or deaths[g]-at > threshold) == long_high)
                         for g, at in births.items()}
            result = replay(s, failed, direction)
            result.pop('mode')
            result.update(lifetime_threshold_receipts=threshold, long_lived_high=long_high)
            cases.append(result)
            print('LIFETIME_PREFIX', threshold, long_high, 'fits', result['fits'],
                  'largest', result.get('largest_per_bank'), flush=True)
            if result['fits'] and (winner is None or result['largest_per_bank'] > winner[0]['largest_per_bank']):
                winner = result, direction
    a.output.mkdir()
    report = dict(status='ACTUAL_PREFIX_LIFETIME_PLACEMENT_REVIEW;COMPLETE_FIT_UNPROVEN',
        source_failed_snapshot=original.pin(snapshot_path), source_failure=original.pin(a.stage/'RESULT.json'),
        original_high_addresses_exact=calibration['all_original_saved_addresses_exact'],
        cases=cases, selection=None if winner is None else winner[0],
        allocation_requests=len(allocations), elapsed_seconds=time.monotonic()-started,
        direction_only_no_retirement_alias_capacity_or_math_permission=True,
        future_requests_and_complete_model_fit_not_established=True,
        producer=original.pin(__file__))
    if winner is not None:
        selected = winner[1]
        plan = dict(contract='RECORDED_PREFIX_PLACEMENT_DIRECTION_V1',
            source_failed_snapshot=original.pin(snapshot_path),
            reserved_segments_per_bank=s['physical_segments_base_and_per_bank_bytes'],
            requests=[dict(**x, high=selected[x['generation']]) for x in allocations],
            known_next_failed_request=dict(**failed, high=False),
            unchanged_actual_SDK_frees_and_all_capacity_guards_required=True,
            unknown_future_requests='ORIGINAL_HIGH_ADDRESS_BEST_FIT;NO_FIT_GUARANTEE')
        (a.output/'DIRECTION_PLAN.json').open('x').write(json.dumps(plan, indent=2)+'\n')
        report['prefix_direction_plan'] = original.pin(a.output/'DIRECTION_PLAN.json')
    (a.output/'RESULT.json').open('x').write(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()

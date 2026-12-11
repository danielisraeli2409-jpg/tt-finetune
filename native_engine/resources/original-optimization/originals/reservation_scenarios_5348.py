"""Keep retention forecasts bound to observed physical segment geometries.

Equal aggregate capacity is not equivalent placement capacity. This helper
prices every supplied reservation witness; it does not authorize allocations
or assert that a future initialization must produce one of those layouts.
"""
import json


def reservation_witness(log_path, expected_global_bytes, banks):
    found = []
    with log_path.open() as f:
        for line in f:
            if line.startswith('OWNED_SEGMENT_RESERVATIONS '):
                found.append(json.loads(line.partition(' ')[2]))
    assert len(found) == 1, 'RESERVATION_WITNESS_MUST_BE_UNAMBIGUOUS'
    value = found[0]
    segments = [tuple(row) for row in value['physical_segments_base_and_per_bank_bytes']]
    assert value['reserved_global_bytes'] == expected_global_bytes
    assert sum(size for base, size in segments) * banks == expected_global_bytes
    for i, (base, size) in enumerate(segments):
        assert base > 0 and size > 0 and size % 4096 == 0
        assert all(base + size <= b or b + n <= base for b, n in segments[:i])
    return segments


def forecast_scenarios(model, replacements, holds, scenarios):
    original = model.timeline.segments
    results = []
    try:
        for name, segments in scenarios:
            model.timeline.segments = segments
            results.append(dict(scenario=name, forecast=model.replay(replacements, holds)))
    finally:
        model.timeline.segments = original
    return dict(fits=all(r['forecast']['fits'] for r in results), scenarios=results,
        scope='OBSERVED_RESERVATION_SCENARIOS;NOT_FUTURE_PLACEMENT_OR_HARDWARE_ACCEPTANCE',
        actual_candidate_capture_still_required=True)

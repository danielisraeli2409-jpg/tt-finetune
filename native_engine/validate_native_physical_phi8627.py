"""Independently replay the actual integer-address phi dependency schedule.

Positive snapshot usage is required exactly when the physical graph requires
it. Acyclic graphs must use none. All old ownership/reserve gates remain.
"""
import copy


def identity(p):
    keys = ('address', 'page', 'pages', 'bytes', 'per_bank')
    assert set(p) == set(keys)
    assert all(type(p[k]) is int and p[k] > 0 for k in keys)
    assert p['page'] % 32 == 0 and p['per_bank'] % p['page'] == 0
    assert p['page'] * p['pages'] == p['per_bank'] * 8
    assert p['bytes'] <= p['per_bank'] * 8
    return tuple(p[k] for k in keys)


def same(a, b):
    return identity(a) == identity(b)


def overlap(a, b):
    return a['address'] < b['address'] + b['per_bank'] and b['address'] < a['address'] + a['per_bank']


def validate(result):
    proof = result['physical_phi_dependency_schedule']
    assert proof['contract'] == 'ACTUAL_PHYSICAL_PHI_GRAPH_AND_ORIGINAL_SCHEDULE_V1'
    assert proof['prepared_before_launch_no_execution_callbacks'] and proof['numerical_and_owner_schedule_unchanged']
    original = proof['source_transfers']
    assert len(original) == result['physical_phi_byte_transfers']
    pending = []
    for row in original:
        assert set(row) == {'destination', 'source', 'minimum_epoch'}
        src, dst = row['source'], row['destination']
        identity(src); identity(dst)
        assert all(src[k] == dst[k] for k in ('bytes', 'page', 'pages', 'per_bank'))
        if same(src, dst):
            continue
        assert not overlap(src, dst), 'PARTIAL_SELF_OVERLAP'
        duplicate = False
        for old in pending:
            if overlap(dst, old['destination']):
                assert same(dst, old['destination']) and same(src, old['source']), 'CONFLICTING_DESTINATIONS'
                duplicate = True
        if not duplicate:
            pending.append(copy.deepcopy(row))
    snapshots, groups, temporaries = 0, proof['actual_groups'], []
    for group in groups:
        assert pending and group
        ready = [i for i, row in enumerate(pending)
                 if not any(i != j and overlap(row['destination'], other['source']) for j, other in enumerate(pending))]
        if ready:
            assert group == [pending[i] for i in ready], 'NOT_ORIGINAL_TOPOLOGICAL_GROUP'
            for i in reversed(ready):
                pending.pop(i)
        else:
            sources = []
            for row in pending:
                found = next((x for x in sources if same(x['source'], row['source'])), None)
                if found is None:
                    sources.append(dict(source=row['source'], minimum_epoch=row['minimum_epoch']))
                else:
                    found['minimum_epoch'] = min(found['minimum_epoch'], row['minimum_epoch'])
            assert len(group) == len(sources)
            for actual, expected in zip(group, sources, strict=True):
                assert actual['source'] == expected['source'] and actual['minimum_epoch'] == expected['minimum_epoch']
                temp = actual['destination']
                identity(temp)
                assert all(temp[k] == actual['source'][k] for k in ('bytes', 'page', 'pages', 'per_bank'))
                assert all(not overlap(temp, x[k]) for x in original for k in ('source', 'destination'))
                assert all(not overlap(temp, x) for x in temporaries)
                temporaries.append(temp)
            for row in pending:
                snapshot, = [x for x in group if same(x['source'], row['source'])]
                row['source'] = copy.deepcopy(snapshot['destination'])
            snapshots += len(group)
    assert not pending, 'UNSCHEDULED_PHI_ASSIGNMENT'
    assert len(groups) == result['ordered_phi_transfer_epochs'] <= 8
    assert proof['original_snapshot_free_planner_accepted'] == (snapshots == 0)
    assert proof['snapshot_allocator_requests'] == snapshots
    pool = result['phi_snapshot_preallocation']
    assert pool['enabled'] and pool['additional_unplanned_owners'] == 0
    assert pool['used_preallocated_owners'] == snapshots
    assert pool['all_preallocated_owners_created_before_workspace_and_trace'] and pool['safety_reserve_unchanged']
    assert pool['actual_reserved_owner_count'] >= snapshots
    assert result['recurrent_phi_temporaries_owned_until_true_terminal_completion']
    return dict(actual_source_transfers=len(original), actual_topological_groups=len(groups),
                required_snapshot_owners=snapshots, unused_pool_is_expected_for_acyclic_graph=snapshots == 0,
                actual_physical_dependency_schedule_independently_replayed=True)


def assert_snapshot_coverage(result):
    validate(result)
    return True

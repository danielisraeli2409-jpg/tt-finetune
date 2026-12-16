"""Small regressions at the SDK observer to interval planner boundary."""
import json

import pytest

from native_engine.deferred_resource_planning import storage_intervals
from tools.sdk_deferred_resources.check_pjrt_worker import project, ownership_digest


def observer_trace(root, *, owner=4, alias_bytes=8192, transfer_before_fence=False):
    def stage(name):
        return dict(op="stage", name=name)

    def view(**fields):
        return stage("view:" + json.dumps(fields))

    def allocate(identity):
        return dict(op="allocate", id=identity, device=108, pool=0, layout=0, alignment=64,
                    bottom_up=True, bytes=16384, page=2048, per_bank=2048, address=4096)

    events = [
        stage("start"), allocate(4),
        view(op="alias", id=5, owner=owner, address=4096, borrowed=True, pool=0, layout=0,
             bytes=alias_bytes, page=2048, offset=0, per_bank=2048, alignment=64),
        dict(op="cb", device=10, cores=[[0, 0, 1, 1]], address=128, bytes=64, **{"global": False}),
        dict(op="retire", id=4, address=4096),
        view(op="end_alias", id=5),
        stage("local-partition-return"), allocate(7), stage("drained"), stage("finish"),
    ]
    if transfer_before_fence:
        events[6], events[7] = events[7], events[6]
    (root / 'DOMAINS.json').write_text(json.dumps(dict(
        dram=dict(banks=8, alignment=64, base=4096, capacity=2048),
        l1=dict(base=128, capacity=4096), grid=[2, 2])))
    (root / 'pjrt.resources.jsonl').write_text(
        ''.join(json.dumps(dict(row, seq=i)) + '\n' for i, row in enumerate(events)))


def project_storage(root):
    domain, _, _, timeline, *_ = project(root, {"drained", "finish", "local-partition-return"})
    return storage_intervals(timeline, domain=domain)


def test_alias_is_not_storage_and_early_host_release_is_not_a_fence(tmp_path):
    observer_trace(tmp_path)
    proof = project_storage(tmp_path)
    assert (proof["root_count"], proof["alias_count"], proof["peak_per_bank"]) == (2, 1, 2048)
    assert proof["live_at_boundary"] == [7]
    prior = ownership_digest(tmp_path)
    observer_trace(tmp_path, transfer_before_fence=True)
    assert project_storage(tmp_path)["peak_per_bank"] == 4096
    assert ownership_digest(tmp_path) != prior
    with pytest.raises(ValueError, match="unfenced"):
        project(tmp_path, {"start", "finish"})


def test_missing_provenance_and_escaping_extent(tmp_path):
    observer_trace(tmp_path, owner=None)
    with pytest.raises(ValueError, match="provenance"):
        project_storage(tmp_path)
    observer_trace(tmp_path, alias_bytes=32768)
    with pytest.raises(ValueError, match="extent"):
        project_storage(tmp_path)


def test_only_exact_verified_sdk_combinations_share_reshape_maps():
    from native_engine.deferred_sdk import cache_contract
    from native_engine.stock_metadata_workspace import DEFERRED_CACHE_CONTRACTS

    for libraries in DEFERRED_CACHE_CONTRACTS:
        assert cache_contract(dict(dependencies=libraries)) == libraries
        for key in libraries:
            with pytest.raises(ValueError, match="Unqualified"):
                cache_contract(dict(dependencies=libraries | {key: "0" * 64}))
        duplicate = {"other/lib64/libtt_metal.so": libraries["lib64/libtt_metal.so"]}
        with pytest.raises(ValueError, match="Unqualified"):
            cache_contract(dict(dependencies=libraries | duplicate))


def test_retain_inactive_cb_declarations_without_claiming_cores(tmp_path):
    observer_trace(tmp_path)
    events = tmp_path / "pjrt.resources.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    declaration, = [e for e in rows if e["op"] == "cb"]
    def check(cores, base, globally_allocated=False):
        declaration.update(cores=cores, address=base, **{"global": globally_allocated})
        events.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return project(tmp_path, {"drained", "finish"})
    _, _, _, _, observed, _, floor, _ = check([], 128)
    assert observed == [[[], 128, 64]] and floor == 128
    assert check([[0, 0, 0, 0]], 128)[6] == 192
    for invalid in (([], 144), ([], 128, True), (None, 128), ([[0, 0, 2, 0]], 128)):
        with pytest.raises(ValueError, match="CB domain"):
            check(*invalid)


def test_pressure_priority_cannot_change_interval_interference():
    from native_engine.deferred_resource_planning import _contiguous_pressure_order

    original = [[1, 4, 2048, 64], [2, 5, 2048, 64], [4, 7, 1024, 64], [5, 8, 1024, 64]]
    cut, priority = _contiguous_pressure_order(original)
    assert cut == 2
    for a, b in zip(original, priority, strict=True):
        assert a[2:] == b[2:]
        for c, d in zip(original, priority, strict=True):
            assert (a[1] > c[0]) == (b[1] > d[0])
            assert (a[1] == c[0]) == (b[1] == d[0])
            assert (a[0] < c[0]) == (b[0] < d[0])
    assert min(x[1]-x[0] for x in priority[:2]) > max(x[1]-x[0] for x in priority[2:])


def test_pressure_priority_checks_integer_domain():
    from native_engine.deferred_resource_planning import _contiguous_pressure_order

    with pytest.raises(ValueError, match="ABI"):
        _contiguous_pressure_order([[0, 1 << 63, 2048, 64]])


def test_fence_sequence_counts_only_physical_roots(tmp_path):
    from native_engine.pjrt_placement import barriers
    rows = [dict(op='stage', name='start'), dict(op='allocate'),
            dict(op='stage', name='view:child'), dict(op='deallocate'),
            dict(op='stage', name='local-partition-return'), dict(op='allocate'),
            dict(op='stage', name='finish')]
    (tmp_path / 'pjrt.resources.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert barriers(tmp_path) == [['start', 0], ['local-partition-return', 1], ['finish', 2]]


def test_worker_fences_cannot_leak_between_invocations():
    from tt_finetune.runtime import worker_fences
    rows = []
    with pytest.raises(ValueError, match='Overlapping'):
        with worker_fences.scope(rows.append):
            worker_fences.observe('adamw', 0)
            with worker_fences.scope(rows.append):
                pytest.fail('unexpected overlapping observers')
    worker_fences.observe('adamw', 1)
    assert rows == ['adamw-0']
    assert not worker_fences.collecting()


def test_incomplete_worker_scope_cannot_authorize_execution(tmp_path):
    from native_engine.pjrt_placement import approve
    (tmp_path / 'UNBOUND.json').write_text('{}')
    with pytest.raises(ValueError, match='Discovery keys'):
        approve({}, tmp_path, 5)


def test_interleaved_worker_uses_observed_l1_above_cbs_and_checks_actual_roots(tmp_path):
    from pathlib import Path
    from native_engine.pjrt_resources import propose, verify_bound

    packer = Path(__file__).resolve().parents[1] / "native_engine/resources/original-optimization/originals/pack_interval_offsets10064"

    observer_trace(tmp_path)
    domain_file = tmp_path / "DOMAINS.json"
    domains = json.loads(domain_file.read_text())
    domains["l1"].update(banks=4, alignment=16, capacity=192)
    domain_file.write_text(json.dumps(domains))
    trace = tmp_path / "pjrt.resources.jsonl"
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    owners = [dict(op="allocate", id=i, device=108, pool=1, layout=0, alignment=16,
                   bottom_up=False, bytes=2, page=2, per_bank=16, address=addr)
              for i, addr in [(10, 256), (11, 192)]]
    # A release on HOST before a completion fence cannot permit address reuse.
    events[4:4] = [owners[0], dict(op="retire", id=10, address=256), owners[1]]

    def save():
        trace.write_text("".join(json.dumps(dict(row, seq=i))+"\n" for i, row in enumerate(events)))

    save()
    fences = {"local-partition-return", "drained", "finish"}
    plan = propose(tmp_path, packer, fences)
    assert plan["l1_floor"] == 192
    assert plan["l1_peak_per_bank"] == 128
    assert plan["peak_per_bank"] == 2048
    assert {r["address"] for r in plan["roots"] if r["pool"]} == {192, 256}
    for event in events:
        if event.get("id") in (10, 11):
            event["address"] = plan["roots"][event["id"] - 9]["address"]
    save()
    receipt = dict(hardware_run=False, unexpected=0, allocated=4, retired=2,
                   live_until_close=2, peak_per_bank=[2048, 128])
    (tmp_path/"BOUND.json").write_text(json.dumps(receipt))
    assert verify_bound(tmp_path, plan, fences) == receipt
    owners[1]["address"] -= 16
    save()
    with pytest.raises(ValueError, match="owner differs"):
        verify_bound(tmp_path, plan, fences)
    narrow = tmp_path / "narrow"
    narrow.mkdir()
    domains["l1"]["capacity"] -= 64
    (narrow / domain_file.name).write_text(json.dumps(domains))
    (narrow / trace.name).write_text(trace.read_text())
    with pytest.raises(ValueError, match="NO_PLACEMENT_ABOVE_SHARED_CB_FLOOR"):
        propose(narrow, packer, fences)


def confirmed_worker(folder, *, release_late, marker=True):
    observer_trace(folder)
    trace = folder / 'pjrt.resources.jsonl'
    start, root, view, cb, release, end, done, allocate, drained, finish = map(
        json.loads, trace.read_text().splitlines())
    group = [done, release, end] if release_late else [release, end, done]
    if marker:
        group.append(dict(op="stage", name="allocation-fenced"))
    rows = [start, root, view, cb, *group, allocate, drained, finish]
    trace.write_text(''.join(json.dumps(dict(row, seq=i))+'\n' for i,row in enumerate(rows)))
    (folder/'MOCK_QUERIES.json').write_text(json.dumps(dict(
        allocation_fence_version=1, released=1, confirmations=1, extra_drains=int(release_late))))


@pytest.mark.parametrize("phase", ["forward-3", "backward-0", "adamw-1"])
def test_phase_label_during_unfenced_disposals(tmp_path, phase):
    observer_trace(tmp_path)
    stream = tmp_path / "pjrt.resources.jsonl"
    rows = [json.loads(line) for line in stream.read_text().splitlines()]
    # No actual drain between the phase and the following allocation. The
    # pending root must remain unavailable for the entire interval.
    rows.pop(6)
    (tmp_path / "MOCK_QUERIES.json").write_text(json.dumps(dict(
        allocation_fence_version=1, released=1, confirmations=0)))

    def moved(index, label=phase):
        events = rows[:index] + [dict(op="stage", name=label)] + rows[index:]
        stream.write_text("".join(json.dumps(dict(e, seq=i)) + "\n" for i,e in enumerate(events)))
        return ownership_digest(tmp_path), project_storage(tmp_path)

    early = moved(4)
    assert early[1]["peak_per_bank"] == 4096
    assert moved(5) == moved(6) == early
    assert moved(2)[0] != early[0]  # Before a new alias.
    assert moved(3)[0] != early[0]  # Before CB construction.
    assert moved(7)[0] != early[0]  # After the next allocation.
    assert moved(4, "unknown") != moved(6, "unknown")
    assert moved(4, "adamw-9")[0] != moved(4, "adamw-10")[0]
    with pytest.raises(ValueError, match="No completion"):
        moved(4, "local-partition-return")


def test_late_release_equivalence_requires_preallocation_drain(tmp_path):
    confirmed_worker(tmp_path, release_late=False)
    prior = ownership_digest(tmp_path)
    verified = project_storage(tmp_path)
    confirmed_worker(tmp_path, release_late=True)
    assert project_storage(tmp_path) == verified
    assert ownership_digest(tmp_path) == prior
    confirmed_worker(tmp_path, release_late=True, marker=False)
    with pytest.raises(ValueError, match="No completion"):
        project_storage(tmp_path)


def test_allocation_confirmations_are_not_host_stages_or_cache_hits(tmp_path):
    confirmed_worker(tmp_path, release_late=True)
    receipt = tmp_path/'MOCK_QUERIES.json'
    info = json.loads(receipt.read_text())
    info['released'] += 1
    receipt.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Incomplete PJRT"):
        project_storage(tmp_path)
    receipt.unlink()
    with pytest.raises(ValueError, match="Missing allocation fence"):
        project_storage(tmp_path)


def test_changed_ownership_cannot_be_hidden_by_release_group(tmp_path):
    confirmed_worker(tmp_path, release_late=True)
    stream = tmp_path / "pjrt.resources.jsonl"
    rows = [json.loads(row) for row in stream.read_text().splitlines()]
    rows[5], rows[7] = rows[7], rows[5]
    stream.write_text(''.join(json.dumps(dict(row, seq=i))+'\n' for i,row in enumerate(rows)))
    with pytest.raises(ValueError, match="during allocation fence"):
        project_storage(tmp_path)


def test_group_holds_addresses_not_views_or_sdk_owners():
    from native_engine.pjrt_resources import _retain_until_drain, _retained_returns
    from native_engine.pjrt_placement import _verify_drain_epochs

    def root(n, size):
        return dict(id=n, event="describe", bytes_per_bank=size, pool=0, owner=None)

    def release(n):
        return dict(id=n, event="retire")

    tape = [root(10, 192), release(10), root(11, 64), root(12, 64), release(11),
            root(13, 64), release(12), release(13), root(14, 64), release(14),
            root(15, 128), release(15)]
    cuts = {1:"forward-0", 3:"forward-0", 4:"forward-0", 5:"backward-0", 6:None}
    returns = _retained_returns(range(6), tape, cuts, 64)
    assert returns == [3]
    live = _retain_until_drain(tape, cuts, returns)
    assert live.index(root(13,64)) < live.index(release(11)) < live.index(root(14,64))
    assert tape.index(release(11)) < tape.index(root(13,64))
    gates = [["local-partition-return", i] for i in cuts] + [["finish", 6]]
    rows = [dict(address=a, pool=0, per_bank=b, death=d)
            for a,b,d in [(0,192,1),(0,64,3),(64,64,4),(128,64,4),(0,64,5),(0,128,6)]]
    _verify_drain_epochs(rows, gates, returns, 64)
    rows[3]["address"] = 0
    _verify_drain_epochs(rows, gates, [], 64)
    with pytest.raises(ValueError, match="before a certified"):
        _verify_drain_epochs(rows, gates, returns, 64)
    rows[3]["pool"] = 1
    _verify_drain_epochs(rows, gates, returns, 64)
    with pytest.raises(ValueError, match="Invalid held"):
        _verify_drain_epochs(rows, gates, [2], 64)


@pytest.mark.parametrize("next_phase,eligible", [
    ("backward-7", True), ("backward-8", False), ("adamw-7", False),
    ("checkpoint-read-7", False), ("export-read", False),
])
def test_adjoint_requires_forward_return_and_same_update_confirmation(tmp_path, next_phase, eligible):
    confirmed_worker(tmp_path, release_late=True)
    path = tmp_path / "pjrt.resources.jsonl"
    events = []
    for event in map(json.loads, path.read_text().splitlines()):
        if event.get("name") == "local-partition-return":
            events.append(dict(op="stage", name="forward-7"))
        if event.get("name") == "allocation-fenced":
            events.append(dict(op="stage", name=next_phase))
        events.append(event)
    path.write_text(''.join(json.dumps(dict(row, seq=i))+'\n' for i,row in enumerate(events)))
    cuts, pairs = {}, {}
    project(tmp_path, {"local-partition-return","drained","finish"}, cuts=cuts, handoffs=pairs)
    assert cuts[1] is None
    assert pairs == ({1: ("forward-7","backward-7")} if eligible else {})


def test_joined_returns_preserve_interior_pressure_drains_and_separate_updates():
    from native_engine.pjrt_resources import _adjoint_cuts

    cuts = {1:"forward-0", 2:"forward-0", 3:"forward-0", 4:None,
            5:"backward-0", 6:"backward-0", 7:"backward-0", 8:None, 9:"forward-1"}
    pairs = {4: ("forward-0", "backward-0")}
    assert _adjoint_cuts(cuts, pairs, [2]) == cuts
    assert _adjoint_cuts(cuts, pairs, [6]) == cuts
    assert _adjoint_cuts({**cuts, 6:None}, pairs, [2,6]) == {**cuts, 6:None}
    entries = set()
    joined = _adjoint_cuts(cuts, pairs, [2,6], entries=entries)
    assert entries == {1}
    assert all(joined[i] == "forward-0" for i in range(1,8))
    assert joined[8] is None and joined[9] == "forward-1" and cuts[4] is None


def test_no_wait_group_can_use_l1_bank_slack_twice():
    from native_engine.pjrt_resources import _retained_returns
    tape = []
    for i in range(4):
        tape.extend([dict(id=i, event="describe", owner=None, bytes_per_bank=16, pool=1),
                     dict(id=i, event="retire")])
    cuts = {i: "backward-0" for i in range(1, 5)}
    assert not _retained_returns(range(4), tape, cuts, 64)
    assert not _retained_returns(range(4), tape, cuts, 64, dram_capacity=4096)
    for event in tape:
        if event["event"] == "describe":
            event["pool"] = 0
    assert not _retained_returns(range(4), tape, cuts, 64, dram_capacity=191)
    assert _retained_returns(range(4), tape, cuts, 64, entries={1}, dram_capacity=191) == []
    assert _retained_returns(range(4), tape, cuts, 64, entries={1}, dram_capacity=192) == [1, 3]
    assert _retained_returns(range(4), tape, cuts, 64, dram_capacity=192) == [2]
    assert _retained_returns(range(4), tape, cuts, 64, dram_capacity=256) == [2, 3]


def test_drain_proof_requires_every_retained_owner_marker(tmp_path):
    from native_engine.pjrt_resources import _training_events
    confirmed_worker(tmp_path, release_late=False)
    receipt = tmp_path/"MOCK_QUERIES.json"
    proof = dict(json.loads(receipt.read_text()), allocation_fence_version=2,
                 retained_at=[1], deferred_returns=1)
    receipt.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="Missing or unexpected"):
        list(_training_events(tmp_path))
    events = tmp_path/"pjrt.resources.jsonl"
    events.write_text(events.read_text().replace("allocation-fenced", "allocation-retained"))
    assert list(_training_events(tmp_path))
    with pytest.raises(ValueError, match="Unverified deferred worker"):
        project_storage(tmp_path)
    proof["deferred_returns"] += 1
    receipt.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="Wrong retained"):
        list(_training_events(tmp_path))


def test_delayed_retirement_needs_single_queue_and_raw_release_proof(tmp_path):
    from native_engine.pjrt_resources import _training_events
    confirmed_worker(tmp_path, release_late=True)
    receipt = tmp_path / "MOCK_QUERIES.json"
    proof = dict(json.loads(receipt.read_text()), allocation_fence_version=3,
                 retained_at=[1], retained_late_at=[1], deferred_returns=1, extra_drains=0)
    events = tmp_path / "pjrt.resources.jsonl"
    events.write_text(events.read_text().replace("allocation-fenced", "allocation-retained"))
    dispatch = tmp_path / "DISPATCH.json"
    queue = dict(bytes=4096, issue=3072, completion=1024)
    dispatch.write_text(json.dumps([queue]))
    receipt.write_text(json.dumps(proof))
    assert list(_training_events(tmp_path))
    with pytest.raises(ValueError, match="Unverified deferred worker"):
        project_storage(tmp_path)
    for wrong in ([], [0], [2], [1, 1], [True]):
        receipt.write_text(json.dumps(dict(proof, retained_late_at=wrong)))
        with pytest.raises(ValueError, match="delayed retirement"):
            list(_training_events(tmp_path))
    receipt.write_text(json.dumps(proof))
    dispatch.write_text(json.dumps([queue, queue]))
    with pytest.raises(ValueError, match="delayed retirement"):
        list(_training_events(tmp_path))
    dispatch.write_text(json.dumps([queue]))
    rows = list(map(json.loads, events.read_text().splitlines()))
    rows[4:7] = [rows[5], rows[6], rows[4]]
    events.write_text(''.join(json.dumps(dict(row, seq=i))+'\n' for i, row in enumerate(rows)))
    with pytest.raises(ValueError, match="Unwitnessed delayed retirement"):
        list(_training_events(tmp_path))


def _terminal_trace(path, releases, *, stage="terminal", fenced=True, drained=True):
    # Non-monotonic raw identities. Two independent roots, two views on the first.
    observer_trace(path)
    file = path / "pjrt.resources.jsonl"
    start, root, _, cb, *_ = map(json.loads, file.read_text().splitlines())
    def view(alias, parent, address):
        return dict(op="stage", name="view:" + json.dumps(dict(
            op="alias", id=alias, owner=parent, address=address, borrowed=True,
            pool=0, layout=0, bytes=8192, offset=0, page=2048, per_bank=2048,
            alignment=64)))
    rows = [start, dict(root, id=90), view(93, 90, 4096), view(94, 90, 4096),
            dict(root, id=7, address=6144), view(12, 7, 6144), cb,
            dict(op="stage", name=stage)]
    for item in releases:
        if item == 'cb':
            rows.append(cb)
        elif isinstance(item, str):
            rows.append(dict(op="stage", name=item))
        elif item in (90, 7):
            rows.append(dict(op="retire", id=item, address={90:4096, 7:6144}[item]))
        else:
            rows.append(dict(op="stage", name="view:" + json.dumps(dict(op="end_alias", id=item))))
    if drained:
        rows.append(dict(op="stage", name="drained"))
    rows.append(dict(op="stage", name="finish"))
    file.write_text(''.join(json.dumps(dict(row, seq=i))+'\n' for i,row in enumerate(rows)))
    if fenced:
        (path/"MOCK_QUERIES.json").write_text(json.dumps(dict(
            allocation_fence_version=1, released=2, confirmations=0, extra_drains=0)))
    else:
        (path/"MOCK_QUERIES.json").unlink(missing_ok=True)
    domains = path/"DOMAINS.json"
    data = json.loads(domains.read_bytes())
    data["dram"]["capacity"] = 4096
    domains.write_text(json.dumps(data))
    return ownership_digest(path), project(path, {"drained", "finish"})


def test_terminal_unwind_groups_disjoint_generations_only(tmp_path):
    original = _terminal_trace(tmp_path, [90, 93, 94, 7, 12])
    assert _terminal_trace(tmp_path, [7, 12, 90, 93, 94]) == original
    assert _terminal_trace(tmp_path, [7, 90, 93, 12, 94]) == original
    # A different view order on one owner, or an earlier release of a live
    # view, is observable and must not acquire the same ownership proof.
    for seq in ([90, 94, 93, 7, 12], [93, 90, 94, 7, 12], [90, 93, 7, 12]):
        assert _terminal_trace(tmp_path, seq)[0] != original[0]
    with pytest.raises((KeyError, ValueError)):
        _terminal_trace(tmp_path, [90, 93, 93, 7, 12])


@pytest.mark.parametrize('control', ['cb', 'local-partition-return', 'finish', 'unknown'])
def test_no_terminal_reordering_across_a_resource_or_marker(tmp_path, control):
    left = _terminal_trace(tmp_path, [90, 93, 94, control, 7, 12])[0]
    right = _terminal_trace(tmp_path, [7, 12, control, 90, 93, 94])[0]
    assert left != right


@pytest.mark.parametrize('opts', [dict(stage='export-read'), dict(fenced=False), dict(drained=False)])
def test_only_a_certified_terminal_drain_admits_disjoint_unwind(tmp_path, opts):
    assert (_terminal_trace(tmp_path, [90, 93, 94, 7, 12], **opts)[0] !=
            _terminal_trace(tmp_path, [7, 12, 90, 93, 94], **opts)[0])


def test_pressure_drain_requires_actual_worker_receipt(tmp_path):
    from pathlib import Path
    from native_engine.pjrt_placement import COMPLETIONS, _verify_drain_epochs, barriers
    from native_engine.pjrt_resources import propose, verify_bound

    packer = Path(__file__).resolve().parents[1] / "native_engine/resources/original-optimization/originals/pack_interval_offsets10064"
    observer_trace(tmp_path, transfer_before_fence=True)
    # The first owner (and its view) was retired, but no partition has
    # returned yet. Only one of the two allocations fits in the domain.
    plan = propose(tmp_path, packer, COMPLETIONS, group_partitions=True)
    assert plan["pressure_drains"] == [1]
    assert [r["address"] for r in plan["roots"]] == [4096, 4096]
    gates = barriers(tmp_path)
    _verify_drain_epochs(plan["roots"], gates, [], 64, [1])
    with pytest.raises(ValueError, match="Invalid pressure drain"):
        _verify_drain_epochs(plan["roots"], gates, [], 64, [2])
    receipt = dict(hardware_run=False, unexpected=0, allocated=2, retired=1,
                   live_until_close=1, peak_per_bank=[2048, 0])
    path = tmp_path / "BOUND.json"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="differs after binding"):
        verify_bound(tmp_path, plan, COMPLETIONS)
    receipt["pressure_drains"] = [1]
    path.write_text(json.dumps(receipt))
    assert verify_bound(tmp_path, plan, COMPLETIONS) == receipt
    fenced = tmp_path / "already-fenced"
    fenced.mkdir()
    observer_trace(fenced)
    assert not propose(fenced, packer, COMPLETIONS, group_partitions=True)["pressure_drains"]


def test_pressure_drain_never_retires_an_active_owner(tmp_path):
    from pathlib import Path
    from native_engine.pjrt_placement import COMPLETIONS
    from native_engine.pjrt_resources import propose

    packer = Path(__file__).resolve().parents[1] / "native_engine/resources/original-optimization/originals/pack_interval_offsets10064"
    observer_trace(tmp_path)
    path = tmp_path / "pjrt.resources.jsonl"
    events = [json.loads(row) for row in path.read_text().splitlines()]
    events.insert(4, events.pop(7))
    path.write_text("".join(json.dumps(dict(e, seq=i)) + "\n" for i,e in enumerate(events)))
    with pytest.raises(ValueError, match="LIVE_BYTES_EXCEED"):
        propose(tmp_path, packer, COMPLETIONS, group_partitions=True)


def test_order_only_complete_adjacent_independent_retirements():
    from native_engine.pjrt_resources import _order_retired_groups

    a = ((1, 2, "a"), {"op": "retire"})
    b = ((1, 1, "b"), {"op": "retire"})
    view = ((2, 3, "a"), {"op": "end_alias"})
    batch = [a, b, view]
    _order_retired_groups(batch, 0)
    assert batch == [b, a, view]
    for barrier in ("stage", "allocate", "end_alias", "alias", "cb", "complete"):
        batch = [a, ((2, 0, "other"), {"op": barrier}), b]
        _order_retired_groups(batch, 0)
        assert batch[0] == a and batch[-1] == b
    with pytest.raises(ValueError, match="Duplicate retirement"):
        _order_retired_groups([a, b, a], 0)

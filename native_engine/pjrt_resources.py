"""Project a drained PJRT worker trace into the existing interval packer.

This device-free control covers storage roots of a fenced call sequence. It
does not infer alias or cache lifetime from tensor shapes and cannot authorize
training. A release is reusable only across an observed completion fence.
"""
import json
from math import lcm
import hashlib
import os
from pathlib import Path

from native_engine.deferred_resource_planning import StorageDomain, bank_extent, plan_storage_intervals


def worker_pair(manifest, controllers, *, training=False):
    """Require identical module bindings across both PJRT roles and the Resident controller."""
    from tt_finetune.runtime.native_input_tape import digest

    expected = controllers["physical"]["proof"]
    roles = {"mock": "isolated_assembly", "component": "physical_component"}
    if training:
        roles["training"] = "planned_execution"
    if set(manifest) != roles.keys():
        raise ValueError("Incomplete PJRT build group")
    output = {}
    checked = {}
    for key, role in roles.items():
        pin = manifest[key]
        path = Path(pin["path"]).resolve(strict=True)
        if digest(path) != pin["sha256"]:
            raise ValueError("PJRT control receipt changed")
        from .installed_sdk import SCHEMA, load_role
        build = load_role(path)
        if build.get("schema") == SCHEMA:
            same_bindings = (expected.get("schema") == SCHEMA and expected["bindings"] == build["bindings"])
        else:
            same_bindings = build["bindings"].items() <= expected["dependencies"].items()
        library = path.parent / "worker.so"
        deps = build["dependencies"]
        if (build["role"] != role or build["authorization_to_train"] is not False
                or build["worker"] != str(library) or str(library) not in deps
                or build["libraries"] != expected["libraries"]
                or not expected["dependencies"].items() <= deps.items()
                or {Path(f).name for f in build["bindings"]} != {"matmul.o", "generic.o"}
                or not same_bindings):
            raise ValueError("Worker and controller require different SDK inputs")
        for name, sha in deps.items():
            if name not in checked:
                checked[name] = digest(name)
            if checked[name] != sha:
                raise ValueError("Changed worker dependency " + name)
        output[key] = build
    if len({b["dependencies"][b["worker"]] for b in output.values()}) != len(roles):
        raise ValueError("PJRT assembly and hardware controls must be distinct")
    return output


def verify_worker_mappings(build, plugin_identity):
    from native_engine.worker import loaded_file_paths
    from native_engine.deferred_sdk import LIBRARIES
    from tt_finetune.runtime.native_input_tape import digest

    if os.environ.get("LD_PRELOAD") != build["worker"]:
        raise ValueError("Unexpected worker library binding")
    mapped = loaded_file_paths()
    if any(Path(p).name in {"controller.so", "unified_native.so"} for p in mapped):
        raise ValueError("Unexpected additional runtime in worker")
    allowed = build["dependencies"] | {plugin_identity["path"]: plugin_identity["sha256"]}
    identities = {}
    for name in LIBRARIES | {"worker.so", "pjrt_plugin_tt.so"}:
        path, = [p for p in mapped if Path(p).name == name]
        if allowed.get(path) != digest(path):
            raise ValueError("Unexpected PJRT dependency " + path)
        identities[name] = dict(path=path, sha256=allowed[path])
    return identities


ALLOCATION_FENCE = "allocation-fenced"
RETAINED = "allocation-retained"


def _terminal_disposals(batch):
    """Order independent, already dead roots within the final drain only.

    The export path and the resource walk unwind different Python frames.
    Destructors may consequently run in a different order after terminal.
    Preserve the complete stream for each root, including the relative order
    of its views. Never move a retirement across an acquisition, a live-owner
    view release, a phase marker, a CB event, or a completion boundary.
    """
    for i in range(len(batch) - 1, -1, -1):
        key, event = batch[i]
        if event["op"] == "stage":
            if event["name"] != "terminal":
                return
            break
    else:
        return

    _order_retired_groups(batch, i + 1)


def _order_retired_groups(batch, start):
    """Canonicalize simultaneous, complete owner disposals within a single gap.

    A different order between roots changes no allocation or completion
    frontier. Keep every root-local event in order. An unrelated end-of-view
    (including a view outliving an earlier retirement) forbids grouping.
    """
    groups = {}
    for key, event in batch[start:]:
        # Only retirements and end-of-view events with a dead root enter
        # this suffix. Every owner must retire in this same interval.
        if event["op"] not in ("retire", "end_alias"):
            return
        root = key[2]
        if event["op"] == "retire":
            if root in groups:
                raise ValueError("Duplicate retirement in the same disposal group")
            groups[root] = []
        elif root not in groups:
            return
        groups[root].append((key, event))
    ordered = sorted(groups.values(), key=lambda group: group[0][0][1])
    batch[start:] = [pair for group in ordered for pair in group]


def _training_events(directory):
    """Only the worker that confirms the next allocation may group finalizers.

    XLA can retire several storage owners while the HOST observes a partition
    return. Their order within that disposal group is immaterial if no buffer,
    view or CB was created and every released owner was drained before reuse.
    Keep the raw trace intact. Delay comparison to the *later* certified edge.
    """
    directory = Path(directory)
    receipt = directory / "MOCK_QUERIES.json"
    stats = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
    version = stats.get("allocation_fence_version")
    if version not in (None, 1, 2, 3):
        raise ValueError("Unknown PJRT completion contract")
    active, order, batch = {}, {}, []
    gates = released = next_id = 0
    armed = confirmed = False
    held = set(stats.get("retained_at", []))
    if bool(held) != (version in (2, 3)):
        raise ValueError("Missing retained address contract")
    # A delayed finalizer may use a retained range only in a single
    # hardware queue domain. Reconstruct this proof from the raw ordering
    # before grouping any disposal events for logical comparison.
    late = stats.get("retained_late_at", [])
    if version == 3:
        dispatch = json.loads((directory / "DISPATCH.json").read_bytes())
        if (not isinstance(dispatch, list) or len(dispatch) != 1
                or not isinstance(dispatch[0], dict)
                or not isinstance(late, list) or not late
                or any(type(n) is not int or n not in held for n in late)
                or late != sorted(set(late))):
            raise ValueError("Invalid delayed retirement contract")
    elif late != []:
        raise ValueError("Unversioned delayed retirement")
    observed_late = []
    releases_on_return = 0
    allocations = retained_count = 0
    witnessed = set()
    with (directory / "pjrt.resources.jsonl").open() as stream:
        for seq, line in enumerate(stream):
            event = json.loads(line)
            if event["seq"] != seq:
                raise ValueError("Discontinuous SDK observations")
            if event["op"] == "stage" and event["name"].startswith("view:"):
                event = json.loads(event["name"][5:])
                if event["op"] not in ("alias", "end_alias"):
                    raise ValueError("Unexpected alias observation")
            kind = event["op"]
            name = event["name"] if kind == "stage" else None
            if name == "local-partition-return" and allocations in held:
                retained_count += 1
                witnessed.add(allocations)
            if kind == "allocate":
                allocations += 1
            if version is None:
                if name in (ALLOCATION_FENCE, RETAINED):
                    raise ValueError("Missing allocation fence receipt")
                yield event
                continue
            if name in (ALLOCATION_FENCE, RETAINED):
                if (name == RETAINED) != (allocations in held):
                    raise ValueError("Missing or unexpected address retention")
                # Normalize only the logical owner journal. The separate
                # physical proof extends these owners through a real drain.
                if version == 3 and name == RETAINED and released != releases_on_return:
                    observed_late.append(allocations)
                event["name"] = ALLOCATION_FENCE
                if not armed or confirmed:
                    raise ValueError("Unpaired allocation fence")
                gates += 1
                confirmed = True
                # Only adjacent disposals can commute. In particular never
                # move an end-of-view across its live root's retirement.
                phases = [item for _, item in batch if item["op"] == "stage"]
                yield from phases
                yield from (item for key, item in sorted(batch, key=lambda pair:pair[0])
                            if item["op"] != "stage")
                batch.clear()
                yield event
                continue
            if confirmed and kind != "allocate":
                raise ValueError("Resource change during allocation fence")
            if name in ("local-partition-return", "drained", "finish"):
                armed = True
                releases_on_return = released
            if kind == "allocate":
                if armed != confirmed:
                    raise ValueError("No completion before allocation")
                armed = confirmed = False
            if kind in ("allocate","alias"):
                identity = event["id"]
                if identity in order:
                    raise ValueError("Repeated active SDK identity")
                order[identity] = next_id
                next_id += 1
                active[identity] = identity if kind == "allocate" else active[event["owner"]]
            elif kind in ("retire", "end_alias"):
                identity = event["id"]
                parent = active.pop(identity)
                ordinal = order.pop(identity)
                if kind == "retire":
                    released += 1
                    batch.append(((1,ordinal,identity), event))
                    continue
                if parent not in active:
                    batch.append(((2,ordinal,parent), event))
                    continue
            elif kind == "stage" and name not in ("drained", "finish"):
                # A numerical phase label only records the current allocation
                # ordinal. Unlike a partition return, it never drains a queue.
                # The worker can emit it while XLA runs the final destructors
                # for the preceding phase. Put the label before an adjacent
                # run of releases without commuting two destructors or moving
                # a release across a new view, CB, allocation or completion.
                phase, _, index = name.partition("-")
                if (phase in ("forward", "backward", "adamw") and index.isdecimal()
                        and all(item["op"] != "stage" for _, item in batch)):
                    yield event
                    continue
                batch.append(((0,0), event))
                continue
            if name == "drained":
                _terminal_disposals(batch)
            elif kind == "allocate" and len(batch) > 1:
                # The live map has already consumed every raw event. Sort
                # only the adjacent releases immediately before acquisition.
                # This is not a drain and grants no earlier address reuse.
                _order_retired_groups(batch, 0)
            yield from (item for _,item in batch)
            batch.clear()
            yield event
    yield from (item for _,item in batch)
    if observed_late != late:
        raise ValueError("Unwitnessed delayed retirement")
    if held != witnessed or retained_count != stats.get("deferred_returns", 0):
        raise ValueError("Wrong retained partition boundary")
    if version and (confirmed or gates != stats["confirmations"] or released != stats["released"]):
        raise ValueError("Incomplete PJRT allocation fence evidence")


def project(directory, completions, *, storage_control=False, cuts=None, retained=(), handoffs=None):
    directory = Path(directory)
    if set(completions) - {'local-partition-return', 'drained', 'finish'}:
        raise ValueError("Cannot recycle storage at an unfenced worker event")
    receipt = directory / "MOCK_QUERIES.json"
    stats = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
    if stats.get("allocation_fence_version") in (2, 3):
        if not retained or list(retained) != stats.get("retained_at"):
            raise ValueError("Unverified deferred worker completions")
    elif retained or stats.get("retained_at"):
        raise ValueError("Missing deferred worker completion evidence")
    phase = None
    domains = json.loads((directory / 'DOMAINS.json').read_bytes())
    dram = domains['dram']
    l1 = domains['l1']
    floor = l1['base']
    roots, timeline, pending, live, cb, phases = [], [], [], {}, [], []
    mesh = None
    aliases, active_views, view_history = {}, {}, []
    for e in _training_events(directory):
        kind = e['op']
        if kind == 'alias':
            parent = e['owner']
            if parent in live:
                identity = live[parent]
                relationship = ['root', identity]
            elif parent in active_views:
                identity = active_views[parent]
                relationship = ['view', aliases[parent]]
            else:
                raise ValueError("Missing SDK provenance for a borrowed buffer")
            root = roots[identity]
            if (root['id'] not in live or e['id'] in aliases or e['id'] in live
                    or any(e[k] != root[k] for k in ('address','pool','layout','alignment'))
                    or type(e['borrowed']) is not bool):
                raise ValueError("Invalid alias of a physical generation")
            aliases[e['id']] = len(aliases)
            active_views[e['id']] = identity
            view_history.append([len(roots), len(phases), len(cb), 'alias', relationship, identity,
                                 e['offset'], e['bytes'], e['page'], e['per_bank'], e['borrowed']])
            timeline.append(dict(event='describe', borrowed=e['borrowed'], offset=e['offset'], owner=parent,
                id=e['id'], allocator_identity=mesh, alignment=e['alignment'], pool=e['pool'],
                layout=e['layout'], bytes=e['bytes'], page_bytes=e['page'], bytes_per_bank=e['per_bank']))
        elif kind == 'end_alias':
            # A mesh mirror's wrapper may outlive its backing storage. The
            # allocator, never wrapper destruction, determines root validity.
            owner = roots[active_views.pop(e['id'])]
            view_history.append([len(roots), len(phases), len(cb), 'end', aliases[e['id']], owner['id'] in live])
            timeline.append(dict(event='retire', id=e['id']))
        elif kind == 'stage':
            name = e['name']
            if cuts is not None:
                if name in completions or name == ALLOCATION_FENCE:
                    key = len(roots)
                    scope = phase if name in ("local-partition-return", ALLOCATION_FENCE) else None
                    # A partition can return its top gradient in forward and
                    # confirm the same allocation ordinal in its adjoint. Keep
                    # this precise pair distinct from an arbitrary null cut.
                    if handoffs is not None:
                        handoffs.pop(key, None)
                        if (name == ALLOCATION_FENCE and scope and scope.startswith("backward-")
                                and scope[9:].isdecimal() and cuts.get(key) == "forward-" + scope[9:]
                                and phases[-2:] == ["local-partition-return", scope]):
                            handoffs[key] = (cuts[key], scope)
                    if key in cuts and cuts[key] != scope:
                        scope = None
                    cuts[key] = scope
                else:
                    phase = name if name.startswith(("forward-", "backward-")) else None
            if e['name'] != ALLOCATION_FENCE:
                phases.append(e['name'])
            if e['name'] in completions or e['name'] == ALLOCATION_FENCE:
                timeline.extend(pending)
                pending.clear()
        elif kind == 'allocate':
            if mesh is None:
                mesh = e['device']
            if (e['device'] != mesh or e['pool'] not in (0, 1) or e['layout'] != 0
                    or not e['bytes'] or type(e['bottom_up']) is not bool or e['id'] in live or e['id'] in aliases):
                raise ValueError("Expected unique interleaved DRAM or L1 owners on one mesh")
            pool = l1 if e["pool"] else dram
            page, align = e["page"], pool["alignment"]
            if (page <= 0 or e["bytes"] % page or e["alignment"] != align
                    or (e["pool"] and e["bottom_up"])):
                raise ValueError("Invalid interleaved PJRT page or direction")
            pages = (e["bytes"] // page + pool["banks"] - 1) // pool["banks"]
            if e["per_bank"] != pages * ((page + align - 1) // align * align):
                raise ValueError("Wrong PJRT tensor footprint")
            live[e['id']] = len(roots)
            roots.append(dict(e))
            timeline.append(dict(event='describe', borrowed=False, offset=0, owner=None,
                id=e['id'], allocator_identity=mesh, alignment=e['alignment'], pool=e['pool'],
                layout=e['layout'], bytes=e['bytes'], page_bytes=e['page'], bytes_per_bank=e['per_bank']))
        elif kind == 'retire':
            root = roots[live.pop(e['id'])]
            if root['address'] != e['address']:
                raise ValueError("Retired a different physical generation")
            root['death'] = len(roots)
            pending.append(dict(event='retire', id=e['id']))
        elif kind == 'cb':
            end = e['address'] + e['bytes']
            # ProgramImpl::allocate_circular_buffers_ calls track_allocate_cb
            # even when its validated CoreRangeSet is empty. Neither the
            # allocation nor the CB configuration loops touch a core in that
            # case. Keep the declaration in the replay proof, with zero
            # physical effect only for an explicit empty range set at base.
            if (e['global'] or not isinstance(e['cores'], list)
                    or (not e['cores'] and e['address'] != l1['base'])
                    or e['bytes'] <= 0 or e['address'] < l1['base']
                    or end > l1['base'] + l1['capacity']
                    or any(not (0 <= x <= u < domains['grid'][0] and 0 <= y <= v < domains['grid'][1])
                           for x, y, u, v in e['cores'])):
                raise ValueError("Unsupported CB domain")
            if e['cores']:
                floor = max(floor, end)
            cb.append([e['cores'], e['address'], e['bytes']])
        elif kind != 'end_cb':
            raise ValueError("Unknown PJRT resource event")
    if pending or (not cb and not storage_control) or not roots or not phases or phases[-1] != 'finish':
        raise ValueError("Incomplete or undrained PJRT resource sequence")
    # Cache owners may outlive the worker fence. Keep them live in the packer
    # and bind them to the allocator's explicit terminal generation. Never
    # invent retirement events or infer host reachability from equal sizes.
    for i in live.values():
        roots[i]['death'] = len(roots) + 1
    domain = StorageDomain('dram', 0, 0, dram['base'], dram['capacity'],
                           dram['banks'], dram['alignment'], mesh)
    if retained:
        if cuts is None:
            raise ValueError("Missing physical drain points")
        timeline = _retain_until_drain(timeline, cuts, retained)
    return domain, domains, roots, timeline, cb, phases, floor, view_history


def ownership_digest(folder):
    """Check the order of drains and retirements even between consecutive allocations."""
    trace = hashlib.sha256()
    identities = {}
    for event in _training_events(folder):
        if event["op"] in ("allocate", "alias"):
            if event["id"] in identities:
                raise ValueError("An SDK generation was reused")
            identities[event["id"]] = len(identities)
        # Addresses are bound independently. Device and Buffer object IDs
        # differ between processes, the allocation generation does not.
        for key in ("seq", "device", "address"):
            event.pop(key, None)
        for key in ("id", "owner"):
            if key in event:
                event[key] = identities[event[key]]
        trace.update(json.dumps(event, separators=(",", ":"), sort_keys=True).encode() + b"\n")
    return trace.hexdigest()


def _adjoint_cuts(cuts, handoffs, held, *, entries=None):
    """Join only uninterrupted phases. Never move a pressure or explicit drain.

    A phase's first and last returns border a different scope. Interior
    returns already requiring completion indicate a partitioned working set.
    Preserve those schedules. Reprice the joined intervals before placement.
    """
    if not handoffs:
        return cuts
    retained = set(held)
    groups = {}
    for n, name in sorted(cuts.items()):
        if name:
            groups.setdefault(name, []).append(n)
    result = cuts.copy()
    positions = {n: i for i, n in enumerate(sorted(cuts))}
    for n, (forward, backward) in handoffs.items():
        left, right = groups.get(forward, []), groups.get(backward, [])
        if (not left or not right or not left[-1] < n < right[0]
                or positions[right[-1]] - positions[left[0]] != len(left) + len(right)
                or not retained.issuperset(left[1:-1]) or not retained.issuperset(right[1:-1])):
            continue
        result[n] = forward
        result.update(dict.fromkeys(right, forward))
        if entries is not None:
            entries.add(left[0])
    return result


def _retained_returns(roots, timeline, cuts, unit, *, dram_capacity=None, entries=()):
    """Merge adjacent synchronous XLA returns only within the same training phase.

    The SDK still retires each owner at its original destructor. The *address*
    remains unavailable until the next global drain. The default is bounded
    by the original per-bank high water in each pool, including bank rounding.
    A second DRAM candidate can spend spare space if it leaves room for one
    complete additional partition. Only interval placement can prove a fit.
    """
    if not cuts:
        return []
    edges = sorted({0, len(roots), *cuts})
    volumes = [[0, 0, 0, 0] for _ in edges]
    live = {}
    start = born = 0
    for e in timeline:
        while start + 1 < len(edges) and born >= edges[start + 1]:
            start += 1
        if e["event"] == "describe" and e["owner"] is None:
            size = bank_extent(e["bytes_per_bank"], unit)
            pool = e["pool"]
            volumes[start][pool] += size
            live[e["id"]] = pool, size
            born += 1
        elif e["event"] == "retire" and e["id"] in live:
            pool, size = live.pop(e["id"])
            if edges[start] != born:
                raise ValueError("Storage became recyclable outside a worker fence")
            volumes[start][pool+2] += size
    if born != len(roots):
        raise ValueError("Incomplete worker pressure timeline")
    peak = [0, 0]
    active = [0, 0]
    for volume in volumes:
        for pool in (0, 1):
            active[pool] += volume[pool] - volume[pool+2]
            peak[pool] = max(peak[pool], active[pool])
    if dram_capacity is not None:
        budget = dram_capacity - max(v[0] for v in volumes)
        peak[0] = max(peak[0], budget)
    active, outstanding = [0, 0], [0, 0]
    retained = []
    for i, (n, volume) in enumerate(zip(edges, volumes, strict=True)):
        # A confirmed forward entry can keep its own addresses until a
        # later return. Its predecessor stays drained, so outstanding is
        # the live set at entry. Never bridge an update or a pressure cut.
        merge = (0 < n < len(roots) and cuts.get(n) and cuts[n] == cuts.get(edges[i+1])
                 and (cuts.get(edges[i-1]) == cuts[n] or n in entries)
                 and all(outstanding[p] + volume[p] <= peak[p] for p in (0, 1)))
        if merge:
            retained.append(n)
        for pool in (0, 1):
            active[pool] += volume[pool] - volume[pool+2]
            outstanding[pool] = outstanding[pool]+volume[pool] if merge else active[pool]
    return retained


def _retain_until_drain(timeline, cuts, retained):
    """Extend only root intervals. Keep actual destructor, alias and CB proofs."""
    if not retained:
        return timeline
    hold = set(retained)
    if len(hold) != len(retained) or not hold <= cuts.keys():
        raise ValueError("Unknown or duplicate retained return")
    result, pending, owners = [], [], set()
    born = 0
    for e in timeline:
        if e["event"] == "describe" and e["owner"] is None:
            if pending and born in cuts and born not in hold:
                result.extend(pending)
                pending.clear()
            owners.add(e["id"])
            born += 1
        elif e["event"] == "retire" and e["id"] in owners:
            owners.remove(e["id"])
            if born in hold:
                pending.append(e)
                continue
        result.append(e)
    if pending:
        raise ValueError("Unconfirmed deferred retirement")
    return result


def _pressure_drains(roots, cuts, domain):
    """Find partitions that cannot keep all retired DRAM until the next return.

    Use the actual page-rounded allocation sizes and destructor ordinals.
    Consider earlier completion only for partitions that exceed the domain.
    Live owners and borrowed views are never selected for early retirement.
    """
    released = {}
    for r in roots:
        if not r["pool"] and r["death"] < len(roots):
            n = r["death"]
            released[n] = released.get(n, 0) + bank_extent(r["per_bank"], domain.alignment)
    pending, drains = [], []
    used = 0
    for at, r in enumerate(roots):
        if at in released:
            pending.append(at)
        if at in cuts:
            used -= sum(released[i] for i in pending)
            pending.clear()
        if not r["pool"]:
            used += bank_extent(r["per_bank"], domain.alignment)
        if used > domain.capacity_per_bank and pending:
            # No shorter interval can be used until both the bound worker
            # and the real worker have completed these exact queue drains.
            drains.extend(pending)
            used -= sum(released[i] for i in pending)
            pending.clear()
    return drains


def _fence_retirements(roots, timeline, cuts, drains):
    """Move recycling up to a certified drain, never move a destructor.

    The original journal, owner deaths, and all aliases remain immutable.
    The interval planner alone sees a different completion frontier.
    """
    if not drains:
        return timeline
    selected = set(drains)
    if (drains != sorted(selected) or selected.intersection(cuts)
            or any(type(n) is not int or not 0 < n < len(roots) for n in drains)):
        raise ValueError("Invalid additional worker drain")
    pending = {}
    for root in roots:
        if root["death"] in selected:
            pending[root["id"]] = root["death"]
    if selected != set(pending.values()):
        raise ValueError("No retirement at additional worker drain")
    cuts.update(dict.fromkeys(drains))
    release_at = {n: [] for n in drains}
    for e in timeline:
        if e["event"] == "retire" and e["id"] in pending:
            release_at[pending[e["id"]]].append(e)
    if sum(map(len, release_at.values())) != len(pending):
        raise ValueError("Lost deferred retirement")
    result = []
    born = 0
    for e in timeline:
        if e["event"] == "describe" and e["owner"] is None:
            if born in release_at:
                result.extend(release_at[born])
            born += 1
        elif e["event"] == "retire" and e["id"] in pending:
            continue
        result.append(e)
    return result


def propose(folder, packer, completions, *, group_partitions=False):
    cuts, handoffs = {}, {}
    domain, domains, roots, timeline, cb, stages, floor, views = project(
        folder, completions, cuts=cuts if group_partitions else None, handoffs=handoffs)
    drains = _pressure_drains(roots, cuts, domain) if group_partitions else []
    timeline = _fence_retirements(roots, timeline, cuts, drains)
    retained = _retained_returns(roots, timeline, cuts, domain.alignment)
    entries = set()
    paired = _adjoint_cuts(cuts, handoffs, retained, entries=entries)
    packed = None
    expand = paired == cuts and not drains and bool(retained)
    if paired != cuts or expand:
        candidate = _retained_returns(roots, timeline, paired, domain.alignment, entries=entries,
                                      dram_capacity=domain.capacity_per_bank if expand else None)
        if len(candidate) > len(retained):
            packed = _place(folder, packer, domain, domains, roots, floor,
                            _retain_until_drain(timeline, paired, candidate), grouped=True, trial=True)
            if packed is not None:
                retained = candidate
    selected = packed is not None
    if not selected:
        packed = _place(folder, packer, domain, domains, roots, floor,
                        _retain_until_drain(timeline, cuts, retained), grouped=bool(retained))
    if packed is None:
        # Interval fragmentation can still prevent a fit at the same live
        # peak. Reuse the complete discovery and the original drain policy.
        retained = []
        packed = _place(folder, packer, domain, domains, roots, floor, timeline, grouped=False)
    rows, peaks, terminal = packed
    return dict(contract='PJRT_PREPARATION_CONTROL_V1', admission=False, domains=domains, roots=rows,
                live_until_close=terminal, views=views, ownership_sha256=ownership_digest(folder),
                completions=sorted(completions), retained_at=retained, pressure_drains=drains,
                **({"adjoint_handoffs": True} if selected and not expand else {}),
                **({"dram_grouping": True} if selected and expand else {}),
                peak_per_bank=peaks[0], l1_peak_per_bank=peaks[1], l1_floor=floor, cb=cb, stages=stages)


def _place(folder, packer, domain, domains, roots, floor, timeline, *, grouped, trial=False):
    streams = [[], []]
    pools = {}
    for event in timeline:
        key = event['id']
        if event['event'] == 'describe':
            if key in pools:
                raise ValueError("Duplicate PJRT allocation identity")
            pools[key] = event['pool']
        streams[pools[key]].append(event)
    addresses, peaks, boundary = {}, [0, 0], []
    for pool, events in enumerate(streams):
        if not events:
            continue
        window, unit = domain, None
        if pool:
            l1 = domains['l1']
            unit = lcm(l1["alignment"], domain.alignment)
            upper = l1["base"] + l1["capacity"]
            lower = (floor + unit - 1) // unit * unit
            if upper % unit or lower >= upper or unit != domain.alignment:
                raise ValueError("No verified interleaved L1 window above compiled CBs")
            window = StorageDomain("l1", 1, 0, lower, upper - lower, l1["banks"],
                                   l1["alignment"], domain.allocator_identity)
        prefix = 'candidate-' if trial else 'grouped-' if grouped else ''
        planned = plan_storage_intervals(events, domain=window, _l1_unit=unit,
            directory=Path(folder) / (prefix + ('intervals-l1' if pool else 'intervals')),
            packer=packer)
        if grouped and planned['status'] == 'NO_PLACEMENT_FOUND;NOT_CAPACITY_PROOF':
            return None
        if trial and planned['status'] in ('VERIFIED_LIVE_BYTES_EXCEED_DOMAIN',
                                            'NO_PLACEMENT_ABOVE_SHARED_CB_FLOOR'):
            return None
        if planned['status'] != 'RECORDED_DOMAIN_PLACEMENT_VERIFIED':
            raise ValueError(window.name + ": " + planned['status'])
        peaks[pool] = planned["peak_per_bank"]
        boundary.extend(planned["live_at_boundary"])
        for interval, request in zip(planned["intervals"], planned["placement"]["requests"], strict=True):
            addresses[interval["object_id"]] = window.base_per_bank + request["offset_per_bank"]
        del planned
    rows = []
    for root in roots:
        fields = {k: root[k] for k in ('pool','bytes','page','per_bank','alignment','bottom_up','death')}
        rows.append(dict(fields, address=addresses.pop(root["id"])))
    terminal = [i for i, row in enumerate(rows) if row['death'] == len(rows) + 1]
    if addresses or sorted(roots[i]['id'] for i in terminal) != sorted(boundary):
        raise ValueError("Planner changed terminal ownership")
    return rows, peaks, terminal


def verify_bound(folder, proposal, completions, *, physical=False):
    if (Path(folder) / 'UNBOUND.json').exists():
        raise ValueError("Discovery keys cannot prove physical storage")
    held = proposal.get("retained_at", [])
    drains = proposal.get("pressure_drains", [])
    cuts, handoffs = {}, {}
    domain, domains, roots, timeline, cb, stages, floor, views = project(
        folder, completions, cuts=cuts if held or drains else None, retained=held if physical else (),
        handoffs=handoffs)
    if drains:
        if _pressure_drains(roots, cuts, domain) != drains or set(held).intersection(drains):
            raise ValueError("Wrong worker pressure drains after binding")
        timeline = _fence_retirements(roots, timeline, cuts, drains)
    if proposal.get('dram_grouping') and (not held or drains or proposal.get('adjoint_handoffs')):
        raise ValueError("Conflicting DRAM return grouping")
    if held and not physical:
        expected = _retained_returns(roots, timeline, cuts, domain.alignment)
        if proposal.get('adjoint_handoffs'):
            entries = set()
            paired = _adjoint_cuts(cuts, handoffs, expected, entries=entries)
            if paired == cuts:
                raise ValueError("Unconfirmed forward/backward handoff")
            expected = _retained_returns(roots, timeline, paired, domain.alignment, entries=entries)
        elif proposal.get('dram_grouping'):
            if not expected or _adjoint_cuts(cuts, handoffs, expected) != cuts:
                raise ValueError("Unconfirmed DRAM grouping scope")
            candidate = _retained_returns(roots, timeline, cuts, domain.alignment,
                                          dram_capacity=domain.capacity_per_bank)
            if len(candidate) <= len(expected):
                raise ValueError("No additional worker returns can be held")
            expected = candidate
        if expected != held:
            raise ValueError("Different worker retention epochs after binding")
    report = json.loads((Path(folder) / 'BOUND.json').read_bytes())
    if (report.get("pressure_drains", []) != drains
            or domains != proposal['domains'] or cb != proposal['cb'] or stages != proposal['stages']
            or views != proposal.get('views', [])
            or proposal['ownership_sha256'] != ownership_digest(folder)
            or proposal['completions'] != sorted(completions)
            or floor != proposal['l1_floor'] or report['unexpected'] or report['hardware_run'] is not physical
            or report['allocated'] != len(roots)
            or report['live_until_close'] != len(proposal['live_until_close'])
            or report['retired'] + report['live_until_close'] != len(roots)
            or report['peak_per_bank'][0] > proposal['peak_per_bank']
            or report['peak_per_bank'][1] > proposal.get('l1_peak_per_bank', 0)):
        raise ValueError("PJRT resource scope differs after binding")
    for root, expected in zip(roots, proposal['roots'], strict=True):
        if any(root[k] != value for k, value in expected.items()):
            raise ValueError("PJRT owner differs after binding")
    return report

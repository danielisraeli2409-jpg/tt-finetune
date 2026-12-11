"""Schedule literal pure SSA operations to reduce live descriptor storage.

No arithmetic, precision, tensor descriptor, runtime binary or kernel changes.
The memory objective is an interface estimate with no alias or SDK-temporary
credit. Only original non-forced deallocations may move, after their last use.
This is an experimental compiler pass; actual allocation and timing decide fit.
"""
from modular_phase_resource_geometry_001 import device_bytes

PURE = frozenset(('LoadCachedOp', 'SliceOp', 'ReshapeOp', 'ToLayoutOp', 'RMSNormOp',
    'MatmulOp', 'ReductionOp', 'EltwiseBinaryOp', 'EltwiseTernaryWhereOp',
    'EltwiseUnaryOp', 'TypecastOp', 'EltwiseBinaryCompositeScalarOp',
    'EltwiseBinaryCompositeOp', 'PadOp', 'RepeatOp'))


def refs(value):
    if isinstance(value, dict):
        if 'global_id' in value and 'desc' in value:
            yield value
        else:
            for v in value.values():
                yield from refs(v)
    elif isinstance(value, list):
        for v in value:
            yield from refs(v)


def graph(root):
    initial = {r['global_id'] for r in root['inputs']}
    public = {r['global_id'] for r in root['outputs']}
    defined = set(initial)
    nodes, frees, descriptors = [], {}, {r['global_id']: r for r in root['inputs']}
    cached_prefix = []
    numerical_seen = False
    for index, op in enumerate(root['operations']):
        kind, value = op['type_type'], op['type']
        if kind == 'DeallocateOp':
            if value['force']:
                raise ValueError('FORCED_DEALLOCATION_NOT_REORDERABLE')
            gid = value['in']['global_id']
            if gid not in defined or gid in frees or gid in public:
                raise ValueError('INVALID_OR_PUBLIC_OUTPUT_DEALLOCATION')
            frees[gid] = index
            continue
        if kind not in PURE:
            raise ValueError('UNPROVED_OPERATION_EFFECTS:' + kind)
        if any(value.get(k) not in (None, False) for k in
               ('inplace', 'in_place', 'optional_output_tensor', 'output_tensor')):
            raise ValueError('MUTABLE_OR_OPTIONAL_DESTINATION_NOT_REORDERABLE')
        if kind == 'LoadCachedOp':
            if value['inputs'] or numerical_seen:
                raise ValueError('ONLY_ORIGINAL_ZERO_INPUT_CACHE_PREFIX_IS_REORDERABLE')
            cached_prefix.append(index)
        else:
            numerical_seen = True
        reads = {r['global_id'] for k, v in value.items() if k not in ('out', 'outputs') for r in refs(v)}
        writes = list(refs(value.get('out', value.get('outputs', []))))
        if not reads <= defined or reads & set(frees):
            raise ValueError('ORIGINAL_GRAPH_HAS_UNDEFINED_OR_RETIRED_INPUT')
        if any(r['global_id'] in defined for r in writes):
            raise ValueError('NON_SSA_REDEFINITION_NOT_REORDERABLE')
        if len({r['global_id'] for r in writes}) != len(writes):
            raise ValueError('DUPLICATE_OUTPUT_ID')
        defined.update(r['global_id'] for r in writes)
        descriptors.update({r['global_id']: r for r in writes})
        nodes.append(dict(original=index, reads=reads,
                          writes={r['global_id'] for r in writes}, cached=kind == 'LoadCachedOp'))
    if not public <= defined:
        raise ValueError('UNDEFINED_PUBLIC_OUTPUT')
    return nodes, frees, descriptors, initial, cached_prefix


def schedule(root, *, beam_width=128):
    assert beam_width > 0
    nodes, frees, descriptors, initial, cached = graph(root)
    consumers = {g: 0 for g in descriptors}
    producers = {}
    dependencies = []
    for i, node in enumerate(nodes):
        dependencies.append(sum(1 << i for i in {producers[g] for g in node['reads'] if g in producers}))
        for g in node['reads']:
            consumers[g] |= 1 << i
        for g in node['writes']:
            producers[g] = i
    # Initial inputs and cached constants retain their original external/cache
    # ownership. Their storage is not claimed to be freed by this pass.
    external = initial | {g for n in nodes if n['cached'] for g in n['writes']}
    sizes = {g: 0 if g in external else device_bytes(r) for g, r in descriptors.items()}
    mask = (1 << len(nodes)) - 1

    def extend(state, i):
        peak, pressure, done, live, live_bytes, order = state
        n = nodes[i]
        allocated = sum(sizes[g] for g in n['writes'])
        during = live_bytes + allocated
        after_done = done | (1 << i)
        after_live = live | n['writes']
        retired = {g for g in after_live if g in frees and not(consumers[g] & ~after_done)}
        after_live = after_live - retired
        after_bytes = during - sum(sizes[g] for g in retired)
        return max(peak, during), pressure + after_bytes, after_done, after_live, after_bytes, order + (i,)

    start = (0, 0, 0, frozenset(initial), 0, ())
    fixed = len(cached)
    assert [n['original'] for n in nodes[:fixed]] == cached
    for i in range(fixed):
        start = extend(start, i)
    beam = [start]
    for _ in range(fixed, len(nodes)):
        unique = {}
        for state in beam:
            done = state[2]
            for i in range(fixed, len(nodes)):
                if done & (1 << i) or dependencies[i] & ~done:
                    continue
                nxt = extend(state, i)
                prior = unique.get(nxt[2])
                if prior is None or nxt[:2] < prior[:2]:
                    unique[nxt[2]] = nxt
        if not unique:
            raise ValueError('NO_VALID_TOPOLOGICAL_SCHEDULE')
        beam = sorted(unique.values(), key=lambda s: (s[0], s[1], s[5]))[:beam_width]
    best = min(beam, key=lambda s: (s[0], s[1], s[5]))
    assert best[2] == mask
    # Compare against the same eager-last-use storage model in original order;
    # the original program's actual deallocation placement is reported too.
    baseline = (0, 0, 0, frozenset(initial), 0, ())
    for i in range(len(nodes)):
        baseline = extend(baseline, i)
    if baseline[:2] < best[:2]:
        best = baseline
    order, last_uses = [], {}
    for i in best[5]:
        node = nodes[i]
        at = len(order)
        order.append(node['original'])
        for g in node['reads'] | node['writes']:
            last_uses[g] = at
    at = {}
    for g, original in frees.items():
        # Unused public input objects still receive their original non-forced
        # erasure. The caller and cached owners remain alive independently.
        place = last_uses.get(g, -1)
        at.setdefault(place, []).append(original)
    complete = sorted(at.get(-1, []))
    for i, original in enumerate(order):
        complete.append(original)
        complete.extend(sorted(at.get(i, [])))
    validate_order(root, complete)
    return dict(operation_order=complete,
        descriptor_live_peak_original_eager_last_use_bytes=baseline[0],
        descriptor_live_peak_candidate_bytes=best[0],
        descriptor_live_pressure_original=baseline[1], descriptor_live_pressure_candidate=best[1],
        all_original_operations_exactly_once=True, all_original_operand_and_output_tables_literal=True,
        original_zero_input_cache_prefix_relative_order_preserved=True,
        all_original_reduction_nodes_arithmetic_and_precision_UNCHANGED=True,
        original_nonforced_deallocations_only_after_last_use=True,
        extra_numerical_operations=0, new_kernel_or_global_synchronization=0,
        model_name_dispatch=False, search='BOUNDED_TOPOLOGICAL_BEAM;NOT_PROVEN_GLOBAL_OPTIMUM',
        beam_width=beam_width,
        memory_scope='TILE_PADDED_INTERFACE_ESTIMATE;NO_ALIAS_CREDIT;EXCLUDES_CACHED_EXTERNAL_STORAGE_AND_SDK_INTERNAL_TEMPORARIES',
        actual_DEVICE_peak_ownership_numerics_and_speedup='UNQUALIFIED;GUARDED_CHANGED_PLAN_REQUIRED')


def validate_order(root, order):
    graph(root)  # Reject unknown effects, mutations and malformed original SSA.
    if sorted(order) != list(range(len(root['operations']))):
        raise ValueError('ORDER_MUST_CONTAIN_EVERY_ORIGINAL_OPERATION_ONCE')
    live = {r['global_id'] for r in root['inputs']}
    for index in order:
        op = root['operations'][index]
        v = op['type']
        if op['type_type'] == 'DeallocateOp':
            gid = v['in']['global_id']
            if gid not in live:
                raise ValueError('REORDERED_FREE_OF_ABSENT_OBJECT')
            live.remove(gid)
        else:
            reads = {r['global_id'] for k, value in v.items() if k not in ('out', 'outputs') for r in refs(value)}
            if not reads <= live:
                raise ValueError('REORDERED_READ_BEFORE_DEFINITION_OR_AFTER_FREE')
            live.update(r['global_id'] for r in refs(v.get('out', v.get('outputs', []))))
    if not {r['global_id'] for r in root['outputs']} <= live:
        raise ValueError('REORDERED_PUBLIC_OUTPUT_NOT_LIVE')

"""Static explicit-output candidates; never permission to alias a buffer.

Keep the original arithmetic operation. Only a fresh, nonpublic, noncached,
full-output-shaped operand at its last numerical use can be considered.
Potential views are conservative alias groups. Physical ownership, the exact
qualified SDK ABI and device completion remain mandatory backend proofs.
"""
from collections import defaultdict

from modular_phase_resource_geometry_001 import device_bytes
from pure_region_memory_schedule_5225 import graph, refs

FRESH_CANDIDATE_PRODUCERS = frozenset(('EltwiseBinaryOp', 'EltwiseUnaryOp', 'EltwiseTernaryWhereOp'))
POTENTIAL_VIEWS = frozenset(('ReshapeOp', 'SliceOp', 'ToLayoutOp', 'TypecastOp'))


def candidates(root):
    nodes, frees, descriptors, initial, cached = graph(root)
    external = initial | {r['global_id'] for o in root['operations'] if o['type_type'] == 'LoadCachedOp'
                          for r in o['type']['outputs']}
    public = {r['global_id'] for r in root['outputs']}
    producer, uses, parent = {}, defaultdict(list), {}

    def find(g):
        parent.setdefault(g, g)
        if parent[g] != g:
            parent[g] = find(parent[g])
        return parent[g]

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    for index, op in enumerate(root['operations']):
        if op['type_type'] == 'DeallocateOp':
            continue
        value = op['type']
        reads = {r['global_id'] for k, v in value.items() if k not in ('out', 'outputs') for r in refs(v)}
        writes = {r['global_id'] for r in refs(value.get('out', value.get('outputs', [])))}
        for g in reads:
            uses[g].append(index)
        for g in writes:
            producer[g] = index
        if op['type_type'] in POTENTIAL_VIEWS:
            for a in reads:
                for b in writes:
                    union(a, b)
    groups = defaultdict(set)
    for g in descriptors:
        groups[find(g)].add(g)
    result, refused = [], []
    for index, op in enumerate(root['operations']):
        if op['type_type'] != 'EltwiseBinaryOp' or op['type']['type'] != 'Multiply':
            continue
        value = op['type']
        output = value['out']
        for port in ('lhs', 'rhs'):
            operand = value[port]
            gid = operand['global_id']
            why = []
            if operand['desc'] != output['desc']:
                why.append('BROADCAST_OR_DIFFERENT_PHYSICAL_DESCRIPTOR')
            if gid in external or gid in public:
                why.append('EXTERNAL_CACHED_OR_PUBLIC_OWNER')
            if uses[gid][-1] != index:
                why.append('LATER_NUMERICAL_CONSUMER')
            p = producer.get(gid)
            if p is None or root['operations'][p]['type_type'] not in FRESH_CANDIDATE_PRODUCERS:
                why.append('FRESH_OUTPUT_ALLOCATION_NOT_A_CANDIDATE')
            if gid not in frees:
                why.append('NO_EXISTING_SOURCE_RETIREMENT')
            aliases = groups[find(gid)]
            if aliases & (external | public):
                why.append('POTENTIAL_VIEW_OF_EXTERNAL_OR_PUBLIC_STORAGE')
            if any(g != gid and any(i >= index for i in uses[g]) for g in aliases):
                why.append('POTENTIAL_ALIAS_READER_STILL_LIVE')
            mem = operand['desc']['layout']['memory_desc']
            if mem['data_type'] != 'BFloat16' or mem['memory_config'] != dict(buffer_type='DRAM', tensor_memory_layout='Interleaved'):
                why.append('INITIAL_BACKEND_SCOPE_IS_BF16_INTERLEAVED_DRAM')
            if why:
                refused.append(dict(operation=index, operand=port, global_id=gid, reasons=why))
                continue
            result.append(dict(operation=index, operation_type='Multiply', reusable_operand=port,
                old_value_global_id=gid, new_value_global_id=output['global_id'],
                identical_input_output_descriptor=operand['desc'], original_producer=p,
                original_source_retirement=frees[gid], potential_alias_global_ids=sorted(aliases),
                descriptor_allocation_bytes_avoided_IF_backend_qualified=device_bytes(output),
                arithmetic_and_precision_operation_must_still_execute=True,
                new_mutating_value_generation_required=True,
                physical_fresh_owner_and_other_operand_overlap='REQUIRES_ACTUAL_BUFFER_PROOF',
                completion='ALL_PRIOR_READERS_AND_SAME_PROGRAM_READ_BEFORE_WRITE_MUST_BE_PROVED;NO_EVENTLESS_WAIT',
                backend_or_numerical_or_physical_acceptance=False))
    return dict(schema='last_use_explicit_output_candidate_v1', candidates=result, refused=refused,
                model_name_dispatch=False, new_runtime_or_default_selection=False,
                same_operation_operand_choices_are_mutually_exclusive=True,
                joint_plan_must_recompute_alias_generations_after_each_selected_mutation=True,
                summed_descriptor_bytes_are_NOT_a_peak_memory_saving=True,
                exact_qualified_SDK_ABI_and_actual_buffer_ownership_and_completion_still_required=True)

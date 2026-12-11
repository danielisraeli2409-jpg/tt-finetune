"""Close an immutable BF16 matmul weight across original recurrent layout bindings."""

from .original_optimizer_loader import original_module

from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
from inspect import getsource
from pathlib import Path

from .structural import pin


@lru_cache(maxsize=1)
def _original_flow():
    original = original_module('prepare_native_FP32_layout_flow10567')

    identity = pin(Path(original.__file__).resolve())
    if identity['sha256'] != 'bc663d62b79657a225338290bc0b7489629fad3809a473219a5f886b0aaf8299':
        raise ValueError('The original recurrent layout solver changed')
    source = getsource(original.plan)
    guard = "m['data_type']=='Float32'"
    if source.count(guard) != 1:
        raise ValueError('The original recurrent layout solver changed its precision guard')
    scope = dict(vars(original))
    exec(compile(source.replace(guard, "m['data_type']=='BFloat16'"), original.__file__, 'exec'), scope)
    return scope['plan'], identity


def _read_only(root, tensor, definition=None):
    from .bf16_loss_layout import _refs

    ident = tensor['global_id']
    if root['private'] or ident in _refs(root['outputs']):
        return False
    reads = 0
    for index, op in enumerate(root['operations']):
        kind, args = op['type_type'], op['type']
        if kind not in ('LoadCachedOp', 'ToLayoutOp', 'ReshapeOp', 'DeallocateOp', 'MatmulOp'):
            return False
        if kind == 'LoadCachedOp' and args['inputs']:
            return False
        if ident not in _refs(args):
            continue
        if index == definition and kind == 'ToLayoutOp' and args['out'] == tensor:
            continue
        if kind == 'DeallocateOp' and args == dict(force=False, **{'in': tensor}):
            continue
        if (kind != 'MatmulOp' or args['b'] != tensor
                or ident in _refs({key: value for key, value in args.items() if key != 'b'})):
            return False
        reads += 1
    return reads == 1


def _port(root):
    from .bf16_loss_layout import CONTRACT, DRAM, _physical, _refs

    if root['private'] or len(root['inputs']) != 2:
        return None
    matches = []
    for port, incoming in enumerate(root['inputs']):
        shape = incoming['desc']['shape']
        if len(shape) != 2 or any(n <= 0 or n % 32 for n in shape) or not _physical(incoming['desc'], shape, 1):
            continue
        uses = [(i, op) for i, op in enumerate(root['operations']) if incoming['global_id'] in _refs(op['type'])]
        layouts = [(i, op['type']) for i, op in uses if op['type_type'] == 'ToLayoutOp']
        if len(layouts) != 1:
            continue
        (position, layout), = layouts
        tiled = layout['out']
        if (layout['in'] != incoming or layout['dtype'] is not None or layout['layout'] != 'Tile'
                or layout['memcfg'] != DRAM or not _physical(tiled['desc'], shape, 32)
                or tiled['global_id'] in _refs(root['inputs'])
                or incoming['global_id'] in _refs(root['outputs']) or not _read_only(root, tiled, position)):
            continue
        if any(i != position and
               (op['type_type'] != 'DeallocateOp' or op['type'] != dict(force=False, **{'in': incoming}))
               for i, op in uses):
            continue
        drops = [i for i, op in enumerate(root['operations'])
                 if op['type_type'] == 'DeallocateOp' and op['type']['in'] in (incoming, tiled)]
        matches.append(dict(port=port, original_id=incoming['global_id'], tiled_id=tiled['global_id'],
                            to_layout_operation=position, deallocation_operations=drops))
    if len(matches) == 1:
        return dict(contract=CONTRACT, program=0, owner='recurrent_immutable_matmul_weight', ports=matches)
    return None


def _initialized_owner(program):
    from .original_frozen_lookup import FROZEN, _exact_slice_digest, direct_lookup_upload
    from .structural import read

    lookup = program.get(FROZEN)
    if lookup is None or lookup['contract'] != 'RAW_NORMALIZED_TOKEN_IDS_TO_FROZEN_BF16_LOOKUP_V1':
        return None
    binding = lookup['binding']
    if pin(binding['path']) != binding:
        raise ValueError('Original initialized frozen matmul weight binding changed')
    details = read(binding['path'])
    site = direct_lookup_upload(program, details)
    if site is None or details['BF16_weight_slice'].get('row_major') is not True:
        return None
    block, index, conversion, creator, descriptor = site
    host, = creator['outputs']
    device, = conversion['outputs']
    recipe = program['initializers'][creator['initializer']]
    words = _exact_slice_digest(details['matrix_storage'], offset=recipe['offset'], extent=recipe['bytes'])
    if words != recipe['sha256']:
        raise ValueError('Original initialized frozen matmul weight words changed')
    owner = dict(binding=binding, cells=[host, device], conversion_event=index,
                 descriptor=descriptor, source_words_sha256=words)
    if block == 'first':
        owner['conversion_block'] = block
    return owner


def _frozen_component(program, docs, binary, proof, edges, *, initialized=None):
    from .bf16_loss_layout import _physical

    schedule = program['variant_schedule']
    if schedule['startup'] or len(schedule['cycle']) != 1:
        return None
    row, = schedule['cycle']
    active = {'initialization', 'first', row['block']}
    port = proof['ports'][0]['port']
    layouts = {item['label']: item for item in program['layouts']}
    changed = {label for label, item in layouts.items()
               if (item['binary_id'], item['program'], item['port']) == (binary, 0, port)}
    if changed != {edge['old_layout'] for edge in edges}:
        return None
    blocks = program['blocks']
    graph = defaultdict(set)
    starts = set()
    for ops in blocks.values():
        for op in ops:
            if op['kind'] == 'toLayout' and len(op['inputs']) == len(op['outputs']) == 1:
                (a,), (b,) = op['inputs'], op['outputs']
                graph[a].add(b)
                graph[b].add(a)
                if op['layout'] in changed:
                    starts.add(b)
    bindings = [*row['entry_bindings'], *row['bindings']]
    for binding in bindings:
        if binding['kind'] == 'cell':
            a, b = binding['source'], binding['destination']
            graph[a].add(b)
            graph[b].add(a)
    component = set()
    while starts:
        cell = starts.pop()
        if cell not in component:
            component.add(cell)
            starts.update(graph[cell] - component)
    outside = [item for key in ('first_bindings', 'steady_bindings', 'first_step_final_bindings',
                                'final_bindings') for item in program.get(key, ())]
    outside += row['final_bindings'] + schedule['startup_final_bindings']
    outside += [item for group in schedule.get('startup_final_bindings_by_step', {}).values() for item in group]
    if (component.intersection(program['bootstrap_cache_input_cells_retained_through_device_close'])
            or any(b['destination'] in component or b.get('source') in component for b in outside)
            or any(b['kind'] != 'cell' and b['destination'] in component for b in bindings)):
        return None
    carried = [b for b in bindings if b.get('source') in component or b['destination'] in component]
    if initialized is None and not any(
            b['kind'] == 'cell' and b['source'] != b['destination'] and b['source'] in component
            for b in row['bindings']):
        return None
    if initialized is not None and (carried or not component.issuperset(initialized['cells'])):
        return None
    shape = docs[binary]['programs'][0]['inputs'][port]['desc']['shape']
    extent = shape[0] * shape[1] * 2
    observed_edges = set()
    creators, casts, reads = [], [], []
    for name, ops in blocks.items():
        for index, op in enumerate(ops):
            incoming = component.intersection(op['inputs'])
            outgoing = component.intersection(op['outputs'])
            if not incoming and not outgoing:
                continue
            if op['kind'] == 'toLayout':
                if (len(incoming) != 1 or len(outgoing) != 1 or op['retain_option'] != 1):
                    return None
                spec = layouts[op['layout']]
                desc = docs[spec['binary_id']]['programs'][spec['program']]['inputs'][spec['port']]['desc']
                changes_layout = op['layout'] in changed
                if not _physical(desc, shape, 1 if changes_layout else 32):
                    return None
                if changes_layout and name in active:
                    observed_edges.add((name, index))
                casts.append((name, index, op['inputs'][0], op['outputs'][0]))
            elif op['kind'] == 'submit':
                if len(incoming) != 1 or outgoing:
                    return None
                callee = docs[op['binary_id']]['programs'][op['program']]
                input_port = op['inputs'].index(next(iter(incoming)))
                if (op['binary_id'], op['program'], input_port) != (binary, 0, port):
                    desc = callee['inputs'][input_port]
                    if not _physical(desc['desc'], shape, 32) or not _read_only(callee, desc):
                        return None
                reads.append((name, index, input_port))
            elif op['kind'] in ('create_owned_host', 'create_borrowed_host'):
                if (incoming or len(outgoing) != 1 or name != 'initialization'
                        or op['data_type_enum'] != 2 or op['shape'] != shape
                        or op['stride'] != [shape[1], 1] or op['bytes'] != extent):
                    return None
                creator = program['initializers'][op['initializer']]
                if (creator['kind'] != 'CPU_creator_segment' or creator['bytes'] != extent
                        or creator['origin'] != 'ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS'):
                    return None
                creators.append((op['outputs'][0], op.get('source_call'), creator['sha256']))
            else:
                return None
    if len(creators) != 1 or observed_edges != {(r['block'], r['event']) for r in edges}:
        return None
    root = creators[0][0]
    if (sum(a == root for _, _, a, _ in casts) != 1
            or any(b == root for _, _, _, b in casts)
            or any(root in (b.get('source'), b['destination']) for b in bindings)):
        return None
    result = dict(root_initializer=list(creators[0]), logical_bytes=extent,
                  component_cells=sorted(component), readonly_submits=[list(r) for r in reads],
                  propagated_layout_edges=edges, original_phis_preserved=True)
    if initialized is not None:
        if root != initialized['cells'][0] or creators[0][2] != initialized['source_words_sha256']:
            return None
        if any(edge['descriptor'] != initialized['descriptor'] for edge in edges):
            return None
        result['direct_initialized_owner'] = initialized
    return result


def select(program, docs):
    initialized = None
    planner_program = program
    if 'direct_placement_scope' in program:
        initialized = _initialized_owner(program)
        if initialized is None:
            return {}
        # The original flow accepts four separate legacy binding lanes. Direct
        # records these bindings only in the same schedule consumed below.
        planner_program = dict(program)
        for key in ('first_bindings', 'steady_bindings', 'first_step_final_bindings', 'final_bindings'):
            planner_program.setdefault(key, [])
    plan = identity = None
    selected = {}
    for binary, doc in docs.items():
        if len(doc['programs']) != 1:
            continue
        port = _port(doc['programs'][0])
        if port is None:
            continue
        if plan is None:
            plan, identity = _original_flow()
        admissible, edges, rejected = plan(planner_program, docs, {binary: deepcopy(port)})
        if not admissible or not edges or rejected:
            continue
        frozen = _frozen_component(program, docs, binary, port, edges, initialized=initialized)
        if frozen:
            selected[binary] = dict(linker=port, caller_sites=edges, frozen_weight_flow=frozen,
                                    original_layout_planner=identity)
    return selected

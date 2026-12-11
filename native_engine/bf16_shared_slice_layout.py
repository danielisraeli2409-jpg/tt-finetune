"""Keep one existing BF16 tiled allocation through its read-only slices."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
import subprocess

from .bf16_loss_layout import (
    CONTRACT, DRAM, TOOL, _linker, _metadata_exact, _padded_layout_authority,
    _physical, _refs, _rewritten_metadata, _stage_tool,
)
from .literal_reader_rewrite import _extract_metadata
from .liveness import compile_liveness, simulate
from .original_streamed_owner_lifetimes import simulate as simulate_owners
from .planning import _ordered_blocks_identity
from .structural import pin, read


PROOF = 'original_bf16_shared_slice_layout'
EXPORT = 'EXACT_BF16_LAYOUT_EXPORT_V1'


def _slice_port(program):
    if program['private']:
        return None
    operations = program['operations']
    matches = []
    for index, operation in enumerate(operations):
        if operation['type_type'] != 'ToLayoutOp':
            continue
        layout = operation['type']
        source, tiled = layout['in'], layout['out']
        shape = source['desc']['shape']
        ids = {source['global_id'], tiled['global_id']}
        if (len(ids) != 2 or len(shape) != 2 or min(shape) <= 0 or shape[1] % 32
                or layout['layout'] != 'Tile' or layout['dtype'] is not None or layout['memcfg'] != DRAM
                or not _physical(source['desc'], shape, 1) or not _physical(tiled['desc'], shape, 32)
                or program['inputs'].count(source) != 1 or _refs(program['outputs']) & ids):
            continue
        uses = [(i, op) for i, op in enumerate(operations)
                if i != index and _refs(op['type']) & ids]
        if len(uses) != 3:
            continue
        (release_row, drop_row), (slice_index, reader), (release_tile, drop_tile) = uses
        read_args = reader['type']
        if (not index < release_row < slice_index < release_tile
                or drop_row['type_type'] != 'DeallocateOp' or drop_row['type'] != {'in': source, 'force': False}
                or drop_tile['type_type'] != 'DeallocateOp' or drop_tile['type'] != {'in': tiled, 'force': False}
                or reader['type_type'] != 'SliceOp' or read_args['in'] != tiled
                or read_args['params_type'] != 'SliceStaticOpParams'
                or read_args['step'] != [1, 1]
                or _refs({k: v for k, v in read_args.items() if k != 'in'}) & ids):
            continue
        start, end = (read_args['params'][field] for field in ('begins', 'ends'))
        if (len(start) != 2 or len(end) != 2
                or not all(0 <= a < b <= n for a, b, n in zip(start, end, shape))
                or [b-a for a, b in zip(start, end)] == shape):
            continue
        matches.append((dict(port=program['inputs'].index(source), original_id=source['global_id'],
                             tiled_id=tiled['global_id'], to_layout_operation=index,
                             deallocation_operations=[release_row, release_tile]), source['desc'],
                        tiled['desc']))
    return matches[0] if len(matches) == 1 else None


def _protected_cells(program):
    schedule = program['variant_schedule']
    direct = 'direct_placement_scope' in program
    bindings = [row for key in ('first_bindings', 'steady_bindings', 'first_step_final_bindings',
                                'final_bindings') for row in (program.get(key, ()) if direct else program[key])]
    bindings += schedule['startup_final_bindings']
    for variant in schedule['startup'] + schedule['cycle']:
        for key in ('entry_bindings', 'bindings', 'final_bindings'):
            bindings += variant[key]
    owners = program['experimental_owned_forward']
    return ({row['destination'] for row in bindings}
            | {row['source'] for row in bindings if row['kind'] == 'cell'}
            | set(program['bootstrap_cache_input_cells_retained_through_device_close'])
            | set(owners['optimizer_state_cells']) | set(owners['final_optimizer_state_cells'])
            | set(owners['output_labels'])
            | {cell for cells in program['completion_keep_cells'].values() for cell in cells}
            | {cell for variant in schedule['cycle'] for cell in variant['completion_keep_cells']})


def select(program, *, logical_direct=False):
    """Require an entire closed, immutable generation and all of its callers."""
    schedule = program['variant_schedule']
    scoped = ('direct_placement_scope' in program and 'device_schedule' not in program
              if logical_direct else program['device_schedule']['mode'] == 'full_step_resident')
    if (program['schema'] != 'experimental_compact_training_program_variants_v3'
            or not scoped or schedule['startup']
            or len(schedule['cycle']) != 1 or program['trace_replay'] is not False
            or not program['no_physical_alias_or_readonly_credit']
            or any(key in program for key in ('geometry_variants', 'input_window_variants',
                   'source_execution_variants', 'checkpoint_schedule', 'evaluation_schedule',
                   'terminal_evaluation', 'experimental_compiled_workspace_offsets'))):
        return None
    metadata = {row['image']['binary_id']: read(row['metadata']['path'])['programs']
                for row in program['modules']}
    ports = {}
    for binary, roots in metadata.items():
        proof = _slice_port(roots[0])
        if proof is not None:
            ports[binary] = proof
    if not ports:
        return None
    protected = _protected_cells(program)
    all_calls = Counter()
    selected_calls = Counter()
    layouts = {row['label']: row for row in program['layouts']}
    groups = []
    roles = {}
    for name, operations in program['blocks'].items():
        definitions, uses = defaultdict(list), defaultdict(list)
        possible = defaultdict(list)
        for i, event in enumerate(operations):
            for cell in event['inputs']:
                uses[cell].append(i)
            for cell in event['outputs']:
                definitions[cell].append(i)
            if event['kind'] == 'submit' and event['binary_id'] in ports:
                binary = event['binary_id']
                all_calls[binary] += 1
                if event['program'] == 0:
                    port = ports[binary][0]['port']
                    possible[event['inputs'][port]].append((i, binary, port))
        for owner, calls in possible.items():
            if (len(calls) < 2 or owner in protected or len(definitions[owner]) != 1
                    or uses[owner] != [i for i, _, _ in calls]):
                continue
            definition, = definitions[owner]
            producer = operations[definition]
            if (definition >= calls[0][0] or producer['kind'] != 'toLayout'
                    or producer['retain_option'] != 1 or producer['outputs'] != [owner]):
                continue
            layout = layouts[producer['layout']]
            physical = metadata[layout['binary_id']][layout['program']]['inputs'][layout['port']]['desc']
            pair = ports[calls[0][1]][1:]
            if physical != pair[0] or any(ports[binary][1:] != pair for _, binary, _ in calls):
                continue
            for n, (_, binary, _) in enumerate(calls):
                role = 'export' if n == 0 else 'consume'
                if roles.setdefault(binary, role) != role:
                    return None
                selected_calls[binary] += 1
            groups.append(dict(block=name, row_owner=owner,
                calls=[dict(event=i, binary=binary, port=port) for i, binary, port in calls]))
    if not roles or any(all_calls[binary] != selected_calls[binary] for binary in roles):
        return None
    changed_ports = {(binary, ports[binary][0]['port']) for binary in roles if roles[binary] == 'consume'}
    labels = {r['label'] for r in layouts.values() if r['program'] == 0
              and (r['binary_id'], r['port']) in changed_ports}
    if any(event.get('layout') in labels for ops in program['blocks'].values() for event in ops):
        return None
    padding = _padded_layout_authority()
    if not padding:
        return None
    return dict(groups=groups, modules={str(binary): dict(role=role, port=ports[binary][0])
                                       for binary, role in roles.items()}, sdk_padding=padding)


def _expected(document, binding):
    spec = binding['port']
    if binding['role'] == 'consume':
        return _rewritten_metadata(document, dict(program=0, ports=[spec]))
    expected = deepcopy(document)
    root = expected['programs'][0]
    root['outputs'].append(root['operations'][spec['to_layout_operation']]['type']['out'])
    del root['operations'][spec['deallocation_operations'][-1]]
    return expected


def _rewrite_graph(program, decision):
    candidate = deepcopy(program)
    owners = {}
    records = []
    for group in decision['groups']:
        name, old = group['block'], group['row_owner']
        if old not in owners:
            owners[old] = max(candidate['cell_labels']) + 1
            candidate['cell_labels'].append(owners[old])
        new = owners[old]
        ops = candidate['blocks'][name]
        first, *others = group['calls']
        ops[first['event']]['outputs'].append(new)
        for reader in others:
            ops[reader['event']]['inputs'][reader['port']] = new
        records.append(dict(block=name, row_owner=old, tiled_owner=new,
                            first=first['event'], last=others[-1]['event']))
    changes = []
    for policy, table in enumerate(_policies(candidate)):
        # Stock preparation can share point objects with completion retirement.
        # Each table needs its own recorded inverse through JSON serialization.
        points = list(table['points'])
        table['points'] = points
        for i, point in enumerate(points):
            for row in records:
                if (point['block'] == row['block']
                        and row['first'] < point['before_event'] <= row['last']
                        and row['row_owner'] in point['keep_cells']):
                    keep = point['keep_cells']
                    changes.append(dict(policy=policy, point=i, row_owner=row['row_owner'],
                                        tiled_owner=row['tiled_owner']))
                    point = dict(point, keep_cells=sorted((set(keep) - {row['row_owner']}) | {row['tiled_owner']}))
                    points[i] = point
    schedule = candidate.get('device_schedule')
    if schedule is not None:
        schedule['ordered_blocks_sha256'] = _ordered_blocks_identity(
            {name: candidate['blocks'][name] for name in schedule['regions']})
    compiled = compile_liveness(candidate)
    for field in ('completion_keep_cells', 'variant_schedule'):
        if candidate[field] != compiled[field]:
            raise ValueError('Shared layout escaped its original training body')
    inverse = dict(owners=records, policies=changes)
    checked = dict(candidate)
    checked.setdefault('pre_backward_completion_retirement', dict(points=[]))
    for steps in (5, 24):
        simulate(candidate, steps)
        simulate_owners(checked, steps)
    return candidate, inverse


def _policies(program):
    yield program['owner_completion_retirement']
    if 'experimental_compile_load_lifetimes' in program:
        yield program['experimental_compile_load_lifetimes']['owner_policy']
    if 'pre_backward_completion_retirement' in program:
        yield program['pre_backward_completion_retirement']


def link(program, directory, *, source_root, metadata_helper, metadata_profile=None, logical_direct=False):
    decision = select(program, logical_direct=logical_direct)
    if decision is None:
        return program, None
    candidate, inverse = _rewrite_graph(program, decision)
    authority = TOOL
    original_tool, _ = _linker(authority)
    directory.mkdir()
    exporter = _stage_tool(original_tool['exporter'], directory)
    exporter_source = original_tool['exporter_source']
    importer = _stage_tool(original_tool['helper'], directory)
    emitted = {}
    for module in program['modules']:
        original = module['image']
        binary = str(original['binary_id'])
        binding = decision['modules'].get(binary)
        if binding is None:
            continue
        descriptor = module['metadata']
        if (pin(descriptor['path']) != descriptor
                or pin(original['path'])['sha256'] != original['sha256']):
            raise ValueError('Shared BF16 layout source identity changed')
        port = binding['port']
        if binding['role'] == 'export':
            helper = exporter
            spec = dict(contract=EXPORT, tiled_id=port['tiled_id'],
                        to_layout_operation=port['to_layout_operation'],
                        release_operation=port['deallocation_operations'][-1])
        else:
            helper = importer
            spec = dict(contract=CONTRACT, program=0, ports=[port])
        proof = directory / (binary + '.json')
        output = directory / (binary + '.ttnn')
        proof.write_text(json.dumps(spec) + '\n')
        subprocess.run([helper['path'], original['path'], str(output), original_tool['schema']['path'], str(proof)],
                       check=True, capture_output=True, timeout=20)
        emitted[binary] = (module, _expected(read(descriptor['path']), binding), pin(output))
    output = directory / 'metadata'
    request = directory / 'METADATA_REQUEST.json'
    request.write_text(json.dumps(dict(helper=metadata_helper, output=str(output),
                                       images=[row[2] for row in emitted.values()])) + '\n')
    _extract_metadata(request, directory, metadata_profile)
    index = read(output / 'index.json')
    changes = {}
    for binary, (original, expected, image) in emitted.items():
        metadata = index[image['sha256']]
        if not _metadata_exact(read(metadata['path']), expected):
            raise ValueError('Shared BF16 layout changed numerical or private program metadata')
        selected = dict(original, image=dict(image, binary_id=int(binary)), metadata=metadata)
        changes[binary] = dict(original=original, selected=selected)
    candidate['modules'] = [changes.get(str(row['image']['binary_id']), {}).get('selected', row)
                            for row in candidate['modules']]
    candidate['numerical_images_modified'] = True
    report = directory / 'SHARED_SLICE_LAYOUT.json'
    report.write_text(json.dumps(dict(
        contract=PROOF, decision=decision, inverse=inverse, changes=changes,
        prior_numerical_images_modified=program['numerical_images_modified'],
        linker=pin(authority), exporter=exporter, exporter_source=exporter_source,
        metadata_helper=metadata_helper, original_math_and_layout_padding_preserved=True,
        original_instruction_and_completion_positions_preserved=True,
    ), indent=2) + '\n')
    return candidate, report


def proof_dependencies(program):
    return report_dependencies(program[PROOF])


def report_dependencies(path):
    if pin(path['path']) != path:
        raise ValueError('Shared BF16 layout report identity changed')
    report = read(path['path'])
    _, originals = _linker(report['linker']['path'])
    items = [path, report['linker'], report['exporter'], report['exporter_source'],
             report['metadata_helper'], *report['decision']['sdk_padding'], *originals]
    for change in report['changes'].values():
        for module in (change['original'], change['selected']):
            image = module['image']
            items.extend((module['metadata'], dict(path=image['path'], sha256=image['sha256'])))
    if any(pin(item['path']) != item for item in items):
        raise ValueError('Shared BF16 layout dependency changed')
    return {item['path']: item['sha256'] for item in items}


def verify(program):
    proof_dependencies(program)
    report = read(program[PROOF]['path'])
    decision = report['decision']
    if (report['contract'] != PROOF or program['numerical_images_modified'] is not True
            or report['changes'].keys() != decision['modules'].keys()):
        raise ValueError('Shared BF16 layout has an invalid compiler contract')
    before = deepcopy(program)
    del before[PROOF]
    before['numerical_images_modified'] = report['prior_numerical_images_modified']
    for i, selected in enumerate(before['modules']):
        binary = str(selected['image']['binary_id'])
        if binary not in report['changes']:
            continue
        change = report['changes'][binary]
        if selected != change['selected']:
            raise ValueError('Shared BF16 layout selected a different image')
        original = change['original']
        expected = _expected(read(original['metadata']['path']), decision['modules'][binary])
        if not _metadata_exact(read(selected['metadata']['path']), expected):
            raise ValueError('Shared BF16 layout cannot reconstruct its exact metadata')
        before['modules'][i] = original
    for group, row in zip(decision['groups'], report['inverse']['owners'], strict=True):
        ops = before['blocks'][row['block']]
        if ops[row['first']]['outputs'].pop() != row['tiled_owner']:
            raise ValueError('Shared BF16 layout lost its original exported owner')
        for reader in group['calls'][1:]:
            ops[reader['event']]['inputs'][reader['port']] = row['row_owner']
    removed = {row['tiled_owner'] for row in report['inverse']['owners']}
    before['cell_labels'] = [cell for cell in before['cell_labels'] if cell not in removed]
    policies = list(_policies(before))
    for change in reversed(report['inverse']['policies']):
        point = policies[change['policy']]['points'][change['point']]
        cells = set(point['keep_cells'])
        cells.remove(change['tiled_owner'])
        cells.add(change['row_owner'])
        point['keep_cells'] = sorted(cells)
    schedule = before['device_schedule']
    schedule['ordered_blocks_sha256'] = _ordered_blocks_identity(
        {name: before['blocks'][name] for name in schedule['regions']})
    if select(before) != decision:
        raise ValueError('Shared BF16 layout cannot reproduce the original ownership decision')
    rebuilt, inverse = _rewrite_graph(before, decision)
    if inverse != report['inverse'] or any(rebuilt.get(key) != program.get(key) for key in (
            'blocks', 'cell_labels', 'device_schedule', 'owner_completion_retirement',
            'experimental_compile_load_lifetimes', 'pre_backward_completion_retirement')):
        raise ValueError('Shared BF16 layout changed the original completion plan')
    return before

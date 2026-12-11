"""Apply the original qualified K1 output-row schedule to matching Matmuls."""

from .original_optimizer_loader import original_module, original_reference

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import subprocess

from .optimization import pin, read, save

PASS_NAME = 'original_component_qualified_projection_rows'


def _checked(identity):
    path = Path(identity['path'])
    if pin(path) != {key: identity[key] for key in ('path', 'sha256')}:
        raise ValueError(f'Original row schedule dependency changed: {path}')
    return path


def _signature(operation):
    if operation['type_type'] != 'MatmulOp':
        return None
    fields = dict(operation['type'])
    # Tensor naming is local to a compiled module. Keep the complete physical
    # descriptors and the equality pattern between the out and optional-out
    # ports, which is part of the original destination contract.
    ids = {}
    for key in ('a', 'b', 'out', 'optional_output_tensor'):
        tensor = fields.get(key)
        if tensor is not None:
            number = ids.setdefault(tensor['global_id'], len(ids))
            fields[key] = dict(tensor, global_id=number)
    return json.dumps(fields, sort_keys=True)


def _contract_key(signature):
    return sha256(signature.encode()).hexdigest()


def _contracts(review, *, earlier=False):
    proof = review['component']
    contract = read(_checked(original_reference(proof['contract'])))['inputs']
    result = read(_checked(original_reference(proof['result'])))
    execution = read(_checked(original_reference(proof['execution'])))
    rows = contract['cases']
    if (execution['observed']['exit_code'] != 0 or execution['observed']['safety_event'] is not None
            or not execution['source_runtime_inputs_unchanged'] or not result['device_closed']
            or result['status'] != ('PROJECTION_OUTPUT_ROW_REUSE_COMPONENT_SIGNED_WORD_PASS'
                                    if earlier else 'BROAD_K1_ROW_REUSE_COMPONENT_SIGNED_WORD_PASS;FULL_STEP_PENDING')
            or len(result['cases']) != contract['changing_generations'] * len(rows)
            or not all(test['comparison']['bit_exact'] and test['comparison']['finite']
                       and test['median_component_ms']['candidate'] < test['median_component_ms']['original']
                       for test in result['cases'])):
        raise ValueError('Original row schedule is missing its component qualification')
    contracts = {}
    for change in review['changes']:
        original = read(_checked(original_reference(change['old' if earlier else 'original']['metadata'])))
        for site in change['operations']:
            op = original['programs'][site['program']]['operations'][site['operation']]
            t = op['type']
            spec, = [row for row in rows if row['a'] == t['a']['desc']['shape']
                     and row['b'] == t['b']['desc']['shape'] and row['compute_config'] == t['compute_config']
                     and row['original'] == t['matmul_program_config'] and row['candidate'] == site['candidate']]
            signature = _signature(op)
            if signature is None or (signature in contracts and contracts[signature] != spec):
                raise ValueError('Original row schedule does not have one exact port contract')
            contracts[signature] = spec
    return contracts, contract['source_files']


def _matches(program, contract_keys):
    used = Counter((event['binary_id'], event['program']) for events in program['blocks'].values()
                   for event in events if event['kind'] == 'submit')
    selected = {binary for binary, _ in used}
    for i, module in enumerate(program['modules']):
        identifier = module['image']['binary_id']
        if identifier not in selected:
            continue
        document = read(_checked(module['metadata']))
        matching = []
        for pi, body in enumerate(document['programs']):
            if (identifier, pi) in used:
                for oi, op in enumerate(body['operations']):
                    signature = _signature(op)
                    if signature is not None and _contract_key(signature) in contract_keys:
                        matching.append((pi, oi, op, signature, used[identifier, pi]))
        if matching:
            yield i, module, document, matching


def restore(program, *, source_root, directory, metadata_helper):
    """Use the original planner and byte patcher for qualified physical ports."""
    catalog = pin(Path(__file__).parent/'resources/original-projection-row.json')
    authority = read(catalog['path'])
    earlier = authority.get('earlier_reviews', [])
    records = [authority, *earlier]
    contract_keys = {key for row in records for key in row['operand_contracts_sha256']}
    matches = list(_matches(program, contract_keys))
    if not matches:
        return None

    full_rows = original_module('projection_full_row_block_plan_3766').plan
    bounded_rows = original_module('projection_output_block_plan_3740').plan
    signed_json = original_module('prepare_generic_packed_window_701').signed_json
    semantics = original_module('prepare_packed_window_candidate_663').semantics
    from tt_finetune.native_compiler_metadata import extract
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

    current_factory = pin(NativeRuntimeSource.packaged().runtime_root / authority['factory_relative_to_sdk'])
    matched_keys = {_contract_key(signature) for _, _, _, match in matches
                    for _, _, _, signature, _ in match}
    contracts, reviewed, tools = {}, [], []
    dependencies = {item['path']: item for item in (catalog, current_factory)}
    for row in records:
        keys = set(row['operand_contracts_sha256'])
        if not matched_keys & keys:
            continue
        review = original_reference(dict(row['review'], path=str(source_root / row['review']['path'])))
        report = read(_checked(review))
        is_earlier = 'planner' in row
        specs, sources = _contracts(report, earlier=is_earlier)
        if {_contract_key(signature) for signature in specs} != keys:
            raise ValueError('Original row schedule operand contracts changed')
        factory = authority['factory_relative_to_sdk']
        expected_factory, = [value for path, value in sources.items() if path.endswith('/' + factory)]
        if current_factory['sha256'] != expected_factory:
            continue
        planner = bounded_rows if row.get('planner') == 'bounded' else full_rows
        for signature, spec in specs.items():
            if signature in contracts:
                raise ValueError('Multiple original row schedules claim the same Matmul ports')
            contracts[signature] = (spec, planner)
        tool_identity = report.get('schedule_tool')
        if tool_identity is None:
            tool_identity = dict(authority['schedule_tool'])
            tool_identity['path'] = str(source_root / tool_identity['path'])
        tool_identity = original_reference(tool_identity)
        tool = read(_checked(tool_identity))
        for name in ('source', 'header', 'helper'):
            tool[name] = original_reference(tool[name])
        tools.append(tool)
        component = {name: original_reference(report['component'][name])
                     for name in ('contract', 'result', 'execution')}
        for item in (review, tool_identity, *component.values()):
            _checked(item)
            dependencies[item['path']] = item
        reviewed.append(dict(review=review, component=component, schedule_tool=tool_identity))
    if not contracts:
        return None
    tool = tools[0]
    if any(item != tool for item in tools):
        raise ValueError('Original row schedules use different patcher builds')
    for name in ('source', 'header', 'helper'):
        _checked(tool[name])
        dependencies[tool[name]['path']] = tool[name]
    directory.mkdir()
    images, expected, changes = [], {}, []
    modules = list(program['modules'])
    for index, module, document, matching in matches:
        identifier = module['image']['binary_id']
        rows = []
        for pi, oi, operation, signature, calls in matching:
            if signature not in contracts:
                continue
            spec, plan = contracts[signature]
            config, proof = plan(spec['a'], spec['b'], spec['original'])
            if config != spec['candidate'] or {key for key in spec['original']
                    if spec['original'][key] != config[key]} - {'out_block_h', 'per_core_m'}:
                raise ValueError('Original row planner changed its scheduling contract')
            operation['type']['matmul_program_config'] = config
            rows.append(dict(program=pi, operation=oi, original=spec['original'], candidate=config,
                             proof=proof, submit_calls=calls))
        if not rows:
            continue
        request = directory/f'B{identifier}-SCHEDULE.json'
        save(request, dict(contract='K1_FP32_DEST_OUTPUT_BLOCK_SCHEDULE_ONLY_V1', operations=rows))
        original = _checked(module['image'])
        image = directory/f'B{identifier}.ttnn'
        subprocess.run([tool['helper']['path'], str(original), str(image), str(request)],
                       check=True, stdout=subprocess.DEVNULL, timeout=40)
        changed = sum(a != b for a, b in zip(original.read_bytes(), image.read_bytes(), strict=True))
        if not 0 < changed <= len(rows)*32:
            raise ValueError('Original patch changed bytes beyond the selected schedule fields')
        patched = dict(pin(image), binary_id=identifier)
        images.append(patched)
        expected[identifier] = document
        changes.append(dict(index=index, original=module, image=patched, operations=rows,
                            schedule=pin(request), changed_binary_bytes=changed))

    metadata = directory/'metadata'
    request = directory/'METADATA_REQUEST.json'
    save(request, dict(helper=metadata_helper, output=str(metadata), images=images))
    extract(request)
    reports = read(metadata/'index.json')
    for change in changes:
        image = change['image']
        identity = reports[image['sha256']]
        actual = read(_checked(identity))
        if signed_json(semantics(actual)) != signed_json(semantics(expected[image['binary_id']])):
            raise ValueError('Original row schedule changed non-scheduling metadata')
        modules[change['index']] = dict(image=image, metadata=identity)
        change['metadata'] = identity
    receipt = directory/'REVIEW.json'
    save(receipt, dict(original_authorities=reviewed,
        SDK_factory=current_factory, tool=reviewed[0]['schedule_tool'], changed_modules=changes,
        implementation_dependencies=list(dependencies.values()),
        original_signed_metadata_except_row_schedule_exact=True, full_step_device_acceptance=False))
    return dict(program, modules=modules), receipt

"""Restore the original adjacent backward value reuse before ABI splitting."""

from .original_optimizer_loader import original_module, original_reference

from bisect import bisect_left
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import subprocess

from .head_tile_transport import _checked
from .optimization import pin, read, save

PASS_NAME = "original_adjacent_backward_value_reuse"
RESOURCE = Path(__file__).parent / "resources/original-adjacent-backward-reuse.json"
LINKER_ASSETS = ('helper', 'source', 'header', 'schema', 'raw_clone', 'parent_source', 'producer')


def eligible(program):
    """Resolve producer and consumer by their signed Source image contract."""
    authority = read(RESOURCE)
    if (program['geometry'] != authority['geometry']
            or program['schema'] != 'experimental_compact_training_program_variants_v3'
            or program['trace_replay']
            or program['variant_schedule']['startup']):
        return None
    result = {}
    for role, digest in authority['raw_images'].items():
        matches = [module['image']['binary_id'] for module in program['modules']
                   if module['image']['sha256'] == digest]
        if len(matches) != 1:
            return None
        result[role], = matches
    return result


def _prove_reuse(program, docs, roles, grouped, authority):
    graph = original_module('backward_shared_concat_4725').graph
    ordinary_dma_roles = original_module('backward_shared_concat_4725').ordinary_dma_roles
    plan = original_module('backward_shared_concat_4725').plan
    refs = original_module('backward_shared_concat_4725').refs
    swiglu_contract = original_module('backward_shared_concat_4725').swiglu_contract
    alias_pattern = original_module('check_backward_concat_4726').alias_pattern
    source_roots = original_module('check_backward_concat_4726').source_roots
    generic_key = original_module('decoder_retention_effects_4068').generic_key
    qualified_contracts = original_module('decoder_retention_effects_4068').qualified_contracts
    summarize = original_module('decoder_retention_effects_4068').summarize
    from .adjacent_backward_generation import guard

    producer, consumer = (docs[roles[role]]['programs'][0] for role in ('producer', 'consumer'))
    coordinates = grouped['first'][0]
    sequence = program['blocks']['first']
    first, second = (sequence[coordinates[field]]['inputs']
                     for field in ('producer_event', 'consumer_event'))
    reuse = plan(producer, consumer, first, second)
    if (dict(reuse['elided_numeric_operations']) != authority['removed_numeric_operations']
            or len(reuse['producer_exports']) != authority['typed_outputs']
            or len(reuse['consumer_imports']) != authority['typed_imports']):
        raise ValueError('Original adjacent reuse changed its signed value contract')
    pattern = alias_pattern(first, second)
    for block, callsites in grouped.items():
        for site in callsites:
            sequence = program['blocks'][block]
            inputs = (sequence[site[field]]['inputs']
                      for field in ('producer_event', 'consumer_event'))
            if alias_pattern(*inputs) != pattern:
                raise ValueError('Original adjacent reuse has different root generations')
    producer_graph = graph(producer, first, 'producer')
    protected = source_roots(producer_graph, reuse['producer_exports'])
    for entry in reuse['repeated_Generic_ops'].values():
        destination = entry['prior']['output_cell']
        protected.update(gid for gid, cell in producer_graph['root_cells'].items() if cell == destination)
    proposal = dict(reuse=reuse, pairs_by_block=grouped,
                    protected_producer_input_global_ids=sorted(protected))
    positive = guard(program, proposal, docs, producer_binary=roles['producer'])
    negative = guard(program, proposal, docs, producer_binary=roles['producer'], inject_conflict=True)
    if not positive['all_intervening_writes_disjoint'] or not negative['violations']:
        raise ValueError('Original adjacent reuse failed its writer-effect proof')

    consumer_after = deepcopy(consumer)
    values = {tensor['global_id']: tensor for tensor in refs(consumer)}
    consumer_after['inputs'].extend(values[gid] for gid in reuse['consumer_imports'])
    removed = set(reuse['consumer_drop_ops'])
    consumer_after['operations'] = [
        operation for index, operation in enumerate(consumer['operations']) if index not in removed
    ]
    known = qualified_contracts()
    for operation in consumer_after['operations']:
        if operation['type_type'] == 'GenericOp':
            effect = swiglu_contract(operation) or ordinary_dma_roles(operation)
            if effect:
                known[generic_key(operation)] = dict(reads=effect['reads'], writes=effect['writes'], unused_ports=[])
    if any(value[0] == 'arg' and value[1] >= len(consumer['inputs'])
           for value in summarize(consumer_after, known)['writes']):
        raise ValueError('Original adjacent consumer may write through a retained import')

    index = next(i for i in removed if consumer['operations'][i]['type_type'] == 'MatmulOp')
    different_precision = deepcopy(consumer)
    different_precision['operations'][index]['type']['compute_config']['math_fidelity'] = 'HiFi2'
    different_inputs = second.copy()
    gid = consumer['operations'][index]['type']['a']['global_id']
    port = next(i for i, tensor in enumerate(consumer['inputs']) if tensor['global_id'] == gid)
    different_inputs[port] = max(first + second) + 1
    if (index in plan(producer, different_precision, first, second)['consumer_drop_ops']
            or index in plan(producer, consumer, first, different_inputs)['consumer_drop_ops']):
        raise ValueError('Original adjacent reuse accepted altered precision or input generation')
    return reuse, positive, negative


def _link(module, doc, role, reuse, tool, directory, evidence):
    refs = original_module('backward_shared_concat_4725').refs

    expected = deepcopy(doc['programs'])
    root, = expected
    current_outputs = {tensor['global_id'] for tensor in root['outputs']}
    exports = [gid for gid in reuse['producer_exports'] if gid not in current_outputs] if role == 'producer' else []
    imports = reuse['consumer_imports'] if role == 'consumer' else []
    dropped = reuse[f'{role}_drop_ops']
    patch = dict(contract='ADJACENT_EXACT_BACKWARD_VALUE_REUSE_V1',
                 extra_inputs=imports, extra_outputs=exports, drop_ops=dropped,
                 certified_literal_prefix_end=max(dropped) + 1 if imports else 0,
                 certified_generic_prefix_ops=sorted(map(int, reuse['repeated_Generic_ops'])) if imports else [],
                 preserve_output_ports=list(range(len(root['outputs']))),
                 source_value_and_actual_generation_proof=evidence, readonly_import_proof=evidence)
    patch_path = directory / f'{role}-PATCH.json'
    image = directory / f'{role}.ttnn'
    save(patch_path, patch)
    original = _checked(module['image'])
    result = subprocess.run([tool, original, image, patch_path], capture_output=True, text=True, timeout=90)
    (directory / f'{role}.log').write_text(result.stdout + result.stderr)
    result.check_returncode()
    receipt = json.loads(result.stdout)
    if (not receipt['all_original_bytes_preserved']
            or not receipt['all_kept_operations_and_private_programs_literal']
            or image.read_bytes()[receipt['original_payload_offset']:] != original.read_bytes()):
        raise ValueError('Original adjacent linker changed numerical payload bytes')
    values = {tensor['global_id']: tensor for tensor in refs(root)}
    root['inputs'].extend(values[gid] for gid in imports)
    root['outputs'].extend(values[gid] for gid in exports)
    dropped = set(dropped)
    root['operations'] = [op for i, op in enumerate(root['operations']) if i not in dropped]
    return dict(pin(image), binary_id=module['image']['binary_id']), expected, exports, imports


def _bind(program, grouped, mirrors, roles, docs, output_modules, exports, imports, reuse):
    from .liveness import compile_liveness, simulate

    result = deepcopy(program)
    result['modules'] = [output_modules.get(row['image']['binary_id'], row) for row in result['modules']]
    cursor = max(result['cell_labels']) + 1
    mapping = {row['consumer_value']: row['producer_value'] for row in reuse['seams']}
    bindings = []
    producer, consumer = (docs[roles[role]]['programs'][0] for role in ('producer', 'consumer'))
    for block, callsites in grouped.items():
        sequence = result['blocks'][block]
        for site in callsites:
            first, second = (sequence[site[field]] for field in ('producer_event', 'consumer_event'))
            cells = {port['global_id']: cell for port, cell in zip(producer['outputs'], first['outputs'], strict=True)}
            if len(second['inputs']) != len(consumer['inputs']):
                raise ValueError('Original adjacent consumer Source input arity changed')
            held = list(range(cursor, cursor + len(exports)))
            cells.update(zip(exports, held, strict=True))
            first['outputs'].extend(held)
            second['inputs'].extend(cells[mapping[gid]] for gid in imports)
            cursor += len(held)
            # Original 4730 keeps the new producer outputs at every original
            # cut between the producer and the last adjacent consumer.
            for point in result['owner_completion_retirement']['points']:
                if point['block'] == block and site['producer_event'] < point['before_event'] <= site['consumer_event']:
                    point['keep_cells'] = sorted(set(point['keep_cells']) | set(held))
            bindings.append(dict(block=block, **site, exports=held, imports=second['inputs'][-len(imports):]))
    for block, active in mirrors.items():
        # The source plan also carries literal copies of scheduled bodies.
        # Keep their submit arities and cells identical to the scheduled block.
        result['blocks'][block] = deepcopy(result['blocks'][active])
    result['cell_labels'].extend(range(max(program['cell_labels']) + 1, cursor))
    result = compile_liveness(result)
    for field in ('initializers', 'completion_indices', 'completion_keep_cells', 'variant_schedule'):
        if result[field] != program[field]:
            raise ValueError('Original adjacent intermediate values crossed an optimizer epoch')
    positive = [simulate(result, steps) for steps in (5, 24)]
    recorded = None
    if result['owner_completion_retirement']['points']:
        if not __debug__:
            raise RuntimeError('Original recorded-owner proof requires Python assertions')
        from .original_streamed_owner_lifetimes import simulate as simulate_recorded

        view = dict(result)
        view.setdefault('pre_backward_completion_retirement', dict(points=[]))
        recorded = [simulate_recorded(view, steps) for steps in (5, 24)]
    first_binding = bindings[0]
    victim = first_binding['imports'][0]
    broken = deepcopy(result)
    broken['blocks'][first_binding['block']][first_binding['producer_event']]['outputs'].remove(victim)
    try:
        simulate(broken, 5)
    except AssertionError as error:
        if error.args[0][0] != 'MISSING_DECLARED_INPUT' or victim not in error.args[0][2]:
            raise
        negative = error.args[0]
    else:
        raise ValueError('Original adjacent liveness accepted a missing retained input')
    return result, bindings, positive, negative, recorded


def _direct_layout_equivalence(program, docs, grouped):
    """Bind differing caller wrappers through the original exact-layout proof."""
    guard = original_module('prepare_outer_layout_generation_reuse10668').guard
    exact_docs = original_module("prepare_outer_layout_generation_reuse10914").exact_docs

    from .cached_destination_census import immutable_caller_metadata, opaque_cached_destinations
    from .outer_layout_proof import indexed_guard

    layouts = {row['label']: docs[row['binary_id']]['programs'][row['program']]
               ['inputs'][row['port']]['desc'] for row in program['layouts']}
    requests, uses = {}, []
    for block, callsites in grouped.items():
        sequence = program['blocks'][block]
        owners = {cell: ordinal for ordinal, event in enumerate(sequence) for cell in event['outputs']}
        for row in callsites:
            first, second = row['producer_event'], row['consumer_event']
            ports = {cell for cell in sequence[first]['inputs'] if cell in owners}
            for ordinal, cell in enumerate(sequence[second]['inputs']):
                if cell in ports or cell not in owners:
                    continue
                later = owners[cell]
                consumer = sequence[later]
                if not first < later < second or consumer['kind'] != 'toLayout':
                    continue
                feasible = []
                for origin in sorted(ports):
                    earlier = owners[origin]
                    producer = sequence[earlier]
                    if (earlier < first and producer['kind'] == 'toLayout'
                            and producer['inputs'] == consumer['inputs']
                            and producer['retain_option'] == consumer['retain_option']
                            and layouts[producer['layout']] == layouts[consumer['layout']]):
                        feasible.append(dict(block=block, producer_event=earlier, consumer_event=later,
                            producer_cell=origin, consumer_input=consumer['inputs'][0],
                            consumer_output=cell, retain_option=consumer['retain_option']))
                if len(feasible) != 1:
                    continue
                key = block, later
                if requests.setdefault(key, feasible[0]) != feasible[0]:
                    return None
                uses.append((key, block, second, ordinal))
    if not requests:
        return None
    pairs = list(requests.values())
    check = indexed_guard(guard)
    with immutable_caller_metadata(), opaque_cached_destinations():
        typed = exact_docs(program)
        positive = check(program, typed, pairs)
        negative = check(program, typed, pairs[:1], negative=True)
    if not negative['injected'] or not negative['rejected_producer_keys']:
        raise ValueError('Original adjacent layout proof missed the injected mutation')
    if positive['rejected_producer_keys'] or not all(row['same_original_value'] for row in positive['checks']):
        return None
    view = deepcopy(program)
    for key, block, event, port in uses:
        view['blocks'][block][event]['inputs'][port] = requests[key]['producer_cell']
    return view, dict(candidate_layout_edges=pairs, positive=positive, negative=negative,
                      actual_consumers=[dict(block=block, event=event, port=port,
                                             conversion_event=key[1])
                                        for key, block, event, port in uses],
                      original_guard=pin(Path(guard.__code__.co_filename)))


def _bind_direct_layout_inputs(program, proof, directory):
    """Carry the proved original layout owners into the actual adjacent link."""
    from .liveness import compile_liveness, simulate
    from .planning import _ordered_blocks_identity, verify_direct_placement

    bounds = program['direct_physical_boundaries']
    phases = bounds['phase_partitions']
    owner = program['experimental_owned_forward']
    phase_plan = read(_checked(owner['phase_plan']))
    if (phase_plan['phase_partitions'] != phases
            or program['owner_completion_retirement']['points']
            or 'experimental_compile_load_lifetimes' in program):
        raise ValueError('Adjacent layout binding must precede physical ownership planning')

    result = deepcopy(program)
    pairs = {(row['block'], row['consumer_event']): row for row in proof['candidate_layout_edges']}
    removed = defaultdict(list)
    retired = set()
    for (block, event_index), row in pairs.items():
        conversion = result['blocks'][block][event_index]
        if (conversion['kind'] != 'toLayout'
                or conversion['inputs'] != [row['consumer_input']]
                or conversion['outputs'] != [row['consumer_output']]
                or conversion['retain_option'] != row['retain_option']):
            raise ValueError('Adjacent binding no longer identifies the original duplicate conversion')
        removed[block].append(event_index)
        retired.add(row['consumer_output'])
    for use in proof['actual_consumers']:
        block, index, port = (use[field] for field in ('block', 'event', 'port'))
        row = pairs[block, use['conversion_event']]
        call = result['blocks'][block][index]
        if call['kind'] != 'submit' or call['inputs'][port] != row['consumer_output']:
            raise ValueError('Adjacent binding changed its proved consumer port')
        call['inputs'][port] = row['producer_cell']
    if any(retired.intersection(op['inputs']) for events in result['blocks'].values() for op in events):
        raise ValueError('A duplicate layout owner still has an independent consumer')

    for indices in removed.values():
        indices.sort()

    def reindex(block, index):
        return index - bisect_left(removed.get(block, ()), index)

    for block, indices in removed.items():
        dropped = set(indices)
        result['blocks'][block] = [op for index, op in enumerate(result['blocks'][block])
                                   if index not in dropped]
    for block, index in result['completion_indices'].items():
        if index in removed.get(block, ()):
            raise ValueError('A duplicate layout conversion was a completion boundary')
        result['completion_indices'][block] = reindex(block, index)
    variants = result['variant_schedule']
    for row in (*variants['startup'], *variants['cycle']):
        block, index = row['block'], row['completion_index']
        if index in removed.get(block, ()):
            raise ValueError('A duplicate layout conversion was a recurring completion boundary')
        row['completion_index'] = reindex(block, index)
        for field in ('entry_bindings', 'bindings', 'final_bindings'):
            if any(retired.intersection((edge.get('source'), edge['destination']))
                   for edge in row[field]):
                raise ValueError('A duplicate layout owner still participates in an update transition')
    if any(retired.intersection((edge.get('source'), edge['destination']))
           for edge in variants['startup_final_bindings']):
        raise ValueError('A duplicate layout owner still participates in terminal state')

    remapped = {block: [
        dict(part, start_event=reindex(block, part['start_event']),
             end_event_exclusive=reindex(block, part['end_event_exclusive']))
        for part in parts] for block, parts in phases.items()}
    path = directory / 'ORIGINAL_ADJACENT_LAYOUT_PHASES.json'
    save(path, dict(phase_plan, phase_partitions=remapped))
    result['experimental_owned_forward'] = dict(owner, phase_plan=pin(path),
        end_event_exclusive=reindex('first', owner['end_event_exclusive']))
    result['direct_physical_boundaries'] = dict(bounds, phase_partitions=remapped)
    result = compile_liveness(result)
    if (result['completion_keep_cells'] != program['completion_keep_cells']
            or any(a['completion_keep_cells'] != b['completion_keep_cells']
                   for a, b in zip(result['variant_schedule']['cycle'],
                                   program['variant_schedule']['cycle'], strict=True))):
        raise ValueError('Restored adjacent layout values escaped the original update')
    simulations = [simulate(result, steps) for steps in (5, 24)]
    blocks = {name: result['blocks'][name] for name in remapped}
    result['direct_placement_scope'] = dict(program['direct_placement_scope'],
        ordered_blocks_sha256=_ordered_blocks_identity(blocks),
        phase_partitions_sha256=_ordered_blocks_identity(remapped),
        variant_schedule_sha256=_ordered_blocks_identity(result['variant_schedule']))
    verify_direct_placement(result, remapped, blocks)
    return result, dict(removed=removed, original_phase_plan=owner['phase_plan'],
                        remapped_phase_plan=pin(path), simulations=simulations)


def restore_direct(program, *, source_root, directory, metadata_helper):
    """Relocate the proved original adjacent link to current typed callsites."""
    pairs = original_module('check_backward_concat_4726').pairs
    signed_json = original_module('prepare_generic_packed_window_701').signed_json
    from tt_finetune.native_compiler_metadata import extract

    from .fp32_head_tile_transport import restore as restore_transport
    from .original_decoder_retention import _same_signed_program, signed_module_roles
    from .structural import module_documents

    variants = program['variant_schedule']
    if ('direct_placement_scope' not in program or variants['startup'] or len(variants['cycle']) != 1):
        return None
    authority = read(RESOURCE)
    headers = {}
    matched = signed_module_roles(module_documents(program), authority['signed_direct_interfaces'], headers)
    if not all(matched.values()):
        return None
    modules = {row['image']['binary_id']: row for row in program['modules']}
    roles, aliases = {}, {}
    for role, owners in matched.items():
        binaries = sorted(binary for binary, root in owners if root == 0)
        signature = {(modules[binary]['image']['sha256'], modules[binary]['metadata']['sha256'])
                     for binary in binaries}
        if len(signature) != 1:
            return None
        roles[role] = binaries[0]
        for binary in binaries:
            aliases[binary] = binaries[0]
    view = dict(program, modules=[module for binary, module in modules.items()
                                  if aliases.get(binary, binary) == binary])
    view['blocks'] = {name: [dict(op, binary_id=aliases[op['binary_id']])
                             if op.get('binary_id') in aliases else op for op in block]
                      for name, block in program['blocks'].items()}
    view['layouts'] = [dict(row, binary_id=aliases[row['binary_id']])
                       if row['binary_id'] in aliases else row for row in program['layouts']]
    cycle, = variants['cycle']
    try:
        grouped = {name: pairs(view['blocks'][name], **roles) for name in ('first', cycle['block'])}
    except AssertionError:
        return None
    if any(op.get('binary_id') in aliases for name, body in program['blocks'].items()
           if name not in grouped for op in body):
        return None
    directory.mkdir()
    restored, transport = restore_transport(view, source_root=source_root,
        directory=directory/'transport', metadata_helper=metadata_helper)
    if transport is None:
        return None
    docs = module_documents(restored)
    historical = authority['transported_metadata_order']
    historical = original_reference(dict(historical, path=str(source_root / historical['path'])))
    ordered = read(_checked(historical))
    if not _same_signed_program(ordered, docs[roles['producer']], headers):
        return None

    equivalence = _direct_layout_equivalence(restored, docs, grouped)
    if equivalence is None:
        return None
    analysis, layout_proof = equivalence
    ordered_docs = {**docs, roles['producer']: ordered}
    reuse, positive, negative = _prove_reuse(analysis, ordered_docs, roles, grouped, authority)
    proof = directory/'VALUE_AND_WRITER_PROOF.json'
    save(proof, dict(reuse=reuse, positive=positive, mutation_negative=negative,
                     exact_layout_inputs=layout_proof, original_runtime_instances_not_merged=True))

    build = authority['linker_build']
    build = original_reference(dict(build, path=str(source_root / build['path'])))
    tool = read(_checked(build))
    tool.update({key: original_reference(tool[key]) for key in LINKER_ASSETS})
    executable = _checked(tool['helper'])
    moved = {row['image']['binary_id']: row for row in restored['modules']}
    linked, expected = {}, {}
    for role, binary in roles.items():
        linked[binary], expected[binary], exports, imports = _link(
            moved[binary], docs[binary], role, reuse, executable, directory, pin(proof))
        if role == 'producer':
            output_ports = exports
        else:
            input_ports = imports
    metadata = directory/'METADATA_REQUEST.json'
    save(metadata, dict(helper=metadata_helper, output=str(directory/'metadata'), images=list(linked.values())))
    extract(metadata)
    index = read(directory/'metadata/index.json')
    for binary, image in linked.items():
        decoded = read(_checked(index[image['sha256']]))
        if signed_json(decoded['programs']) != signed_json(expected[binary]):
            raise ValueError('Original adjacent link changed the current signed operation table')
    replacements = {binary: dict(image=dict(linked[owner], binary_id=binary),
                                  metadata=index[linked[owner]['sha256']])
                    for binary, owner in aliases.items()}
    result, bindings, positive_liveness, negative_liveness, recorded = _bind(
        program, grouped, {}, roles, docs, replacements, output_ports, input_ports, reuse)
    result, remapped = _bind_direct_layout_inputs(result, layout_proof, directory)
    input_images = [identity for binary in roles.values() for identity in
                    (pin(_checked(modules[binary]['image'])), modules[binary]['metadata'])]
    dependencies = [pin(RESOURCE), pin(proof), pin(transport), historical, build, metadata_helper,
                    remapped['original_phase_plan'], remapped['remapped_phase_plan'],
                    layout_proof['original_guard'], *input_images, *headers.values(),
                    *(original_reference(dict(row, path=str(source_root / row['path'])))
                      for row in authority['library_dependencies']),
                    *(tool[key] for key in LINKER_ASSETS),
                    *read(transport)['implementation_dependencies']]
    for identity in dependencies:
        _checked(identity)
    report = directory/'REVIEW.json'
    save(report, dict(contract=authority['contract'], role_instances=aliases, bindings=bindings,
        replaced_modules=replacements, value_and_writer_proof=pin(proof),
        applied_original_layout_bindings=remapped,
        conditional_FP32_transport=pin(transport), implementation_dependencies=dependencies,
        elided_numeric_operations=reuse['elided_numeric_operations'], completion_liveness=positive_liveness,
        missing_retained_input_negative=negative_liveness, original_recorded_ownership_liveness=recorded,
        original_arithmetic_and_optimizer_order_unchanged=True, hardware_qualification_pending=True))
    return result, report


def restore(program, *, source_root, directory, metadata_helper, census, roles):
    """Run the preserved planner, linker and completion proof on fresh inputs."""
    pairs = original_module('check_backward_concat_4726').pairs
    signed_json = original_module('prepare_generic_packed_window_701').signed_json
    from tt_finetune.native_compiler_metadata import extract
    from .fp32_head_tile_transport import restore as restore_transport

    authority = read(RESOURCE)
    blocks = ['first', *(row['block'] for row in program['variant_schedule']['cycle'])]
    try:
        grouped = {block: pairs(program['blocks'][block], **roles) for block in blocks}
    except AssertionError:
        return None
    expected = {(block, row['producer_event'], row['consumer_event'])
                for block, pair in grouped.items() for row in pair}
    baseline = read(census)
    source = read(_checked(baseline['binding']))
    if read(_checked(source['program'])) != program:
        raise ValueError('Original callsite census was built from a different program')
    baseline_pairs = baseline['pairs']
    observed = {(row['block'], row['producer_event'], row['consumer_event'])
                for row in baseline_pairs
                if (row['producer_binary'], row['consumer_binary']) == (roles['producer'], roles['consumer'])}
    if observed != expected or len(baseline_pairs) != len(expected):
        # Keep the ordinary pass for graphs with independent reuse opportunities.
        return None
    mirrors = {}
    for block, sequence in program['blocks'].items():
        if block in grouped or all(op.get('binary_id') not in roles.values() for op in sequence):
            continue
        source = next((name for name in grouped if sequence == program['blocks'][name]), None)
        if source is None:
            return None
        mirrors[block] = source
    directory.mkdir()
    transported, head_review = restore_transport(program, source_root=source_root,
                                                directory=directory / 'transport', metadata_helper=metadata_helper)
    if head_review is None:
        raise ValueError('Exact adjacent Source pair did not select its original FP32 byte transport')
    modules = {row['image']['binary_id']: row for row in transported['modules']}
    if modules[roles['producer']]['image']['sha256'] != authority['transported_producer_image']:
        raise ValueError('Original adjacent Source producer transport image differs')
    def source_pin(key):
        item = authority[key]
        return dict(item, path=str(source_root / item['path']))

    docs = {bid: read(_checked(row['metadata'])) for bid, row in modules.items()}
    metadata_order = source_pin('transported_metadata_order')
    historical = read(_checked(metadata_order))
    producer = roles['producer']
    # The original DMA ownership key hashes descriptor dictionaries in their
    # serialized field order. Restore that order after an exact signed check
    # against metadata decoded from the freshly linked image.
    if signed_json(historical) != signed_json(docs[producer]):
        raise ValueError('Original producer metadata field order authority has different typed values')
    docs[producer] = historical
    effect_census, effect_contracts = (source_pin(key) for key in ('effect_census', 'effect_contracts'))
    known_roles = [effect_census, effect_contracts,
                   *(row['producer']['metadata'] for row in read(_checked(effect_census))['cases'])]
    library_sources = [dict(item, path=str(source_root / item['path']))
                       for item in authority['library_dependencies']]
    for identity in (*known_roles, *library_sources):
        _checked(identity)
    reuse, positive, negative = _prove_reuse(transported, docs, roles, grouped, authority)
    evidence = directory / 'VALUE_AND_WRITER_PROOF.json'
    save(evidence, dict(reuse=reuse, positive=positive, mutation_negative=negative,
                        layout_and_precision_negatives_rejected=True, readonly_imports_proved=True))

    build, device_proof = (source_pin(key) for key in ('linker_build', 'original_device_diagnostic'))
    tool = read(_checked(build))
    helper = _checked(tool['helper'])
    dependencies = [pin(RESOURCE), pin(evidence), pin(census), pin(head_review), build, device_proof, metadata_order,
                    metadata_helper, *read(head_review)['implementation_dependencies']]
    dependencies += [*library_sources, *known_roles]
    dependencies += [tool[field] for field in ('helper', 'source', 'header', 'schema', 'raw_clone', 'parent_source', 'producer')]
    for dependency in dependencies:
        _checked(dependency)

    images, expected_metadata = {}, {}
    for role, bid in roles.items():
        image, metadata, exports, imports = _link(modules[bid], docs[bid], role, reuse, helper, directory, pin(evidence))
        if image['sha256'] != authority['linked_images'][role]:
            raise ValueError('Original adjacent linked binary differs from its measured identity')
        images[bid], expected_metadata[bid] = image, metadata
        if role == 'producer':
            output_ports = exports
        else:
            input_ports = imports
    extraction = directory / 'METADATA_REQUEST.json'
    save(extraction, dict(helper=metadata_helper, output=str(directory / 'metadata'), images=list(images.values())))
    extract(extraction)
    decoded = read(directory / 'metadata/index.json')
    replacements = {}
    for bid, image in images.items():
        item = decoded[image['sha256']]
        if signed_json(read(_checked(item))['programs']) != signed_json(expected_metadata[bid]):
            raise ValueError('Original adjacent signed linked operation or port table differs')
        replacements[bid] = dict(image=image, metadata=item)
    result, bindings, pass_liveness, fail_liveness, recorded_liveness = _bind(
        transported, grouped, mirrors, roles, docs, replacements, output_ports, input_ports, reuse)
    report = directory / 'REVIEW.json'
    review = dict(contract=authority['contract'], roles=roles, replaced_modules=replacements,
                      value_and_writer_proof=pin(evidence), conditional_FP32_transport=pin(head_review),
                      signed_exact_original_DMA_metadata_field_order=metadata_order,
                      implementation_dependencies=dependencies,
                      elided_numeric_operations=dict(reuse['elided_numeric_operations']), bindings=bindings,
                      completion_liveness=pass_liveness, mirrored_source_bodies=mirrors,
                      missing_retained_input_negative=fail_liveness,
                      original_arithmetic_and_optimizer_order_unchanged=True,
                      hardware_qualification_pending=True)
    if recorded_liveness is not None:
        review['original_recorded_ownership_liveness'] = recorded_liveness
    save(report, review)
    return result, report

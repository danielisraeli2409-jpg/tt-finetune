"""Connect the original exact BF16 column transport to fresh module metadata."""

from .original_optimizer_loader import original_module, original_reference
from pathlib import Path

from .optimization import checked_reference, pin, read, save


ASSETS = 'modular-compiled-training-20261028-001'
DESCRIPTOR = 'tiled-concat-wide-descriptor-1263/DESCRIPTOR.json'
COMPONENT = 'tiled-concat-module-component-card0-1268/RESULT.json'
DESCRIPTOR_SHA256 = 'c4176a919f1bf3b984380c2697eb621df58cf75414b66db84e95464d59d39bd0'
COMPONENT_SHA256 = '9cbf268b560219a76d1bb6aa71275c6aa4cf5f7006bec7ee1b334171a6aca552'
WIDE_DESCRIPTOR = 'tiled-concat-4096-descriptor-1292/DESCRIPTOR.json'
WIDE_DESCRIPTOR_SHA256 = '9d3e56bf9417047cdac2ac73b2cd27a13774c64aa6a7db353c38804de1a4f94a'
WIDE_QUALIFICATION = 'pythia69-selected-clean24-card0-6435/SELECTED_OWNED24_CHECKS.json'
WIDE_QUALIFICATION_SHA256 = 'b3fe13c81e928e17d07c9ca8779b599e17d6861dfb2fa428e5985729be03d3f6'
LITERAL_REVIEW = 'pythia410-post50-tiled-concat10860/REVIEW.json'
LITERAL_REVIEW_SHA256 = '42ed09ee23aba927d644266b3cf35bfb152f9cd48dd4b1fc8484ec4340fdb2e9'
LITERAL_WORD_GUARDS = 'TILED_CONCAT_HOST_WORD_GUARDS10861.json'
LITERAL_WORD_GUARDS_SHA256 = '7a9507cb5e728b35133457054185d17722b13e5e2fdcd2056db009118a1f96b0'
LITERAL_POLICY = 'experimental_tiled_last_concat'
LITERAL_CONTRACT = dict(contract='RAW_BF16_TILE32_LAST_AXIS_CONCAT_V1',
                        scratch_bytes_per_core=4096, all_logical_words_unchanged=True,
                        no_floating_arithmetic=True)


def matches(program, descriptor):
    rows, widths = descriptor['rows'], descriptor['widths']
    wanted = [[rows, width] for width in widths]
    memory = dict(data_type='BFloat16', storage_type='Device',
                  tile_shape=dict(x=32, y=32),
                  memory_config=dict(buffer_type='DRAM', tensor_memory_layout='Interleaved'))
    used = {op['binary_id'] for block in program['blocks'].values()
            for op in block if op['kind'] == 'submit'}
    for module in program['modules']:
        if module['image']['binary_id'] not in used:
            continue
        roots = read(module['metadata']['path'])['programs']
        if len(roots) != 1 or roots[0].get('private', False):
            continue
        operations = roots[0]['operations']
        candidates = []
        for index, op in enumerate(operations):
            if op['type_type'] != 'ConcatOp':
                continue
            params = op['type']
            if params['dim'] != 1 or [t['desc']['shape'] for t in params['inputs']] != wanted:
                continue
            descs = [t['desc'] for t in (*params['inputs'], params['out'])]
            if (descs[-1]['shape'] == [rows, sum(widths)] and
                    all(d['layout']['memory_desc'] == memory and d['mesh_shape'] == [1, 1]
                        and d['shard_status'] == 'Unsharded' and d['shape'] == d['local_shape']
                        for d in descs)):
                candidates.append(index)
        if len(candidates) == 1:
            index, = candidates
            has_device = any(op['type_type'] == 'GetDeviceOp' for op in operations[:index])
            yield module, has_device


def qualified_matches(program, source_root):
    """Select original variants by the complete typed concat operand layout."""
    for name, checksum in ((DESCRIPTOR, DESCRIPTOR_SHA256),
                           (WIDE_DESCRIPTOR, WIDE_DESCRIPTOR_SHA256)):
        descriptor = source_root / ASSETS / name
        if pin(descriptor)['sha256'] != checksum:
            raise ValueError('Original tiled concat descriptor changed')
        for module, has_device in matches(program, read(descriptor)):
            yield module, has_device, descriptor


def literal_matches(program, source_root):
    """Recognize the qualified raw BF16 concat from its actual typed operands."""
    geometry = original_module('prepare_tiled_last_concat10859').geometry
    from .normalization import refs

    review = source_root / ASSETS / LITERAL_REVIEW
    guards = source_root / ASSETS / LITERAL_WORD_GUARDS
    if (pin(review)['sha256'] != LITERAL_REVIEW_SHA256
            or pin(guards)['sha256'] != LITERAL_WORD_GUARDS_SHA256):
        raise ValueError('Original literal concat evidence changed')
    contract = read(review)
    qualified = read(guards)
    if qualified['status'] != 'HOST_TILED_CONCAT_INDEX_AND_SIGNED_WORD_GUARDS_PASS':
        raise ValueError('Original literal concat word guards are incomplete')
    proof = original_reference(contract['before']['metadata'])
    if pin(proof['path']) != proof:
        raise ValueError('Original literal concat input contract changed')
    expected = read(proof['path'])['programs'][0]['operations'][contract['operation']]['type']
    used = {op['binary_id'] for block in program['blocks'].values()
            for op in block if op['kind'] == 'submit'}
    for module in program['modules']:
        if module['image']['binary_id'] not in used:
            continue
        roots = read(module['metadata']['path'])['programs']
        if len(roots) != 1 or roots[0].get('private', False):
            continue
        operations = roots[0]['operations']
        candidates = [(index, op) for index, op in enumerate(operations) if op['type_type'] == 'ConcatOp']
        if len(candidates) != 1:
            continue
        index, op = candidates[0]
        if op['type'] != expected or geometry(op) != contract['geometry']:
            continue
        output = op['type']['out']['global_id']
        consumers = [item['type_type'] for item in operations[index+1:] if output in refs(item['type'])]
        if output in refs(roots[0]['outputs']) or consumers != ['MatmulOp', 'DeallocateOp']:
            continue
        has_device = any(item['type_type'] == 'GetDeviceOp' for item in operations[:index])
        yield module, has_device


def restore_literal(pipeline, program, binding, *, binaries=None):
    selected = [module['image']['binary_id'] for module, has_device
                in literal_matches(program, pipeline.source_root)
                if has_device and (binaries is None or module['image']['binary_id'] in binaries)]
    reports = []
    for binary in selected:
        output = pipeline.directory / f'original-literal-BF16-concat-{binary}'
        pipeline.command('prepare_tiled_last_concat10859.py', '--parent', binding,
                         '--binary-id', binary, '--output', output)
        binding = output / 'RUN.json'
        program = read(read(binding)['program']['path'])
        review = output / 'REVIEW.json'
        receipt = read(review)['receipt']
        if not (receipt['all_kept_operations_and_private_programs_literal']
                and receipt['both_payloads_preserved']):
            raise ValueError('Original literal concat changed an unrelated module operation')
        reports.append(pin(review))
    if not reports:
        return program, binding, None
    report = pipeline.directory / 'ORIGINAL_LITERAL_TILED_CONCAT.json'
    save(report, dict(variants=reports))
    return program, binding, report


def verify_postlink_literal(program, normalized, *, receipt, normalized_binding, binaries, source_root):
    """Check every literal replacement before exposing the normalized proof parent."""
    signed_json = original_module('prepare_generic_packed_window_701').signed_json
    replacement = original_module('prepare_tiled_last_concat10859').replacement

    qualification = pin(source_root / ASSETS / LITERAL_REVIEW)
    word_guards = pin(source_root / ASSETS / LITERAL_WORD_GUARDS)
    dependencies = [checked_reference(receipt), checked_reference(normalized_binding),
                    qualification, word_guards,
                    checked_reference(original_reference(read(qualification['path'])['before']['metadata']))]
    producer = pin(source_root / 'prepare_tiled_last_concat10859.py')
    dependencies.append(producer)
    bindings = read(normalized_binding['path'])
    if read(checked_reference(bindings['program'])['path']) != normalized or LITERAL_POLICY in normalized:
        raise ValueError('Original literal concat lost its normalized parent')
    dependencies.append(bindings['program'])
    supported = [row['image']['binary_id'] for row, has_device in literal_matches(normalized, source_root)
                 if has_device and row['image']['binary_id'] in binaries]
    if set(supported) != set(binaries) or not supported:
        raise ValueError('Original literal concat lost a scoped BF16 operand')

    old_modules = {row['image']['binary_id']: row for row in normalized['modules']}
    modules = old_modules.copy()
    parent_binding = normalized_binding
    reviews = read(receipt['path'])['variants']
    for bid, item in zip(supported, reviews, strict=True):
        dependencies.append(checked_reference(item))
        review = read(item['path'])
        before, after = review['before'], review['after']
        parent_program = read(parent_binding['path'])['program']
        if (review['parent'] != parent_binding or review['parent_program'] != parent_program
                or review['producer'] != producer or before != old_modules[bid]
                or after['image']['binary_id'] != bid
                or not review['receipt']['all_kept_operations_and_private_programs_literal']
                or not review['receipt']['both_payloads_preserved']):
            raise ValueError('Original literal concat evidence changed its compiler ancestry')
        dependencies.extend(checked_reference(review[key]) for key in (
            'candidate_program', 'tool', 'replacement_binary'))
        dependencies.append(checked_reference(read(review['tool']['path'])['helper']))
        dependencies.extend(checked_reference(row[key]) for row in (before, after)
                            for key in ('image', 'metadata'))
        expected = read(before['metadata']['path'])['programs']
        operations = expected[0]['operations']
        index = review['operation']
        device = next(op['type']['out'] for op in operations[:index] if op['type_type'] == 'GetDeviceOp')
        expected_ops, geometry = replacement(operations[index], device)
        operations[index:index+1] = expected_ops
        expected[0].setdefault('private', False)
        if (review['geometry'] != geometry or review['replacement'] != expected_ops
                or signed_json(expected) != signed_json(read(after['metadata']['path'])['programs'])):
            raise ValueError('Original literal concat changed a compiled expression outside its scoped transport')
        modules[bid] = after
        parent_binding = pin(Path(item['path']).with_name('RUN.json'))
        if read(parent_binding['path'])['program'] != review['candidate_program']:
            raise ValueError('Original literal concat binding lost its replacement')
        dependencies.append(parent_binding)
    if list(modules.values()) != program['modules'] or program.get(LITERAL_POLICY) != LITERAL_CONTRACT:
        raise ValueError('Original literal concat did not preserve the verified executable module roster')
    # Other fields may contain subsequent physical placement policy.
    restored = dict(program, modules=normalized['modules'])
    del restored[LITERAL_POLICY]
    return restored, tuple(dependencies)


def verify_postlink_tiled(program, normalized, *, receipt, binaries, source_root):
    """Verify the original transport linker without accepting a new numerical module."""
    signed_json = original_module('prepare_generic_packed_window_701').signed_json

    dependencies = [checked_reference(receipt)]
    report = read(receipt["path"])
    source = pin(source_root / "prepare_tiled_concat_variant_1264.py")
    if (report["producer"] != source or report["original_numerical_payloads_modified"]
            or report["component"] != {"path": str(source_root / ASSETS / COMPONENT), "sha256": COMPONENT_SHA256}):
        raise ValueError("Original tiled concat lost its qualified linker authority")
    dependencies.extend(checked_reference(report[key]) for key in ("producer", "bound_producer", "component"))
    selected = [(module, descriptor) for module, has_device, descriptor in qualified_matches(normalized, source_root)
                if has_device and module["image"]["binary_id"] in binaries]
    if not selected or {module["image"]["binary_id"] for module, _ in selected} != set(binaries):
        raise ValueError("Original postlink tiled concat lost a scoped typed operand")
    modules = {module["image"]["binary_id"]: module for module in normalized["modules"]}
    for (module, descriptor), row in zip(selected, report["modules"], strict=True):
        bid = module["image"]["binary_id"]
        image = {key: module["image"][key] for key in ("path", "sha256")}
        variant = read(checked_reference(row["variant"])["path"])
        qualification = report["component"]
        if descriptor == source_root / ASSETS / WIDE_DESCRIPTOR:
            qualification = {"path": str(source_root / ASSETS / WIDE_QUALIFICATION),
                             "sha256": WIDE_QUALIFICATION_SHA256}
        if (bid != row["binary_id"] or pin(descriptor) != row["descriptor"]
                or row["qualification"] != qualification or variant["descriptor"] != row["descriptor"]
                or variant["original"] != image or variant["original_metadata"] != module["metadata"]
                or variant["producer"] != report["bound_producer"]
                or not variant["unchanged_external_module_ABI"]
                or not variant["all_other_operations_forwarded_byte_exact"]
                or not variant["no_input_mutation"] or variant["original_numerical_payloads_modified"]):
            raise ValueError("Original tiled concat changed a module outside its transport contract")
        dependencies.extend(checked_reference(row[key]) for key in ("variant", "descriptor", "qualification"))
        dependencies.extend(checked_reference(variant[key]) for key in (
            "original", "original_metadata", "variant", "expected_metadata", "tool", "tool_source"))
        old, = read(module["metadata"]["path"])["programs"]
        new, = read(variant["expected_metadata"]["path"])["programs"]
        dims = read(descriptor)
        candidates = [index for index, op in enumerate(old["operations"]) if op["type_type"] == "ConcatOp"
                      and op["type"]["dim"] == 1 and [item["desc"]["shape"] for item in op["type"]["inputs"]]
                      == [[dims["rows"], width] for width in dims["widths"]]]
        index, = candidates
        ops = new["operations"]
        if (signed_json((old["inputs"], old["outputs"], old["operations"]))
                != signed_json((new["inputs"], new["outputs"], ops[:index] + [old["operations"][index]] + ops[index+2:]))
                or new.get("private", False)
                or [op["type_type"] for op in ops[index:index+2]] != ["EmptyOp", "GenericOp"]
                or not variant["link_proof"]["all_original_bytes_preserved"]
                or not variant["link_proof"]["no_original_math_table_reencoding"]
                or Path(variant["variant"]["path"]).read_bytes()[variant["link_proof"]["original_payload_offset"]:]
                != Path(image["path"]).read_bytes()):
            raise ValueError("Original tiled concat failed its byte-exact transport comparison")
        modules[bid] = dict(image=dict(binary_id=bid, **variant["variant"]), metadata=variant["expected_metadata"])
    if list(modules.values()) != program["modules"] or not program["numerical_images_modified"]:
        raise ValueError("Original tiled concat changed the executable module roster")
    return dict(program, modules=normalized["modules"],
                numerical_images_modified=normalized["numerical_images_modified"]), tuple(dependencies)


def restore(pipeline, program, *, binaries=None):
    selected = [(module, descriptor) for module, has_device, descriptor
                in qualified_matches(program, pipeline.source_root)
                if has_device and (binaries is None or module["image"]["binary_id"] in binaries)]
    if not selected:
        return None

    component = pipeline.source_root / ASSETS / COMPONENT
    if pin(component)['sha256'] != COMPONENT_SHA256:
        raise ValueError('Original tiled concat qualification changed')
    evidence = read(component)
    if (evidence['status'] != 'TILED_CONCAT_MODULE_SIGNED_WORD_AND_PRIVATE_GENERATION_PASS'
            or evidence['input_roots_unchanged'] is not True
            or evidence['retained_outputs_after_changed_inputs_and_wrapper_release_exact'] is not True
            or evidence['device_closed'] is not True or evidence['trace_replay'] is not False):
        raise ValueError('Original tiled concat component proof is incomplete')

    authority = pin(component)
    qualifications = {}
    wide_descriptor = pipeline.source_root / ASSETS / WIDE_DESCRIPTOR
    if any(descriptor == wide_descriptor for _, descriptor in selected):
        wide = pipeline.source_root / ASSETS / WIDE_QUALIFICATION
        pinned = pin(wide)
        reviewed = read(wide)
        if (pinned['sha256'] != WIDE_QUALIFICATION_SHA256
                or reviewed['all24_loss_bytes_exact'] is not True
                or not reviewed['status'].endswith('MATCHED_CLEAN_TIMING_PASS')):
            raise ValueError('Original 4096-row tiled concat qualification changed')
        qualifications[wide_descriptor] = pinned

    source = pipeline.source_root / 'prepare_tiled_concat_variant_1264.py'
    code = source.read_text()
    bindings = {
        'R=Path(__file__).resolve().parent': f'R=Path({str(pipeline.source_root)!r})',
        'assert M in out.parents and not out.exists()':
            f'assert Path({str(pipeline.directory)!r}) in out.parents and not out.exists()',
        # The immutable descriptors pin provenance paths. Bind only their local
        # file locations and retain the original four digest checks below.
        'word=read(descriptor);assert': (
            "word=read(descriptor)\n"
            "    for key in ('image','metadata','producer','plan_source'):\n"
            "        base=descriptor.parent if key in ('image','metadata') else R\n"
            "        word[key]['path']=str(base/Path(word[key]['path']).name)\n"
            "    assert"),
        # Downstream layout passes consume the same typed program metadata as
        # the Source decoder, including visibility from the linked binary.
        "('name','inputs','outputs','operations')":
            "('name','inputs','outputs','operations','private')",
    }
    for original, bound in bindings.items():
        if code.count(original) != 1:
            raise ValueError('Original tiled concat I/O contract changed')
        code = code.replace(original, bound)
    adapter = pipeline.directory / 'bound-original-tiled-concat.py'
    adapter.write_text(code)

    variants = {}
    reports = []
    for module, descriptor in selected:
        bid = module['image']['binary_id']
        image = {key: module['image'][key] for key in ('path', 'sha256')}
        metadata = module['metadata']
        key = image['sha256'], metadata['sha256'], descriptor
        if key not in variants:
            output = pipeline.directory / f'tiled-column-concat-{bid}'
            pipeline.command(adapter, '--image', image['path'], '--metadata', metadata['path'],
                             '--descriptor', descriptor, '--output', output, bound_original=source)
            variants[key] = output / 'VARIANT.json'
        receipt = variants[key]
        proof = read(receipt)
        if (proof['original'] != image or proof['original_metadata'] != metadata
                or proof['descriptor'] != pin(descriptor)
                or proof['unchanged_external_module_ABI'] is not True
                or proof['all_other_operations_forwarded_byte_exact'] is not True
                or proof['no_input_mutation'] is not True
                or proof['original_numerical_payloads_modified'] is not False):
            raise ValueError('Original tiled concat did not preserve the source module ABI and effects')
        decoded = proof['expected_metadata']
        if pin(decoded['path']) != decoded or read(decoded['path'])['programs'][0]['private'] is not False:
            raise ValueError('Original tiled concat variant must retain its public program visibility')
        module.update(image=dict(binary_id=bid, **proof['variant']), metadata=decoded)
        reports.append(dict(binary_id=bid, variant=pin(receipt), descriptor=pin(descriptor),
                            qualification=qualifications.get(descriptor, authority)))

    program['numerical_images_modified'] = True
    report = pipeline.directory / 'TILED_COLUMN_CONCAT.json'
    save(report, dict(producer=pin(source), bound_producer=pin(adapter),
                      component=pin(component), modules=reports,
                      original_numerical_payloads_modified=False))
    return report

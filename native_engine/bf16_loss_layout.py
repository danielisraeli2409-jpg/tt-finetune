"""Use the original BF16 input linker for an already-tiled loss handoff."""

import copy
import json
from pathlib import Path
import shutil
import subprocess

from .literal_reader_rewrite import _extract_metadata
from .normalization import refs as _layout_refs
from .original_paged_reader_resources import checked, source_module
from .structural import pin, read


TOOL = Path(__file__).parent / 'resources/original-bf16-input-layout/BUILD.json'
CONTRACT = 'DIRECT_BF16_INPUT_TILIZE_ONLY_READ_CONSUMERS_V1'
PROOF = 'original_bf16_loss_tiled_input'
DIRECT_PASS = 'original_direct_bf16_loss_tiled_input'
GRID = dict(core_ranges=[dict(start_coord=dict(x=0, y=0), end_coord=dict(x=10, y=9))])
DRAM = dict(buffer_type='DRAM', tensor_memory_layout='Interleaved')
PAD_LAYOUT = {
    'to_layout_op.hpp': '6fbc582387f5b9525c67a59ae5dd257695195556af64f6f5e32fe49aabfea867',
    'to_layout_op.cpp': '85fccca0de84fdc83fbf098573d0783c50528123fe2e35baa3cabf459334078b',
}


def _padded_layout_authority():
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource

    sdk = NativeRuntimeSource.packaged().runtime_root / 'tt-metal/ttnn/cpp/ttnn/operations/core/to_layout'
    paths = [sdk / name for name in PAD_LAYOUT]
    if not all(path.is_file() for path in paths):
        return []
    receipts = [pin(path) for path in paths]
    if [item['sha256'] for item in receipts] != list(PAD_LAYOUT.values()):
        return []
    return receipts


def _refs(value):
    return set(_layout_refs(value))


def _physical(desc, shape, tile):
    return (desc['shape'] == shape and desc['local_shape'] == shape
            and desc['mesh_shape'] == [1, 1] and desc['shard_status'] == 'Unsharded'
            and desc['layout']['memory_desc'] == dict(
                data_type='BFloat16', storage_type='Device', tile_shape=dict(x=tile, y=tile),
                memory_config=DRAM))


def _arg(arg_type, field, value):
    return dict(arg_type=arg_type, arg={field: value})


def _compact_reader(operation, source, target):
    from tt_finetune.kernels.tt_lang_batched_nll_words import BatchedNLLWordsPlan

    shape = source['desc']['shape']
    if len(shape) != 3:
        return False
    batch, length, vocab = shape
    if batch <= 0 or length <= 0 or length % 32 or vocab <= 0 or vocab % 32:
        return False
    plan = BatchedNLLWordsPlan(batch, length, vocab, 'compact')
    if (not _physical(source['desc'], shape, 32)
            or not _physical(target['desc'], list(plan.output_shape), 32)
            or operation['io_tensors'] != [source, target]
            or operation['program_type'] != 'ProgramDescriptor'
            or operation['additional_args_type'] or operation['additional_args']):
        return False
    program = operation['program']
    if len(program['kernels']) != 1 or program['semaphores']:
        return False
    kernel, = program['kernels']
    expected = plan.program()['kernels'][0]['cpp_source']
    buffers = [dict(total_size=size, core_range=GRID,
                    formats=[dict(buffer_index=index, dtype='BFloat16', page_size=2048)])
               for index, size in enumerate((4096, 4096, 2048))]
    compile_args = [_arg('KernelArgCBBufferIndex', 'buffer_index', i) for i in range(3)]
    compile_args += [_arg('KernelArgTensorAccessorArgs', 'operand_index', i) for i in (0, 1)]
    runtime_args = [_arg('KernelArgBufferAddressOfTensor', 'operand_index', i) for i in (0, 1)]
    return (program['cbs'] == buffers and kernel['source'] == expected
            and kernel['source_type'] == 'SOURCE_CODE' and kernel['config_type'] == 'ReaderKernelConfig'
            and kernel['config'] == {} and kernel['core_ranges'] == GRID and not kernel['rt_args']
            and kernel['ct_args'] == dict(args=compile_args)
            and kernel['common_rt_args'] == dict(args=runtime_args))


def _compact_port(root):
    """The removed input copy feeds one reshape and the source-exact read-only port."""
    ops = root['operations']
    if root['private'] or len(ops) < 5 or len(root['inputs']) < 2:
        return None
    if [op['type_type'] for op in ops[:5]] != [
            'ToLayoutOp', 'DeallocateOp', 'ReshapeOp', 'DeallocateOp', 'GenericOp']:
        return None
    layout, drop_row, reshape, drop_tile, compact = [op['type'] for op in ops[:5]]
    incoming, tiled, view = layout['in'], layout['out'], reshape['out']
    shape, view_shape = incoming['desc']['shape'], view['desc']['shape']
    if (len(shape) != 2 or len(view_shape) != 3 or any(x <= 0 or x % 32 for x in shape)
            or shape != [view_shape[0] * view_shape[1], view_shape[2]]
            or not _physical(incoming['desc'], shape, 1) or not _physical(tiled['desc'], shape, 32)
            or layout['dtype'] is not None or layout['layout'] != 'Tile' or layout['memcfg'] != DRAM
            or reshape['in'] != tiled or reshape['shape'] != view_shape or reshape['memory_config'] != DRAM
            or drop_row != dict(force=False, **{'in': incoming})
            or drop_tile != dict(force=False, **{'in': tiled})):
        return None
    ports = [i for i, entry in enumerate(root['inputs']) if entry == incoming]
    if len(ports) != 1 or len(compact['io_tensors']) != 2:
        return None
    target = compact['io_tensors'][1]
    ids = {r['global_id'] for r in (incoming, tiled, view, target)}
    if (len(ids) != 4 or target not in root['inputs'] or not _compact_reader(compact, view, target)
            or _refs(root['outputs']) & {incoming['global_id'], tiled['global_id'], view['global_id']}):
        return None
    alias_ids = {r['global_id'] for r in (incoming, tiled, view)}
    for op in ops[5:]:
        if (_refs(op['type']) & alias_ids and
                (op['type_type'] != 'DeallocateOp' or op['type'] != dict(force=False, **{'in': view}))):
            return None
    return dict(
        contract=CONTRACT, program=0,
        ports=[dict(port=ports[0], original_id=incoming['global_id'], tiled_id=tiled['global_id'],
                    to_layout_operation=0, deallocation_operations=[1, 3])],
        destination_port=root['inputs'].index(target), owner='projection_to_compaction')


def _softmax_port(root):
    """The tiled input is a read-only operand of the original max and subtract."""
    ops = root['operations']
    if root['private'] or len(root['inputs']) != 1 or len(root['outputs']) != 1:
        return None
    if [op['type_type'] for op in ops] != [
            'ToLayoutOp', 'DeallocateOp', 'ReductionOp', 'EltwiseBinaryOp', 'DeallocateOp',
            'DeallocateOp', 'EltwiseUnaryOp', 'ReductionOp', 'DeallocateOp', 'EltwiseUnaryOp',
            'DeallocateOp', 'ReshapeOp', 'DeallocateOp', 'EltwiseBinaryOp', 'DeallocateOp', 'DeallocateOp']:
        return None
    layout, maximum, subtract = (ops[i]['type'] for i in (0, 2, 3))
    incoming, tiled = layout['in'], layout['out']
    shape = incoming['desc']['shape']
    if (root['inputs'] != [incoming] or len(shape) != 2 or min(shape) <= 0 or shape[1] % 32
            or not _physical(incoming['desc'], shape, 1) or not _physical(tiled['desc'], shape, 32)
            or layout['dtype'] is not None or layout['layout'] != 'Tile' or layout['memcfg'] != DRAM
            or maximum['type'] != 'Max' or maximum['in'] != tiled
            or subtract['type'] != 'Subtract' or subtract['lhs'] != tiled
            or ops[1]['type'] != dict(force=False, **{'in': incoming})
            or ops[5]['type'] != dict(force=False, **{'in': tiled})):
        return None
    ids = {t['global_id'] for t in (incoming, tiled)}
    if len(ids) != 2 or _refs(root['outputs']) & ids:
        return None
    for i, op in enumerate(ops[1:], start=1):
        allowed = {1: incoming['global_id'], 2: tiled['global_id'],
                   3: tiled['global_id'], 5: tiled['global_id']}
        if (_refs(op['type']) & ids) != ({allowed[i]} if i in allowed else set()):
            return None
    if (_refs({key: value for key, value in maximum.items() if key != 'in'}) & ids
            or _refs({key: value for key, value in subtract.items() if key != 'lhs'}) & ids):
        return None
    return dict(contract=CONTRACT, program=0, owner='compaction_to_softmax',
                ports=[dict(port=0, original_id=incoming['global_id'], tiled_id=tiled['global_id'],
                            to_layout_operation=0, deallocation_operations=[1, 5])])


def port_proof(root):
    return _compact_port(root) or _softmax_port(root)


def _fresh_matmul_destination(root, output, matmul_index):
    """Prove the explicit tiled destination supplied to the original Matmul."""
    ops = root['operations']
    matmul = ops[matmul_index]['type']
    gid = output['global_id']
    if (root['outputs'] != [output] or _refs(root['inputs']) & {gid}
            or matmul.get('optional_output_tensor') != output
            or matmul['out']['desc'] != output['desc']
            or matmul['out']['global_id'] == gid
            or _refs((matmul['a'], matmul['b'])) & {gid}):
        return False
    users = [i for i, op in enumerate(ops) if gid in _refs(op['type'])]
    if len(users) != 2 or users[-1] != matmul_index:
        return False
    factory = ops[users[0]]
    if factory['type_type'] != 'FullOp':
        return False
    fill = factory['type']
    value = fill.get('fill_value', {}).get('value')
    from math import copysign

    return (fill['out'] == output and fill['shape'] == output['desc']['shape']
            and fill['layout'] == 'Tile' and fill['dtype'] == 'BFloat16'
            and fill['memcfg'] == DRAM and fill['fill_value_type'] == 'FP'
            and type(value) is float and value == 0.0 and copysign(1.0, value) == 1.0)


def _fresh_pointwise_result(root, output):
    """Recognize an independent, full-tile writer with no padding to restore."""
    from .compiled_tensor_effects import summarize

    shape = output['desc']['shape']
    gid = output['global_id']
    if (root['private'] or root['outputs'] != [output] or gid in _refs(root['inputs'])
            or len(shape) != 2 or any(extent <= 0 or extent % 32 for extent in shape)
            or not _physical(output['desc'], shape, 32)):
        return False
    try:
        effects = summarize(root, {})
    except AssertionError:
        return False
    if effects['writes'] or effects['opaque']:
        return False
    origins, = effects['results']
    return any(op['type_type'] in ('EltwiseUnaryOp', 'EltwiseBinaryOp')
               and op['type'].get('out') == output and origins == {('fresh', index, gid)}
               for index, op in enumerate(root['operations']))


def _caller_proof(program, metadata, binary, proof):
    from .cached_destination_census import has_cached_destination

    root = metadata[binary]['programs'][0]
    port = proof['ports'][0]['port']
    target_port = proof.get('destination_port')
    tiled = root['operations'][0]['type']['out']['desc']
    layout_rows = {row['label']: row for row in program['layouts']}
    layouts = {row['label'] for row in program['layouts']
               if (row['binary_id'], row['program'], row['port']) == (binary, 0, port)}
    if not layouts:
        return None
    schedule = program['variant_schedule']
    binding_keys = ('first_bindings', 'steady_bindings', 'first_step_final_bindings', 'final_bindings')
    if 'direct_placement_scope' in program:
        # Direct binds the active recurring entries without mirrored legacy bodies.
        bindings = [row for key in binding_keys for row in program.get(key, ())]
    else:
        bindings = [row for key in binding_keys for row in program[key]]
    for row in schedule['startup'] + schedule['cycle']:
        for key in ('entry_bindings', 'bindings', 'final_bindings'):
            bindings.extend(row.get(key, ()))
    if 'direct_placement_scope' in program:
        bindings.extend(schedule['startup_final_bindings'])
        for group in schedule.get('startup_final_bindings_by_step', {}).values():
            bindings.extend(group)
    externally_bound = {row['destination'] for row in bindings}
    externally_bound.update(row['source'] for row in bindings if row['kind'] == 'cell')
    externally_bound.update(program['bootstrap_cache_input_cells_retained_through_device_close'])
    uses = []
    for name, ops in program['blocks'].items():
        definitions, consumers = {}, {}
        for index, event in enumerate(ops):
            for cell in event['inputs']:
                consumers.setdefault(cell, []).append(index)
            for cell in event['outputs']:
                definitions.setdefault(cell, []).append(index)
        converted = set()
        submits = {i for i, e in enumerate(ops) if e.get('binary_id') == binary}
        for index, event in enumerate(ops):
            if event.get('layout') not in layouts:
                continue
            if event['kind'] != 'toLayout' or event['retain_option'] != 1:
                return None
            (src,), (dst,) = event['inputs'], event['outputs']
            if (dst in externally_bound or definitions.get(dst) != [index]
                    or len(consumers.get(dst, ())) != 1):
                return None
            use, = consumers[dst]
            if use not in submits or not index < use or ops[use]['inputs'][port] != dst:
                return None
            prior = [i for i in definitions.get(src, ()) if i < index]
            if not prior:
                return None
            producer = ops[prior[-1]]
            if producer['kind'] != 'submit' or producer['outputs'].count(src) != 1:
                return None
            call = metadata[producer['binary_id']]['programs'][producer['program']]
            if len(call['outputs']) != len(producer['outputs']):
                return None
            output = call['outputs'][producer['outputs'].index(src)]
            if output['desc'] != tiled:
                return None
            if any(other['kind'] not in ('toLayout', 'create_owned_host', 'create_borrowed_host')
                   or src in other['inputs'] or src in other['outputs'] for other in ops[index + 1:use]):
                return None
            if proof['owner'] == 'compaction_to_softmax':
                # A fresh exact compaction fills all physical pages and writes +0 to
                # the missing rows. The original SDK untilize/tilize uses +0 too.
                compact = _compact_port(call)
                if compact is None or call['inputs'][compact['destination_port']] != output:
                    return None
                converted.add(use)
                uses.append(dict(block=name, producer=prior[-1], layout=index, consumer=use,
                                 kept_compact_source=src, positive_zero_padding=True))
                continue
            if producer['outputs'] != [src]:
                return None
            matmul_result = any(
                    op['type_type'] == 'MatmulOp'
                    and (op['type']['out'] == output
                         or (op['type'].get('optional_output_tensor') == output
                             and (has_cached_destination(call) or _fresh_matmul_destination(call, output, i))))
                    for i, op in enumerate(call['operations']))
            if not matmul_result and not _fresh_pointwise_result(call, output):
                return None
            target = ops[use]['inputs'][target_port]
            target_defs = definitions.get(target, ())
            if len(target_defs) != 1 or not target_defs[0] < use:
                return None
            upload = ops[target_defs[0]]
            if upload['kind'] != 'toLayout' or upload['outputs'] != [target]:
                return None
            port_layout = layout_rows[upload['layout']]
            destination = metadata[port_layout['binary_id']]['programs'][port_layout['program']]['inputs'][port_layout['port']]
            if destination['desc'] != root['inputs'][target_port]['desc']:
                return None
            creator_defs = definitions.get(upload['inputs'][0], ())
            if (len(creator_defs) != 1 or not creator_defs[0] < target_defs[0]
                    or ops[creator_defs[0]]['kind'] not in ('create_owned_host', 'create_borrowed_host')
                    or ops[creator_defs[0]]['inputs']
                    or ops[creator_defs[0]]['shape'] != destination['desc']['shape']
                    or ops[creator_defs[0]]['data_type_enum'] != 2):
                return None
            converted.add(use)
            uses.append(dict(block=name, producer=prior[-1], layout=index, consumer=use,
                             kept_cached_source=src, fresh_destination=target))
        if converted != submits:
            return None
    return uses or None


def select(program):
    """Recognize the complete caller and callee contract across active and mirrored blocks."""
    if (program.get('schema') != 'experimental_compact_training_program_variants_v3'
            or program.get('trace_replay') is not False
            or program.get('no_physical_alias_or_readonly_credit') is not True
            or any(key in program for key in ('geometry_variants', 'input_window_variants',
                   'source_execution_variants', 'checkpoint_schedule', 'evaluation_schedule', 'terminal_evaluation'))):
        return {}
    metadata = {row['image']['binary_id']: read(row['metadata']['path']) for row in program['modules']}
    selected = {}
    padding = None
    for binary, doc in metadata.items():
        if len(doc['programs']) == 1:
            proof = port_proof(doc['programs'][0])
            if proof is not None:
                if proof['owner'] == 'compaction_to_softmax':
                    if padding is None:
                        padding = _padded_layout_authority()
                    if not padding:
                        continue
                callers = _caller_proof(program, metadata, binary, proof)
                if callers:
                    selected[binary] = dict(linker=proof, caller_sites=callers)
                    if proof['owner'] == 'compaction_to_softmax':
                        selected[binary]['sdk_positive_zero_padding'] = padding
    from .bf16_frozen_weight_flow import select as select_frozen_weights

    frozen_weights = select_frozen_weights(program, metadata)
    if selected.keys() & frozen_weights.keys():
        raise ValueError('BF16 layout selectors claimed more than one transport for a program')
    return {**selected, **frozen_weights}


def _rewritten_metadata(desc, proof):
    expected = copy.deepcopy(desc)
    root = expected['programs'][proof['program']]
    port, = proof['ports']
    root['inputs'][port['port']] = root['operations'][port['to_layout_operation']]['type']['out']
    removed = {port['to_layout_operation'], *port['deallocation_operations']}
    root['operations'] = [op for i, op in enumerate(root['operations']) if i not in removed]
    return expected


def _metadata_exact(before, after):
    signed_json = source_module('prepare_generic_packed_window_701').signed_json
    semantics = source_module('prepare_packed_window_candidate_663').semantics
    return signed_json(semantics(before)) == signed_json(semantics(after))


def _linker(tool_path):
    tool = read(tool_path)
    if tool.get('schema') == 'ORIGINAL_BF16_LAYOUT_TOOLS_V1':
        root = Path(tool_path).parent
        files = tool['files']
        expected = ('helper', 'source', 'schema', 'raw_clone', 'header',
                    'exporter', 'exporter_source')
        if set(files) != set(expected):
            raise ValueError('Packaged BF16 tiled-port tool manifest changed')
        resolved = {}
        for role, item in files.items():
            if role == 'header':
                if item.get('package_path') != '_resources/native_compiler/creators/qualified_schema_ordered_002.h':
                    raise ValueError('Packaged BF16 layout linker header path changed')
                resolved[role] = checked(item)
                continue
            name = item['path']
            if role in ('schema', 'exporter_source'):
                allowed = {'schema': 'normalization/schema.bfbs',
                           'exporter_source': 'expose_bf16_layout_owner.cpp'}
                if name != allowed[role]:
                    raise ValueError('Packaged BF16 layout shared resource path changed')
                path = root.parent / name
            else:
                if Path(name).name != name or name in ('', '.', '..'):
                    raise ValueError('Packaged BF16 tiled-port tool path is not local')
                path = root / name
            if path.is_symlink() or not path.is_file() or pin(path)['sha256'] != item['sha256']:
                raise ValueError('Packaged BF16 tiled-port tool changed')
            resolved[role] = dict(path=str(path), sha256=item['sha256'])
        return resolved, list(resolved.values())
    # Saved evidence still uses the original build receipt.
    dependencies = [tool[key] for key in ('helper', 'source', 'schema', 'raw_clone', 'header')]
    if any(pin(item['path']) != item for item in dependencies):
        raise ValueError('Original BF16 tiled-port linker changed')
    return tool, dependencies


def _stage_tool(item, directory):
    path = directory / Path(item['path']).name
    shutil.copyfile(item['path'], path)
    path.chmod(0o755)
    staged = pin(path)
    if staged['sha256'] != item['sha256']:
        raise ValueError('Staged BF16 tiled-port tool changed')
    return staged


def link(program, directory, *, source_root, metadata_helper, metadata_profile=None):
    """Apply the original binary rewrite and check its entire signed metadata."""
    selected = select(program)
    if not selected:
        return program, None
    tool_path = TOOL
    tool, _ = _linker(tool_path)
    directory.mkdir()
    helper = _stage_tool(tool['helper'], directory)
    emitted = []
    for module in program['modules']:
        image, desc = module['image'], module['metadata']
        binary = image['binary_id']
        if binary not in selected:
            continue
        if pin(desc['path']) != desc or pin(image['path']) != {k: v for k, v in image.items() if k != 'binary_id'}:
            raise ValueError('Original BF16 tiled-port source changed')
        proof = selected[binary]['linker']
        spec = directory / f'{binary}.json'
        output = directory / f'{binary}.ttnn'
        spec.write_text(json.dumps(proof) + '\n')
        subprocess.run([helper['path'], image['path'], str(output), tool['schema']['path'], str(spec)],
                       check=True, capture_output=True, timeout=20)
        emitted.append((module, _rewritten_metadata(read(desc['path']), proof), pin(output)))
    output = directory / 'metadata'
    request = directory / 'METADATA_REQUEST.json'
    request.write_text(json.dumps(dict(helper=metadata_helper, output=str(output),
                                       images=[row[2] for row in emitted])) + '\n')
    _extract_metadata(request, directory, metadata_profile)
    index = read(output / 'index.json')
    replacements = {}
    changes = []
    for original, expected, image in emitted:
        metadata = index[image['sha256']]
        if not _metadata_exact(read(metadata['path']), expected):
            raise ValueError('Original BF16 tilize handoff changed unrelated SDK metadata')
        binary = original['image']['binary_id']
        updated = dict(original, image=dict(image, binary_id=binary), metadata=metadata)
        replacements[binary] = updated
        changes.append(dict(original=original, selected=updated, proof=selected[binary]))
    candidate = dict(program, modules=[replacements.get(row['image']['binary_id'], row)
                                       for row in program['modules']], numerical_images_modified=True)
    report = directory / 'BF16_LOSS_LAYOUT.json'
    report.write_text(json.dumps(dict(contract=CONTRACT, linker=pin(tool_path), changes=changes,
                                      metadata_helper=metadata_helper,
                                      prior_numerical_images_modified=program['numerical_images_modified'],
                                      original_kernel_source_and_arguments_unchanged=True,
                                      device_qualification=False), indent=2) + '\n')
    return candidate, report


def _checked(item):
    if pin(item['path']) != item:
        raise ValueError('Original BF16 tiled-port proof dependency changed')
    return read(item['path'])


def proof_dependencies(program):
    item = program[PROOF]
    report = _checked(item)
    _checked(report['linker'])
    _, tools = _linker(report['linker']['path'])
    artifacts = [item, report['linker'], report['metadata_helper'], *tools]
    for change in report['changes']:
        artifacts.extend(change['proof'].get('sdk_positive_zero_padding', ()))
        if 'original_layout_planner' in change['proof']:
            artifacts.append(change['proof']['original_layout_planner'])
            initialized = change['proof']['frozen_weight_flow'].get('direct_initialized_owner')
            if initialized is not None:
                artifacts.append(initialized['binding'])
        for module in (change['original'], change['selected']):
            image = module['image']
            artifacts.extend((module['metadata'], dict(path=image['path'], sha256=image['sha256'])))
    if any(pin(artifact['path']) != artifact for artifact in artifacts):
        raise ValueError('Original BF16 tiled-port artifact changed')
    return {item['path']: item['sha256'] for item in artifacts}


def verify(program):
    """Reapply the use proof and undo the typed overlay for original composition checks."""
    from .preparation_lifetimes import FROZEN_RECORDED_OWNERS

    if 'direct_placement_scope' not in program and (
            program['device_schedule']['mode'] != 'full_step_resident'
            or FROZEN_RECORDED_OWNERS not in program):
        raise ValueError('The tiled loss input is outside its recorded owner contract')
    proof_dependencies(program)
    report = _checked(program[PROOF])
    if report['contract'] != CONTRACT or program['numerical_images_modified'] is not True:
        raise ValueError('Original BF16 tiled-port contract changed')
    changes = {row['original']['image']['binary_id']: row for row in report['changes']}
    if not changes or len(changes) != len(report['changes']):
        raise ValueError('The tiled loss proof must identify each changed module once')
    modules = []
    for module in program['modules']:
        row = changes.get(module['image']['binary_id'])
        if row is None:
            modules.append(module)
            continue
        if module != row['selected']:
            raise ValueError('Selected BF16 tiled-port binary changed')
        original = row['original']
        expected = _rewritten_metadata(_checked(original['metadata']), row['proof']['linker'])
        if not _metadata_exact(_checked(module['metadata']), expected):
            raise ValueError('Original BF16 tiled-port metadata cannot be reproduced')
        modules.append(original)
    before = dict(program, modules=modules,
                  numerical_images_modified=report['prior_numerical_images_modified'])
    del before[PROOF]
    if select(before) != {binary: row['proof'] for binary, row in changes.items()}:
        raise ValueError('The original BF16 tiled-port caller or callee changed')
    return before

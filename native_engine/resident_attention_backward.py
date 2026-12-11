"""Compose the original rectangular Resident attention-backward passes."""

from .original_optimizer_loader import original_module

import struct
import subprocess
from pathlib import Path

from .attention_statistics_rematerialization import checked, observer_labels
from .optimization import pin, read, save


def _linked_geometry(program, row_review, resources):
    if (observer_labels(program) is None
            or program.get('source_forward_hidden_boundary')
            or program.get('experimental_device_prefix_initializers')
            or program.get('pre_backward_completion_retirement', {}).get('points')):
        return None
    rows = read(checked(row_review))['changed']
    if not rows or {row['phase'] for row in rows} != {'forward', 'row_correction', 'dq', 'dkdv'}:
        return None
    kv_geometry = original_module('prepare_resident_kv_training_3282').key
    geometry_key = original_module('prepare_whole_query_statistics_3239').geometry_key

    geometries = [row['geometry'] for row in rows]
    base = geometries[0]
    if any(kv_geometry(value) != kv_geometry(base) for value in geometries):
        return None
    whole = dict(base, query_start=0, query_tokens=base['tokens'],
                 reference_query_tokens=base['query_tokens'])
    query = read(resources/'whole-query-contiguous-ports-3223/RESULT.json')['cases']
    kv = read(resources/'resident-kv-compiled-regions-3280/RESULT.json')['cases']
    if (sum(geometry_key(row['geometry']) == geometry_key(whole) for row in query) != 1
            or sum(kv_geometry(row['geometry']) == kv_geometry(base) for row in kv) != 1):
        return None
    return base


def _completion_input(program):
    compile_liveness = original_module('compile_variant_completion_liveness_685').compile_liveness

    compiled = compile_liveness(program)
    field = 'variant_completion_liveness'
    previous = dict(program[field])
    fresh = dict(compiled[field])
    registered = fresh.pop('registered_cells')
    previous.pop('registered_cells')
    if registered != len(program['cell_labels']) or previous != fresh:
        raise ValueError('Original Resident link changes completion liveness')
    if any(compiled[name] != program[name] for name in program if name != field):
        raise ValueError('Original Resident link changes completion ownership')
    compiled.setdefault('pre_backward_completion_retirement', dict(points=[]))
    return compiled


def _workspace_seed(program, geometry, resources, output):
    original = read(resources/'tagged-prefix-native-pad-primitives-3073/BUILD.json')
    for key in ('helper', 'source', 'seed'):
        checked({name: original[key][name] for name in ('path', 'sha256')})
    shape = [geometry['batch_size'] * geometry['heads'] * geometry['tokens'], geometry['dimension']]
    image = output/'workspace-zero.ttnn'
    prefix_id = 1 << 63
    if prefix_id in {module['image']['binary_id'] for module in program['modules']}:
        raise ValueError('Original workspace initialization identifier conflicts with a module')
    subprocess.run([original['helper']['path'], original['seed']['path'], str(image),
                    *map(str, shape), '0'], check=True, stdout=subprocess.DEVNULL, timeout=40)
    return dict(contract='EXACT_DIRECT_FIRST_USE_TAGGED_ZERO_TAIL_NATIVE_PAD_V1',
                original_retirement_completion_and_training_math_unchanged=True,
                modules=[dict(binary_id=prefix_id, dtype=0, shape=shape, image=pin(image))],
                lower_source_bytes=1 << 20, upper_source_bytes=128 << 20,
                small_unproven_shapes_use_original_layout=True)


def bind_workspace_metadata(program, helper, output):
    from tt_finetune.native_compiler_metadata import extract

    registry = program['experimental_device_prefix_initializers']
    modules = registry['modules']
    request = output/'WORKSPACE_METADATA_REQUEST.json'
    metadata = output/'workspace-metadata'
    save(request, dict(helper=helper, output=str(metadata),
                       images=[module['image'] for module in modules]))
    extract(request)
    images = read(metadata/'index.json')
    fp32_tile = dict(data_type='Float32', memory_config=dict(buffer_type='DRAM',
                     tensor_memory_layout='Interleaved'), storage_type='Device',
                     tile_shape=dict(x=32, y=32))
    for module in modules:
        identity = images[module['image']['sha256']]
        root, = read(checked(identity))['programs']
        source, = root['inputs']
        target, = root['outputs']
        operation, = root['operations']
        pad = operation['type']
        rows, columns = module['shape']
        if (operation['type_type'] != 'PadOp' or module['dtype'] != 0
                or pad['in'] != source or pad['out'] != target
                or source['desc']['shape'] != [32, 32] or target['desc']['shape'] != [rows, columns]
                or target['desc']['local_shape'] != [rows, columns]
                or any(port['desc']['layout']['memory_desc'] != fp32_tile for port in (source, target))
                or pad['padding'] != [0, rows - 32, 0, columns - 32]
                or struct.pack('<f', pad['value']) != bytes(4)
                or pad['memcfg'] != fp32_tile['memory_config']):
            raise ValueError('Original workspace PadOp has a different FP32 zero or layout contract')
        module['metadata'] = identity


def _binding(output, program, run):
    save(output, dict(run, program=pin(program)))
    return output


def _program(run):
    return read(checked(read(run)['program']))


def _check_tiled_callers(program, report):
    layouts = {row['label']: row for row in program['layouts']}
    changes = {row['binary_id']: row['ports'] for row in report['changed']}
    reached = set()
    for block in program['blocks'].values():
        definitions = {}
        for operation in block:
            binary = operation.get('binary_id')
            if operation['kind'] == 'submit' and binary in changes:
                for row in changes[binary]:
                    port = row['port']
                    producer = definitions.get(operation['inputs'][port], {})
                    target = layouts.get(producer.get('layout'), {})
                    if (producer.get('kind') != 'toLayout'
                            or (target.get('binary_id'), target.get('program'), target.get('port'))
                            != (binary, operation['program'], port)):
                        raise ValueError('Original tiled input requires an exact caller layout binding')
                reached.add(binary)
            for label in operation['outputs']:
                definitions[label] = operation
    if reached != changes.keys():
        raise ValueError('Original tiled input transformation selected an unverified caller')


def _anchor(sequence, instruction):
    matches = [index for index, value in enumerate(sequence) if value == instruction]
    if len(matches) != 1:
        raise ValueError('Original training phase anchor is absent or ambiguous')
    return matches[0]


def _bind_phases(parent, linked, output):
    owner = parent['experimental_owned_forward']
    if (linked['experimental_owned_forward'] != owner
            or parent['completion_keep_cells'] != linked['completion_keep_cells']
            or parent['blocks']['initialization'] != linked['blocks']['initialization']):
        raise ValueError('Original Resident preparation or terminal owners changed')
    phases = read(checked(owner['phase_plan']))
    observed = set(observer_labels(parent)).union(*parent['completion_keep_cells'].values())
    for name, regions in phases['phase_partitions'].items():
        before, after = (value['blocks'][name] for value in (parent, linked))
        previous_forward, previous_loss, previous_optimizer, previous_end = (
            row['end_event_exclusive'] for row in regions)
        forward = _anchor(after, before[previous_forward - 1]) + 1
        loss = _anchor(after, before[previous_loss - 1]) + 1
        optimizer = _anchor(after, before[previous_optimizer])
        if (previous_end != len(before)
                or before[previous_forward:previous_loss] != after[forward:loss]
                or before[previous_optimizer:] != after[optimizer:]
                or not 0 < forward < loss < optimizer < len(after)):
            raise ValueError('Original Resident attention link changed loss or optimizer instructions')
        users = observed | {cell for instruction in after for cell in instruction['inputs']}
        kept = iter(after[:forward])
        next_kept = next(kept, None)
        for event in before[:previous_forward]:
            if event == next_kept:
                next_kept = next(kept, None)
            elif (event['kind'] != 'create_borrowed_host' or event['inputs']
                  or users.intersection(event['outputs'])):
                raise ValueError('Original Resident attention link changed live forward instructions')
        if next_kept is not None:
            raise ValueError('Original Resident attention link added a forward instruction')
        edges = [0, forward, loss, optimizer, len(after)]
        for region, start, end in zip(regions, edges[:-1], edges[1:], strict=True):
            region.update(start_event=start, end_event_exclusive=end)
    phase = output/'PHASE_PLAN.json'
    save(phase, phases)
    end = _anchor(linked['blocks']['first'],
                  parent['blocks']['first'][owner['end_event_exclusive'] - 1]) + 1
    linked['experimental_owned_forward'] = dict(owner, end_event_exclusive=end, phase_plan=pin(phase))


def restore(pipeline, parent, binding):
    """Use current typed operands and qualified components with original linkers."""
    run = read(binding)
    resources = pipeline.source_root/'modular-compiled-training-20261028-001'
    geometry = _linked_geometry(parent, run['attention_output_rows_review'], resources)
    if geometry is None:
        return None
    if pipeline.metadata_helper is None:
        return None
    if _program(binding) != parent:
        raise ValueError('Original Resident attention input differs from the compiler binding')
    output = pipeline.directory/'original-resident-attention-backward'
    output.mkdir()
    program_path = output/'COMPLETION_INPUT.json'
    save(program_path, _completion_input(parent))
    run['schema'] = 'short_complete_training_profile_v1'
    binding = _binding(output/'PAIR_REQUEST.json', program_path, run)
    pairs = output/'pairs'
    pipeline.command('prepare_resident_training_pairs_3178.py', '--parent', binding, '--output', pairs)

    binding = pairs/'RUN.json'
    program = _program(binding)
    direct_layout = None
    if 'direct_placement_scope' in parent:
        from . import resident_layout_bindings

        proof = resident_layout_bindings.prove(program, binding, output/'LAYOUT_BINDING.json')
        direct_layout = Path(resident_layout_bindings.__file__).resolve(), proof
    program['experimental_device_prefix_initializers'] = _workspace_seed(program, geometry, resources, output)
    program_path = output/'PREFIX_INPUT.json'
    save(program_path, program)
    binding = _binding(output/'QUERY_REQUEST.json', program_path, read(binding))
    for name, step in (
        ('whole-query', 'prepare_whole_query_statistics_3239.py'),
        ('tiled-ports', 'prepare_tiled_FP32_inputs_3104.py'),
        ('resident-kv', 'prepare_resident_kv_training_3282.py'),
        ('whole-dq', 'prepare_whole_dq_training_3309.py'),
    ):
        stage = output/name
        arguments = ('--parent', binding, '--output', stage)
        if direct_layout is not None and name != 'tiled-ports':
            runner, proof = direct_layout
            pipeline.command(step, proof, *arguments, proof_runner=runner)
        else:
            pipeline.command(step, *arguments)
        binding = stage/'RUN.json'
        if name == 'tiled-ports':
            review = read(checked(read(binding)['fp32_input_layout_review']))
            _check_tiled_callers(_program(binding), review)

    linked = _program(binding)
    _bind_phases(parent, linked, output)
    linked['experimental_owned_forward'].update(
        numerical_images_and_arithmetic_unchanged=False,
        original_numerical_contract_retained_by_component_evidence=True)
    bind_workspace_metadata(linked, pipeline.metadata_helper, output)
    final = output/'PROGRAM.json'
    save(final, linked)
    return _binding(output/'RUN.json', final, read(binding))

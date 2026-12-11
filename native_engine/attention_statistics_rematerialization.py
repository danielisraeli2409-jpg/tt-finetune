"""Bind the original statistics-only and invariant reader transforms."""

from native_engine.original_optimizer_loader import ACTIVE, original_module

import argparse
from pathlib import Path
import subprocess
import sys

from native_engine.optimization import pin, read, save


def checked(identity):
    path = Path(identity['path'])
    if pin(path) != identity:
        raise ValueError(f'Original attention preparation input changed: {path}')
    return path


def observer_labels(program):
    """Existing direct forward and terminal reads outside the instruction list."""
    forward = program.get('experimental_owned_forward', {})
    if (not forward.get('output_labels')
            or program.get('source_terminal_role_correspondence')
            or any(key in program for key in ('geometry_variants', 'source_execution_variants',
                                             'terminal_evaluation', 'evaluation_schedule',
                                             'public_typed_optimizer_terminal_owners',
                                             'first_gradient_observation'))):
        return None
    terminal = program.get('public_optimizer_terminal_owners', {})
    if terminal.get('contract') == 'SOURCE_FINAL_EXPORT_PARALLEL_PHI_OWNER_BY_BLOCK_V1':
        terminal_cells = terminal['owners'].values()
    elif 'direct_placement_scope' in program:
        from native_engine.planning import verify_direct_placement
        from native_engine.direct_schedule import state_lanes

        schedule = program['variant_schedule']
        names = ['first', *(row['block'] for row in schedule['startup'] + schedule['cycle'])]
        boundaries = program['direct_physical_boundaries']
        blocks = {name: program['blocks'][name] for name in names}
        verify_direct_placement(program, boundaries['phase_partitions'], blocks)
        owners = boundaries['terminal_optimizer_cells']
        if set(owners) != set(blocks) or any(
                set(state_lanes(owners[name])) -
                {cell for op in instructions if op['kind'] == 'submit' for cell in op['outputs']}
                for name, instructions in blocks.items()):
            raise ValueError('Direct attention selection changed a terminal optimizer owner')
        terminal_cells = (cell for value in owners.values() for cell in state_lanes(value))
    else:
        return None
    return sorted(set(forward['output_labels'])
                  | set(forward['optimizer_state_cells'])
                  | set(forward['final_optimizer_state_cells'])
                  | set(terminal_cells)
                  | set(program['bootstrap_cache_input_cells_retained_through_device_close']))


def prove_unused_attention(program, row_identity, labels, output):
    original = original_module('review_unused_attention_result_3018')

    # Adapt only the diagnostic spelling. Append the real out-of-graph reads
    # as observers so the original alias closure checks them as consumers.
    blocks = {name: [dict(op, kind='to_layout') if op['kind'] == 'toLayout' else op
                     for op in block] for name, block in program['blocks'].items()}
    blocks['finalization'].append(dict(kind='runtime_observation', inputs=labels, outputs=[]))
    observed = dict(program, blocks=blocks)
    if 'direct_placement_scope' in program:
        # The emitted variant schedule carries the direct planner's parallel
        # bindings. Expose its startup exit to the existing alias proof.
        for name in ('first_bindings', 'steady_bindings', 'first_step_final_bindings'):
            observed.setdefault(name, [])
        observed['final_bindings'] = [
            *program.get('final_bindings', ()),
            *program['variant_schedule']['startup_final_bindings'],
        ]
    view = output / 'PROOF_PROGRAM.json'
    save(view, observed)
    request = output / 'PROOF_REQUEST.json'
    save(request, dict(program=pin(view), attention_output_rows_review=row_identity))
    evidence = output / 'CONSUMER_PROOF.json'
    source = pin(original.__file__)
    with (output / 'CONSUMER_PROOF.log').open('x') as log:
        arguments = ['--run', str(request), '--output', str(evidence)]
        loader = ACTIVE.get()
        command = ([sys.executable, '-B', source['path'], *arguments] if loader is None
                   else loader.child_command(source['path'], arguments))
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    proof = read(evidence)
    if (proof['producer'] != source or pin(source['path']) != source
            or proof['program'] != pin(view) or proof['row_contract'] != row_identity):
        raise ValueError('Original unused-attention proof has different inputs')
    if result.returncode and proof['status'] == 'UNUSED_RESULT_PROOF_BLOCKED' and proof['forbidden']:
        return False, evidence
    if (result.returncode or proof['forbidden']
            or proof['status'] != 'LOGICAL_UNUSED_ATTENTION_RESULT_NO_OBSERVABLE_CONSUMER_PASS'
            or not proof['no_physical_alias_assumption_free_reuse_or_hardware_change']):
        raise RuntimeError('Original unused-attention proof did not complete')
    return True, evidence


def rebuild(program, rows, tool, helper, output):
    signed_json = original_module('prepare_generic_packed_window_701').signed_json
    semantics = original_module('prepare_packed_window_candidate_663').semantics
    original_resources = original_module('prepare_rectangular_output_rows_2969').M
    mask_cache = original_module('query_chunk_boolean_mask_cache_3001').transform
    OutputQueryChunkBackward = original_module('query_chunk_output_schedule_2944').OutputQueryChunkBackward
    OutputQueryChunkForward = original_module('query_chunk_output_schedule_2944').OutputQueryChunkForward
    StatisticsOnlyQueryChunkForward = original_module('query_chunk_statistics_only_3019').StatisticsOnlyQueryChunkForward
    complete_overwrite = original_module('query_reader_complete_overwrite_3014').transform
    ReaderTransportBackward = original_module('query_reader_invariant_L1_3111').ReaderTransportBackward
    from tt_finetune.kernels.tt_lang_two_axis_query_chunk import QueryChunkGeometry
    from tt_finetune.native_compiler_metadata import extract

    reader_build = original_resources / 'attention-reader-tool-3009/BUILD.json'
    reader_tool = read(reader_build)
    for authority in (tool, reader_tool):
        for key in ('source', 'helper', 'schema', 'raw_clone', 'header'):
            checked(authority[key])
    expected = {}
    changes = []
    for module in program['modules']:
        binary = module['image']['binary_id']
        row = rows.get(binary)
        if row is None:
            continue
        if module != row['candidate']:
            raise ValueError('Attention module differs from its original row proof')
        source_image = checked({key: module['image'][key] for key in ('path', 'sha256')})
        document = read(checked(module['metadata']))
        geometry = QueryChunkGeometry(**row['geometry'])
        phase = row['phase']
        if phase == 'forward':
            original = OutputQueryChunkForward(geometry)
            statistics = StatisticsOnlyQueryChunkForward(geometry)
            after = complete_overwrite(statistics, mask_cache(statistics, statistics.program()))
        else:
            original = OutputQueryChunkBackward(geometry, phase)
            after = ReaderTransportBackward(geometry, phase).program()
        before = original.program()
        if before['cb_configs'] != after['cb_configs'] or before['core_range'] != after['core_range']:
            raise ValueError('Original statistics transform changed CB or core placement')
        if phase != 'forward' and before['kernels'][1:] != after['kernels'][1:]:
            raise ValueError('Original reader transport changed compute or writer source')
        old_sources = [kernel['cpp_source'] for kernel in before['kernels']]
        kernels, = (op['type']['program']['kernels'] for doc in document['programs']
                    for op in doc['operations'] if op['type_type'] == 'GenericOp'
                    and [kernel['source'] for kernel in op['type']['program']['kernels']] == old_sources)
        files = output / f'sources-{binary}'
        files.mkdir()
        for index, (old, new, kernel) in enumerate(zip(old_sources, after['kernels'], kernels, strict=True)):
            (files / f'{index}-before.cpp').write_text(old)
            (files / f'{index}-after.cpp').write_text(new['cpp_source'])
            kernel['source'] = new['cpp_source']
        target = output / f'binary-{binary}.ttnn'
        if phase == 'forward':
            grid = list(map(str, original.core_grid))
            command = [tool['helper']['path'], str(source_image), str(target),
                       tool['schema']['path'], str(files), *grid, *grid]
        else:
            command = [reader_tool['helper']['path'], str(source_image), str(target),
                       reader_tool['schema']['path'], str(files / '0-before.cpp'),
                       str(files / '0-after.cpp')]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, timeout=60)
        selected = pin(target)
        expected[selected['sha256']] = document
        changes.append((module, selected))
    if len(changes) != len(rows):
        raise ValueError('Original attention proof omitted a selected image')

    request = output / 'METADATA_REQUEST.json'
    metadata = output / 'metadata'
    save(request, dict(helper=helper, output=str(metadata), images=[image for _, image in changes]))
    extract(request)
    index = read(metadata / 'index.json')
    results = []
    for module, image in changes:
        binary = module['image']['binary_id']
        identity = index[image['sha256']]
        actual = read(checked(identity))
        if signed_json(semantics(actual)) != signed_json(semantics(expected[image['sha256']])):
            raise ValueError('Original statistics transform changed non-source image fields')
        module.update(image=dict(image, binary_id=binary), metadata=identity)
        results.append(module)
    return results


def prepare(binding, metadata_helper, output):
    run = read(binding)
    program = read(checked(run['program']))
    row_identity = run['attention_output_rows_review']
    row_review = read(checked(row_identity))
    if row_review['program'] != run['program']:
        raise ValueError('Original attention rows were prepared for a different program')
    output.mkdir()
    labels = observer_labels(program)
    rows = {row['binary_id']: row for row in row_review['changed']}
    forward = {binary for binary, row in rows.items() if row['phase'] == 'forward'}
    review = dict(selected=False, original_row_selection=row_identity, input=run['program'])
    if forward and labels is not None:
        allowed, evidence = prove_unused_attention(program, row_identity, labels, output)
        review.update(consumer_proof=pin(evidence), external_observers=labels)
        if allowed:
            proof = read(evidence)
            if sorted(forward) != proof['selected_forward_modules']:
                raise ValueError('Original observable-use proof selected different attention images')
            modules = rebuild(program, rows, row_review['tool'], metadata_helper, output)
            program['experimental_normalization_only_rematerialization'] = dict(
                contract='LINKER_PROVEN_DEAD_RESULT_MAX_INVERSE_ONLY_V1',
                required_training_outputs_NOT_omitted=True, no_allocation_free_or_reuse=True)
            program['experimental_reader_transport'] = dict(mask_cache=True, complete_overwrite=True)
            plan = output / 'PROGRAM.json'
            save(plan, program)
            review.update(selected=True, program=pin(plan), modules=modules,
                          only_qualified_kernel_sources_changed=True,
                          numerical_and_physical_hardware_acceptance=False)
            run.update(program=pin(plan))
            save(output / 'RUN.json', run)
    save(output / 'REVIEW.json', review)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument('--metadata-helper', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.binding, read(args.metadata_helper), args.output)


if __name__ == '__main__':
    main()

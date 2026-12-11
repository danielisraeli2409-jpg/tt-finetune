"""Original iteration-scope conversion to private Native device templates.

Source generation relationships and independent Binary caches remain explicit.
No numerical or physical acceptance is conferred by HOST preparation.
"""
import copy
import re
from pathlib import Path
from .structural import read, pin

sha = lambda path: pin(path)['sha256']
SCOPED = 'experimental_compact_iteration_program_v4'

def validate_scopes(program):
    if program['schema'] != SCOPED:
        return
    for key in ('scope_alpha_renaming_exactly_reversible',
                'runtime_MUST_reinstantiate_private_Binary_scopes_after_step2',
                'previous_private_cache_generations_owned_through_device_close'):
        assert program[key] is True, key
    authority = program['iteration_scope_authority']
    assert sha(authority['path']) == authority['sha256']
    modules = {row['image']['binary_id']: row['image'] for row in program['modules']}
    roles = program['iteration_local_program_scopes']
    assert roles and len({row['binary_id'] for row in roles}) == len(roles)
    generations = {}
    for row in roles:
        assert modules[row['binary_id']] == row['image']
        seen = set()
        for generation in row['source_generations']:
            step, binary = generation['step'], generation['binary_id']
            assert step >= 2 and step not in seen
            assert binary not in generations.setdefault(step, set())
            generations[step].add(binary)
            seen.add(step)
        assert row['source_generations'][0] == dict(step=2, binary_id=row['binary_id'])
    assert all(len(ids) == len(roles) for ids in generations.values())

def remap_scopes(original, candidate):
    if original['schema'] != SCOPED:
        return
    modules = {row['image']['binary_id']: row['image'] for row in candidate['modules']}
    previous = copy.deepcopy(original['iteration_local_program_scopes'])
    rows = copy.deepcopy(previous)
    for row in rows:
        # Keep distinct source Binary IDs and generation ledgers. Only point
        # each role at the corresponding input-normalized wrapper image.
        row['image'] = copy.deepcopy(modules[row['binary_id']])
    reversed_rows = copy.deepcopy(rows)
    for before, after in zip(previous, reversed_rows, strict=True):
        after['image'] = copy.deepcopy(before['image'])
    assert reversed_rows == previous
    candidate['iteration_local_program_scopes'] = rows
    candidate['normalized_iteration_scope_binding'] = dict(
        original_scope_rows=previous,
        only_role_wrapper_images_changed=True,
        source_generation_and_cache_sharing_relationships_unchanged=True,
        original_generation_close_retention_still_required=True,
        Native_device_preplanned_generation_execution_acceptance='PENDING',
        old_native_schema_guard_must_remain_in_force=True,
    )
    validate_scopes(candidate)


def prepare_templates(program, *, directory):
    """Original private-template conversion with in-memory engine inputs."""
    if program['schema'] != SCOPED:
        return program
    validate_scopes(program)
    assert 'experimental_owned_forward' in program
    assert 'experimental_device_frozen_lookup' in program or 'source_evolving_module_input' in program
    proof = read(program['iteration_scope_authority']['path'])
    assert proof['no_numerical_image_call_order_or_wrapper_change']
    assert proof['distinct_original_scopes_preserved_by_new_runtime_requirement']
    assert proof['old_shared_scope_runtime_forbidden']
    compilation_pin = program['source_iteration_scope_compilation']
    assert pin(compilation_pin['path']) == compilation_pin
    compilation = read(compilation_pin['path'])
    assert compilation['all_original_numerical_images_unchanged']
    assert compilation['within_generation_distinct_Binaries_not_content_deduplicated']
    assert all(row['all_declared_inputs_and_phi_sources_available'] for row in compilation['simulations'])
    assert program['module_ABI_extension'] == dict(kind='normalized_private_inputs', version=1)
    assert program['original_numerical_payloads_modified'] is False
    assert program['all_submit_inputs_MAY_READ_WRITE'] and program['no_physical_alias_or_readonly_credit']
    assert not program['trace_replay'] and 'experimental_device_original_ordinal_rng' not in program
    assert not program['variant_schedule']['startup'] and len(program['variant_schedule']['cycle']) == 1
    modules = {row['image']['binary_id']:row for row in program['modules']}
    source_rows = copy.deepcopy(program['iteration_local_program_scopes'])
    generations = {}
    for row in source_rows:
        assert row['source_generations'][0] == dict(step=2, binary_id=row['binary_id'])
        assert [item['step'] for item in row['source_generations']] == [2, 3, 4, 5]
        for item in row['source_generations']:
            assert item['binary_id'] not in generations.setdefault(item['step'], set())
            generations[item['step']].add(item['binary_id'])
        row['image'] = copy.deepcopy(modules[row['binary_id']]['image'])
    assert source_rows and all(len(ids) == len(source_rows) for ids in generations.values())
    checked_operations = 0
    forbidden = re.compile(r'bernoulli|philox|mt19937|random|dropout|\brng\b', re.I)
    for module in modules.values():
        metadata = read(module['metadata']['path'])
        for binary_program in metadata['programs']:
            for operation in binary_program['operations']:
                assert not forbidden.search(operation['type_type']), 'UNREPRESENTED_STOCHASTIC_OPERATION'
                if operation['type_type'] == 'GenericOp':
                    for kernel in operation['type']['program'].get('kernels', []):
                        assert not forbidden.search(kernel.get('source', '')), 'UNREPRESENTED_STOCHASTIC_KERNEL'
                checked_operations += 1
    changed = copy.deepcopy(program)
    saved = {key:changed.pop(key) for key in (
        'iteration_local_program_scopes', 'iteration_scope_authority', 'scope_alpha_renaming_exactly_reversible',
        'runtime_MUST_reinstantiate_private_Binary_scopes_after_step2',
        'previous_private_cache_generations_owned_through_device_close', 'arbitrary_length_cache_retirement_NOT_qualified')}
    changed['schema'] = 'experimental_compact_native_device_template_scopes_v1'
    changed['experimental_native_device_template_scopes'] = dict(
        contract='SOURCE_ALPHA_EQUIVALENT_HOST_SCOPES_TO_DEVICE_TEMPLATES_V1',
        source_program=proof['plan'], original_source_reference_unmodified=True,
        source_step2_to5_graphs_identical_up_to_private_instance_IDs=True,
        within_step_private_Binary_instances_not_merged=True, all_actual_runtime_objects_owned_through_true_close=True,
        HOST_recurrent_execution_forbidden=True, finite4_or24_execution_only=True,
        source_scope_rows=source_rows, original_source_scope_fields=saved,
        source_scope_proof=program['iteration_scope_authority'], source_scope_compilation_proof=compilation_pin,
        serialized_operations_checked_for_unrepresented_stochastic_state=checked_operations,
        independent_numerical_and_physical_acceptance='PENDING',
        source_CPP_still_requires_fresh_per_iteration_Binary_layout_cache_objects=True)
    inverse = copy.deepcopy(changed)
    scope = inverse.pop('experimental_native_device_template_scopes')
    inverse.update(scope['original_source_scope_fields'])
    inverse['schema'] = program['schema']
    assert inverse == program
    return changed

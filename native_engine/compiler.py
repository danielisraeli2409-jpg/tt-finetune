"""Callable original Native structural compilation/emission orchestration.

Extracted from emit_family_exploratory_cpp_2213, not the API's compiler port.
The original normalization, compiler and emitter functions remain the actual
implementations. Source qualification and later execution retain their scopes.
"""
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import json
from .structural import read, pin, normalize, compile_program, emit


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def compile_observed_program(plan, real, metadata, component_path, *, directory,
                             source_provenance, source_provenance_key, source_layout_path=None):
    """Original graph preparation shared by development and public callers."""
    import copy
    directory = Path(directory)
    documents = {key:read(value['path']) for key,value in metadata.items()}
    original = plan
    plan, normalization = normalize(original, documents)
    component = read(component_path)
    scoped = False
    try:
        result = compile_program(plan, real, metadata, component, None)
    except AssertionError as error:
        if str(error) != 'CAPABILITY_GAP:NO_OBSERVED_PERIODIC_MODULE_SIGNATURE':
            raise
        from .iteration_scopes import normalize as iteration_scopes
        plan = iteration_scopes(original)
        scoped = True
        normalization = dict(groups=[], numerical_image_bytes_modified=False,
            private_and_cacheful_instances_NOT_merged=True, every_submit_input_cell_MAY_READ_WRITE=True,
            no_tensor_alias_or_readonly_credit=True,
            experimental_instance_lifetime_change_REQUIRES_hardware_qualification=True)
        plan['experimental_cache_free_instance_normalization'] = normalization
        result = compile_program(plan, real, metadata, component, None)
    program = emit(plan, real, metadata, result, component_path, source_provenance,
        source_provenance_key=source_provenance_key, source_layout_path=source_layout_path)
    # Original685 is required for ordinary v3 too. The emitter's empty
    # placeholder keep sets are not a completed ownership/lifetime plan.
    # Preserve its original positive simulations and missing-future-input
    # negative control, before ownership removes the Source export tail.
    from .liveness import backward, compile_liveness, simulate
    before_liveness = program
    program = compile_liveness(program)
    simulations = [simulate(program, count) for count in
                   sorted({1 + len(program['variant_schedule']['startup']), 5, 24, 65})]
    schedule = program['variant_schedule']
    next_row = schedule['startup'][0] if schedule['startup'] else schedule['cycle'][0]
    external = backward(program['blocks'][next_row['block']], set())
    victim = min(set(program['completion_keep_cells']['first']) & external)
    try:
        simulate(program, 5, remove_first=victim)
    except AssertionError as error:
        negative = dict(removed_required_first_boundary_cell=victim,
                        rejection=repr(error))
    else:
        raise AssertionError('MISSING_FUTURE_INPUT_NOT_REJECTED')
    assert program['modules'] == before_liveness['modules']
    assert program['blocks'] == before_liveness['blocks']
    assert program['initializers'] == before_liveness['initializers']
    save(directory/'ORIGINAL_COMPLETION_LIVENESS.json',dict(
        original_policy=program['variant_completion_liveness'],
        simulations=simulations, negative=negative,
        no_numerical_instruction_or_image_changes=True))
    if scoped:
        assert result['prefix'] == result['period'] == 1
        assert not program['variant_schedule']['startup'] and len(program['variant_schedule']['cycle']) == 1
        cycle = program['variant_schedule']['cycle'][0]
        assert program['blocks']['body'] == program['blocks'][cycle['block']]
        program['first_bindings'] = copy.deepcopy(cycle['entry_bindings'])
        program['steady_bindings'] = copy.deepcopy(cycle['bindings'])
        program['final_bindings'] = copy.deepcopy(cycle['final_bindings'])
        program['first_step_final_bindings'] = copy.deepcopy(program['variant_schedule']['startup_final_bindings'])
        program['completion_indices']['body'] = cycle['completion_index']
        program['completion_keep_cells']['body'] = copy.deepcopy(cycle['completion_keep_cells'])
        roles = plan['iteration_local_program_scopes']
        modules = {row['image']['binary_id']:row['image'] for row in program['modules']}
        assert roles and all(modules[row['binary_id']] == row['image'] for row in roles)
        scope_plan = directory/'SCOPED_PLAN.json'
        save(scope_plan, plan)
        scope = directory/'SCOPE_REVIEW.json'
        save(scope, dict(status='REVERSIBLE_ITERATION_LOCAL_BINARY_SCOPE_HOST_PASS',
            plan=pin(scope_plan), no_numerical_image_call_order_or_wrapper_change=True,
            distinct_original_scopes_preserved_by_new_runtime_requirement=True,
            old_shared_scope_runtime_forbidden=True, actual_device_acceptance=False, producer=pin(__file__)))
        compilation = directory/'SCOPE_COMPILATION.json'
        save(compilation, dict(all_original_numerical_images_unchanged=True,
            within_generation_distinct_Binaries_not_content_deduplicated=True,
            all_source_inputs_symbolically_verified=result['all_observed_input_joins'],
            wrong_phi_rejected=result['wrong_phi_negative'], simulations=simulations, producer=pin(__file__)))
        program.update(schema='experimental_compact_iteration_program_v4', iteration_local_program_scopes=roles,
            iteration_scope_authority=pin(scope), scope_alpha_renaming_exactly_reversible=True,
            runtime_MUST_reinstantiate_private_Binary_scopes_after_step2=True,
            previous_private_cache_generations_owned_through_device_close=True,
            arbitrary_length_cache_retirement_NOT_qualified=True,
            source_iteration_scope_compilation=pin(compilation))
    return plan, normalization, result, program


def compile_native_program(*, host_ports, metadata, scalar_component, output):
    a = SimpleNamespace(HOST_ports=Path(host_ports), metadata=Path(metadata),
                        scalar_component=Path(scalar_component), output=Path(output))
    assert not a.output.exists()
    real=read(a.HOST_ports);assert real['status']=='EXPLORATORY_REAL_CPU_AND_RNG_PORT_BINDING;NOT_NUMERICAL_ACCEPTANCE'
    original=read(real['plan']['path']);assert original['exploratory_candidate']and original['accuracy_status']=='NOT_QUALIFIED_EXPLORATION'
    metadata={v['binary']['sha256']:v['metadata']for v in read(a.metadata)['rows']}
    assert all(pin(v['path'])==v for v in metadata.values())
    component_path=a.scalar_component;component=read(component_path)
    assert component['status']=='UNCHANGED_NATIVE_DYNAMIC_COUNTER_COMPONENT_SIGNED_WORD_PASS'
    # The existing structural compiler does not use its legacy strict argument.
    # Passing None explicitly avoids representing any reference as qualified.
    tree=ast.parse(inspect.getsource(compile_program));assert not any(isinstance(n,ast.Name)and n.id=='strict'for n in ast.walk(tree))
    a.output.mkdir()
    plan,normalization,result,program=compile_observed_program(original,real,metadata,component_path,
        directory=a.output,source_provenance=a.HOST_ports,
        source_provenance_key='exploratory_HOST_input_binding')
    assert 'source_STRICT5_qualification'not in program
    assert program['blocks']['finalization']==[]and all(e['kind']!='to_host'or(e['readbacks'][0]['shape']==[]and len(e['readbacks'])==1)for seq in program['blocks'].values()for e in seq)
    program.update(exploratory_candidate=True,accuracy_status='NOT_QUALIFIED_EXPLORATION',
     image_replacement_scope='UNCHANGED_COMPLETE_CAPTURED_IMAGES;PERFORMANCE_EXPLORATION_ONLY',
     final_checkpoint_export_omitted_without_training_node_deletion=True)
    save(a.output/'PROGRAM.json',program)
    save(a.output/'NORMALIZED_PLAN.json',plan)
    save(a.output/'STRUCTURE.json',dict(status='OBSERVED_FIVE_STEP_RECURRENT_STRUCTURE_ONLY;NOT_NUMERICAL_ACCEPTANCE',
     prefix=result['prefix'],period=result['period'],all_observed_input_joins=result['all_observed_input_joins'],wrong_phi_negative=result['wrong_phi_negative'],
     normalization=normalization,all_numerical_images_unchanged=True,HOST_ports=pin(a.HOST_ports),metadata=pin(a.metadata),producer=pin(Path(__file__))))
    capture=Path(plan['original_capture']['path']).parent
    save(a.output/'RUN.json',dict(schema='family_exploratory_cpp_run_v1',program=pin(a.output/'PROGRAM.json'),source=program['source'],model=program['model'],geometry=program['geometry'],runtime_steps=5,
     CPU_batches=real['batch_files'],CPU_frontend=dict(weights=real['pinned_weights'],lookup_key=real['lookup_tensor_key'],batch_size=program['geometry']['B'],sequence_length=program['geometry']['S'],ignored_index=real['composite_CPU_frontend']['ignored_index']),
     composite_CPU_frontend=real['composite_CPU_frontend'],actual_expected_CPU_frame_hashes=real['actual_expected_CPU_frame_hashes'],
     provider_source=real['provider_source'],original_provider_source=pin(Path(__file__).parent/'resources/modular_HOST_input_provider_001.py'),
     candidate_source=pin(Path(__file__)),candidate_capture=pin(capture/'RESULT.json'),
     diagnostic_allocator=False,diagnostic_input_hash_in_callback=False,accuracy_status='NOT_QUALIFIED_EXPLORATION',
     clean_performance_acceptance=False,program_artifact_independent_of_requested_runtime_steps=True))
    print('EXPLORATORY_CPP_PROGRAM_EMITTED',result['prefix'],'startup',result['period'],'period;',result['all_observed_input_joins'],'input joins;NO_REFERENCE_CLAIM',flush=True)

    return pin(a.output / "PROGRAM.json")

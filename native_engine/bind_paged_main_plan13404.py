"""Refine command storage on the existing main schedule; preserve its program."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

POLICY = 'HOST_STAGED_SINGLE_REGION_COMMANDS'


def pin(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def candidate(program, runtime):
    old = program['device_schedule']
    assert old['mode'] in ('bounded_resident_regions', 'full_step_resident')
    assert old['actual_allocator_and_ownership_checks_required']
    assert old['tensor_ownership'] == 'SHARED_PHYSICAL_ROOT_RETAINED_THROUGH_TERMINAL_COMPLETION'
    assert 'command_storage_policy' not in old
    value = copy.deepcopy(program)
    if old['mode'] == 'full_step_resident':
        # A known-good full-step control can exercise command paging through
        # the SAME main planner's explicit bounded policy. Its accepted plan
        # remains untouched; this does not change a production default.
        from prepare_main_plan13151 import candidate as main_plan
        phasepin = program['experimental_owned_forward']['phase_plan']
        assert pin(phasepin['path']) == phasepin
        partitions = json.loads(Path(phasepin['path']).read_text())['phase_partitions']
        value['device_schedule'] = main_plan(
            program, partitions, geometry=old['geometry'], runtime=runtime,
            policy='bounded', observed_command_bytes=old['observed_command_bytes'],
            full_step_available=False)
    value['device_schedule'].update(
        command_storage_policy=POLICY,
        runtime_identity=runtime,
        HOST_command_transfer_between_completed_regions=True,
        no_full_step_autonomy_claim=True,
    )
    inverse = copy.deepcopy(value)
    inverse['device_schedule'] = old
    assert inverse == program
    return value


def main():
    ap = argparse.ArgumentParser()
    for name in ('binding', 'runtime-build', 'output'):
        ap.add_argument('--'+name, type=Path, required=True)
    a = ap.parse_args()
    assert not a.output.exists()
    binding = json.loads(a.binding.read_text())
    assert pin(binding['program']['path']) == binding['program']
    program = json.loads(Path(binding['program']['path']).read_text())
    runtime = json.loads(a.runtime_build.read_text())
    assert runtime['exit_code'] == 0 and runtime['inverse_parent_core_exact']
    assert runtime['policy'] == POLICY
    selected = candidate(program, runtime['helper'])
    a.output.mkdir()
    (a.output/'PROGRAM.json').write_text(json.dumps(selected, indent=2)+'\n')
    proof = dict(parent=pin(a.binding), original_program=binding['program'],
                 program=pin(a.output/'PROGRAM.json'), runtime_build=pin(a.runtime_build),
                 producer=pin(__file__), policy=POLICY,
                 inverse_only_main_planner_schedule_metadata_exact=True,
                 original_execution_mode=program['device_schedule']['mode'],
                 selected_execution_mode=selected['device_schedule']['mode'],
                 original_instruction_kernel_dtype_RNG_state_and_tensor_ownership_unchanged=True,
                 original_command_reserve_bytes=program['experimental_owned_forward']['command_storage_bound_bytes'],
                 correctness_memory_and_performance_acceptance='PENDING')
    (a.output/'PAGED_COMMAND_BINDING.json').write_text(json.dumps(proof, indent=2)+'\n')
    binding.update(program=pin(a.output/'PROGRAM.json'),
                   paged_command_storage_parent=pin(a.binding),
                   paged_command_storage_proof=pin(a.output/'PAGED_COMMAND_BINDING.json'))
    (a.output/'RESULT.json').write_text(json.dumps(binding, indent=2)+'\n')
    print('EXISTING_MAIN_SCHEDULE_COMMAND_STORAGE_REFINED;HARDWARE_PENDING')


if __name__ == '__main__':
    main()

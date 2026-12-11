"""Original leased preparation/bootstrap/execution lifecycle, made callable.

The body comes from native_strict5_current_control_009.py::main. Existing
controller hooks retain compilation identities, runtime preparation, numerical
owners, input binding and execution. No compiler or scheduling rules live here.
"""
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from .development_launch import worker_arguments


def run_development(context, *, mode, authority, stage, card, phases=False):
    args = SimpleNamespace(mode=mode, authority=Path(authority) if authority else None,
                           stage=Path(stage), card=card, phases=phases)
    ROOT, R, SCRIPT = context.ROOT, context.R, context.SCRIPT
    PLUGIN, SEAL, dep = context.PLUGIN, context.SEAL, context.dep
    configure, child, read = context.configure, context.child, context.read
    environment, topology, lease = context.environment, context.topology, context.lease
    health, sha, save = context.health, context.sha, context.save
    pin, verify_source = context.pin, context.verify_source
    selected_inputs = context.selected_inputs
    stage = args.stage.resolve()
    assert stage.parent == ROOT and stage != ROOT
    configure(args.card)
    if args.mode == 'child':
        return child(stage, args.card)
    if args.mode == 'bootstrap':
        # The owned guard deliberately scrubs runtime/PYTHONPATH variables.
        # Restore the sealed per-worker environment inside its inherited lease,
        # exactly as the accepted numerical controllers do, before exec.
        value = read(stage / 'CONTRACT.json')['inputs']
        _, env = environment(stage, args.card, value['runtime_source_binding'])
        exe = str(dep.OLD / 'venv/bin/python')
        command = [exe, '-B', '-u', '-m', 'blackhole_training.run_with_pjrt_candidate',
            '--plugin', str(PLUGIN), '--evidence', str(stage / 'worker_pjrt_runtime.json'),
            'native_training', *worker_arguments(context, 'execute', 'child', stage, args.card)]
        os.execve(exe, command, env)
    assert args.authority and not stage.exists(), 'IMMUTABLE_PROFILE_OUTPUT_ALREADY_EXISTS'
    value = selected_inputs(args.authority.resolve(), stage, args.card, args.phases)
    if args.mode == 'plan':
        print('CLEAN_PROFILE_PLAN', value['model'], value['geometry'], '5 evolving audit steps; strict acceptance requires independent HOST saved-word review', flush=True)
        return
    owner, _ = environment(ROOT / 'controller-environment', args.card, value['runtime_source_binding'])
    guard = owner.unseen.control.helpers()
    device = Path('/dev/tenstorrent') / topology.lane(args.card)['card'][1]
    lease.bind_guard_device(guard, device)
    budget = int(os.environ.get('TT_FINETUNE_HOST_BUDGET_GIB', '16'))
    assert 8 <= budget <= lease.MAX_RESERVED_GIB
    with lease.acquire(args.card, budget, guard) as descriptors:
        assert health(args.card) is None
        guard.device_idle(device)
        stage.mkdir(parents=True)
        _, env = environment(stage, args.card, value['runtime_source_binding'])
        shutil.copy2(SCRIPT, stage / 'executed_controller.py')
        assert sha(stage / 'executed_controller.py') == value['source_files'][str(SCRIPT)]
        save(stage / 'CONTRACT.json', dict(inputs=value, physical_card=topology.lane(args.card)['card'],
            source_snapshot=pin(SEAL), private_dependency=dep.verify_private_dependency(),
            device=str(device), host_budget_gib=budget, process_inherited_card_and_reset_lease=True,
            tensor_audit_and_allocator_trace=True, read_only_complete_allocator_trace=True, systemd_invocation=os.environ.get('INVOCATION_ID')))
        save(stage / 'WORKER_CONFIG.json', value['config'])
        probe = stage / 'allocator-preflight'
        probe.mkdir()
        # Fresh observation is itself a short child under these same inherited
        # leases; it must close the selected device before the model starts.
        probe_command = [str(dep.OLD / 'venv/bin/python'), '-B', '-u',
            str(R/'native_training.py'),
            *worker_arguments(context, 'probe', 'bootstrap', probe, args.card)]
        probe_observed = lease.execute(guard, descriptors, probe_command, stage=probe, timeout=120,
            minimum_host_gib=10, runtime=dict(plugin_path=str(PLUGIN)), physical_health=lambda:health(args.card))
        save(probe / 'EXECUTION.json', dict(observed=probe_observed,
            source_runtime_inputs_unchanged=selected_inputs(args.authority.resolve(), stage, args.card, args.phases) == value))
        assert probe_observed['exit_code'] == 0 and probe_observed['safety_event'] is None
        assert read(probe / 'RESULT.json')['source_sha256'] == verify_source()
        assert read(probe / 'RESULT.json')['device_closed']
        guard.device_idle(device)
        os.environ.update(env)
        command = [str(dep.OLD / 'venv/bin/python'), '-B', '-u', str(R/'native_training.py'),
            *worker_arguments(context, 'execute', 'bootstrap', stage, args.card)]
        observed = lease.execute(guard, descriptors, command, stage=stage, timeout=value.get('hardware_job_timeout_seconds', 1800),
            minimum_host_gib=10, runtime=dict(plugin_path=str(PLUGIN)), physical_health=lambda:health(args.card))
        unchanged = selected_inputs(args.authority.resolve(), stage, args.card, args.phases) == value
        save(stage / 'EXECUTION.json', dict(observed=observed, source_runtime_inputs_unchanged=unchanged,
            no_accuracy_or_lifecycle_acceptance=True, actual_source_sha256=verify_source()))
        guard.device_idle(device)
        assert unchanged and observed['exit_code'] == 0 and observed['safety_event'] is None

    return read(stage / "EXECUTION.json")
